"""Regression tests for the shared DB-required guard (#727)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from tokenjam.cli.tj_status import (
    TjCommand,
    TjGroup,
    config_required_message,
    db_required_message,
    help_consumed_as_option_value_message,
)


def test_db_required_message_names_command_path() -> None:
    msg = db_required_message("tj loop annotate")
    assert "tj loop annotate requires either a direct DuckDB connection" in msg
    assert "api.{host,port}" in msg


def test_config_required_message_names_command_path_not_the_database() -> None:
    msg = config_required_message("tj context")
    assert msg == "tj context could not load configuration."
    assert "DuckDB" not in msg


def _leaf_ctx(name: str, obj: dict) -> click.Context:
    """A context for the real `tj <name>` leaf, with `ctx.command_path` set."""
    from tokenjam.cli.main import cli

    root = click.Context(cli, info_name="tj", obj=obj)
    command = cli.get_command(root, name)
    assert command is not None
    return click.Context(command, info_name=name, parent=root, obj=obj)


def test_resolve_data_access_names_the_command() -> None:
    """`resolve_data_access` bypasses the `TjCommand.invoke` guard, so it has
    to give the same message on its own, naming the command (#733)."""
    from tokenjam.cli.data_access import resolve_data_access
    from tokenjam.core.config import TjConfig

    ctx = _leaf_ctx("context", {"db": None, "config": TjConfig(version="1")})
    with pytest.raises(click.ClickException) as exc:
        resolve_data_access(ctx)
    assert exc.value.message == db_required_message("tj context")


def test_resolve_data_access_reports_a_missing_config_as_config() -> None:
    from tokenjam.cli.data_access import resolve_data_access

    ctx = _leaf_ctx("quota-audit", {"db": MagicMock(), "config": None})
    with pytest.raises(click.ClickException) as exc:
        resolve_data_access(ctx)
    assert exc.value.message == config_required_message("tj quota-audit")


@pytest.mark.parametrize("name", ["context", "quota-audit", "tokenmaxx", "session-story"])
def test_leaf_body_without_db_uses_the_shared_message(name: str) -> None:
    """The leaf's own check, reached by invoking its callback directly (which
    skips the `TjCommand.invoke` guard), gives the shared message too."""
    from tokenjam.core.config import TjConfig

    ctx = _leaf_ctx(name, {"db": None, "config": TjConfig(version="1"), "agent": None})
    with ctx, pytest.raises(click.ClickException) as exc:
        ctx.invoke(ctx.command.callback, **{
            p.name: p.get_default(ctx) for p in ctx.command.params if p.name
        })
    assert exc.value.message == db_required_message(f"tj {name}")


@pytest.mark.parametrize("name", ["context", "quota-audit", "tokenmaxx"])
def test_leaf_body_without_config_reports_config(name: str) -> None:
    ctx = _leaf_ctx(name, {"db": MagicMock(), "config": None, "agent": None})
    with ctx, pytest.raises(click.ClickException) as exc:
        ctx.invoke(ctx.command.callback, **{
            p.name: p.get_default(ctx) for p in ctx.command.params if p.name
        })
    assert exc.value.message == config_required_message(f"tj {name}")


def test_help_consumed_as_option_value_message_names_command_path() -> None:
    msg = help_consumed_as_option_value_message("tj loop annotate")
    assert "tj loop annotate cannot run" in msg
    assert "`--help` was consumed as an option value" in msg
    assert "Give that option a value" in msg
    assert "Put `--help` before other flags" not in msg


def test_tj_command_guard_raises_click_exception_not_traceback() -> None:
    @click.command("demo-cmd", cls=TjCommand)
    def demo_cmd() -> None:
        raise AssertionError("must not reach command body")

    ctx = click.Context(demo_cmd)
    ctx.obj = {"db": None, "requires_db": True}
    with pytest.raises(click.ClickException) as exc:
        demo_cmd.invoke(ctx)
    assert "demo-cmd requires either a direct DuckDB connection" in str(exc.value)
    assert "AssertionError" not in str(exc.value)


def test_tj_command_guard_help_skip_message() -> None:
    @click.command("demo-cmd", cls=TjCommand)
    def demo_cmd() -> None:
        raise AssertionError("must not reach command body")

    ctx = click.Context(demo_cmd)
    ctx.obj = {"db": None, "requires_db": True, "_skip_db_for_help": True}
    with pytest.raises(click.ClickException) as exc:
        demo_cmd.invoke(ctx)
    assert "`--help` was consumed as an option value" in str(exc.value)
    assert "direct DuckDB connection" not in str(exc.value)


def test_tj_command_guard_fail_open_without_requires_db_key() -> None:
    """``requires_db`` absent from ``ctx.obj`` must not fail-closed (#729)."""
    @click.command("demo-cmd", cls=TjCommand)
    def demo_cmd() -> None:
        return "ok"

    ctx = click.Context(demo_cmd)
    ctx.obj = {"db": None}
    assert demo_cmd.invoke(ctx) == "ok"


def test_tj_command_guard_allows_live_backend() -> None:
    """A command with a non-None db passes the guard (regression for is-not-None check)."""
    @click.command("demo-cmd", cls=TjCommand)
    def demo_cmd() -> None:
        return "ok"

    ctx = click.Context(demo_cmd)
    ctx.obj = {"db": MagicMock(), "requires_db": True}
    # Guard runs inside invoke; should not raise before the body.
    assert demo_cmd.invoke(ctx) == "ok"


def test_tj_group_skips_db_guard() -> None:
    # Groups never enforce the leaf guard — only subcommand leaves do.
    group = TjGroup("demo-group")
    ctx = click.Context(group)
    ctx.obj = {"db": None, "requires_db": True}
    group._ensure_db_available(ctx)  # does not raise


@pytest.mark.parametrize(
    ("args", "exit_code", "message"),
    [
        (["loop", "--", "--help"], 0, "Usage:"),
        (["loop", "--", "--help", "--unknown"], 2, "No such option"),
        (["cost", "--help", "--unknown"], 2, "No such option"),
        (["cost", "--help", "--agent"], 2, "requires an argument"),
    ],
)
def test_help_and_usage_errors_do_not_open_db(args, exit_code, message):
    from tokenjam.cli.main import cli
    from tokenjam.core.config import TjConfig

    with patch("tokenjam.cli.main.load_config", return_value=TjConfig(version="1")), \
         patch("tokenjam.cli.main.open_db", side_effect=AssertionError("opened DB")) as open_db:
        result = CliRunner().invoke(cli, args)
    open_db.assert_not_called()
    assert result.exit_code == exit_code, result.output
    assert message in result.output


@pytest.mark.parametrize(
    ("args", "command_path", "error"),
    [
        (["loop", "annotate", "session-1", "--note"], "tj loop annotate", "requires an argument"),
        (["loop", "--", "--help", "--unknown"], "tj loop", "No such option"),
        (["cost", "--help", "--agent"], "tj cost", "requires an argument"),
    ],
)
def test_help_probe_preserves_click_usage_context(args, command_path, error):
    from tokenjam.cli.main import cli
    from tokenjam.core.config import TjConfig

    with patch("tokenjam.cli.main.load_config", return_value=TjConfig(version="1")), \
         patch("tokenjam.cli.main.open_db", side_effect=AssertionError("opened DB")) as open_db:
        result = CliRunner().invoke(cli, args, prog_name="tj")
    open_db.assert_not_called()
    assert result.exit_code == 2, result.output
    assert f"Usage: {command_path} " in result.output
    assert f"Try '{command_path} --help' for help." in result.output
    assert error in result.output


@pytest.mark.parametrize(
    ("words", "completion"),
    [
        ("tj cost --unknown --g", "plain,--group-by"),
        ("tj loop --unknown anno", "plain,annotate"),
    ],
)
def test_shell_completion_keeps_resilient_parsing(words, completion):
    from tokenjam.cli.main import cli

    result = CliRunner().invoke(cli, [], prog_name="tj", env={
        "_TJ_COMPLETE": "bash_complete",
        "COMP_WORDS": words,
        "COMP_CWORD": "3",
    })
    assert result.exit_code == 0, result.output
    assert completion in result.output.splitlines()
