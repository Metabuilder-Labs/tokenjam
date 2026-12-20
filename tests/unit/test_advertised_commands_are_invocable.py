"""Every command string these screens print must actually run.

`tj status`'s trailer and `tj optimize`'s Next block are the escape hatch from
a capped view: the cap is only defensible because the full data is one named
command away. So a next-step string that does not parse is worse than the
uncapped screen it replaced, and it fails silently — the renderer happily
prints any string, and the defect only surfaces when a user types it.

That is exactly what shipped: both screens advertised `-v`, which was declared
on the top-level group and NOT on the subcommand, so `tj status -v` and
`tj optimize -v` exited 2 with "No such option '-v'" while `tj -v status`
worked. Reading `ctx.obj["verbose"]` is not the same as accepting the flag.

These tests parse the command strings out of the RENDERED output rather than
from a hand-kept list, so new copy is covered the moment it is printed, and
check each one against the real Click command tree: the subcommand must
resolve, and every option and positional value in it must be one the command
actually declares. A rename can therefore no longer turn a call to action
back into a lie.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from tokenjam.cli.main import cli
from tokenjam.core.optimize.types import OptimizeReport, WindowSummary

UTC = timezone.utc

#: A printed placeholder the user is expected to substitute (`<id>`).
_PLACEHOLDER = re.compile(r"^<[^>]+>$")

#: Command strings as they appear in prose: `tj` plus subcommand words,
#: options, and `<placeholder>` arguments, stopping at sentence punctuation.
_COMMAND = re.compile(r"\btj(?: (?:[a-z][a-z0-9-]*|--?[a-z][a-z0-9-]*|<[^>]+>))+")


def advertised_commands(rendered: str) -> list[str]:
    """Every `tj ...` command string in a rendered screen, de-duplicated.

    Scanned line by line, and a single space is the only token separator: the
    Next block puts its hint in a second column padded with several spaces, so
    a run of whitespace is what ends a command. Prose that continues past a
    command on the SAME line with single spaces will be over-captured and fail
    loudly, which is the safe direction for a guard to be wrong in.
    """
    found: list[str] = []
    for line in rendered.splitlines():
        for match in _COMMAND.finditer(line):
            command = match.group(0).rstrip(".")
            if command not in found:
                found.append(command)
    return found


def assert_invocable(command: str) -> None:
    """Fail unless Click parses `command` as a real command with real options.

    Placeholders are resolved the way a user would: an option's placeholder
    value becomes a dummy string, a positional placeholder is dropped (its
    value is the user's choice, and a wrong one is a different error than the
    one under test), but the command must still have a positional argument
    for it to fill. `--help` short-circuits before any DB or analyzer work,
    so this checks the PARSE, which is the thing that was broken.

    `--help` is also eager, so Click returns before converting a single
    value: `tj optimize --validate verbosity --help` exits 0 although the
    command itself is a usage error. The second half parses the same tokens
    without `--help` and without running anything, so a value the option or
    argument does not accept fails here too.
    """
    tokens = command.split()[1:]  # drop the `tj`
    resolved: list[str] = []
    dropped = 0
    for i, token in enumerate(tokens):
        if not _PLACEHOLDER.match(token):
            resolved.append(token)
            continue
        if i and tokens[i - 1].startswith("-"):
            resolved.append("x")  # a value for the preceding option
        else:
            dropped += 1

    result = CliRunner().invoke(cli, [*resolved, "--help"])
    assert result.exit_code == 0, (
        f"advertised command does not parse: `{command}` "
        f"(ran: tj {' '.join(resolved)} --help) -> {result.output}"
    )

    def does_not_parse(reason: str) -> AssertionError:
        return AssertionError(
            f"advertised command does not parse: `{command}` "
            f"(parsed: tj {' '.join(resolved)}) -> {reason}"
        )

    try:
        ctx = _parse_without_running(resolved)
    except click.MissingParameter as exc:
        # Only a positional the user fills in from a dropped placeholder may be
        # missing: a missing required option fails for the user as well.
        if not (dropped and isinstance(exc.param, click.Argument)):
            raise does_not_parse(exc.format_message()) from None
    except click.UsageError as exc:
        raise does_not_parse(exc.format_message()) from None
    else:
        if dropped > _free_positionals(ctx):
            raise does_not_parse("no positional argument takes the placeholder value")


def _free_positionals(ctx: click.Context) -> float:
    """How many more positional values the parsed command would accept."""
    free = 0.0
    for param in ctx.command.params:
        if not isinstance(param, click.Argument):
            continue
        if param.nargs == -1:
            return float("inf")
        if ctx.params.get(param.name) in (None, ()):
            free += param.nargs
    return free


def _parse_without_running(args: list[str]) -> click.Context:
    """Parse `args` down the real command tree, converting every value the
    way `tj` would, but never invoke a callback (no DB, no analyzer). This
    is the walk `click.Group.invoke` does, minus the invoking."""
    ctx = cli.make_context("tj", list(args))
    while isinstance(ctx.command, click.Group):
        rest = [*ctx._protected_args, *ctx.args]
        if not rest:
            return ctx
        name, command, rest = ctx.command.resolve_command(ctx, rest)
        assert command is not None and name is not None
        ctx = command.make_context(name, rest, parent=ctx)
    return ctx


# --------------------------------------------------------------------------- #
# The guard itself has to be able to fail
# --------------------------------------------------------------------------- #

def test_the_guard_rejects_an_option_the_command_does_not_declare():
    """`--help` is eager, so this pins that it does NOT mask a bad option —
    without which every assertion below would pass vacuously."""
    with pytest.raises(AssertionError):
        assert_invocable("tj status --no-such-option")


def test_the_guard_rejects_a_subcommand_that_does_not_exist():
    with pytest.raises(AssertionError):
        assert_invocable("tj no-such-command")


@pytest.mark.parametrize("command", [
    "tj optimize --validate verbosity",  # #782: --validate only takes downsize
    "tj optimize --validate",            # the value is missing altogether
    "tj optimize no-such-analyzer",      # positional choice
    "tj cost --group-by nothing",
])
def test_the_guard_rejects_a_value_the_command_does_not_accept(command):
    """`--help` is eager, so it masks a bad VALUE (#782): Click exits 0
    before converting it. A string with a value the command rejects is as
    dead to the user as one with an unknown option."""
    with pytest.raises(AssertionError):
        assert_invocable(command)


@pytest.mark.parametrize("command", [
    "tj loop annotate sess-1",        # --note is required
    "tj session-story <session_id>",  # the id goes in --session, not a positional
])
def test_the_guard_rejects_a_command_the_user_cannot_complete(command):
    """A placeholder is dropped before parsing, so neither a missing required
    option nor a placeholder with no positional argument to fill may pass."""
    with pytest.raises(AssertionError):
        assert_invocable(command)


def test_the_guard_finds_commands_in_prose():
    found = advertised_commands(
        "  +294 more agents. See one with tj status --agent <id>.\n"
        "  All of them: tj status -v.\n"
    )
    assert found == ["tj status --agent <id>", "tj status -v"]


# --------------------------------------------------------------------------- #
# The screens
# --------------------------------------------------------------------------- #

def test_every_command_the_status_overview_advertises_runs(capsys):
    from tokenjam.cli.cmd_status import _print_overview

    entries = []
    for i in range(25):
        entries.append((
            {
                "agent_id": f"agent-{i:02d}", "status": "completed",
                "session_id": None, "cost_today": 1.0, "daily_limit": None,
                "input_tokens": 0, "output_tokens": 0, "tool_call_count": 0,
                "error_count": 0, "active_alerts": 0,
                "duration_seconds": None, "active_seconds": None,
            },
            [],
            SimpleNamespace(started_at=datetime(2026, 5, 1, tzinfo=UTC), ended_at=None),
        ))
    _print_overview(entries)
    rendered = capsys.readouterr().out

    commands = advertised_commands(rendered)
    assert "tj status --agent <id>" in commands
    assert "tj status -v" in commands
    for command in commands:
        assert_invocable(command)


def test_every_command_the_optimize_scoreboard_advertises_runs(capsys):
    from tokenjam.cli.cmd_optimize import _render_scoreboard

    since, until = datetime(2026, 5, 1, tzinfo=UTC), datetime(2026, 5, 30, tzinfo=UTC)
    report = OptimizeReport(
        window=WindowSummary(
            since=since, until=until, days=29.0, sessions=12, spans=100,
            total_tokens=5_000_000, total_cost_usd=120.0, thin_data=False,
        ),
        findings={
            "summarize": SimpleNamespace(
                candidates=[object()],
                past_overspend_usd=48.55, past_overspend_tokens=9_000_000,
            ),
            "deadweight": SimpleNamespace(
                unused_servers=["some-mcp"],
                past_overspend_usd=296.74, past_overspend_tokens=1_000,
            ),
        },
    )
    _render_scoreboard(report, agent=None, pricing_mode="api", cost_proposal_count=3)
    rendered = capsys.readouterr().out

    commands = advertised_commands(rendered)
    assert "tj optimize -v" in commands
    assert "tj optimize deadweight" in commands
    assert "tj relearn cost-proposals" in commands
    for command in commands:
        assert_invocable(command)


def test_every_minor_finding_pointer_advertises_an_invocable_escape_hatch(capsys):
    from tokenjam.cli.cmd_optimize import _render_report

    since, until = datetime(2026, 5, 1, tzinfo=UTC), datetime(2026, 5, 30, tzinfo=UTC)
    report = OptimizeReport(
        window=WindowSummary(
            since=since, until=until, days=29.0, sessions=12, spans=100,
            total_tokens=5_000_000, total_cost_usd=0.0, thin_data=False,
        ),
        findings={"cache": SimpleNamespace(past_overspend_tokens=1)},
    )
    _render_report(report, agent=None, pricing_mode="local")
    rendered = capsys.readouterr().out

    commands = advertised_commands(rendered)
    assert "tj optimize cache --expand" in commands
    for command in commands:
        assert_invocable(command)


def test_every_command_the_statusline_nudges_advertise_runs():
    """The statusline is the densest advertising surface we have: it renders
    every turn, and the nudge is the ONLY place the product asks the user to
    type something. It was not covered by this guard, so a `tj ...` string in
    a nudge could rot unnoticed. Every nudge string is rendered through the
    real line builder and every command in it checked, rather than reading the
    constants directly, so a command introduced by composition is caught too.
    """
    from tokenjam.cli.cmd_statusline import format_status_line

    commands: list[str] = []
    driver_types = (None, "file_read", "search", "tool_output", "prompt",
                    "some_future_type")
    for driver_type in driver_types:
        for near_limit in (False, True):
            rendered = format_status_line(
                "Opus 4.8", 1_000_000, 95.0, "CLAUDE.md ×14",
                driver_type=driver_type, near_limit=near_limit,
            )
            for command in advertised_commands(rendered):
                if command not in commands:
                    commands.append(command)

    assert "tj context" in commands, (
        "the statusline no longer points at any tj command; if that is "
        "deliberate, this guard should be deleted deliberately too"
    )
    for command in commands:
        assert_invocable(command)


def test_every_command_the_verbosity_finding_advertises_runs(capsys):
    """#782: the verbosity remedy told the user to measure with
    `tj optimize --validate`, which rejects verbosity. No test rendered this
    card, so the guard never saw the string."""
    from tokenjam.cli.cmd_optimize import _render_verbosity
    from tokenjam.core.optimize.analyzers.output_verbosity import (
        VerbosityCandidate,
        VerbosityFinding,
    )

    finding = VerbosityFinding(
        candidates=[VerbosityCandidate(
            session_id="sess-loud-0001", agent_id="support-bot", model="m",
            task_shape=[], cohort_sessions=8, output_tokens=8000,
            baseline_output_tokens=600, over_baseline_tokens=7400,
            over_baseline_multiple=13.3, output_input_ratio=2.1,
            recoverable_usd=0.11,
        )],
        total_candidates=1, sessions_examined=9, cohorts_examined=1,
        suggested_max_tokens=620,
    )
    _render_verbosity(finding, pricing_mode="api", marker="①")
    # The remedy is one long line that Rich wraps at the runner's width, so
    # the command can straddle a line break: collapse the wrapping first.
    rendered = " ".join(capsys.readouterr().out.split())

    commands = advertised_commands(rendered)
    assert commands, rendered
    for command in commands:
        assert_invocable(command)
    assert "tj optimize verbosity" in commands


@pytest.mark.parametrize("command", [
    "tj status -v",
    "tj -v status",
    "tj status --agent <id>",
    "tj optimize -v",
    "tj -v optimize",
    "tj cost --group-by session",
    "tj optimize <analyzer>",
    "tj optimize <analyzer> --expand",
    "tj relearn cost-proposals",
])
def test_both_verbose_positions_and_every_drill_down_parse(command):
    """`-v` is accepted on the group AND on the subcommand, so whichever the
    user types works. Both are booleans meaning the same thing; the command
    ORs them, so there is no precedence question."""
    assert_invocable(command)


def test_every_command_the_shipped_finding_advertises_runs(capsys):
    """The Shipped card points at the largest unshipped sessions with a
    command; a capped list is only defensible if that command runs."""
    from tokenjam.cli.cmd_optimize import _render_shipped
    from tokenjam.core.optimize.analyzers.shipped import ShippedFinding

    finding = ShippedFinding(
        window_days=30.0, sessions_total=3, sessions_shipped=1, sessions_unshipped=2,
        cost_shipped_usd=1.0, cost_unshipped_usd=4.0, coverage=0.5,
        top_unshipped=[{"session_id": "abcdef12-0000", "cost_usd": 3.0, "started_at": None,
                        "repo": "Acme/widgets", "branch": "main", "state": "unshipped"}],
    )
    _render_shipped(finding, pricing_mode="api")
    rendered = capsys.readouterr().out
    commands = advertised_commands(rendered)
    assert "tj session-story --session <session_id>" in commands, rendered
    for command in commands:
        assert_invocable(command)
