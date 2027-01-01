"""Exercise the loop and provider backfill commands at their Click boundary (#569)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from tokenjam.cli.main import cli
from tokenjam.core import loop
from tokenjam.core.config import TjConfig
from tokenjam.core.db import InMemoryBackend


@pytest.fixture
def db():
    backend = InMemoryBackend()
    yield backend
    backend.close()


@pytest.fixture
def invoke(db):
    runner = CliRunner()
    config = TjConfig(version="1")

    def run(*args):
        with patch("tokenjam.cli.main.load_config", return_value=config), \
             patch("tokenjam.cli.main.open_db", return_value=db):
            return runner.invoke(cli, list(args))

    return run


def _json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _record(record):
    """Compare the instant, independent of the DuckDB/session time zone."""
    return {**record, "created_at": datetime.fromisoformat(record["created_at"])}


def test_loop_annotations_scoped_to_session(invoke, db):
    note = loop.add_annotation(db, "session-1", note="check retry", verdict="bad")
    loop.add_annotation(db, "session-2", note="unrelated")
    payload = _json(invoke("--json", "loop", "annotations", "session-1"))
    assert payload["count"] == 1
    assert [_record(row) for row in payload["annotations"]] == [_record(note.to_dict())]
    assert _json(invoke("--json", "loop", "annotations", "missing")) == {
        "annotations": [], "count": 0,
    }


def test_loop_expect_passes_optional_arguments(invoke, db):
    payload = _json(invoke(
        "--json", "loop", "expect", "session-1", "--name", "no retries",
        "--desc", "one tool call", "--agent", "agent-1",
    ))
    stored = loop.get_expectation(db, payload["expectation_id"])
    assert _record(stored.to_dict()) == _record(payload)
    assert (stored.origin_session_id, stored.description, stored.agent_id) == (
        "session-1", "one tool call", "agent-1",
    )


def test_loop_expectations_lists_stored_cases(invoke, db):
    first = loop.create_expectation(db, name="first")
    second = loop.create_expectation(db, name="second")
    payload = _json(invoke("--json", "loop", "expectations"))
    assert payload["count"] == 2
    assert [_record(row) for row in payload["expectations"]] == [
        _record(second.to_dict()), _record(first.to_dict()),
    ]


def test_loop_record_records_outcome_and_note(invoke, db):
    case = loop.create_expectation(db, name="retry fix")
    payload = _json(invoke(
        "--json", "loop", "record", case.expectation_id, "session-2",
        "--outcome", "pass", "--note", "one call",
    ))
    runs = loop.list_expectation_runs(db, case.expectation_id)
    assert [_record(entry.to_dict()) for entry in runs] == [_record(payload)]
    assert (payload["session_id"], payload["outcome"], payload["note"]) == (
        "session-2", "pass", "one call",
    )


def test_loop_history_includes_only_requested_expectation(invoke, db):
    case = loop.create_expectation(db, name="retry fix")
    other = loop.create_expectation(db, name="other")
    first = loop.record_expectation_run(db, case.expectation_id, outcome="regress")
    second = loop.record_expectation_run(db, case.expectation_id, outcome="pass")
    loop.record_expectation_run(db, other.expectation_id, outcome="unknown")
    payload = _json(invoke("--json", "loop", "history", case.expectation_id))
    assert payload["run_count"] == 2
    assert _record(payload["expectation"]) == _record(case.to_dict())
    assert [_record(row) for row in payload["runs"]] == [
        _record(second.to_dict()), _record(first.to_dict()),
    ]


def test_loop_history_missing_case_is_click_error(invoke):
    result = invoke("loop", "history", "missing")
    assert result.exit_code == 1
    assert "Expectation missing not found" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("provider", ["langfuse", "helicone"])
def test_backfill_requires_exactly_one_source(invoke, provider, tmp_path):
    source = tmp_path / "example.json"
    source.write_text("[]", encoding="utf-8")
    with patch(f"tokenjam.cli.cmd_backfill.ingest_{provider}") as ingest:
        for args in ((), ("--source-file", str(source), "--source-url", "https://example.invalid")):
            result = invoke("backfill", provider, *args)
            assert result.exit_code == 2
            assert "Provide exactly one of --source-url or --source-file" in result.output
        ingest.assert_not_called()


@pytest.mark.parametrize("provider", ["langfuse", "helicone"])
def test_backfill_invalid_since_is_click_error(invoke, provider, tmp_path):
    source = tmp_path / "example.json"
    source.write_text("[]", encoding="utf-8")
    with patch(f"tokenjam.cli.cmd_backfill.ingest_{provider}") as ingest:
        result = invoke("backfill", provider, "--source-file", str(source), "--since", "not-a-date")
        assert result.exit_code == 2
        assert "--since" in result.output
        ingest.assert_not_called()


@pytest.mark.parametrize("provider", ["langfuse", "helicone"])
def test_backfill_adapter_failure_is_click_error(invoke, provider, tmp_path):
    source = tmp_path / "example.json"
    source.write_text("[]", encoding="utf-8")
    with patch(
        f"tokenjam.cli.cmd_backfill.ingest_{provider}",
        side_effect=RuntimeError("synthetic import failure"),
    ) as ingest:
        result = invoke("backfill", provider, "--source-file", str(source))
        assert result.exit_code == 1
        assert "synthetic import failure" in result.output
        assert isinstance(result.exception, SystemExit)
        ingest.assert_called_once()


@pytest.mark.parametrize("provider", ["langfuse", "helicone"])
def test_backfill_file_command_reports_ingestion_and_replay(invoke, provider):
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / f"{provider}_real_response.json"
    first = invoke("backfill", provider, "--source-file", str(fixture))
    assert first.exit_code == 0, first.output
    assert "wrote 4 new span(s); skipped 0" in first.output
    second = invoke("backfill", provider, "--source-file", str(fixture))
    assert second.exit_code == 0, second.output
    assert "wrote 0 new span(s); skipped 4" in second.output
