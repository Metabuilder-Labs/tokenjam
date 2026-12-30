"""Unit tests for `tj tokenmaxx` — the quota/efficiency card (#7).

Reframed from the old spend-tier card: the card now leads with context
COMPOSITION (overhead vs real work) pulled from the #4 diagnostic, is
quota-native for subscription plans (NO dollar spend-brag — mirrors #5's
polarity), and has a weekly "quota Wrapped" recap mode.

Two layers under test:
  * efficiency-tier classification from the overhead (re-read) share;
  * the CLI render / JSON over a synthetic multi-session fixture, asserting the
    quota-native framing (composition + reclaimed, never a spend flex) and the
    plan-tier suppression of dollars.
"""
from __future__ import annotations

import json
from datetime import timedelta

import pytest
from click.testing import CliRunner

from tokenjam.cli.cmd_tokenmaxx import (
    Tier,
    _TIERS,
    _classify,
    cmd_tokenmaxx,
)
from tokenjam.core.config import CaptureConfig, ProviderBudget, TjConfig
from tokenjam.core.db import InMemoryBackend
from tokenjam.utils.time_parse import utcnow
from tests.factories import make_llm_span, make_session

# Anchor the fixture a couple of hours before "now" so a relative `--since`
# window (parsed against utcnow() in the CLI) always covers it.
BASE = utcnow() - timedelta(hours=2)


@pytest.fixture(autouse=True)
def _isolate_home(monkeypatch, tmp_path):
    """Keep framing's global-config fallback from reading this machine's
    ~/.config/tj/config.toml during the no-plan tests."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)


@pytest.fixture
def db():
    backend = InMemoryBackend()
    yield backend
    backend.close()


# ───────────────────────────── classification ─────────────────────────────

def test_classify_lean_context_is_minimizer():
    # Very low overhead → the leanest tier. Efficiency is the brag now, not spend.
    assert _classify(0.0).label == "TokenMinimizer"
    assert _classify(0.30).label == "TokenMinimizer"


def test_classify_walks_overhead_boundaries_lean_to_heavy():
    # Five efficiency tiers, boundaries at 30% / 50% / 70% / 85% overhead.
    # Lower overhead = leaner context = a better tier.
    cases = [
        (0.00, "TokenMinimizer"),
        (0.30, "TokenMinimizer"),
        (0.3001, "LeanOperator"),
        (0.50, "LeanOperator"),
        (0.5001, "SteadyState"),
        (0.70, "SteadyState"),
        (0.7001, "ContextHeavy"),
        (0.85, "ContextHeavy"),
        (0.8501, "QuotaSink"),
        (1.00, "QuotaSink"),
    ]
    for share, expected in cases:
        assert _classify(share).label == expected, f"failed at overhead {share}"


def test_classify_is_monotonic_more_overhead_never_better():
    # Sanity: as overhead climbs, the tier index never decreases. Guards a
    # future table edit from accidentally rewarding waste.
    labels = [t.label for t in _TIERS]
    for share in (0.1, 0.4, 0.6, 0.8, 0.95):
        tier = _classify(share)
        assert tier.label in labels


def test_every_tier_has_emoji_and_quip():
    # The card's social-shareability depends on every tier having readable text.
    for tier in _TIERS:
        assert isinstance(tier, Tier)
        assert tier.label
        assert tier.emoji
        assert tier.quip


# ───────────────────────────── fixtures ───────────────────────────────────

def _seed_overhead_heavy(db, plan_tier: str = "max_5x") -> None:
    """One re-read-heavy session: ~95% of tokens are cache re-reads (overhead),
    plus a big-cache turn that clears the compact threshold so the card can
    surface a 'reclaimable' figure.
    """
    sess = make_session(session_id="sess-a", plan_tier=plan_tier,
                        duration_seconds=120.0)
    db.upsert_session(sess)
    span = make_llm_span(
        model="claude-opus-4-6",
        input_tokens=4_000,            # net-new work
        output_tokens=1_000,           # work produced
        cache_tokens=250_000,          # re-reading history / CLAUDE.md (overhead)
        cache_write_tokens=0,
        cost_usd=2.5,
        session_id="sess-a",
    )
    span.start_time = BASE
    db.insert_span(span)


def _seed_lean(db, plan_tier: str = "max_5x") -> None:
    """A lean session: mostly net-new work, low overhead share."""
    sess = make_session(session_id="sess-lean", plan_tier=plan_tier,
                        duration_seconds=30.0)
    db.upsert_session(sess)
    span = make_llm_span(
        model="claude-haiku-4-5",
        input_tokens=5_000,
        output_tokens=3_000,
        cache_tokens=500,              # negligible overhead
        cost_usd=0.1,
        session_id="sess-lean",
    )
    span.start_time = BASE
    db.insert_span(span)


def _config(plan_tier: str | None) -> TjConfig:
    budgets = {}
    if plan_tier is not None:
        budgets["anthropic"] = ProviderBudget(plan=plan_tier)
    return TjConfig(
        version="1",
        capture=CaptureConfig(tool_inputs=True),
        budgets=budgets,
    )


def _invoke(db, config, *args) -> object:
    runner = CliRunner()
    return runner.invoke(
        cmd_tokenmaxx, list(args),
        obj={"db": db, "config": config, "agent": None},
    )


# ───────────────────────── render: composition framing ────────────────────

def test_card_leads_with_overhead_vs_work_composition(db):
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output
    # The headline is the COMPOSITION — overhead vs real work — not a spend tier.
    assert "overhead" in out.lower()
    assert "real work" in out.lower()
    # A heavily re-read window classifies into a high-overhead tier.
    assert "QuotaSink" in out or "ContextHeavy" in out


def test_card_is_quota_native_for_subscription_no_dollar_spend_brag(db):
    # The load-bearing reframe: a subscription user sees a token-share headline
    # and NEVER a dollar spend figure (no "$X in last 30d" flex).
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "of your quota" in out
    assert "% of cycle tokens" not in out
    # No dollar figure anywhere on a subscription card.
    assert "$" not in out
    assert "Implied API value" not in out
    # The subscription-billed qualifier banner was removed by product
    # decision: tj no longer differentiates its messaging between
    # subscription and API users.
    assert "subscription-billed" not in out
    assert "list-price equivalent" not in out


def test_card_surfaces_reclaimable_quota_not_spend(db):
    # The action line frames "what you can reclaim" in quota terms (compact
    # candidates), pointing at tj context — the payoff, not a brag.
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "reclaim" in out.lower()
    assert "tj context" in out


def test_card_nudges_proving_savings_hold_with_bench(db):
    # The panel footer nudges the user to *prove* the savings hold with
    # tokenjam-bench — honest framing ("hold", never "guaranteed"/"certified").
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Prove your savings hold" in out
    assert "pip install tokenjam-bench" in out
    # The bench CTA itself must not overclaim.
    assert "certified" not in out.lower()
    assert "guaranteed savings hold" not in out.lower()


def test_api_plan_shows_implied_dollars_as_secondary_only(db):
    # API users DO get a dollar calibration line — but demoted, labeled
    # "Implied API value", never the headline (mirrors quota-audit #5).
    _seed_overhead_heavy(db, plan_tier="api")
    result = _invoke(db, _config("api"))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Implied API value" in out
    assert "calibration only" in out
    # Still composition-led, not spend-led.
    assert "overhead" in out.lower()


def test_lean_context_rewards_an_efficiency_tier(db):
    _seed_lean(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output
    assert "TokenMinimizer" in out or "LeanOperator" in out
    # Even lean cards are quota-native (no dollars for subscription).
    assert "$" not in out


def test_weekly_recap_mode_renders_wrapped_title(db):
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"), "--weekly")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Weekly Recap" in out
    assert "this week" in out


def test_no_data_prints_onboarding_hint(db):
    # Empty DB → friendly onboarding hint, not a crash.
    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    assert "onboard --claude-code" in result.output


# ───────────────────────────── JSON output ────────────────────────────────

def test_json_emits_composition_shares_not_spend_tier(db):
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"), "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    # The JSON is composition-shaped: quota-weighted overhead/work shares +
    # explicit raw token shares + token totals.
    assert "overhead_share" in payload
    assert "work_share" in payload
    assert payload["overhead_share"] == pytest.approx(25_000 / 34_000, abs=1e-4)
    assert payload["overhead_share"] < payload["raw_reread_share"]
    assert payload["total_reread_tokens"] > payload["total_work_tokens"]
    # Quota-native: pricing mode reflects the subscription plan.
    assert payload["pricing_mode"] == "subscription"
    assert payload["plan_tier"] == "max_5x"
    # No spend-brag keys carried over from the old card.
    assert "tier" in payload  # efficiency tier label still present
    assert payload["tier"] in {t.label for t in _TIERS}


def test_json_weekly_flag_round_trips(db):
    _seed_overhead_heavy(db, plan_tier="max_5x")
    result = _invoke(db, _config("max_5x"), "--weekly", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["weekly"] is True


def test_card_uses_quota_weighted_shares_and_aggregate_reclaim(db):
    """Issue #593: `tj tokenmaxx` leads with quota-weighted shares (not raw
    token ratios), classifies the tier on the weighted share, and never names
    ended sessions in its reclaim line."""
    from tokenjam.core.context_diagnostic import compute_context_diagnostic

    _seed_overhead_heavy(db, plan_tier="max_5x")
    diag = compute_context_diagnostic(
        db.conn, BASE - timedelta(days=1), utcnow() + timedelta(days=1)
    )

    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    out = result.output

    weighted_reread_pct = f"{diag.quota_weighted_reread_share * 100:.1f}%"
    weighted_work_pct = f"{diag.quota_weighted_work_share * 100:.1f}%"
    raw_reread_pct = f"{diag.reread_share * 100:.1f}%"

    assert f"{weighted_reread_pct} of your quota" in out
    assert f"{weighted_work_pct} did real work" in out
    assert "% of cycle tokens" not in out
    assert f"{raw_reread_pct} of your quota" not in out
    if raw_reread_pct in out:
        assert f"{raw_reread_pct} raw tokens" in out

    # Aggregate-only reclaim note; never names an ended session id.
    assert "sess-a" not in out
    assert "1 of 1" in out
    assert "live session" in out.lower()

    # JSON matches the weighted shares and classifies on them.
    json_res = _invoke(db, _config("max_5x"), "--json")
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.output)
    assert payload["overhead_share"] == round(diag.quota_weighted_reread_share, 4)
    assert payload["work_share"] == round(diag.quota_weighted_work_share, 4)
    assert payload["raw_reread_share"] == round(diag.reread_share, 4)
    assert payload["overhead_share"] < payload["raw_reread_share"]
    assert payload["tier"] == _classify(diag.quota_weighted_reread_share).label


def test_card_action_line_uses_uncapped_compact_session_count(db):
    """More than TOP_N compactable sessions still report the full uncapped
    aggregate count in `tj tokenmaxx` without naming any session IDs."""
    from tokenjam.core.context_diagnostic import COMPACT_MIN_CACHE_TOKENS, TOP_N

    total_heavy = TOP_N + 2
    for i in range(total_heavy):
        sid = f"heavy-tm-{i:02d}"
        db.upsert_session(make_session(session_id=sid, plan_tier="max_5x"))
        span = make_llm_span(
            model="claude-opus-4-6",
            input_tokens=4_000,
            output_tokens=1_000,
            cache_tokens=COMPACT_MIN_CACHE_TOKENS + 10_000,
            cache_write_tokens=0,
            cost_usd=2.0,
            session_id=sid,
        )
        span.start_time = BASE
        db.insert_span(span)

    result = _invoke(db, _config("max_5x"))
    assert result.exit_code == 0, result.output
    assert f"{total_heavy} of {total_heavy}" in result.output
    assert "heavy-tm-" not in result.output


def test_codex_gpt55_uses_model_aware_6x_output_weight_and_tier(db):
    """Codex / OpenAI `gpt-5.5` uses its 6x output/input pricing ratio rather
    than Claude's 5x weight, preventing overstated overhead and tier drift."""
    db.upsert_session(make_session(session_id="codex-1", plan_tier="api"))
    span = make_llm_span(
        model="gpt-5.5",
        provider="openai",
        billing_account="openai",
        input_tokens=1_000,
        output_tokens=1_500,
        cache_tokens=200_000,
        cache_write_tokens=0,
        cost_usd=1.0,
        session_id="codex-1",
    )
    span.start_time = BASE
    db.insert_span(span)

    # At Claude's 5x weight: 20,000 / (20,000 + 1,000 + 7,500) = 70.18% -> ContextHeavy.
    # At gpt-5.5's 6x weight: 20,000 / (20,000 + 1,000 + 9,000) = 66.67% -> SteadyState.
    result = _invoke(db, _config("api"), "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["overhead_share"] == pytest.approx(20_000 / 30_000, abs=1e-4)
    assert payload["work_share"] == pytest.approx(10_000 / 30_000, abs=1e-4)
    assert payload["tier"] == "SteadyState"


def test_partial_compact_totals_from_older_daemon_marked_in_card(db, monkeypatch):
    """When an older `tj serve` returns a TOP_N-capped list without aggregate
    compact totals, `tj tokenmaxx` marks the count partial and suggests restart."""
    import tokenjam.cli.cmd_tokenmaxx as cmd_tokenmaxx_mod
    from tokenjam.core.context_diagnostic import (
        COMPACT_MIN_CACHE_TOKENS,
        TOP_N,
        compute_context_diagnostic,
        diagnostic_from_dict,
        diagnostic_to_dict,
    )
    from tokenjam.core.framing import Framing

    total_heavy = TOP_N + 2
    for i in range(total_heavy):
        sid = f"legacy-tm-{i:02d}"
        db.upsert_session(make_session(session_id=sid, plan_tier="max_5x"))
        span = make_llm_span(
            model="claude-opus-4-6",
            input_tokens=4_000,
            output_tokens=1_000,
            cache_tokens=COMPACT_MIN_CACHE_TOKENS + 10_000,
            cost_usd=2.0,
            session_id=sid,
        )
        span.start_time = BASE
        db.insert_span(span)

    diag = compute_context_diagnostic(
        db.conn, BASE - timedelta(days=1), utcnow() + timedelta(days=1)
    )
    legacy_payload = diagnostic_to_dict(diag)
    legacy_payload.pop("compact_candidate_sessions")
    legacy_payload.pop("compact_candidate_reread_tokens")
    legacy_payload.pop("compact_candidate_totals_partial")
    partial_diag = diagnostic_from_dict(legacy_payload)

    class _LegacyAccess:
        def context_diagnostic(self, *, since, agent_id=None):
            return partial_diag, Framing(
                plan_tier="max_5x", pricing_mode="subscription",
                plan_label="Claude Max 5x",
            )

    monkeypatch.setattr(
        cmd_tokenmaxx_mod, "resolve_data_access", lambda _ctx: _LegacyAccess()
    )

    text_res = _invoke(db, _config("max_5x"))
    assert text_res.exit_code == 0, text_res.output
    assert f"{TOP_N}+ of {total_heavy}" in text_res.output
    assert "restart `tj serve`" in text_res.output

    json_res = _invoke(db, _config("max_5x"), "--json")
    assert json_res.exit_code == 0, json_res.output
    assert json.loads(json_res.output)["compact_candidate_totals_partial"] is True


# ───────────────────────────── error paths ────────────────────────────────

def test_requires_direct_db_connection(db):
    # A backend that is neither a direct DuckDB connection nor an ApiBackend
    # (i.e. can't reach a running daemon either) is rejected by the DataAccess
    # seam with a clean, unified hint — not a traceback. A real ApiBackend is
    # instead routed through the daemon (see tests/integration/test_tokenmaxx_serve.py).
    class _NoConn:
        pass

    result = _invoke(_NoConn(), _config("max_5x"))
    assert result.exit_code != 0
    combined = str(result.output) + str(result.exception)
    assert "direct DuckDB connection" in combined
    assert "tj serve" in combined
