"""
`tj tokenmaxx` — the shareable quota/efficiency card.

Designed as a screenshottable artifact for social posts ("quota Wrapped"),
reframed for June-2026 sentiment: the cultural tide turned from *tokenmaxxing*
(brag about spend) to *tokenminimizing* (brag about efficiency). A spend-brag
card now repels; an efficiency/quota card aligns — and it's quota-native, so it
works for the subscription majority who have no dollar spend at all.

The card leads with the **context-composition** headline from the #4 diagnostic:
what fraction of your quota went to *overhead* (re-reading history, CLAUDE.md,
accumulated tool output) versus *real work* (uncached input + output). The hook
is "how lean is your context?"; the payoff is "here's what you reclaimed and how
to reclaim more (`tj context` / `tj optimize`)".

Framing is quota-native (mirrors `tj quota-audit`, #5): the headline is always a
token share / "% of cycle tokens"; dollar figures are demoted to a secondary
API-only line and suppressed for subscription / local / unknown plans. No dollar
spend-brag for subscription users.

Honesty discipline (CLAUDE.md Rule 14): the efficiency number is a *measured*
token share, never a guaranteed saving. Re-read tokens are real billed quota
(cache reads at a reduced rate, not free).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import click

from tokenjam.cli.data_access import resolve_data_access
from tokenjam.cli.json_option import json_option, resolve_output_json
from tokenjam.cli.tj_status import TjCommand
from tokenjam.core.context_diagnostic import ContextDiagnostic
from tokenjam.core.framing import Framing
from tokenjam.utils.formatting import console, format_tokens
from tokenjam.utils.time_parse import parse_since


# Efficiency-tier table — keyed on the *overhead* (re-read) share of the
# window, low-to-high. Lower overhead = leaner context = the thing to brag
# about in the tokenminimizing era. The labels celebrate efficiency, not spend.
# Order matters: classify walks low overhead → high overhead; first match wins.
@dataclass(frozen=True)
class Tier:
    max_overhead: float  # upper bound (inclusive) of re-read share for this tier
    label: str
    emoji: str
    quip: str


# Boundaries chosen against the diagnostic's HIGH_REREAD_SHARE = 0.80 signal:
# steady-state CC turns drift well past 80% overhead once history + CLAUDE.md
# grow, so the leaner bands are the achievement.
_TIERS: list[Tier] = [
    Tier(0.30, "TokenMinimizer",   "🧘", "Surgical context. Teach the rest of us."),
    Tier(0.50, "LeanOperator",     "🌿", "Tight loop. Most of your quota does real work."),
    Tier(0.70, "SteadyState",      "⚖️",  "Normal drift. A `/compact` habit keeps it lean."),
    Tier(0.85, "ContextHeavy",     "🪨", "Overhead is winning. Run `tj context`."),
    Tier(1.01, "QuotaSink",        "🕳️",  "Re-reading is eating your quota. Run `tj context`."),
]


def _classify(overhead_share: float) -> Tier:
    """Pick an efficiency tier from the overhead (re-read) share.

    Walks tiers lean → heavy; the first tier whose ``max_overhead`` the share
    falls at or below wins. The final tier's bound is >1.0 so every share lands.
    """
    for tier in _TIERS:
        if overhead_share <= tier.max_overhead:
            return tier
    return _TIERS[-1]


@click.command("tokenmaxx", cls=TjCommand, status_message="Building your efficiency card…")
@click.option("--agent", default=None, help="Filter to a specific agent_id.")
@click.option("--since", default="30d", help="Window for analysis (default 30d).")
@click.option("--weekly", is_flag=True,
              help="Weekly 'quota Wrapped' recap mode (last 7 days, recap copy).")
@json_option
@click.pass_context
def cmd_tokenmaxx(ctx: click.Context, agent: str | None, since: str,
                  weekly: bool, output_json_flag: bool) -> None:
    """Your shareable efficiency card."""
    output_json = resolve_output_json(ctx, output_json_flag)
    db = ctx.obj.get("db")
    config = ctx.obj.get("config")
    agent = agent or ctx.obj.get("agent")
    if db is None or config is None:
        raise click.ClickException("tokenmaxx requires a database connection.")

    # --weekly is a recap preset: a 7-day window with recap framing. An explicit
    # --since still wins if the user narrows it themselves.
    if weekly and since == "30d":
        since = "7d"

    # Validate the window up-front so the direct and serve paths give the same
    # error message.
    try:
        parse_since(since)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="'--since'") from exc

    # One seam, two backends: a direct DuckDB connection when no daemon runs,
    # else the compute routed through the running `tj serve` (which holds the DB
    # write lock). No `hasattr(db, "conn")` sniffing — the seam owns that choice.
    data = resolve_data_access(ctx)
    diag, framing = data.context_diagnostic(since=since, agent_id=agent)

    overhead_share = diag.quota_weighted_reread_share
    work_share = diag.quota_weighted_work_share
    tier = _classify(overhead_share)

    if output_json:
        raw_work_share = (
            diag.total_work_tokens / diag.total_tokens if diag.total_tokens else 0.0
        )
        click.echo(json.dumps({
            "since": since,
            "weekly": weekly,
            "sessions": diag.sessions,
            "turns": diag.turns,
            "overhead_share": round(overhead_share, 4),
            "work_share": round(work_share, 4),
            "raw_reread_share": round(diag.reread_share, 4),
            "raw_work_share": round(raw_work_share, 4),
            "total_reread_tokens": diag.total_reread_tokens,
            "total_work_tokens": diag.total_work_tokens,
            "total_tokens": diag.total_tokens,
            "compact_candidate_sessions": diag.compact_candidate_sessions,
            "compact_candidate_reread_tokens": diag.compact_candidate_reread_tokens,
            "compact_candidate_reread_share": round(
                diag.compact_candidate_reread_share, 4
            ),
            "compact_candidate_totals_partial": diag.compact_candidate_totals_partial,
            "tier": tier.label,
            "tier_emoji": tier.emoji,
            "tier_quip": tier.quip,
            "plan_tier": framing.plan_tier,
            "pricing_mode": framing.pricing_mode,
            "plan_label": framing.plan_label,
        }, default=str))
        return

    _render(
        diag=diag, framing=framing, tier=tier,
        overhead_share=overhead_share, work_share=work_share,
        since=since, weekly=weekly,
    )


# ───────────────────────────── helpers ────────────────────────────────────

def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


# ───────────────────────────── rendering ──────────────────────────────────

def _render(
    *, diag: ContextDiagnostic, framing: Framing, tier: Tier,
    overhead_share: float, work_share: float, since: str, weekly: bool,
) -> None:
    """
    Big-headline render. A clean PNG-screenshot artifact: a bordered Panel with
    the efficiency tier callout up top, the overhead-vs-work composition in the
    middle, the reclaimed figure, and the action line at the bottom. The share
    prompt sits OUTSIDE the panel. Readable without any surrounding context.
    """
    if not diag.has_data:
        console.print(
            "\n[yellow]No Claude Code turns found in this window.[/yellow]\n"
            "[dim]Run [bold]tj onboard --claude-code[/bold] to ingest your "
            "existing Claude Code sessions, then re-run "
            "[bold]tj tokenmaxx[/bold].[/dim]\n"
        )
        return

    from rich.align import Align
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    window_label = "this week" if weekly else f"last {since}"

    # ── Tier callout — the headline + a non-dim quip with `tj context` /
    #    `tj optimize` recolored green-bold where they appear. ──
    headline = Text()
    headline.append(f"{tier.emoji} ", style="")
    headline.append("You're a ", style="bold")
    headline.append(tier.label, style="bold")
    headline.append(".", style="bold")

    quip_text = _highlight_commands(tier.quip)

    # ── Composition block — overhead vs real work, quota-weighted. ──
    # Headline percentages are quota-weighted (cache reads discounted, output
    # weighted heavier); raw token-count shares appear only inside the dim
    # parenthetical under an explicit "raw tokens" label.
    raw_work_share = (
        diag.total_work_tokens / diag.total_tokens if diag.total_tokens else 0.0
    )
    body = Text()
    body.append(f"{_pct(overhead_share)} ", style="bold red")
    body.append("of your quota went to ")
    body.append("overhead", style="bold")
    body.append(
        f" — re-reading history, CLAUDE.md, tool output "
        f"({format_tokens(diag.total_reread_tokens)} cache reads, "
        f"{_pct(diag.reread_share)} raw tokens).",
        style="dim",
    )
    body.append("\n")
    body.append(f"{_pct(work_share)} ", style="bold green")
    body.append("did ")
    body.append("real work", style="bold")
    body.append(
        f" — uncached input + output "
        f"({format_tokens(diag.total_work_tokens)} tokens, "
        f"{_pct(raw_work_share)} raw tokens).",
        style="dim",
    )
    body.append(
        f"\n\nAcross {diag.sessions} sessions, {diag.turns} turns ({window_label}).",
        style="dim",
    )

    # Secondary implied-dollar calibration for API users ONLY — never the
    # headline, suppressed for subscription / local / unknown (mirrors #5).
    if framing.pricing_mode == "api" and diag.total_cost_usd > 0:
        body.append("\nImplied API value: ", style="dim")
        body.append(f"${diag.total_cost_usd:,.2f}", style="bold")
        body.append(" over the window (calibration only)", style="dim")

    # ── Action line — aggregate-only reclaim summary, never a guaranteed saving. ──
    action = Text("💡 ")
    n_compact = diag.compact_candidate_sessions
    if n_compact > 0:
        partial = diag.compact_candidate_totals_partial
        count_label = f"{n_compact}+" if partial else f"{n_compact}"
        share_label = (
            f"≥{_pct(diag.compact_candidate_reread_share)}"
            if partial else _pct(diag.compact_candidate_reread_share)
        )
        action.append(f"{count_label} of {diag.sessions}", style="bold")
        action.append(
            f" session{'s' if diag.sessions != 1 else ''} crossed the "
            f"compact threshold ("
        )
        action.append(share_label, style="bold")
        action.append(
            " of re-read tokens; only your live session can be compacted). "
            "Run "
        )
        action.append("tj context", style="bold green")
        action.append(" to see where to reclaim it.")
        if partial:
            action.append(
                " (Partial count — restart `tj serve` for full totals.)",
                style="dim yellow",
            )
    elif overhead_share >= 0.50:
        action.append("Run ")
        action.append("tj context", style="bold green")
        action.append(" to see exactly which files are re-read every session.")
    else:
        action.append("Lean context. Run ")
        action.append("tj optimize", style="bold green")
        action.append(" for the full savings report.")

    # ── Prove line — nudge to verify the savings hold, never "guaranteed". ──
    prove = Text("🔬 ")
    prove.append("Prove your savings hold: ", style="dim")
    prove.append("pip install tokenjam-bench", style="bold green")

    panel_body = Group(
        headline,
        Text(""),
        Align.left(quip_text),
        Text(""),
        body,
        Text(""),
        action,
        prove,
    )

    title = ("[bold]TokenJam Quota Wrapped — Weekly Recap[/bold]" if weekly
             else "[bold]TokenJam Quota / Efficiency Card[/bold]")
    console.print()
    console.print(Panel(
        panel_body,
        title=title,
        title_align="left",
        border_style="dim",
        padding=(1, 2),
    ))

    # Honesty caveat, below the panel. No billing-mode qualifier banner:
    # product decision, no differentiated messaging between subscription and
    # API users.
    console.print(f"  [dim]{diag.caveat}[/dim]")

    # Share prompt — outside the panel, teal, points at the brand handle.
    console.print(
        "  [cyan]Share your card: screenshot the above and tag "
        "[bold]@tokenjamdev[/bold][/cyan]"
    )
    console.print()


def _highlight_commands(quip: str):
    """Recolor backtick-wrapped `tj context` / `tj optimize` tokens green-bold.

    Rich doesn't auto-parse backticks, so we split on the known command tokens
    and re-style them. Any other backticked token is left as plain text.
    """
    from rich.text import Text

    text = Text()
    remaining = quip
    commands = ("`tj context`", "`tj optimize`", "`/compact`")
    while remaining:
        # Find the earliest command token in the remaining string.
        idx, hit = min(
            ((remaining.find(c), c) for c in commands if c in remaining),
            default=(-1, ""),
        )
        if idx < 0:
            text.append(remaining)
            break
        if idx:
            text.append(remaining[:idx])
        text.append(hit.strip("`"), style="bold green")
        remaining = remaining[idx + len(hit):]
    return text
