"""``tj context`` — the context-cost diagnostic over Claude Code sessions.

The validated Claude-Code wedge (issue #4). Renders the pure-logic diagnostic
from :mod:`tokenjam.core.context_diagnostic` as a screenshottable terminal card:

  * per-turn context composition — what share of each turn is *re-reading* prior
    context (cache reads: conversation history, CLAUDE.md, accumulated tool
    output) vs. *net-new work*;
  * recurring inclusions — the same file re-read across many sessions, each with
    a concrete ``@file`` / CLAUDE.md structural fix (capture-gated);
  * compact candidates — sessions where a ``/compact`` reclaims the most quota.

Headline numbers are framed in QUOTA terms for subscription (Pro / Max) users —
token-share and "% of cycle" via :mod:`tokenjam.core.framing` (the single source
of truth for plan-tier-aware rendering). Dollars are a secondary calibration
signal for API users, never the headline.

Needs the raw ``attributes`` column for recurring-inclusion detection, which
the API shim does not expose row-by-row. When ``tj serve`` holds the DuckDB
write lock, the diagnostic is instead computed **server-side** (the daemon owns
the direct connection) and fetched over the ``/api/v1/context`` shim, so this
launch-hero command renders with the daemon up rather than telling the user to
stop it (#63).
"""
from __future__ import annotations

import json
from typing import Any

import click

from tokenjam.cli.data_access import resolve_data_access
from tokenjam.cli.json_option import json_option, resolve_output_json
from tokenjam.cli.tj_status import TjCommand
from tokenjam.core.context_diagnostic import (
    INCLUSION_FILE_READ,
    INCLUSION_PROMPT,
    INCLUSION_SEARCH,
    INCLUSION_TOOL_OUTPUT,
    ContextDiagnostic,
    diagnostic_to_dict,
)
from tokenjam.core.framing import Framing
from tokenjam.utils.formatting import console, format_tokens
from tokenjam.utils.time_parse import parse_since

# Short tags shown before each recurring inclusion so the kind is obvious.
_INCLUSION_LABELS = {
    INCLUSION_FILE_READ: "file",
    INCLUSION_SEARCH: "search",
    INCLUSION_PROMPT: "prompt",
    INCLUSION_TOOL_OUTPUT: "output",
}


@click.command("context", cls=TjCommand, status_message="Computing context composition…")
@click.option("--agent", default=None, help="Filter to a specific agent_id.")
@click.option("--since", default="30d",
              help="Window for analysis (e.g. 7d, 30d, 2026-03-01). Default 30d.")
@json_option
@click.pass_context
def cmd_context(ctx: click.Context, agent: str | None, since: str,
                output_json_flag: bool) -> None:
    """See where your Claude Code quota goes."""
    output_json = resolve_output_json(ctx, output_json_flag)
    db = ctx.obj.get("db")
    config = ctx.obj.get("config")
    agent = agent or ctx.obj.get("agent")
    if db is None or config is None:
        raise click.ClickException("context requires a database connection.")

    # Validate the window up-front so the direct and serve paths give the same
    # error message.
    try:
        parse_since(since)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="'--since'") from exc

    # One seam, two backends. The diagnostic needs the raw `attributes` column,
    # which the read-only shim can't expose row-by-row, and DuckDB won't open a
    # concurrent read-only connection alongside the `tj serve` writer. So when
    # the daemon holds the lock the compute is routed through it (it owns the
    # connection) rather than refusing to run on the exact command the launch
    # drives people to. No `hasattr(db, "conn")` sniffing here — the seam owns
    # the direct-vs-serve choice.
    data = resolve_data_access(ctx)
    diag, framing = data.context_diagnostic(since=since, agent_id=agent)

    if output_json:
        payload = diagnostic_to_dict(diag)
        payload["framing"] = framing.to_dict()
        click.echo(json.dumps(payload, default=str))
        return

    _render(diag, framing, since=since)


# ───────────────────────────── rendering ──────────────────────────────────

def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _render(diag: ContextDiagnostic, framing: Framing, *, since: str) -> None:
    from rich.align import Align
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    if not diag.has_data:
        console.print(
            "\n[yellow]No Claude Code turns found in this window.[/yellow]\n"
            "[dim]Run [bold]tj onboard --claude-code[/bold] to ingest your "
            "existing sessions, then re-run [bold]tj context[/bold].[/dim]\n"
        )
        return

    # ── Headline: the re-read-vs-work composition, quota-framed. ──
    headline = Text()
    headline.append("Context composition", style="bold")
    headline.append(f"  ·  {diag.sessions} sessions, {diag.turns} turns "
                    f"(last {since})", style="dim")

    # Prose pair leads with quota-weighted shares (cache reads discounted,
    # output weighted heavier); raw token-count ratios appear only inside the
    # dim parenthetical under an explicit "raw tokens" label.
    reread = Text()
    reread.append(f"{_pct(diag.quota_weighted_reread_share)} ", style="bold")
    reread.append("of your quota went to ", style="")
    reread.append("re-reading context", style="bold")
    reread.append(
        f" — history, CLAUDE.md, tool output "
        f"({format_tokens(diag.total_reread_tokens)} cache reads, "
        f"{_pct(diag.reread_share)} raw tokens)",
        style="dim",
    )

    work = Text()
    raw_work_share = (
        diag.total_work_tokens / diag.total_tokens if diag.total_tokens else 0.0
    )
    work.append(f"{_pct(diag.quota_weighted_work_share)} ", style="bold")
    work.append("went to ", style="")
    work.append("net-new work", style="bold")
    work.append(
        f" — uncached input + output "
        f"({format_tokens(diag.total_work_tokens)} tokens, "
        f"{_pct(raw_work_share)} raw tokens)",
        style="dim",
    )

    breakdown = Text()
    # Named overhead source: prompt-cache MISS (cache-creation), #11 — the one
    # figure not already stated in the prose pair. Shown only when present so
    # default/zero-cache-write output stays clean.
    if diag.total_cache_miss_tokens > 0:
        breakdown.append("Cache-miss: ", style="dim")
        breakdown.append(
            f"{_pct(diag.quota_weighted_cache_miss_share)} of your quota",
            style="warn",
        )
        breakdown.append(
            f"  ({format_tokens(diag.total_cache_miss_tokens)} cache writes, "
            f"{_pct(diag.cache_miss_share)} raw tokens, billed at a premium)",
            style="dim",
        )

    # Secondary: implied dollars for API users / calibration. Never headline.
    if framing.pricing_mode in ("api", "unknown") and diag.total_cost_usd > 0:
        if breakdown.plain:
            breakdown.append("\n")
        breakdown.append("Implied $: ", style="dim")
        breakdown.append(f"${diag.total_cost_usd:,.2f}", style="bold")
        breakdown.append(" over the window", style="dim")

    # The breakdown block may be empty now (no cache-miss, no implied-$ line),
    # in which case it is left out entirely rather than rendering a blank row.
    sections: list[Any] = [headline, Text(""), reread, work]
    if breakdown.plain:
        sections.append(breakdown)

    # ── Recurring inclusions (capture-gated, multi-kind). ──
    sections.append(Text(""))
    any_capture = (
        diag.tool_inputs_captured
        or diag.prompts_captured
        or diag.tool_outputs_captured
    )
    if diag.recurring:
        # State the shared structural instruction ONCE as the section intro,
        # then list each file compactly with just its `@path` reference + counts
        # — the path is printed once per file, never repeated inside a per-item
        # fix sentence (#673).
        rec_header = Text("Recurring inclusions", style="bold")
        rec_header.append(
            " — reference these as `@path` (or add to CLAUDE.md) instead of "
            "re-reading them every session:", style="dim")
        sections.append(rec_header)
        for r in diag.recurring[:5]:
            line = Text("  · ", style="dim")
            line.append(f"[{_INCLUSION_LABELS.get(r.inclusion_type, 'repeat')}] ",
                        style="dim")
            line.append(f"@{r.target}", style="accent")
            line.append(f"  ×{r.occurrences} ({r.sessions} sessions)",
                        style="dim")
            sections.append(line)
    elif not any_capture:
        sections.append(Text("Recurring inclusions", style="bold"))
        sections.append(Align.left(Text(
            "  Needs content capture (`[capture] tool_inputs / prompts / "
            "tool_outputs = true`) — see note below.",
            style="dim yellow",
        )))
    else:
        sections.append(Text("Recurring inclusions", style="bold"))
        sections.append(Align.left(Text(
            "  None recurring across enough sessions/turns yet.", style="dim",
        )))

    # ── Compact candidates (aggregate-only; never names ended sessions). ──
    sections.append(Text(""))
    comp_header = Text("Compact candidates", style="bold")
    sections.append(comp_header)
    n_compact = diag.compact_candidate_sessions
    if n_compact > 0:
        partial = diag.compact_candidate_totals_partial
        count_label = f"{n_compact}+" if partial else f"{n_compact}"
        share_label = (
            f"≥{_pct(diag.compact_candidate_reread_share)}"
            if partial else _pct(diag.compact_candidate_reread_share)
        )
        line = Text("  ")
        line.append(f"{count_label} of {diag.sessions}", style="bold")
        line.append(
            f" analyzed session{'s' if diag.sessions != 1 else ''} "
            f"crossed the compact threshold — "
        )
        line.append(share_label, style="bold")
        line.append(
            f" of this window's re-read tokens "
            f"({format_tokens(diag.compact_candidate_reread_tokens)} cache reads).",
            style="dim",
        )
        sections.append(line)
        if partial:
            sections.append(Align.left(Text(
                "  Partial count from an older `tj serve` daemon — restart "
                "`tj serve` for full totals.",
                style="dim yellow",
            )))
        sections.append(Align.left(Text(
            "  Past sessions cannot be compacted — only your current live "
            "session is actionable (`/compact` mid-session or start fresh).",
            style="dim",
        )))
    else:
        sections.append(Align.left(Text(
            "  No session crossed the compact threshold.", style="dim",
        )))

    panel_body = Group(*sections)
    console.print()
    console.print(Panel(
        panel_body,
        title="[bold]TokenJam Context Diagnostic[/bold]",
        title_align="left",
        border_style="dim",
        padding=(1, 2),
    ))

    # Honesty caveat, below the panel. No billing-mode qualifier banner:
    # product decision, no differentiated messaging between subscription and
    # API users.
    console.print(f"  [dim]{diag.caveat}[/dim]")
    for note in diag.notes:
        console.print(f"  [yellow]Note:[/yellow] [dim]{note}[/dim]")
    console.print()
