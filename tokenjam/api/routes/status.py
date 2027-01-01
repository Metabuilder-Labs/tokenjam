"""GET /api/v1/status — agent status overview + session archive."""
from __future__ import annotations

from datetime import timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request

from tokenjam.api.deps import require_api_key
from tokenjam.core.alerts import agent_display_name, is_interactive_coding_agent
from tokenjam.core.repo_context import repo_name_from_url
from tokenjam.core.shipped import STATE_NO_REPO, shipped_states
from tokenjam.core.transcript import (
    resolve_projects_root,
    session_transcript_mtime,
)
from tokenjam.core.db import (
    _row_to_session,
    get_session_labels,
    sdk_service_series,
    session_active_seconds,
)
from tokenjam.core.framing import (
    PERSONAS,
    WindowSummary,
    compute_framing,
    plan_determination_mix,
)
from tokenjam.core.persona_scope import (
    persona_agent_clause,
    persona_scopes_population,
)
from tokenjam.core.models import (
    SESSION_IDLE_THRESHOLD,
    SESSION_STALE_THRESHOLD,
    TERMINAL_STATUSES,
    AlertFilters,
    SessionRecord,
)
from tokenjam.utils.time_parse import utcnow

router = APIRouter(dependencies=[Depends(require_api_key)])

# Max current (active/idle) tiles to surface per agent. Extra concurrent
# terminals beyond this are reported via the per-tile `overflow` count rather
# than silently dropped.
MAX_SESSION_TILES = 6
# How many archived (closed/stale) sessions to return, most-recent first.
ARCHIVE_LIMIT = 50
# Scan this many times ARCHIVE_LIMIT candidates so the 0-signal zombie filter
# can still surface up to ARCHIVE_LIMIT sessions that did real work.
ARCHIVE_CANDIDATE_FACTOR = 6

# --- SDK-services zone (non-interactive agents) -----------------------------
# An SDK service never "closes" — it just stops emitting telemetry. So its
# lifecycle is keyed on last-seen, not an explicit end:
#   live         : seen within LIVE_WINDOW           -> Prometheus panel
#   went_quiet   : silent for LIVE..QUIET_WINDOW     -> inactive list, amber
#                  (was steady, just stopped — possible outage)
#   long_dormant : silent beyond QUIET_WINDOW        -> inactive list, muted
# A silent service is ambiguous (decommissioned / idle / crashed), so the UI
# surfaces last-seen and flags the recently-quiet case for a human to check.
SDK_LIVE_WINDOW = SESSION_STALE_THRESHOLD          # 5 min
SDK_QUIET_WINDOW = timedelta(minutes=30)
# Only surface SDK services seen within this window at all (keeps the inactive
# list bounded; older services age out entirely).
SDK_DISCOVERY_WINDOW = timedelta(days=7)
SDK_SERVICES_LIMIT = 50
# Per-minute sparkline resolution for the live services panel.
SDK_SPARKLINE_SLOTS = 24
_SDK_STATE_RANK = {"live": 0, "went_quiet": 1, "long_dormant": 2}


def _session_label(
    session_id: str | None,
    instance_id: str | None,
    session_labels: dict[str, str],
    db_labels: dict[str, str] | None = None,
) -> str | None:
    """Human display name for a session's terminal.

    Priority: config [session_labels] exact match -> config prefix match ->
    DB rename (dashboard right-click -> POST /sessions/{id}/label) -> OTel
    service.instance.id (durable, set at launch) -> None (UI falls back to the
    short session id). The dashboard rename beats the ttys… instance id, but a
    config [session_labels] entry still wins over a rename.
    """
    if session_id and session_labels:
        if session_id in session_labels:
            return session_labels[session_id]
        for key, label in session_labels.items():
            if session_id.startswith(key):
                return label
    if db_labels and session_id and session_id in db_labels:
        return db_labels[session_id]
    return instance_id


def _idle_threshold(config) -> timedelta:
    """Configured idle window ([sessions] idle_minutes), else the default."""
    if config is not None:
        return timedelta(minutes=config.session_idle_minutes)
    return SESSION_IDLE_THRESHOLD


def _live_status(session, idle_threshold, projects_root) -> str:
    """`status_at`, rescued to 'active' when the session's Claude Code transcript
    is still being written (a fresh mtime), even if its backfilled spans went
    stale. Only sessions the span signal reads as idle/stale are checked, so the
    transcript stat is skipped for everything else (SDK sessions, active tiles).
    """
    base = session.status_at(idle_threshold)
    if base not in ("idle", "stale"):
        return base
    mtime = session_transcript_mtime(session.session_id, projects_root)
    return session.status_with_transcript_mtime(mtime, idle_threshold)


def _project_for(config, agent_id: str) -> str | None:
    """Server-side project fallback ([agents.<id>].project) for an agent."""
    if config is None:
        return None
    agent_cfg = config.agents.get(agent_id)
    return agent_cfg.project if agent_cfg else None


def _build_archive(
    db,
    config,
    session_labels: dict[str, str],
    idle_threshold: timedelta,
    cutoff,
    agent_id: str | None,
    db_labels: dict[str, str] | None = None,
    persona: str | None = None,
) -> list[dict]:
    """Terminal + stale sessions, most-recent first, capped at ARCHIVE_LIMIT.

    Terminal = TERMINAL_STATUSES: 'closed' (explicitly ended via
    /api/v1/sessions/close) or 'completed' (wrapped by a real session span, how
    backfilled Claude Code sessions land). Stale = an 'active' session whose
    last activity is older than the idle window (a zombie that was never
    explicitly closed).
    """
    if not hasattr(db, "conn"):
        return []

    params: list = list(TERMINAL_STATUSES)
    terminal_placeholders = ", ".join(f"${i}" for i in range(1, len(params) + 1))
    params.append(cutoff)
    clause = (
        f"status IN ({terminal_placeholders}) "
        f"OR (status = 'active' AND COALESCE(ended_at, started_at) <= ${len(params)})"
    )
    sql = f"SELECT * FROM sessions WHERE ({clause})"
    if agent_id:
        params.append(agent_id)
        sql += f" AND agent_id = ${len(params)}"
    # SAME persona scope as `_count_archived` and as the live tiles above it.
    # `archived` is published beside `archived_total` as "latest N of TOTAL", so
    # the two have to cover one population — and both have to cover the same one
    # the tiles do, or the page shows a filtered present beside an unfiltered
    # past.
    persona_clause = persona_agent_clause(persona)
    if persona_clause:
        sql += f" AND {persona_clause}"
    # Fetch more candidates than we return: 0-signal zombie terminals are
    # dropped below, so scan a wider window to still surface up to ARCHIVE_LIMIT
    # sessions that did real work.
    params.append(ARCHIVE_LIMIT * ARCHIVE_CANDIDATE_FACTOR)
    sql += f" ORDER BY COALESCE(ended_at, started_at) DESC LIMIT ${len(params)}"

    rows = db.conn.execute(sql, params).fetchall()
    cols = [d[0] for d in db.conn.description]
    id_col = cols.index("session_id")
    # Shipped state per row in ONE query (ledger W2), never one per session.
    states = shipped_states(db.conn, [r[id_col] for r in rows])
    archived: list[dict] = []
    for r in rows:
        s = _row_to_session(r, cols)
        namespace = s.service_namespace or _project_for(config, s.agent_id)
        # Drop 0-signal zombies: a terminal that opened and did nothing (no
        # token bucket, no tool calls, no cost) carries no method worth reviewing.
        total_cost_usd = float(s.total_cost_usd) if s.total_cost_usd is not None else 0.0
        if (s.input_tokens == 0 and s.output_tokens == 0
                and s.cache_tokens == 0 and s.cache_write_tokens == 0
                and s.tool_call_count == 0 and total_cost_usd == 0):
            continue
        archived.append({
            "agent_id": s.agent_id,
            # DISPLAY ONLY, resolved here so every surface that shows this name
            # shows the same one. `agent_id` stays the identity beside it and is
            # what links, filters and dedup keys use — see
            # `alerts.agent_display_name`.
            "agent_display_name": agent_display_name(s.agent_id),
            "kind": "coding" if is_interactive_coding_agent(s.agent_id) else "sdk",
            "namespace": namespace,
            "session_id": s.session_id,
            "label": _session_label(
                s.session_id, s.service_instance_id, session_labels, db_labels
            ),
            "status": s.status_at(idle_threshold),
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "cache_tokens": s.cache_tokens,
            "cache_write_tokens": s.cache_write_tokens,
            "tool_call_count": s.tool_call_count,
            "total_cost_usd": (
                float(s.total_cost_usd) if s.total_cost_usd is not None else 0.0
            ),
            "started_at": s.started_at.isoformat() if s.started_at else None,
            "last_span_time": s.ended_at.isoformat() if s.ended_at else None,
            # Repo context (contracts §3) for the Sessions view's repo ·
            # branch column: display derivations only; the full columns are
            # on /sessions and /sessions/{id}.
            "repo": repo_name_from_url(s.repo_remote),
            "branch": s.branch_end or s.branch_start,
            **states.get(s.session_id, {"shipped_state": STATE_NO_REPO, "commit_count": 0}),
        })
        if len(archived) >= ARCHIVE_LIMIT:
            break
    return archived


def _count_archived(
    db, cutoff, agent_id: str | None, persona: str | None = None,
) -> int:
    """Exact count of the archive's TRUE population, uncapped.

    Mirrors `_build_archive`'s row-selection predicate exactly: the same
    terminal-or-stale-active SQL clause, the same `agent_id` scoping, AND the
    same 0-signal-zombie exclusion `_build_archive` applies in Python after the
    fetch (expressed here in SQL so a single ``COUNT(*)`` can cover it). This
    is what makes `archived_total` safe to publish next to the capped
    `archived` list as "showing latest ARCHIVE_LIMIT of N" -- the two figures
    describe the same population, never a subtly different one (the
    mixed-basis defect class this codebase has hit before).

    Deliberately does NOT apply `_build_archive`'s ARCHIVE_CANDIDATE_FACTOR
    recency pre-scan window -- that window bounds how many candidate ROWS the
    list scans before applying the zombie filter + ARCHIVE_LIMIT cap (a list
    perf optimization), not which rows qualify as "archived". This count
    answers "how many sessions truly match", independent of that scan bound.
    """
    if not hasattr(db, "conn"):
        return 0
    params: list = list(TERMINAL_STATUSES)
    terminal_placeholders = ", ".join(f"${i}" for i in range(1, len(params) + 1))
    params.append(cutoff)
    clause = (
        f"status IN ({terminal_placeholders}) "
        f"OR (status = 'active' AND COALESCE(ended_at, started_at) <= ${len(params)})"
    )
    zero_signal = (
        "COALESCE(input_tokens, 0) = 0 AND COALESCE(output_tokens, 0) = 0 "
        "AND COALESCE(cache_tokens, 0) = 0 "
        "AND COALESCE(cache_write_tokens, 0) = 0 "
        "AND COALESCE(tool_call_count, 0) = 0 AND COALESCE(total_cost_usd, 0) = 0"
    )
    sql = f"SELECT COUNT(*) FROM sessions WHERE ({clause}) AND NOT ({zero_signal})"
    if agent_id:
        params.append(agent_id)
        sql += f" AND agent_id = ${len(params)}"
    persona_clause = persona_agent_clause(persona)
    if persona_clause:
        sql += f" AND {persona_clause}"
    row = db.conn.execute(sql, params).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _build_sdk_services(db, config, agent_ids: list[str], now) -> list[dict]:
    """SDK (non-interactive) agents seen recently, each with per-minute cost /
    error sparkline series + a live/went_quiet/long_dormant lifecycle keyed on
    last-seen. Best-effort: any failure degrades to [] rather than 500-ing the
    whole /status route.
    """
    conn = getattr(db, "conn", None)
    if conn is None:
        return []
    try:
        sdk_ids = [a for a in agent_ids if not is_interactive_coding_agent(a)]
        if not sdk_ids:
            return []
        window_start = now - timedelta(minutes=SDK_SPARKLINE_SLOTS)
        series = sdk_service_series(
            conn, sdk_ids, window_start, now, slots=SDK_SPARKLINE_SLOTS
        )
        discovery_cutoff = now - SDK_DISCOVERY_WINDOW

        services: list[dict] = []
        for aid in sdk_ids:
            s = series.get(aid) or {}
            last_seen = s.get("last_seen")
            if last_seen is None:
                continue
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            if last_seen < discovery_cutoff:
                continue

            gap = now - last_seen
            if gap <= SDK_LIVE_WINDOW:
                state = "live"
            elif gap <= SDK_QUIET_WINDOW:
                state = "went_quiet"
            else:
                state = "long_dormant"

            window_calls = s.get("window_calls", 0)
            window_errors = s.get("window_errors", 0)
            err_rate = (window_errors / window_calls * 100.0) if window_calls else 0.0
            # Average request rate over the sparkline window (req/min).
            req_per_min = window_calls / SDK_SPARKLINE_SLOTS

            services.append({
                "agent_id": aid,
                "agent_display_name": agent_display_name(aid),
                "kind": "sdk",
                "namespace": _project_for(config, aid),
                "state": state,
                "last_seen": last_seen.isoformat(),
                "today_cost": db.get_daily_cost(aid, now.date()),
                "lifetime_cost": s["lifetime_cost"],
                "cost_per_min": s.get("cost_per_min", []),
                "calls_per_min": s.get("calls_per_min", []),
                "err_pct_per_min": s.get("err_pct_per_min", []),
                "req_per_min": req_per_min,
                "err_rate": err_rate,
                "window_cost": s.get("window_cost", 0.0),
                "window_tokens": s.get("window_tokens", 0),
            })

        # Live first, then went_quiet, then long_dormant; each newest-seen first.
        # Stable sort: order by last_seen desc, then by state rank (ISO strings
        # sort chronologically, so reverse=True gives newest-first).
        services.sort(key=lambda x: x["last_seen"], reverse=True)
        services.sort(key=lambda x: _SDK_STATE_RANK[x["state"]])
        return services[:SDK_SERVICES_LIMIT]
    except Exception:
        return []


@router.get("/status")
async def get_status(
    request: Request,
    agent_id: str | None = None,
    persona: str | None = None,
) -> dict:
    """The Dashboard's live status: session tiles, archive, SDK services.

    ``persona`` scopes every one of those to one side of the "Viewing as"
    picker. It is applied ONCE, to the discovered agent-id list, and separately
    to the two archive queries — so the tiles, the archive page, the archive
    TOTAL and the SDK-services strip all describe the same population. This
    route already labelled each row `coding` / `sdk` off
    ``is_interactive_coding_agent``; the picker now selects on the same
    predicate rather than only colouring by it.
    """
    db = request.app.state.db
    if persona is not None and persona not in PERSONAS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown persona {persona!r}. Expected one of {sorted(PERSONAS)}.",
        )
    config = getattr(request.app.state, "config", None)
    session_labels = dict(config.session_labels) if config else {}
    # Dashboard renames (POST /sessions/{id}/label), fetched once and overlaid on
    # every tile/archive label below (config entries still win, see
    # _session_label). Single query for all overrides.
    db_labels = get_session_labels(getattr(db, "conn", None))
    idle_threshold = _idle_threshold(config)
    projects_root = resolve_projects_root(
        getattr(request.app.state, "claude_projects_root", None)
    )
    now = utcnow()
    # Sessions whose last activity is newer than this are "current" (active or
    # idle) and get a tile; older active sessions are stale -> archive only.
    current_cutoff = now - idle_threshold

    # Discover agent IDs
    if agent_id:
        agent_ids = [agent_id]
    elif hasattr(db, "conn"):
        rows = db.conn.execute(
            "SELECT DISTINCT agent_id FROM sessions WHERE agent_id IS NOT NULL "
            "UNION "
            "SELECT DISTINCT agent_id FROM spans WHERE agent_id IS NOT NULL "
            "ORDER BY agent_id"
        ).fetchall()
        agent_ids = [r[0] for r in rows]
    else:
        agent_ids = []
    # ONE scope point for everything derived from the agent list — tiles, the
    # per-agent alert rollup, `has_active_alerts` and the SDK-services strip.
    # Filtered in Python for the same reason `GET /sessions` filters in Python:
    # a `LIKE` here would be a second copy of the classifier, free to drift.
    if persona_scopes_population(persona):
        want_coding = persona == "claude-code"
        agent_ids = [
            a for a in agent_ids if is_interactive_coding_agent(a) == want_coding
        ]

    has_active_alerts = False
    agents_data: list[dict] = []

    for aid in agent_ids:
        # Current tiles: active sessions (one per live terminal) whose last
        # activity is within the idle window. Closed/completed/stale sessions
        # never become a current tile — they live only in the archive.
        sessions: list[SessionRecord] = []
        if hasattr(db, "conn"):
            rows = db.conn.execute(
                "SELECT * FROM sessions WHERE agent_id = $1 AND status = 'active' "
                "AND COALESCE(ended_at, started_at) > $2 "
                "ORDER BY COALESCE(ended_at, started_at) DESC",
                [aid, current_cutoff],
            ).fetchall()
            if rows:
                cols = [d[0] for d in db.conn.description]
                sessions = [_row_to_session(r, cols) for r in rows]

        today_cost = db.get_daily_cost(aid, now.date())
        today_tokens = 0
        if hasattr(db, "conn"):
            tokens_row = db.conn.execute(
                "SELECT COALESCE(SUM(input_tokens + output_tokens + cache_tokens "
                "+ cache_write_tokens), 0) FROM spans "
                "WHERE agent_id = $1 AND CAST(start_time AT TIME ZONE 'UTC' AS DATE) = $2",
                [aid, now.date()],
            ).fetchone()
            today_tokens = int(tokens_row[0] or 0) if tokens_row else 0

        # Active (unacknowledged, unsuppressed) alerts for this agent.
        alerts = db.get_alerts(AlertFilters(agent_id=aid, unread=True, limit=50))
        active_alerts = [a for a in alerts if not a.acknowledged and not a.suppressed]
        if active_alerts:
            has_active_alerts = True

        if not sessions:
            # No active/idle session — contribute no current tile.
            continue

        configured_project = _project_for(config, aid)
        # Cap tiles by recency; surface (don't silently drop) the overflow.
        overflow = max(0, len(sessions) - MAX_SESSION_TILES)
        shown = sessions[:MAX_SESSION_TILES]
        multi = len(shown) > 1
        for session in shown:
            namespace = session.service_namespace or configured_project
            # Active (compute) time = sum of span durations for the session.
            # Distinct from the wall-clock duration_seconds — see issue #147.
            active_seconds = None
            if hasattr(db, "conn"):
                active_seconds = session_active_seconds(db.conn, session.session_id)
            # When several sessions share one agent, attribute alerts per
            # session; otherwise use the agent-level count (covers alerts that
            # carry no session_id).
            if multi:
                sess_alerts = sum(
                    1 for a in active_alerts if a.session_id == session.session_id
                )
            else:
                sess_alerts = len(active_alerts)
            agents_data.append({
                "agent_id": aid,
                "agent_display_name": agent_display_name(aid),
                "kind": "coding" if is_interactive_coding_agent(aid) else "sdk",
                "namespace": namespace,
                "status": _live_status(session, idle_threshold, projects_root),
                "session_id": session.session_id,
                "label": _session_label(
                    session.session_id, session.service_instance_id,
                    session_labels, db_labels,
                ),
                "cost_today": today_cost,
                "tokens_today": today_tokens,
                "total_cost_usd": (
                    float(session.total_cost_usd)
                    if session.total_cost_usd is not None else 0.0
                ),
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "cache_tokens": session.cache_tokens,
                "cache_write_tokens": session.cache_write_tokens,
                "tool_call_count": session.tool_call_count,
                "error_count": session.error_count,
                "active_alerts": sess_alerts,
                "duration_seconds": session.duration_seconds,
                "active_seconds": active_seconds,
                "started_at": (
                    session.started_at.isoformat() if session.started_at else None
                ),
                "last_span_time": (
                    session.ended_at.isoformat() if session.ended_at else None
                ),
                # Per-agent count of current sessions hidden by the tile cap.
                "overflow": overflow,
                # Repo context (contracts §3): where this session is running.
                # `repo_remote` rides along so the CLI's serve-mode shim can
                # rebuild the same SessionRecord fields the DB path reads.
                "repo": repo_name_from_url(session.repo_remote),
                "repo_remote": session.repo_remote,
                "branch": session.branch_end or session.branch_start,
            })

    # SDK-services zone: non-interactive agents with per-minute sparkline series
    # + a last-seen-keyed lifecycle. Separate from the coding tiles above, which
    # are session-backed interactive terminals.
    sdk_services = _build_sdk_services(db, config, agent_ids, now)

    # Plan-tier framing block so the agent cards' "Cost today" figure suppresses
    # / reframes raw dollars for subscription / local users (#191) — the web UI
    # consumes this rather than re-deriving the rules in JS (single compute
    # path). Window-INDEPENDENT mix (`plan_determination_mix`), as on /traces.
    config = request.app.state.config
    conn = getattr(db, "conn", None)
    mix = plan_determination_mix(conn, agent_id) if conn is not None else {}
    framing = compute_framing(
        config,
        WindowSummary(plan_tier_mix=mix, sessions=sum(mix.values())),
    )

    archived = _build_archive(
        db, config, session_labels, idle_threshold, current_cutoff, agent_id,
        db_labels, persona,
    )
    # True total behind the capped `archived` list above (same predicate, same
    # population, no ARCHIVE_LIMIT) -- lets the UI show "latest N of TOTAL"
    # honestly instead of presenting the capped page as the whole archive.
    archived_total = _count_archived(db, current_cutoff, agent_id, persona)

    unattributed_spend = None
    if hasattr(db, "get_unattributed_spend"):
        try:
            unatt = db.get_unattributed_spend(agent_id=agent_id)
            if unatt and float(unatt.get("cost_usd") or 0.0) > 0.0:
                unattributed_spend = unatt
        except Exception:
            unattributed_spend = None

    return {
        "agents": agents_data,
        "archived": archived,
        "archived_total": archived_total,
        "sdk_services": sdk_services,
        "has_active_alerts": has_active_alerts,
        "framing": framing.to_dict(),
        "unattributed_spend": unattributed_spend,
    }
