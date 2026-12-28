from __future__ import annotations

import collections
import json
import logging
import queue
import threading
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from tokenjam.core.agent_kind import classify_agent_kind
from tokenjam.core.models import (
    SESSION_CONTEXT_FIELDS,
    NormalizedSpan,
    SessionContext,
    SessionRecord,
    SpanStatus,
)
from tokenjam.core.config import TjConfig, SecurityConfig, CaptureConfig
from tokenjam.otel.semconv import GenAIAttributes, TjAttributes
from tokenjam.utils.ids import new_uuid
from tokenjam.utils.signatures import tool_arg_signature

if TYPE_CHECKING:
    from tokenjam.core.db import StorageBackend
    from tokenjam.core.cost import CostEngine
    from tokenjam.core.alerts import AlertEngine
    from tokenjam.core.drift import DriftDetector
    from tokenjam.core.schema_validator import SchemaValidator

logger = logging.getLogger("tokenjam.ingest")

# Bound on the async-hooks background queue. Chosen to absorb bursty ingest
# while a slow hook catches up, without letting memory grow unbounded. When the
# queue is full, _enqueue_hook drops the OLDEST queued span (see its docstring)
# and logs the drop — post-ingest hooks are advisory, so newest telemetry wins.
HOOK_QUEUE_MAXSIZE = 10_000

# Cap on the per-process record of calls suppressed as duplicates (see
# IngestPipeline._is_duplicate_observation). Each entry is a small tuple key
# and an int, and only a call an OTHER ingest source already recorded ever
# lands here, so the map stays tiny in practice; the cap exists so a pathological
# stream cannot grow it without bound. Oldest entries are dropped on overflow —
# losing one only costs the exactness of that call's remaining budget, and the
# budget is re-derived from the store on the next arrival.
DUPLICATE_SUPPRESSION_MEMO_MAXSIZE = 10_000

# How long a negative "no other ingest source has written here" answer is
# trusted before it is re-asked. Only the NEGATIVE answer is cached: it is the
# one that skips work, and it is the one that can go stale (a backfill can run
# at any time). Staleness costs at most this much suppression, which
# `tj doctor --repair` then collapses — never a lost span.
_OTHER_SOURCE_PROBE_INTERVAL_S = 60.0
_PARENT_CACHE_MAXSIZE = 20_000


class SpanRejectedError(Exception):
    """Raised when a span fails sanitization. The span is not written to DB."""


class SpanSanitizer:
    """
    Validates spans before they are written to the database.
    Rejects — never silently truncates — spans that violate limits.
    """

    def __init__(self, config: SecurityConfig):
        self.config = config

    def validate(self, raw_attributes: dict, source: str = "unknown") -> None:
        """
        Raises SpanRejectedError if:
        - The number of attributes exceeds max_attributes_per_span
        - Any attribute value serialises to more than max_attribute_bytes bytes
        - The JSON nesting depth exceeds max_attribute_depth
        """
        if len(raw_attributes) > self.config.max_attributes_per_span:
            raise SpanRejectedError(
                f"Span from {source} has {len(raw_attributes)} attributes "
                f"(max {self.config.max_attributes_per_span})"
            )
        for key, value in raw_attributes.items():
            serialised = json.dumps(value).encode()
            if len(serialised) > self.config.max_attribute_bytes:
                raise SpanRejectedError(
                    f"Attribute '{key}' in span from {source} is "
                    f"{len(serialised)} bytes (max {self.config.max_attribute_bytes})"
                )
        depth = _json_depth(raw_attributes)
        if depth > self.config.max_attribute_depth:
            raise SpanRejectedError(
                f"Span from {source} has attribute nesting depth {depth} "
                f"(max {self.config.max_attribute_depth})"
            )


def _json_depth(obj: object, current: int = 0) -> int:
    """Return the maximum nesting depth of a JSON-serialisable object."""
    if isinstance(obj, dict):
        if not obj:
            return current
        return max(_json_depth(v, current + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return current
        return max(_json_depth(item, current + 1) for item in obj)
    return current


# Sampling-parameter attributes captured for full-request replay (#209). These
# describe HOW generation was requested (not message content); they ride with
# the request prompt and so are gated by the [capture] `prompts` toggle.
_REQUEST_PARAM_ATTRS: tuple[str, ...] = (
    GenAIAttributes.REQUEST_TEMPERATURE,
    GenAIAttributes.REQUEST_TOP_P,
    GenAIAttributes.REQUEST_TOP_K,
    GenAIAttributes.REQUEST_MAX_TOKENS,
    GenAIAttributes.REQUEST_STOP_SEQUENCES,
    GenAIAttributes.REQUEST_FREQUENCY_PENALTY,
    GenAIAttributes.REQUEST_PRESENCE_PENALTY,
    GenAIAttributes.REQUEST_SEED,
)

# Billing-relevant request metadata. Projected into request_params like the
# sampling params above, but deliberately NOT listed in the block that
# strip_captured_content drops with the `prompts` toggle: it names which PRICE
# applied (fast mode bills the same model id at a premium), so dropping it would
# silently halve the recorded cost of every fast call.
_RATE_VARIANT_ATTRS: tuple[str, ...] = (
    TjAttributes.REQUEST_SPEED,
)


def strip_captured_content(attributes: dict, capture: CaptureConfig) -> dict:
    """Remove prompt/completion/tool content from attributes based on capture config.

    This is the single ingest gate (Critical Rule 5 / issue #209). Full-request
    capture rides through the same gate: sampling parameters are gated with the
    request `prompts` toggle, and the tools/tool_choice payload (tool-definition
    content) is gated with `tool_inputs`.

    Before dropping the raw tool input, derive a privacy-safe argument signature
    (``tokenjam.tool_arg_sig``) and keep it — this is what retry-loop detection
    uses to tell an identical repeated call from normal repeated tool use, so the
    raw (possibly sensitive) input never has to be retained.
    """
    stripped = dict(attributes)
    # Compute the arg signature from whatever input is present, regardless of the
    # capture toggle, and persist it (the hash is non-sensitive).
    sig = tool_arg_signature(stripped.get(GenAIAttributes.TOOL_INPUT))
    if sig is not None:
        stripped[TjAttributes.TOOL_ARG_SIG] = sig
    if not capture.prompts:
        stripped.pop(GenAIAttributes.PROMPT_CONTENT, None)
        # The recovered system prefix (derived from a project's CLAUDE.md by
        # backfill) is prompt content and rides the same toggle. All four keys
        # go: the legacy text one for spans that still carry it, and the three
        # compact ones that replaced it — SAMPLE is literal prompt text, and
        # leaving HASH/LENGTH behind would keep a fingerprint of a file the
        # user just said not to capture.
        stripped.pop(TjAttributes.SYSTEM_PREFIX_CONTENT, None)
        stripped.pop(TjAttributes.SYSTEM_PREFIX_HASH, None)
        stripped.pop(TjAttributes.SYSTEM_PREFIX_SAMPLE, None)
        stripped.pop(TjAttributes.SYSTEM_PREFIX_LENGTH, None)
        for key in _REQUEST_PARAM_ATTRS:
            stripped.pop(key, None)
    if not capture.completions:
        stripped.pop(GenAIAttributes.COMPLETION_CONTENT, None)
    if not capture.tool_inputs:
        stripped.pop(GenAIAttributes.TOOL_INPUT, None)
        stripped.pop(TjAttributes.REQUEST_TOOLS, None)
    if not capture.tool_outputs:
        stripped.pop(GenAIAttributes.TOOL_OUTPUT, None)
    return stripped


def extract_request_capture(span: NormalizedSpan) -> None:
    """Project full-request capture from span attributes into structured fields.

    Runs AFTER strip_captured_content, so it only ever sees attributes the
    [capture] config permits — when a toggle is off the keys are already gone
    and the corresponding structured field stays None (no behavior change when
    capture is off, acceptance criterion #1). The keys are popped out of the
    attributes blob so the data lives in exactly one place: the structured
    request_params / request_tools columns.
    """
    params: dict[str, Any] = {}
    for key in _REQUEST_PARAM_ATTRS + _RATE_VARIANT_ATTRS:
        if key in span.attributes:
            # Store under the short param name (strip the gen_ai.request. prefix).
            params[key.rsplit(".", 1)[-1]] = span.attributes.pop(key)
    if params:
        span.request_params = params

    tools = span.attributes.pop(TjAttributes.REQUEST_TOOLS, None)
    if tools is not None:
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except (ValueError, TypeError):
                tools = {"raw": tools}
        span.request_tools = tools


def _merge_session_context(session: SessionRecord, ctx: SessionContext | None) -> None:
    """Copy the §3 values a span carries onto a session that lacks them.

    Start-side columns are fixed at first observation (stored wins); the
    `*_end` columns describe the latest observed state (incoming wins when
    present). A None never erases. Same rule as `upsert_session`'s
    ON CONFLICT clause, applied in Python because the live path reads the
    row, mutates it and writes it back whole.
    """
    if ctx is None:
        return
    for name in SESSION_CONTEXT_FIELDS:
        incoming = getattr(ctx, name)
        if incoming is None:
            continue
        if name.endswith("_end") or getattr(session, name) is None:
            setattr(session, name, incoming)


class IngestPipeline:
    """
    Central ingest hub. All spans — whether from the Python SDK's TjSpanExporter
    or from the REST API — flow through here.

    Cost processing runs synchronously after the span is written to DB. Alert
    and schema hooks run inline by default, or on the advisory worker when
    ``config.alerts.async_hooks`` is enabled.
    """

    def __init__(
        self,
        db: StorageBackend,
        config: TjConfig,
        cost_engine: CostEngine | None = None,
        alert_engine: AlertEngine | None = None,
        schema_validator: SchemaValidator | None = None,
        drift_detector: DriftDetector | None = None,
    ):
        self.db = db
        self.config = config
        self.sanitizer = SpanSanitizer(config.security)
        self.cost_engine = cost_engine
        self.alert_engine = alert_engine
        self.schema_validator = schema_validator
        self.drift_detector = drift_detector

        # Background worker thread & queue for async hooks (opt-in via
        # [alerts] async_hooks = true; default OFF — see _run_hooks).
        self._hook_queue: queue.Queue | None = None
        self._hook_thread: threading.Thread | None = None
        self._hook_lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._hook_dropped = 0  # count of spans dropped on queue overflow

        # Calls this process has already suppressed as another source's
        # restatement, keyed (session_id, call fingerprint). A suppressed
        # observation is never stored, so without this the same duplicate
        # budget would be spent again on the next arrival and a genuinely
        # repeated call would be dropped. See accounting.duplicate_budget.
        self._suppressed_calls: dict[tuple[str, str], int] = {}
        self._duplicates_suppressed = 0
        # Cached answer to "is there any other observer's span in this store at
        # all", so a machine that only ever ingests live pays one scan per
        # `_OTHER_SOURCE_PROBE_INTERVAL_S` instead of a lookup per LLM span.
        self._other_source_seen: bool | None = None
        self._other_source_checked_at = 0.0

        # Bounded LRU cache of (trace_id, span_id) -> (parent_span_id, session_id, attribution_step)
        # to avoid O(n^2) full-trace hydration during parent chain resolution (Issue #749).
        self._parent_cache: collections.OrderedDict[
            tuple[str, str], tuple[str | None, str | None, str | None]
        ] = collections.OrderedDict()

    def process(self, span: NormalizedSpan) -> None:
        """
        Full ingest pipeline for one span:
        1. Strip captured content per config
        2. Sanitize attributes
        3. Resolve or create session (using conversation_id if present)
        4. Write span to DB
        5. Upsert session totals
        6. Run post-ingest hooks
        """
        # 1. Strip captured content before sanitization/storage
        span.attributes = strip_captured_content(span.attributes, self.config.capture)

        # 1b. Project the (now gated) full-request capture into structured
        # fields. Runs after the strip so it can only ever see attributes the
        # capture config permits (#209).
        extract_request_capture(span)

        # 2. Sanitize
        self.sanitizer.validate(span.attributes, source=span.agent_id or "unknown")

        # 3. Session resolution
        span = self._resolve_session(span)

        # Normalize agent_id so spans and sessions always agree
        span.agent_id = span.agent_id or "unknown"

        # 3b. Drop an observation another ingest path already recorded. The
        # same LLM call reaches the store twice whenever a session is both
        # observed live and backfilled from its transcript: each path mints its
        # own span_id, so span_id-keyed idempotency never sees the overlap and
        # every cost figure prices the call twice. Suppressing here keeps the
        # correction in ONE place — every downstream SUM stays a plain SUM, and
        # the two paths agree whichever order they arrive in.
        if self._is_duplicate_observation(span):
            self._duplicates_suppressed += 1
            logger.debug(
                "suppressed duplicate observation of an already-ingested call "
                "(session=%s model=%s); %d suppressed so far",
                span.session_id, span.model, self._duplicates_suppressed,
            )
            return

        # Reconciliation is required when a trace gains a *new* marker span,
        # not for every later span that carries the same conversation-derived
        # session. The latter cannot change the ownership ladder, and clearing
        # the trace's parent cache after it turns a repeated known-conversation
        # child into unnecessary parent lookups on subsequent descendants.
        is_new_marker_span = False
        if self._is_session_marker(span) and span.trace_id:
            # A child that merely inherited a known conversation is not a new
            # reconciliation marker; it cannot change ownership and should not
            # evict the parent cache. Root conversation markers still reconcile
            # late trace-only spans, while explicit session markers are always
            # identified by their span id so repeated session ids are handled.
            if not (span.attribution_step == "conversation" and span.parent_span_id):
                should_reconcile = getattr(
                    self.db, "should_reconcile_trace_session_attribution", None,
                )
                if should_reconcile is not None:
                    is_new_marker_span = should_reconcile(
                        span.trace_id, span.span_id, span.session_id,
                    )
                else:
                    # Preserve compatibility with minimal backends that expose
                    # the older targeted lookups but not the combined probe.
                    get_span = getattr(self.db, "get_span", None)
                    is_new_span = (
                        get_span(span.trace_id, span.span_id) is None
                        if get_span is not None else True
                    )
                    if not is_new_span:
                        is_new_marker_span = False
                    else:
                        marker_lookup = getattr(
                            self.db, "get_marker_session_ids_for_trace", None,
                        )
                        if marker_lookup is None:
                            is_new_marker_span = True
                        else:
                            marker_ids = marker_lookup(span.trace_id)
                            is_new_marker_span = span.session_id not in marker_ids
                            if not is_new_marker_span:
                                get_trace_spans = getattr(self.db, "get_trace_spans", None)
                                if get_trace_spans is not None:
                                    is_new_marker_span = any(
                                        candidate.session_id is None
                                        or candidate.attribution_step
                                        not in {"explicit", "conversation"}
                                        for candidate in get_trace_spans(span.trace_id)
                                    )

        # 4. Write span
        self.db.insert_span(span)
        if span.trace_id and span.span_id:
            self._parent_cache[(span.trace_id, span.span_id)] = (
                span.parent_span_id, span.session_id, span.attribution_step,
            )
            if len(self._parent_cache) > _PARENT_CACHE_MAXSIZE:
                self._parent_cache.popitem(last=False)

        # 5. Session upsert (update running totals)
        session = self._build_or_update_session(span)

        # A marker can arrive after trace-only spans. Reconcile provisional or
        # trace-derived ownership now that the marker is durable, before the
        # session lifecycle hooks inspect the totals.
        if is_new_marker_span:
            reconcile = getattr(self.db, "reconcile_trace_session_attribution", None)
            if reconcile is not None:
                if session is not None:
                    self.db.upsert_session(session)
                try:
                    reconcile(span.trace_id)
                    refreshed = self.db.get_session(span.session_id) if span.session_id else None
                    if refreshed is not None:
                        session = refreshed
                except Exception as exc:
                    from tokenjam.core.db import handle_if_fatal

                    if not handle_if_fatal(exc, what="reconcile_trace_session_attribution"):
                        logger.warning("Trace session reconciliation failed: %s", exc)
                keys_to_del = [k for k in self._parent_cache if k[0] == span.trace_id and k[1] != span.span_id]
                for k in keys_to_del:
                    self._parent_cache.pop(k, None)

        # 5b. Session lifecycle.
        #
        # A session is "completed" only when we see a *real* session-wrapping
        # invoke_agent span — one whose end_time is strictly after its
        # start_time. The SDK `@watch()` path emits exactly that: one span that
        # brackets the whole agent run.
        #
        # The Claude Code / Codex logs path instead maps each `user_prompt`
        # event to a zero-duration invoke_agent span (end_time == start_time)
        # that marks the *start* of a turn, not the end of the session.
        # Treating those markers as completions was the bug: every live session
        # was force-completed on its first prompt (so the dashboard showed
        # active work as "completed" with 0 duration), and the drift/alert
        # session-end hooks fired on every single turn.
        if session is not None and self._is_session_end(span):
            session.status = "completed"
            self.db.upsert_session(session)
            if self.drift_detector and span.agent_id:
                try:
                    self.drift_detector.on_session_end(span.agent_id, session)
                except Exception as exc:
                    from tokenjam.core.db import handle_if_fatal

                    if not handle_if_fatal(exc, what="DriftDetector hook"):
                        logger.warning("DriftDetector hook failed: %s", exc)
            if self.alert_engine:
                try:
                    self.alert_engine.evaluate_session_end(session)
                except Exception as exc:
                    from tokenjam.core.db import handle_if_fatal

                    if not handle_if_fatal(exc, what="AlertEngine session-end hook"):
                        logger.warning("AlertEngine session-end hook failed: %s", exc)
        elif session is not None:
            # Any other span is ongoing activity. Streaming telemetry (the logs
            # path) never sends an explicit end event, so a session that keeps
            # receiving spans is still alive — re-activate a record that was
            # previously (mis)marked completed. Genuinely idle sessions are
            # surfaced as "stale" at read time via
            # SessionRecord.effective_status (SESSION_STALE_THRESHOLD).
            if session.status != "active":
                session.status = "active"
            self.db.upsert_session(session)

        # 6. Post-ingest hooks (never let hook errors kill the pipeline)
        cost_before_hooks = span.cost_usd
        self._run_hooks(span)

        # CostEngine runs in the post-ingest hooks and may replace the span's
        # incoming cost, so evaluate active-session limits against the
        # persisted record after those hooks have completed.
        if not self.config.alerts.async_hooks:
            self._evaluate_session_progress(
                span,
                fallback_session=session,
                span_cost_before_hooks=cost_before_hooks,
            )

    def _evaluate_session_progress(
        self,
        span: NormalizedSpan,
        *,
        fallback_session: SessionRecord | None = None,
        span_cost_before_hooks: float | None = None,
    ) -> None:
        """Evaluate active-session limits after synchronous cost processing.

        In async-hook mode this is called by the advisory worker, keeping all
        alert work off the ingest thread. In sync mode the already-built
        session is a fallback whose cost total is adjusted for any CostEngine
        repricing; async mode reads the persisted session after cost processing.
        """
        if self._is_session_end(span) or self.alert_engine is None:
            return
        evaluate_progress = getattr(
            self.alert_engine, "evaluate_session_progress", None
        )
        if evaluate_progress is None or span.session_id is None:
            return
        session_id = span.session_id
        try:
            if fallback_session is not None:
                # CostEngine updates the stored session by the same delta that
                # it applies to the span. Mirror that delta on the in-memory
                # session so the common synchronous path needs no extra DB
                # round trip per span.
                before = span_cost_before_hooks or 0.0
                after = span.cost_usd or 0.0
                fallback_session.total_cost_usd = (
                    (fallback_session.total_cost_usd or 0.0) + after - before
                )
                evaluate_progress(fallback_session)
            else:
                current_session = self.db.get_session(session_id)
                if current_session is not None:
                    evaluate_progress(current_session)
        except Exception as exc:
            from tokenjam.core.db import handle_if_fatal

            if not handle_if_fatal(exc, what="AlertEngine progress hook"):
                logger.warning("AlertEngine progress hook failed: %s", exc)

    def _is_duplicate_observation(self, span: NormalizedSpan) -> bool:
        """True when another ingest source already recorded this exact call.

        Only ever fires on a priced LLM call span in a known session: a tool or
        marker span carries no money, and the fingerprint is a claim about
        billed shape. The check is deliberately asymmetric — it collapses two
        observations that came from DIFFERENT sources and never two from the
        same one, because one observer seeing the same shape twice saw two real
        calls (see `accounting.call_fingerprint`).

        Best-effort by design: any backend without a queryable connection, or
        any failure in the lookup, means the span is written. Losing a real call
        under-reports spend, so an unanswerable question resolves to "keep".
        """
        if span.name != GenAIAttributes.SPAN_LLM_CALL:
            return False
        if not span.session_id or span.model is None or span.tool_name:
            return False
        conn = getattr(self.db, "conn", None)
        if conn is None:
            return False

        from tokenjam.core.db import stored_observations_of_call
        from tokenjam.core.optimize import accounting

        own_source = accounting.ingest_source(span.attributes)
        if not self._another_source_has_written(conn, own_source):
            return False

        try:
            stored = stored_observations_of_call(
                conn, span.session_id, span.model,
                span.input_tokens or 0, span.output_tokens or 0,
                span.cache_tokens or 0, span.cache_write_tokens or 0,
            )
        except Exception as exc:  # never let the guard break the ingest
            from tokenjam.core.db import handle_if_fatal

            if not handle_if_fatal(exc, what="duplicate-observation check"):
                logger.warning("duplicate-observation check skipped: %s", exc)
            return False
        if not stored:
            return False

        key = (
            span.session_id,
            accounting.call_fingerprint(
                span.session_id, span.model,
                span.input_tokens or 0, span.output_tokens or 0,
                span.cache_tokens or 0, span.cache_write_tokens or 0,
            ),
        )
        already = self._suppressed_calls.get(key, 0)
        if accounting.duplicate_budget(stored, own_source, already) <= 0:
            return False

        if len(self._suppressed_calls) >= DUPLICATE_SUPPRESSION_MEMO_MAXSIZE:
            self._suppressed_calls.pop(next(iter(self._suppressed_calls)), None)
        self._suppressed_calls[key] = already + 1
        return True

    def _another_source_has_written(self, conn, own_source: str) -> bool:
        """Whether a duplicate could exist in this store at all, cached.

        The per-call lookup is a scan, so on a machine that only ever receives
        live telemetry it would be paid once per LLM span to learn nothing.
        Only the NEGATIVE answer is cached and only briefly: a positive answer
        cannot become false (spans are not un-ingested here), while a negative
        one goes stale the moment a backfill runs.
        """
        if self._other_source_seen:
            return True
        now = time.monotonic()
        if (self._other_source_seen is not None
                and now - self._other_source_checked_at < _OTHER_SOURCE_PROBE_INTERVAL_S):
            return False
        from tokenjam.core.db import has_spans_from_another_source

        try:
            self._other_source_seen = has_spans_from_another_source(conn, own_source)
        except Exception as exc:  # never let the guard break the ingest
            from tokenjam.core.db import handle_if_fatal

            if not handle_if_fatal(exc, what="duplicate-observation probe"):
                logger.warning("duplicate-observation probe skipped: %s", exc)
            self._other_source_seen = False
        self._other_source_checked_at = now
        return bool(self._other_source_seen)

    @staticmethod
    def _is_session_end(span: NormalizedSpan) -> bool:
        """True when the span is a real session-wrapping invoke_agent span.

        Distinguishes the SDK `@watch()` session span (real duration) from the
        zero-duration invoke_agent markers the Claude Code / Codex logs path
        emits at the start of every turn (end_time == start_time).
        """
        return (
            span.name == GenAIAttributes.SPAN_INVOKE_AGENT
            and span.end_time is not None
            and span.start_time is not None
            and span.end_time > span.start_time
        )

    @staticmethod
    def _is_session_marker(span: NormalizedSpan) -> bool:
        """True when a span carries an explicit session identity.

        A generated session for a marker without an identity is provisional,
        not evidence that the trace belongs to that session. Only explicit or
        conversation-derived markers participate in late trace reconciliation.
        """
        return (
            span.session_id is not None
            and span.attribution_step in {"explicit", "conversation"}
        )

    def _session_from_parent_chain(
        self, span: NormalizedSpan,
    ) -> tuple[str, bool] | None:
        """Return one parent session and whether its ownership is provisional.

        Uses the bounded in-memory parent cache and targeted get_span lookups
        to avoid O(n^2) full-trace hydration (Issue #749).
        """
        if not span.parent_span_id or not span.trace_id:
            return None

        derived_sessions: set[str] = set()
        seen: set[str] = set()
        parent_id: str | None = span.parent_span_id

        for _ in range(128):
            if parent_id is None or parent_id in seen:
                break
            seen.add(parent_id)

            cache_key = (span.trace_id, parent_id)
            cached = self._parent_cache.get(cache_key)
            if cached is not None:
                self._parent_cache.move_to_end(cache_key)
                next_parent_id, parent_session_id, parent_attr_step = cached
            else:
                get_span_fn = getattr(self.db, "get_span", None)
                parent_span = get_span_fn(span.trace_id, parent_id) if get_span_fn else None
                if parent_span is None:
                    break
                next_parent_id = parent_span.parent_span_id
                parent_session_id = parent_span.session_id
                parent_attr_step = parent_span.attribution_step
                self._parent_cache[cache_key] = (next_parent_id, parent_session_id, parent_attr_step)
                if len(self._parent_cache) > _PARENT_CACHE_MAXSIZE:
                    self._parent_cache.popitem(last=False)

            if parent_session_id:
                if (
                    parent_attr_step in {"explicit", "conversation", "step1_parent"}
                    or (parent_attr_step is None and parent_session_id)
                ):
                    return parent_session_id, False
                if parent_attr_step in {"provisional", "step2_marker"}:
                    derived_sessions.add(parent_session_id)

            parent_id = next_parent_id

        if len(derived_sessions) == 1:
            return next(iter(derived_sessions)), True
        return None

    def _resolve_session(self, span: NormalizedSpan) -> NormalizedSpan:
        """
        Resolve or create a session_id for the span.

        Ownership 3-step ladder (first match wins):
        1. Explicit session_id, then a known conversation_id on span.
        2. Step 1: Parent-span ownership (child attaches to parent span's session if resolved).
        3. Step 2: Sole-marker ownership (trace carries exactly 1 explicit session marker).
        4. Step 3: Unattributed (more than 1 marker & no parentage -> genuinely ambiguous, goes to named unattributed bucket, never split or dropped).
        5. Zero markers on trace: attach to trace's existing provisional session (#326), or mint a fresh provisional session.
        """
        if span.session_id:
            span.attribution_step = "explicit"
            return span

        if span.conversation_id:
            existing = self.db.get_session_by_conversation(span.conversation_id)
            if existing is not None:
                span.session_id = existing.session_id
                span.attribution_step = "conversation"
                return span

        # Step 1: Parent resolution (child attaches to parent span's session if resolved)
        parent_resolution = self._session_from_parent_chain(span)
        if parent_resolution:
            parent_session_id, parent_is_provisional = parent_resolution
            span.session_id = parent_session_id
            span.attribution_step = "provisional" if parent_is_provisional else "step1_parent"
            return span

        # Trace markers
        if span.trace_id:
            marker_lookup = getattr(self.db, "get_marker_session_ids_for_trace", None)
            marker_ids = (
                marker_lookup(span.trace_id) if marker_lookup is not None else []
            )
            # Step 2: Sole-marker ownership
            if len(marker_ids) == 1:
                span.session_id = marker_ids[0]
                span.attribution_step = "step2_marker"
                return span
            # Step 3: Unattributed (>1 marker & no parentage)
            if len(marker_ids) > 1:
                span.session_id = None
                span.attribution_step = "step3_unattributed"
                return span

            # 0 markers on trace: preserve #326 behavior (attach to trace's existing session if any)
            trace_session_lookup = getattr(self.db, "get_session_id_for_trace", None)
            existing_trace_session = (
                trace_session_lookup(span.trace_id) if trace_session_lookup is not None else None
            )
            if existing_trace_session is not None:
                span.session_id = existing_trace_session
                span.attribution_step = "provisional"
                return span

        # Standalone span without markers or existing session — mint fresh session
        span.session_id = new_uuid()
        span.attribution_step = "conversation" if span.conversation_id else "provisional"
        return span

    def _build_or_update_session(self, span: NormalizedSpan) -> SessionRecord | None:
        """
        Fetch the current session record and update its running totals
        from this span's token counts, cost, error status, etc.

        plan_tier resolution: derived from ProviderBudget.plan for the
        session's billing_account. Set at session creation; subsequent spans
        only update plan_tier if it's currently 'unknown' (e.g. tool spans
        arrived before an LLM span on a fresh session).
        """
        if span.session_id is None:
            return None

        existing = self.db.get_session(span.session_id)
        if existing is not None:
            existing.input_tokens += span.input_tokens or 0
            existing.output_tokens += span.output_tokens or 0
            existing.cache_tokens += span.cache_tokens or 0
            existing.cache_write_tokens += span.cache_write_tokens or 0
            if span.cost_usd is not None:
                existing.total_cost_usd = (existing.total_cost_usd or 0.0) + span.cost_usd
            if span.tool_name:
                existing.tool_call_count += 1
            if span.status_code == SpanStatus.ERROR:
                existing.error_count += 1
            # Update end time to track session duration
            if span.end_time and (existing.ended_at is None or span.end_time > existing.ended_at):
                existing.ended_at = span.end_time
            # Late-resolve plan_tier if this span finally carries a known
            # billing_account and the session was previously unknown.
            if existing.plan_tier == "unknown" and span.billing_account:
                resolved = self._resolve_plan_tier(span.billing_account)
                if resolved != "unknown":
                    existing.plan_tier = resolved
            # Late-resolve service_namespace: from the span if it now carries
            # one, otherwise from the agent's configured project (server-side
            # fallback for agents that never send service.namespace).
            if existing.service_namespace is None:
                resolved_ns = span.service_namespace or self._resolve_project(span.agent_id)
                if resolved_ns:
                    existing.service_namespace = resolved_ns
            # Late-resolve the per-terminal instance id (display label).
            if existing.service_instance_id is None and span.service_instance_id:
                existing.service_instance_id = span.service_instance_id
            # Self-heal cross-session run grouping: a session created before its
            # telemetry carried the run markers (e.g. an early tool span) gets
            # them backfilled when a later span declares them. Never overwrite a
            # value already on the session.
            if existing.run_id is None and span.run_id:
                existing.run_id = span.run_id
            if existing.parent_session_id is None and span.parent_session_id:
                existing.parent_session_id = span.parent_session_id
            # Repo context + identity (contracts §3/§4): fill what the row
            # does not yet know, mirroring the DB's fill-null-only write. A
            # session created by a span that carried nothing (or one that
            # landed before `tj init` stamped anything) picks the values up
            # from the first span that does; the END-side values track the
            # latest span that names them.
            _merge_session_context(existing, span.session_context)
            return existing

        # New session
        plan_tier = self._resolve_plan_tier(span.billing_account)
        # This path sees a MIX of runtimes — Claude Code / Codex OTLP telemetry
        # and genuine SDK callers all converge here — so, unlike the two
        # backfill adapters (which each parse exactly one tool's own files and
        # can just say so), the source has to be classified rather than
        # stated. `classify_agent_kind` is the TIGHTER of the two existing
        # predicates (exact match on Codex's hardcoded service name, not a
        # prefix), reused here as the write-time source of truth rather than
        # duplicated — see core.agent_kind's module docstring for why it and
        # `alerts.is_interactive_coding_agent` intentionally stay separate.
        agent_kind = classify_agent_kind(span.agent_id)
        return SessionRecord(
            session_id=span.session_id,
            agent_id=span.agent_id or "unknown",
            started_at=span.start_time,
            ended_at=span.end_time,
            conversation_id=span.conversation_id,
            status="active",
            total_cost_usd=span.cost_usd,
            input_tokens=span.input_tokens or 0,
            output_tokens=span.output_tokens or 0,
            cache_tokens=span.cache_tokens or 0,
            cache_write_tokens=span.cache_write_tokens or 0,
            tool_call_count=1 if span.tool_name else 0,
            error_count=1 if span.status_code == SpanStatus.ERROR else 0,
            plan_tier=plan_tier,
            service_namespace=span.service_namespace or self._resolve_project(span.agent_id),
            service_instance_id=span.service_instance_id,
            run_id=span.run_id,
            parent_session_id=span.parent_session_id,
            source=agent_kind.group or "sdk",
            **(asdict(span.session_context) if span.session_context else {}),
        )

    def _resolve_project(self, agent_id: str | None) -> str | None:
        """Project name configured for this agent (``[agents.<id>].project``).

        Server-side fallback for service.namespace so sessions group by project
        even when the agent never sends service.namespace on the wire (e.g. an
        already-running Claude Code session whose env was fixed at startup).
        """
        if not agent_id:
            return None
        agent_cfg = self.config.agents.get(agent_id)
        return agent_cfg.project if agent_cfg else None

    def _resolve_plan_tier(self, billing_account: str | None) -> str:
        """
        Look up ProviderBudget.plan for the given billing_account.

        Returns 'unknown' when billing_account is None (e.g. tool spans),
        when no ProviderBudget is configured for the provider, or when the
        ProviderBudget exists but has no plan set. Onboarding writes the
        plan field; `tj optimize` suppresses dollar figures for unknown.

        Special case: billing_account 'local.ollama' always resolves to
        'local' regardless of config — local inference has no plan tier.
        """
        if not billing_account:
            return "unknown"
        if billing_account == "local.ollama":
            return "local"
        bcfg = self.config.budgets.get(billing_account)
        if bcfg is None or not bcfg.plan:
            return "unknown"
        return bcfg.plan

    def _run_hooks(self, span: NormalizedSpan) -> None:
        """Run post-ingest hooks. Errors are logged, never propagated."""
        if self.cost_engine is not None:
            try:
                self.cost_engine.process_span(span)
            except Exception as exc:
                from tokenjam.core.db import handle_if_fatal

                if not handle_if_fatal(exc, what="CostEngine hook"):
                    logger.warning("CostEngine hook failed: %s", exc)

        # Default OFF: a config without async_hooks set runs hooks inline on the
        # ingest thread, identical to the pre-async synchronous behavior.
        if self.config.alerts.async_hooks:
            self._enqueue_hook(span)
        else:
            self._run_deferred_hooks(span)

    def _run_deferred_hooks(self, span: NormalizedSpan) -> None:
        """Run AlertEngine and SchemaValidator hooks."""
        if self.alert_engine is not None:
            try:
                self.alert_engine.evaluate(span)
            except Exception as exc:
                from tokenjam.core.db import handle_if_fatal

                if not handle_if_fatal(exc, what="AlertEngine hook"):
                    logger.warning("AlertEngine hook failed: %s", exc)

        if self.schema_validator is not None:
            try:
                self.schema_validator.validate(span)
            except Exception as exc:
                from tokenjam.core.db import handle_if_fatal

                if not handle_if_fatal(exc, what="SchemaValidator hook"):
                    logger.warning("SchemaValidator hook failed: %s", exc)

    def _enqueue_hook(self, span: NormalizedSpan) -> None:
        if self._hook_queue is None:
            self._start_background_worker()
        q = self._hook_queue
        assert q is not None  # _start_background_worker guarantees this
        # Bounded queue with a drop-oldest overflow policy: under a slow hook +
        # high span volume, memory must not grow without bound. When the queue is
        # full we evict the oldest queued span to make room for the newest, and
        # log the drop (never silently) so operators can see hooks are shedding
        # load. Post-ingest hooks are advisory (alerts / schema validation), so
        # favoring the freshest telemetry is the right trade-off.
        try:
            q.put_nowait(span)
        except queue.Full:
            try:
                dropped = q.get_nowait()
                q.task_done()
                self._hook_dropped += 1
                logger.warning(
                    "async hook queue full (maxsize=%d); dropped oldest queued "
                    "span %s to enqueue newest (%d dropped total). Hooks are "
                    "falling behind span ingest.",
                    HOOK_QUEUE_MAXSIZE,
                    getattr(dropped, "span_id", "<unknown>"),
                    self._hook_dropped,
                )
            except queue.Empty:
                pass
            try:
                q.put_nowait(span)
            except queue.Full:
                # Consumer refilled the queue between our get and put; drop the
                # newest span rather than block the ingest path. Still logged.
                self._hook_dropped += 1
                logger.warning(
                    "async hook queue still full; dropped newest span %s "
                    "(%d dropped total).",
                    getattr(span, "span_id", "<unknown>"),
                    self._hook_dropped,
                )

    def _start_background_worker(self) -> None:
        with self._hook_lock:
            if self._hook_queue is None:
                self._hook_queue = queue.Queue(maxsize=HOOK_QUEUE_MAXSIZE)
                self._shutdown_event.clear()
                self._hook_thread = threading.Thread(
                    target=self._worker_loop,
                    name="TjHookWorker",
                    daemon=True,
                )
                self._hook_thread.start()

    def _worker_loop(self) -> None:
        # NOTE: the loop deliberately does NOT check _shutdown_event at the top of
        # each iteration. On shutdown, close() sets the event AND enqueues a None
        # sentinel; the worker keeps draining until it reaches the sentinel, so
        # every span already queued gets its hooks run before the thread exits.
        # This is what makes flush()+close() lossless (blocker: shutdown dropped
        # queued alerts).
        q = self._hook_queue
        assert q is not None  # only started after the queue exists
        while True:
            try:
                span = q.get(timeout=0.1)
            except queue.Empty:
                # No work pending. Only exit on the empty queue once shutdown was
                # requested — otherwise keep waiting for new spans.
                if self._shutdown_event.is_set():
                    break
                continue

            if span is None:  # Shutdown sentinel — queue is drained, stop.
                q.task_done()
                break

            try:
                self._run_deferred_hooks(span)
                self._evaluate_session_progress(span)
            finally:
                q.task_done()

    def flush(self) -> None:
        """Block until all currently-queued hooks have been processed.

        Guarded so it can never hang forever: if the worker thread has already
        exited (e.g. close() ran first, or it was never started), there is no
        live consumer to drain the queue, so joining would block indefinitely.
        In that case we return immediately.
        """
        q = self._hook_queue
        t = self._hook_thread
        if q is None:
            return
        if t is None or not t.is_alive():
            return
        q.join()

    def close(self) -> None:
        """Flush queued hooks, then shut down the background worker thread.

        Drains the queue before exiting (via the sentinel + non-top-of-loop
        shutdown check in _worker_loop), so no queued alert is lost on exit.
        Idempotent and safe to call when async hooks were never enabled.
        """
        thread = self._hook_thread
        q = self._hook_queue
        if thread is None or q is None:
            return
        # Drain everything already queued before signalling stop.
        self.flush()
        self._shutdown_event.set()
        try:
            q.put_nowait(None)  # Sentinel; queue has room after the flush.
        except queue.Full:
            # Extremely unlikely (queue was just drained), but never block: the
            # top-of-empty shutdown check will still let the worker exit.
            pass
        thread.join(timeout=10.0)
        self._hook_queue = None
        self._hook_thread = None


def build_default_pipeline(db: "StorageBackend", config: TjConfig) -> "IngestPipeline":
    """Construct an IngestPipeline with all standard post-ingest hooks wired up.

    Used by both `tj serve` and the SDK auto-bootstrap so alerts, drift detection,
    and schema validation work uniformly regardless of how spans enter the system.
    """
    from tokenjam.core.alerts import AlertEngine
    from tokenjam.core.cost import CostEngine
    from tokenjam.core.drift import DriftDetector
    from tokenjam.core.schema_validator import SchemaValidator

    cost_engine = CostEngine(db)
    alert_engine = AlertEngine(db=db, config=config)
    drift_detector = DriftDetector(db=db, alert_engine=alert_engine, config=config)
    schema_validator = SchemaValidator(db=db, alert_engine=alert_engine, config=config)

    return IngestPipeline(
        db=db,
        config=config,
        cost_engine=cost_engine,
        alert_engine=alert_engine,
        drift_detector=drift_detector,
        schema_validator=schema_validator,
    )
