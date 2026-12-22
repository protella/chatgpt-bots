from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import config, clamp_effort
from openai_client.container_errors import (demote_container_tools, is_container_gone,
                                            mark_adoption_blocked, mark_container_wedged,
                                            persistent_container_ids)
from message_processor.prompts import (MEMORY_EXTRACTION_SYSTEM_PROMPT, TOOL_RESULT_SUMMARIZE_PROMPT,
                                       WAKE_CLASSIFIER_CONTEXT_PROMPT,
                                       WAKE_CLASSIFIER_SYSTEM_PROMPT)


_SUPPRESSED_CLASS: Any = None


def _is_suppression(error: BaseException) -> bool:
    """Is this the stale-send guard refusing a surface?

    Resolved lazily and by predicate rather than caught by name: importing
    `message_processor.stale_send_guard` at module scope pulls in the `message_processor` package,
    whose `__init__` imports back into `openai_client` — the same cycle `tool_registry` sidesteps
    the same way. A failure to resolve the class answers False, which keeps today's swallow.
    """
    global _SUPPRESSED_CLASS
    if _SUPPRESSED_CLASS is None:
        try:
            from message_processor.stale_send_guard import StaleSendSuppressed

            _SUPPRESSED_CLASS = StaleSendSuppressed
        except Exception:  # noqa: BLE001
            return False
    return isinstance(error, _SUPPRESSED_CLASS)


def _hidden_for(sink: Optional[List[BaseException]],
                error: BaseException) -> Optional[BaseException]:
    """Hidden-buffer mode, and ONLY for a suppression the CALLER registered.

    STALE_SUPPRESSION_RECONSIDERATION ruling 2: a refused native stream must not abort the
    attempt. The generation (and its tool loop) runs to completion with no visible surface, and
    the finished draft goes to reconsideration. The caller registers the refusal in `sink` at
    the moment it happens — so the exception returned here is the ORIGINAL object (ruling 3),
    never a copy and never a second refusal manufactured later.

    An unregistered suppression answers None and keeps today's behavior exactly: the attempt
    ends. That is the fail-closed default — a delivery path this feature has not been designed
    for must never be quietly turned into a buffered one.
    """
    if not sink:
        return None
    for stored in sink:
        if stored is error:
            return stored
    return None


def _next_request_seq() -> int:
    """A number that identifies ONE streaming request, process-wide and monotonic.

    Progress events are deduped on (request_seq, item_id, summary_index), and a tool loop makes
    many requests in a row: without this, round two's `rs_1` would look like round one's and its
    narration would be swallowed as a duplicate of text nobody is still showing."""
    global _REQUEST_SEQ
    _REQUEST_SEQ += 1
    return _REQUEST_SEQ


_REQUEST_SEQ = 0


def _build(**kwargs) -> Dict[str, Any]:
    """The one request assembler, imported function-locally: openai_client.base imports THIS
    module, so a module-level import back into it is a cycle."""
    from openai_client.base import _build_request_params

    return _build_request_params(**kwargs)


def _segment_separator(text_so_far: str) -> str:
    """The join between two text segments of ONE reply: paragraph break, space, or nothing.

    A hosted tool splits the model's answer into SEPARATE output items — some text, the call,
    then more text. Nothing inside either item knows the other exists, so concatenating them raw
    glues two sentences together with no gap: live 2026-07-24, a code_interpreter round produced
    "…same approach Claude described.Third version is built via HTML/CSS…". The item boundary is
    the only place that knows a seam is there, which is why the separator is inserted here rather
    than in the presentation buffer (the non-streaming paths glue items too).

    A completed sentence gets a paragraph break. Text that stopped MID-sentence — "the total is"
    → sandbox → "56,088" — gets a single space, because breaking there would be worse than the
    bug. Text the model already ended in whitespace is left alone.
    """
    if not text_so_far or text_so_far[-1].isspace():
        return ""
    return ("\n\n" if text_so_far.rstrip("\"'*`)]}”’").endswith((".", "!", "?", "…", ":", ";"))
            else " ")


def _join_output_text(response) -> str:
    """Concatenate every text item of a non-streaming response, seams included."""
    text = ""
    for item in (getattr(response, "output", None) or []):
        content = getattr(item, "content", None)
        if not content:
            continue
        chunk = "".join(c.text for c in content if getattr(c, "text", None))
        if not chunk:
            continue
        text += _segment_separator(text) + chunk
    return text


def _capture_usage(usage_sink, response) -> Dict[str, Any]:
    """Copy response.usage into the caller's sink (usage-driven context budgeting), and hand the
    same numbers back so telemetry can read them without a second sink.

    `cached_input_tokens` is written ONLY when the provider actually sent `input_tokens_details`,
    and `reasoning_tokens` only when it sent `output_tokens_details`. An absent key and a zero are
    different facts — one says the provider reported nothing, the other says it reported none —
    and the sink is compared by exact equality elsewhere.
    """
    captured: Dict[str, Any] = {}
    if response is None:
        return captured
    usage = getattr(response, "usage", None)
    if not usage:
        return captured
    captured["input_tokens"] = getattr(usage, "input_tokens", 0) or 0
    captured["output_tokens"] = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "input_tokens_details", None)
    if details is not None:
        cached = (details.get("cached_tokens") if isinstance(details, dict)
                  else getattr(details, "cached_tokens", None))
        captured["cached_input_tokens"] = cached or 0
    out_details = getattr(usage, "output_tokens_details", None)
    if out_details is not None:
        reasoning = (out_details.get("reasoning_tokens") if isinstance(out_details, dict)
                     else getattr(out_details, "reasoning_tokens", None))
        captured["reasoning_tokens"] = reasoning or 0
    if usage_sink is not None:
        usage_sink.update(captured)
    return captured


# --------------------------------------------------------- v8 `model_response` telemetry (CV8)
#
# The carrier is threaded alongside `usage_sink`: the layer that knows a request happened is the
# only one that can count them, and it must not have to know what a turn is. `attempt_sink=None`
# — every DM, and every direct caller — is a total no-op, so no request state changes.
#
# Written on the attempt object rather than tracked per call site: a path may close on its
# success line AND from its `finally`, and one API call must never produce two ledger rows.
_ATTEMPT_CLOSED = "_pt_model_attempt_written"


# The one fork this layer names for itself. Every other `fork_reason` describes why a HANDLER
# re-entered and is fixed for the whole entry, so the sink carries it; a container that died
# mid-turn is discovered here, inside a single handler entry, and is invisible from above.
# `code_interpreter` container scope is one of the four documented cache-fork exceptions
# (spec §3a), and this is the attempt that pays for it.
FORK_CONTAINER_RECOVERY = "container_recovery"


def _open_attempt(attempt_sink, request_params: Dict[str, Any], attempts: List[Any],
                  fork_reason: Optional[str] = None) -> None:
    """Open a telemetry attempt for the request about to be sent, and stage it as the live one.

    The model named is the one in the REQUEST, not the caller's argument — that may be None, and
    the row has to say what was actually asked. `attempts` is this wrapper's call log: a container
    retry appends a second entry, because it is a second request.

    `fork_reason` OVERRIDES the sink's entry-wide reason for this one attempt. Written onto the
    attempt rather than passed to the sink so nothing about the shared vocabulary or the sink's
    contract changes: the row is emitted from the attempt's own field.
    """
    if attempt_sink is None:
        return
    try:
        attempt = attempt_sink.open((request_params or {}).get("model"))
        if attempt is not None and fork_reason:
            attempt.fork_reason = fork_reason
        attempts.append(attempt)
    except Exception:  # noqa: BLE001 — telemetry must never cost a request
        pass


def _close_attempt(attempt_sink, attempts: List[Any], *, status: str,
                   usage: Optional[Dict[str, Any]] = None, detail: Any = None) -> None:
    """Write the live attempt's `model_response` line, exactly once."""
    if attempt_sink is None or not attempts:
        return
    attempt = attempts[-1]
    if attempt is None:
        return
    try:
        if getattr(attempt, _ATTEMPT_CLOSED, False):
            return
        setattr(attempt, _ATTEMPT_CLOSED, True)
        numbers = usage or {}
        attempt_sink.close(
            attempt, status=status, detail=detail,
            input_tokens=numbers.get("input_tokens"),
            output_tokens=numbers.get("output_tokens"),
            cached_input_tokens=numbers.get("cached_input_tokens"))
    except Exception:  # noqa: BLE001
        pass


def _close_attempt_error(attempt_sink, attempts: List[Any],
                         usage: Optional[Dict[str, Any]] = None) -> None:
    """The `finally` twin: close the live attempt as the exception in flight.

    A `finally` rather than a clause per `except` so a CancelledError is recorded too, and so the
    careful terminal-state and container-recovery handling above it is not restructured. Reads the
    propagating exception instead of being handed one, and no-ops when nothing is propagating —
    a normal return has already written its own line.
    """
    exc = sys.exc_info()[1]
    if exc is None:
        return
    _close_attempt(attempt_sink, attempts, status="error", usage=usage,
                   detail=type(exc).__name__)


# ------------------------------------------------------------------ context meter (§3.2)
#
# The meter rides beside the attempt sink and in the same fixed order (CONTEXT_METER C-14):
# final kwargs → _open_attempt → dispatched → _safe_api_call → usage. Nothing is awaited before
# the send (v3.3.2): the count runs in parallel and the API judges the size. Duck-typed on
# purpose: the hook lives in message_processor, which imports back into this package.

# The output items a single model pass produces. Anything else in a response's output — a
# web_search / code_interpreter / file_search / mcp_call / image_generation / tool-search call,
# and whatever type the API adds next — means the response ran more than one internal pass.
# Deliberately CONSERVATIVE: a client-side item type outside this set also reads as multi-pass,
# and all that costs is a usage the meter does not record (the dispatch's count stands).
# `mcp_list_tools` is NOT a pass: every request that offers an MCP server gets one per server,
# and a plain reply carrying them reports usage == count exactly (probed live 2026-09-30:
# 9,013 == 9,013 with three listings and one message).
_SINGLE_PASS_ITEM_TYPES = frozenset({"message", "reasoning", "function_call", "mcp_list_tools"})


# One wrapper's dispatches, in order: (dispatch seq, the kwargs that dispatch actually sent). A
# container retry is a second dispatch with its own kwargs, and the LIVE one is always the last.
_Dispatches = List[Tuple[int, Dict[str, Any]]]


def _meter_dispatch(meter: Optional[Any], request_params: Dict[str, Any], round_index: int,
                    seqs: Optional[_Dispatches]) -> None:
    """Register the request about to be sent (after `_open_attempt`, before the call)."""
    if meter is None or seqs is None:
        return
    seqs.append((meter.dispatched(request_params, round_index), request_params))


def _ran_hosted_tools(response: Any) -> bool:
    """Did this response's output carry anything but a single model pass's items?

    Read from the RESPONSE (the raw SDK object, or a stream's terminal `event.response`), never
    from the request's tool list: a request that offers web_search and does not use it is one
    pass. A response with no readable output list carries no evidence of hosted work."""
    output = getattr(response, "output", None)
    if not isinstance(output, (list, tuple)):
        return False
    for item in output:
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if item_type not in _SINGLE_PASS_ITEM_TYPES:
            return True
    return False


def _meter_usage(meter: Optional[Any], seqs: _Dispatches, usage: Dict[str, Any],
                 response: Any, *, completed: bool = True) -> None:
    """Hand the response's usage to the meter against the LIVE dispatch, with whether that
    response ran hosted tools (a multi-pass usage is a billing total the meter must not record).
    A response that came back at all means the turn's request completed — from here its overflow
    is not recoverable — unless the caller says it is a failed terminal that did nothing
    (`completed=False`, R4)."""
    if meter is None or not seqs:
        return
    meter.usage(seqs[-1][0], usage, multi_pass=_ran_hosted_tools(response))
    if completed:
        meter.request_completed()


def _failed_before_any_output(meter: Optional[Any], stream_error: BaseException,
                              request_params: Dict[str, Any], round_index: int,
                              seqs: Optional[_Dispatches], text: str,
                              saw_function_call: bool, response: Any) -> bool:
    """A `response.failed` terminal that is the API's context-length rejection and produced no
    text, no tool call and no hosted-tool work: the request never ran, so it must not mark the
    turn's request completed — that would make the overflow unrecoverable (CONTEXT_METER §3.5,
    v3.3.2 R4). A hosted call that already ran (a code_interpreter run, a search) is an effect."""
    if text or saw_function_call or _ran_hosted_tools(response):
        return False
    return _meter_overflow(meter, stream_error, request_params, round_index, seqs) is not None


def _meter_overflow(meter: Optional[Any], error: BaseException, request_params: Dict[str, Any],
                    round_index: int, seqs: Optional[_Dispatches] = None
                    ) -> Optional[BaseException]:
    """A real TOKEN context-length 400, re-expressed as the meter's `ContextOverLimit` carrying
    the kwargs the failing dispatch ACTUALLY sent (a container retry's, when there was one —
    R3-5); the meter's own overflow passes through as itself; None for anything else."""
    if meter is None:
        return None
    live = seqs[-1][1] if seqs else request_params
    return meter.overflow_from(error, live, round_index)


def _incomplete_reason(response) -> str:
    """Best-effort reason string from a `response.incomplete` terminal event."""
    details = getattr(response, "incomplete_details", None)
    if details is None:
        return "unknown"
    reason = getattr(details, "reason", None)
    if reason is None and isinstance(details, dict):
        reason = details.get("reason")
    return reason or "unknown"


def _stream_failure_error(response) -> Exception:
    """Build the exception a `response.failed` terminal event should raise.

    A failed stream is a real error, so — like the non-streaming path — it propagates to the
    caller. We surface the API's own error code/message when it carries one."""
    error = getattr(response, "error", None)
    code = getattr(error, "code", None)
    message = getattr(error, "message", None)
    if isinstance(error, dict):
        code = error.get("code", code)
        message = error.get("message", message)
    detail = message or code or "response.failed with no error detail"
    failure = RuntimeError(f"OpenAI streaming response failed: {detail}")
    # The API's structured code rides along even when the message is what gets shown, so
    # `is_context_length_error` can see a context-length rejection whose wording it does not
    # recognise (v3.3.2 R4). Still a plain RuntimeError: the attempt ledger records its type.
    setattr(failure, "code", code if isinstance(code, str) else None)
    return failure


async def _create_with_container_recovery(self, request_params: Dict[str, Any],
                                         operation_type: str,
                                         container_gone_sink: Optional[List[str]] = None,
                                         attempt_sink: Optional[Any] = None,
                                         attempts: Optional[List[Any]] = None,
                                         artifacts_sink: Optional[List[Dict[str, Any]]] = None,
                                         meter: Optional[Any] = None,
                                         round_index: int = 0,
                                         meter_seqs: Optional[_Dispatches] = None,
                                         **safe_call_kwargs):
    """`responses.create`, surviving a container that died since we verified it.

    The tool loop makes one Responses call per round with minutes of tool work between them, so
    a container confirmed alive at turn start can idle-expire before round 3. That 404 would
    otherwise fail the whole turn — the user gets an error instead of an answer, which is never
    a fair price for a sandbox nicety.

    On a container 404 we demote the tools array to `{"type": "auto"}` (a fresh throwaway
    container) and retry the SAME call once. Local tools already executed this turn are not
    replayed: only this one API call repeats. The dead id lands in `container_gone_sink` so the
    caller can drop its DB binding.

    W3: the retry runs in a container OpenAI minted for this one call, so the ids observed from
    here on are ephemeral. `mark_adoption_blocked` vetoes adoption for the rest of the turn
    BEFORE the retry goes out — the flag is the signal, because an observed id cannot say which
    kind of container it names.

    THE DEMOTED RETRY IS A SECOND ATTEMPT in the ledger, because it is a second request: the
    first is closed as the error it was, and the second is opened here and left live for the
    caller to close with its usage. Folding the two into one row would report a turn as costing
    one call when it cost two, which is exactly the accounting this event exists for. The second
    attempt names `container_recovery` as its own fork: inheriting the entry's reason left the one
    attempt that exists BECAUSE the container died indistinguishable from the one that lost it.
    """
    attempt_log = attempts if attempts is not None else []
    try:
        _open_attempt(attempt_sink, request_params, attempt_log)
        _meter_dispatch(meter, request_params, round_index, meter_seqs)
        return await self._safe_api_call(
            self.client.responses.create, operation_type=operation_type,
            **safe_call_kwargs, **request_params)
    except Exception as e:  # noqa: BLE001 — re-raised below unless it is a dead container
        if not is_container_gone(e):
            raise
        demoted, changed = demote_container_tools(request_params.get("tools"))
        if not changed:
            # A 404 mentioning "container" but no explicit container of ours to blame. Retrying
            # would fail identically.
            raise

        dead = persistent_container_ids(request_params.get("tools"))
        if container_gone_sink is not None:
            container_gone_sink.extend(dead)
        # W3: before the retry is issued, never after — whatever the ephemeral sandbox reports
        # must already be un-adoptable by the time it can be observed.
        mark_adoption_blocked(artifacts_sink)
        self.log_warning(
            f"Container {dead} died mid-turn — retrying this call with an ephemeral sandbox")

        retry_params = {**request_params, "tools": demoted}
        _close_attempt(attempt_sink, attempt_log, status="error", detail=type(e).__name__)
        _open_attempt(attempt_sink, retry_params, attempt_log,
                      fork_reason=FORK_CONTAINER_RECOVERY)
        _meter_dispatch(meter, retry_params, round_index, meter_seqs)
        return await self._safe_api_call(
            self.client.responses.create, operation_type=operation_type,
            **safe_call_kwargs, **retry_params)


def _collect_mcp_list_tools(mcp_tools_sink, item):
    """
    Harvest an mcp_list_tools output item into the caller's sink:
    {server_label: [{"name","description","input_schema"}, ...]}.
    Informational only (feeds the discovery cache) — never raises.
    """
    try:
        server_label = getattr(item, "server_label", None)
        tools = getattr(item, "tools", None) or []
        if not server_label or not tools:
            return
        normalized = []
        for t in tools:
            if isinstance(t, dict):
                name = t.get("name")
                description = t.get("description")
                schema = t.get("input_schema")
            else:
                name = getattr(t, "name", None)
                description = getattr(t, "description", None)
                schema = getattr(t, "input_schema", None)
            if name:
                normalized.append({"name": name, "description": description,
                                   "input_schema": schema})
        if normalized:
            mcp_tools_sink[server_label] = normalized
    except Exception:
        # Discovery caching must never interfere with response processing
        pass


def _capture_mcp_result(mcp_results_sink, item, server_label):
    """F12: harvest a completed mcp_call's output text into the caller's sink as
    {"tool_name", "output"} (capture order). MCP outputs are external derived artifacts —
    safe to persist, unlike local Slack-fetch/document results. Errored or empty calls are
    skipped, and truncation/budgeting happen later in build_result_digests. Never raises."""
    if mcp_results_sink is None:
        return
    try:
        if getattr(item, "error", None):
            return  # a failed call's "output" isn't a usable result
        output = getattr(item, "output", None)
        if not output:
            return
        mcp_results_sink.append({"tool_name": server_label or "mcp", "output": str(output)})
    except Exception:
        # Result capture must never interfere with response processing
        pass


def _progress_str(value: Any) -> Optional[str]:
    """A STRING field off a live SDK event, or None.

    Progress events are read straight off objects whose shape moves between SDK versions, and
    whatever comes back is rendered to a human. Anything that is not already a non-empty string
    is not a label — returning None is honest, where `str(value)` would put a repr on the card.
    """
    return value.strip() if isinstance(value, str) and value.strip() else None


def _event_item_id(event: Any) -> str:
    """The identity a progress event dedupes on: the item it belongs to, else its output index.

    Empty when the event carries neither, which the caller reads as "cannot dedupe this" — an
    unidentified duplicate is a repeated line, an over-eager dedupe is a missing one."""
    for name in ("item_id", "id", "output_index"):
        value = getattr(event, name, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int):
            return f"{name}:{value}"
    return ""


def _summary_index(event: Any) -> Optional[int]:
    """The summary part this event belongs to, or None when the SDK does not say.

    A response can carry several reasoning items and each item several summary parts, streamed
    interleaved — accumulating on anything coarser splices two narrations together."""
    index = getattr(event, "summary_index", None)
    return index if isinstance(index, int) and not isinstance(index, bool) else None


def _summary_part_text(part: Any) -> Optional[str]:
    """The text of one reasoning-summary part, across the object and raw-dict shapes."""
    if isinstance(part, dict):
        return _progress_str(part.get("text"))
    return _progress_str(getattr(part, "text", None))


def _summary_part_texts(item: Any) -> List[str]:
    """Every summary part on a COMPLETED reasoning item, in order.

    The complementary path to the streamed deltas: when a response arrives with its summaries
    already assembled (or an SDK version that does not stream the part events), this is where
    the narration is. Never raises — a reasoning item with an unexpected `summary` shape costs
    a progress line, not the response."""
    try:
        parts = getattr(item, "summary", None) or []
        if isinstance(parts, (str, bytes)):
            return []
        return [text for text in (_summary_part_text(p) for p in parts) if text]
    except Exception:  # noqa: BLE001 — progress observation never breaks a stream
        return []


def _hosted_status(item: Any) -> str:
    """"complete" or "failed" for a finished hosted call, off whatever the item admits to.

    An `error` field or a "failed" status is the only thing that makes a call a failure; an item
    that says nothing about how it went is read as complete, because that is what the API's
    silence has always meant here."""
    if getattr(item, "error", None):
        return "failed"
    status = getattr(item, "status", None)
    return "failed" if isinstance(status, str) and status.lower() == "failed" else "complete"


def _web_search_label(item: Any) -> Optional[str]:
    """What a completed `web_search_call` should be CALLED on a live surface.

    The search variant's queries (plural joined, because a fan-out of three is one call and one
    line), and for the other two action variants the thing the model actually did: the page it
    opened, the pattern it looked for. Never the page text."""
    queries = _web_search_queries(item)
    if queries:
        return " · ".join(queries)
    action = getattr(item, "action", None)
    for name in ("pattern", "url"):
        value = _progress_str(_action_field(action, name))
        if value:
            return value
    return None


def _mcp_label(item_or_event: Any) -> Optional[str]:
    """An MCP call's tool name when the SDK carries it, else the server it lives on.
    "Calling get_menu_trends…" says more than "Calling acmedata…", so the name wins."""
    for name in ("name", "tool_name", "server_label"):
        value = _progress_str(getattr(item_or_event, name, None))
        if value:
            return value
    return None


def _action_field(action: Any, name: str) -> Any:
    """One field off a web-search action, across both live shapes: `action` arrives as a
    plain dict on some SDK paths and as a model object on others."""
    if isinstance(action, dict):
        return action.get(name)
    return getattr(action, name, None) if action is not None else None


def _web_search_queries(item: Any) -> List[str]:
    """Every query a `web_search_call`'s search action carries, in order, deduped.

    `ActionSearch` (openai 3.10.0, `types/responses/response_function_web_search.py`)
    declares BOTH ``queries: Optional[List[str]] = None`` and ``query: Optional[str] =
    None``. A search can therefore arrive with the LIST populated and the scalar empty, so
    reading only `query` goes blind on exactly the turns this capture exists for. The list
    wins when present; the scalar is the fallback."""
    action = getattr(item, "action", None)
    raw = _action_field(action, "queries")
    values = list(raw) if isinstance(raw, (list, tuple)) else [_action_field(action, "query")]
    out: List[str] = []
    for value in values:
        text = str(value).strip() if value else ""
        if text and text not in out:
            out.append(text)
    return out


def _web_search_action_evidence(item: Any) -> Optional[str]:
    """A one-line record of what a `web_search_call` actually DID, per action variant.

    The SDK models `action` as a discriminated union of three variants, and each one holds
    different evidence — none of it page text:
      * ``search`` → the queries, plus `sources` (``ActionSearchSource.url``): the pages the
        search TOUCHED, which is strictly more than the answer happened to cite.
      * ``open_page`` → the ``url`` the model opened.
      * ``find_in_page`` → the ``pattern`` looked for and the ``url`` it was looked for in.

    A variant we don't recognise records nothing rather than raising — the union is the
    API's to extend, and a new member must not cost us the response. A typeless action
    (raw-dict paths, and fixtures) is read as a search, which is the only variant that
    carries queries at all."""
    action = getattr(item, "action", None)
    if action is None:
        return None
    action_type = _action_field(action, "type")
    if action_type == "open_page":
        url = _action_field(action, "url")
        return f"opened: {url}" if url else None
    if action_type == "find_in_page":
        pattern = _action_field(action, "pattern")
        url = _action_field(action, "url")
        if pattern and url:
            return f'found in page: "{pattern}" @ {url}'
        return f"found in page: {url}" if url else None
    if action_type not in (None, "search"):
        return None
    queries = _web_search_queries(item)
    raw_sources = _action_field(action, "sources")
    urls: List[str] = []
    for source in raw_sources if isinstance(raw_sources, (list, tuple)) else []:
        url = source.get("url") if isinstance(source, dict) else getattr(source, "url", None)
        if url and url not in urls:
            urls.append(str(url))
    parts = []
    if queries:
        parts.append(f"query: {'; '.join(queries)}")
    if urls:
        parts.append(f"sources: {', '.join(urls)}")
    return " | ".join(parts) or None


async def _close_stopped_stream(self: Any, response: Any, chars: int) -> None:
    """The user pressed Stop (§A.3.2): close the model stream rather than leaving it to drain
    unread. Best-effort — a close that fails changes nothing about what the user already has."""
    closer = getattr(response, "close", None)
    if callable(closer):
        try:
            closing = closer()
            if closing is not None and hasattr(closing, "__await__"):
                await closing
        except Exception as close_error:  # noqa: BLE001
            self.log_debug(f"Closing the stopped model stream failed: {close_error}")
    self.log_info(f"User stopped the stream after {chars} chars")


def _web_search_source_urls(item: Any, limit: int = 10) -> List[str]:
    """The URLs a completed search call's OWN action names as its sources, deduped, at most
    `limit` (agent surfaces §C.4: a step card cites only what that call touched — never the
    answer's aggregated citations). Empty for a non-search action or a call with no sources."""
    action = getattr(item, "action", None)
    if action is None or _action_field(action, "type") not in (None, "search"):
        return []
    raw = _action_field(action, "sources")
    urls: List[str] = []
    for source in raw if isinstance(raw, (list, tuple)) else []:
        url = source.get("url") if isinstance(source, dict) else getattr(source, "url", None)
        if isinstance(url, str) and url and url not in urls:
            urls.append(url)
        if len(urls) >= limit:
            break
    return urls


def _web_search_query(item: Any) -> Optional[str]:
    """The single query for the internal observer event (status cards, DEBUG logs).

    Not the capture record — that is :func:`_web_search_action_evidence`. Kept scalar
    because the event's consumers render one query; a multi-query search surfaces its
    first, which beats today's None when only `queries` is populated."""
    queries = _web_search_queries(item)
    return queries[0] if queries else None


def _url_citation_pairs(item: Any) -> List[Dict[str, str]]:
    """{"url", "title"} for each `url_citation` on an assistant message, deduped by url in
    first-seen order — what the answer actually CITED (the step cards' sources panel)."""
    out: List[Dict[str, str]] = []
    seen: set = set()
    for part in getattr(item, "content", None) or []:
        annotations = (part.get("annotations") if isinstance(part, dict)
                       else getattr(part, "annotations", None)) or []
        for ann in annotations:
            get = ann.get if isinstance(ann, dict) else (lambda k, a=ann: getattr(a, k, None))
            url, title = get("url"), get("title")
            if get("type") != "url_citation" or not isinstance(url, str) or not url or url in seen:
                continue
            seen.add(url)
            out.append({"url": url, "title": title if isinstance(title, str) else ""})
    return out


def _url_citations(item: Any) -> List[str]:
    """`<title> — <url>` for each `url_citation` on an assistant message's content parts,
    deduplicated by url in first-seen order (a search-heavy answer cites the same page from
    several paragraphs). Parts and annotations arrive as dicts or objects — handle both."""
    sources: List[str] = []
    seen: set = set()
    for part in getattr(item, "content", None) or []:
        annotations = (part.get("annotations") if isinstance(part, dict)
                       else getattr(part, "annotations", None)) or []
        for ann in annotations:
            if isinstance(ann, dict):
                ann_type, url, title = ann.get("type"), ann.get("url"), ann.get("title")
            else:
                ann_type = getattr(ann, "type", None)
                url = getattr(ann, "url", None)
                title = getattr(ann, "title", None)
            if ann_type != "url_citation" or not url or url in seen:
                continue
            seen.add(url)
            sources.append(f"{title} — {url}" if title else str(url))
    return sources


_CITE_SPAN_RE = re.compile("\ue200.*?(?:\ue201|$)", re.DOTALL)
_PUA_LEFTOVER_RE = re.compile("[\ue200-\ue20f]")
_WORDLIM_RE = re.compile(r"\[wordlim:\s*\d+\]")
_LINE_PREFIX_RE = re.compile(r"(?m)(?:^|(?<=\s))L\d+:[ \t]*")
_META_PREFIX_RE = re.compile(
    r"^\s*(?:Published|Crawled|Content type|Source|Total lines)\s*:[^;\n]*[;\n]?")


def _clean_snippet(text: Any) -> str:
    """Strip the transport noise the API wraps a web-search passage in, leaving prose.

    Live snippets (openai 3.10.0, `include=["web_search_call.results"]`) carry four kinds of
    junk that are meaningless to a later turn and cost digest budget: private-use cite
    markers (a U+E200…U+E201 span, sometimes with U+E202/U+2020 inside), a `[wordlim: N]`
    header, a `Published: …; Crawled: …;` metadata run at the front, and `L16:` line-number
    prefixes on opened pages. Everything else is kept verbatim — the identifiers and
    spellings this capture exists to preserve live in the prose."""
    if not text:
        return ""
    out = _CITE_SPAN_RE.sub("", str(text))
    out = _PUA_LEFTOVER_RE.sub("", out)
    out = _WORDLIM_RE.sub("", out)
    out = _LINE_PREFIX_RE.sub("", out)
    while True:
        stripped = _META_PREFIX_RE.sub("", out, count=1)
        if stripped == out:
            break
        out = stripped
    return " ".join(out.split())


# Separator between a web-search action's evidence line and the passages it actually read.
# Its presence in a captured `web_search` output is the only signal that the entry carries
# passage prose rather than a bare query or a `sources:` list, so tool_provenance imports it
# rather than repeating the literal.
WEB_SEARCH_PASSAGE_MARKER = " | read: "


def _web_search_results(item: Any) -> List[str]:
    """`<title> — <url>: <snippet>` for each passage a `web_search_call` actually read.

    Present only when the request asked for them (see :func:`_request_includes`); the SDK
    exposes them through `model_extra`, so `getattr` reaches them on model objects, and some
    paths hand the whole result over as a plain dict — both shapes are read, as in
    :func:`_action_field`. A result whose snippet cleans to nothing is dropped rather than
    recorded as a bare URL, which the action evidence already carries."""
    raw = item.get("results") if isinstance(item, dict) else getattr(item, "results", None)
    lines: List[str] = []
    for result in raw if isinstance(raw, (list, tuple)) else []:
        if isinstance(result, dict):
            title, url = result.get("title"), result.get("url")
            snippet = result.get("snippet")
        else:
            title = getattr(result, "title", None)
            url = getattr(result, "url", None)
            snippet = getattr(result, "snippet", None)
        body = _clean_snippet(snippet)
        if not body:
            continue
        label = " — ".join(str(part) for part in (title, url) if part)
        lines.append(f"{label}: {body}" if label else body)
    return lines


def _request_includes(function_call_sink: Optional[List[Dict[str, Any]]],
                      mcp_results_sink: Optional[List[Dict[str, Any]]],
                      tools: Optional[List[Any]],
                      search_sources: bool = False) -> Optional[List[str]]:
    """The `include` list for one Responses request, or None when it would be empty.

    Independent asks, each gated on the sink that consumes it:
      * `reasoning.encrypted_content` — a stateless tool loop (store=False) must round-trip
        reasoning items between rounds, so the function-call sink implies it.
      * `web_search_call.results` — the ~200-word passages the model actually read, asked
        for when a web-search tool is on the request AND either result memory is being
        collected or this is a tool-loop round. The loop carries the passages into the next
        round's input (see `_capture_hosted_carry`): a round with no reasoning item otherwise
        leaves the next one no record of what its searches found. Asking for it without the
        tool is a wasted parameter.
      * `code_interpreter_call.outputs` — what the sandbox printed, asked for when a
        code-interpreter tool is on a tool-loop round. The loop replays the round's sandbox
        calls whole (see `_capture_code_interpreter_call`); result memory never reads them, so
        its sink alone does not ask.

    Returning None when nothing applies keeps the request byte-identical to before this
    existed for every call that neither loops tools nor searches."""
    includes: List[str] = []
    if function_call_sink is not None:
        includes.append("reasoning.encrypted_content")
    tool_types = [tool.get("type") if isinstance(tool, dict) else getattr(tool, "type", None)
                  for tool in tools or []]
    searches = any(isinstance(t, str) and t.startswith("web_search") for t in tool_types)
    if searches and (mcp_results_sink is not None or function_call_sink is not None):
        includes.append("web_search_call.results")
    # Agent surfaces (plan step cards): each search's own sources, for its result line. Asked
    # for only by a caller showing step cards, so every other request is unchanged.
    if searches and search_sources:
        includes.append("web_search_call.action.sources")
    if function_call_sink is not None and "code_interpreter" in tool_types:
        includes.append("code_interpreter_call.outputs")
    return includes or None


def _web_search_evidence(item: Any) -> Optional[str]:
    """One `web_search_call`'s evidence line: what the action did, then the passages it read
    after :data:`WEB_SEARCH_PASSAGE_MARKER`. None when the action records nothing. Shared by
    result memory (:func:`_capture_web_search`) and the tool loop's round carry
    (:func:`_capture_hosted_carry`), so the two can never format a search differently."""
    evidence = _web_search_action_evidence(item)
    if not evidence:
        return None
    passages = _web_search_results(item)
    if passages:
        evidence = f"{evidence}{WEB_SEARCH_PASSAGE_MARKER}" + " || ".join(passages)
    return evidence


def _capture_hosted_carry(hosted_carry_sink: Optional[List[str]], item: Any) -> None:
    """Collect one round's hosted-tool findings for the tool loop to carry into the next round.

    The stateless loop (store=False) replays only reasoning items, sandbox calls and local call
    pairs, so a hosted `web_search_call` / `mcp_call` and what it returned vanish from the next
    round's input — and on a round with no reasoning item nothing else records them either (prod: a
    research job re-ran its searches for 161 rounds). Independent of result memory on purpose:
    `mcp_results_sink` is the caller's persisted provenance and must keep receiving exactly what
    it always has, while this sink is round-local and never persisted. Same text the result
    memory reads: :func:`_web_search_evidence` for a search, the completed output for an MCP
    call (errored or empty calls skipped, as in :func:`_capture_mcp_result`). No-ops when the
    sink is None; never raises."""
    if hosted_carry_sink is None:
        return
    try:
        item_type = getattr(item, "type", None)
        if item_type == "web_search_call":
            evidence = _web_search_evidence(item)
            if evidence:
                hosted_carry_sink.append(evidence)
        elif item_type == "mcp_call":
            if getattr(item, "error", None):
                return
            output = getattr(item, "output", None)
            if not output:
                return
            server_label = getattr(item, "server_label", None) or "mcp"
            hosted_carry_sink.append(f"{server_label}/{getattr(item, 'name', None)}: {output}")
    except Exception:
        # Carry capture must never interfere with response processing
        pass


def _capture_code_interpreter_call(function_call_sink: Optional[List[Dict[str, Any]]],
                                   item: Any) -> None:
    """Hand one finished `code_interpreter_call` to the tool loop, to be replayed next round.

    The loop is stateless (store=False): without the item itself the next round has no record
    that any code ran, and a build job starts over. Whatever the item's status — a failed run
    is something the next round needs to know about too. An item with no `id` is skipped, and a
    null `code` goes back as "": the API answers either with a 400 on input, though it can
    return a call cut short with no code. No-ops when the sink is None."""
    if function_call_sink is None or not getattr(item, "id", None):
        return
    replay = item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else None
    if replay is not None:
        replay.setdefault("code", "")
    function_call_sink.append({"type": "code_interpreter_call", "item": replay})


def _capture_web_search(mcp_results_sink: Optional[List[Dict[str, Any]]], item: Any) -> None:
    """F12: harvest web-search EVIDENCE into the same result-memory sink the MCP capture
    feeds, as {"tool_name": "web_search", "output": …} entries in capture order.

    Why it exists: we are stateless (store=False, history rebuilt from Slack), so between
    turns the model loses its queries, the pages it read and its citations. F7 recorded the
    bare name `web_search` with an empty gist — "you used web search" and nothing else.
    Challenged on a fact it HAD looked up, the likeliest continuation became "I made that
    up": observed live as a false retraction of a correct, sourced answer.

    Two item shapes feed it, and they answer different questions — the action says what the
    search DID, the citations say what the answer STANDS ON:
      * `web_search_call` → :func:`_web_search_action_evidence`, one line per action.
      * an assistant `message` → its `url_citation` annotations, as one `sources: …` entry.

    On trusting annotations here: `_note_container` deliberately refuses
    `container_file_citation` for sandbox files, because the container listing is a strict
    superset of them. Web search has no such listing — the action's own `sources` cover only
    the calls that report them, and `url_citation` is the only signal for which pages the
    ANSWER used — so here the annotations are evidence in their own right, not a bonus.

    The passages the search READ are captured too, appended to the action evidence as
    `read: <title> — <url>: <snippet> || …` and cleaned by :func:`_clean_snippet`. Evidence
    alone was not enough: challenged on an exact identifier it had read off a page, the bot
    could re-state its queries but could not check its own spelling, and over-retracted. The
    passages are a derived artifact of the same class as MCP results and document
    extractions, which the DB already holds. They persist and replay into every later turn,
    so nothing is capped here: truncation and budgeting happen later in
    build_result_digests, and the `enable_tool_result_memory` gate is applied where the MCP
    entries' is — at persist time in the text handler, not at capture. Never raises; no-ops when the sink is None."""
    if mcp_results_sink is None:
        return
    try:
        if getattr(item, "type", None) == "web_search_call":
            evidence = _web_search_evidence(item)
            if evidence:
                mcp_results_sink.append({"tool_name": "web_search", "output": evidence})
            return
        sources = _url_citations(item)
        if sources:
            mcp_results_sink.append(
                {"tool_name": "web_search", "output": "sources: " + "; ".join(sources)})
    except Exception:
        # Evidence capture must never interfere with response processing
        pass


def _response_finished_cleanly(response: Any) -> bool:
    """Did this response run to the end, rather than being cut short?

    Only the wedge check needs this. A response truncated by `max_output_tokens` or a content
    filter can carry a `code_interpreter_call` that was still IN FLIGHT when the cut came, and its
    non-terminal status says nothing about the container's health — marking it would drop the
    thread's binding and cost the conversation its sandbox continuity for no reason, which is the
    kind of loss that gets reported months later as "it forgot my file".

    A response that does not state a status is read as finished, the same silence the rest of this
    module trusts: the alternative is treating every healthy call as suspect.
    """
    status = getattr(response, "status", None)
    return not (isinstance(status, str) and status and status.lower() != "completed")


def _note_container(artifacts_sink, item, response_finished: bool = True):
    """F32: record the code-interpreter container so the caller can LIST the files it wrote.

    The container listing is the only artifact source. We deliberately do NOT harvest
    `container_file_citation` annotations: they appear only when the model writes a
    `sandbox:` link (which we forbid — dead in Slack), the listing is a strict superset of
    them anyway, and a citation could name the USER'S OWN mounted attachment, which the
    listing's `source == "assistant"` filter would otherwise have excluded.

    ALSO the third wedge channel, and the only one that catches the interactive shape. Measured
    live 2026-09-15 against a container whose kernel had been OOM-killed out of band: the turn
    raises NOTHING. The `code_interpreter_call` item arrives terminal with `status="interpreting"`
    and `outputs=[]`, then `response.completed` with `error=null` — the model narrates "the
    sandbox errored" and the id would be adopted again, leaving the thread bound to a sandbox that
    cannot run code. A healthy call ends `status="completed"`, so a terminal status that is
    anything else means the container could not run the code, and the id is marked: the guards
    already built off the marker do the rest (no adoption, no pinning, the binding dropped).

    Every caller is a TERMINAL point — `response.output_item.done`, or iterating `response.output`
    on a finished response — which is what makes the status safe to read this way. A status the
    item does not state is read as fine, the same silence `_hosted_status` trusts: guessing wedged
    from a missing field would unbind every healthy container in the deployment.

    `response_finished` is the one thing an item cannot tell us: the non-streaming callers pass
    their response's own status through it, because a TRUNCATED response carries calls that never
    got to finish and whose status is therefore not evidence about the container. The streaming
    caller leaves it at the default — `response.output_item.done` is terminal for that item by
    definition, and it is the shape the live evidence came from.

    Never raises: losing a container costs files, not the response.
    """
    if artifacts_sink is None:
        return
    try:
        container_id = getattr(item, "container_id", None)
        if container_id:
            artifacts_sink.append({"container_id": container_id})
            status = getattr(item, "status", None)
            if (response_finished and isinstance(status, str) and status
                    and status.lower() != "completed"):
                mark_container_wedged(artifacts_sink, [container_id])
    except Exception:
        pass


def _log_service_tier_echo(self, request_params: Dict[str, Any], response: Any) -> None:
    """W2: what the API actually SERVED when we paid for the fast tier.

    An honored fast request echoes `service_tier: "fast"` (GPT-6.3 Astra, probed 2026-12-11)
    or `"priority"` (earlier models); a silent downgrade to the
    standard pool echoes `"default"` — same 2x bill, none of the speed, and nothing else in the
    stack would ever notice. Only logged when fast was actually requested, so a standard
    deployment stays silent.

    Called against the response object the path has in hand: the completed response on the
    non-streaming paths, and `response.created` on the streaming ones — the tier is settled at
    creation, and reading it at the terminal event would lose it on every stream that never
    reaches one (interruption, stale-send suppression, a raising callback).
    """
    if request_params.get("service_tier") != "fast":
        return
    echoed = getattr(response, "service_tier", None)
    verdict = ("honored" if echoed in ("fast", "priority")
               else "downgraded" if echoed == "default" else "unknown")
    self.log_info(f"[service_tier] requested=fast echoed={echoed!r} ({verdict})")


async def create_text_response(
    self,
    messages: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,  # Don't store by default for stateless operation
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    usage_sink: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    meter: Optional[Any] = None,
    round_index: int = 0,
) -> str:
    """
    Create a text response using the Responses API
    
    Args:
        messages: List of message dictionaries
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        top_p: Nucleus sampling parameter (not supported by GPT-5 reasoning models)
        system_prompt: System instructions
        reasoning_effort: For GPT-5 models (minimal, low, medium, high)
        verbosity: For GPT-5 models (low, medium, high)
        store: Whether to store the response (default False for stateless)
    
    Returns:
        Generated text response
    """
    model = model or config.gpt_model
    temperature = temperature if temperature is not None else config.default_temperature

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        store=store,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="plain",
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating text response with model {model}, temp {temperature}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    try:
        # Determine operation type based on reasoning effort and context
        # All text operations use the same timeout regardless of reasoning level
        operation_type = "text_normal"

        # API call with enforced timeout wrapper
        _open_attempt(attempt_sink, request_params, attempts)
        _meter_dispatch(meter, request_params, round_index, meter_seqs)
        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type=operation_type,
            **request_params
        )

        usage_captured = _capture_usage(usage_sink, response)
        _meter_usage(meter, meter_seqs, usage_captured, response)
        _log_service_tier_echo(self, request_params, response)
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)

        output_text = _join_output_text(response)

        self.log_info(f"Generated response: {len(output_text)} chars")
        return output_text

    except Exception as e:
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(f"Text response rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        self.log_error(f"Error creating text response: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)

async def create_text_response_with_tools(
    self,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,
    return_metadata: bool = False,
    function_call_sink: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    usage_sink: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    mcp_tools_sink: Optional[Dict[str, Any]] = None,
    mcp_results_sink: Optional[List[Dict[str, Any]]] = None,
    artifacts_sink: Optional[List[Dict[str, Any]]] = None,
    container_gone_sink: Optional[List[str]] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    meter: Optional[Any] = None,
    round_index: int = 0,
    hosted_carry_sink: Optional[List[str]] = None,
) -> str:
    """
    Create text response with tools (e.g., web search)

    Args:
        messages: Conversation messages
        tools: List of tools to enable (e.g., [{"type": "web_search"}])
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling
        system_prompt: System prompt to use
        reasoning_effort: Reasoning effort for GPT-5 reasoning models
        verbosity: Output verbosity for GPT-5 reasoning models
        store: Whether to store the response
        function_call_sink: Optional list; completed local function_call items
            ({"call_id","name","arguments"}) are appended for the tool loop, along with the
            reasoning and code_interpreter_call items it replays (as {"type","item"})
        tool_choice: Optional tool_choice override (e.g. "none" when the loop caps out)
        hosted_carry_sink: Optional list; the tool loop's round-local record of what this
            round's hosted tools found (see `_capture_hosted_carry`)

    Returns:
        Generated text response
    """
    model = model or config.gpt_model

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        store=store,
        tools=tools,
        tool_choice=tool_choice,
        # Stateless tool loop: reasoning items must round-trip between rounds, which
        # requires their encrypted content when store=False. Web-search passages and sandbox
        # outputs ride the same parameter — see _request_includes.
        include=_request_includes(function_call_sink, mcp_results_sink, tools),
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="tools",
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating text response with tools using model {model}, tools: {tools}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    try:
        # Determine operation type based on reasoning effort and context
        # All text operations use the same timeout regardless of reasoning level
        operation_type = "text_normal"

        # API call with enforced timeout wrapper
        response = await _create_with_container_recovery(
            self, request_params, operation_type,
            container_gone_sink=container_gone_sink,
            attempt_sink=attempt_sink, attempts=attempts,
            artifacts_sink=artifacts_sink,
            meter=meter, round_index=round_index, meter_seqs=meter_seqs,
        )

        usage_captured = _capture_usage(usage_sink, response)
        _meter_usage(meter, meter_seqs, usage_captured, response)
        _log_service_tier_echo(self, request_params, response)
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)

        # Text first (seams and all — see _join_output_text); the loop below is tool bookkeeping.
        output_text = _join_output_text(response)
        tools_actually_used = []

        if response.output:
            for item in response.output:
                # Check for tool usage by examining output item types
                item_type = getattr(item, "type", None)
                if item_type == "mcp_call":
                    # Extract MCP server label for attribution
                    server_label = getattr(item, "server_label", None)
                    if server_label and server_label not in tools_actually_used:
                        tools_actually_used.append(server_label)
                    elif not server_label and "mcp" not in tools_actually_used:
                        tools_actually_used.append("mcp")
                    # F12: capture the completed call's output text (MCP results are external
                    # derived artifacts, safe to persist). Skip errored/empty calls.
                    _capture_mcp_result(mcp_results_sink, item, server_label)
                    _capture_hosted_carry(hosted_carry_sink, item)
                elif item_type == "web_search_call":
                    if "web_search" not in tools_actually_used:
                        tools_actually_used.append("web_search")
                    # F12: the query — the bare name alone leaves a later turn nothing to
                    # recall about its own search.
                    _capture_web_search(mcp_results_sink, item)
                    _capture_hosted_carry(hosted_carry_sink, item)
                elif item_type == "code_interpreter_call":
                    # F32: the model ran Python in the sandbox. Record the container so the
                    # caller can LIST the files it wrote.
                    #
                    # Why listing and not annotations: a `container_file_citation` annotation
                    # only appears when the model writes a `sandbox:` markdown link to the
                    # file — and we explicitly tell it not to (those links are dead in Slack).
                    # Verified live: prompt says "no links" -> 0 annotations, files still on
                    # disk in the container. The container listing is the source of truth;
                    # annotations are a bonus when the model happens to cite.
                    if "code_interpreter" not in tools_actually_used:
                        tools_actually_used.append("code_interpreter")
                    # The response's own status rides along: a truncated response's in-flight
                    # call must not be read as a wedged container.
                    _note_container(artifacts_sink, item,
                                    response_finished=_response_finished_cleanly(response))
                    _capture_code_interpreter_call(function_call_sink, item)
                elif item_type == "function_call" and function_call_sink is not None:
                    # Local function call — collected for the tool loop, not part of the text
                    function_call_sink.append({
                        "type": "function_call",
                        "call_id": getattr(item, "call_id", None),
                        "name": getattr(item, "name", None),
                        "arguments": getattr(item, "arguments", None) or "{}",
                    })
                elif item_type == "reasoning" and function_call_sink is not None:
                    # Reasoning items must be replayed with their function_call in the next
                    # round (stateless store=False requires encrypted reasoning round-trip)
                    function_call_sink.append({
                        "type": "reasoning",
                        "item": item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else None,
                    })

                elif item_type == "mcp_list_tools" and mcp_tools_sink is not None:
                    # Tool discovery payload — informational cache (server -> tools)
                    _collect_mcp_list_tools(mcp_tools_sink, item)
                elif item_type == "message":
                    # F12: the pages the answer cited. Only web search produces
                    # `url_citation`, so this no-ops on every other turn.
                    _capture_web_search(mcp_results_sink, item)

        if tools_actually_used:
            self.log_info(f"Generated response with tools: {len(output_text)} chars, used: {', '.join(tools_actually_used)}")
        else:
            self.log_info(f"Generated response with tools: {len(output_text)} chars (no tools invoked)")

        if return_metadata:
            # return_metadata=True hands back the metadata dict; the declared
            # `-> str` describes only the common, text-only contract.
            return {"text": output_text, "tools_used": tools_actually_used}  # type: ignore[return-value]
        return output_text

    except Exception as e:
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(f"Response with tools rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        error_msg = str(e)
        if "mcp server" in error_msg.lower() and ("404" in error_msg or "424" in error_msg):
            # Same as the streaming twin: the handler retries without the failed server, so an
            # MCP connection error is a WARNING, not a crash-shaped traceback.
            self.log_warning(f"MCP connection failed (will retry without failed server): {error_msg}")
        else:
            self.log_error(f"Error creating response with tools: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)

async def create_streaming_response(
    self,
    messages: List[Dict[str, Any]],
    stream_callback: Callable[[str], Any],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,
    tool_callback: Optional[Callable[[str, str], Any]] = None,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    usage_sink: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    hidden_suppression_sink: Optional[List[BaseException]] = None,
    meter: Optional[Any] = None,
    round_index: int = 0,
    stop_check: Optional[Callable[[], bool]] = None,
) -> str:
    """
    Create a streaming text response using the Responses API

    ``stop_check`` (agent surfaces §A.3.2): polled before each event; True closes the model
    stream and returns what was forwarded, with no completion flush.

    Args:
        messages: List of message dictionaries
        stream_callback: Function to call with text chunks as they arrive
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        top_p: Nucleus sampling parameter (not supported by GPT-5 reasoning models)
        system_prompt: System instructions
        reasoning_effort: For GPT-5 models (minimal, low, medium, high)
        verbosity: For GPT-5 models (low, medium, high)
        store: Whether to store the response (default False for stateless)
        tool_callback: Optional callback for tool events (event_type, status)
        hidden_suppression_sink: the caller's list of stale-send refusals it has already
            decided to buffer through (see `_hidden_for`). A callback suppression found in
            it switches this call to hidden-buffer mode — the stream runs to completion, the
            callback is never invoked again, and a later generation failure re-raises the
            STORED suppression instead of itself.

    Returns:
        Complete generated text response
    """
    model = model or config.gpt_model
    temperature = temperature if temperature is not None else config.default_temperature

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        stream=True,
        store=store,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="plain",
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating streaming response with model {model}, temp {temperature}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    # A refusal an EARLIER round of this turn already hid (the tool loop passes one sink through
    # every round): this call starts hidden and never opens a surface of its own.
    hidden: Optional[BaseException] = (hidden_suppression_sink[0]
                                       if hidden_suppression_sink else None)
    try:
        # Determine operation type based on reasoning effort and context
        # All text operations use the same timeout regardless of reasoning level
        operation_type = "text_normal"

        _open_attempt(attempt_sink, request_params, attempts)
        _meter_dispatch(meter, request_params, round_index, meter_seqs)
        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type=operation_type,
            **request_params
        )

        complete_text = ""
        # The output item the text deltas are currently arriving from. When it changes mid-reply
        # a hosted tool ran in between, and the two halves need a seam (_segment_separator).
        text_item_index: Optional[int] = None
        # A `response.failed` terminal event records its error here; we flush the callback
        # first (below) and raise it after the loop so it propagates like any other API error.
        stream_error: Optional[Exception] = None

        # Process streaming events with timeout protection
        stopped = False
        async for event in self._safe_stream_iteration(response, operation_type):
            if stop_check is not None and stop_check():
                stopped = True
                break
            try:
                
                # Get event type
                event_type = getattr(event, 'type', 'unknown')
                
                if event_type == "response.created":
                    self.log_info("Stream started")
                    # W2: the served tier is known at CREATION, not at the terminal event. A
                    # stream that is interrupted, suppressed by the stale-send guard, or ended
                    # by a callback failure never reaches its terminal — and a downgrade we
                    # were billed for would go unrecorded. Read it here, once per request.
                    _log_service_tier_echo(self, request_params,
                                           getattr(event, "response", None))
                    continue
                elif event_type == "response.output_item.added":
                    continue  # Skip without logging
                elif event_type in ["response.output_item.delta", "response.output_text.delta"]:
                    # Extract text from delta event
                    text_chunk = None
                    
                    # For response.output_text.delta, the text is directly in event.delta
                    if event_type == "response.output_text.delta" and hasattr(event, 'delta'):
                        text_chunk = event.delta
                    # For response.output_item.delta, need to dig deeper
                    elif hasattr(event, 'delta') and event.delta:
                        if hasattr(event.delta, 'content') and event.delta.content:
                            for content in event.delta.content:
                                if hasattr(content, 'text') and content.text:
                                    text_chunk = content.text
                                    break
                    
                    # If we found text, process it
                    if text_chunk:
                        # New output item after text already streamed = a hosted tool ran in the
                        # middle of the reply. Seam the halves, and send the separator through the
                        # callback too so Slack shows the same text we return.
                        item_index = getattr(event, 'output_index', None)
                        if text_item_index is not None and item_index != text_item_index:
                            text_chunk = _segment_separator(complete_text) + text_chunk
                        text_item_index = item_index
                        complete_text += text_chunk
                        if hidden is None:
                            try:
                                result = stream_callback(text_chunk)
                                # If the callback returns a coroutine, await it
                                if hasattr(result, '__await__'):
                                    await result
                            except Exception as callback_error:
                                hidden = _hidden_for(hidden_suppression_sink, callback_error)
                                if hidden is not None:
                                    self.log_info(
                                        "Stale refusal at the first surface — buffering the "
                                        "rest of this generation with nothing visible")
                                elif _is_suppression(callback_error):
                                    raise   # the room moved on: end the attempt, not an error
                                else:
                                    self.log_warning(
                                        f"Stream callback error: {callback_error}")
                    continue
                elif event_type == "response.output_item.done":
                    # Extract MCP server_label from completed items for attribution
                    if hasattr(event, 'item'):
                        item = event.item
                        item_type = getattr(item, 'type', None)
                        if item_type == 'mcp_call':
                            server_label = getattr(item, 'server_label', None)
                            tool_error = getattr(item, 'error', None)
                            if tool_error:
                                self.log_warning(f"MCP call error: {tool_error}")
                            if tool_callback and server_label:
                                tool_id = f"mcp:{server_label}"
                                try:
                                    result = tool_callback(tool_id, "completed")
                                    if result and hasattr(result, '__await__'):
                                        await result
                                except Exception as e:
                                    self.log_warning(f"Tool callback error for MCP completion: {e}")
                    continue
                elif event_type in ["response.done", "response.completed",
                                     "response.incomplete", "response.failed"]:
                    resp = getattr(event, "response", None)
                    # Usage rides the terminal event's response object on every outcome, not
                    # just success — capture it so token budgeting doesn't fall back to chars/4.
                    usage_captured = _capture_usage(usage_sink, resp)
                    ran = True
                    if event_type == "response.failed":
                        stream_error = _stream_failure_error(resp)
                        self.log_error(
                            f"Stream failed after {len(complete_text)} chars: {stream_error}")
                        ran = not _failed_before_any_output(
                            meter, stream_error, request_params, round_index, meter_seqs,
                            complete_text, False, resp)
                    _meter_usage(meter, meter_seqs, usage_captured, resp, completed=ran)
                    if event_type == "response.incomplete":
                        # Truncated (e.g. max_output_tokens / content filter) but the partial
                        # text is real — return it, exactly as the non-streaming path returns
                        # whatever text a response carries regardless of status.
                        self.log_warning(
                            f"Stream incomplete ({_incomplete_reason(resp)}) after "
                            f"{len(complete_text)} chars")
                    elif event_type != "response.failed":
                        self.log_info("Stream completed")
                    # Always signal completion so the callback flushes any buffered text — a
                    # failed/incomplete stream that skips this leaves the buffer stuck forever.
                    # Skipped in hidden-buffer mode: there is no surface to flush INTO, and the
                    # whole answer is returned below for reconsideration to deliver.
                    if hidden is None:
                        try:
                            result = stream_callback(None)  # type: ignore[arg-type]  # None = the terminal flush signal
                            # If the callback returns a coroutine, await it
                            if hasattr(result, '__await__'):
                                await result
                        except Exception as callback_error:
                            hidden = _hidden_for(hidden_suppression_sink, callback_error)
                            if hidden is None and _is_suppression(callback_error):
                                raise   # the room moved on: nothing flushes, nothing posts
                            if hidden is None:
                                self.log_warning(
                                    f"Stream completion callback error: {callback_error}")
                    break
                elif event_type and ("call" in event_type or "tool" in event_type):
                    # Handle specific tool events
                    if tool_callback:
                        try:
                            result = None
                            if event_type == "response.web_search_call.in_progress":
                                result = tool_callback("web_search", "started")
                            elif event_type == "response.web_search_call.searching":
                                result = tool_callback("web_search", "searching")
                            elif event_type == "response.web_search_call.completed":
                                result = tool_callback("web_search", "completed")
                            elif event_type == "response.file_search_call.in_progress":
                                result = tool_callback("file_search", "started")
                            elif event_type == "response.file_search_call.searching":
                                result = tool_callback("file_search", "searching")
                            elif event_type == "response.file_search_call.completed":
                                result = tool_callback("file_search", "completed")
                            elif event_type == "response.image_generation_call.in_progress":
                                result = tool_callback("image_generation", "started")
                            elif event_type == "response.image_generation_call.generating":
                                result = tool_callback("image_generation", "generating")
                            elif event_type == "response.image_generation_call.completed":
                                result = tool_callback("image_generation", "completed")
                            elif event_type == "response.code_interpreter_call.in_progress":
                                result = tool_callback("code_interpreter", "started")
                            elif event_type == "response.code_interpreter_call.interpreting":
                                result = tool_callback("code_interpreter", "interpreting")
                            elif event_type == "response.code_interpreter_call.completed":
                                result = tool_callback("code_interpreter", "completed")
                            elif event_type == "response.mcp_list_tools.in_progress":
                                result = tool_callback("mcp", "discovering_tools")
                            elif event_type == "response.mcp_list_tools.completed":
                                result = tool_callback("mcp", "tools_discovered")
                            elif event_type == "response.mcp_call.in_progress":
                                # Extract server_label for attribution
                                event_data = getattr(event, "data", event)
                                server_label = getattr(event, "server_label", None) or getattr(event_data, "server_label", None)
                                tool_id = f"mcp:{server_label}" if server_label else "mcp"
                                result = tool_callback(tool_id, "calling")
                            elif event_type == "response.mcp_call.completed":
                                event_data = getattr(event, "data", event)
                                server_label = getattr(event, "server_label", None) or getattr(event_data, "server_label", None)
                                tool_id = f"mcp:{server_label}" if server_label else "mcp"
                                result = tool_callback(tool_id, "completed")

                            # If the tool callback returns a coroutine, await it
                            if result and hasattr(result, '__await__'):
                                await result
                        except Exception as tool_callback_error:
                            self.log_warning(f"Tool callback error: {tool_callback_error}")
                    continue
                else:
                    # Only log unhandled events for debugging
                    pass

            except Exception as event_error:
                if _is_suppression(event_error):
                    raise   # a refused surface ends the attempt; it is not one bad event
                self.log_warning(f"Error processing stream event: {event_error}")
                continue

        # A failed terminal event is raised here (outside the per-event try that would have
        # swallowed it) so it propagates like every other API error.
        if stopped:
            await _close_stopped_stream(self, response, len(complete_text))
        if stream_error is not None:
            raise stream_error
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)
        self.log_info(f"Generated streaming response: {len(complete_text)} chars")
        return complete_text

    except Exception as e:
        if _is_suppression(e):
            # NOT an API error: the guard refused a surface because the conversation moved on,
            # before Slack was called. One line, carrying the evidence, and the attempt ends here.
            self.log_warning(f"Streaming attempt ended without posting — {e}")
            raise
        if hidden is not None:
            # Ruling 5, fail closed: the generation failed AFTER the refusal, so there is no
            # complete draft to reconsider — and a partial one must never be offered. The
            # turn's outcome is the STORED suppression, which forecloses the retry, the
            # interruption notice and every other rescue the failure would otherwise trigger.
            self.log_warning(
                f"Streaming failed after a hidden stale refusal — reporting the suppression "
                f"rather than the failure ({e})")
            raise hidden from e
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(f"Streaming response rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        self.log_error(f"Error creating streaming response: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)

async def create_streaming_response_with_tools(
    self,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    stream_callback: Callable[[str], Any],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    effort_override: Optional[str] = None,
    reasoning_summary: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,
    tool_callback: Optional[Callable[[str, str], Any]] = None,
    function_call_sink: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    usage_sink: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    mcp_tools_sink: Optional[Dict[str, Any]] = None,
    mcp_results_sink: Optional[List[Dict[str, Any]]] = None,
    tool_event_callback: Optional[Callable[[Dict[str, Any]], Any]] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    artifacts_sink: Optional[List[Dict[str, Any]]] = None,
    container_gone_sink: Optional[List[str]] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    hidden_suppression_sink: Optional[List[BaseException]] = None,
    meter: Optional[Any] = None,
    round_index: int = 0,
    hosted_carry_sink: Optional[List[str]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    include_search_sources: bool = False,
) -> str:
    """
    Create streaming text response with tools (e.g., web search)

    Args:
        messages: Conversation messages
        tools: List of tools to enable (e.g., [{"type": "web_search"}])
        stream_callback: Function to call with text chunks as they arrive
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling
        system_prompt: System prompt to use
        reasoning_effort: Reasoning effort for GPT-5 reasoning models
        effort_override: This call's departure from `reasoning_effort`. On GPT-6 it rides a
            trailing `configuration_update` input item so the prompt cache survives; on every
            other family it replaces the top-level effort. See `_build_request_params`.
        verbosity: Output verbosity for GPT-5 reasoning models
        store: Whether to store the response
        tool_callback: Optional callback for tool events (event_type, status)
        function_call_sink: Optional list; completed local function_call items are
            appended for the tool loop, along with the reasoning and code_interpreter_call
            items it replays (as {"type","item"}). When the round contains function calls, its
            text deltas are suppressed (they're pre-tool preamble, not the answer)
            and the completion flush (stream_callback(None)) is skipped so the loop
            can run another round.
        tool_choice: Optional tool_choice override (e.g. "none" when the loop caps out)
        reasoning_summary: "auto" asks the model to narrate its reasoning as summary parts.
            Only a caller that also passes ``progress_callback`` has anywhere to put them.
        progress_callback: Optional SYNCHRONOUS observer for LIVE progress. Distinct from
            ``tool_event_callback``, which reports COMPLETED work and is what the caller's
            counters and provenance are built from — nothing arriving here may be counted.
            Each payload is
            ``{"kind": "summary"|"hosted", "state": "delta"|"done"|"start"|"complete"|"failed",
            "request_seq": int, "item_id": str, "summary_index": int|None,
            "tool": "web_search"|"code_interpreter"|"mcp"|None, "label": str|None,
            "text": str|None}``, where ``label`` is a completed search's queries (joined with
            " · ") or an MCP tool name. It must not block: it is called between two tokens of a
            live stream, which is the exact place this mechanism exists to keep clear.
        hidden_suppression_sink: the caller's registered stale-send refusals (see
            `_hidden_for`). ONE sink is threaded through every round of a tool loop, so a
            refusal hidden in round 1 keeps rounds 2..N silent too — and a generation failure
            in any of them re-raises the stored suppression instead of itself (ruling 5).
        hosted_carry_sink: Optional list; the tool loop's round-local record of what this
            round's hosted tools found (see `_capture_hosted_carry`)
        stop_check: Optional SYNCHRONOUS predicate, polled before each event (agent surfaces
            §A.3.2). True means the user pressed Stop: the model stream is closed, nothing more
            is consumed or forwarded, no completion flush is sent, and the text forwarded so
            far is returned. Hosted payloads to ``progress_callback`` also carry ``call_id``
            (the call's item id, resolved through ``response.output_item.added``) and, on a
            completed web search, ``sources`` (that call's own action source URLs).

    Returns:
        Complete generated text response
    """
    model = model or config.gpt_model

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        effort_override=effort_override,
        reasoning_summary=reasoning_summary,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        stream=True,
        store=store,
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=True,
        # Stateless tool loop: reasoning items must round-trip between rounds, which
        # requires their encrypted content when store=False. Web-search passages and sandbox
        # outputs ride the same parameter — see _request_includes.
        include=_request_includes(function_call_sink, mcp_results_sink, tools,
                                  search_sources=include_search_sources),
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="tools",
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating streaming response with tools using model {model}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    # Already hidden when an earlier round of this turn's tool loop was refused a surface.
    hidden: Optional[BaseException] = (hidden_suppression_sink[0]
                                       if hidden_suppression_sink else None)
    try:
        # Determine operation type based on reasoning effort and context
        # Determine operation type - all text operations use same timeout regardless of reasoning/tools
        if tools:
            operation_type = "text_with_tools"  # 2.5 minutes
        else:
            operation_type = "text_normal"  # 2.5 minutes

        response = await _create_with_container_recovery(
            self, request_params, operation_type,
            container_gone_sink=container_gone_sink,
            attempt_sink=attempt_sink, attempts=attempts,
            artifacts_sink=artifacts_sink,
            meter=meter, round_index=round_index, meter_seqs=meter_seqs,
        )

        complete_text = ""
        # The output item the text deltas are currently arriving from. When it changes mid-reply
        # a hosted tool ran in between, and the two halves need a seam (_segment_separator).
        text_item_index: Optional[int] = None
        # Tool-loop round state: once a local function_call appears in this round, further
        # text deltas are preamble ("let me check…") — don't stream them to the user.
        saw_function_call = False
        # A `response.failed` terminal event records its error here; it is raised after the
        # loop (a hard failure has no next round) so it propagates like any other API error.
        stream_error: Optional[Exception] = None

        async def _emit_tool_event(payload: Dict[str, Any]) -> None:
            """F30.1: hand a structured server-tool event to an internal observer (the deep
            research card consumes web_search/mcp completions here). Best-effort — observation
            must never break streaming; interactive callers pass no callback."""
            if not tool_event_callback:
                return
            try:
                r = tool_event_callback(payload)
                if r is not None and hasattr(r, "__await__"):
                    await r
            except Exception as e:  # noqa: BLE001
                self.log_warning(f"tool_event_callback error: {e}")

        # --- live progress (F38) -------------------------------------------------------
        # A SEPARATE channel from the completion events above, and the separation is the
        # contract: `tool_event_callback` says "this finished" and is what the consumer's
        # counters and provenance are built from; everything below says "here is what is
        # happening", and a consumer must never count it.
        #
        # SYNCHRONOUS by contract. It is called between two tokens of a live stream, so an
        # observer that could await would be putting its own I/O inside the model's event
        # path — the exact cost this whole mechanism exists to remove.
        #
        # Buffers are request-local and die with the request; `request_seq` is what keeps one
        # round's item ids from colliding with the next round's.
        request_seq = _next_request_seq()
        summaries: Dict[Tuple[int, str, Optional[int]], str] = {}
        hosted_seen: set = set()
        # output_index -> item id, from `response.output_item.added`: a lifecycle event that
        # names only its index still resolves to the call it belongs to (§C.4).
        item_ids_by_index: Dict[int, str] = {}

        def _call_id(event: Any) -> str:
            """The item id a hosted event belongs to, or "" when it cannot be resolved."""
            item_id = getattr(event, "item_id", None)
            if isinstance(item_id, str) and item_id.strip():
                return item_id.strip()
            index = getattr(event, "output_index", None)
            if isinstance(index, int) and not isinstance(index, bool):
                return item_ids_by_index.get(index, "")
            return ""

        def _emit_progress(payload: Dict[str, Any]) -> None:
            """Hand one live-progress payload to the observer.

            Swallows its failures at DEBUG — a surface that cannot render must not end a
            generation — but never a cancellation, which is the run itself ending."""
            if not progress_callback:
                return
            try:
                progress_callback(payload)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.log_debug(f"progress_callback error: {e}")

        def _emit_summary(item_id: str, index: Optional[int], text: Any, state: str) -> None:
            """Accumulate one reasoning-summary part and emit it when it actually moved.

            ``state`` is "delta" (the piece appends) or "done" (the whole part arrives and
            REPLACES what the deltas built). Three paths can report the same part — the deltas,
            the part's own done event, and the completed reasoning item — so an emission that
            would carry text the observer has already been given is dropped here.

            The comparison ignores surrounding whitespace, because that is the only thing that
            usually differs between the paths: a `.done` whose text is the deltas plus a
            trailing newline is the SAME narration, and re-emitting it would not merely refresh
            an age — by then the surface may have moved on to a hosted call, and the re-report
            would overwrite newer activity with something the model said a minute ago.

            What is STORED is always the raw text, never the normalized form: deltas accumulate
            by concatenation, so trimming what is kept would silently glue two words together
            the next time a piece arrives."""
            if not progress_callback:
                return
            piece = text if isinstance(text, str) else None
            if not piece:
                return
            key = (request_seq, item_id, index)
            current = summaries.get(key, "")
            merged = piece if state == "done" else current + piece
            moved = merged.strip() != current.strip()
            summaries[key] = merged
            if not moved:
                return
            _emit_progress({"kind": "summary", "state": state, "request_seq": request_seq,
                            "item_id": item_id, "summary_index": index, "tool": None,
                            "label": None, "text": merged})

        def _emit_hosted(tool: str, state: str, item_id: str,
                         label: Optional[str] = None, call_id: str = "",
                         sources: Optional[List[str]] = None,
                         extra: Optional[Dict[str, Any]] = None) -> None:
            """One hosted call's lifecycle, at most once per (tool, state, item).

            Deduped because the same fact can arrive twice — a lifecycle event and then the
            completed item, or a repeated `searching` — and a surface that showed it twice
            would read as two searches. An event carrying no identity is emitted every time: a
            repeated line costs nothing, a swallowed one leaves the surface describing the
            previous call."""
            if not progress_callback:
                return
            if item_id:
                token = (tool, state, item_id)
                if token in hosted_seen:
                    return
                hosted_seen.add(token)
            payload: Dict[str, Any] = {"kind": "hosted", "state": state,
                                       "request_seq": request_seq, "item_id": item_id,
                                       "summary_index": None, "tool": tool, "label": label,
                                       "text": None, "call_id": call_id}
            if sources:
                payload["sources"] = sources
            if extra:
                payload.update(extra)
            _emit_progress(payload)

        def _emit_hosted_lifecycle(event: Any, event_type: Any) -> None:
            """The streamed lifecycle events, which are the only place a START is announced.
            A completion also arrives here on some SDK versions; it is deduped against the
            completed item below, which knows more (the query, the tool name)."""
            if not isinstance(event_type, str):
                return
            tool = ("web_search" if ".web_search_call." in event_type else
                    "code_interpreter" if ".code_interpreter_call." in event_type else
                    "mcp" if ".mcp_call." in event_type else
                    "file_search" if ".file_search_call." in event_type else
                    "image_generation" if ".image_generation_call." in event_type else None)
            if tool is None:
                return
            if event_type.endswith((".searching", ".interpreting", ".in_progress",
                                    ".generating")):
                state = "start"
            elif event_type.endswith(".failed"):
                state = "failed"
            else:
                return              # `.completed` is reported off the item, with its label
            data = getattr(event, "data", event)
            label = (_mcp_label(event) or _mcp_label(data)) if tool == "mcp" else None
            server = (_progress_str(getattr(event, "server_label", None))
                      or _progress_str(getattr(data, "server_label", None))) if tool == "mcp" else None
            _emit_hosted(tool, state, _event_item_id(event), label, call_id=_call_id(event),
                         extra={"server": server} if server else None)

        # Process streaming events with timeout protection
        stopped = False
        async for event in self._safe_stream_iteration(response, operation_type):
            if stop_check is not None and stop_check():
                # §A.3.2, cooperative: the user pressed Stop. Nothing more is consumed or
                # forwarded; the caller finishes the turn with what was already delivered.
                stopped = True
                break
            try:

                # Get event type
                event_type = getattr(event, 'type', 'unknown')

                if event_type == "response.created":
                    self.log_info("Stream started")
                    # W2: the served tier is known at CREATION, not at the terminal event. A
                    # stream that is interrupted, suppressed by the stale-send guard, or ended
                    # by a callback failure never reaches its terminal — and a downgrade we
                    # were billed for would go unrecorded. Read it here, once per request.
                    _log_service_tier_echo(self, request_params,
                                           getattr(event, "response", None))
                    continue
                elif event_type == "response.output_item.added":
                    if (function_call_sink is not None and hasattr(event, 'item')
                            and getattr(event.item, 'type', None) == 'function_call'):
                        saw_function_call = True
                    if progress_callback:
                        added_index = getattr(event, "output_index", None)
                        added_id = _progress_str(getattr(getattr(event, "item", None), "id", None))
                        if (isinstance(added_index, int) and not isinstance(added_index, bool)
                                and added_id):
                            item_ids_by_index[added_index] = added_id
                    continue  # Skip without logging
                elif isinstance(event_type, str) and event_type.startswith(
                        "response.reasoning_summary"):
                    # The model narrating its own work (A). It is NOT the answer: nothing here
                    # touches `complete_text`, or a job's scratch reasoning would be published
                    # as its report. Consumed only by a caller that asked for summaries.
                    if progress_callback:
                        item_id = _event_item_id(event)
                        index = _summary_index(event)
                        if event_type == "response.reasoning_summary_text.delta":
                            _emit_summary(item_id, index,
                                          getattr(event, "delta", None), "delta")
                        elif event_type == "response.reasoning_summary_text.done":
                            _emit_summary(item_id, index,
                                          getattr(event, "text", None), "done")
                        elif event_type in ("response.reasoning_summary_part.added",
                                            "response.reasoning_summary_part.done"):
                            _emit_summary(
                                item_id, index,
                                _summary_part_text(getattr(event, "part", None)),
                                "done" if event_type.endswith(".done") else "delta")
                    continue
                elif event_type in ["response.output_item.delta", "response.output_text.delta"]:
                    # Extract text from delta event
                    text_chunk = None

                    # For response.output_text.delta, the text is directly in event.delta
                    if event_type == "response.output_text.delta" and hasattr(event, 'delta'):
                        text_chunk = event.delta
                    # For response.output_item.delta, need to dig deeper
                    elif hasattr(event, 'delta') and event.delta:
                        if hasattr(event.delta, 'content') and event.delta.content:
                            for content in event.delta.content:
                                if hasattr(content, 'text') and content.text:
                                    text_chunk = content.text
                                    break

                    # If we found text, process it (unless this round is a tool round —
                    # then the text is pre-tool preamble and the loop discards it)
                    if text_chunk and saw_function_call:
                        continue
                    if text_chunk:
                        # New output item after text already streamed = a HOSTED tool (sandbox,
                        # web search) ran mid-reply. Seam the halves, and send the separator
                        # through the callback too so Slack shows the same text we return.
                        item_index = getattr(event, 'output_index', None)
                        if text_item_index is not None and item_index != text_item_index:
                            text_chunk = _segment_separator(complete_text) + text_chunk
                        text_item_index = item_index
                        complete_text += text_chunk
                        if hidden is None:
                            try:
                                result = stream_callback(text_chunk)
                                # If the callback returns a coroutine, await it
                                if hasattr(result, '__await__'):
                                    await result
                            except Exception as callback_error:
                                hidden = _hidden_for(hidden_suppression_sink, callback_error)
                                if hidden is not None:
                                    self.log_info(
                                        "Stale refusal at the first surface — buffering the "
                                        "rest of this generation with nothing visible")
                                elif _is_suppression(callback_error):
                                    raise   # the room moved on: end the attempt, not an error
                                else:
                                    self.log_warning(
                                        f"Stream callback error: {callback_error}")
                    continue
                elif event_type == "response.output_item.done":
                    # Extract MCP server_label from completed items for attribution
                    if hasattr(event, 'item'):
                        item = event.item
                        item_type = getattr(item, 'type', None)
                        if item_type == 'reasoning' and progress_callback:
                            # Complementary to the streamed part events: a response whose
                            # summaries arrive already assembled has them HERE and nowhere else.
                            # Same accumulator, so a part both paths saw is emitted once.
                            for index, text in enumerate(_summary_part_texts(item)):
                                _emit_summary(_event_item_id(item), index, text, "done")
                        if item_type == 'web_search_call':
                            # F30.1: surface the completed web search (with its query when
                            # available) to an internal observer. This mirrors the
                            # non-streaming path's web_search_call detection, so tools_used
                            # rebuilt from these events matches the create_*_with_tools result.
                            query = _web_search_query(item)
                            await _emit_tool_event({"kind": "web_search", "query": query})
                            # The query is only knowable once the call COMPLETES, so a live
                            # surface can say what was searched for but never what is being
                            # searched for. Progress, not a count — the completion event above
                            # is the one the consumer bills.
                            _emit_hosted("web_search", _hosted_status(item),
                                         _event_item_id(item), _web_search_label(item),
                                         call_id=_progress_str(getattr(item, "id", None)) or "",
                                         sources=_web_search_source_urls(item),
                                         extra={"action": _progress_str(_action_field(
                                             getattr(item, "action", None), "type")),
                                                "source_count": len(_web_search_source_urls(
                                                    item, limit=10_000))})
                            # F12: the observer event is fire-and-forget telemetry — capture
                            # the same query as durable evidence, or the next turn has only
                            # the bare tool name to reason from.
                            _capture_web_search(mcp_results_sink, item)
                            _capture_hosted_carry(hosted_carry_sink, item)
                        elif item_type == 'mcp_call':
                            server_label = getattr(item, 'server_label', None)
                            tool_error = getattr(item, 'error', None)
                            if tool_error:
                                self.log_warning(f"MCP call error: {tool_error}")
                            # F12: capture the completed call's output text (skips errored/
                            # empty calls internally) for tool-result memory.
                            _capture_mcp_result(mcp_results_sink, item, server_label)
                            _capture_hosted_carry(hosted_carry_sink, item)
                            # F30.1: surface the completed MCP call to the internal observer.
                            if not tool_error:
                                await _emit_tool_event({"kind": "mcp", "server_label": server_label})
                            _emit_hosted("mcp", _hosted_status(item), _event_item_id(item),
                                         _mcp_label(item),
                                         call_id=_progress_str(getattr(item, "id", None)) or "",
                                         extra={"server": _progress_str(server_label)}
                                         if _progress_str(server_label) else None)
                            if tool_callback and server_label:
                                tool_id = f"mcp:{server_label}"
                                try:
                                    result = tool_callback(tool_id, "completed")
                                    if result and hasattr(result, '__await__'):
                                        await result
                                except Exception as e:
                                    self.log_warning(f"Tool callback error for MCP completion: {e}")
                        elif item_type == 'function_call' and function_call_sink is not None:
                            # Completed local function call — hand to the tool loop
                            saw_function_call = True
                            function_call_sink.append({
                                "type": "function_call",
                                "call_id": getattr(item, 'call_id', None),
                                "name": getattr(item, 'name', None),
                                "arguments": getattr(item, 'arguments', None) or "{}",
                            })
                        elif item_type == 'reasoning' and function_call_sink is not None:
                            # Reasoning items must be replayed with their function_call in
                            # the next round (stateless store=False encrypted round-trip)
                            function_call_sink.append({
                                "type": "reasoning",
                                "item": item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else None,
                            })
                        elif item_type == 'mcp_list_tools' and mcp_tools_sink is not None:
                            # Tool discovery payload — informational cache (server -> tools)
                            _collect_mcp_list_tools(mcp_tools_sink, item)
                        elif item_type == 'code_interpreter_call':
                            # F32: record the container so its files can be listed after the
                            # stream. This — not the annotations below — is what actually
                            # surfaces artifacts, since we tell the model never to write the
                            # `sandbox:` links that would produce a citation.
                            _note_container(artifacts_sink, item)
                            _capture_code_interpreter_call(function_call_sink, item)
                            # The code the sandbox actually ran, for the observer. Consumers
                            # log it at DEBUG only — it is job content, not telemetry.
                            await _emit_tool_event({
                                "kind": "code_interpreter",
                                "code": getattr(item, "code", None),
                                "container_id": getattr(item, "container_id", None),
                            })
                            _emit_hosted("code_interpreter", _hosted_status(item),
                                         _event_item_id(item),
                                         call_id=_progress_str(getattr(item, "id", None)) or "")
                        elif item_type == 'message':
                            # F12: the completed message carries the `url_citation`
                            # annotations naming the pages the answer cited — the streamed
                            # text deltas do not. No-ops when nothing was cited.
                            _capture_web_search(mcp_results_sink, item)
                            # Live progress: what the answer cited, for the step cards' final
                            # sources (labelled by title).
                            if progress_callback:
                                cited = _url_citation_pairs(item)
                                if cited:
                                    _emit_progress({"kind": "citations", "items": cited,
                                                    "request_seq": request_seq})
                        elif item_type in ('file_search_call', 'image_generation_call'):
                            # Live progress only (step cards): how the call ended.
                            _emit_hosted("file_search" if item_type == 'file_search_call'
                                         else "image_generation", _hosted_status(item),
                                         _event_item_id(item),
                                         call_id=_progress_str(getattr(item, "id", None)) or "")
                    continue
                elif event_type in ["response.done", "response.completed",
                                     "response.incomplete", "response.failed"]:
                    resp = getattr(event, "response", None)
                    # Usage rides the terminal event's response object on every outcome, not
                    # just success — capture it so token budgeting doesn't fall back to chars/4.
                    usage_captured = _capture_usage(usage_sink, resp)
                    ran = True
                    if event_type == "response.failed":
                        stream_error = _stream_failure_error(resp)
                        self.log_error(
                            f"Stream failed after {len(complete_text)} chars: {stream_error}")
                        ran = not _failed_before_any_output(
                            meter, stream_error, request_params, round_index, meter_seqs,
                            complete_text, saw_function_call, resp)
                    _meter_usage(meter, meter_seqs, usage_captured, resp, completed=ran)
                    if event_type == "response.incomplete":
                        self.log_warning(
                            f"Stream incomplete ({_incomplete_reason(resp)}) after "
                            f"{len(complete_text)} chars")
                    elif event_type != "response.failed":
                        self.log_info("Stream completed")
                    # Only a NORMAL completion with local function calls defers the flush — the
                    # tool loop will run another round, so the buffered text isn't final yet.
                    # An incomplete or failed terminal has no next round, so it must still flush
                    # (and, for failed, raise) even when a function call was seen this round —
                    # otherwise the buffer stays stuck. (Keyed on actual function calls;
                    # reasoning-only sink entries must not suppress the final flush.)
                    if saw_function_call and event_type in ("response.done", "response.completed"):
                        break
                    # Signal the callback that streaming is complete with None so it flushes
                    # any buffered text — a failed/incomplete stream that skips this leaves the
                    # buffer stuck forever. Hidden-buffer mode has no surface to flush into.
                    if hidden is None:
                        try:
                            result = stream_callback(None)  # type: ignore[arg-type]  # None = the terminal flush signal
                            # If the callback returns a coroutine, await it
                            if hasattr(result, '__await__'):
                                await result
                        except Exception as callback_error:
                            hidden = _hidden_for(hidden_suppression_sink, callback_error)
                            if hidden is None and _is_suppression(callback_error):
                                raise   # the room moved on: nothing flushes, nothing posts
                            if hidden is None:
                                self.log_warning(
                                    f"Stream completion callback error: {callback_error}")
                    break
                elif event_type and ("call" in event_type or "tool" in event_type):
                    # Live progress FIRST, and independently of `tool_callback`: the two
                    # observers are unrelated, and a caller that registered only one of
                    # them must still get it.
                    if progress_callback:
                        _emit_hosted_lifecycle(event, event_type)
                    # Handle specific tool events
                    if tool_callback:
                        try:
                            result = None
                            if event_type == "response.web_search_call.in_progress":
                                result = tool_callback("web_search", "started")
                            elif event_type == "response.web_search_call.searching":
                                result = tool_callback("web_search", "searching")
                            elif event_type == "response.web_search_call.completed":
                                result = tool_callback("web_search", "completed")
                            elif event_type == "response.file_search_call.in_progress":
                                result = tool_callback("file_search", "started")
                            elif event_type == "response.file_search_call.searching":
                                result = tool_callback("file_search", "searching")
                            elif event_type == "response.file_search_call.completed":
                                result = tool_callback("file_search", "completed")
                            elif event_type == "response.image_generation_call.in_progress":
                                result = tool_callback("image_generation", "started")
                            elif event_type == "response.image_generation_call.generating":
                                result = tool_callback("image_generation", "generating")
                            elif event_type == "response.image_generation_call.completed":
                                result = tool_callback("image_generation", "completed")
                            elif event_type == "response.code_interpreter_call.in_progress":
                                result = tool_callback("code_interpreter", "started")
                            elif event_type == "response.code_interpreter_call.interpreting":
                                result = tool_callback("code_interpreter", "interpreting")
                            elif event_type == "response.code_interpreter_call.completed":
                                result = tool_callback("code_interpreter", "completed")
                            elif event_type == "response.mcp_list_tools.in_progress":
                                result = tool_callback("mcp", "discovering_tools")
                            elif event_type == "response.mcp_list_tools.completed":
                                result = tool_callback("mcp", "tools_discovered")
                            elif event_type == "response.mcp_call.in_progress":
                                # Extract server_label for attribution
                                event_data = getattr(event, "data", event)
                                server_label = getattr(event, "server_label", None) or getattr(event_data, "server_label", None)
                                tool_id = f"mcp:{server_label}" if server_label else "mcp"
                                result = tool_callback(tool_id, "calling")
                            elif event_type == "response.mcp_call.completed":
                                event_data = getattr(event, "data", event)
                                server_label = getattr(event, "server_label", None) or getattr(event_data, "server_label", None)
                                tool_id = f"mcp:{server_label}" if server_label else "mcp"
                                result = tool_callback(tool_id, "completed")

                            # If the tool callback returns a coroutine, await it
                            if result and hasattr(result, '__await__'):
                                await result
                        except Exception as tool_callback_error:
                            self.log_warning(f"Tool callback error: {tool_callback_error}")
                    continue
                else:
                    # Only log unhandled events for debugging
                    pass
                    
            except Exception as event_error:
                if _is_suppression(event_error):
                    raise   # a refused surface ends the attempt; it is not one bad event
                self.log_warning(f"Error processing stream event: {event_error}")
                continue

        if stopped:
            await _close_stopped_stream(self, response, len(complete_text))
        # A failed terminal event is raised here (outside the per-event try that would have
        # swallowed it) so it reaches the outer handler and propagates like any other error.
        if stream_error is not None:
            raise stream_error
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)
        self.log_info(f"Generated streaming response with tools: {len(complete_text)} chars")
        return complete_text

    except asyncio.TimeoutError as e:
        # Log timeout as warning without stack trace
        self.log_warning(f"Streaming response with tools timed out: {e}")
        if hidden is not None:
            raise hidden from e     # ruling 5: the refusal is the outcome, not the timeout
        raise
    except Exception as e:
        if _is_suppression(e):
            # Control flow, not an API error: the guard refused a surface before Slack was called.
            # A stack trace here would file a turn where nothing went wrong as a failure.
            self.log_warning(f"Streaming attempt ended without posting — {e}")
            raise
        if hidden is not None:
            # Ruling 5, fail closed: a generation that failed after the hidden refusal has no
            # complete draft, and a partial one is never reconsidered. Re-raising the STORED
            # suppression forecloses the non-streaming retry and the interruption notice.
            self.log_warning(
                f"Streaming with tools failed after a hidden stale refusal — reporting the "
                f"suppression rather than the failure ({e})")
            raise hidden from e
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(
                f"Streaming response with tools rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        # Check if this is an MCP connection error (expected failure, handled gracefully)
        error_msg = str(e)
        is_mcp_error = "mcp server" in error_msg.lower() and ("404" in error_msg or "424" in error_msg)

        if is_mcp_error:
            # MCP errors are handled gracefully by retry logic - log as WARNING without stack trace
            self.log_warning(f"MCP connection failed during streaming (will retry without failed server): {error_msg}")
        elif is_container_gone(e):
            # Handled upstream (the binding is dropped and the turn re-runs without it), same as
            # the MCP case — a recovered turn must not leave a crash-shaped traceback behind.
            self.log_warning(
                f"Code-interpreter container expired during streaming (will retry without it): {error_msg}")
        else:
            # Unexpected errors - log as ERROR with stack trace
            self.log_error(f"Error creating streaming response with tools: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)

async def classify_wake(self, *, sources: Any,
                        channel_steering_text: Optional[str] = None,
                        recent_context: Optional[str] = None,
                        inflight_lines: Optional[str] = None) -> Optional[bool]:
    """THE gate call: one utility-model request, one boolean out.

    Returns True/False as the model decided, or **None** when it produced nothing usable — an API
    exception, a refusal, a truncated response, or a payload without a real boolean. None is not a
    decision and the engine must not treat it as one: it becomes a `classifier_error` decline and
    a terminal `none`, so an outage at the provider is never scored as the model choosing silence.

    `sources` are the ordered SourceMessage records of this debounce cohort, oldest first.
    `channel_steering_text` is the canonical steering block from channel_steering.py, inserted
    VERBATIM — the responder's copy of this turn is the same string, byte for byte, and that
    identity is the invariant commit 5 exists to protect. Nothing else goes in. There is no pulse
    envelope, thread tail, people line, topic, canvas list, summary, capability inventory, emoji
    palette, strictness, or image here, because the gate no longer decides anything those inputs
    would inform.

    Structured Outputs with a strict schema, rather than "reply with JSON and we'll fish the
    object out of the prose". The old rich classifier parsed the first {...} it could find, which
    meant a truncated reply could still yield an action field with none of the checks around it.
    A boolean is exactly the kind of output a schema can guarantee.

    Burst follow-ups Part A: `recent_context` (the rendered `gate_context` block) and
    `inflight_lines` (one line per turn writing a reply right now) go AHEAD of the messages, in
    that order, each as its own paragraph — the layout the A/B measured. The two context
    sentences join the developer prompt whenever the block is enabled
    (PARTICIPATION_GATE_CONTEXT_MESSAGES > 0), even on a cold ring. Disabled and empty, the
    request is byte-identical to the one without context.

    The assistant's own name (`config.bot_name_aliases`) leads, ahead of all of it: without it,
    "@Claude …" might be this assistant for all the gate can tell, and it woke for messages put
    to another party even with the addressee rule in its prompt. No aliases, no line.
    """
    blocks = [_render_wake_source(s, index=i, total=len(sources))
              for i, s in enumerate(sources)]
    prompt = "Messages to decide about, oldest first:\n\n" + "\n\n".join(blocks)
    # Verbatim — the renderer owns the format; only a blank part is left out.
    preamble = [part for part in (_wake_assistant_name_line(), recent_context, inflight_lines)
                if part and part.strip()]
    if preamble:
        prompt = "\n\n".join(preamble) + "\n\n" + prompt
    context_enabled = int(getattr(config, "participation_gate_context_messages", 0) or 0) > 0
    steering = (channel_steering_text or "").strip()
    if steering:
        # Verbatim, as its own labelled section. Nothing may re-render or reorder this block: the
        # responder inserts the identical string, and a difference here would mean the two halves
        # of one turn obeyed different rules while each looked correct.
        #
        # The FRAMING around it is evidence-not-proof, matching the responder's wrapper. "What this
        # channel has established" read as a settled account, which is the wrong thing to hand a
        # gate: an empty facts section then says "nothing relevant here" rather than "nothing was
        # recorded", and the cheapest way to act on that is to stay asleep. Instructions are still
        # instructions — a standing policy is something to obey, not evidence to weigh.
        prompt += ("\n\nRecorded channel steering (verbatim). Sections labelled as instructions are "
                   "rules to follow. Sections labelled as background are partial evidence, not a "
                   "complete record of this channel — an omission is not proof that something did "
                   "not happen:\n" + steering)

    request_params = {
        "model": config.utility_model,
        "input": [
            {"role": "developer", "content": (WAKE_CLASSIFIER_CONTEXT_PROMPT if context_enabled
                                              else WAKE_CLASSIFIER_SYSTEM_PROMPT)},
            {"role": "user", "content": prompt},
        ],
        # Reasoning tokens bill against this cap, so the floor has to cover the THINKING and not
        # just the answer. A live rich verdict once came back empty at `medium` effort because
        # reasoning had eaten the whole budget, and the fail-safe silently swallowed it — the gate
        # never actually ran. The output itself is now one boolean, but the reasoning is not
        # smaller for that. Unused tokens are not billed. Same policy as before; no new number.
        "max_output_tokens": max(2048, config.utility_max_tokens),
        "store": False,
        # A strict schema, so "did the model answer the question" stops being a parsing question.
        "text": {
            "format": {
                "type": "json_schema",
                "name": "wake_decision",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"wake": {"type": "boolean"}},
                    "required": ["wake"],
                    "additionalProperties": False,
                },
            },
        },
    }
    # 5.6-family hybrid rule: temperature is only legal at effort `none`, and this call reasons.
    request_params["temperature"] = 1.0
    # The gate keeps its own (higher) effort. Deciding whether a turn could be useful at all still
    # needs inference, and `none` collapses it into pattern-matching the last sentence.
    request_params["reasoning"] = {
        "effort": clamp_effort(config.utility_model, config.participation_reasoning_effort)}

    try:
        response = await self._safe_api_call(
            self.client.responses.create, operation_type="utility_call", **request_params)
        # An INCOMPLETE response can still carry parseable text — the model got partway through
        # and the budget ran out — and that text can even contain a valid-looking object. It is
        # not an answer: the run was cut off, so whatever is there is whatever had been emitted
        # when the lights went out. Treated as no decision, like a refusal or an exception.
        status = getattr(response, "status", None)
        if status and str(status) != "completed":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            self.log_warning(
                f"Wake classifier response was {status}"
                f"{f' ({reason})' if reason else ''}; the engine will decline this attempt")
            return None
        out = ""
        for item in (response.output or []):
            # A refusal arrives as its own content part with no `text`, so it contributes nothing
            # and falls through to the no-boolean branch below — which is the correct outcome:
            # a refusal is not a decision either.
            for content in (getattr(item, "content", None) or []):
                if hasattr(content, "text") and content.text:
                    out += content.text
        wake = _parse_wake(out)
        if wake is None:
            self.log_warning(
                "Wake classifier produced no usable boolean; the engine will decline this attempt")
            return None
        self.log_debug(f"Wake decision: {wake} over {len(sources)} source message(s)")
        return wake
    except Exception as e:
        self.log_warning(f"Wake classification failed ({e}); the engine will decline this attempt")
        return None


def _parse_wake(raw: str) -> Optional[bool]:
    """The strict schema's payload, or None.

    Only a real JSON boolean counts. A string "true", a 1, or a missing key are all None rather
    than coerced: with a strict schema in force, anything else means the response is not the
    response we asked for, and guessing what it meant is how a gate starts waking on noise."""
    text = (raw or "").strip()
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return None
    wake = payload.get("wake") if isinstance(payload, dict) else None
    return wake if isinstance(wake, bool) else None


def _wake_assistant_name_line() -> str:
    """Who the gate is deciding for, from `config.bot_name_aliases` — "" when there are none.

    Non-empty aliases, de-duplicated, configured order kept: the first is the name, the rest ride
    in parentheses."""
    names: List[str] = []
    for alias in (getattr(config, "bot_name_aliases", None) or ()):
        name = str(alias or "").strip()
        if name and name not in names:
            names.append(name)
    if not names:
        return ""
    called = names[0] + (f" (also {', '.join(names[1:])})" if len(names) > 1 else "")
    return (f"The assistant you are deciding for is called {called}; anyone else named or "
            "@-mentioned is a different party.")


def _render_wake_source(source: Any, *, index: int, total: int) -> str:
    """One source message as labelled plain text for the gate prompt.

    Typed record in, flat block out — the gate sees WHO said it, where in the thread, and what was
    attached by name. Attachment names only: this gate never looks at pixels, and a description
    written by some other model is a claim about content it cannot check."""
    who = source.sender_name or source.sender_id or "someone"
    if source.sender_type in ("self", "other_bot"):
        who += " (a bot)"
    header = f"[{index + 1} of {total}] {who}"
    # WHEN, as well as who and where. This matters more now than it did to the rich gate: the
    # cohort has no freshness window any more (that window was a silent message-loss path), so a
    # cohort can legitimately hold a send from much earlier, and without the times the gate cannot
    # tell a three-second fast-follow — one thought split across sends — from a straggler that has
    # been sitting there for twenty minutes. Rendered through the shared pure helper, in UTC: the
    # gate does no per-sender timezone lookup, and elapsed time is what it needs, not local wall
    # clock. An unparseable ts renders as "" and is simply omitted.
    # Function-local: message_processor imports this package, so a module-level import here is a
    # cycle. The helper itself is pure (no config, no I/O) — see message_timestamps.py.
    from message_processor.message_timestamps import render_message_timestamp
    stamp = render_message_timestamp(source.ts, "UTC")
    if stamp:
        header += f" {stamp}"
    header += " — a reply inside a thread" if source.is_thread_reply else " — posted to the channel"
    lines = [header, (source.text or "").strip() or "(no text)"]
    if source.attachments:
        lines.append("Attached (names and types only, contents not shown to you): "
                     + ", ".join(source.attachments))
    # Dispatch's deterministic name check, told to the gate per message (it never learns the name).
    # Nothing when false, so a request without a name hit is byte-identical to before.
    if getattr(source, "names_assistant", False):
        lines.append("This message names the assistant.")
    edit = source.edit or {}
    if edit:
        old = str(edit.get("old_text") or "").strip()
        lines.append(
            f'This message was EDITED after it was posted. Before the edit it read: "{old}".'
            if old else "This message was EDITED after it was posted; it had no text before.")
        lines.append("The assistant already replied to it — wake it only if the edit changes what "
                     "is being asked." if edit.get("already_replied")
                     else "The assistant has not replied to it yet.")
    return "\n".join(lines)


# --------------------------------------------------- stale reconsideration (spec §4d)

# The decision schema, LITERAL from STALE_RECONSIDERATION §4d. The model chooses one of three
# options and may carry a revised draft; it carries NO timestamps — reviewed-through evidence is
# computed by trusted runtime snapshot code, never supplied by the model.
STALE_RECONSIDERATION_DECISION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "text", "answers_newer"],
    "properties": {
        "decision": {"enum": ["post", "force_post", "skip"]},
        "text": {"type": ["string", "null"]},
        # The model's own claim that the reply it posts answers every newer message it was
        # shown — what lets a queued follow-up be retired instead of answered twice. Never a
        # timestamp: WHICH messages it covers is computed by the runner from the snapshot.
        "answers_newer": {"type": "boolean"},
    },
}

# The OUTER `text.format` object the call sends, and the exact payload the admission estimator
# charges under its `response_format` breakdown key.
STALE_RECONSIDERATION_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "name": "stale_reconsideration_decision",
    "strict": True,
    "schema": STALE_RECONSIDERATION_DECISION_SCHEMA,
}

# Burst follow-ups B8: the decision schema when `redo` is OFFERED. A fourth option, and an
# `interim` line that only `redo` may carry. A request that does not offer redo sends the schema
# above, unchanged.
STALE_RECONSIDERATION_REDO_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "text", "interim", "answers_newer"],
    "properties": {
        "decision": {"enum": ["post", "force_post", "skip", "redo"]},
        "text": {"type": ["string", "null"]},
        "interim": {"type": ["string", "null"]},
        "answers_newer": {"type": "boolean"},
    },
}

STALE_RECONSIDERATION_REDO_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "name": "stale_reconsideration_redo_decision",
    "strict": True,
    "schema": STALE_RECONSIDERATION_REDO_SCHEMA,
}


@dataclass(frozen=True)
class ReconsiderationDecision:
    """One usable decision out of the structured call.

    `text` is the revised draft, already normalized: whitespace-only text is None (≡ null), and
    a `skip` never carries text — the anomaly is logged, the text discarded. Comparing `text`
    against the current draft (stripped) is the RUNNER's job, not this layer's.
    """

    decision: str            # "post" | "force_post" | "skip" | "redo" (only when offered)
    text: Optional[str]
    # Burst follow-ups: the line `redo` may post at once (None otherwise), and — on the tooled
    # pass only — the hosted tools it completed, as names and as captured results.
    interim: Optional[str] = None
    tools_used: Tuple[str, ...] = ()
    tool_results: Tuple[Dict[str, Any], ...] = ()
    # The reply posted fully answers every newer message the pass was shown. False whenever the
    # field is absent or anything but a JSON true — a missed claim costs a duplicate reply, a
    # wrong one silently drops a request.
    answers_newer: bool = False


class ReconsiderationDecisionError(Exception):
    """The reconsideration call completed without a usable decision (§4f `model_failure`).

    `detail` is the subtype the failed `ModelAttempt` records: "refusal", "incomplete",
    "empty" or "schema_invalid". API errors and timeouts propagate as themselves.
    """

    def __init__(self, detail: str, message: Optional[str] = None):
        super().__init__(message or detail)
        self.detail = detail


def _parse_reconsideration_payload(raw: str, *, allow_redo: bool = False
                                   ) -> Optional[Tuple[str, Optional[str], Optional[str], bool]]:
    """The strict schema's payload as (decision, text, interim, answers_newer), or None on ANY
    shape the schema forbids.

    Keys must be exactly the mode's set — {decision, text}, or {decision, text, interim} when
    redo was offered (additionalProperties is false and all are required) — the decision must
    be one of the mode's options (`redo` only when offered), and text/interim must be a string
    or a real JSON null — nothing is coerced, exactly as `_parse_wake` refuses to guess.
    `answers_newer` is the one key whose absence is tolerated: missing, or anything but a JSON
    true, it reads False — a decision is never lost over the coverage claim. The
    ENTIRE stripped text must be the JSON document: a strict structured output never carries
    prose around it, so surrounding content is schema-invalid, never salvaged by brace-hunting.
    """
    text = (raw or "").strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return None
    keys = {"decision", "text", "interim"} if allow_redo else {"decision", "text"}
    if not isinstance(payload, dict) or set(payload.keys()) - {"answers_newer"} != keys:
        return None
    answers_newer = payload.get("answers_newer") is True
    decision, draft = payload["decision"], payload["text"]
    interim = payload.get("interim")
    options = ("post", "force_post", "skip", "redo") if allow_redo else ("post", "force_post",
                                                                         "skip")
    if decision not in options:
        return None
    if draft is not None and not isinstance(draft, str):
        return None
    if interim is not None and not isinstance(interim, str):
        return None
    return decision, draft, interim, answers_newer


def _completed_hosted_tools(response: Any) -> Tuple[Tuple[str, ...], Tuple[Dict[str, Any], ...]]:
    """The hosted tools a tooled reconsideration pass completed: names in first-use order
    (`web_search`, an MCP server's label) and the results captured the way a turn captures them
    (`_capture_web_search` / `_capture_mcp_result`). A call that failed or never finished is not
    a tool the reply used."""
    names: List[str] = []
    results: List[Dict[str, Any]] = []
    for item in (getattr(response, "output", None) or []):
        item_type = getattr(item, "type", None)
        status = getattr(item, "status", None)
        finished = status is None or str(status) == "completed"
        if item_type == "web_search_call":
            if not finished:
                continue
            if "web_search" not in names:
                names.append("web_search")
            _capture_web_search(results, item)
        elif item_type == "mcp_call":
            if not finished or getattr(item, "error", None):
                continue
            label = getattr(item, "server_label", None) or "mcp"
            if label not in names:
                names.append(str(label))
            _capture_mcp_result(results, item, getattr(item, "server_label", None))
        elif item_type == "message":
            _capture_web_search(results, item)
    return tuple(names), tuple(results)


def _reconsideration_create_kwargs(*, input_items: List[Dict[str, Any]],
                                   instructions: Optional[str], model: Optional[str],
                                   reasoning_effort: Optional[str] = None,
                                   verbosity: Optional[str] = None,
                                   max_output_tokens: Optional[int] = None,
                                   temperature: Optional[float] = None,
                                   prompt_cache_key: Optional[str] = None,
                                   allow_redo: bool = False,
                                   tools: Optional[List[Dict[str, Any]]] = None
                                   ) -> Dict[str, Any]:
    """The reconsideration decision's exact `responses.create` body, `text.format` included.

    `allow_redo` selects the redo schema (burst follow-ups B8). `tools` not None is the TOOLED
    pass (R2-3): the turn's hosted tools ride the request, with the web-search passages asked
    for exactly as a turn asks for them, under the ordinary three-option schema. Neither set,
    the body is byte-identical to the original decision request."""
    request_params = _build(
        model=model,
        input_items=input_items,
        system_prompt=instructions,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=None,
        store=False,
        tools=list(tools) if tools is not None else [],
        include=_request_includes(None, [], tools) if tools else None,
        prompt_cache_key=prompt_cache_key,
        layout="channel",
    )
    response_format = (STALE_RECONSIDERATION_REDO_RESPONSE_FORMAT
                       if allow_redo and tools is None
                       else STALE_RECONSIDERATION_RESPONSE_FORMAT)
    request_params.setdefault("text", {})["format"] = dict(response_format)
    return request_params


def build_reconsideration_create_kwargs(prepared: Any, *, model: Optional[str]) -> Dict[str, Any]:
    """PURE: the final kwargs `create_reconsideration_decision` would send for one prepared pass
    (R3-6). `prepared` is the runner's PreparedDecision — `instructions`, `api_items`, the
    per-turn `params` (reasoning_effort, verbosity, max_output_tokens, temperature,
    prompt_cache_key), and the pass's mode: `allow_redo` and, on the tooled pass, `tools`. The
    runner counts THIS dict at its `request_build` boundary, and hands the same mode to the
    create, so the number it decides on describes the request the call actually sends."""
    params = dict(getattr(prepared, "params", None) or {})
    return _reconsideration_create_kwargs(
        input_items=list(getattr(prepared, "api_items", None) or []),
        instructions=getattr(prepared, "instructions", None), model=model,
        reasoning_effort=params.get("reasoning_effort"), verbosity=params.get("verbosity"),
        max_output_tokens=params.get("max_output_tokens"),
        temperature=params.get("temperature"),
        prompt_cache_key=params.get("prompt_cache_key"),
        allow_redo=bool(getattr(prepared, "allow_redo", False)),
        tools=getattr(prepared, "tools", None))


async def create_reconsideration_decision(
    self,
    *,
    input_items: List[Dict[str, Any]],
    instructions: Optional[str] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    prompt_cache_key: Optional[str] = None,
    attempt_sink: Optional[Any] = None,
    on_attempt_open: Optional[Callable[[Optional[int]], Any]] = None,
    allow_redo: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> ReconsiderationDecision:
    """The mandated structured-decision call over a stale draft (STALE_RECONSIDERATION §4d).

    Burst follow-ups: `allow_redo` offers the fourth decision (B8) — `redo` when not offered is
    schema-invalid, an `interim` on anything but `redo` is dropped (logged), and text on `redo`
    is dropped. `tools` not None makes this the TOOLED pass (R2-3/R2-4): the hosted tools run
    inside this one call, `post`/`force_post` must carry non-empty text (anything else is
    schema-invalid — there is no draft to fall back to), and the completed hosted tools come
    back on the decision.

    RESPONDER-model semantics, not utility-model: the request is assembled by the same builder
    every responder call uses (`_build_request_params`, channel layout), so the sampling rules
    match a retry of the original request exactly — reasoning efforts send `temperature=1.0`;
    effort `none` passes the caller's pinned `temperature` and lets the builder resolve `top_p`
    from process config. `store=False`, `tools=[]`, the caller's `prompt_cache_key`, the strict
    decision format and `API_TIMEOUT_READ` ride every call. The wrapper itself rereads no
    mutable settings — everything per-turn arrives as an argument.

    `on_attempt_open(seq)` is invoked after `ModelAttemptSink.open()` and BEFORE the request —
    the runner emits `reconsider_start` there. `open()` returning None hands the callback None
    (the seq is then omitted from telemetry); a callback that raises is logged and never blocks
    the call.

    Raises `ReconsiderationDecisionError` on refusal / incomplete / empty / schema-invalid
    output, with the failed attempt closed under that detail; API and timeout errors propagate
    unchanged and the `finally` twin closes the attempt as the exception in flight.
    """
    tooled = tools is not None
    redo_offered = allow_redo and not tooled
    request_params = _reconsideration_create_kwargs(
        input_items=input_items, instructions=instructions, model=model,
        reasoning_effort=reasoning_effort, verbosity=verbosity,
        max_output_tokens=max_output_tokens, temperature=temperature,
        prompt_cache_key=prompt_cache_key, allow_redo=redo_offered, tools=tools)

    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    try:
        _open_attempt(attempt_sink, request_params, attempts)
        seq = getattr(attempts[-1], "attempt_seq", None) if attempts else None
        if on_attempt_open is not None:
            try:
                result = on_attempt_open(seq)
                if result is not None and hasattr(result, "__await__"):
                    await result
            except Exception as callback_error:  # noqa: BLE001 — telemetry never blocks the call
                self.log_warning(
                    f"reconsideration on_attempt_open callback failed: {callback_error}")

        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type="general",
            timeout_seconds=config.api_timeout_read,
            **request_params,
        )
        usage_captured = _capture_usage(None, response)

        def _fail(detail: str, message: Optional[str] = None) -> ReconsiderationDecisionError:
            _close_attempt(attempt_sink, attempts, status="error", usage=usage_captured,
                           detail=detail)
            return ReconsiderationDecisionError(detail, message)

        # Only "completed" proceeds — a missing or unknown status is rejected, never waved
        # through as if it were success.
        status = getattr(response, "status", None)
        if str(status or "") != "completed":
            raise _fail("incomplete",
                        f"reconsideration response was {status}"
                        f" ({_incomplete_reason(response)})")

        out = ""
        refused = False
        malformed_text: Optional[str] = None
        for item in (getattr(response, "output", None) or []):
            for content in (getattr(item, "content", None) or []):
                if (getattr(content, "type", None) == "refusal"
                        or getattr(content, "refusal", None)):
                    refused = True
                elif (getattr(content, "type", None) == "output_text"
                        and getattr(content, "text", None) is not None):
                    # ONLY structured-output text is parseable — arbitrary content types
                    # carrying a `text` attribute are not the model's decision.
                    if isinstance(content.text, str):
                        out += content.text
                    elif malformed_text is None:
                        # A NON-STRING `text` on an output_text part — truthy (object, 1) or
                        # falsey (0, False, [], {}) alike — is schema-invalid output,
                        # classified as such below rather than escaping this function as a
                        # TypeError the runner would misfile, and never mistaken for "empty".
                        malformed_text = type(content.text).__name__
        if refused:
            # A refusal dominates: parseable text alongside it never overrides the model's
            # stated unwillingness to decide.
            raise _fail("refusal")
        if malformed_text is not None:
            raise _fail("schema_invalid",
                        f"output_text.text is {malformed_text}, not a string")
        if not out.strip():
            raise _fail("empty")

        parsed = _parse_reconsideration_payload(out, allow_redo=redo_offered)
        if parsed is None:
            raise _fail("schema_invalid")
        decision, draft, interim, answers_newer = parsed
        if draft is not None and not draft.strip():
            draft = None                       # whitespace-only ≡ null (§4d)
        if interim is not None and not interim.strip():
            interim = None
        if tooled and decision in ("post", "force_post") and draft is None:
            # The tooled pass replaces a discarded draft; a post with nothing to say has
            # nothing to fall back to (R2-4).
            raise _fail("schema_invalid", "tooled reconsideration posted without text")
        if decision in ("skip", "redo") and draft is not None:
            # The anomaly is logged; the text itself never is (§4d).
            self.log_warning(
                f"reconsideration decision {decision!r} arrived carrying text; the text is "
                "ignored")
            draft = None
        if decision != "redo" and interim is not None:
            self.log_warning(
                f"reconsideration decision {decision!r} arrived carrying an interim; it is "
                "ignored")
            interim = None
        tools_used, tool_results = (_completed_hosted_tools(response) if tooled
                                    else ((), ()))
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)
        return ReconsiderationDecision(decision=decision, text=draft, interim=interim,
                                       tools_used=tools_used, tool_results=tool_results,
                                       answers_newer=answers_newer and decision in (
                                           "post", "force_post"))
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)


async def extract_memory(self, exchange_text: str, existing_memory: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Post-response memory extraction (Phase 9). Given the latest exchange + current channel
    memory, decide whether to record a durable fact. Returns a dict:
        {"action": "none"} | {"action": "add", "content": str} | {"action": "update", "id": int, "content": str}
    Best-effort and CONSERVATIVE: any failure / unparseable output → {"action": "none"} (never write)."""
    existing_memory = existing_memory or []
    mem_lines = "\n".join(f"{m['id']}. {m['content']}" for m in existing_memory) or "(empty)"

    conversation_messages = [
        {"role": "developer", "content": MEMORY_EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Current memory:\n{mem_lines}\n\nLatest exchange:\n{exchange_text}\n\nRespond with ONLY the JSON object."},
    ]

    # Memory extraction emits a small JSON object (and reasoning models spend tokens before output),
    # so give it more room than the one-word wake classifier's tiny utility_max_tokens.
    request_params = {
        "model": config.utility_model,
        "input": conversation_messages,
        "max_output_tokens": max(1024, config.utility_max_tokens),
        "store": False,
    }
    # Utility model is a GPT-5-series reasoning model (gpt-5-mini)
    request_params["temperature"] = 1.0
    request_params["reasoning"] = {"effort": clamp_effort(config.utility_model, config.utility_reasoning_effort)}
    request_params["text"] = {"verbosity": config.utility_verbosity}

    try:
        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type="utility_call",
            **request_params,
        )
        result = ""
        if response.output:
            for item in response.output:
                if hasattr(item, "content") and item.content:
                    for content in item.content:
                        if hasattr(content, "text"):
                            result += content.text
        result = result.strip()
        # Extract the JSON object defensively (model may wrap it in prose/fences).
        start, end = result.find("{"), result.rfind("}")
        if start == -1 or end == -1 or end < start:
            return {"action": "none"}
        parsed = json.loads(result[start:end + 1])
        action = str(parsed.get("action", "none")).lower()
        if action == "add" and parsed.get("content"):
            return {"action": "add", "content": str(parsed["content"]).strip()}
        if action == "update" and parsed.get("id") is not None and parsed.get("content"):
            return {"action": "update", "id": int(parsed["id"]), "content": str(parsed["content"]).strip()}
        return {"action": "none"}
    except Exception as e:
        self.log_warning(f"Memory extraction failed ({e}); skipping write")
        return {"action": "none"}


async def summarize_tool_result(self, text: str, max_chars: int,
                                context: Optional[str] = None) -> Optional[str]:
    """F16: compress ONE overlong external tool output to a single line under ``max_chars``,
    preserving URLs/titles/dates/figures/IDs verbatim (utility model, low effort).

    ``context`` is the request the assistant was answering when the tool ran. When given, it
    leads the user message so the summarizer can tell what bears on the request from what is
    merely numeric — a question about model ids should not come back holding a pricing table.
    Verbatim preservation of anything the request IS about is unchanged.

    Best-effort and NON-BLOCKING for the reply pipeline: returns the summary string, or
    ``None`` on any error/timeout/empty output so the caller falls back to today's
    truncation. Never raises. The caller applies the input-char budget guard before
    calling, so ``text`` is already bounded."""
    request_line = (context or "").strip()
    if request_line:
        user_content = (
            f"The request the assistant was answering:\n{request_line}\n\n"
            f"Tool output:\n{text}\n\nRespond with ONLY the single-line summary."
        )
    else:
        user_content = f"Tool output:\n{text}\n\nRespond with ONLY the single-line summary."
    conversation_messages = [
        {"role": "developer", "content": TOOL_RESULT_SUMMARIZE_PROMPT.format(max_chars=max_chars)},
        {"role": "user", "content": user_content},
    ]

    request_params = {
        "model": config.utility_model,
        "input": conversation_messages,
        "max_output_tokens": max(1024, config.utility_max_tokens),
        "store": False,
    }
    # Utility model is a GPT-5-series reasoning model; temperature fixed to 1.0. Low effort
    # per F16 — enough to summarize while preserving verbatim spans, without burning latency.
    request_params["temperature"] = 1.0
    request_params["reasoning"] = {"effort": clamp_effort(config.utility_model, "low")}
    request_params["text"] = {"verbosity": config.utility_verbosity}

    try:
        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type="utility_call",
            **request_params,
        )
        result = ""
        if response.output:
            for item in response.output:
                if hasattr(item, "content") and item.content:
                    for content in item.content:
                        if hasattr(content, "text"):
                            result += content.text
        result = result.strip()
        return result or None
    except Exception as e:
        self.log_warning(f"Tool-result summarization failed ({e}); falling back to truncation")
        return None


async def _create_text_response_with_timeout(
    self,
    messages: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,
    timeout_seconds: float = 60.0,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    meter: Optional[Any] = None,
    round_index: int = 0,
) -> str:
    """
    Create a text response with custom timeout (for retry scenarios)

    Args:
        messages: List of message dictionaries
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        top_p: Nucleus sampling parameter (not supported by GPT-5 reasoning models)
        system_prompt: System instructions
        reasoning_effort: For GPT-5 models (minimal, low, medium, high)
        verbosity: For GPT-5 models (low, medium, high)
        store: Whether to store the response (default False for stateless)
        timeout_seconds: Custom timeout for the API call

    Returns:
        Generated text response
    """
    model = model or config.gpt_model

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        store=store,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="plain",
        # This twin has never sent cache params — not even 5.5's retention. Keeping the gap
        # is what makes the legacy request byte-identical; the channel layout fixes it.
        legacy_cache_params=False,
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating text response with custom timeout {timeout_seconds}s, model {model}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    try:
        # Determine operation type based on reasoning effort and context
        # All text operations use the same timeout regardless of reasoning level
        operation_type = "text_normal"

        # API call with custom timeout
        _open_attempt(attempt_sink, request_params, attempts)
        _meter_dispatch(meter, request_params, round_index, meter_seqs)
        response = await self._safe_api_call(
            self.client.responses.create,
            operation_type=operation_type,
            timeout_seconds=timeout_seconds,
            **request_params
        )

        # Usage read for the ledger and the context meter — this twin has never had a
        # usage_sink. `_capture_usage(None, …)` writes nothing anywhere; it just hands back the
        # numbers.
        usage_captured = _capture_usage(None, response)
        _meter_usage(meter, meter_seqs, usage_captured, response)
        _log_service_tier_echo(self, request_params, response)
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)

        output_text = _join_output_text(response)

        self.log_info(f"Generated response with custom timeout: {len(output_text)} chars")
        return output_text

    except asyncio.TimeoutError as e:
        # Log timeout as warning without stack trace
        self.log_warning(f"Text response timed out: {e}")
        raise
    except Exception as e:
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(f"Text response rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        self.log_error(f"Error creating text response with timeout: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)

async def _create_text_response_with_tools_with_timeout(
    self,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    verbosity: Optional[str] = None,
    store: bool = False,
    timeout_seconds: float = 60.0,
    return_metadata: bool = False,
    function_call_sink: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    usage_sink: Optional[Dict[str, Any]] = None,
    attempt_sink: Optional[Any] = None,
    mcp_tools_sink: Optional[Dict[str, Any]] = None,
    mcp_results_sink: Optional[List[Dict[str, Any]]] = None,
    artifacts_sink: Optional[List[Dict[str, Any]]] = None,
    container_gone_sink: Optional[List[str]] = None,
    layout: str = "legacy",
    service_tier_eligible: bool = False,
    meter: Optional[Any] = None,
    round_index: int = 0,
) -> str:
    """
    Create text response with tools and custom timeout (for retry scenarios)

    Args:
        messages: Conversation messages
        tools: List of tools to enable (e.g., [{"type": "web_search"}])
        model: Model to use (defaults to config)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling
        system_prompt: System prompt to use
        reasoning_effort: Reasoning effort for GPT-5 reasoning models
        verbosity: Output verbosity for GPT-5 reasoning models
        store: Whether to store the response
        timeout_seconds: Custom timeout for the API call

    Returns:
        Generated text response
    """
    model = model or config.gpt_model

    request_params = _build(
        model=model,
        input_items=messages,
        system_prompt=system_prompt,
        max_output_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        temperature=temperature,
        top_p=top_p,
        store=store,
        tools=tools,
        tool_choice=tool_choice,
        # Stateless tool loop: reasoning items must round-trip between rounds, which
        # requires their encrypted content when store=False. Web-search passages and sandbox
        # outputs ride the same parameter — see _request_includes.
        include=_request_includes(function_call_sink, mcp_results_sink, tools),
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        layout=layout,
        legacy_kind="tools",
        service_tier_eligible=service_tier_eligible,
    )

    self.log_debug(f"Creating text response with tools and custom timeout {timeout_seconds}s, model {model}, tools: {tools}")

    meter_seqs: _Dispatches = []
    attempts: List[Any] = []
    usage_captured: Dict[str, Any] = {}
    try:
        # Determine operation type based on reasoning effort and context
        # All text operations use the same timeout regardless of reasoning level
        operation_type = "text_normal"

        # API call with custom timeout
        response = await _create_with_container_recovery(
            self, request_params, operation_type,
            container_gone_sink=container_gone_sink,
            attempt_sink=attempt_sink, attempts=attempts,
            artifacts_sink=artifacts_sink,
            meter=meter, round_index=round_index, meter_seqs=meter_seqs,
            timeout_seconds=timeout_seconds,
        )

        # The context meter must not go blind on the retry path — parity with the non-timeout
        # twin.
        usage_captured = _capture_usage(usage_sink, response)
        _meter_usage(meter, meter_seqs, usage_captured, response)
        _log_service_tier_echo(self, request_params, response)
        _close_attempt(attempt_sink, attempts, status="ok", usage=usage_captured)

        # Text first (seams and all — see _join_output_text); the loop below is tool bookkeeping.
        output_text = _join_output_text(response)
        tools_actually_used = []

        if response.output:
            for item in response.output:
                # Check for tool usage by examining output item types
                item_type = getattr(item, "type", None)
                if item_type == "mcp_call":
                    # Extract MCP server label for attribution
                    server_label = getattr(item, "server_label", None)
                    if server_label and server_label not in tools_actually_used:
                        tools_actually_used.append(server_label)
                    elif not server_label and "mcp" not in tools_actually_used:
                        tools_actually_used.append("mcp")
                    # F12: capture the completed call's output text (MCP results are external
                    # derived artifacts, safe to persist). Skip errored/empty calls. Parity with
                    # the non-timeout twin — without this, a retry silently drops tool-result
                    # memory.
                    _capture_mcp_result(mcp_results_sink, item, server_label)
                elif item_type == "web_search_call":
                    if "web_search" not in tools_actually_used:
                        tools_actually_used.append("web_search")
                    # F12: the query. Parity with the non-timeout twin — a retry must not
                    # silently drop the search evidence either.
                    _capture_web_search(mcp_results_sink, item)
                elif item_type == "code_interpreter_call":
                    # F32: the model ran Python in the sandbox. Record the container so the
                    # caller can LIST the files it wrote.
                    #
                    # Why listing and not annotations: a `container_file_citation` annotation
                    # only appears when the model writes a `sandbox:` markdown link to the
                    # file — and we explicitly tell it not to (those links are dead in Slack).
                    # Verified live: prompt says "no links" -> 0 annotations, files still on
                    # disk in the container. The container listing is the source of truth;
                    # annotations are a bonus when the model happens to cite.
                    if "code_interpreter" not in tools_actually_used:
                        tools_actually_used.append("code_interpreter")
                    # The response's own status rides along: a truncated response's in-flight
                    # call must not be read as a wedged container.
                    _note_container(artifacts_sink, item,
                                    response_finished=_response_finished_cleanly(response))
                    _capture_code_interpreter_call(function_call_sink, item)
                elif item_type == "function_call" and function_call_sink is not None:
                    # Local function call — collected for the tool loop, not part of the text
                    function_call_sink.append({
                        "type": "function_call",
                        "call_id": getattr(item, "call_id", None),
                        "name": getattr(item, "name", None),
                        "arguments": getattr(item, "arguments", None) or "{}",
                    })
                elif item_type == "reasoning" and function_call_sink is not None:
                    # Reasoning items must be replayed with their function_call in the next
                    # round (stateless store=False requires encrypted reasoning round-trip)
                    function_call_sink.append({
                        "type": "reasoning",
                        "item": item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else None,
                    })
                elif item_type == "mcp_list_tools" and mcp_tools_sink is not None:
                    # Tool discovery payload — informational cache (server -> tools). Parity with
                    # the non-timeout twin — without this, a retry silently drops discovery.
                    _collect_mcp_list_tools(mcp_tools_sink, item)
                elif item_type == "message":
                    # F12: the pages the answer cited (twin parity).
                    _capture_web_search(mcp_results_sink, item)

        if tools_actually_used:
            self.log_info(f"Generated response with tools and custom timeout: {len(output_text)} chars, used: {', '.join(tools_actually_used)}")
        else:
            self.log_info(f"Generated response with tools and custom timeout: {len(output_text)} chars (no tools invoked)")

        if return_metadata:
            # return_metadata=True hands back the metadata dict; the declared
            # `-> str` describes only the common, text-only contract.
            return {"text": output_text, "tools_used": tools_actually_used}  # type: ignore[return-value]
        return output_text

    except asyncio.TimeoutError as e:
        # Log timeout as warning without stack trace
        self.log_warning(f"Response with tools timed out: {e}")
        raise
    except Exception as e:
        overflow = _meter_overflow(meter, e, request_params, round_index, meter_seqs)
        if overflow is not None:
            self.log_warning(f"Response with tools rejected as over the context window: {e}")
            if overflow is e:
                raise
            raise overflow from e
        error_msg = str(e)
        if "mcp server" in error_msg.lower() and ("404" in error_msg or "424" in error_msg):
            # Same as the streaming twin: the handler retries without the failed server, so an
            # MCP connection error is a WARNING, not a crash-shaped traceback.
            self.log_warning(f"MCP connection failed (will retry without failed server): {error_msg}")
        else:
            self.log_error(f"Error creating response with tools and timeout: {e}", exc_info=True)
        raise
    finally:
        _close_attempt_error(attempt_sink, attempts, usage_captured)
