from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

import aiohttp
from openai import APIStatusError, AsyncOpenAI

from config import (FAST_SERVICE_TIER_MODELS, clamp_effort, config,
                    supports_cache_breakpoints, supports_sampling)
from logger import LoggerMixin, setup_logger
from openai_client.container_errors import is_container_gone, is_container_wedged

from .api import images as image_api
from .api import responses as responses_api
from .api import token_count as token_count_api
from .api import tool_loop as tool_loop_api
from .api import vision as vision_api
from .api.responses import (STALE_RECONSIDERATION_DECISION_SCHEMA,
                            STALE_RECONSIDERATION_REDO_RESPONSE_FORMAT,
                            STALE_RECONSIDERATION_REDO_SCHEMA,
                            STALE_RECONSIDERATION_RESPONSE_FORMAT,
                            ReconsiderationDecision, ReconsiderationDecisionError)
from .utilities import ImageData

_request_log = setup_logger(name="slack_bot.request_builder")

# What a channel-layout request may carry. Typed items are the tool loop's own round-trip
# records; the content parts are the only ones the Responses API accepts inside a role message.
_CHANNEL_TYPED_ITEMS = ("function_call", "function_call_output", "reasoning",
                        "code_interpreter_call")

# The keys each content part may keep, from the SDK's own param types
# (openai.types.responses.response_input_{text,image,file}_param). Our part dicts do double duty
# — API part AND DB metadata — so `source`, `url`, `original_url` and friends ride along and one
# of them is a 400 for the whole turn. Type alone is not enough: the keys have to be picked off.
#
# `file_id` is excluded on both image and file parts even though the SDK accepts it. It means an
# OPENAI file id and ours is Slack's (`F0BGSHE3JGJ`), which earns its own 400. Same rule as
# message_processor.utilities._API_PART_KEYS, which sanitizes upstream.
_CHANNEL_PART_KEYS: Dict[Any, tuple] = {
    "input_text": ("type", "text", "prompt_cache_breakpoint"),
    "input_image": ("type", "image_url", "detail", "prompt_cache_breakpoint"),
    "input_file": ("type", "filename", "file_data", "file_url", "detail",
                   "prompt_cache_breakpoint"),
}


def attach_cache_breakpoint(part: Dict[str, Any], model: Optional[str]) -> Dict[str, Any]:
    """Mark a content part as an explicit prompt-cache breakpoint.

    Explicit breakpoints exist on the 5.6 family and GPT-6; on anything else the marker is an
    unknown parameter, so the part comes back unchanged and the miss is logged. Returns a NEW
    dict when it marks — never mutates the caller's part.
    """
    if not supports_cache_breakpoints(model):
        _request_log.debug(
            f"prompt_cache_breakpoint unsupported on {model}; part left unmarked")
        return part
    return {**part, "prompt_cache_breakpoint": {"mode": "explicit"}}


# One re-send when OpenAI itself is overloaded (owner decision): the SDK's own retries stay off
# (max_retries=0 below) so timeouts still fail fast. No tuned delay exists for this; 2s is the
# pause. ONLY a 503 — OpenAI's "overloaded" rejection, refused before anything ran. A 500/502/504
# can arrive after hosted tools (code interpreter, …) already executed, so re-sending one could
# repeat a side effect; 4xx, timeouts, MCP 424s and context errors are never retried either.
_SERVER_OVERLOAD_STATUS = 503
_SERVER_OVERLOAD_RETRY_PAUSE_S = 2.0
# Never re-sent at all: an image generation or edit is the side effect.
_NO_RETRY_OPERATIONS = frozenset({"token_count", "image_generation", "image_edit"})


def _is_server_overload(exc: BaseException) -> bool:
    """OpenAI's 503 overload rejection — the one failure a single re-send can cure safely."""
    return (isinstance(exc, APIStatusError)
            and getattr(exc, "status_code", None) == _SERVER_OVERLOAD_STATUS)


def _channel_input_items(input_items: List[Dict[str, Any]],
                         model: str) -> List[Dict[str, Any]]:
    """The channel stream, allowlisted.

    Anything the API would reject is dropped rather than passed on: our own dicts do double
    duty (API part AND DB metadata), and one stray key is a 400 for the whole turn. Every part
    is rebuilt from `_CHANNEL_PART_KEYS` rather than forwarded, so the caller's dict is never
    mutated and a 5.5 retry never edits an input a later 5.6 retry reuses.
    """
    keep_breakpoints = supports_cache_breakpoints(model)
    items: List[Dict[str, Any]] = []
    for item in input_items or []:
        if not isinstance(item, dict):
            _request_log.debug("channel layout dropped a non-dict input item")
            continue
        item_type = item.get("type")
        if item_type is not None:
            if item_type in _CHANNEL_TYPED_ITEMS:
                items.append(item)
            else:
                _request_log.debug(f"channel layout dropped input item type {item_type!r}")
            continue
        role, content = item.get("role"), item.get("content")
        if not role:
            _request_log.debug("channel layout dropped an input item with no role")
            continue
        if isinstance(content, str):
            items.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            _request_log.debug(f"channel layout dropped {role} item with unusable content")
            continue
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            allowed = _CHANNEL_PART_KEYS.get(part.get("type"))
            if allowed is None:
                continue
            clean = {k: v for k, v in part.items() if k in allowed and v is not None}
            if not keep_breakpoints:
                clean.pop("prompt_cache_breakpoint", None)
            parts.append(clean)
        if not parts:
            _request_log.debug(f"channel layout dropped {role} item with no usable parts")
            continue
        items.append({"role": role, "content": parts})
    return items


def _build_request_params(
    *,
    model: Optional[str],
    input_items: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    effort_override: Optional[str] = None,
    reasoning_summary: Optional[str] = None,
    verbosity: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    stream: bool = False,
    store: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    parallel_tool_calls: Optional[bool] = None,
    include: Optional[List[str]] = None,
    prompt_cache_key: Optional[str] = None,
    prompt_cache_options: Optional[Dict[str, Any]] = None,
    layout: str = "legacy",
    legacy_kind: str = "plain",
    legacy_cache_params: bool = True,
    service_tier_eligible: bool = False,
) -> Dict[str, Any]:
    """Assemble one Responses-API request.

    ``layout="legacy"`` reproduces what each caller built for itself: ``legacy_kind="plain"``
    prepends the system prompt as a developer input item, ``"tools"`` promotes it to top-level
    ``instructions``. DM turns stay on it, byte for byte, including the plain timeout twin's
    missing cache params (``legacy_cache_params=False``) — that gap is a bug, but it is a
    SHIPPED request shape and only the channel layout fixes it.

    ``layout="channel"`` is the one canonical shape (spec §3): instructions for every path,
    allowlisted input items, cache policy applied everywhere.

    ``service_tier_eligible`` is the fast tier's opt-in. It carries BOTH facts: that this call
    site is a user-facing turn rather than a housekeeping one (this builder also serves
    reconsideration, background and research calls), and that the person whose turn it is asked
    for the fast tier. Only a caller that flags itself may buy the 2x price.

    ``effort_override`` is one call's departure from the thread's baseline effort. On GPT-6 the
    baseline STAYS in top-level ``reasoning.effort`` and the override rides a trailing
    ``configuration_update`` input item, because a changed top-level effort is a full prompt-cache
    miss there while the item preserves the cache (measured 2026-09-08: 4016 cached tokens kept).
    On every other family it simply replaces the top-level effort, which is today's behaviour.

    ``reasoning_summary`` ("auto") asks the model to narrate its own reasoning as summary parts
    alongside the answer. It is MERGED into the same ``reasoning`` dict as the effort — the two
    are one object to the API — and only the background job asks for it, because it is the one
    caller with a surface (the live status card) that has something to do with the narration.
    """
    model = model or config.gpt_model
    temperature = temperature if temperature is not None else config.default_temperature
    max_output_tokens = max_output_tokens or config.default_max_tokens
    top_p = top_p if top_p is not None else config.default_top_p
    # Clamp guards against stored/legacy efforts the model rejects (`minimal` on 5.6 and
    # GPT-6 Luna, `max` on 5.5, both `none` and `minimal` on every Astra and the 6.1/6.2 Sols).
    gpt6 = model.startswith("gpt-6")
    effort = clamp_effort(model, reasoning_effort or config.default_reasoning_effort)
    config_update: Optional[Dict[str, Any]] = None
    # The effort this call actually runs at: the baseline, or the override when there is one.
    effective_effort = effort
    if effort_override:
        overridden = clamp_effort(model, effort_override)
        effective_effort = overridden
        if gpt6:
            config_update = {"type": "configuration_update",
                             "reasoning": {"effort": overridden}}
        else:
            effort = overridden
    channel = layout == "channel"

    if channel:
        items = _channel_input_items(input_items, model)
    elif legacy_kind == "tools":
        # Raw Responses-API items (function_call / function_call_output from the tool loop)
        # carry a "type" and pass through as-is.
        items = [msg if "type" in msg else {"role": msg["role"], "content": msg["content"]}
                 for msg in input_items]
    else:
        items = [{"role": "developer", "content": system_prompt}] if system_prompt else []
        items += [{"role": msg["role"], "content": msg["content"]} for msg in input_items]

    if config_update is not None:
        # AFTER the channel allowlist has run: `_CHANNEL_TYPED_ITEMS` does not carry
        # `configuration_update`, so an item appended before normalization is dropped.
        items = [*items, config_update]

    params: Dict[str, Any] = {"model": model, "input": items}
    if tools is not None or legacy_kind == "tools":
        params["tools"] = tools
    if not gpt6:
        # This slot, not the sampling branch below: the 5.5/5.6 request shape is shipped and
        # must stay byte-identical, key order included. GPT-6 sends its sampling keys (if any)
        # from the sampling branch below.
        params["temperature"] = temperature
    params["max_output_tokens"] = max_output_tokens
    params["store"] = store
    if stream:
        params["stream"] = True
    if parallel_tool_calls is not None:
        params["parallel_tool_calls"] = parallel_tool_calls
    if tool_choice is not None:
        params["tool_choice"] = tool_choice
    if include is not None:
        params["include"] = include
    if system_prompt and (channel or legacy_kind == "tools"):
        params["instructions"] = system_prompt

    params["reasoning"] = {"effort": effort}
    if reasoning_summary:
        # MERGED, never a replacement: the effort above is the whole reason this dict exists,
        # and a summary that dropped it would silently move every job to the model's default
        # effort. Only a caller that asks gets the key, so every shipped request shape — whose
        # serialized bytes tests pin — is unchanged by this parameter's existence.
        params["reasoning"]["summary"] = reasoning_summary
    params["text"] = {"verbosity": verbosity or config.default_verbosity}

    # gpt-5.5, the 5.6 family, GPT-6 Luna and GPT-6.1 Terra allow temperature/top_p when
    # reasoning=none (5.6 verified live 2026-07-09, Luna 2026-09-23, Terra 2026-10-28:
    # effort=none + temperature/top_p -> 200). Astra, 6.1 Sol, 6.2 Astra/Sol and 6.3 Astra reject
    # them at any effort (verified live 2026-09-08 / 2026-09-29 / 2026-11-17 / 2026-12-11; the API
    # tolerates temperature=1.0 there), and our policy is to send neither, so they take no
    # branch here.
    # On a GPT-6 override the API judges sampling against the EFFECTIVE (post-update) effort
    # (live-probed 2026-09-23: base `none` + temperature + update->`high` = 400), so that is the
    # effort tested; everywhere else the override has already replaced `effort`.
    if supports_sampling(model, effective_effort):
        if gpt6:
            # Luna reasoning `none`: neither key has a slot above, so both land here.
            params["temperature"] = temperature
        params["top_p"] = top_p
    elif not gpt6:
        params["temperature"] = 1.0  # MUST be 1.0 for reasoning models

    # GPT-6 enters unconditionally: its cache shape is not an opt-in the way 5.5's retention
    # param was, it is how the family caches, and `legacy_cache_params=False` on a non-channel
    # call was silently dropping both the key and the ttl. The `channel or legacy_cache_params`
    # gate stays exactly as it was for 5.5/5.6, whose serialized requests must not move.
    if channel or legacy_cache_params or gpt6:
        # Three families, three cache shapes. gpt-5.5 keeps the explicit 24h retention param;
        # the 5.6 family caches implicitly (retention is deprecated there) and takes explicit
        # breakpoints instead; GPT-6 also caches implicitly and takes its ttl through
        # prompt_cache_options — "24h" is a 400 there, and prompt_cache_retention returns
        # 200 as a deprecated no-op, which is exactly why it must not be sent. The per-thread
        # key routes repeat calls to the same cache shard on all three.
        if model.startswith("gpt-5.5"):
            params["prompt_cache_retention"] = "24h"
        if prompt_cache_key and (model.startswith("gpt-5.5") or model.startswith("gpt-5.6")
                                 or gpt6):
            params["prompt_cache_key"] = prompt_cache_key
        if gpt6:
            # "30m" is our configured policy and the API default; sending it is belt-and-braces
            # against the default moving. Through 6.2 it was also the only accepted ttl; the
            # 2026-12-11 probe found gpt-6.3-astra also accepts "12h", which we do not enable.
            params["prompt_cache_options"] = prompt_cache_options or {"ttl": "30m"}
        elif prompt_cache_options:
            if model.startswith("gpt-5.6"):
                params["prompt_cache_options"] = prompt_cache_options
            else:
                _request_log.debug(
                    f"prompt_cache_options dropped: unsupported on {model}")

    # Fast tier: an eligible call site, `fast` in config, and a model that honors it. A
    # `standard` config sends NOTHING — the API's default is the literal "default" and
    # "standard" is not a value it accepts, so omission is the only correct way to say it.
    if (service_tier_eligible and config.openai_service_tier == "fast"
            and model in FAST_SERVICE_TIER_MODELS):
        params["service_tier"] = "fast"
    return params


class OpenAIClient(LoggerMixin):
    """Async wrapper for OpenAI API using Responses API."""

    # Declared here rather than only in __init__: that body is untyped, so mypy cannot pick the
    # annotation up from the assignment there.
    _session: Optional[aiohttp.ClientSession]

    def _get_session(self) -> aiohttp.ClientSession:
        """Get or create a reusable aiohttp session"""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=30)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def _cleanup_session(self):
        """Clean up aiohttp session"""
        if self._session and not self._session.closed:
            await self._session.close()
            self.log_debug("OpenAI client aiohttp session closed")

    async def close(self):
        """Close OpenAI client and cleanup resources"""
        await self._cleanup_session()
        if hasattr(self, 'client') and self.client:
            await self.client.close()
            self.log_debug("OpenAI client closed and resources cleaned up")

    def __init__(self):
        # Initialize async OpenAI client with timeout directly
        # The OpenAI SDK accepts timeout as a parameter
        self.client = AsyncOpenAI(
            api_key=config.openai_api_key,
            timeout=config.api_timeout_read,  # Use read timeout as the overall timeout
            max_retries=0,  # Disable retries to fail fast on timeout
        )

        # Store streaming timeout for later use
        self.stream_timeout_seconds = config.api_timeout_streaming_chunk

        # Initialize aiohttp session for image downloads
        self._session = None

        self.log_info(
            f"Async OpenAI client initialized with timeout: {config.api_timeout_read}s, "
            f"streaming_chunk: {self.stream_timeout_seconds}s, max_retries: 0"
        )
        self.log_debug(
            f"Client timeout object: {self.client.timeout}, type: {type(self.client.timeout)}"
        )

    def _get_operation_timeout(self, operation_type: str) -> float:
        """Get timeout for specific operation type based on complexity and expected duration."""

        # Operation-specific timeouts based on real-world usage patterns
        operation_timeouts = {
            # Image operations - dedicated (longer) image budget; vision stays on read
            "image_generation": config.api_timeout_image,  # Dedicated image timeout
            "image_edit": config.api_timeout_image,        # Dedicated image timeout
            "vision_analysis": config.api_timeout_read,   # Use configured timeout

            # All text operations - use streaming chunk timeout from config
            "text_with_tools": config.api_timeout_streaming_chunk,      # Use configured timeout
            "text_normal": config.api_timeout_streaming_chunk,          # Use configured timeout
            "utility_call": config.api_timeout_streaming_chunk,          # Utility-model hops
            "token_count": config.api_timeout_streaming_chunk,           # Context meter (same as utility)
            "prompt_enhancement": config.api_timeout_streaming_chunk,    # Use configured timeout

            # Streaming operations
            "streaming_chunk": config.api_timeout_streaming_chunk,  # Time between chunks
            "streaming": config.api_timeout_read,  # Overall streaming timeout

            # Fallback - use full API timeout
            "general": config.api_timeout_read,
        }

        timeout = operation_timeouts.get(operation_type, config.api_timeout_read)

        self.log_debug(f"Operation '{operation_type}' using timeout: {timeout}s")
        return timeout

    async def _safe_stream_iteration(self, stream, operation_type: str = "streaming"):
        """
        Safely iterate over a stream with activity-based timeout protection.

        Args:
            stream: The async stream to iterate over
            operation_type: Type of operation for timeout determination

        Yields:
            Events from the stream

        Raises:
            asyncio.TimeoutError: If no activity for timeout period
        """
        start_time = asyncio.get_event_loop().time()

        # Get the appropriate timeout for this operation type
        # This will be API_TIMEOUT_STREAMING_CHUNK for text operations
        # or API_TIMEOUT_READ for image/vision operations
        activity_timeout = self._get_operation_timeout(operation_type)

        # Warning threshold for long gaps between chunks
        chunk_warning_threshold = 30.0  # Warn after 30 seconds of no activity

        last_activity_time = start_time
        first_event = True
        warned_about_delay = False  # Track if we've warned about this delay
        total_events = 0

        self.log_debug(f"Starting stream iteration with activity-based timeout={activity_timeout}s for {operation_type}")

        while True:
            try:
                # Try to get next event with activity timeout
                # This timeout resets on each activity
                time_since_activity = asyncio.get_event_loop().time() - last_activity_time
                remaining_timeout = max(activity_timeout - time_since_activity, 1.0)

                try:
                    event = await asyncio.wait_for(
                        stream.__anext__(),
                        timeout=remaining_timeout
                    )

                    # We got activity! Reset the activity timer
                    current_time = asyncio.get_event_loop().time()
                    time_since_last = current_time - last_activity_time

                    # Log if there was a significant gap
                    if time_since_last > chunk_warning_threshold:
                        self.log_debug(
                            f"Stream event received after {time_since_last:.1f}s gap (event #{total_events + 1})"
                        )
                    elif first_event:
                        self.log_debug("Received first streaming event")
                        first_event = False

                    last_activity_time = current_time
                    warned_about_delay = False  # Reset warning flag on activity
                    total_events += 1

                    yield event

                except asyncio.TimeoutError:
                    # Check if we've exceeded the activity timeout
                    time_since_activity = asyncio.get_event_loop().time() - last_activity_time

                    if time_since_activity >= activity_timeout:
                        # No activity for the full timeout period - this is a real timeout
                        elapsed_total = asyncio.get_event_loop().time() - start_time
                        error_msg = (
                            f"Stream timeout: No activity for {activity_timeout}s "
                            f"(total elapsed: {elapsed_total:.1f}s, events received: {total_events})"
                        )
                        self.log_error(error_msg)
                        # Create TimeoutError with operation_type for retry logic
                        timeout_error = asyncio.TimeoutError(error_msg)
                        # Ad-hoc attribute the retry logic reads back off the exception.
                        timeout_error.operation_type = operation_type  # type: ignore[attr-defined]
                        raise timeout_error

                    # Still within timeout but worth a warning
                    if time_since_activity >= chunk_warning_threshold and not warned_about_delay:
                        elapsed_total = asyncio.get_event_loop().time() - start_time
                        self.log_warning(
                            f"Stream activity warning: No data for {time_since_activity:.1f}s "
                            f"(will timeout after {activity_timeout}s of inactivity, "
                            f"total elapsed: {elapsed_total:.1f}s, events so far: {total_events})"
                        )
                        warned_about_delay = True

                    # Continue waiting for more activity
                    continue

            except StopAsyncIteration:
                # Stream completed normally
                elapsed = asyncio.get_event_loop().time() - start_time
                self.log_debug(f"Stream completed normally after {elapsed:.2f}s")
                break
            except Exception as e:
                # Don't catch the TimeoutError we raise for max duration
                if isinstance(e, asyncio.TimeoutError):
                    raise
                elapsed = asyncio.get_event_loop().time() - start_time

                # Check if this is an MCP connection error (expected failure, handled gracefully)
                error_msg = str(e)
                is_mcp_error = "mcp server" in error_msg.lower() and ("404" in error_msg or "424" in error_msg)

                if is_mcp_error:
                    # MCP errors are handled gracefully by retry logic - log as WARNING
                    self.log_warning(f"MCP server connection failed after {elapsed:.2f}s: {error_msg}")
                elif is_container_gone(e):
                    # A code-interpreter container that idle-expires mid-stream is handled by the
                    # caller (it unbinds the container and re-runs without it), exactly like the
                    # MCP case above. Logging it as an ERROR-with-traceback made a recovered turn
                    # look like a crash in production.
                    self.log_warning(
                        f"Code-interpreter container expired mid-stream after {elapsed:.2f}s: {error_msg}")
                elif is_container_wedged(e):
                    # A sandbox whose kernel died: alive to the API, unable to run code. Handled
                    # by the caller too (it unbinds and replaces), so same treatment — this used
                    # to be the ERROR-with-traceback that made the prod failure look unhandled.
                    self.log_warning(
                        f"Code-interpreter container can no longer run code after {elapsed:.2f}s: "
                        f"{error_msg}")
                else:
                    # Unexpected errors - log as ERROR with stack trace
                    self.log_error(f"Stream error after {elapsed:.2f}s: {e}")
                raise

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
        store: bool = False,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_options: Optional[Dict[str, Any]] = None,
        usage_sink: Optional[Dict[str, Any]] = None,
        attempt_sink: Optional[Any] = None,
        layout: str = "legacy",
        service_tier_eligible: bool = False,
        meter: Optional[Any] = None,
        round_index: int = 0,
    ) -> str:
        return await responses_api.create_text_response(
            self,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            store=store,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            usage_sink=usage_sink,
            attempt_sink=attempt_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            meter=meter,
            round_index=round_index,
        )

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
        prompt_cache_key: Optional[str] = None,
        prompt_cache_options: Optional[Dict[str, Any]] = None,
        usage_sink: Optional[Dict[str, Any]] = None,
        attempt_sink: Optional[Any] = None,
        mcp_tools_sink: Optional[Dict[str, Any]] = None,
        # Pre-existing gap found while wiring F32: handlers/text.py has always passed
        # mcp_results_sink here, but this wrapper never accepted it — so the no-tool-loop
        # branch (ENABLE_TOOL_LOOP=false with web_search/MCP on) raised TypeError. The
        # tool-loop path forwards **params straight through and so never hit it.
        mcp_results_sink: Optional[List[Dict[str, Any]]] = None,
        artifacts_sink: Optional[List[Dict[str, Any]]] = None,
        container_gone_sink: Optional[List[str]] = None,
        layout: str = "legacy",
        service_tier_eligible: bool = False,
        meter: Optional[Any] = None,
        round_index: int = 0,
    ) -> str:
        return await responses_api.create_text_response_with_tools(
            self,
            messages=messages,
            tools=tools,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            store=store,
            return_metadata=return_metadata,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            usage_sink=usage_sink,
            attempt_sink=attempt_sink,
            mcp_tools_sink=mcp_tools_sink,
            mcp_results_sink=mcp_results_sink,
            artifacts_sink=artifacts_sink,
            container_gone_sink=container_gone_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            meter=meter,
            round_index=round_index,
        )

    async def create_streaming_response(
        self,
        messages: List[Dict[str, Any]],
        stream_callback: Callable[[Optional[str]], Any],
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
        return await responses_api.create_streaming_response(
            self,
            messages=messages,
            stream_callback=stream_callback,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            store=store,
            tool_callback=tool_callback,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            usage_sink=usage_sink,
            attempt_sink=attempt_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            hidden_suppression_sink=hidden_suppression_sink,
            meter=meter,
            round_index=round_index,
            stop_check=stop_check,
        )

    async def create_streaming_response_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        stream_callback: Callable[[Optional[str]], Any],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        system_prompt: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        verbosity: Optional[str] = None,
        store: bool = False,
        tool_callback: Optional[Callable[[str, str], Any]] = None,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_options: Optional[Dict[str, Any]] = None,
        usage_sink: Optional[Dict[str, Any]] = None,
        attempt_sink: Optional[Any] = None,
        mcp_tools_sink: Optional[Dict[str, Any]] = None,
        # Same pre-existing gap as the non-streaming wrapper above — handlers/text.py passes
        # this on the no-tool-loop branch and it was never accepted here.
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
        stop_check: Optional[Callable[[], bool]] = None,
        include_search_sources: bool = False,
    ) -> str:
        return await responses_api.create_streaming_response_with_tools(
            self,
            messages=messages,
            tools=tools,
            stream_callback=stream_callback,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
            verbosity=verbosity,
            store=store,
            tool_callback=tool_callback,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            usage_sink=usage_sink,
            attempt_sink=attempt_sink,
            mcp_tools_sink=mcp_tools_sink,
            mcp_results_sink=mcp_results_sink,
            tool_event_callback=tool_event_callback,
            progress_callback=progress_callback,
            artifacts_sink=artifacts_sink,
            container_gone_sink=container_gone_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            hidden_suppression_sink=hidden_suppression_sink,
            meter=meter,
            round_index=round_index,
            stop_check=stop_check,
            include_search_sources=include_search_sources,
        )

    async def create_text_response_with_tool_loop(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        registry: Any,
        tool_context: Any,
        **params: Any,
    ) -> Dict[str, Any]:
        """Phase A: non-streaming response with local function-call execution.
        Returns {"text", "segments", "tools_used", "local_tool_calls"}."""
        return await tool_loop_api.create_text_response_with_tool_loop(
            self,
            messages=messages,
            tools=tools,
            registry=registry,
            tool_context=tool_context,
            **params,
        )

    async def create_streaming_response_with_tool_loop(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        registry: Any,
        tool_context: Any,
        stream_callback: Callable[[Optional[str]], Any],
        tool_callback: Optional[Callable[[str, str], Any]] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Phase A: streaming response with local function-call execution.
        Returns {"text", "segments", "tools_used", "local_tool_calls"}."""
        return await tool_loop_api.create_streaming_response_with_tool_loop(
            self,
            messages=messages,
            tools=tools,
            registry=registry,
            tool_context=tool_context,
            stream_callback=stream_callback,
            tool_callback=tool_callback,
            **params,
        )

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
        """The stale-reconsideration structured decision (STALE_RECONSIDERATION §4d).

        Responder-model semantics through the one request builder: reasoning efforts pin
        `temperature=1.0`; effort `none` passes the caller's pinned temperature and the
        builder-resolved `top_p`; `store=False`, `tools=[]`, strict decision schema,
        `API_TIMEOUT_READ`. `on_attempt_open(seq)` fires after the attempt opens and before the
        request; a raising callback never blocks the call. Raises
        `ReconsiderationDecisionError` (detail: refusal/incomplete/empty/schema_invalid) when
        no usable decision came back. `allow_redo` offers the redo decision; `tools` (not None)
        makes it the tooled pass over the turn's hosted tools (burst follow-ups B8/R2-3) —
        the same mode `build_reconsideration_create_kwargs` counts."""
        return await responses_api.create_reconsideration_decision(
            self,
            input_items=input_items,
            instructions=instructions,
            model=model,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            prompt_cache_key=prompt_cache_key,
            attempt_sink=attempt_sink,
            on_attempt_open=on_attempt_open,
            allow_redo=allow_redo,
            tools=tools,
        )

    async def count_input_tokens(
            self, create_kwargs: Dict[str, Any]) -> token_count_api.CountResult:
        """OpenAI's own input-token count for one `responses.create` body (CONTEXT_METER §3.1).
        Never raises except on cancellation; an unavailable count is `CountResult(None, False)`."""
        return await token_count_api.count_input_tokens(self, create_kwargs)

    async def classify_wake(
        self,
        *,
        sources: Any,
        channel_steering_text: Optional[str] = None,
        recent_context: Optional[str] = None,
        inflight_lines: Optional[str] = None,
    ) -> Optional[bool]:
        """THE gate call: one bit. True/False as the model decided, or None when it produced
        nothing usable — which the engine turns into a decline, never into a decision.
        `recent_context` / `inflight_lines` are the gate's recent-context block and in-flight
        lines (burst follow-ups Part A); empty with the block disabled = today's request."""
        return await responses_api.classify_wake(
            self, sources=sources, channel_steering_text=channel_steering_text,
            recent_context=recent_context, inflight_lines=inflight_lines)

    async def extract_memory(
        self,
        exchange_text: str,
        existing_memory: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Phase 9 post-response memory extraction. Returns {"action": "none"|"add"|"update", ...};
        conservative — any failure → {"action": "none"} (no write)."""
        return await responses_api.extract_memory(self, exchange_text=exchange_text, existing_memory=existing_memory)

    async def summarize_tool_result(self, text: str, max_chars: int,
                                    context: Optional[str] = None) -> Optional[str]:
        """F16: compress ONE overlong external tool output to a single line under max_chars,
        preserving URLs/titles/dates/figures/IDs verbatim. ``context`` is the request the
        assistant was answering, so the summary can keep what bears on it. Returns None on
        any failure (caller falls back to truncation); never raises."""
        return await responses_api.summarize_tool_result(self, text=text, max_chars=max_chars,
                                                         context=context)

    async def _safe_api_call(
        self,
        api_method: Callable,
        *args,
        timeout_seconds: Optional[float] = None,
        operation_type: str = "general",
        **kwargs,
    ):
        """Async wrapper for OpenAI API calls with enforced timeout."""

        # Determine timeout based on operation type and .env settings
        if timeout_seconds:
            timeout = timeout_seconds
        else:
            timeout = self._get_operation_timeout(operation_type)

        self.log_debug(
            f"Using timeout: {timeout}s for {operation_type} operation (from .env: "
            f"read={config.api_timeout_read}s, chunk={config.api_timeout_streaming_chunk}s)"
        )

        retried = False
        while True:
            try:
                # Use asyncio.wait_for for proper async timeout handling
                result = await asyncio.wait_for(
                    api_method(*args, **kwargs),
                    timeout=timeout
                )
                return result
            except asyncio.TimeoutError:
                raise self._timeout_error(operation_type, timeout)
            except Exception as e:
                # ONE re-send of this same request when OpenAI rejects it as overloaded (503 only;
                # see _is_server_overload). Same round, same input, so nothing earlier in the turn
                # repeats and nothing posts twice. The meter and image operations never retry. A
                # stream is covered only up to its first event: a 5xx arrives here, when `create`
                # opens it; a failure mid-stream surfaces from the iterator, outside this call.
                if (not retried and _is_server_overload(e)
                        and operation_type not in _NO_RETRY_OPERATIONS):
                    retried = True
                    self.log_warning(f"OpenAI {getattr(e, 'status_code', '5xx')} on "
                                     f"{operation_type}; retrying once")
                    await asyncio.sleep(_SERVER_OVERLOAD_RETRY_PAUSE_S)
                    continue
                classified = self._classified_error(e, operation_type, timeout)
                if classified is e:
                    raise
                raise classified

    def _timeout_error(self, operation_type: str, timeout: float) -> TimeoutError:
        """The asyncio timeout, as the TimeoutError the turn's retry logic reads."""
        # A token count is a meter, not a turn: its failures are WARNINGs (CONTEXT_METER §3.1).
        log_failure = self.log_warning if operation_type == "token_count" else self.log_error
        log_failure(f"API call ({operation_type}) timed out after {timeout}s")
        # Create TimeoutError with operation_type attribute for smart retry logic
        timeout_error = TimeoutError(f"OpenAI API call timed out after {timeout} seconds")
        # Ad-hoc attribute the retry logic reads back off the exception.
        timeout_error.operation_type = operation_type  # type: ignore[attr-defined]
        return timeout_error

    def _classified_error(self, e: Exception, operation_type: str,
                          timeout: float) -> Exception:
        """What a failed call raises: a timeout-shaped error as TimeoutError, anything else as
        itself."""
        error_msg = str(e).lower()
        if "timeout" in error_msg or "timed out" in error_msg or "read timeout" in error_msg:
            log_timeout = (self.log_warning if operation_type == "token_count"
                           else self.log_error)
            log_timeout(f"API call ({operation_type}) timed out after {timeout}s: {e}")
            # Create TimeoutError with operation_type attribute for smart retry logic
            timeout_error = TimeoutError(f"OpenAI API call timed out after {timeout} seconds")
            # Ad-hoc attribute the retry logic reads back off the exception.
            timeout_error.operation_type = operation_type  # type: ignore[attr-defined]
            return timeout_error
        return e

    async def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        background: Optional[str] = None,
        format: Optional[str] = None,
        compression: Optional[int] = None,
        enhance_prompt: bool = True,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> ImageData:
        return await image_api.generate_image(
            self,
            prompt=prompt,
            model=model,
            size=size,
            quality=quality,
            background=background,
            format=format,
            compression=compression,
            enhance_prompt=enhance_prompt,
            conversation_history=conversation_history,
        )

    async def _enhance_image_edit_prompt(
        self,
        user_request: str,
        image_description: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        return await image_api._enhance_image_edit_prompt(
            self,
            user_request=user_request,
            image_description=image_description,
            conversation_history=conversation_history,
            stream_callback=stream_callback,
        )

    async def _enhance_image_prompt(
        self,
        prompt: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        return await image_api._enhance_image_prompt(
            self,
            prompt=prompt,
            conversation_history=conversation_history,
            stream_callback=stream_callback,
        )

    async def analyze_images(
        self,
        images: List[str],
        question: str,
        detail: Optional[str] = None,
        enhance_prompt: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        verbosity: Optional[str] = None,
    ) -> str:
        # enhance_prompt is vestigial: the utility-model rewrite hop it used to gate is gone
        # (the only caller, image_catalog, always passed False). Kept solely so that explicit
        # `enhance_prompt=False` keyword keeps binding; drop it there and here together.
        #
        # model/reasoning_effort/verbosity override the analysis defaults (gpt_model +
        # analysis_*). The ambient vision worker passes the utility model + clamped utility
        # effort so a message the bot never answered doesn't cost primary-model spend, and the
        # recorded model matches the one that actually ran. Omitted → the original behavior.
        return await vision_api.analyze_images(
            self,
            images=images,
            question=question,
            detail=detail,
            conversation_history=conversation_history,
            system_prompt=system_prompt,
            stream_callback=stream_callback,
            model=model,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
        )

    async def edit_image(
        self,
        input_images: List[str],
        prompt: str,
        model: Optional[str] = None,
        input_mimetypes: Optional[List[str]] = None,
        image_description: Optional[str] = None,
        input_fidelity: str = "low",
        quality: Optional[str] = None,
        background: Optional[str] = None,
        mask: Optional[str] = None,
        output_format: str = "png",
        output_compression: int = 100,
        enhance_prompt: bool = True,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> ImageData:
        return await image_api.edit_image(
            self,
            input_images=input_images,
            prompt=prompt,
            model=model,
            input_mimetypes=input_mimetypes,
            image_description=image_description,
            input_fidelity=input_fidelity,
            quality=quality,
            background=background,
            mask=mask,
            output_format=output_format,
            output_compression=output_compression,
            enhance_prompt=enhance_prompt,
            conversation_history=conversation_history,
        )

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
        return await responses_api._create_text_response_with_timeout(
            self,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            store=store,
            timeout_seconds=timeout_seconds,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            attempt_sink=attempt_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            meter=meter,
            round_index=round_index,
        )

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
        return await responses_api._create_text_response_with_tools_with_timeout(
            self,
            messages=messages,
            tools=tools,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            store=store,
            timeout_seconds=timeout_seconds,
            return_metadata=return_metadata,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            usage_sink=usage_sink,
            attempt_sink=attempt_sink,
            mcp_tools_sink=mcp_tools_sink,
            mcp_results_sink=mcp_results_sink,
            artifacts_sink=artifacts_sink,
            container_gone_sink=container_gone_sink,
            layout=layout,
            service_tier_eligible=service_tier_eligible,
            meter=meter,
            round_index=round_index,
        )


__all__ = ["OpenAIClient", "ImageData", "attach_cache_breakpoint",
           "ReconsiderationDecision", "ReconsiderationDecisionError",
           "STALE_RECONSIDERATION_DECISION_SCHEMA", "STALE_RECONSIDERATION_RESPONSE_FORMAT",
           "STALE_RECONSIDERATION_REDO_SCHEMA", "STALE_RECONSIDERATION_REDO_RESPONSE_FORMAT"]
