"""Redesign Phases A + D — local function-call loop, ToolRegistry, react tool, footer shape.

All stubbed I/O: no live Slack, no live OpenAI, no legacy suite.
"""
import asyncio
import base64
import copy
import io
import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.responses import ResponseCodeInterpreterToolCall
from PIL import Image

from config import config
from message_processor.tool_registry import ToolContext, ToolRegistry, serialize_tool_result
from openai_client.api import tool_loop
from openai_client.api import responses as responses_api
from slack_client.messaging import SlackMessagingMixin
from message_processor.handlers.text import TextHandlerMixin


# --------------------------------------------------------------------------- helpers

class _Client:
    """Minimal OpenAIClient stand-in for the loop functions (they only use log_*)."""
    def log_info(self, *a, **k): pass
    def log_debug(self, *a, **k): pass
    def log_warning(self, *a, **k): pass
    def log_error(self, *a, **k): pass


def _registry_with(name="echo", executor=None, schema_extra=None):
    reg = ToolRegistry()
    schema = {"type": "function", "name": name, "description": "t", "parameters": {"type": "object"}}
    if schema_extra:
        schema.update(schema_extra)
    reg.register(schema, executor or (lambda ctx, args: _ok(args)))
    return reg


async def _ok(args):
    return {"ok": True, "echo": args}


def _ok_exec():
    """A second executor for registries that need more than one tool (F37 free-tool tests)."""
    return lambda ctx, args: _ok(args)


def _call(name="echo", call_id="c1", arguments='{"x": 1}'):
    return {"call_id": call_id, "name": name, "arguments": arguments}


class _FakeRounds:
    """Scripted create_text_response_with_tools replacement: one entry per round."""
    def __init__(self, rounds):
        self.rounds = rounds  # list of (text, [calls])
        self.invocations = []

    async def __call__(self, client, messages, tools, return_metadata=True,
                       function_call_sink=None, tool_choice=None, **params):
        self.invocations.append({
            "messages": list(messages),
            "tool_choice": tool_choice,
        })
        idx = min(len(self.invocations) - 1, len(self.rounds) - 1)
        text, calls = self.rounds[idx]
        if tool_choice != "none" and function_call_sink is not None:
            function_call_sink.extend(calls)
        return {"text": text, "tools_used": []}


# --------------------------------------------------------------------------- registry

class TestToolRegistry:
    @pytest.mark.asyncio
    async def test_dispatch_executes_registered_tool(self):
        async def exec_(ctx, args):
            return {"ok": True, "got": args["q"], "channel": ctx.channel_id}
        reg = _registry_with(executor=exec_)
        out = await reg.dispatch(ToolContext(channel_id="C1"), "echo", '{"q": "hi"}')
        assert out == {"ok": True, "got": "hi", "channel": "C1"}

    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        reg = _registry_with()
        out = await reg.dispatch(ToolContext(), "nope", "{}")
        assert out["ok"] is False and out["error"] == "unknown_tool"

    @pytest.mark.asyncio
    async def test_malformed_arguments(self):
        reg = _registry_with()
        out = await reg.dispatch(ToolContext(), "echo", "{not json")
        assert out["ok"] is False and out["error"] == "bad_arguments"

    @pytest.mark.asyncio
    async def test_executor_exception_is_wrapped(self):
        async def boom(ctx, args):
            raise RuntimeError("kaput")
        reg = _registry_with(executor=boom)
        out = await reg.dispatch(ToolContext(), "echo", "{}")
        assert out["ok"] is False and out["error"] == "execution_error" and "kaput" in out["message"]

    @pytest.mark.asyncio
    async def test_executor_timeout(self, monkeypatch):
        monkeypatch.setattr(config, "tool_call_timeout", 0.05)
        async def slow(ctx, args):
            await asyncio.sleep(1)
        reg = _registry_with(executor=slow)
        out = await reg.dispatch(ToolContext(), "echo", "{}")
        assert out["ok"] is False and out["error"] == "timeout"

    @pytest.mark.asyncio
    async def test_per_tool_timeout_overrides_config(self, monkeypatch):
        # A generous global cap must not save a tool with its own tiny per-tool timeout.
        monkeypatch.setattr(config, "tool_call_timeout", 100.0)
        reg = ToolRegistry()
        async def slow(ctx, args):
            await asyncio.sleep(1)
        reg.register({"type": "function", "name": "slow", "parameters": {}},
                     slow, timeout=0.05)
        out = await reg.dispatch(ToolContext(), "slow", "{}")
        assert out["ok"] is False and out["error"] == "timeout"
        assert "0s" in out["message"]  # honest: reports the per-tool number, not config's

    @pytest.mark.asyncio
    async def test_default_tools_still_use_config_timeout(self, monkeypatch):
        # timeout=None (the default) falls through to config.tool_call_timeout.
        monkeypatch.setattr(config, "tool_call_timeout", 0.05)
        async def slow(ctx, args):
            await asyncio.sleep(1)
        reg = _registry_with(executor=slow)  # registered without a per-tool timeout
        out = await reg.dispatch(ToolContext(), "echo", "{}")
        assert out["ok"] is False and out["error"] == "timeout"

    @pytest.mark.asyncio
    async def test_per_tool_timeout_allows_slow_run_config_would_abort(self, monkeypatch):
        # The whole point: a run longer than the global cap succeeds under a larger per-tool one.
        monkeypatch.setattr(config, "tool_call_timeout", 0.02)
        reg = ToolRegistry()
        async def okish(ctx, args):
            await asyncio.sleep(0.1)
            return {"ok": True}
        reg.register({"type": "function", "name": "okish", "parameters": {}},
                     okish, timeout=5.0)
        out = await reg.dispatch(ToolContext(), "okish", "{}")
        assert out == {"ok": True}

    def test_enabled_gate_hides_schema(self):
        reg = ToolRegistry()
        reg.register({"type": "function", "name": "gated", "parameters": {}},
                     _ok, enabled=lambda cfg: cfg.get("allow", False))
        assert reg.schemas({"allow": False}) == []
        assert [s["name"] for s in reg.schemas({"allow": True})] == ["gated"]
        assert reg.has_tools({"allow": True}) and not reg.has_tools({"allow": False})

    def test_serialize_truncates(self, monkeypatch):
        monkeypatch.setattr(config, "tool_result_max_chars", 20)
        s = serialize_tool_result({"data": "x" * 100})
        assert len(s) <= 20 + len(" …[truncated]") and s.endswith("…[truncated]")


# --------------------------------------------------------------------------- the loop

class TestToolLoop:
    @pytest.mark.asyncio
    async def test_no_calls_passthrough(self, monkeypatch):
        fake = _FakeRounds([("plain answer", [])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[{"role": "user", "content": "hi"}], tools=[],
            registry=_registry_with(), tool_context=ToolContext())
        assert out["text"] == "plain answer"
        assert out["local_tool_calls"] == []
        assert len(fake.invocations) == 1

    @pytest.mark.asyncio
    async def test_multi_round_appends_call_and_output_items(self, monkeypatch):
        fake = _FakeRounds([
            ("", [_call(call_id="c1")]),
            ("", [_call(call_id="c2", arguments='{"x": 2}')]),
            ("final answer", []),
        ])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[{"role": "user", "content": "hi"}], tools=[],
            registry=_registry_with(), tool_context=ToolContext())
        assert out["text"] == "final answer"
        assert [c["ok"] for c in out["local_tool_calls"]] == [True, True]
        assert "echo" in out["tools_used"]
        # Round 3's input: original message + 2×(function_call + function_call_output)
        final_input = fake.invocations[2]["messages"]
        types = [m.get("type") for m in final_input[1:]]
        assert types == ["function_call", "function_call_output"] * 2
        assert final_input[2]["call_id"] == "c1" and '"ok": true' in final_input[2]["output"]

    @pytest.mark.asyncio
    async def test_round_cap_forces_final_answer(self, monkeypatch):
        monkeypatch.setattr(config, "max_tool_rounds", 2)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 99)
        fake = _FakeRounds([("stubborn", [_call()])])  # would call tools forever
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(), tool_context=ToolContext())
        # 2 tool rounds + 1 forced tool_choice="none" round
        assert len(fake.invocations) == 3
        assert fake.invocations[-1]["tool_choice"] == "none"
        assert out["text"] == "stubborn"
        assert len(out["local_tool_calls"]) == 2

    @pytest.mark.asyncio
    async def test_call_cap_forces_final_answer(self, monkeypatch):
        monkeypatch.setattr(config, "max_tool_rounds", 99)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 3)
        fake = _FakeRounds([("done", [_call(call_id="a"), _call(call_id="b"), _call(call_id="c")])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(), tool_context=ToolContext())
        assert fake.invocations[-1]["tool_choice"] == "none"
        assert len(out["local_tool_calls"]) == 3

    @pytest.mark.asyncio
    async def test_reasoning_items_replayed_before_their_call(self, monkeypatch):
        """gpt-5.5 runs with reasoning — its reasoning items must be replayed in order
        ahead of the paired function_call or the stateless API rejects round 2."""
        reasoning_entry = {"type": "reasoning", "item": {"type": "reasoning", "id": "rs_1"}}
        fake = _FakeRounds([
            ("", [reasoning_entry, _call(call_id="c1")]),
            ("done", []),
        ])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[{"role": "user", "content": "hi"}], tools=[],
            registry=_registry_with(), tool_context=ToolContext())
        assert out["text"] == "done"
        replayed = fake.invocations[1]["messages"][1:]
        assert [m.get("type") for m in replayed] == ["reasoning", "function_call", "function_call_output"]
        assert replayed[0]["id"] == "rs_1"
        assert replayed[1]["call_id"] == "c1" and replayed[2]["call_id"] == "c1"
        # reasoning entries don't count as tool executions (F7 also captures an arg gist)
        assert out["local_tool_calls"] == [{"name": "echo", "ok": True, "gist": "x=<str>"}]

    @pytest.mark.asyncio
    async def test_tool_error_fed_back_not_raised(self, monkeypatch):
        async def boom(ctx, args):
            raise RuntimeError("dead")
        fake = _FakeRounds([("", [_call()]), ("answered anyway", [])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(executor=boom),
            tool_context=ToolContext())
        assert out["text"] == "answered anyway"
        assert out["local_tool_calls"] == [{"name": "echo", "ok": False, "gist": "x=<str>"}]
        # The error result still went back to the model as a function_call_output
        output_item = fake.invocations[1]["messages"][-1]
        assert output_item["type"] == "function_call_output" and "execution_error" in output_item["output"]

    @pytest.mark.asyncio
    async def test_streaming_loop_status_callbacks_and_result(self, monkeypatch):
        rounds = [("", [_call()]), ("streamed final", [])]
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            text, calls = rounds[min(state["n"], len(rounds) - 1)]
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
            return text

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools", fake_streaming)
        events = []
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            tool_callback=lambda t, s: events.append((t, s)))
        assert out["text"] == "streamed final"
        assert ("local:echo", "started") in events and ("local:echo", "completed") in events

    @pytest.mark.asyncio
    async def test_streaming_loop_returns_the_seam_joined_aggregate_not_just_the_last_round(
            self, monkeypatch):
        """A pre-tool preamble and the post-tool text are SEPARATE rounds. The old return handed
        back only the last round ("Fixed."), so the thread state remembered a different string
        than Slack displayed (which shows every round). Now the loop returns the canonical join,
        seam-separated exactly like the buffer the handler streams."""
        rounds = [("Fixing the chopsticks under Super Heavy.", [_call()]), ("Fixed.", [])]
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            text, calls = rounds[min(state["n"], len(rounds) - 1)]
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
            return text

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            tool_callback=lambda t, s: None, aggregate_segments=True)
        assert out["text"] == "Fixing the chopsticks under Super Heavy.\n\nFixed.", out["text"]

    @pytest.mark.asyncio
    async def test_aggregation_is_opt_in_default_returns_final_round_only(self, monkeypatch):
        """Deep research reads result["text"] as the report and never streams the intermediate
        "I'll search…" preambles to Slack — so the DEFAULT must stay final-round-only, or those
        preambles leak into the report. Only the chat handler passes aggregate_segments=True."""
        rounds = [("I'll look into that.", [_call()]), ("The final report.", [])]
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            text, calls = rounds[min(state["n"], len(rounds) - 1)]
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
            return text

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            tool_callback=lambda t, s: None)                      # no aggregate_segments
        assert out["text"] == "The final report.", out["text"]

    @pytest.mark.asyncio
    async def test_aggregate_keeps_whitespace_only_rounds_to_match_the_buffer(self, monkeypatch):
        """A wholly whitespace round is real committed text the handler's buffer keeps, so the
        aggregate must keep it too — dropping it would desync persisted text from the display
        ("A\\nB" on screen vs "A\\n\\nB" persisted)."""
        rounds = [("A", [_call()]), ("\n", [_call()]), ("B", [])]
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            text, calls = rounds[min(state["n"], len(rounds) - 1)]
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
            return text

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            tool_callback=lambda t, s: None, aggregate_segments=True)
        assert out["text"] == "A\nB", out["text"]      # the "\n" round is kept; no doubled seam

    @pytest.mark.asyncio
    async def test_a_seeded_tool_choice_seeds_only_the_first_round(self, monkeypatch):
        """F37 forces the delivery-plan call with tool_choice="required". Left set, it would
        force the SAME tool again on the next round: the model would be made to re-answer a
        question it had already answered, and _plan_delivery's executor would OVERWRITE the first
        plan with the second. Round 1 forced; never again."""
        seen = []
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            seen.append(tool_choice)
            # Only the forced round produces a call; afterwards the model would answer in text.
            if tool_choice == "required" and function_call_sink is not None:
                function_call_sink.extend([_call()])
            state["n"] += 1
            return "" if tool_choice == "required" else "done"

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=1, max_tool_calls=1, tool_choice="required")

        assert seen[0] == "required"          # round 1 is forced...
        assert "required" not in seen[1:]     # ...and no round after it is
        assert seen[1] == "none"              # the cap of 1 drives the wind-down round
        assert out["text"] == "done"

    @pytest.mark.asyncio
    async def test_bookkeeping_calls_do_not_spend_the_budget(self, monkeypatch):
        """F37 — THE ship-blocker this feature was rejected for.

        A live todo list fires on every transition. On the meter, those calls eat the round
        budget that the build phase needs for mount_file / create_image_asset: the status card
        would starve the deck it is reporting on, and the loop would force a final answer before
        the file was ever built. A card update is not what a runaway guard is guarding against.

        Here: a cap of 2 productive rounds, and the model interleaves bookkeeping throughout.
        Both real tools must still get to run."""
        registry = _registry_with(name="update_todos")
        registry.register({"type": "function", "name": "mount_file",
                           "parameters": {"type": "object", "properties": {}}}, _ok_exec())
        rounds = [
            [_call("update_todos", "a1")],                  # free
            [_call("update_todos", "a2")],                  # free
            [_call("mount_file", "b1")],                    # productive #1
            [_call("update_todos", "a3")],                  # free
            [_call("mount_file", "b2")],                    # productive #2 -> hits the cap
            [],
        ]
        state = {"n": 0}
        dispatched = []

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            i = state["n"]
            state["n"] += 1
            calls = rounds[i] if i < len(rounds) else []
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
                dispatched.extend(c["name"] for c in calls)
            return "final" if tool_choice == "none" or not calls else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=registry,
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=2, max_tool_calls=2, free_tools=("update_todos",))

        # Three bookkeeping calls rode free, and BOTH productive calls still got their turn.
        assert dispatched.count("update_todos") == 3
        assert dispatched.count("mount_file") == 2, (
            "a chatty todo list starved the real work — the exact bug this exists to prevent")
        assert out["text"] == "final"

    @pytest.mark.asyncio
    async def test_free_does_not_mean_unbounded(self, monkeypatch):
        """"Free" is a budget exemption, not a licence to loop forever. A model that only ever
        calls update_todos is still a runaway — just a cheap one — so free rounds have a ceiling
        of their own and the loop is forced to answer."""
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend([_call("update_todos", f"c{state['n']}")])
            return "gave up" if tool_choice == "none" else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(name="update_todos"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=2, max_tool_calls=2, free_tools=("update_todos",))

        # It terminated instead of spinning: the free ceiling is a multiple of the real cap.
        assert out["text"] == "gave up"
        assert state["n"] <= 2 * tool_loop._FREE_ROUND_CEILING + 2

    @pytest.mark.asyncio
    async def test_rounds_that_did_hosted_work_are_not_bookkeeping(self, monkeypatch):
        """The prod failure: a research job wrapped up mid-search and reported finding nothing.

        Its real work is HOSTED — web_search, MCP, code_interpreter — and none of those come back
        as a local function call, so a round of "three searches plus a card update" read as pure
        bookkeeping and spent the free allowance, and the loop forced a final answer with the
        search still running. For a job (NO_CAP) a round that did hosted work is work: it costs
        nothing at all, and twelve of them run to completion."""
        state = {"n": 0}
        seen_choices = []

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            seen_choices.append(tool_choice)
            if state["n"] > 12:
                return "the report"
            r = params["tool_event_callback"]({"kind": "web_search", "query": "q"})
            if r is not None and hasattr(r, "__await__"):
                await r
            if function_call_sink is not None:
                function_call_sink.extend([_call("update_todos", f"t{state['n']}a"),
                                           _call("update_todos", f"t{state['n']}b")])
            return ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(name="update_todos"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=tool_loop.NO_CAP, max_tool_calls=tool_loop.NO_CAP,
            free_tools=("update_todos",))

        assert state["n"] == 13, "the searching rounds were cut short"
        assert out["text"] == "the report"
        assert "none" not in seen_choices, "a searching round was billed as bookkeeping"

    @pytest.mark.asyncio
    async def test_hosted_work_for_a_capped_caller_keeps_the_free_ceiling(self, monkeypatch):
        """The exemption belongs to the caller that passed NO_CAP. A chat turn is on a budget,
        and that budget is the only thing that ever ends its turn — an unbilled "one search plus
        one bookkeeping call" round would spin forever, holding the thread lock. Capped caller,
        no exemption."""
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            if tool_choice == "none":
                return "gave up"
            r = params["tool_event_callback"]({"kind": "web_search", "query": "q"})
            if r is not None and hasattr(r, "__await__"):
                await r
            if function_call_sink is not None:
                function_call_sink.extend([_call("update_todos", f"t{state['n']}a"),
                                           _call("update_todos", f"t{state['n']}b")])
            return ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(name="update_todos"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=2, max_tool_calls=2, free_tools=("update_todos",))

        assert out["text"] == "gave up"
        assert state["n"] <= 2 * tool_loop._FREE_ROUND_CEILING + 2

    @pytest.mark.asyncio
    async def test_one_finite_cap_is_enough_to_keep_the_free_ceiling(self, monkeypatch):
        """Codex review: the exemption belongs to a caller with NO budget at all, so it takes
        NO_CAP on BOTH caps. A caller that rationed its ROUNDS still expects that ration to end
        its turn — exempting its hosted rounds from billing would carry it past the cap it
        asked for, forever, holding the thread lock."""
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            if tool_choice == "none":
                return "gave up"
            r = params["tool_event_callback"]({"kind": "web_search", "query": "q"})
            if r is not None and hasattr(r, "__await__"):
                await r
            if function_call_sink is not None:
                function_call_sink.append(_call("update_todos", f"t{state['n']}"))
            return ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(name="update_todos"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=2, max_tool_calls=tool_loop.NO_CAP,
            free_tools=("update_todos",))

        assert out["text"] == "gave up", "the finite round cap never ended the turn"
        assert state["n"] <= 2 * tool_loop._FREE_ROUND_CEILING + 2

    @pytest.mark.asyncio
    async def test_the_wrapped_event_callback_still_reaches_the_caller(self, monkeypatch):
        """The loop watches hosted events on their way past; it does not eat them. The research
        card is downstream of this and draws itself from exactly these payloads."""
        received = []

        async def caller_callback(payload):
            received.append(payload)

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            cb = params["tool_event_callback"]
            await cb({"kind": "web_search", "query": "q"})
            await cb({"kind": "code_interpreter", "status": "completed"})
            return "done"

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(name="update_todos"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            free_tools=("update_todos",), tool_event_callback=caller_callback)

        assert out["text"] == "done"
        assert [p["kind"] for p in received] == ["web_search", "code_interpreter"]

    @pytest.mark.asyncio
    async def test_no_cap_is_accepted_without_any_callback(self, monkeypatch):
        """NO_CAP used to demand a clock callback so that SOMETHING would end the turn. Jobs no
        longer carry an elapsed-time limit at all: the loop ends when the model stops asking for
        tools, and a hang is the transport watchdog's to catch, one request at a time."""
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            if state["n"] > 3:
                return "done at last"
            if function_call_sink is not None:
                function_call_sink.append(_call("mount_file", f"m{state['n']}"))
            return ""

        async def _spy(ctx, args):
            return {"ok": True}

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("mount_file", _spy),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=tool_loop.NO_CAP, max_tool_calls=tool_loop.NO_CAP)

        assert out["text"] == "done at last"
        assert state["n"] == 4, "the job was cut short by something that no longer exists"

    @pytest.mark.asyncio
    async def test_a_burst_of_free_calls_is_refused_before_it_is_dispatched(self, monkeypatch):
        """Codex review, round 2. Counting free calls only stops the NEXT round — by then the
        storm has already happened: a round's tool calls dispatch in PARALLEL, so one "free"
        round firing twenty update_todos means twenty concurrent executors and twenty Slack
        updates. The excess must be refused BEFORE dispatch.

        And refused, not dropped: a function_call left without a matching function_call_output
        is a 400 on the very next request. Every suppressed call still gets an answer."""
        executed = []

        async def _spy(ctx, args):
            executed.append(state["n"])          # which round dispatched it
            return {"ok": True}

        state = {"n": 0, "last_input": []}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            state["last_input"] = list(messages)     # what the NEXT request would send
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(
                    _call("update_todos", f"c{state['n']}_{i}") for i in range(20))
            return "stopped" if tool_choice == "none" else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("update_todos", _spy),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=2, max_tool_calls=2, free_tools=("update_todos",))

        assert out["text"] == "stopped"
        # No ROUND dispatched more than the burst cap — 18 of each 20 were never run at all.
        per_round = Counter(executed)
        assert per_round and max(per_round.values()) <= tool_loop._FREE_CALLS_PER_ROUND, (
            f"a round dispatched {max(per_round.values())} bookkeeping calls at once")
        # ...and yet EVERY call was ANSWERED: a function_call with no matching
        # function_call_output is a 400 on the very next request. Suppressed ≠ dropped.
        replayed = state["last_input"]
        made = [m for m in replayed if m.get("type") == "function_call"]
        answered = [m for m in replayed if m.get("type") == "function_call_output"]
        assert made and {m["call_id"] for m in made} == {m["call_id"] for m in answered}
        refused = [m for m in answered if "too_many_calls_this_round" in str(m.get("output"))]
        assert len(refused) == len(made) - len(executed)

    @pytest.mark.asyncio
    async def test_a_round_cannot_dispatch_more_productive_calls_than_the_budget_has_left(
            self, monkeypatch):
        """Codex review. Productive calls were charged only AFTER dispatch_all had already run
        them in parallel, so the cap could only ever stop the NEXT round — and one response
        carrying a dozen import_web_image calls means a dozen fetches, vision calls and Slack
        uploads against a budget of three, all of them spent before anything counted them.

        The excess is refused BEFORE dispatch, and refused rather than dropped: a function_call
        with no matching function_call_output is a 400 on the very next request."""
        cap = 3
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        state = {"n": 0, "last_input": []}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            state["last_input"] = list(messages)     # what the NEXT request would send
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.extend(
                    _call("import_web_image", f"c{i}") for i in range(cap + 2))
            return "stopped" if tool_choice == "none" else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("import_web_image", _spy),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=9, max_tool_calls=cap)

        assert out["text"] == "stopped"
        # Exactly the remaining allowance reached the registry; the other two never ran at all.
        assert len(executed) == cap, (
            f"{len(executed)} calls dispatched against an allowance of {cap}")
        # ...and yet all five were ANSWERED — suppressed is not dropped.
        replayed = state["last_input"]
        made = [m for m in replayed if m.get("type") == "function_call"]
        answered = [m for m in replayed if m.get("type") == "function_call_output"]
        assert len(made) == cap + 2
        assert {m["call_id"] for m in made} == {m["call_id"] for m in answered}
        refused = [m for m in answered if "over_budget" in str(m.get("output"))]
        assert len(refused) == cap + 2 - len(executed)

    @pytest.mark.asyncio
    async def test_the_non_streaming_twin_holds_the_same_line_on_a_shotgun_round(
            self, monkeypatch):
        """The same gap, on the loop the non-streaming reply path runs. Both loops hand a whole
        round to dispatch_all at once, so both have to bind the cap BEFORE that call and not on
        the round after it — and the excess is answered on this path too."""
        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 3)
        cap = 3
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        fake = _FakeRounds([
            ("", [_call("import_web_image", f"c{i}") for i in range(cap + 2)]),
            ("stopped", []),
        ])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("import_web_image", _spy),
            tool_context=ToolContext())

        assert out["text"] == "stopped"
        assert len(executed) == cap, (
            f"{len(executed)} calls dispatched against an allowance of {cap}")
        replayed = fake.invocations[-1]["messages"]     # what the final request carried
        made = [m for m in replayed if m.get("type") == "function_call"]
        answered = [m for m in replayed if m.get("type") == "function_call_output"]
        assert len(made) == cap + 2
        assert {m["call_id"] for m in made} == {m["call_id"] for m in answered}
        refused = [m for m in answered if "over_budget" in str(m.get("output"))]
        assert len(refused) == cap + 2 - len(executed)

    @pytest.mark.asyncio
    async def test_a_mixed_round_is_charged_normally(self, monkeypatch):
        """Bookkeeping riding ALONGSIDE real work does not launder the round. Only the free
        calls are free; the round itself did real work and is billed for it."""
        registry = _registry_with(name="update_todos")
        registry.register({"type": "function", "name": "mount_file",
                           "parameters": {"type": "object", "properties": {}}}, _ok_exec())
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend([_call("update_todos", f"a{state['n']}"),
                                           _call("mount_file", f"b{state['n']}")])
            return "final" if tool_choice == "none" else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=registry,
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=1, max_tool_calls=9, free_tools=("update_todos",))

        # One mixed round exhausted the 1-round cap: round 2 is the forced wind-down.
        assert state["n"] == 2


# --------------------------------------------------------------------------- streaming event handling

class _StreamSelf(_Client):
    """Fake OpenAIClient exposing _safe_api_call/_safe_stream_iteration over scripted events."""
    def __init__(self, events):
        self._events = events

    async def _safe_api_call(self, fn, operation_type=None, **params):
        self.request_params = params
        return self._events

    async def _safe_stream_iteration(self, stream, operation_type=None):
        for e in stream:
            yield e

    @property
    def client(self):
        return SimpleNamespace(responses=SimpleNamespace(create=None))


def _ev(type_, **kw):
    return SimpleNamespace(type=type_, **kw)


class TestStreamingFunctionCallEvents:
    @pytest.mark.asyncio
    async def test_tool_round_suppresses_text_and_flush(self):
        item = SimpleNamespace(type="function_call", call_id="c9", name="echo", arguments='{"a":1}')
        events = [
            _ev("response.created"),
            _ev("response.output_item.added", item=item),
            _ev("response.output_text.delta", delta="let me check…"),
            _ev("response.output_item.done", item=item),
            _ev("response.completed"),
        ]
        chunks = []
        sink = []
        text = await responses_api.create_streaming_response_with_tools(
            _StreamSelf(events), messages=[{"role": "user", "content": "hi"}], tools=[],
            stream_callback=lambda c: chunks.append(c), function_call_sink=sink)
        assert sink == [{"type": "function_call", "call_id": "c9", "name": "echo", "arguments": '{"a":1}'}]
        assert chunks == []          # no preamble streamed, no None flush
        assert text == ""            # tool-round text discarded

    @pytest.mark.asyncio
    async def test_final_round_streams_and_flushes(self):
        events = [
            _ev("response.created"),
            _ev("response.output_text.delta", delta="hello "),
            _ev("response.output_text.delta", delta="world"),
            _ev("response.completed"),
        ]
        chunks = []
        sink = []
        text = await responses_api.create_streaming_response_with_tools(
            _StreamSelf(events), messages=[{"role": "user", "content": "hi"}], tools=[],
            stream_callback=lambda c: chunks.append(c), function_call_sink=sink)
        assert text == "hello world"
        assert chunks == ["hello ", "world", None]  # None = completion flush
        assert sink == []

    @pytest.mark.asyncio
    async def test_raw_items_pass_through_input(self):
        s = _StreamSelf([_ev("response.completed")])
        await responses_api.create_streaming_response_with_tools(
            s, messages=[
                {"role": "user", "content": "hi"},
                {"type": "function_call", "call_id": "c1", "name": "echo", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "{}"},
            ], tools=[], stream_callback=lambda c: None, function_call_sink=[])
        sent = s.request_params["input"]
        assert sent[1]["type"] == "function_call" and sent[2]["type"] == "function_call_output"

    @pytest.mark.asyncio
    async def test_tool_choice_forwarded(self):
        s = _StreamSelf([_ev("response.completed")])
        await responses_api.create_streaming_response_with_tools(
            s, messages=[{"role": "user", "content": "hi"}], tools=[],
            stream_callback=lambda c: None, tool_choice="none")
        assert s.request_params["tool_choice"] == "none"

    @pytest.mark.asyncio
    async def test_reasoning_only_round_still_flushes(self):
        """Reasoning items land in the sink, but without a function_call the round is
        final — the completion flush (stream_callback(None)) must still fire."""
        class _R:
            type = "reasoning"
            def model_dump(self, **kw):
                return {"type": "reasoning", "id": "rs_1", "summary": []}
        events = [
            _ev("response.output_item.done", item=_R()),
            _ev("response.output_text.delta", delta="answer"),
            _ev("response.completed"),
        ]
        chunks = []
        sink = []
        text = await responses_api.create_streaming_response_with_tools(
            _StreamSelf(events), messages=[{"role": "user", "content": "hi"}], tools=[],
            stream_callback=lambda c: chunks.append(c), function_call_sink=sink)
        assert text == "answer"
        assert chunks[-1] is None  # flush fired
        assert sink[0]["type"] == "reasoning"

    @pytest.mark.asyncio
    async def test_include_encrypted_reasoning_when_loop_active(self):
        s = _StreamSelf([_ev("response.completed")])
        await responses_api.create_streaming_response_with_tools(
            s, messages=[{"role": "user", "content": "hi"}], tools=[],
            stream_callback=lambda c: None, function_call_sink=[])
        assert s.request_params["include"] == ["reasoning.encrypted_content"]


# --------------------------------------------------------------------------- react tool

def _react_self():
    s = MagicMock()
    s.react = AsyncMock(return_value=True)

    # F38: the guard now calls _react_add (which reports whether THIS call actually added
    # the reaction, vs Slack's already_reacted). Delegate to the `react` stub these tests
    # drive, treating a successful add as genuinely ours — the already_reacted case gets
    # its own explicit coverage in test_ack_lifecycle.py.
    async def _react_add(channel_id, ts, emoji):
        ok = await s.react(channel_id, ts, emoji)
        return ok, ok
    s._react_add = _react_add
    s._react_tool_schema = SlackMessagingMixin._react_tool_schema.__get__(s)
    s.get_react_tool_schema = SlackMessagingMixin.get_react_tool_schema.__get__(s)
    s.execute_react_tool = SlackMessagingMixin.execute_react_tool.__get__(s)
    s._reserve_and_react = SlackMessagingMixin._reserve_and_react.__get__(s)
    s._reserve_and_react_owned = SlackMessagingMixin._reserve_and_react_owned.__get__(s)
    s._reserve_once = SlackMessagingMixin._reserve_once.__get__(s)
    s.settle_reaction_lease = SlackMessagingMixin.settle_reaction_lease.__get__(s)
    s._is_committed = SlackMessagingMixin._is_committed
    s._REMOVING = SlackMessagingMixin._REMOVING
    s._trim_reaction_guard = SlackMessagingMixin._trim_reaction_guard.__get__(s)
    s._REACTION_GUARD_MAX = SlackMessagingMixin._REACTION_GUARD_MAX
    s._REACTION_GUARD_RECENCY_S = SlackMessagingMixin._REACTION_GUARD_RECENCY_S
    # start with no reservation guard (None so the executor initializes it)
    s._reaction_guard = None
    s._reaction_guard_ts = None
    return s


class TestReactTool:
    def setup_method(self):
        self.ctx = ToolContext(channel_id="C1", thread_ts="100.0", trigger_ts="123.4")

    @pytest.mark.asyncio
    async def test_happy_path_defaults_to_trigger_ts(self, monkeypatch):
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada"])
        s = _react_self()
        out = await s.execute_react_tool(self.ctx, {"emoji": "tada"})
        assert out["ok"] is True and out["ts"] == "123.4"
        s.react.assert_awaited_once_with("C1", "123.4", "tada")

    @pytest.mark.asyncio
    async def test_explicit_ts_and_colon_stripping(self, monkeypatch):
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        s = _react_self()
        out = await s.execute_react_tool(self.ctx, {"emoji": ":thumbsup:", "ts": "999.9"})
        assert out["ok"] is True
        s.react.assert_awaited_once_with("C1", "999.9", "thumbsup")

    @pytest.mark.asyncio
    async def test_allowlist_refusal(self, monkeypatch):
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        s = _react_self()
        out = await s.execute_react_tool(self.ctx, {"emoji": "middle_finger"})
        assert out["ok"] is False and out["error"] == "emoji_not_allowed"
        s.react.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_two_distinct_emoji_both_land(self, monkeypatch):
        # F6: a user asking for several distinct emoji on one message gets several.
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada"])
        monkeypatch.setattr(config, "reaction_max_per_message", 4)
        s = _react_self()
        assert (await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}))["ok"] is True
        assert (await s.execute_react_tool(self.ctx, {"emoji": "tada"}))["ok"] is True
        assert s.react.await_count == 2

    @pytest.mark.asyncio
    async def test_duplicate_emoji_idempotent_no_slot(self, monkeypatch):
        # Same emoji twice: idempotent success, no second Slack call, no slot consumed.
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada"])
        monkeypatch.setattr(config, "reaction_max_per_message", 1)
        s = _react_self()
        assert (await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}))["ok"] is True
        out = await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"})
        assert out["ok"] is True and out.get("idempotent") is True
        assert s.react.await_count == 1  # cap=1 not consumed by the duplicate

    @pytest.mark.asyncio
    async def test_cap_refusal_at_n_plus_1(self, monkeypatch):
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada", "eyes"])
        monkeypatch.setattr(config, "reaction_max_per_message", 2)
        s = _react_self()
        assert (await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}))["ok"] is True
        assert (await s.execute_react_tool(self.ctx, {"emoji": "tada"}))["ok"] is True
        out = await s.execute_react_tool(self.ctx, {"emoji": "eyes"})
        assert out["ok"] is False and out["error"] == "reaction_cap"
        assert "2" in out["message"]
        assert s.react.await_count == 2

    @pytest.mark.asyncio
    async def test_failed_react_rolls_back_reservation(self, monkeypatch):
        # A failed Slack call must free its slot so a later distinct emoji can still land.
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada"])
        monkeypatch.setattr(config, "reaction_max_per_message", 1)
        s = _react_self()
        s.react = AsyncMock(side_effect=[False, True])
        assert (await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}))["ok"] is False
        # reservation rolled back → cap slot free again
        assert (await s.execute_react_tool(self.ctx, {"emoji": "tada"}))["ok"] is True

    @pytest.mark.asyncio
    async def test_concurrent_distinct_emoji_respect_cap(self, monkeypatch):
        # Siblings dispatched concurrently (as dispatch_all does) can't both pass a cap of 1.
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", "tada"])
        monkeypatch.setattr(config, "reaction_max_per_message", 1)
        s = _react_self()

        async def _slow_react(*a, **k):
            await asyncio.sleep(0)
            return True
        s.react = AsyncMock(side_effect=_slow_react)
        results = await asyncio.gather(
            s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}),
            s.execute_react_tool(self.ctx, {"emoji": "tada"}),
        )
        oks = [r["ok"] for r in results]
        assert oks.count(True) == 1 and oks.count(False) == 1
        assert next(r for r in results if not r["ok"])["error"] == "reaction_cap"

    @pytest.mark.asyncio
    async def test_concurrent_identical_emoji_first_fails(self, monkeypatch):
        # Two concurrent identical-emoji calls where the OWNER fails: the duplicate must
        # NOT report success (round-2 fix a).
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        monkeypatch.setattr(config, "reaction_max_per_message", 4)
        s = _react_self()
        started = asyncio.Event()

        async def _fail_react(*a, **k):
            started.set()
            await asyncio.sleep(0.01)
            return False
        s.react = AsyncMock(side_effect=_fail_react)
        results = await asyncio.gather(
            s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}),
            s.execute_react_tool(self.ctx, {"emoji": "thumbsup"}),
        )
        assert all(r["ok"] is False for r in results)

    @pytest.mark.asyncio
    async def test_recent_entries_pinned_stale_evicted(self, monkeypatch):
        # Round-3: eviction PINS entries touched within the recency window — both a fresh
        # PENDING reservation AND the active turn's COMMITTED slots (so a burst of 2000+
        # reactions on other messages can't resurrect a message's consumed slots). Stale
        # committed entries are the ones evicted.
        from collections import OrderedDict
        import time as _time
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        monkeypatch.setattr(config, "reaction_max_per_message", 4)
        s = _react_self()
        s.react = AsyncMock(return_value=True)

        now = _time.monotonic()
        guard = s._reaction_guard = OrderedDict()
        ts_map = s._reaction_guard_ts = {}
        stale = now - s._REACTION_GUARD_RECENCY_S - 10  # outside the recency window

        fresh_pending = asyncio.get_event_loop().create_future()
        guard[("C1", "fresh_pending")] = {"eyes": fresh_pending}
        ts_map[("C1", "fresh_pending")] = now
        guard[("C1", "recent_committed")] = {"thumbsup": True}
        ts_map[("C1", "recent_committed")] = now
        for i in range(2000):
            guard[("C1", f"c{i}")] = {"thumbsup": True}
            ts_map[("C1", f"c{i}")] = stale

        await s._reserve_and_react("C1", "brandnew", "thumbsup")

        assert ("C1", "fresh_pending") in guard       # fresh pending pinned
        assert ("C1", "recent_committed") in guard     # active-turn committed pinned (no resurrection)
        assert len(guard) <= 2000                       # stale committed evicted instead
        fresh_pending.set_result(False)

    @pytest.mark.asyncio
    async def test_stale_pending_future_is_evictable(self, monkeypatch):
        # Bounded expiry: a pending future untouched for the whole recency window is
        # abandoned and becomes evictable, so a never-resolving Future can't pin forever.
        from collections import OrderedDict
        import time as _time
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        monkeypatch.setattr(config, "reaction_max_per_message", 4)
        s = _react_self()
        s.react = AsyncMock(return_value=True)

        now = _time.monotonic()
        guard = s._reaction_guard = OrderedDict()
        ts_map = s._reaction_guard_ts = {}
        stale = now - s._REACTION_GUARD_RECENCY_S - 10

        abandoned = asyncio.get_event_loop().create_future()
        guard[("C1", "abandoned")] = {"eyes": abandoned}
        ts_map[("C1", "abandoned")] = stale
        for i in range(2000):
            guard[("C1", f"c{i}")] = {"thumbsup": True}
            ts_map[("C1", f"c{i}")] = now  # fresh committed → pinned

        await s._reserve_and_react("C1", "brandnew", "thumbsup")

        assert ("C1", "abandoned") not in guard  # abandoned stale pending evicted
        abandoned.set_result(False)

    @pytest.mark.asyncio
    async def test_rollback_is_identity_conditional(self, monkeypatch):
        # F3: a failed reservation's finally must NOT delete a REPLACEMENT entry that a
        # concurrent recreate installed under the same key (different dict identity).
        from collections import OrderedDict
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        monkeypatch.setattr(config, "reaction_max_per_message", 4)
        s = _react_self()
        guard = s._reaction_guard = OrderedDict()

        async def _fail_and_swap(*a, **k):
            # Mid-flight, a concurrent recreate installs a DIFFERENT dict for the key.
            guard[("C1", "k")] = {"tada": True}
            return False
        s.react = AsyncMock(side_effect=_fail_and_swap)

        out = await s._reserve_and_react("C1", "k", "thumbsup")
        assert out["ok"] is False
        # The owner's finally left the replacement entry intact.
        assert guard.get(("C1", "k")) == {"tada": True}

    @pytest.mark.asyncio
    async def test_gating(self, monkeypatch):
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", False)
        s = _react_self()
        out = await s.execute_react_tool(self.ctx, {"emoji": "thumbsup"})
        assert out["ok"] is False and out["error"] == "disabled"

    def test_schema_enum_is_allowlist(self, monkeypatch):
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup", ":eyes:"])
        s = _react_self()
        schema = s.get_react_tool_schema()
        assert schema["name"] == "react_to_message"
        assert schema["parameters"]["properties"]["emoji"]["enum"] == ["thumbsup", "eyes"]

    @pytest.mark.asyncio
    async def test_gate_react_consumes_a_guard_slot(self, monkeypatch):
        # F6 addendum: the participation gate reacts via _reserve_and_react, so a later
        # main-model turn on the same message honestly sees the slot consumed.
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["eyes", "tada"])
        monkeypatch.setattr(config, "reaction_max_per_message", 1)
        s = _react_self()
        gate = await s._reserve_and_react("C1", "123.4", "eyes")
        assert gate["ok"] is True
        out = await s.execute_react_tool(
            ToolContext(channel_id="C1", trigger_ts="123.4"), {"emoji": "tada"})
        assert out["ok"] is False and out["error"] == "reaction_cap"


def test_an_explicit_reaction_request_can_no_longer_die_at_the_gate():
    """RE-BASELINED: the failure mode this guarded is now structurally impossible.

    F6 addendum: "add some reactions to that" used to be answered by the gate's own react verdict,
    which placed exactly ONE emoji and ended the turn — so the request was half-served and the main
    model never ran. The prompt clause asserted here routed it to `respond` instead.

    The gate has no react verdict and no emoji: it returns one bit, and every reaction in the room
    is placed by the responder through react_to_message (which the cap test above exercises). There
    is no clause to assert, so this asserts the absence of the mechanism — a react action back in
    the gate's vocabulary is the regression."""
    from message_processor.prompts import WAKE_CLASSIFIER_SYSTEM_PROMPT
    for retired in ('choose "respond"', "react_and_respond", '"react"'):
        assert retired not in WAKE_CLASSIFIER_SYSTEM_PROMPT, retired
    # The gate's only output is a bool, so it cannot name an emoji even if it wanted to.
    from message_processor.participation import WakeDecision
    assert list(WakeDecision.__dataclass_fields__) == ["wake"]


# --------------------------------------------------------------------------- processor glue

def _slack_tool_mock(history=None):
    """A stand-in SlackBot for _build_tool_registry.

    Every schema-returning method must hand back a REAL dict. A bare MagicMock is callable,
    and register() reads a callable schema as a per-request factory (F34's image tools shape
    themselves to the user's image model), so a MagicMock schema is a registration error —
    which would fail these tests for a reason that has nothing to do with what they assert.
    """
    s = MagicMock()
    s.get_history_tools_for_openai.return_value = history or []
    s.get_react_tool_schema.return_value = {
        "type": "function", "name": "react_to_message", "parameters": {}}
    s.get_search_tool_schema.return_value = {
        "type": "function", "name": "search_slack", "parameters": {}}
    s.get_post_to_thread_tool_schema.return_value = {
        "type": "function", "name": "post_to_thread", "parameters": {}}
    s.get_edit_own_message_tool_schema.return_value = {
        "type": "function", "name": "edit_own_message", "parameters": {}}
    # T5: the toolbelt round's two new client-side schemas.
    s.get_delete_own_message_tool_schema.return_value = {
        "type": "function", "name": "delete_own_message", "parameters": {}}
    s.get_remove_reaction_tool_schema.return_value = {
        "type": "function", "name": "remove_reaction", "parameters": {}}
    s.get_pin_message_tool_schema.return_value = {
        "type": "function", "name": "pin_message", "parameters": {}}
    s.get_no_reply_tool_schema.return_value = {
        "type": "function", "name": "no_response_needed", "parameters": {}}
    s.get_emoji_search_tool_schema.return_value = {
        "type": "function", "name": "search_workspace_emoji", "parameters": {}}
    s.get_lookup_channel_tool_schema.return_value = {
        "type": "function", "name": "lookup_channel", "parameters": {}}
    s.get_resolve_channel_name_tool_schema.return_value = {
        "type": "function", "name": "resolve_channel_name", "parameters": {}}
    return s


class TestProcessorGlue:
    def test_reaction_only_detection(self):
        is_ro = TextHandlerMixin._is_reaction_only
        assert is_ro("", [{"name": "react_to_message", "ok": True}]) is True
        assert is_ro("  \n", [{"name": "react_to_message", "ok": True}]) is True
        assert is_ro("text", [{"name": "react_to_message", "ok": True}]) is False
        assert is_ro("", [{"name": "react_to_message", "ok": False}]) is False
        assert is_ro("", [{"name": "fetch_thread_messages", "ok": True}]) is False
        assert is_ro("", []) is False
        assert is_ro("", None) is False

    def test_build_tools_array_appends_registry_schemas(self):
        h = MagicMock()
        h.log_debug = MagicMock()
        h.mcp_manager.has_mcp_servers.return_value = False
        reg = _registry_with(name="fetch_channel_history")
        tools = TextHandlerMixin._build_tools_array(
            h, {"enable_web_search": True, "enable_mcp": False}, "gpt-5.5", registry=reg)
        types = [(t.get("type"), t.get("name")) for t in tools]
        assert ("function", "fetch_channel_history") in types
        assert ("web_search", None) in types

    def test_build_tools_array_without_registry_unchanged(self):
        h = MagicMock()
        h.log_debug = MagicMock()
        h.mcp_manager.has_mcp_servers.return_value = False
        # F32: code_interpreter off — this test asserts the registry-less array shape,
        # not the sandbox tool (which has its own coverage in test_artifacts.py).
        tools = TextHandlerMixin._build_tools_array(
            h, {"enable_web_search": True, "enable_mcp": False,
                "enable_code_interpreter": False}, "gpt-5.5")
        assert tools == [{"type": "web_search"}]

    def test_registry_builder_registers_history_react_and_search(self, monkeypatch):
        from slack_client.base import SlackBot
        monkeypatch.setattr(config, "enable_history_tools", True)
        monkeypatch.setattr(config, "enable_reactions", True)
        monkeypatch.setattr(config, "enable_react_tool", True)
        monkeypatch.setattr(config, "reaction_emojis", ["thumbsup"])
        monkeypatch.setattr(config, "enable_search_tool", True)
        monkeypatch.setattr(config, "enable_channel_memory", True)
        monkeypatch.setattr(config, "enable_post_to_thread_tool", True)
        s = _slack_tool_mock(history=[
            {"type": "function", "name": "fetch_channel_history", "parameters": {}},
            {"type": "function", "name": "fetch_thread_messages", "parameters": {}},
        ])
        monkeypatch.setattr(config, "enable_read_document_tool", True)
        monkeypatch.setattr(config, "enable_people_tools", True)
        monkeypatch.setattr(config, "enable_deep_research", True)
        registry = SlackBot._build_tool_registry(s)
        names = {t["name"] for t in registry.schemas()}
        # Every gated-on tool is exposed. (Not an exact-set assertion: an always-on tool the
        # builder gains later — F34's generate_image was the first — is not a bug in the
        # wiring this test is about. The gates below are what it actually verifies.)
        assert {"fetch_channel_history", "fetch_thread_messages",
                "react_to_message", "post_to_thread",
                "remember_fact", "update_fact", "forget_fact",
                "read_document", "lookup_user", "list_channel_members",
                "start_background_job"} <= names
        # …and the per-request gates still hide what this request doesn't qualify for:
        # no_response_needed needs an unprompted turn (F2) and search_slack needs the event's
        # action_token (BF1).
        # create_image_asset is NOT in this list: W3 starts every turn on an `auto` container,
        # so gating it on an addressable id would have retired it from ordinary conversation.
        # edit_image left this list [OWNER 2026-09-16, ruling 16]: it used to need a non-empty
        # image catalog, but the tools array is built once before any search runs, so a tool
        # hidden at turn start could not come back when search_stored_knowledge found an id.
        assert names.isdisjoint({"no_response_needed", "search_slack"})
        assert {"create_image_asset", "edit_image", "view_image"} <= names
        # BF1: search_slack reappears the moment the request carries an action_token.
        with_token = {t["name"] for t in registry.schemas({"_slack_search_available": True})}
        assert "search_slack" in with_token

    def test_registry_builder_search_gated_off(self, monkeypatch):
        from slack_client.base import SlackBot
        monkeypatch.setattr(config, "enable_history_tools", False)
        monkeypatch.setattr(config, "enable_reactions", False)
        monkeypatch.setattr(config, "enable_search_tool", False)
        s = _slack_tool_mock()
        registry = SlackBot._build_tool_registry(s)
        assert "search_slack" not in {t["name"] for t in registry.schemas()}

    @pytest.mark.asyncio
    async def test_registry_history_executor_routes_by_name(self, monkeypatch):
        from slack_client.base import SlackBot
        monkeypatch.setattr(config, "enable_reactions", False)
        s = _slack_tool_mock(history=[
            {"type": "function", "name": "fetch_channel_history", "parameters": {}},
            {"type": "function", "name": "fetch_thread_messages", "parameters": {}},
        ])
        s.dispatch_history_tool_call = AsyncMock(return_value={"ok": True})
        registry = SlackBot._build_tool_registry(s)
        ctx = ToolContext()
        await registry.dispatch(ctx, "fetch_thread_messages", '{"channel_id": "C1"}')
        # ctx rides along so omitted channel_id/thread_ts default to the current conversation
        s.dispatch_history_tool_call.assert_awaited_once_with(
            "fetch_thread_messages", {"channel_id": "C1"}, ctx)


class TestSegmentJoin:
    """The seam rule shared by the tool loop (returned aggregate) and the handler (Slack buffer):
    a paragraph break between round-segments, but only where the model didn't already leave one."""

    def test_jams_get_a_paragraph_break(self):
        from message_processor.message_markers import segment_separator, join_segments
        assert segment_separator("under Super Heavy.", "Fixed.") == "\n\n"
        assert join_segments(["under Super Heavy.", "Fixed."]) == "under Super Heavy.\n\nFixed."

    def test_existing_whitespace_is_not_doubled(self):
        from message_processor.message_markers import segment_separator
        assert segment_separator("done.\n", "next") == ""          # prior segment ends in space
        assert segment_separator("done.", "\nnext") == ""          # next begins with space
        assert segment_separator("done. ", "next") == ""

    def test_empty_segments_contribute_nothing(self):
        from message_processor.message_markers import segment_separator, join_segments
        assert segment_separator("", "x") == "" and segment_separator("x", "") == ""
        assert join_segments(["only"]) == "only"
        assert join_segments(["a", "", "b"]) == "a\n\nb"           # the empty middle round vanishes
        assert join_segments([]) == ""


class TestCommittedTextReplay:
    """A streaming round's pre-tool preamble has ALREADY streamed to Slack — text is only
    suppressed once a function_call appears. Without replaying it into the next round's input
    the model has no record of having spoken, says the same thing again, and the repeat lands
    in the SAME streamed message: "Making that now. Making that now."
    """

    @staticmethod
    def _streaming(rounds, seen):
        """Scripted streaming rounds: one (text, sink) per round; `seen` collects the input
        each round was handed, which is what the replay is asserted against."""
        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            seen.append(list(messages))
            text, sink = rounds[min(state["n"], len(rounds) - 1)]
            state["n"] += 1
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(sink)
            return text

        return fake_streaming

    async def _run_streaming(self, monkeypatch, rounds, seen):
        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            self._streaming(rounds, seen))
        return await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            tool_callback=lambda t, s: None)

    @pytest.mark.asyncio
    async def test_preamble_replays_ahead_of_the_rounds_own_items(self, monkeypatch):
        """And it lands BEFORE them: a reasoning item and the function_call it belongs to must
        stay adjacent, which the Responses API requires for stateless replay."""
        seen = []
        reasoning = {"type": "reasoning", "item": {"type": "reasoning", "id": "rs_1"}}
        rounds = [("Making that now.", [reasoning, _call()]), ("Done.", [])]
        await self._run_streaming(monkeypatch, rounds, seen)

        second = seen[1]
        assert second[0] == {"role": "assistant", "content": "Making that now."}
        assert [i.get("type") for i in second[1:]] == [
            "reasoning", "function_call", "function_call_output"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("preamble", ["", "   \n  "])
    async def test_a_silent_round_injects_no_assistant_turn(self, monkeypatch, preamble):
        """Nothing reached Slack, so there is nothing to remember having said."""
        seen = []
        await self._run_streaming(monkeypatch, [(preamble, [_call()]), ("Done.", [])], seen)
        assert not any(i.get("role") == "assistant" for i in seen[1])

    @pytest.mark.asyncio
    async def test_the_non_streaming_loop_deliberately_does_not_replay(self, monkeypatch):
        """Its intermediate text is DISCARDED rather than shown, so the model repeating it in
        the final round is exactly right — that repeat is the only copy the user ever sees.
        Replaying here would teach the model it had already spoken when it hadn't."""
        fake = _FakeRounds([("Making that now.", [_call()]), ("Making that now. Done.", [])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)

        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with(),
            tool_context=ToolContext())
        assert out["text"] == "Making that now. Done."
        assert not any(i.get("role") == "assistant"
                       for i in fake.invocations[1]["messages"])


# ------------------------------------------------------- W3: container adoption + pinning

class _ContainerRounds:
    """A scripted round runner that RECORDS the tools array each round was sent, and can drop a
    container id into the artifacts sink the way a real `code_interpreter_call` does."""

    def __init__(self, rounds, observed=None):
        self.rounds = rounds                 # [(text, [calls])]
        self.tools_seen = []
        self.observed = observed or {}       # round index -> container id the model ran in

    async def __call__(self, client, messages, tools, return_metadata=True,
                       function_call_sink=None, tool_choice=None, artifacts_sink=None,
                       **params):
        index = len(self.tools_seen)
        self.tools_seen.append(copy.deepcopy(tools))
        cid = self.observed.get(index)
        if cid and artifacts_sink is not None:
            artifacts_sink.append({"container_id": cid})
        text, calls = self.rounds[min(index, len(self.rounds) - 1)]
        if tool_choice != "none" and function_call_sink is not None:
            function_call_sink.extend(calls)
        return {"text": text, "tools_used": []}


def _auto_tools():
    return [{"type": "function", "name": "echo", "parameters": {}},
            {"type": "code_interpreter", "container": {"type": "auto"}}]


def _ci_container(tools):
    return next(t["container"] for t in tools if t["type"] == "code_interpreter")


def _holder_ctx(manager=None, thread_key="C1:1.1", container_id=None):
    from message_processor.tool_registry import SandboxHolder
    return ToolContext(sandbox=SandboxHolder(
        container_id=container_id, manager=manager, thread_key=thread_key))


@pytest.mark.asyncio
class TestContainerAdoptionAtRoundBoundaries:
    """W3. A turn starts on `{"type": "auto"}` — no blocking `containers.create` on the critical
    path — so the first request asks for a sandbox without knowing which one it will get. The id
    arrives mid-round, and from then on the declaration MUST name it: left on `auto`, the next
    request provisions a second container and round 1's chart is somewhere round 2 cannot reach.
    """

    async def _run(self, monkeypatch, rounds, observed, ctx):
        fake = _ContainerRounds(rounds, observed)
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        artifacts: list = []
        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, artifacts_sink=artifacts)
        return fake, artifacts

    async def test_the_observed_container_is_adopted_and_pinned(self, monkeypatch):
        manager = MagicMock(adopt=AsyncMock(return_value="cntr_ran"))
        ctx = _holder_ctx(manager)

        fake, _ = await self._run(
            monkeypatch, [("", [_call()]), ("done", [])], {0: "cntr_ran"}, ctx)

        assert _ci_container(fake.tools_seen[0]) == {"type": "auto"}   # round 1 asked for auto
        assert _ci_container(fake.tools_seen[1]) == "cntr_ran"         # round 2 names it
        manager.adopt.assert_awaited_once_with("C1:1.1", "cntr_ran")
        assert ctx.sandbox.container_id == "cntr_ran"

    async def test_one_turn_never_wanders_into_a_second_sandbox(self, monkeypatch):
        """Three rounds, and the id is adopted once — every round after the first names it."""
        manager = MagicMock(adopt=AsyncMock(return_value="cntr_ran"))
        ctx = _holder_ctx(manager)

        fake, _ = await self._run(
            monkeypatch,
            [("", [_call()]), ("", [_call()]), ("done", [])],
            {0: "cntr_ran"}, ctx)

        assert [_ci_container(t) for t in fake.tools_seen] == [
            {"type": "auto"}, "cntr_ran", "cntr_ran"]
        assert manager.adopt.await_count == 1

    async def test_a_turn_that_runs_no_code_adopts_nothing(self, monkeypatch):
        """Declaring `auto` provisions a container server-side even when the model never runs
        code, but no `code_interpreter_call` means no id ever reaches the sink — so there is
        nothing to adopt and the orphan just ages out."""
        manager = MagicMock(adopt=AsyncMock())
        ctx = _holder_ctx(manager)

        fake, _ = await self._run(monkeypatch, [("", [_call()]), ("done", [])], {}, ctx)

        manager.adopt.assert_not_awaited()
        assert all(_ci_container(t) == {"type": "auto"} for t in fake.tools_seen)

    async def test_a_recovery_sandbox_is_pinned_but_never_adopted(self, monkeypatch):
        """The id after a container-recovery retry names a sandbox the API minted for one call,
        so it must never become the thread's binding. It IS still where the model is, though, so
        the rest of the turn stays in it — one turn, one sandbox, even an unwanted one."""
        from openai_client.container_errors import mark_adoption_blocked

        manager = MagicMock(adopt=AsyncMock())
        ctx = _holder_ctx(manager)
        fake = _ContainerRounds([("", [_call()]), ("done", [])], {0: "cntr_ephemeral"})
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        artifacts: list = []
        mark_adoption_blocked(artifacts)

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, artifacts_sink=artifacts)

        manager.adopt.assert_not_awaited()                      # nothing written down
        assert _ci_container(fake.tools_seen[1]) == "cntr_ephemeral"   # …but still named

    async def test_a_bridge_tools_container_is_pinned_without_being_re_adopted(self,
                                                                              monkeypatch):
        """mount_file / create_image_asset mint their own container mid-round and write it to
        the SHARED holder. The loop's job is then only to name it — the bridge already bound it,
        and re-adopting would be a second CAS for the same id."""
        manager = MagicMock(adopt=AsyncMock())
        ctx = _holder_ctx(manager)

        async def _mounts(tool_ctx, args):
            tool_ctx.sandbox.container_id = "cntr_bridge"     # what ensure_sandbox() does
            return {"ok": True}

        fake = _ContainerRounds([("", [_call("mount_file")]), ("done", [])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(),
            registry=_registry_with(name="mount_file", executor=_mounts),
            tool_context=ctx, artifacts_sink=[])

        assert _ci_container(fake.tools_seen[1]) == "cntr_bridge"
        manager.adopt.assert_not_awaited()

    async def test_an_already_bound_thread_is_untouched(self, monkeypatch):
        """A thread with a live container never went near `auto`; there is nothing to adopt and
        the array it was given already names the right sandbox."""
        manager = MagicMock(adopt=AsyncMock())
        ctx = _holder_ctx(manager, container_id="cntr_bound")
        fake = _ContainerRounds([("", [_call()]), ("done", [])], {0: "cntr_bound"})
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[],
            tools=[{"type": "function", "name": "echo", "parameters": {}},
                   {"type": "code_interpreter", "container": "cntr_bound"}],
            registry=_registry_with(), tool_context=ctx, artifacts_sink=[])

        manager.adopt.assert_not_awaited()
        assert [_ci_container(t) for t in fake.tools_seen] == ["cntr_bound", "cntr_bound"]

    async def test_a_context_without_a_holder_behaves_exactly_as_before(self, monkeypatch):
        """Background jobs and hand-built contexts carry no holder — they resolved an explicit
        container up front and the loop must not touch their array."""
        fake, _ = await self._run(
            monkeypatch, [("", [_call()]), ("done", [])], {0: "cntr_x"}, ToolContext())

        assert all(_ci_container(t) == {"type": "auto"} for t in fake.tools_seen)

    async def test_a_single_round_turn_is_bound_before_the_loop_returns(self, monkeypatch):
        """The check sits on the RESPONSE side, so a turn that runs code and answers in one
        round is bound too. The handler's end-of-turn checkpoint still matters — it covers the
        paths that never build a tool loop at all — but it is no longer the only thing standing
        between a one-round chart and an unbound container."""
        manager = MagicMock(adopt=AsyncMock(return_value="cntr_ran"))
        ctx = _holder_ctx(manager)
        fake = _ContainerRounds([("done", [])], {0: "cntr_ran"})
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, artifacts_sink=[])

        manager.adopt.assert_awaited_once_with("C1:1.1", "cntr_ran")

    async def test_a_broken_manager_never_fails_the_round(self, monkeypatch):
        manager = MagicMock(adopt=AsyncMock(side_effect=RuntimeError("db down")))
        ctx = _holder_ctx(manager)

        fake, _ = await self._run(
            monkeypatch, [("", [_call()]), ("done", [])], {0: "cntr_ran"}, ctx)

        assert len(fake.tools_seen) == 2, "the turn still answered"


@pytest.mark.asyncio
class TestWedgedContainerIsNotAdopted:
    """A container whose kernel died still answers `running` and still fails every exec, so
    nothing the adoption path asks the API would rule it out — only the turn's wedge marker
    does. Left unfiltered, the loop would pin the corpse and every remaining round would fail
    in seconds, which is the prod build failure."""

    async def test_a_marked_id_is_neither_adopted_nor_pinned(self, monkeypatch):
        from openai_client.container_errors import mark_container_wedged

        manager = MagicMock(adopt=AsyncMock())
        ctx = _holder_ctx(manager)
        fake = _ContainerRounds([("", [_call()]), ("done", [])], {0: "cntr_wedged"})
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        artifacts: list = []
        mark_container_wedged(artifacts, ["cntr_wedged"])

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, artifacts_sink=artifacts)

        manager.adopt.assert_not_awaited()
        assert _ci_container(fake.tools_seen[1]) == {"type": "auto"}
        assert ctx.sandbox.container_id is None

    async def test_a_holder_pointing_at_a_marked_id_comes_back_on_auto(self, monkeypatch):
        from openai_client.container_errors import auto_container, mark_container_wedged

        ctx = _holder_ctx(MagicMock(adopt=AsyncMock()), container_id="cntr_wedged")
        fake = _ContainerRounds([("", [_call()]), ("done", [])])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        artifacts: list = []
        mark_container_wedged(artifacts, ["cntr_wedged"])

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_explicit_tools("cntr_wedged"),
            registry=_registry_with(), tool_context=ctx, artifacts_sink=artifacts)

        assert _ci_container(fake.tools_seen[1]) == auto_container()
        assert ctx.sandbox.container_id is None

    async def test_a_healthy_observed_id_is_still_selected(self, monkeypatch):
        """The marker rules out one sandbox, not the feature: a turn that moved into a live
        replacement must still name and bind it."""
        from openai_client.container_errors import mark_container_wedged

        manager = MagicMock(adopt=AsyncMock(return_value="cntr_b"))
        ctx = _holder_ctx(manager)
        fake = _ContainerRounds([("", [_call()]), ("done", [])],
                                {0: "cntr_a"})
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        artifacts: list = [{"container_id": "cntr_b"}]
        mark_container_wedged(artifacts, ["cntr_a"])

        await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, artifacts_sink=artifacts)

        assert _ci_container(fake.tools_seen[1]) == "cntr_b"
        manager.adopt.assert_awaited_once_with("C1:1.1", "cntr_b")


@pytest.mark.asyncio
class TestStreamingLoopAdoptsToo:
    """Same checkpoint, same place, on the path real chat turns actually take."""

    async def test_the_streaming_loop_pins_the_adopted_id(self, monkeypatch):
        manager = MagicMock(adopt=AsyncMock(return_value="cntr_ran"))
        ctx = _holder_ctx(manager)
        tools_seen = []

        async def fake_stream(client, messages, tools, stream_callback, tool_callback=None,
                              function_call_sink=None, tool_choice=None, artifacts_sink=None,
                              **params):
            index = len(tools_seen)
            tools_seen.append(copy.deepcopy(tools))
            if index == 0:
                artifacts_sink.append({"container_id": "cntr_ran"})
                function_call_sink.append(_call())
                return ""
            return "done"

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_stream)

        await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=_auto_tools(), registry=_registry_with(),
            tool_context=ctx, stream_callback=lambda c: None, artifacts_sink=[])

        assert _ci_container(tools_seen[0]) == {"type": "auto"}
        assert _ci_container(tools_seen[1]) == "cntr_ran"
        manager.adopt.assert_awaited_once_with("C1:1.1", "cntr_ran")


# ------------------------------------------------- W3 round 2: recovery, and mixed rounds

def _gone(container_id):
    exc = Exception(f"Container with id '{container_id}' not found.")
    exc.status_code = 404
    return exc


class _RecoveringRounds:
    """Drives the REAL `_create_with_container_recovery` for each round.

    Only the response PARSING is faked. The first wire request names the thread's explicit
    container and 404s exactly the way a dead sandbox does, so the demote, the
    `container_gone_sink` entry and the adoption veto are all produced by production code rather
    than asserted into existence by the test.
    """

    def __init__(self, dead_id, recovery_id, rounds, dies_on=0, streaming=False):
        self.dead_id = dead_id
        self.recovery_id = recovery_id
        self.rounds = rounds            # [(text, [calls])]
        self.dies_on = dies_on          # the round the container idle-expires on
        self.streaming = streaming
        self.tools_seen = []            # what the LOOP handed the API layer, per round
        self.sent = []                  # what actually went on the wire, per request

    async def __call__(self, client, messages, tools, artifacts_sink=None,
                       container_gone_sink=None, function_call_sink=None,
                       tool_choice=None, **params):
        index = len(self.tools_seen)
        self.tools_seen.append(copy.deepcopy(tools))

        async def _safe(_create, operation_type=None, **request_params):
            declared = _ci_container(request_params["tools"])
            self.sent.append(declared)
            if declared == self.dead_id and index >= self.dies_on:
                raise _gone(self.dead_id)
            return MagicMock(output=[], usage=None)

        transport = MagicMock()
        transport._safe_api_call = AsyncMock(side_effect=_safe)
        await responses_api._create_with_container_recovery(
            transport, {"tools": tools, "model": "m"}, "text_normal",
            container_gone_sink=container_gone_sink, artifacts_sink=artifacts_sink)

        # The model ran code in whichever sandbox the SUCCESSFUL request used. An `auto`
        # declaration means the API minted one and reported its real id back.
        served = self.sent[-1]
        if artifacts_sink is not None:
            artifacts_sink.append({"container_id": self.recovery_id
                                   if not isinstance(served, str) else served})

        text, calls = self.rounds[min(index, len(self.rounds) - 1)]
        if tool_choice != "none" and function_call_sink is not None:
            function_call_sink.extend(calls)
        return text if self.streaming else {"text": text, "tools_used": []}


def _explicit_tools(container_id):
    return [{"type": "function", "name": "echo", "parameters": {}},
            {"type": "code_interpreter", "container": container_id}]


@pytest.mark.asyncio
class TestRecoveryDoesNotReForkEveryRound:
    """A container confirmed alive at turn start can idle-expire between rounds. The recovery
    demotes only its OWN retry, so without W3 evicting the corpse the loop keeps naming the dead
    id: every remaining round 404s and mints yet another throwaway sandbox."""

    async def _drive(self, monkeypatch, streaming, dies_on=0):
        """`dies_on=1` is the case that also proves the OBSERVATION filter: round 1 succeeds in
        the explicit container, so its id is in the artifacts sink when the container dies on
        round 2 — and the first id in that sink is now a corpse."""
        manager = MagicMock(adopt=AsyncMock())
        gone_sink: list = []
        ctx = _holder_ctx(manager, container_id="cntr_dead")
        ctx.container_gone_sink = gone_sink
        artifacts: list = []
        rounds = [("", [_call()])] * (dies_on + 1) + [("done", [])]
        fake = _RecoveringRounds("cntr_dead", "cntr_recovery", rounds,
                                 dies_on=dies_on, streaming=streaming)

        if streaming:
            monkeypatch.setattr(tool_loop.responses_api,
                                "create_streaming_response_with_tools", fake)
            await tool_loop.create_streaming_response_with_tool_loop(
                _Client(), messages=[], tools=_explicit_tools("cntr_dead"),
                registry=_registry_with(), tool_context=ctx,
                stream_callback=lambda c: None,
                artifacts_sink=artifacts, container_gone_sink=gone_sink)
        else:
            monkeypatch.setattr(tool_loop.responses_api,
                                "create_text_response_with_tools", fake)
            await tool_loop.create_text_response_with_tool_loop(
                _Client(), messages=[], tools=_explicit_tools("cntr_dead"),
                registry=_registry_with(), tool_context=ctx,
                artifacts_sink=artifacts, container_gone_sink=gone_sink)
        return fake, manager, gone_sink, artifacts, ctx

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("dies_on", [0, 1])
    async def test_the_turn_moves_into_the_recovery_sandbox_and_stays(self, monkeypatch,
                                                                      streaming, dies_on):
        fake, manager, gone_sink, artifacts, ctx = await self._drive(
            monkeypatch, streaming, dies_on)

        from openai_client.container_errors import adoption_blocked, auto_container
        assert gone_sink == ["cntr_dead"], "the real recovery ran"
        assert adoption_blocked(artifacts) is True

        # The death round sends the dead id, then the demoted retry; everything after it names
        # the recovery sandbox.
        assert fake.sent[dies_on:] == ["cntr_dead", auto_container(), "cntr_recovery"]
        assert _ci_container(fake.tools_seen[-1]) == "cntr_recovery"

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("dies_on", [0, 1])
    async def test_the_dead_id_is_never_sent_again(self, monkeypatch, streaming, dies_on):
        """The defect this guards: the round after the death re-sends the corpse, 404s, and
        recovery mints a SECOND ephemeral sandbox — repeatable for every round the turn has
        left. With `dies_on=1` the corpse is also the FIRST id in the artifacts sink, so this
        covers the observation filter too."""
        from openai_client.container_errors import auto_container

        fake, _, _, _, _ = await self._drive(monkeypatch, streaming, dies_on)

        assert fake.sent.count("cntr_dead") == dies_on + 1, "never named after it died"
        assert fake.sent.count(auto_container()) == 1, "only ONE recovery sandbox this turn"

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("dies_on", [0, 1])
    async def test_the_recovery_sandbox_is_never_written_down(self, monkeypatch, streaming,
                                                              dies_on):
        fake, manager, _, _, ctx = await self._drive(monkeypatch, streaming, dies_on)

        manager.adopt.assert_not_awaited()
        assert ctx.sandbox.container_id == "cntr_recovery"   # pinned for the turn only


@pytest.mark.asyncio
class TestMixedHostedAndBridgeRound:
    """One response can carry BOTH a hosted `code_interpreter_call` and a local bridge call. The
    observation is in the sink the moment the response is parsed, but the local calls dispatch
    first — so unless the hosted container is adopted BEFORE dispatch, `mount_file` finds an
    empty holder, mints a rival sandbox, and the hosted call's files are stranded outside the
    container the thread ends up bound to."""

    async def _drive(self, monkeypatch, streaming):
        seen = {}

        async def _bridge_create(thread_key, holder):
            holder.container_id = "cntr_rival"
            return "cntr_rival"

        manager = MagicMock(adopt=AsyncMock(return_value="cntr_hosted"),
                            bridge_container=AsyncMock(side_effect=_bridge_create))
        ctx = _holder_ctx(manager)
        ctx.container_gone_sink = []

        async def _mount(tool_ctx, args):
            seen["mounted_into"] = await tool_ctx.ensure_sandbox()
            return {"ok": True}

        registry = _registry_with(name="mount_file", executor=_mount)
        fake = _ContainerRounds([("", [_call("mount_file")]), ("done", [])],
                                {0: "cntr_hosted"})

        if streaming:
            async def _stream(client, messages, tools, stream_callback, tool_callback=None,
                              function_call_sink=None, tool_choice=None, artifacts_sink=None,
                              **params):
                # Same scripted rounds, adapted to the streaming contract (text, not a dict).
                result = await fake(client, messages, tools,
                                    function_call_sink=function_call_sink,
                                    tool_choice=tool_choice, artifacts_sink=artifacts_sink)
                return result["text"]

            monkeypatch.setattr(tool_loop.responses_api,
                                "create_streaming_response_with_tools", _stream)
            await tool_loop.create_streaming_response_with_tool_loop(
                _Client(), messages=[], tools=_auto_tools(), registry=registry,
                tool_context=ctx, stream_callback=lambda c: None, artifacts_sink=[])
        else:
            monkeypatch.setattr(tool_loop.responses_api,
                                "create_text_response_with_tools", fake)
            await tool_loop.create_text_response_with_tool_loop(
                _Client(), messages=[], tools=_auto_tools(), registry=registry,
                tool_context=ctx, artifacts_sink=[])
        return fake, manager, ctx, seen

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_the_bridge_joins_the_hosted_container(self, monkeypatch, streaming):
        fake, manager, ctx, seen = await self._drive(monkeypatch, streaming)

        assert seen["mounted_into"] == "cntr_hosted"
        manager.bridge_container.assert_not_awaited()      # no rival sandbox was minted

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_the_hosted_container_is_what_gets_bound(self, monkeypatch, streaming):
        fake, manager, ctx, seen = await self._drive(monkeypatch, streaming)

        manager.adopt.assert_awaited_once_with("C1:1.1", "cntr_hosted")
        assert ctx.sandbox.container_id == "cntr_hosted"
        assert _ci_container(fake.tools_seen[1]) == "cntr_hosted"


# ------------------------------------------- per-round productive fan-out cap + empty-final rescue

@pytest.mark.asyncio
class TestPerRoundFanOutCap:
    """Prod, 2026-09-08: one response carried 20 parallel `search_slack` calls. All 20 dispatched,
    together burning ~1000 Slack API calls in twenty seconds, the turn cap tripped on round ONE,
    and the forced final had nothing left to work with. The free-tool path has had a per-round
    burst cap all along; the productive path never did."""

    async def test_one_round_cannot_spend_the_whole_turn_budget(self, monkeypatch):
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        state = {"n": 0, "last_input": []}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            state["last_input"] = list(messages)
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.extend(_call("search_slack", f"c{i}") for i in range(20))
                return ""
            return "stopped"

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack", _spy),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=9, max_tool_calls=20)

        assert out["text"] == "stopped"
        # Three ran, seventeen never touched Slack at all.
        assert len(executed) == 3, f"{len(executed)} calls dispatched against a round cap of 3"
        replayed = state["last_input"]
        made = [m for m in replayed if m.get("type") == "function_call"]
        answered = [m for m in replayed if m.get("type") == "function_call_output"]
        assert len(made) == 20
        assert {m["call_id"] for m in made} == {m["call_id"] for m in answered}
        # Refused for FAN-OUT, not for budget: the turn still has 17 calls left, and telling the
        # model its budget was spent would be a lie that makes it give up.
        refused = [m for m in answered if "too_many_calls_this_round" in str(m.get("output"))]
        assert len(refused) == 17
        assert not [m for m in answered if "over_budget" in str(m.get("output"))]

    async def test_the_non_streaming_twin_holds_the_same_line(self, monkeypatch):
        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 20)
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        fake = _FakeRounds([
            ("", [_call("search_slack", f"c{i}") for i in range(20)]),
            ("stopped", []),
        ])
        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack", _spy),
            tool_context=ToolContext())

        assert out["text"] == "stopped"
        assert len(executed) == 3
        replayed = fake.invocations[-1]["messages"]
        answered = [m for m in replayed if m.get("type") == "function_call_output"]
        assert len([m for m in answered
                    if "too_many_calls_this_round" in str(m.get("output"))]) == 17

    async def test_the_turn_budget_still_binds_past_the_round_cap(self, monkeypatch):
        """A round cap that let the model re-issue the same shotgun forever would be a worse bug
        than the one it fixes. `_charge` bills only what RAN, so the suppressed calls cost
        nothing — but each round that runs its allowed N is charged N calls AND a round, so both
        budgets still march to the cap and the loop terminates."""
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        state = {"n": 0}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            assert state["n"] <= 10, "the loop never reached its forced final round"
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(
                    _call("search_slack", f"c{state['n']}_{i}") for i in range(20))
            return "stopped" if tool_choice == "none" else ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack", _spy),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=9, max_tool_calls=9)

        assert out["text"] == "stopped"
        # Three rounds of three, then the turn cap forces the final answer.
        assert len(executed) == 9
        # Past the turn remainder the refusal changes back to over_budget: that IS true now.
        assert state["n"] == 4


@pytest.mark.asyncio
class TestEmptyCapForcedFinalIsRescued:
    """Same prod incident, second defect. The cap-forced final round returned 0 chars, the loop
    returned "", the handler posted it, and Slack rejected the empty message — the user asked a
    question in a channel and got complete silence."""

    def _stream_fake(self, state, retry_text):
        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            state["saw_rescue"] = any(tool_loop._EMPTY_FINAL_RESCUE in str(m.get("content"))
                                      for m in messages if isinstance(m, dict))
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.extend(_call("search_slack", f"c{i}") for i in range(3))
            return retry_text if state["saw_rescue"] else ""
        return fake_streaming

    async def _drive_stream(self, monkeypatch, retry_text):
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        state = {"n": 0, "saw_rescue": False}
        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            self._stream_fake(state, retry_text))
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=9, max_tool_calls=3)
        return out, state

    async def test_streaming_empty_final_gets_one_plain_text_retry(self, monkeypatch):
        out, state = await self._drive_stream(monkeypatch, "Found two of the three, here they are.")

        assert out["text"] == "Found two of the three, here they are."
        assert state["n"] == 3          # tool round, empty forced final, rescued retry

    async def test_streaming_falls_back_to_the_honest_note(self, monkeypatch):
        out, state = await self._drive_stream(monkeypatch, "")

        assert out["text"] == tool_loop._EMPTY_FINAL_FALLBACK
        assert state["n"] == 3          # exactly one retry — the flag stops it recursing

    async def _drive_text(self, monkeypatch, retry_text):
        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 3)
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        state = {"n": 0, "saw_rescue": False}

        async def fake(client, messages, tools, return_metadata=True, function_call_sink=None,
                       tool_choice=None, **params):
            state["n"] += 1
            state["saw_rescue"] = any(tool_loop._EMPTY_FINAL_RESCUE in str(m.get("content"))
                                      for m in messages if isinstance(m, dict))
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.extend(_call("search_slack", f"c{i}") for i in range(3))
            return {"text": retry_text if state["saw_rescue"] else "", "tools_used": []}

        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack"),
            tool_context=ToolContext())
        return out, state

    async def test_the_non_streaming_twin_is_rescued_too(self, monkeypatch):
        out, state = await self._drive_text(monkeypatch, "Here is what I did find.")

        assert out["text"] == "Here is what I did find."
        assert state["n"] == 3

    async def test_the_non_streaming_twin_falls_back_too(self, monkeypatch):
        out, state = await self._drive_text(monkeypatch, "")

        assert out["text"] == tool_loop._EMPTY_FINAL_FALLBACK
        assert state["n"] == 3

    async def test_chosen_silence_is_never_rescued(self, monkeypatch):
        """no_response_needed returns "" ON PURPOSE. The rescue must not put words in a turn the
        model decided to stay out of."""
        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 3)
        state = {"n": 0}

        async def fake(client, messages, tools, return_metadata=True, function_call_sink=None,
                       tool_choice=None, **params):
            state["n"] += 1
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.append(
                    _call("no_response_needed", "c1", '{"reason": "nothing_to_add"}'))
            return {"text": "", "tools_used": []}

        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("no_response_needed"),
            tool_context=ToolContext())

        assert out["text"] == ""
        assert out["terminal_action"] == "no_reply"
        assert state["n"] == 1

    async def test_a_forced_single_round_caller_is_not_rescued(self, monkeypatch):
        """Prod, 2026-09-09: the background-job delivery planner calls this loop with
        tool_choice="required" and a rounds cap of 1. Its reply lives in the `deliver` tool args,
        not in the text, and the prompt tells the model to write nothing after the call — so the
        cap-forced wind-down round is empty ON PURPOSE. The rescue fired anyway: two wasted model
        calls and two misleading warnings per delivered job."""
        warnings = []

        class _LoudClient(_Client):
            def log_warning(self, msg, *a, **k):
                warnings.append(str(msg))

        state = {"n": 0, "last_input": []}

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            assert state["n"] <= 5, "the loop never wound down"
            state["last_input"] = list(messages)
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.append(_call("deliver", "c1"))
            return ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _LoudClient(), messages=[], tools=[], registry=_registry_with("deliver"),
            tool_context=ToolContext(), stream_callback=lambda c: None,
            max_tool_rounds=1, max_tool_calls=1, tool_choice="required")

        assert out["text"] == ""                     # the quiet exit, not the fallback note
        assert out["text"] != tool_loop._EMPTY_FINAL_FALLBACK
        assert state["n"] == 2                       # forced tool round + wind-down. No retry.
        assert not any(tool_loop._EMPTY_FINAL_RESCUE in str(m.get("content"))
                       for m in state["last_input"] if isinstance(m, dict))
        assert not [w for w in warnings if "out-of-budget" in w or "returned nothing" in w]
        assert [w for w in warnings if "Tool loop cap hit" in w]

    async def test_a_terminal_tool_call_ends_the_loop_with_one_model_call(self, monkeypatch):
        """The delivery planner's `deliver` IS the answer. It used to end on a round cap of 1,
        which cost a wind-down model call that produced nothing (1-18s of dead time in prod)
        and a cap warning on every job. A terminal tool that lands ends the loop right there."""
        warnings = []

        class _LoudClient(_Client):
            def log_warning(self, msg, *a, **k):
                warnings.append(str(msg))

        state = {"n": 0}
        streamed: list = []

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            state["n"] += 1
            assert state["n"] <= 5, "the loop never wound down"
            if function_call_sink is not None:
                function_call_sink.append(_call("deliver", f"c{state['n']}"))
            return ""

        monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                            fake_streaming)
        out = await tool_loop.create_streaming_response_with_tool_loop(
            _LoudClient(), messages=[], tools=[], registry=_registry_with("deliver"),
            tool_context=ToolContext(), stream_callback=streamed.append,
            terminal_tools={"deliver"}, tool_choice="required")

        assert state["n"] == 1
        assert streamed == [None]          # the completion flush the final round would send
        assert out["text"] == ""
        assert out["tools_used"] == ["deliver"]
        assert [c["name"] for c in out["local_tool_calls"]] == ["deliver"]
        assert not warnings


@pytest.mark.asyncio
class TestRescueSurvivesTheHandlerRebuild:
    """Codex review. Substituting only `text` was a no-op: the chat handler hands the returned
    ROUNDS to `consume_destination_marker(segments=...)`, which ignores `text` entirely whenever
    segments is not None and re-joins the parsed rounds. An empty list is not None, so the
    fallback was discarded and the user got the same silence all over again."""

    async def test_the_fallback_is_what_the_handler_would_rebuild(self, monkeypatch):
        from message_processor.destination_tools import consume_destination_marker

        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 3)
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        state = {"n": 0}

        async def fake(client, messages, tools, return_metadata=True, function_call_sink=None,
                       tool_choice=None, **params):
            state["n"] += 1
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.extend(_call("search_slack", f"c{i}") for i in range(3))
            return {"text": "", "tools_used": []}

        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=_registry_with("search_slack"),
            tool_context=ToolContext())

        assert out["text"] == tool_loop._EMPTY_FINAL_FALLBACK
        # The handler's own call, which is the only one that decides what Slack receives.
        rebuilt = consume_destination_marker(out["text"], segments=out["segments"])
        assert rebuilt == tool_loop._EMPTY_FINAL_FALLBACK


@pytest.mark.asyncio
class TestSilenceTerminalRespectsTheRoundCap:
    """Codex review. `_handle_no_reply_terminal` budgeted siblings off the TURN remainder alone,
    so `no_response_needed` plus nineteen siblings dispatched all nineteen — the same parallel
    storm, arriving down the quiet path where the pre-dispatch round cap never runs."""

    async def test_siblings_past_the_round_cap_are_not_dispatched(self, monkeypatch):
        monkeypatch.setattr(config, "max_tool_rounds", 9)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 20)
        monkeypatch.setattr(config, "max_tool_calls_per_round", 3)
        executed = []

        async def _spy(ctx, args):
            executed.append(args)
            return {"ok": True}

        registry = _registry_with("search_slack", _spy)
        registry.register({"type": "function", "name": "no_response_needed",
                           "parameters": {"type": "object", "properties": {}}}, _ok_exec())
        state = {"n": 0}

        async def fake(client, messages, tools, return_metadata=True, function_call_sink=None,
                       tool_choice=None, **params):
            state["n"] += 1
            if state["n"] == 1 and function_call_sink is not None:
                function_call_sink.append(
                    _call("no_response_needed", "t1", '{"reason": "nothing_to_add"}'))
                function_call_sink.extend(_call("search_slack", f"c{i}") for i in range(19))
            return {"text": "", "tools_used": []}

        monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
        out = await tool_loop.create_text_response_with_tool_loop(
            _Client(), messages=[], tools=[], registry=registry, tool_context=ToolContext())

        assert out["terminal_action"] == "no_reply"
        # The terminal reserves one slot of the round cap; two siblings fit, seventeen never ran.
        assert len(executed) == 2, f"{len(executed)} siblings dispatched against a round cap of 3"


class _HostedRoundsSelf(_Client):
    """The REAL collectors over scripted API output: one list of output items per request.
    A streaming request gets a finite event list ending in `response.completed`."""
    def __init__(self, rounds):
        self.rounds = rounds
        self.requests = []

    async def _safe_api_call(self, fn, operation_type=None, **params):
        self.requests.append(params)
        items = self.rounds[min(len(self.requests) - 1, len(self.rounds) - 1)]
        if params.get("stream"):
            return ([_ev("response.output_item.done", item=item) for item in items]
                    + [_ev("response.completed")])
        return SimpleNamespace(output=items, usage=None)

    async def _safe_stream_iteration(self, stream, operation_type=None):
        for e in stream:
            yield e

    @property
    def client(self):
        return SimpleNamespace(responses=SimpleNamespace(create=None))


def _searched(query, passage):
    return SimpleNamespace(type="web_search_call", status="completed",
                           action=SimpleNamespace(type="search", query=query),
                           results=[{"type": "text_result", "snippet": passage}])


def _fc(call_id):
    return SimpleNamespace(type="function_call", call_id=call_id, name="echo",
                           arguments='{"x": 1}')


async def _run_hosted(client, streaming):
    kwargs = dict(messages=[{"role": "user", "content": "hi"}], tools=[{"type": "web_search"}],
                  registry=_registry_with(), tool_context=ToolContext())
    if streaming:
        return await tool_loop.create_streaming_response_with_tool_loop(
            client, stream_callback=lambda c: None, **kwargs)
    return await tool_loop.create_text_response_with_tool_loop(client, **kwargs)


@pytest.mark.asyncio
class TestHostedFindingsCarryBetweenRounds:
    """Prod, 2026-10-23: a research job ran 161 rounds and 400+ searches for a short blurb. The
    stateless loop does not replay hosted searches, so on a round with no reasoning item nothing
    told the next round what its searches had found."""

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_a_rounds_passages_reach_the_next_request(self, streaming):
        client = _HostedRoundsSelf([
            [_searched("kettle boiling point", "Orbital kettles boil at 91 degrees."), _fc("c1")],
            [],
        ])
        await _run_hosted(client, streaming)

        assert "web_search_call.results" in client.requests[0]["include"]
        sent = client.requests[1]["input"]
        output_at = next(i for i, m in enumerate(sent) if m.get("type") == "function_call_output")
        carried = [i for i, m in enumerate(sent)
                   if "Orbital kettles boil at 91 degrees." in str(m.get("content"))]
        assert len(carried) == 1 and carried[0] > output_at
        item = sent[carried[0]]
        assert item["role"] == "user" and item["content"][0]["type"] == "input_text"

    async def test_each_rounds_passages_are_carried_exactly_once(self):
        client = _HostedRoundsSelf([
            [_searched("first", "Passage from round one."), _fc("c1")],
            [_searched("second", "Passage from round two."), _fc("c2")],
            [],
        ])
        await _run_hosted(client, streaming=False)

        sent = str(client.requests[2]["input"])
        assert sent.count("Passage from round one.") == 1
        assert sent.count("Passage from round two.") == 1

    async def test_mcp_output_is_carried_the_same_way(self):
        mcp = SimpleNamespace(type="mcp_call", server_label="acmedata", name="get_trends",
                              output="Menu mentions up 12%.", error=None)
        client = _HostedRoundsSelf([[mcp, _fc("c1")], []])
        await _run_hosted(client, streaming=False)

        sent = client.requests[1]["input"]
        assert sent[-1]["role"] == "user"
        assert "- acmedata/get_trends: Menu mentions up 12%." in sent[-1]["content"][0]["text"]


@pytest.mark.asyncio
class TestSandboxCallsReplayBetweenRounds:
    """Prod, 2026-12-21: a build job restarted from scratch after every status-card update. Its
    sandbox calls were missing from the next request, so nothing said any code had run."""

    @pytest.mark.parametrize("layout", ["legacy", "channel"])
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_a_rounds_sandbox_call_reaches_the_next_request_whole(self, streaming, layout):
        # Noise, so the PNG is over the 1 MiB the API allows inside the call itself.
        png = io.BytesIO()
        Image.frombytes("RGB", (640, 640), random.Random(1).randbytes(640 * 640 * 3)).save(
            png, "PNG")
        frame = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        assert len(frame) > 1_048_576
        sandbox = {"type": "code_interpreter_call", "id": "ci_1", "container_id": "cntr_1",
                   "status": "completed", "code": "render('scene_1')",
                   "outputs": [{"type": "logs", "logs": "scene_1 rendered"},
                               {"type": "image", "url": frame},
                               {"type": "image", "url": "data:image/png;base64,AA=="}]}
        client = _HostedRoundsSelf([
            [ResponseCodeInterpreterToolCall.model_validate(sandbox), _fc("c1")],
            [_fc("c2")],
            [],
        ])
        dispatched = []

        async def _spy(ctx, args):
            dispatched.append(args)
            return {"ok": True}

        kwargs = dict(messages=[{"role": "user", "content": "hi"}],
                      tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
                      registry=_registry_with(executor=_spy), tool_context=ToolContext(),
                      free_tools=["echo"], layout=layout)
        if streaming:
            await tool_loop.create_streaming_response_with_tool_loop(
                client, stream_callback=lambda c: None, **kwargs)
        else:
            await tool_loop.create_text_response_with_tool_loop(client, **kwargs)

        assert "code_interpreter_call.outputs" in client.requests[0]["include"]
        second, third = client.requests[1]["input"], client.requests[2]["input"]
        # The call keeps its code and printed output; the picture follows as an ordinary image.
        assert second[1] == {**sandbox, "outputs": [
            sandbox["outputs"][0],
            {"type": "logs", "logs": "[displayed image 1, shown below]"},
            {"type": "logs", "logs": "[displayed image 2, shown below]"}]}
        assert [m.get("type") for m in second[1:]] == [
            "code_interpreter_call", "function_call", "function_call_output", None]
        assert second[4]["role"] == "user"
        assert second[4]["content"][1:3] == [
            {"type": "input_text", "text": "Image 1:"}, {"type": "input_image", "image_url": frame}]
        # One the vision path refuses is named, not dropped in silence.
        assert "Image 2: cannot be shown again" in second[4]["content"][3]["text"]
        assert second[2]["call_id"] == second[3]["call_id"] == "c1"
        assert dispatched == [{"x": 1}, {"x": 1}]           # c1 and c2, never the sandbox call
        assert len(client.requests) == 3
        assert [m.get("type") for m in third[1:]] == [
            "code_interpreter_call", "function_call", "function_call_output", None,
            "function_call", "function_call_output"]


@pytest.mark.asyncio
class TestCanvasCallsAreNotRationed:
    """Prod, 2026-10-21: twelve `edit_canvas` calls in one round, six refused by the fan-out cap,
    and the model told the user the edit was incomplete. One requested change is one call, so a
    ration on canvas calls cuts real work off mid-edit."""

    @pytest.mark.parametrize("with_free", [False, True])
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_wide_and_long_canvas_edits_all_run(self, monkeypatch, streaming, with_free):
        # Five canvas rounds against a round cap of three, 28 edits against a turn budget of 20,
        # and rounds of 12 and 13 against a fan-out cap of 6. With a bookkeeping call riding
        # each round, the round is billed as free-only and still nothing is cut.
        monkeypatch.setattr(config, "max_tool_rounds", 3)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 20)
        monkeypatch.setattr(config, "max_tool_calls_per_round", 6)
        executed = []

        async def _edit(ctx, args):
            executed.append(args)
            return {"ok": True}

        def _edits(prefix, n):
            calls = [_call("edit_canvas", f"{prefix}{i}", '{"canvas_id": "F1"}')
                     for i in range(n)]
            return calls + ([_call("update_todos", f"{prefix}t")] if with_free else [])

        rounds = [("", _edits("a", 12)), ("", _edits("b", 13)), ("", _edits("c", 1)),
                  ("", _edits("d", 1)), ("", _edits("e", 1)), ("done", [])]
        choices = []
        last_input = []

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            choices.append(tool_choice)
            last_input[:] = messages
            text, calls = rounds[min(len(choices) - 1, len(rounds) - 1)]
            if tool_choice != "none" and function_call_sink is not None:
                function_call_sink.extend(calls)
            return text

        registry = _registry_with("edit_canvas", _edit)
        registry.register({"type": "function", "name": "update_todos",
                           "parameters": {"type": "object"}}, _ok_exec())
        free_tools = ["update_todos"] if with_free else None
        if streaming:
            monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                                fake_streaming)
            out = await tool_loop.create_streaming_response_with_tool_loop(
                _Client(), messages=[], tools=[], registry=registry, tool_context=ToolContext(),
                stream_callback=lambda c: None, free_tools=free_tools)
        else:
            fake = _FakeRounds(rounds)
            monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
            out = await tool_loop.create_text_response_with_tool_loop(
                _Client(), messages=[], tools=[], registry=registry, tool_context=ToolContext(),
                free_tools=free_tools)
            choices = [inv["tool_choice"] for inv in fake.invocations]
            last_input = fake.invocations[-1]["messages"]

        assert out["text"] == "done"
        assert len(executed) == 28
        assert len(choices) == 6 and "none" not in choices
        outputs = [m["output"] for m in last_input if m.get("type") == "function_call_output"]
        assert len(outputs) == 28 + (5 if with_free else 0)
        assert all('"ok": true' in o for o in outputs)

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_a_stuck_canvas_loop_stops_at_the_backstop(self, monkeypatch, streaming):
        monkeypatch.setattr(config, "max_tool_rounds", 20)
        monkeypatch.setattr(config, "max_tool_calls_per_turn", 20)
        monkeypatch.setattr(config, "max_canvas_calls_per_turn", 5)
        executed = []

        async def _read(ctx, args):
            executed.append(args)
            return {"ok": True}

        choices = []

        async def fake_streaming(client, messages, tools, stream_callback, tool_callback=None,
                                 function_call_sink=None, tool_choice=None, **params):
            choices.append(tool_choice)
            assert len(choices) <= 10, "the backstop never ended the turn"
            if tool_choice == "none":
                return "here is where it stands"
            if function_call_sink is not None:
                n = len(choices)
                function_call_sink.extend(
                    _call("read_canvas", f"r{n}_{i}", '{"canvas_id": "F1"}') for i in range(2))
            return ""

        registry = _registry_with("read_canvas", _read)
        if streaming:
            monkeypatch.setattr(tool_loop.responses_api, "create_streaming_response_with_tools",
                                fake_streaming)
            out = await tool_loop.create_streaming_response_with_tool_loop(
                _Client(), messages=[], tools=[], registry=registry, tool_context=ToolContext(),
                stream_callback=lambda c: None)
        else:
            async def fake(client, messages, tools, return_metadata=True, function_call_sink=None,
                           tool_choice=None, **params):
                text = await fake_streaming(client, messages, tools, None,
                                            function_call_sink=function_call_sink,
                                            tool_choice=tool_choice)
                return {"text": text, "tools_used": []}

            monkeypatch.setattr(tool_loop.responses_api, "create_text_response_with_tools", fake)
            out = await tool_loop.create_text_response_with_tool_loop(
                _Client(), messages=[], tools=[], registry=registry, tool_context=ToolContext())

        # Rounds of two: 2, 4, then 6 crosses the cap of 5 and the next request is the final.
        assert len(executed) == 6
        assert choices == [None, None, None, "none"]
        assert out["text"] == "here is where it stands"
