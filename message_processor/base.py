"""
Shared Message Processor
Client-agnostic message processing logic
"""
import asyncio
import logging
import time
from typing import Any, Optional, cast

import openai
from message_processor.client_contract import BaseClient, ChannelStreamError, HistoryFetchError, Message, Response
from slack_client.history_fetch import HistoryFetchThrottled
from message_processor.thread_manager import AsyncThreadStateManager
from openai_client import OpenAIClient
from config import config
from logger import LoggerMixin
from slack_client import admission_watermark
from . import channel_steering, fail_cards, image_catalog, participation_telemetry, routing_facts
from .containers import ContainerManager
from .context_meter import ContextIrreducible, ContextOverLimit
from .message_timestamps import stamp_content
from .thread_management import ThreadManagementMixin
from .stale_send_guard import StaleSendSuppressed, ts_key
from .turn_runtime import QueueCoverage, TurnRuntime
from .handlers.text import TextHandlerMixin, pinned_thread_config
from .handlers.image_gen import ImageJobMixin
from .utilities import MessageUtilitiesMixin
from message_processor.ingestion.image_url_handler import ImageURLHandler
from openai_client.mcp_manager import MCPManager
from message_processor.tool_registry import SURFACE_CHANNEL
try:
    from message_processor.ingestion.document_handler import DocumentHandler
    DOCUMENT_HANDLER_AVAILABLE = True
except ImportError:
    DocumentHandler = None  # type: ignore[assignment,misc]  # optional dep: the flag below gates it
    DOCUMENT_HANDLER_AVAILABLE = False


# A note on the `cast(Any, client)` at every send/update below. `client` is typed as the
# platform-agnostic `BaseClient`, and the two seams now agree on being async — what still
# disagrees is the guard kwargs: every one of these calls passes `lease` and `surface`, which
# are Slack-only extensions the ABC deliberately does not declare (they belong to the concrete
# client, not the platform-agnostic contract). The cast is a no-op at runtime and marks exactly
# where the two shapes still differ.


# What a turn that ran out of time should actually say. The old copy ("Taking Too Long —
# OpenAI is being slow right now") asserted a cause we have no evidence for: from here a
# timeout looks identical whether the model was slow, the request was genuinely heavy (an
# image and a chart and a document is minutes of real work), or something wedged. So it
# says what we know, and — the part that actually matters — that detached work is NOT lost:
# a background image or research job keeps running and still posts on its own.
TIMEOUT_MESSAGE = (
    "⏱️ *I ran out of time waiting on that one.*\n\n"
    "I can't tell you exactly why — usually it's a heavy request (images, charts and "
    "documents are real work) or a slow spell on the model's end. Nothing is broken.\n\n"
    "Ask me again and I'll have another go. Anything already running in the background — an "
    "image, a research job — will still land here on its own."
)

def _measure_note(thread_state: Any, thread_config: Any) -> str:
    """` | Tokens: N` from the thread's last accepted context measure, or nothing."""
    try:
        model = ((thread_config or {}).get("model")
                 or getattr(thread_state, "current_model", None))
        measure = thread_state.current_measure(model) if thread_state is not None else None
        return f" | Tokens: {int(measure[0]):,}" if measure is not None else ""
    except Exception:  # noqa: BLE001 — a log suffix never costs the turn
        return ""


async def _run_dispatch(handler: Any, trigger: Any, client: Any,
                        lock_released: Optional["asyncio.Future[None]"] = None) -> None:
    """The scheduled catch-up. The handler's coroutine is created HERE, once the task runs, so a
    task cancelled before its first step leaves no un-awaited coroutine behind. With
    `lock_released`, it waits for the finished turn's lock release first — otherwise it would
    find the lock still held and re-enqueue itself with nobody left to drain it."""
    if lock_released is not None:
        await lock_released
    await handler(trigger, client)


def _restore_batched_history(processor: Any, thread_state: Any, message: Message,
                             thread_key: str) -> None:
    """A catch-up's batch members the drain appended to warm state, put back if a refetch
    replaced that state with a Slack snapshot that does not have them yet — once each (by
    ts), in ts order, exactly as the drain appended them."""
    carried = (message.metadata or {}).get("batched_history") or ()
    if not carried:
        return
    messages = thread_state.messages
    present = {(m.get("metadata") or {}).get("ts") for m in messages}
    for ts, content in carried:
        if ts is None or ts in present:
            continue
        present.add(ts)
        processor._add_message_with_token_management(
            thread_state, "user", content, db=processor.db, thread_key=thread_key, message_ts=ts)
        entry = messages.pop()
        at = next((i for i, m in enumerate(messages)
                   if ts_key((m.get("metadata") or {}).get("ts") or 0) > ts_key(ts)),
                  len(messages))
        messages.insert(at, entry)


def _reply_text_pending(response: Optional[Response]) -> bool:
    """Does this Response carry reply words main.py still has to post? main.py's own "nothing to
    post" test: a text Response with empty content posts no message (no_reply, reaction-only,
    artifacts-only, words that went elsewhere), and a streamed one is already in Slack."""
    return (response is not None and response.type == "text"
            and not (response.metadata or {}).get("streamed")
            and bool((response.content or "").strip()))


# The one-line version for the status/thinking indicator, which has no room for the above.
TIMEOUT_STATUS = "That took too long — I stopped waiting."


def committed_queue_coverage(turn: Any) -> Optional[QueueCoverage]:
    """The turn's reconsideration coverage, but only once the reply that earned it is a
    COMMITTED, COMPLETE destination of that turn — a delivery that half-landed (or that its site
    never committed) answered nobody's follow-up in full. None otherwise."""
    coverage = getattr(turn, "queue_coverage", None)
    if not isinstance(coverage, QueueCoverage):
        return None
    for record in getattr(turn, "destinations", None) or ():
        if record.first_ts == coverage.reply_ts and record.committed and record.complete:
            return coverage
    return None


class MessageProcessor(ThreadManagementMixin,
                       TextHandlerMixin,
                       ImageJobMixin,
                       MessageUtilitiesMixin,
                       LoggerMixin):
    """Handles message processing logic independent of chat platform"""
    
    def __init__(self, db = None):
        self.thread_manager = AsyncThreadStateManager(db=db)
        self.openai_client = OpenAIClient()
        self.image_url_handler = ImageURLHandler()
        self.document_handler = DocumentHandler() if DOCUMENT_HANDLER_AVAILABLE else None
        self.db = db  # Database manager

        # F32: thread-scoped code-interpreter containers (sandbox state survives the turn).
        self.container_manager = ContainerManager(self.openai_client, db=db)

        # Initialize MCP Manager
        self.mcp_manager = MCPManager(db=db)
        self.mcp_manager.initialize()

        # F51: ambient-memory ingestion service. Owned here so its lifecycle is drained in
        # cleanup() BEFORE the OpenAI client closes.
        from message_processor.ambient_memory import AmbientArtifactService
        self.ambient_service = AmbientArtifactService(
            db=db, openai_client=self.openai_client)

        # Track 1: the per-channel narrative service. Only build_for_intro survives P2 (the
        # channel stream renders the room itself), and that one needs the db + openai client.
        from message_processor.channel_summary import ChannelSummaryService
        self.channel_summary_service = ChannelSummaryService(
            db=db, openai_client=self.openai_client)

        if not DOCUMENT_HANDLER_AVAILABLE:
            self.log_warning("DocumentHandler not available - document processing will be disabled")
        self.log_info(f"MessageProcessor initialized {'with' if db else 'without'} database")
    








    async def process_message(self, message: Message, client: BaseClient,
                              thinking_id: Optional[str] = None,
                              turn: Optional["TurnRuntime"] = None) -> Optional[Response]:
        """
        Process a message and return a response

        Args:
            message: Universal message object
            client: The client that received the message
            thinking_id: ID of the thinking indicator message to update
            turn: F38 per-turn presentation + work-claim state. Defaults (progress on,
                  never silent) keep non-main.py callers and older tests working.

        Returns:
            Response object or None if unable to process
        """
        if turn is None:
            turn = TurnRuntime(progress_enabled=True, reply_thread_id=message.thread_id)
        thread_key = f"{message.channel_id}:{message.thread_id}"
        
        # Log request start with clear markers
        username = message.metadata.get("username", message.user_id) if message.metadata else message.user_id
        self.log_info("")
        self.log_info("="*100)
        self.log_info(f"REQUEST START | Thread: {thread_key} | User: {username}")
        self.log_info(f"Message: {message.text[:100] if message.text else 'No text'}{'...' if message.text and len(message.text) > 100 else ''}")
        self.log_info("="*100)
        self.log_info("")
        
        request_start_time = time.time()

        # Check if thread is busy
        lock_acquired = False
        send_lease = getattr(turn, "send_lease", None)
        if send_lease is not None:
            # Not preemptible until the try below, whose finally releases the lock and drains.
            send_lease.acquiring = True
        try:
            lock_acquired = await self.thread_manager.acquire_thread_lock(
                message.thread_id,
                message.channel_id,
                timeout=0  # Don't wait, return immediately if busy
            )
        except Exception as lock_error:
            self.log_error(f"Lock acquisition failed with error: {lock_error}", exc_info=True)
            raise
        finally:
            if send_lease is not None:
                send_lease.acquiring = False   # no await between here and the try below

        if not lock_acquired:
            # Phase Q: conversational queueing — never reject. The message joins the
            # conversation's pending queue and the in-flight turn's drain hook answers
            # it (batched with any siblings) as one catch-up turn. Only messages that
            # were already going to be processed reach this point: the participation
            # gate (unprompted channel messages) runs BEFORE process_message, so
            # gate-ignored messages never queue. If the queue is full, enqueue_pending
            # drops the message and flags a transcript refetch (Slack still has it).
            elapsed = time.time() - request_start_time
            enqueued = False
            try:
                enqueued = self.thread_manager.enqueue_pending(thread_key, message)
            except Exception as queue_error:
                self.log_error(f"Enqueue failed for {thread_key}: {queue_error}", exc_info=True)
                try:
                    self.thread_manager.mark_needs_refresh(thread_key)
                except Exception:
                    pass
            # EARLY STAND-DOWN in a thread or DM: a same-sender follow-up cannot start a turn of
            # its own here, so it stops the running one now (same eligibility as the channel
            # path) and that turn's cleanup drains both into one catch-up. Only a turn already
            # RESPONDING — inside the region whose finally releases the lock and drains — and only
            # once this message is actually queued (a full queue drops it from warm state).
            if send_lease is not None and enqueued is True:
                send_lease.preempt_older_same_sender(responding_only=True)
            self.log_info("")
            self.log_info("="*100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: QUEUED | Time: {elapsed:.2f}s")
            self.log_info("="*100)
            self.log_info("")
            return Response(type="queued", content="")

        # THE POINT OF NO RETURN for queued-batch lineage. The lock is held, so this turn is
        # genuinely running and is what the messages it absorbed were folded into. An UNGATED
        # turn has no attempt id, so if this were written any earlier — back when the turn was
        # merely intended — a turn that reached the queue instead would have claimed messages it
        # never answered, with nothing downstream able to correct it. A gated turn wrote its
        # links at the gate (this is then a no-op); one whose attempt was never minted keeps its
        # sources staged for whichever turn does run. Reads its OWN routing fact rather than
        # trusting the caller: mislabeling the route here would misfile the lineage.
        gate_required = (message.metadata or {}).get("gate_required") is True
        participation_telemetry.emit_queue_links(message, gate_required=gate_required)

        channel_turn = TextHandlerMixin._turn_surface(message) == SURFACE_CHANNEL
        h_pin = None
        # True only when the turn returns reply text main.py still has to post; every other
        # ending clears `responding` before the drain below.
        reply_pending = False
        # The DM history this turn reads is fully built (warm, or rebuilt to completion). A stand-
        # down before that leaves a cold or partial state the drain must not make look warm.
        history_ready = channel_turn

        try:
            # The lock is held, so this turn is now actually producing a reply: a stale older
            # turn's reconsideration reads this to leave our trigger to us. Queued turns never
            # get here. main.py's outer finally clears it.
            if send_lease is not None:
                send_lease.responding = True
                # EARLY STAND-DOWN: the same person's older turns that have shown nothing yet
                # stop now, rather than drafting, being refused and rebuilding to reconsider.
                send_lease.preempt_older_same_sender()

            # H, pinned HERE and never refreshed (spec §1). The turn genuinely exists — the lock is
            # held, the queue is this turn's, and the only thing awaited since is a catch-up's wait
            # for the turn before it, below — so it is the honest answer to "what had this channel
            # said by the time we committed to answering". Pinned before the steering read and before
            # any stream or capability await, because every one of those is time in which the channel
            # moves, and a window whose ceiling drifts is a window two builds of one turn would
            # disagree about.
            #
            # The frontier travels WITH it, captured in the same synchronous step: the turn waits
            # only for index writes at or below the frontier, so an event that arrived after H can
            # neither delay this turn nor fail it.
            #
            # INSIDE the try, deliberately. A malformed timestamp anywhere on the turn path fails
            # closed [r3-24], and the pin is the first place that can happen — outside the try the
            # raise would escape past the `finally` that releases the conversation lock, and the
            # thread would be wedged for the life of the process by a single bad ts.
            if channel_turn:
                meta = message.metadata or {}
                # A catch-up waits for the turn it queued behind to settle: until then that reply
                # may be unposted or its receipt in_flight, so this stream would not show it and
                # the model would answer twice. Waited for HERE, already admitted and holding the
                # lock, so nothing supersedes this turn or slips in ahead of it meanwhile.
                # Shielded: cancelling this turn must not cancel the other one's future.
                prior_settled = meta.pop("prior_turn_settled", None)
                if prior_settled is not None:
                    await asyncio.shield(prior_settled)
                h_pin = admission_watermark.pin(
                    message.channel_id,
                    meta.get("trigger_admission_ts") or meta.get("ts") or message.thread_id)
                turn.H = h_pin.h

            # An UNGATED turn (a DM, an @mention, a thread continuation) has no gate to have read
            # the channel's steering, so it reads it HERE — at the point of no return, not earlier.
            # A message that queues instead never reaches this line, so it costs nothing; when its
            # redispatch finally runs, it reads the steering as it is THEN, not as it was when the
            # message arrived. Gated turns arrive already stamped by the gate and must not read
            # again; see message_processor/channel_steering.py for why a second read is the bug.
            if not gate_required:
                channel_steering.stamp(message, await channel_steering.load_snapshot(
                    self.db, message.channel_id,
                    memory_enabled=bool(getattr(config, "enable_channel_memory", True)),
                    # T2: the requester's PERSONAL facts. Safe on every path this line serves —
                    # load_snapshot refuses to read them off anything but a DM, so an @mention or
                    # a thread continuation passes a user_id here and still gets nothing.
                    user_id=message.user_id,
                    user_memory_enabled=bool(getattr(config, "enable_user_memory", True))))

            # Step 2. A channel turn CREATES its state and never rebuilds one: the rebuild exists
            # to reconstruct a transcript from conversations.replies, and the room the turn needs
            # — a shallow recent window plus the complete origin thread — is about to be pinned
            # by the stream builder instead. The state is still needed for what is not a
            # transcript — the
            # config overrides, the participants, the root author, the timeout flag.
            #
            # The gate's coalesced cohort is no longer merged into that state either. Every member
            # Slack propagated is IN the stream with its real header; the rest are quoted
            # post-breakpoint as awaiting-stream evidence (message_processor/channel_request.py),
            # which is what they are.
            if channel_turn:
                thread_state = await self.get_or_create_channel_thread_state(message)
            else:
                thread_state = await self._get_or_rebuild_thread_state(
                    message,
                    client,
                    thinking_id
                )
                history_ready = True
                _restore_batched_history(self, thread_state, message, thread_key)

            # F3: if the root author is still unknown and THIS message is the thread root
            # (a new top-level message whose warm state skipped the rebuild), the sender is
            # the root author.
            if (config.enable_wake_envelope
                    and getattr(thread_state, "root_author", None) is None and message.metadata):
                if message.metadata.get("ts") == thread_state.thread_ts:
                    thread_state.root_author = (message.user_id, message.metadata.get("sender_type"))

            # Check if this thread had a previous timeout.
            #
            # A CHANNEL turn only DECIDES here; the words wait. The notice is permanent prose, and
            # posting it before the stream is built and the request admitted meant a history,
            # origin, timestamp or budget failure could leave "Picking up from here" standing in
            # the thread with no answer behind it — the turn's only visible output being a promise
            # it then broke. It is posted below, once those have succeeded (still
            # leased, still receipted). A DM has neither step, so it posts here as it always has.
            prior_timeout_owed = False
            if hasattr(thread_state, 'had_timeout') and thread_state.had_timeout:
                # F38: this notice fires BEFORE the model has decided anything, so on a turn
                # that may end in silence it would break that silence all by itself — the bot
                # would announce a dead answer and then say nothing else. On an addressed turn
                # (where a reply always follows) it still earns its place. Either way the flag
                # is cleared: a stale one would make a LATER prompted turn describe an old
                # failure as "my last answer".
                #
                # F39: keyed on SILENCE, not on `progress_enabled`. A top-level channel reply
                # now sets progress_enabled False (it may not write anything before its finished
                # answer — see TurnRuntime.final_post_only), and reusing that flag here silently
                # swallowed a durable recovery notice on turns that were always going to answer.
                # This notice is not speculative chrome: it is a standalone post, never edited
                # into anything, so it carries no "(edited)" risk. The only reason to hold it
                # back is a turn that might say nothing at all.
                if not getattr(turn, "silence_capable", False):
                    if channel_turn:
                        prior_timeout_owed = True
                    else:
                        await self._post_prior_timeout_notice(message, client, turn, thread_key)
                else:
                    self.log_debug(
                        f"Prior timeout in {thread_key} — clearing silently (turn may say nothing)")
                thread_state.had_timeout = False


            # Get thread config to determine model (user prefs + shared channel
            # settings; DMs simply have no channel_settings row → no-op there).
            # Spec §3b: on a channel turn the capability keys are the CHANNEL's, resolved the
            # same way the handler resolves them. The values here are not advisory — they pick
            # the model this turn is measured against and decide whether an attachment is mounted for
            # the sandbox — so reading them requester-first would let whoever spoke change the
            # room's machine before the handler ever corrected it.
            #
            # Resolved ONCE for the whole turn and pinned on the TurnRuntime: the handlers and
            # every retry path below read the pin rather than the table, so a settings change
            # landing mid-turn cannot split one request across two profiles.
            thread_config = await pinned_thread_config(
                self, thread_state, message, channel_turn, turn=turn)
            
            # Update thread state with current model (the context meter measures per model)
            thread_state.current_model = thread_config["model"]
            
            # Ensure the current requester is in the @mention roster
            user_real_name = message.metadata.get("user_real_name", None) if message.metadata else None
            if message.user_id:
                thread_state.participants.setdefault(
                    message.user_id,
                    user_real_name or (message.metadata.get("username") if message.metadata else None) or message.user_id,
                )
            # THIS TURN's channel steering — the stamp, never a fresh read. The gate stamped it
            # (gated turns) or the point-of-no-return above did (ungated ones), and the handlers
            # get the string passed down because every retry path re-enters them (context retry,
            # streaming fallback, MCP retry, the timeout retry below, the non-streaming fallback)
            # and a per-attempt read would give two attempts of ONE turn different rules.
            #
            # No stamp on a gated turn is an invariant failure, not a cue to go and read: reading
            # here is precisely the divergence this commit exists to remove — the gate would have
            # judged the message against bytes the reply never saw. So it is logged loudly and
            # this turn proceeds with NO steering, which is the one state that cannot disagree
            # with anything.
            steering = channel_steering.stamped(message)
            if steering is None:
                if gate_required:
                    self.log_warning(
                        f"No channel-steering stamp on a gated turn in {message.channel_id} — "
                        "answering without steering rather than reading it a second time")
                steering = channel_steering.EMPTY_SNAPSHOT
            channel_steering_text = steering.text

            # F32: ONE artifact sink for the whole turn. The timeout/MCP retries below re-enter
            # the text handler; a per-attempt sink would drop the container id of an attempt that
            # ran code interpreter and then failed, stranding the file it wrote in the sandbox.
            turn_artifacts: list = []

            # Steps 3-10 — the channel stream. Everything the turn can see, pinned: the
            # capability profile's hash and the tool schema version go IN so a build is
            # attributable to the machine that made it, and the origin thread's files and people
            # come back OUT as side state the tools address.
            stream = None
            if channel_turn:
                stream = await self._build_channel_turn_stream(
                    message, client, turn, h_pin, thread_config, thread_state)

            # Process any attachments (images, documents, and other files).
            # The CI setting must be the PER-THREAD one, resolved the same way the tools array
            # resolves it — a spreadsheet is only worth mounting when the sandbox that reads it
            # will actually be there.
            #
            # SPLIT on a channel turn [r3-4]: download and extraction happen now, the utility
            # model's summary waits until the admission estimate below has passed. A DM keeps the
            # combined sequencing verbatim.
            image_inputs, document_inputs, unsupported_files = await self._process_attachments(
                message, client, thinking_id,
                code_interpreter_enabled=thread_config.get(
                    'enable_code_interpreter', config.enable_code_interpreter),
                defer_document_summaries=channel_turn)

            # T2-10: a catch-up trigger carries EARLIER batched messages' already-processed image
            # parts and attachment failures (staged in _dispatch_pending_batch — re-downloading
            # here would be wasteful). Merge failures into unsupported_files so the notice below
            # acknowledges them, and fold the image parts into THIS turn's image_inputs so the
            # model can actually see them. The trigger's OWN images win the per-turn slots;
            # earlier-batch images fill what's left; any overflow is noted in the text.
            #
            # A CHANNEL turn does neither fold: the carried images ride POST-BREAKPOINT as their
            # own labeled block, where the assembler applies the same cap and writes the same
            # omission note (channel_request.build_batched_images). Folding them into this turn's
            # own parts here would put earlier messages' pictures inside the block that says "the
            # message you are answering", and would spend the trigger's image slots on them.
            batched_image_inputs = (message.metadata or {}).get("batched_image_inputs") or []
            batched_unsupported = (message.metadata or {}).get("batched_unsupported_files") or []
            if batched_unsupported:
                unsupported_files = list(unsupported_files) + list(batched_unsupported)
            batched_images_omitted = 0
            if batched_image_inputs and not channel_turn:
                image_cap = 10  # matches _process_attachments' max_images (utilities.py)
                room = max(0, image_cap - len(image_inputs))
                if room:
                    image_inputs = list(image_inputs) + list(batched_image_inputs[:room])
                batched_images_omitted = max(0, len(batched_image_inputs) - room)

            # Files that were accepted but couldn't be fetched/processed create an
            # obligation: use them or tell the user they failed — never answer as
            # if they were never attached.
            #
            # MODEL-FIRST DELIVERY. A mixed turn no longer pre-posts a static "⚠️ Couldn't
            # Download File" card ahead of its answer. Two messages for one turn read as a system
            # error report followed by an unrelated reply; one message, in the bot's own voice,
            # saying "couldn't open budget.numbers — it's a Numbers file — but here's the rest",
            # is what a teammate would send. So the FACTS (name + why) go into this turn's model
            # context and the reply carries the news. The static card survives only where the
            # model never speaks: the all-failed branch below, which returns it pre-model.
            failed_file_facts: tuple = ()
            if unsupported_files:
                # Is there anything left to answer? On a DM the trigger IS the turn, so its own text
                # and attachments settle it. On a CHANNEL turn they do not [r4-5]: a catch-up is
                # answering earlier messages too, and their images ride the request as their own
                # post-breakpoint block rather than being folded into `image_inputs` above. A trigger
                # whose only content was a file that failed can therefore still owe an answer to a
                # whole cohort, and shortcutting here would leave every one of those senders in
                # silence.
                anything_else = bool((message.text and message.text.strip())
                                     or image_inputs or document_inputs)
                if channel_turn and not anything_else:
                    from message_processor.channel_request import cohort_sources_from_message
                    anything_else = bool(batched_image_inputs
                                         or cohort_sources_from_message(message))

                # If there's also text, images, or documents, continue processing those
                if anything_else:
                    # NOTHING is posted here and NOTHING is written to history. The turn's model
                    # context carries the failures instead — post-breakpoint supplement on a
                    # channel (ChannelTurnContext.failed_attachments, passed at admission below),
                    # this turn's own user content on a DM (folded into `enhanced_text` below).
                    #
                    # The rule the old code learned the hard way still holds, and now points at
                    # the synthetic assistant message this branch used to write: history may
                    # record what FAILED, but never an acknowledgment that was not actually
                    # posted. Recording one left the model believing it had already told the user
                    # while the user saw nothing. The DM's failure facts ride the USER turn, which
                    # is a record of what happened, not a claim about what was said.
                    #
                    # The reply is not GUARANTEED to carry the news, though — several endings post
                    # no words at all — so the obligation is discharged after the model runs, at
                    # the fallback seam below.
                    failed_file_facts = self._failed_file_reasons(unsupported_files)
                else:
                    # Only unsupported files were uploaded, nothing else to process. No model call
                    # is made on this path, so there is never a reply to carry the news: the
                    # static card IS the turn.
                    files_str = ", ".join(f"*{f['name']}*" for f in unsupported_files)
                    unsupported_msg = self._build_failed_files_notice(unsupported_files)
                    thread_key = f"{thread_state.channel_id}:{thread_state.thread_ts}"
                    message_ts = message.metadata.get("ts") if message.metadata else None
                    # The breadcrumb records what FAILED, which is true the moment it happened.
                    # The card's own text is NOT recorded here — that write claims the user was
                    # told, and only a confirmed send can claim that (see the helper).
                    if not channel_turn:
                        formatted_content = self._format_user_content_with_username(f"[File(s) not processed: {files_str}]", message)
                        self._add_message_with_token_management(thread_state, "user", formatted_content, db=self.db, thread_key=thread_key, message_ts=message_ts)
                    # NOBODY ASKED. The same rule as the fail-closed notices below, and the same
                    # helper: a file we could not read is our own plumbing, and announcing it in a
                    # room that never summoned us interrupts a conversation we were not asked
                    # into. A DM and an addressed channel turn are untouched — somebody there is
                    # waiting on that file and is owed the reason it did nothing.
                    warranted = self._fail_closed_notice_warranted(message, channel_turn)
                    card_ts = None
                    if warranted:
                        card_ts = await self._post_failed_files_card(
                            message, client, turn, unsupported_files, thread_state,
                            channel_turn=channel_turn)
                    else:
                        self.log_info(
                            "Unsupported file(s) on an unaddressed channel turn in "
                            f"{thread_key} — nothing posted")
                    elapsed = time.time() - request_start_time
                    self.log_info("")
                    self.log_info("="*100)
                    self.log_info(f"REQUEST END | Thread: {thread_key} | Status: UNSUPPORTED_FILE | Time: {elapsed:.2f}s")
                    self.log_info("="*100)
                    self.log_info("")
                    if not warranted:
                        # The v3.1.7 contract, verbatim: the outcome is carried so the ledger can
                        # record it, and `suppress_error_post` tells main.py to say none of it.
                        # An `error` Response is what that flag is read on — a text Response with
                        # empty content would post nothing either, but it would be filed as
                        # `empty`, the label reserved for the responder contract BREAKING.
                        return Response(type="error", content=unsupported_msg,
                                        metadata={"suppress_error_post": True})
                    # Landed: the words are already in the room, so the Response carries the fact
                    # rather than the text (main.py would post a duplicate). Did NOT land: hand
                    # main.py the text so its own send gets a shot — a user told nothing at all is
                    # the outcome worth a second attempt.
                    return Response(
                        type="text",
                        content="" if card_ts else unsupported_msg,
                        metadata={"posted": True} if card_ts else {},
                    )
            
            # Build user content
            # First, format the base text with username
            username = message.metadata.get("username", "User") if message.metadata else "User"
            base_text_with_username = f"{username}: {message.text}" if message.text else f"{username}:"
            # F10: stamp this turn (aligns this bypass site with _format_user_content_with_username);
            # the stamp rides at the front, ahead of any document summaries appended below.
            if config.enable_message_timestamps and message.metadata:
                base_text_with_username = stamp_content(
                    base_text_with_username, message.metadata.get("ts"),
                    message.metadata.get("user_timezone") or "UTC")

            # If we have documents, enhance the text with their labeled SUMMARIES
            # (full content never enters context — read_document covers depth)
            enhanced_text = base_text_with_username
            file_inputs = []
            if document_inputs:
                # A channel turn's summaries do not exist yet (they wait for the admission
                # estimate) and its trigger supplement is rendered by the assembler, from the
                # SAME helper, once they do.
                if not channel_turn:
                    enhanced_text = self._build_message_with_documents(base_text_with_username, document_inputs)
                # Native-eligible files additionally ride this turn as input_file parts:
                # PDFs so the model sees text + rendered pages (Phase D2), and F32
                # spreadsheets/CSVs so they auto-mount in the code-interpreter sandbox and
                # can actually be computed over. The mimetype MUST come from the document —
                # hard-coding application/pdf here would hand the API a CSV wearing a PDF
                # content type.
                for doc in document_inputs:
                    if doc.get("native") and doc.get("file_data_b64"):
                        mimetype = doc.get("mimetype") or "application/pdf"
                        file_inputs.append({
                            "type": "input_file",
                            "filename": doc.get("filename", "document.pdf"),
                            "file_data": f"data:{mimetype};base64,{doc['file_data_b64']}",
                        })

            # The files that failed, in the words the reply will be written from. DM/legacy only:
            # a channel turn's copy of this note rides the post-breakpoint trigger supplement,
            # rendered by the assembler from the same helper, and `user_content` is not what that
            # request is built from. Nothing was posted about these files, so this note is the
            # only thing standing between the user and an answer that talks around a file it
            # never saw.
            if failed_file_facts and not channel_turn:
                from message_processor.channel_request import failed_attachments_note
                enhanced_text += "\n" + failed_attachments_note(failed_file_facts)

            # T2-10: if the per-turn image cap dropped some earlier-batch images, say so — the
            # model must not answer as if it saw every image in the catch-up.
            if batched_images_omitted:
                enhanced_text += (
                    f"\n\n[Note: {batched_images_omitted} image(s) from earlier messages in this "
                    f"catch-up couldn't be attached — the per-message image limit was reached.]")

            user_content = self._build_user_content(enhanced_text, image_inputs, file_inputs)

            thread_key = f"{thread_state.channel_id}:{thread_state.thread_ts}"
            message_ts = message.metadata.get("ts") if message.metadata else None
            if channel_turn:
                # A notice this turn owes is prose in the thread, so the answer belongs with it —
                # which settles the destination. Settle it BEFORE the request is assembled, not
                # after [r3-3]: the first assembly pins the tool tuple and the suffix, so a
                # destination settled afterwards would leave the pinned request advertising
                # `set_reply_destination` and saying nothing about where the reply goes, while the
                # request actually sent carries `reply_destination=thread` and refuses that tool at
                # runtime.
                #
                # Settled unconditionally rather than on a confirmed send, because there is no send
                # yet. The cost if the notice then fails to post is a reply in the thread rather
                # than at top level.
                if prior_timeout_owed and turn is not None:
                    turn.settle_structural_thread()
                # Step 11: pin the turn's context and finalize its documents, BEFORE the request
                # is assembled (C-30). Nothing here measures or refuses: the request's size is the
                # context meter's question, answered by OpenAI's own count in the wrapper.
                await self._admit_channel_request(
                    message, client, turn, thread_state, thread_config, thinking_id,
                    stream=stream, steering=steering, image_inputs=image_inputs,
                    file_inputs=file_inputs, document_inputs=document_inputs,
                    batched_image_inputs=batched_image_inputs,
                    batched_images_omitted=batched_images_omitted,
                    failed_attachments=failed_file_facts)
                # The window exists. NOW the owed prose can be said: every fail-closed condition
                # that would have contradicted it is behind us, so these are promises the turn is
                # in a position to keep.
                if prior_timeout_owed:
                    await self._post_prior_timeout_notice(message, client, turn, thread_key)

            # F34: image generation and editing are TOOLS, so there is nothing left for a
            # pre-flight router to decide. The model sees uploaded images directly (they ride
            # the turn as input_image parts) and calls generate_image / create_image_asset /
            # edit_image in context — so it can generate an image AND compute a chart from real
            # data in the SAME turn, which a single-choice classifier made impossible. That
            # router is also what drew a chart with invented numbers when someone said "chart
            # this CSV": it had to guess "image request" before the model ever saw the data.
            #
            # Uploaded images still earn a durable visual description, but as a background side
            # effect — not by routing the whole turn through a vision handler. The image tools
            # claim the upload latch themselves (image_tools.py), so there is no latch to set
            # here either.
            # NOT gated on message.attachments: an image pasted as a LINK produces an image_input
            # with no attachment behind it, and that guard is why link-borne images never earned
            # a description. catalog_uploads reads the urls off the parts themselves.
            if image_inputs:
                self._schedule_async_call(image_catalog.catalog_uploads(
                    self, thread_key, image_inputs,
                    (message.metadata or {}).get("ts")))
            # [r5-2] The earlier queued messages' images, on a CHANNEL catch-up. The drain staged
            # them instead of describing them, because a description is a Responses call and this
            # turn was not admitted yet — here it is, past admission, at the same point the
            # trigger's own images are catalogued. Grouped per source message so each description
            # is still stored against the ts that actually carried the image.
            for carried_ts, carried_images in (message.metadata
                                               or {}).get("batched_catalog_uploads") or ():
                self._schedule_async_call(image_catalog.catalog_uploads(
                    self, thread_key, carried_images, carried_ts))

            response = await self._handle_text_response(
                user_content, thread_state, client, message, thinking_id, retry_count=0,
                artifacts_acc=turn_artifacts, turn=turn,
                channel_steering_text=channel_steering_text)

            # THE ACKNOWLEDGMENT OF LAST RESORT — one seam, covering every ending both handlers
            # have. Model-first delivery leans on the reply to carry the news about a file that
            # would not load, and several endings post no reply at all: a background job whose
            # status card owns the turn (the prompt forbids a preamble and both handlers discard
            # the model's text), an honored no_reply, a reaction-only answer, artifacts-only,
            # words that went to another thread. On any of those the failure would vanish
            # silently — the exact bug model-first delivery was supposed to fix, wearing a
            # different hat. So: by the end of the turn either visible reply text existed (and
            # the system prompt's obligation applies to it) or this card posts.
            #
            # Deliberately NOT conditioned on whether the reply mentioned the file. Parsing the
            # model's prose for an acknowledgment is a guess, and a wrong guess either
            # double-tells the user or tells them nothing.
            #
            # NOBODY ASKED, same as the all-failed branch above: on a channel turn we were never
            # summoned to, the model choosing silence is the whole answer, and a static card
            # posted behind it would put our plumbing into a room that did not ask for it.
            if failed_file_facts and not self._response_posted_text(response):
                if self._fail_closed_notice_warranted(message, channel_turn):
                    card_ts = await self._post_failed_files_card(
                        message, client, turn, unsupported_files, thread_state,
                        channel_turn=channel_turn)
                    # The card IS the acknowledgment here, so a card that did not land leaves
                    # someone who actually asked with nothing at all — the silence this seam
                    # exists to prevent. The all-failed branch above already hands main.py the
                    # notice text for a second attempt when its own card fails; this path was
                    # discarding the result instead. Same contract now: no card, hand back the
                    # words so the send gets one more shot.
                    if not card_ts and response is not None and not response.content:
                        response.content = self._build_failed_files_notice(unsupported_files)
                else:
                    self.log_info(
                        "Unsupported file(s) on an unaddressed channel turn in "
                        f"{thread_key} — nothing posted")

            # DEBUG: log conversation history after processing (with truncated content).
            # log_debug, not print — conversation content must not leak to stdout
            # unconditionally, and the json.dumps is only worth building at debug level.
            if self.logger.isEnabledFor(logging.DEBUG):
                import json
                truncated_messages = []
                for msg in thread_state.messages:
                    truncated_msg = msg.copy()
                    content = str(truncated_msg.get("content", ""))
                    if len(content) > 100:
                        truncated_msg["content"] = content[:100] + f"... [truncated {len(content) - 100} chars]"
                    truncated_messages.append(truncated_msg)
                self.log_debug("CONVERSATION HISTORY (TRUNCATED):\n" + json.dumps(truncated_messages, indent=2))
            
            elapsed = time.time() - request_start_time
            response_type = response.type if response else "None"
            
            # The thread's last accepted context measure, when there is one (CONTEXT_METER §3.3).
            token_info = _measure_note(thread_state, thread_config)

            # F38: the "📊 CONTEXT USAGE NOTIFICATION" box is gone. Compaction is a
            # behind-the-scenes function and the bot has no business narrating it — this
            # posted a public ASCII box of token counts and "tips" into the thread, where
            # everyone could see it, over a thing the user never asked about and cannot act
            # on. The model is still TOLD its history was summarized (the has_trimmed_messages
            # note in the system prompt); that is where the fact belongs.

            self.log_info("")
            self.log_info("="*100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: {response_type.upper()} | Time: {elapsed:.2f}s{token_info}")
            self.log_info("="*100)
            self.log_info("")
            reply_pending = _reply_text_pending(response)
            return response
            
        except TimeoutError as e:
            # Handle timeout errors gracefully without stack trace
            elapsed = time.time() - request_start_time
            token_info = _measure_note(locals().get("thread_state"),
                                            locals().get("thread_config"))

            # Get the operation type that timed out
            operation_type = getattr(e, 'operation_type', 'unknown')
            self.log_warning(f"Request timeout after {elapsed:.2f} seconds for thread {thread_key} (operation: {operation_type}): {e}")

            # Only a text turn is worth retrying. Image work is detached (the background job
            # is still running and posts on its own) and there is no classifier hop left to
            # re-run, so a single text retry with a shorter timeout is the whole recovery path.
            already_retried = getattr(e, 'already_retried', False)
            should_retry = operation_type == 'text_normal' and not already_retried

            if should_retry:
                # Mark as retry attempt to prevent infinite loops
                # ignore[attr-defined]: the flag is stamped ON the exception (read back via
                # getattr above), which TimeoutError does not declare.
                e.already_retried = True  # type: ignore[attr-defined]

                # Update status to show retry — never on a turn nobody addressed to us: that
                # status is the first half of the card this turn must not post.
                if (thinking_id and hasattr(client, 'update_message')
                        and self._error_card_warranted(message, channel_turn)):
                    retry_msg = "OpenAI is slow to respond. Retrying with shorter timeout..."
                    try:
                        self._update_status(client, message.channel_id, thinking_id, retry_msg, emoji="⏳", thread_id=message.thread_id)
                        self.log_debug("Updated thinking message to show retry attempt")
                    except Exception as update_error:
                        self.log_error(f"Failed to update thinking message for retry: {update_error}")

                self.log_info(f"Retrying {operation_type} operation with 60s timeout...")

                # F7: retry with the ORIGINAL multipart user_content, not enhanced_text.
                # enhanced_text is always in locals (a plain string built at :298), so the old
                # guard never fell through to user_content — image/file parts (folded into
                # user_content at :317) were silently dropped on every timeout retry.
                retry_content = user_content if 'user_content' in locals() else enhanced_text
                # F7: the first attempt appended this turn's user message to thread state
                # (text.py:361/376) before the API call timed out. Pop it before retrying so the
                # retry doesn't append a second copy and duplicate the user turn — mirrors the
                # context-length cleanup in text.py:612-613.
                #
                # DM/legacy only. A channel turn never appends its input here (the stream is the
                # input), so this pop would take somebody's actual last message off a reused or
                # pre-P2 ThreadState — a mutation of demoted state that nothing would replace.
                if (not channel_turn and thread_state.messages
                        and thread_state.messages[-1].get("role") == "user"):
                    thread_state.messages.pop()

                try:
                    response = await self._handle_text_response(
                        retry_content,
                        thread_state, client, message, thinking_id,
                        retry_count=1,
                        artifacts_acc=turn_artifacts, turn=turn,
                        # Same snapshot as the attempt that timed out — one responder turn.
                        channel_steering_text=channel_steering_text
                    )
                    self.log_info(f"Retry successful for {operation_type}")
                    reply_pending = _reply_text_pending(response)
                    return response

                except TimeoutError as retry_error:
                    self.log_warning(f"Retry also failed for {operation_type}: {retry_error}")
                    # Continue to error handling below
                except StaleSendSuppressed:
                    # The retry declined to post because the conversation moved on. Falling
                    # through to the timeout notice below would answer with an apology for a
                    # turn that had nothing to apologize for.
                    raise
                except Exception as retry_error:
                    self.log_error(f"Retry failed with unexpected error for {operation_type}: {retry_error}")
                    # Continue to error handling below

            self.log_info("")
            self.log_info("="*100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: TIMEOUT | Time: {elapsed:.2f}s{token_info}")
            self.log_info("="*100)
            self.log_info("")

            # NOBODY ASKED — the same rule as the fail-closed codes below: an OpenAI outage must
            # not post a card under every ambient channel message. The outcome is still recorded
            # (the REQUEST END above, `had_timeout` here); the status rewrite and the card are not.
            if not self._error_card_warranted(message, channel_turn):
                if 'thread_state' in locals() and thread_state:
                    thread_state.had_timeout = True
                self.log_info(f"Timeout on an unaddressed channel turn in {thread_key} — "
                              "outcome recorded, nothing posted")
                return Response(type="error", content=TIMEOUT_MESSAGE,
                                metadata={"suppress_error_post": True})

            # Update thinking message to show final timeout
            if thinking_id and hasattr(client, 'update_message'):
                try:
                    # Deliberately NOT routed through _update_status. That helper SCHEDULES the
                    # edit as a detached task, and a suppression raised inside one cannot reach
                    # this turn — it would be swallowed wherever stray task exceptions go. This
                    # notice is terminal ("stopped waiting"), so it is awaited directly with the
                    # lease, like the other terminal notices. The rendering matches what
                    # _update_status would have produced for these arguments.
                    await cast(Any, client).update_message(
                        message.channel_id, thinking_id,
                        f"{config.error_emoji} {TIMEOUT_STATUS}",
                        lease=getattr(turn, "send_lease", None),
                        surface="timeout_notice",
                        receipts=getattr(turn, "receipt_ledger", None),
                        receipt_kind="finalized",
                        receipt_class="system_notice")
                    self.log_debug("Updated thinking message to show timeout")
                except StaleSendSuppressed:
                    raise  # the conversation moved on; a "stopped waiting" notice is noise now
                except Exception as update_error:
                    self.log_error(f"Failed to update thinking message: {update_error}")

            # Mark thread as having a timeout for recovery
            if 'thread_state' in locals() and thread_state:
                thread_state.had_timeout = True

            error_message = TIMEOUT_MESSAGE

            return Response(
                type="error",
                content=error_message
            )
        except HistoryFetchError as e:
            # Slack wouldn't give us the thread transcript (rate-limited or hard API
            # error after retries). Since Phase S the platform IS the context — fail
            # the turn loudly rather than answering with amnesia (R1).
            self.log_error(f"History fetch failed for {thread_key}: {e}")
            elapsed = time.time() - request_start_time
            self.log_info("")
            self.log_info("=" * 100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: HISTORY_FETCH_FAILED | Time: {elapsed:.2f}s")
            self.log_info("=" * 100)
            self.log_info("")

            if turn is not None:
                turn.turn_error = "history_fetch_failed"

            history_notice = (
                f"{config.error_emoji} **Couldn't Load Conversation History**\n\n"
                "Slack didn't return this conversation's history (it may be busy or "
                "rate-limiting). Your message wasn't processed — please try again in a moment."
            )

            # THROTTLED is transient, and the bot owns the recovery (message_processor/
            # fail_cards.py): when somebody asked — addressed, or woken by the gate — main.py
            # posts one short note and re-runs this trigger itself once Slack lets up. Nobody is
            # told to try again. Unasked, it stays silent with no re-run, like its siblings.
            if isinstance(e, HistoryFetchThrottled):
                return self._throttled_response(message, channel_turn, thread_key,
                                                e.retry_after)

            # The fourth fail-closed code, and the same rule as its three siblings below: with
            # nobody for the card to be for, the outcome is recorded and nothing is said.
            if not self._fail_closed_notice_warranted(message, channel_turn):
                self.log_info(
                    "Fail-closed (history_fetch_failed) on an unaddressed channel turn in "
                    f"{thread_key} — outcome recorded, nothing posted")
                return Response(type="error", content=history_notice,
                                metadata={"suppress_error_post": True})

            if thinking_id and hasattr(client, 'update_message'):
                try:
                    await cast(Any, client).update_message(
                        message.channel_id, thinking_id,
                        f"{config.error_emoji} Couldn't load this conversation's history from Slack.",
                        lease=getattr(turn, "send_lease", None),
                        surface="history_error_notice",
                        receipts=getattr(turn, "receipt_ledger", None),
                        receipt_kind="finalized",
                        receipt_class="system_notice",
                    )
                except StaleSendSuppressed:
                    raise      # no notice, and the suppression is the record — see update_message
                except Exception:
                    pass

            return Response(type="error", content=history_notice)
        except ChannelStreamError as e:
            # The channel window could not be built, or could not be sent. Every branch here is
            # FAIL-CLOSED by design: the alternative is answering a room we cannot see, which
            # reads to everyone in it as a bot that has lost the thread of the conversation.
            #
            # Three distinct conditions, three distinct things worth saying. They differ in what
            # the user can do — wait, say less, or nothing at all — so a shared "something went
            # wrong" would withhold the only actionable part. `HistoryFetchError` is caught above,
            # before this, keeping the DM notice it has always had; its channel sibling
            # `StreamTimestampError` is NOT a Slack failure and must not borrow that notice.
            code, notice = self._channel_stream_failure(e)
            if turn is not None:
                turn.turn_error = code
            self.log_error(f"Channel stream unavailable for {thread_key} ({code}): {e}")
            # An origin read Slack THROTTLED is the same transient failure as a throttled
            # periphery read, and recovers the same way (message_processor/fail_cards.py).
            if getattr(e, "throttled", False) is True:
                return self._throttled_response(message, channel_turn, thread_key,
                                                getattr(e, "retry_after", None))
            elapsed = time.time() - request_start_time
            self.log_info("")
            self.log_info("=" * 100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: {code.upper()} | "
                          f"Time: {elapsed:.2f}s")
            self.log_info("=" * 100)
            self.log_info("")

            # NOBODY ASKED. On a channel turn nobody put to us — a gate wake on ambient traffic,
            # a thread we are merely a member of, or a peer bot that said our name — the card has
            # no audience: it interrupts a conversation we were not asked into to announce our own
            # plumbing, which is the exact interruption the participation model exists to prevent.
            # The OUTCOME is unchanged and still recorded — `turn.turn_error` above is what the
            # ledger's fail-closed code is read from, and the terminal is classified `error`
            # exactly as before; only the words are withheld. Returning here also skips the
            # status rewrite below, which is right for the same reason: main.py DELETES the
            # chrome of an error turn, so nothing is left standing (and these turns are
            # silence-capable, so they have no thinking surface to begin with).
            if not self._fail_closed_notice_warranted(message, channel_turn):
                self.log_info(
                    f"Fail-closed ({code}) on an unaddressed channel turn in {thread_key} — "
                    "outcome recorded, nothing posted")
                return Response(type="error", content=notice["message"],
                                metadata={"suppress_error_post": True})

            if thinking_id and hasattr(client, 'update_message'):
                try:
                    await cast(Any, client).update_message(
                        message.channel_id, thinking_id,
                        f"{config.error_emoji} {notice['status']}",
                        lease=getattr(turn, "send_lease", None),
                        surface="channel_stream_error_notice",
                        receipts=getattr(turn, "receipt_ledger", None),
                        receipt_kind="finalized",
                        receipt_class="system_notice",
                    )
                except StaleSendSuppressed:
                    raise      # the conversation moved on; the suppression is the record
                except Exception:
                    pass

            return Response(type="error", content=notice["message"])
        except StaleSendSuppressed:
            # A suppression that reached process_message's boundary is still control flow.
            # Converting it into an error Response here would put "something went wrong" in a
            # channel where nothing did — and would do it INSTEAD of the answer the guard
            # correctly withheld, which is the worst of both outcomes.
            raise
        except Exception as e:
            # Log full error details for non-timeout exceptions
            self.log_error(f"Error processing message: {e}", exc_info=True)
            elapsed = time.time() - request_start_time
            token_info = _measure_note(locals().get("thread_state"),
                                            locals().get("thread_config"))

            self.log_info("")
            self.log_info("="*100)
            self.log_info(f"REQUEST END | Thread: {thread_key} | Status: ERROR | Time: {elapsed:.2f}s{token_info}")
            self.log_info("="*100)
            self.log_info("")

            # Check if this is a timeout error that wasn't caught as TimeoutError
            error_str = str(e)
            error_type = type(e).__name__

            # Check for various timeout error types that weren't caught as TimeoutError
            if any(timeout_indicator in error_str.lower() or timeout_indicator in error_type.lower()
                   for timeout_indicator in ['timeout', 'readtimeout', 'connecttimeout']):
                # Nobody asked: record the timeout, post nothing (see the TimeoutError handler).
                if not self._error_card_warranted(message, channel_turn):
                    if 'thread_state' in locals() and thread_state:
                        thread_state.had_timeout = True
                    self.log_info(f"Timeout on an unaddressed channel turn in {thread_key} — "
                                  "outcome recorded, nothing posted")
                    return Response(type="error", content=TIMEOUT_MESSAGE,
                                    metadata={"suppress_error_post": True})
                # Update thinking message to show timeout
                if thinking_id and hasattr(client, 'update_message'):
                    timeout_msg = f"{config.error_emoji} {TIMEOUT_STATUS}"
                    try:
                        await cast(Any, client).update_message(
                            message.channel_id, thinking_id, timeout_msg,
                            lease=getattr(turn, "send_lease", None),
                            surface="timeout_notice",
                            receipts=getattr(turn, "receipt_ledger", None),
                            receipt_kind="finalized",
                            receipt_class="system_notice")
                    except StaleSendSuppressed:
                        raise  # the conversation moved on; a timeout notice would be noise
                    except Exception:
                        pass  # Don't let update failure affect error handling

                # Mark as timeout for recovery
                if 'thread_state' in locals() and thread_state:
                    thread_state.had_timeout = True

                # Timeout-specific error message
                error_message = TIMEOUT_MESSAGE
                self.log_warning(f"Request timeout (via string match) after {elapsed:.2f} seconds for thread {thread_key}")
            else:
                # Nobody asked: an outage at the provider must not put "Something Went Wrong"
                # under an ambient channel message. Recorded above; nothing is posted.
                if not self._error_card_warranted(message, channel_turn):
                    self.log_info(f"Error on an unaddressed channel turn in {thread_key} — "
                                  "outcome recorded, nothing posted")
                    return Response(type="error", content=self._turn_error_message(e, message),
                                    metadata={"suppress_error_post": True})
                # Update thinking message to show error
                if thinking_id and hasattr(client, 'update_message'):
                    error_msg = f"{config.error_emoji} Something went wrong. Try again."
                    try:
                        await cast(Any, client).update_message(
                            message.channel_id, thinking_id, error_msg,
                            lease=getattr(turn, "send_lease", None),
                            surface="error_notice",
                            receipts=getattr(turn, "receipt_ledger", None),
                            receipt_kind="finalized",
                            receipt_class="system_notice")
                    except StaleSendSuppressed:
                        raise  # "something went wrong" about a turn where nothing did
                    except Exception:
                        pass  # Don't let update failure affect error handling

                # Generic error message - keep it simple for users
                error_message = self._turn_error_message(e, message)

            return Response(
                type="error",
                content=error_message
            )
        finally:
            # A turn with nothing left to post is no longer a live reply attempt — cleared
            # BEFORE the drain and lock release await, so a stale older turn's reconsideration
            # doesn't defer to an answer that will never come.
            if send_lease is not None:
                # No early stand-down may cancel into this cleanup: the lock release below
                # must run, or every later message in the conversation queues forever.
                send_lease.ending = True
                if not reply_pending:
                    send_lease.responding = False
            # The turn is over: an accepted context measure at the threshold may now trigger the
            # after-turn compaction (CONTEXT_METER §3.7); later measures trigger as they land.
            meter = getattr(turn, "context_meter", None)
            if meter is not None:
                try:
                    meter.finish()
                except Exception as meter_error:  # noqa: BLE001
                    self.log_warning(f"Context meter finish failed for {thread_key}: {meter_error}")
            # Phase Q drain hook — runs while we STILL HOLD the lock so that (a) no new
            # message can jump ahead of the queued backlog and (b) stragglers arriving
            # during the linger enqueue (lock held) and join the same batch. Must never
            # prevent the lock release below.
            lock_released: "asyncio.Future[None]" = asyncio.get_running_loop().create_future()
            try:
                if send_lease is not None and send_lease.preempted_by is not None:
                    # Stood down by a follow-up queued HERE: this message rejoins the queue as its
                    # oldest member, so the catch-up answers it like any queued message (sources,
                    # files, obligations, ownership). A no-op when it was covered elsewhere.
                    self.thread_manager.requeue_superseded(
                        thread_key, message, send_lease.preempted_by)
                    if not history_ready:
                        # The catch-up rebuilds from Slack instead of trusting what the drain
                        # appends to a cold or half-built state.
                        self.thread_manager.mark_needs_refresh(thread_key)
                try:
                    await self._dispatch_pending_batch(
                        message, client, thread_key, lock_released,
                        coverage=committed_queue_coverage(turn),
                        turn_settled=getattr(turn, "settled", None))
                except Exception as drain_error:
                    self.log_error(f"Pending-queue drain failed for {thread_key}: {drain_error}", exc_info=True)
                    await self._notify_drain_failure(message, client, thread_key)
            finally:
                # Always release the thread lock — even on timeout, and even when a cancellation
                # lands in the drain above. Shielded, so a cancellation during the release itself
                # cannot leave the lock held. Started EAGERLY: it runs inline up to its first real
                # suspension (none, uncontended), so no message can queue between the drain's last
                # pending check and the unlock with nobody left to drain it. The catch-up starts
                # when the release is done (its done-callback), so a cancellation here cannot
                # strand the drained batch either.
                try:
                    release = asyncio.Task(self.thread_manager.release_thread_lock(
                        message.thread_id,
                        message.channel_id
                    ), loop=asyncio.get_running_loop(), eager_start=True)
                    def _lock_released(_release: "asyncio.Future[None]") -> None:
                        if not lock_released.done():
                            lock_released.set_result(None)
                    release.add_done_callback(_lock_released)
                    await asyncio.shield(release)
                except Exception as lock_error:
                    # Even if release fails, log it but don't crash
                    self.log_error(f"Error releasing thread lock for {thread_key}: {lock_error}", exc_info=True)
                    if not lock_released.done():
                        lock_released.set_result(None)   # a drained catch-up never waits forever

    async def _retire_covered_messages(self, finished_message: Message, thread_key: str,
                                       coverage: QueueCoverage) -> None:
        """Retire the queued messages the finished turn's reconsidered reply already answered
        (QueueCoverage): out of the queue before the pop, so they are never in dispatch and never
        counted into a catch-up batch. A DM's warm history already holds the covering reply, and
        appending a retired message after it would misorder the exchange (or duplicate one a
        rebuild already has), so a DM is flagged to rebuild from Slack instead; a channel always
        rebuilds from Slack."""
        retired = self.thread_manager.retire_covered_pending(thread_key, coverage.covered_ts)
        if not retired:
            return
        self.log_info(f"Retiring {len(retired)} queued message(s) on {thread_key}: the "
                      f"reconsidered reply {coverage.reply_ts} already answered them")
        for queued_msg in retired:
            participation_telemetry.queue_covered(
                getattr(queued_msg, "channel_id", None) or coverage.channel_id,
                thread_root_ts=coverage.thread_root_ts,
                source_ts=(queued_msg.metadata or {}).get("ts"),
                covering_trigger_ts=coverage.trigger_ts, reply_ts=coverage.reply_ts,
                cause="reconsideration",
                attempt_id=participation_telemetry.attempt_id_for(queued_msg))
        if TextHandlerMixin._turn_surface(finished_message) != SURFACE_CHANNEL:
            self.thread_manager.mark_needs_refresh(thread_key)

    @staticmethod
    def _turn_error_message(e: BaseException, message: Message) -> str:
        """The user-facing card for a turn that died with `e` (not a timeout).

        Log the actual error for debugging, but don't show technical details to the user.
        """
        error_details = str(e)

        # CONTEXT_METER §3.5 (OWNER-B): a request over the window means WE failed to manage the
        # context, so there is no size card — except proven irreducibility, where what is left
        # is the user's own content and the old copy is still the honest one.
        if isinstance(e, ContextIrreducible):
            return (f"{config.error_emoji} **Message Too Long**\n\nYour message is too long. "
                    "Please try a shorter request.")
        if isinstance(e, ContextOverLimit) or TextHandlerMixin._channel_request_too_large(e):
            return (f"{config.error_emoji} **Something Went Wrong**\n\nPlease try again. If "
                    "this keeps happening, try later.")

        # Check for common error types and provide user-friendly messages
        # IMPORTANT: Check MCP errors FIRST before generic "context" check (which would match "context7" server names)
        if "mcp server" in error_details.lower() and ("404" in error_details or "424" in error_details):
            error_message = f"{config.error_emoji} **MCP Connection Failed**\n\nCouldn't connect to one or more MCP servers. Please check your MCP configuration or try again later."
        elif "invalid_file" in error_details.lower():
            # A file the API refused to open. Naming it beats the generic card: the
            # bytes are still in Slack, so re-saving (or the sandbox) is a real fix.
            named = ", ".join(
                f"*{a.get('name')}*" for a in (message.attachments or [])
                if a.get("name"))
            which = f" ({named})" if named else ""
            error_message = (
                f"{config.error_emoji} **Couldn't Read That File**\n\n"
                f"One of the attached files{which} couldn't be opened — its contents "
                "don't match its file type. Re-saving it usually fixes it, or ask me "
                "to open it in the sandbox and convert it."
            )
        elif "patches after processing" in error_details.lower():
            # The vision API's own 400 for an image over its pixel budget ("requires N patches after
            # processing, exceeding the limit of 30000"). It used to fall into the old bare "limit"
            # substring test and tell the user OpenAI was busy — but waiting never fixes it.
            error_message = (
                f"{config.error_emoji} **Image Too Large**\n\nOne of the images is bigger than "
                "OpenAI can process (its pixel dimensions are over the limit). Upload a smaller "
                "version, or crop it into sections if the small text matters. Waiting won't fix this.")
        elif isinstance(e, openai.RateLimitError) or getattr(e, "status_code", None) == 429:
            # Real throttling, from the exception itself. Substrings lied both ways: "limit" caught
            # the patch 400 above, and "rate" matches "generate".
            error_message = f"{config.error_emoji} **Too Many Requests**\n\nOpenAI is busy. Please wait a minute and try again."
        elif (getattr(e, "status_code", None) == 503
              or (isinstance(e, openai.APIError)
                  and "currently overloaded" in error_details.lower())):
            # OpenAI's overload rejection, structurally like the 429 above. The text half is for
            # the STREAMING shape: the SDK raises a status-less `APIError` from the SSE error event
            # ("Our servers are currently overloaded…"), with no status code to read.
            error_message = (
                f"{config.error_emoji} **OpenAI Is Overloaded**\n\nOpenAI's servers are overloaded "
                "right now, so I couldn't answer. Please try again in a few minutes.")
        elif "api" in error_details.lower() or "openai" in error_details.lower():
            error_message = f"{config.error_emoji} **Service Issue**\n\nOpenAI is having problems. Please try again shortly."
        else:
            # Generic fallback
            error_message = f"{config.error_emoji} **Something Went Wrong**\n\nPlease try again. If this keeps happening, try later."
        return error_message

    @staticmethod
    def _fail_closed_notice_warranted(message: Message, channel_turn: bool) -> bool:
        """Is there anybody a fail-closed card would be FOR?

        Two questions, both answered from facts stamped at dispatch. Were we addressed — an
        @mention, a DM, our name in the text, a strict thread continuation, or a batch carrying a
        mention that already owed words? And is the author a person? A peer bot that says our name
        gets nothing: it cannot act on "try a smaller attachment", and a card posted at a bot is
        the first half of a loop.

        A DM never reaches the false branch (`channel_turn` is False there), so the notices a DM
        has always had are untouched by this.
        """
        if not channel_turn:
            return True
        return (routing_facts.addressed_wake(message)
                and not routing_facts.sender_is_bot(message))

    @classmethod
    def _error_card_warranted(cls, message: Message, channel_turn: bool) -> bool:
        """The generic error/timeout card's audience: everyone the fail-closed notice is for, plus
        any turn that OWES WORDS (`routing_facts.owes_words`: a DM, a real @mention, the
        engine-off name wake, or a batch that absorbed one). The second half is what keeps a
        queued human @mention's card when the batch's newest trigger is a bot — the notice rule
        alone would read only the bot author and hide it."""
        return (cls._fail_closed_notice_warranted(message, channel_turn)
                or routing_facts.owes_words(message))

    def _throttled_response(self, message: Message, channel_turn: bool, thread_key: str,
                            retry_after: Optional[float]) -> Response:
        """A fail-closed turn Slack THROTTLED. Somebody asked: main.py posts the note and the bot
        re-runs the trigger once Slack lets up. Nobody asked: silent, no re-run."""
        if not self._fail_card_warranted(message, channel_turn):
            self.log_info(
                f"Throttled fetch on an unaddressed channel turn in {thread_key} — outcome "
                "recorded, nothing posted, no re-run")
            return Response(type="error", content=fail_cards.TRANSIENT_NOTE,
                            metadata={"suppress_error_post": True})
        return Response(type="error", content=fail_cards.TRANSIENT_NOTE,
                        metadata={"fail_retry": {"retry_after": retry_after}})

    @staticmethod
    def _fail_card_warranted(message: Message, channel_turn: bool) -> bool:
        """The THROTTLED note's audience (owner decision, burst follow-ups C1): everyone the
        notice above is for, plus a person whose message the participation gate WOKE — the gate
        judged it wants an answer — and the bot's own re-run of such a message. Every other
        unaddressed failure stays silent, with no re-run."""
        if not channel_turn:
            return True
        meta = getattr(message, "metadata", None) or {}
        asked = (meta.get(routing_facts.GATE_WOKE) is True
                 or meta.get(fail_cards.FAIL_RETRY_RERUN) is True)
        return ((routing_facts.addressed_wake(message) or asked)
                and not routing_facts.sender_is_bot(message))

    @staticmethod
    def _channel_stream_failure(error: ChannelStreamError):
        """The error code and the honest user notice for one fail-closed channel condition.

        Honest means: say what we cannot do, say whether waiting helps, and do not invent a cause.
        None of these is "something went wrong" — each is a specific state the runtime is in.

        The INVENTORY is not among them any more (§2f): a channel whose sweep has not settled,
        or which has never been swept at all, answers from what it can reach and declares that
        in its horizon. Nothing about the thread index refuses a turn.
        """
        from message_processor.channel_stream import OriginFetchError, StreamTimestampError
        if isinstance(error, StreamTimestampError):
            # NOT a Slack problem, so it must not wear the Slack notice: a timestamp we cannot
            # parse means a record — in a payload or in one of our own rows — is malformed, and
            # retrying reads the same bad value. Saying "try again in a moment" would send the
            # user back for a second helping of the same failure.
            return "stream_data_invalid", {
                "status": "A timestamp in this channel's records doesn't parse.",
                "message": (f"{config.error_emoji} **Can't Place This Channel's History**\n\n"
                            "A timestamp in this channel's records doesn't parse, so I can't tell "
                            "which messages belong in view — and I won't answer from a picture "
                            "with an unexplained hole in it. Retrying won't clear this one; it "
                            "needs a fix on my side."),
            }
        if isinstance(error, OriginFetchError):
            # BRANCHED ON THE TYPE, never on the message. The origin thread is the conversation
            # the turn is actually in, so a partial one is not a smaller answer — it is a
            # different conversation. The periphery's own failures stay `history_fetch_failed`;
            # distinguishing them by inspecting an error string is what this type exists to
            # replace.
            return "origin_fetch_failed", {
                "status": "Couldn't read this thread completely.",
                "message": (f"{config.error_emoji} **Couldn't Read This Thread**\n\n"
                            "Slack didn't give me all of this thread, and I won't answer from "
                            "part of a conversation — the half I'm missing is as likely to be "
                            "the half that matters. Please try again in a moment."),
            }
        return "history_fetch_failed", {
            "status": "Couldn't load this channel from Slack.",
            "message": (f"{config.error_emoji} **Couldn't Load This Channel**\n\n"
                        "Slack didn't give me this channel's recent history, so I can't answer "
                        "from a complete picture. Please try again in a moment."),
        }

    # ------------------------------------------------------------------ channel turn (spec §3)

    async def _build_channel_turn_stream(self, message: Message, client: BaseClient, turn,
                                         h_pin, thread_config: dict, thread_state):
        """Steps 3-10: pin the capability profile, build the stream, ingest the origin's side state.

        Steps 4-9 belong to `build_channel_stream` (the index drain, the one sidecar
        transaction, the fetch, the serialization, the actor-tail reconcile). What is
        left here is what a turn knows and the stream builder does not: which capability profile
        and which tool schemas this build was made against, and where the origin thread's files
        and people should be registered afterwards.
        """
        from message_processor.channel_request import (capability_profile_hash,
                                                       origin_participants_from_slice,
                                                       origin_slice_messages, tool_schema_version)
        from message_processor.channel_stream import build_channel_stream
        from message_processor.utilities import reach_tools_for

        team_id = getattr(client, "self_team_id", None) or ""

        # NO DRAIN HERE. `prepare_channel_turn` owns it, alone: the split-phase build awaits that
        # phase to completion before any fetch exists, which makes "the drain precedes all Slack
        # I/O" structural rather than a convention two call sites have to keep. Draining here as
        # well was a second wait on the same watermark and a second place the turn could fail,
        # buying an ordering guarantee the builder already provides.
        registry = getattr(client, "tool_registry", None)
        # NO budgets are constructed here. The BUILDER owns the shared absolute deadline and
        # builds all three itself — constructing them out here is what produced three
        # independently started windows, and a turn that could spend three times its budget.
        result = await self._channel_stream_call(
            build_channel_stream, message, client, turn, h_pin, thread_config, registry,
            team_id=team_id, origin_root_ts=message.thread_id,
            reach_tools=reach_tools_for(),
            capability_profile_hash=capability_profile_hash,
            tool_schema_version=tool_schema_version)
        # THE CARRIER, not a bare stream: the two booleans and the three page counts went to the
        # telemetry emitter inside the builder, and everything downstream takes `.stream`.
        stream = result.stream
        turn.channel_stream = stream
        turn.stream_build_present = True
        # R3-2: the builder only REPORTS a stored thread summary that no longer matches its
        # thread; the turn is where it is acted on. Delete it (only if it is still the row that
        # was judged — R3-3), and the request the meter last measured is gone with it.
        if stream.pinned.summary_invalid and stream.pinned.origin_root_ts:
            from message_processor import channel_thread_summary
            try:
                await channel_thread_summary.invalidate_if_unchanged(
                    self.db, channel_thread_summary.thread_key(
                        message.channel_id, stream.pinned.origin_root_ts),
                    stream.pinned.summary_judged)
            except Exception as e:  # noqa: BLE001 — the thread already renders in full
                self.log_warning(f"Thread summary invalidation failed for {message.channel_id}: "
                                 f"{e}")
            thread_state.invalidate_measure()
        self.log_info(
            f"Channel stream for {message.channel_id}: {stream.message_count} message(s), "
            f"{stream.root_count} root(s), {stream.byte_count} bytes, "
            f"{stream.origin_count} origin message(s), H={stream.pinned.H}, "
            f"floor={stream.periphery_floor_ts or '(none)'}")

        # Step 10 — the origin thread's side state, from the pinned stream rather than a refetch.
        slice_messages = origin_slice_messages(stream, message.thread_id)
        actor_names = stream.pinned.actor_names
        await self.ingest_channel_origin_slice(
            thread_state, slice_messages, pinned_sidecars=stream.pinned.sidecars, db=self.db,
            actor_names=actor_names)
        turn.channel_origin_participants = origin_participants_from_slice(
            slice_messages, actor_names)
        return stream

    async def _channel_stream_call(self, build_channel_stream, message: Message,
                                   client: BaseClient, turn, h_pin, thread_config: dict,
                                   registry, *, team_id: str, origin_root_ts, reach_tools,
                                   capability_profile_hash, tool_schema_version):
        """The builder call itself, kept whole so the caller above stays readable."""
        return await build_channel_stream(
            client=client, db=self.db,
            team_id=team_id,
            channel_id=message.channel_id,
            h=h_pin.h, frontier=h_pin.frontier,
            # A BUILD INPUT, not a telemetry label: the origin thread is FETCHED, not selected
            # out of an existing window.
            origin_root_ts=origin_root_ts,
            # Frozen onto the pin so `serialize_stream` stays a pure function of it and the
            # horizon's reach clause names only tools this attempt actually exposes.
            reach_tools=reach_tools,
            capability_profile_hash=capability_profile_hash(thread_config),
            # The MCP manager is part of the effective tool surface, so the digest that claims to
            # identify this build's tools has to see it.
            tool_schema_version=tool_schema_version(registry, thread_config,
                                                    mcp_manager=getattr(self, "mcp_manager", None)),
            drain_timeout=getattr(config, "index_drain_timeout_seconds", None),
            barrier_context={"turn_id": getattr(turn, "turn_id", None),
                             "trigger_ts": (message.metadata or {}).get("ts")},
            # CV8 stream_render joins to its turn by these; the builder knows the window and the
            # hashes, and nothing else about whose turn it is. The origin root reaches the
            # emitter as the build input above — it is no longer passed twice under two names.
            turn_id=getattr(turn, "turn_id", None),
            trigger_ts=(message.metadata or {}).get("ts"),
            # §3.6: the trigger is never covered by a thread summary; the builder adds the newest
            # TOKEN_TRIM_MESSAGE_COUNT eligible origin messages to it.
            protected_ts=frozenset({str((message.metadata or {}).get("ts") or message.thread_id)}))

    async def _admit_channel_request(self, message: Message, client: BaseClient, turn,
                                     thread_state, thread_config: dict,
                                     thinking_id: Optional[str], *, stream, steering,
                                     image_inputs: list, file_inputs: list,
                                     document_inputs: list, batched_image_inputs: list,
                                     batched_images_omitted: int,
                                     failed_attachments: tuple = ()) -> None:
        """Step 11: pin the turn's context, then finalize its documents.

        Documents are finalized BEFORE the request is assembled (CONTEXT_METER C-30): their
        summaries are part of the request, so the handler's first assembly has to find them
        already written. Nothing here measures or refuses — the request's size is decided by
        OpenAI's own count, in the wrapper that sends it.

        A catch-up turn's carried documents are finalized here too [r5-2]: the queue drain that
        staged them could not summarize them, because it runs before this turn exists.
        """
        from message_processor.channel_request import (ChannelTurnContext, RequesterFacts,
                                                       canonical_files_from_stream,
                                                       cohort_sources_from_message,
                                                       merge_absent_source_files)

        meta = message.metadata or {}
        cohort = cohort_sources_from_message(message)
        canonical = merge_absent_source_files(
            canonical_files_from_stream(stream), cohort, message.channel_id)
        root_author = getattr(thread_state, "root_author", None)
        root_uid = root_author[0] if isinstance(root_author, (tuple, list)) and root_author else None
        num_members = None
        peek = getattr(client, "get_cached_channel_context", None)
        if callable(peek):
            try:
                num_members = (peek(message.channel_id) or {}).get("num_members")
            except Exception:  # noqa: BLE001 — a member count never costs a turn
                num_members = None

        ctx = ChannelTurnContext(
            stream=stream,
            steering=steering,
            thread_config=thread_config,
            channel_id=message.channel_id,
            team_id=getattr(client, "self_team_id", None) or "",
            trigger_ts=meta.get("ts"),
            origin_thread_ts=message.thread_id,
            trigger_text=message.text or "",
            trigger_attachment_names=tuple(
                str(a.get("name") or a.get("filename") or "")
                for a in (message.attachments or []) if a),
            failed_attachments=tuple((str(name), str(reason))
                                     for name, reason in (failed_attachments or ()) if name),
            image_parts=tuple(image_inputs or ()),
            file_parts=tuple(file_inputs or ()),
            document_inputs=tuple(document_inputs or ()),
            batched_image_parts=tuple(batched_image_inputs or ()),
            batched_images_omitted=int(batched_images_omitted or 0),
            cohort_sources=cohort,
            canonical_files=canonical,
            origin_participants=dict(getattr(turn, "channel_origin_participants", None) or {}),
            requester=RequesterFacts(
                user_id=message.user_id,
                real_name=meta.get("user_real_name") or meta.get("username"),
                email=meta.get("user_email"),
                timezone=meta.get("user_timezone") or "UTC",
                tz_label=meta.get("user_tz_label"),
                sender_type=meta.get("sender_type"),
                is_root_author=(None if not root_uid or not message.user_id
                                else message.user_id == root_uid)),
            channel_info=await self._build_channel_info(client, message.channel_id),
            num_members=num_members,
            wake_source=meta.get("wake_source"),
            queued_batch_size=meta.get("queued_batch_size"),
        )
        turn.channel_turn_context = ctx

        await self.finalize_deferred_documents(
            list(document_inputs or []), client, message, thinking_id,
            # CV8: attach-time summarization is a Responses call on this turn, so it needs the
            # turn's attempt sink or "one model_response per attempt" is false for it.
            turn=turn,
        )
        # [r5-2] And the documents an earlier queued message brought, which the drain staged rather
        # than summarizing. They are not in this request; what they are here for is the ledger row
        # that makes read_document/mount_file able to reach them.
        carried_documents = (message.metadata or {}).get("batched_deferred_documents") or []
        if carried_documents:
            await self.finalize_deferred_documents(
                list(carried_documents), client, message, thinking_id, turn=turn)

    @staticmethod
    def _response_posted_text(response: Optional[Response]) -> bool:
        """Did this turn put visible WORDS in the room?

        The same derivation main.py uses to decide whether a turn counts as a reply, INCLUDING
        its `interrupted` exception, and for main.py's own stated reason: a cut-off streaming
        attempt that could not be deleted overwrites its partial with "I got cut off partway
        through that answer" and returns `posted: True` with empty content — `posted` is True
        only because a Slack surface exists to carry the notice, not because an answer reached
        anyone. Reading that as words would suppress the fallback card deterministically, on the
        one ending where the user has been told the least.

        Everything else stays conservative-false (image and audio Responses, errors): a spurious
        card is a small cost, and a swallowed failure is the bug this whole seam exists to stop.
        """
        if response is None or response.type != "text":
            return False
        meta = response.metadata or {}
        if meta.get("interrupted"):
            return False
        posted = meta.get("posted")
        if posted is None:
            posted = bool(meta.get("streamed") or (response.content or "").strip())
        return bool(posted)

    async def _post_failed_files_card(self, message: Message, client: BaseClient, turn,
                                      unsupported_files: list, thread_state, *,
                                      channel_turn: bool) -> Optional[str]:
        """The static failed-files card, posted as the FALLBACK the model could not carry.

        Two callers, one obligation: the all-failed turn (no model call is ever made, so there is
        nothing else that could speak) and the post-model seam (the turn ended without words).

        DESTINATION is resolved the way main.py resolves a real reply's — `resolve_reply_target`,
        which returns None for a turn that chose to answer at channel top level. Hard-coding
        `message.thread_id` put the card in the thread of a turn that had chosen the channel, and
        then settled the turn structurally to that thread, dragging every artifact after it into
        a place the model had explicitly declined.

        Recording follows DELIVERY, never precedes it — the prior-timeout notice's rule. The
        assistant-side write claims "the user has been told", so only a ts back from Slack earns
        it; a swallowed SlackApiError returns None and writes nothing. DM/legacy only, as ever:
        a channel turn's transcript is Slack, which already has this message.

        Returns the ts, or None if nothing landed.
        """
        text = self._build_failed_files_notice(unsupported_files)
        reply_target = (turn.resolve_reply_target(message) if turn is not None
                        else message.thread_id)
        try:
            notice_ts = await cast(Any, client).send_message(
                channel_id=message.channel_id,
                text=text,
                thread_id=reply_target,
                lease=getattr(turn, "send_lease", None),
                surface="failed_files_notice",
                receipts=getattr(turn, "receipt_ledger", None),
                receipt_class="system_notice",
            )
        except StaleSendSuppressed as suppressed:
            # The guard declined it because the conversation moved on. CONSUMED here rather than
            # re-raised: this runs at the END of a turn that may already have answered, and
            # turning a finished turn into a suppression at process_message's boundary would
            # discard that answer over a notice. Consumed means ACCOUNTED (§5 single-owner rule) —
            # the row is emitted here and the exception marked, so nothing counts it twice and no
            # suppression goes unrecorded, which is the one outcome that leaves a working guard
            # indistinguishable from a broken one.
            suppressed.telemetry_recorded = True
            participation_telemetry.stale_send(
                message.channel_id, (message.metadata or {}).get("ts"),
                turn_id=getattr(turn, "turn_id", None),
                last_seen_ts=suppressed.last_seen_ts,
                observed_latest_ts=suppressed.observed_latest_ts,
                scope=suppressed.scope[0] if suppressed.scope else None,
                surface=suppressed.surface)
            self.log_warning("Failed-files card suppressed by the stale-send guard; nobody was "
                             "told the attachments failed")
            return None
        except Exception as notice_err:  # noqa: BLE001 — never fail the turn over the notice
            self.log_warning(f"Failed to post the failed-files card: {notice_err}")
            return None
        if not notice_ts:
            self.log_warning("Failed-files card did not post; nobody was told the attachments "
                             "failed")
            return None
        # A notice that LANDED is a visible surface, so the answer belongs with it — but only
        # when "with it" means the thread. A card posted at channel top level settles nothing
        # about threading; all that is true there is that a surface now exists, which is what
        # `lock_destination` says and all main.py claims when it posts a top-level reply.
        if turn is not None:
            if reply_target is not None:
                turn.settle_structural_thread()
            else:
                turn.lock_destination()
        if not channel_turn:
            self._add_message_with_token_management(
                thread_state, "assistant", text, db=self.db,
                thread_key=f"{thread_state.channel_id}:{thread_state.thread_ts}")
        return notice_ts

    async def _post_prior_timeout_notice(self, message: Message, client: BaseClient, turn,
                                         thread_key: str) -> None:
        """"My last answer never finished" — the recovery notice, wherever the caller runs it.

        GUARDED like any first surface. This notice is the turn's first visible words and real work
        follows it, so without the lease a newer message could leave "picking up from here" sitting
        alone in the thread. Notices were never exempt: the exemption is for CHROME (a thinking
        bubble), and this is prose.
        """
        notice_ts = await cast(Any, client).send_message(
            channel_id=message.channel_id,
            text="⚠️ Heads up — my last answer in this thread never finished. Picking up from here.",
            thread_id=message.thread_id,
            lease=getattr(turn, "send_lease", None),
            surface="prior_timeout_notice",
            receipts=getattr(turn, "receipt_ledger", None),
            receipt_class="system_notice",
        )
        # A notice that LANDED is a visible surface in the thread, so the answer belongs with it —
        # settle the destination there. Only on a confirmed send: send_message swallows
        # SlackApiError and returns None, and settling on a notice nobody saw would silently
        # withhold the destination choice and force the reply into a thread for no reason the user
        # could observe.
        if notice_ts and turn is not None:
            turn.settle_structural_thread()
        if notice_ts:
            self.log_info(f"Notified user about previous timeout in thread {thread_key}")
        else:
            # send_message swallows SlackApiError and returns None. Logging the send as a
            # notification hid the one path where the user is told nothing at all [r4-7].
            self.log_warning(f"Prior-timeout notice for thread {thread_key} did not post; the turn "
                             "continues, but nobody was told the last answer never finished")

    async def _notify_drain_failure(self, message: Message, client: BaseClient, thread_key: str):
        """Queued messages were silently accepted — their senders must not get
        silence when the catch-up turn dies. Flag a transcript refetch so context
        recovers, and tell the thread to re-send (both best-effort)."""
        try:
            self.thread_manager.mark_needs_refresh(thread_key)
        except Exception:
            pass
        try:
            await client.send_message_async(
                message.channel_id, message.thread_id,
                "⚠️ I hit an error catching up on the last few messages — please re-send.",
                receipt_kind="finalized",
                receipt_class="system_notice",
            )
        except Exception as notify_error:
            self.log_error(f"Failed to post drain-failure notice for {thread_key}: {notify_error}")

    @staticmethod
    def _failed_file_reasons(unsupported_files: list) -> tuple:
        """The same failures `_build_failed_files_notice` distinguishes, as (name, reason)
        pairs for the MODEL rather than a card for the user.

        Reasons are verb phrases so a renderer can write "{name} {reason}" and get a sentence.
        Substance is the whole point: the reply is now the only place the user hears about these
        files, and "budget.numbers failed" cannot be turned into a useful sentence while
        "budget.numbers is too large (60.0MB, max 50.0MB)" can. Kept beside the card builder so
        the two never drift into telling different stories about the same file.
        """
        from message_processor.ingestion.image_validation import rejection_text

        def _mb(n: Any) -> str:
            return f"{n / (1024 * 1024):.1f}MB" if isinstance(n, (int, float)) else "?"

        pairs = []
        for f in unsupported_files or []:
            name = str(f.get("name") or "")
            if not name:
                continue
            if f.get("too_large"):
                reason = (f"is too large ({_mb(f.get('size_bytes'))}, "
                          f"max {_mb(f.get('limit_bytes'))})")
            elif f.get("error") == "download_failed":
                reason = "could not be downloaded — re-uploading it may work"
            elif f.get("error") == "extraction_failed":
                reason = (f"could not be read ({f.get('detail') or 'extraction failed'}) — "
                          "the bytes are still there, so mount_file it and convert it in the "
                          "sandbox (LibreOffice is available there)")
            elif f.get("reason"):
                # An image we FETCHED and then turned away (F50) says exactly what was wrong;
                # the generic explainer would print "GIF is supported" under a rejected GIF.
                reason = rejection_text(f.get("reason"))
            else:
                reason = f"is an unsupported file type ({f.get('mimetype') or 'unknown type'})"
            pairs.append((name, reason))
        return tuple(pairs)

    @staticmethod
    def _build_failed_files_notice(unsupported_files: list) -> str:
        """The static failure card, now a FALLBACK rather than the default.

        A mixed turn's failures go to the model instead (`_failed_file_reasons`) and come back as
        one reply in the bot's own voice. This text posts only where no reply carries the news:
        an all-failed turn (no model call at all) or a turn that ended without words.

        Each failure gets its own thing worth saying. Oversized documents
        (fix-a1's `too_large` flag) get an honest size-vs-limit line — routing them through the
        download bucket read "Couldn't Download — try re-uploading", which is misleading advice
        for a file that arrived fine and was simply too big. Download failures get their own
        actionable line (re-upload). Images we FETCHED and then turned away (F50) carry a
        `reason` and get told exactly what was wrong with them — routing those through the
        generic explainer below would print "GIF is supported" underneath a rejected animated
        GIF, which is worse than saying nothing. A document of a SUPPORTED type whose contents
        could not be parsed (a fake .xlsx, a corrupt .docx) gets its own line too — the
        supported-formats explainer would list .xlsx as supported directly under a failed
        .xlsx. Everything else keeps that explainer.
        """
        too_large = [f for f in unsupported_files if f.get('too_large')]
        download_failures = [f for f in unsupported_files
                             if not f.get('too_large') and f.get('error') == 'download_failed']
        unreadable_docs = [f for f in unsupported_files
                           if not f.get('too_large') and f.get('error') == 'extraction_failed']
        rejected_images = [f for f in unsupported_files
                           if not f.get('too_large')
                           and f.get('error') not in ('download_failed', 'extraction_failed')
                           and f.get('reason')]
        truly_unsupported = [f for f in unsupported_files
                             if not f.get('too_large')
                             and f.get('error') not in ('download_failed', 'extraction_failed')
                             and not f.get('reason')]

        def _mb(n):
            return f"{n / (1024 * 1024):.1f}MB" if isinstance(n, (int, float)) else "?"

        sections = []
        if too_large:
            lines = "\n".join(
                f"*{f['name']}* is too large ({_mb(f.get('size_bytes'))}, "
                f"max {_mb(f.get('limit_bytes'))})"
                for f in too_large)
            sections.append("⚠️ *File Too Large*\n\n" + lines)
        if download_failures:
            failed_str = ", ".join(f"*{f['name']}*" for f in download_failures)
            sections.append(
                "⚠️ *Couldn't Download File*\n\n"
                f"I couldn't download {failed_str} — try re-uploading."
            )
        if unreadable_docs:
            lines = "\n".join(f"*{f['name']}*" for f in unreadable_docs)
            sections.append(
                "⚠️ *Couldn't Read File*\n\n" + lines + "\n\n"
                "The contents don't match the file type — it may be damaged, or saved in a "
                "different format than its name suggests. Re-saving it usually fixes it, or "
                "ask me to open it in the sandbox and convert it."
            )
        if rejected_images:
            from message_processor.ingestion.image_validation import rejection_text
            lines = "\n".join(f"*{f['name']}* {rejection_text(f.get('reason'))}"
                              for f in rejected_images)
            sections.append("⚠️ *Couldn't Read Image*\n\n" + lines)
        if truly_unsupported:
            types_str = ", ".join(sorted({f['mimetype'] for f in truly_unsupported}))
            unsup_str = ", ".join(f"*{f['name']}*" for f in truly_unsupported)
            section = "⚠️ *Unsupported File Type*\n\n"
            section += f"I noticed you uploaded: {unsup_str}\n\n"
            section += f"*File type(s):* `{types_str}`\n\n"
            section += "───────────────\n"
            section += "*Currently supported:*\n"
            section += "• Images (JPEG, PNG, GIF, WebP)\n"
            # Generated from the handler's own table so this list can't lie. The set is
            # now large (dozens of code/config/text extensions), so we surface the common
            # ones and honestly summarize the tail as "and N more" rather than dumping all.
            from message_processor.ingestion.document_handler import DOCUMENT_EXTENSIONS
            common = ["PDF", "DOCX", "XLSX", "CSV", "TSV", "PPTX", "TXT", "MD", "JSON", "RTF"]
            shown = [t for t in common if f".{t.lower()}" in DOCUMENT_EXTENSIONS]
            remaining = len(DOCUMENT_EXTENSIONS) - len(shown)
            doc_types = ", ".join(shown)
            if remaining > 0:
                doc_types += f", and {remaining} more"
            section += f"• Documents ({doc_types})\n\n"
            section += "_Support for additional file types may be added in the future._"
            sections.append(section)
        return "\n\n".join(sections)

    async def _dispatch_pending_batch(self, finished_message: Message, client: BaseClient, thread_key: str,
                                      lock_released: Optional["asyncio.Future[None]"] = None,
                                      coverage: Optional[QueueCoverage] = None,
                                      turn_settled: Optional["asyncio.Future[None]"] = None):
        """Phase Q: after a turn finishes (lock still held), drain the conversation's
        pending queue into ONE batched catch-up turn and re-dispatch it through the
        normal message pipeline.

        Mechanics:
        - Linger QUEUE_DRAIN_LINGER_SECONDS while still holding the lock: stragglers
          arriving now enqueue (the lock is held) and are included in the pop below.
        - Pop up to QUEUE_MAX_BATCH messages atomically. All but the last are appended
          to thread state individually (attributed, ts-stamped) so history is correct
          and the model answers the combined content. The LAST message becomes the
          trigger for the re-dispatched turn (its ts/attachments drive ToolContext and
          reactions — a documented simplification: attachments on earlier batch messages
          are represented in text only until a rebuild).
        - The re-dispatch is a background task through client.message_handler (the
          same entry Slack events use), so the batch turn gets the full normal flow:
          thinking indicator, streaming, footer, participation stats. It starts after
          this turn releases the lock (`lock_released`, resolved by the release); if a
          brand-new message wins the lock race first, the batch trigger simply
          re-enqueues — nothing is ever lost.
        - `turn_settled` (the finished turn's `TurnRuntime.settled`; None for a caller that does
          not go through main.py) rides on the trigger: a channel catch-up is admitted at once,
          but waits on it before it pins H (process_message).
        - Messages left beyond QUEUE_MAX_BATCH drain on the following turn via this
          same hook (loop-until-empty is emergent, no dedicated loop needed).
        - `coverage` (the finished turn's committed QueueCoverage): after the linger and before
          the pop, queued plain-text messages its reconsidered reply already answered are
          retired from the whole queue; the survivors drain as above, and none means no catch-up.
        """
        manager = self.thread_manager
        if manager.pending_count(thread_key) == 0:
            return

        linger = max(0.0, float(getattr(config, "queue_drain_linger_seconds", 1.0)))
        if linger:
            await asyncio.sleep(linger)

        if coverage is not None:
            await self._retire_covered_messages(finished_message, thread_key, coverage)

        batch = manager.pop_pending_batch(thread_key, int(getattr(config, "queue_max_batch", 10)))
        if not batch:
            return
        # The popped messages are owned by this drain until the catch-up is admitted (R3-1): a
        # stale older turn's reconsideration must not answer them in the meantime. Every way
        # out below that is NOT a scheduled catch-up releases them.
        try:

            # F52 double-answer fix (queue-drop backstop): drop a queued PRE-EDIT participation
            # dispatch whose message was since edited and handled by the edit path. Such a dispatch
            # slipped into the busy queue before the engine supersession landed; carried forward it
            # RE-RUNS the gate on stale text and posts a duplicate (live 2026-07-16). It is identified
            # by being gate-routed for a ts the edit path registered, WITHOUT the surviving edit's
            # marker (the edit's own engine re-dispatch carries it and is kept). Addressed
            # (app_mention/DM) turns and ordinary different messages are not gate-routed and are
            # never touched; a genuinely different queued message has a different ts.
            marker_getter = getattr(client, "edit_dispatch_marker", None)
            if callable(marker_getter):
                kept = []
                for queued_msg in batch:
                    try:
                        meta = queued_msg.metadata or {}
                        ts = meta.get("ts")
                        if meta.get("gate_required") and ts is not None:
                            surviving = marker_getter(queued_msg.channel_id, ts)
                            if surviving is not None and meta.get("edit_reply_marker") != surviving:
                                self.log_info(
                                    f"Dropping stale pre-edit participation dispatch (ts={ts}) "
                                    f"superseded by an edit on {thread_key}")
                                manager.end_dispatch([queued_msg])
                                continue
                    except Exception as drop_err:  # noqa: BLE001 — never let the check lose a message
                        self.log_warning(f"Edit-stale drop check failed: {drop_err}")
                    kept.append(queued_msg)
                batch = kept
                if not batch:
                    return

            handler = getattr(client, "message_handler", None)
            if handler is None:
                # No re-dispatch path (exotic client) — the messages exist in Slack;
                # flag a transcript refetch so the next turn recovers them in context.
                manager.mark_needs_refresh(thread_key)
                self.log_warning(f"No message_handler to drain {len(batch)} queued message(s) on {thread_key}")
                manager.end_dispatch(batch)
                return

            trigger = batch[-1]
            # The batch members whose turns this one is about to absorb. Each closed its own gate
            # attempt with `queued`, and until now nothing said WHICH later turn covered them — the
            # trigger is linked by parent_attempt_id (it is re-gated as the same Message), the rest
            # were simply folded in and lost. Staged here, where the sources are known, and written
            # by the successor turn, which alone knows what it became.
            #
            # A member may ALSO be carrying sources it inherited from an earlier drain and never
            # answered (it was queued again before its turn ran). Those travel with it: an ungated
            # member mints no attempt, so if its inheritance stopped here nothing downstream could
            # ever say who covered those messages.
            absorbed = []
            for absorbed_msg in batch[:-1]:
                absorbed.extend(participation_telemetry.take_staged_links(absorbed_msg))
                attempt_id = participation_telemetry.attempt_id_for(absorbed_msg)
                if attempt_id:
                    absorbed.append(attempt_id)
            participation_telemetry.stage_queue_links(trigger, absorbed)
            # THE BATCH ITSELF, as typed sources for the trigger's gate. Without this the redispatch
            # gate sees one message and decides for all of them, so a no-wake throws away everything
            # that queued behind it — messages that are in Slack, and now in this thread's state, but
            # that nobody ever answers. The gate should judge the batch it is actually standing in
            # front of.
            #
            # And if any of them had ALREADY earned a turn, there is nothing left to judge: the
            # requirement is cleared and the responder decides what to say. (Both matter — the first
            # covers ambient messages nobody has ruled on, the second covers an @mention that had the
            # bad luck to queue behind one.)
            from .participation import source_from_message
            if routing_facts.absorb_owed_answer(trigger, batch[:-1]):
                # This turn is an ungated route now, so the trigger must stop carrying the attempt
                # from its earlier gated pass — that attempt is CLOSED, and left in place it would
                # attribute this turn's reactions to it and swallow this turn's terminal event
                # entirely. The detached id joins the absorbed sources so it still says what became
                # of it.
                detached = participation_telemetry.detach_attempt(trigger)
                if detached:
                    participation_telemetry.stage_queue_links(trigger, [detached])
            if isinstance(trigger.metadata, dict) and len(batch) > 1:
                trigger.metadata["carried_gate_sources"] = tuple(
                    source
                    for m in batch[:-1]
                    for source in (*((m.metadata or {}).get("gate_sources") or ()),
                                   *((m.metadata or {}).get("carried_gate_sources") or ()))
                ) + tuple(source_from_message(m) for m in batch[:-1])
            # T2-10: earlier messages' image parts + attachment failures are collected here and
            # carried to the trigger turn — images so the model can actually SEE them (not just
            # their catalogued description), failures so a dropped file is acknowledged.
            batched_image_inputs: list = []
            batched_unsupported_files: list = []
            # [r5-2] A CHANNEL catch-up may not spend a single Responses call before its turn is
            # admitted, and BOTH of the batch's attachment side effects are Responses calls: the
            # document summary and the image description. So on a channel batch they are staged here
            # and carried into the admitted turn, which runs them once the request has been measured
            # and accepted. A DM has no admission step, so it keeps running both inline, verbatim.
            channel_batch = TextHandlerMixin._turn_surface(finished_message) == SURFACE_CHANNEL
            batched_deferred_documents: list = []
            batched_catalog_groups: list = []
            # A member that was itself a catch-up trigger (requeued after a stand-down) carries
            # what ITS drain absorbed: forwarded, or a second stand-down would drop it.
            # The DM history entries this drain appends, kept on the trigger too: a refetch that
            # replaces warm state with a Slack snapshot still missing them must not lose them.
            batched_history: list = []
            for member in batch[:-1]:
                inherited = member.metadata or {}
                batched_image_inputs.extend(inherited.get("batched_image_inputs") or ())
                batched_unsupported_files.extend(inherited.get("batched_unsupported_files") or ())
                batched_history.extend(inherited.get("batched_history") or ())
            if len(batch) > 1:
                # Append the earlier messages to warm state now (we hold the lock, the
                # state is current). The trigger message is NOT appended — its own turn
                # does that, exactly like any normal message.
                thread_state = await manager.get_thread_async(
                    finished_message.thread_id, finished_message.channel_id
                )
                if thread_state is not None:
                    # F10: earlier batch messages' attachments used to be dropped — only text was
                    # appended, so their DOCUMENTS got no save_document row and were unreachable by
                    # read_document/mount_file (and their images rode only ambient dual-write). Resolve
                    # the per-thread code-interpreter setting once, and ONLY when some earlier message
                    # actually carries attachments (the common no-attachment batch stays cheap), so the
                    # attachment pipeline below makes the same native-vs-local call the trigger would.
                    batch_ci_enabled = None
                    if any(qm.attachments for qm in batch[:-1]):
                        batch_thread_config = await config.get_thread_config_async(
                            overrides=thread_state.config_overrides,
                            user_id=finished_message.user_id,
                            db=self.db,
                            channel_id=finished_message.channel_id,
                            channel_turn=channel_batch,
                        )
                        batch_ci_enabled = batch_thread_config.get(
                            'enable_code_interpreter', config.enable_code_interpreter)
                    for queued_msg in batch[:-1]:
                        try:
                            content = self._format_user_content_with_username(queued_msg.text or "", queued_msg)
                            # F10: run the SAME attachment pipeline the trigger turn runs, keyed on this
                            # message's own ts so documents persist under the right source and images are
                            # catalogued. Fold the document summaries into this message's appended content
                            # so the model sees them in context too (the trigger's enhanced_text pattern).
                            if queued_msg.attachments:
                                q_image_inputs, q_document_inputs, q_unsupported = await self._process_attachments(
                                    queued_msg, client,
                                    code_interpreter_enabled=batch_ci_enabled,
                                    defer_document_summaries=channel_batch)
                                if q_document_inputs:
                                    if channel_batch:
                                        # Staged, not summarized [r5-2]. The fold is skipped with it:
                                        # what it would render now is an excerpt (there is no summary
                                        # yet), into ThreadState.messages — a list the channel request
                                        # never sends. The document's real destination is its ledger
                                        # row, and that is written when the turn finalizes it.
                                        batched_deferred_documents.extend(q_document_inputs)
                                    else:
                                        content = self._build_message_with_documents(content, q_document_inputs)
                                if q_image_inputs:
                                    # Catalogue a durable description AND carry the raw parts to the
                                    # trigger turn so the model actually sees the images (T2-10).
                                    if channel_batch:
                                        batched_catalog_groups.append(
                                            ((queued_msg.metadata or {}).get("ts"),
                                             list(q_image_inputs)))
                                    else:
                                        self._schedule_async_call(image_catalog.catalog_uploads(
                                            self, thread_key, q_image_inputs,
                                            (queued_msg.metadata or {}).get("ts")))
                                    batched_image_inputs.extend(q_image_inputs)
                                if q_unsupported:
                                    batched_unsupported_files.extend(q_unsupported)
                            self._add_message_with_token_management(
                                thread_state, "user", content,
                                db=self.db, thread_key=thread_key,
                                message_ts=(queued_msg.metadata or {}).get("ts"),
                            )
                            if not channel_batch:
                                batched_history.append(
                                    ((queued_msg.metadata or {}).get("ts"), content))
                        except Exception as append_error:
                            self.log_warning(f"Failed to append queued message to state: {append_error}")
            # Mark the trigger so the UI can show a catch-up status for multi-message batches.
            if trigger.metadata is None:
                trigger.metadata = {}
            trigger.metadata["queued_batch_size"] = len(batch)
            # This redispatch IS a coalescing window that already closed: the linger above held the lock
            # while stragglers piled in, and the pop took every one of them. Waiting the participation
            # debounce again on the far side coalesces nothing and delays a batch that has been waiting
            # since before the previous turn ended, so the gate skips its sleep for this turn. Explicit
            # rather than inferred from `carried_gate_sources`, which is stamped only for a batch of
            # more than one and would leave the single-message drain paying the full debounce for
            # nothing. Stamped here, where the trigger's metadata is guaranteed to exist.
            trigger.metadata["queue_drained"] = True
            # The turn this batch queued behind, for the wait before the catch-up pins H. One left
            # by an earlier drain names a turn this one no longer follows.
            trigger.metadata.pop("prior_turn_settled", None)
            if turn_settled is not None:
                trigger.metadata["prior_turn_settled"] = turn_settled
            # T2-10: hand the trigger turn the earlier messages' image parts and attachment failures.
            # process_message folds the images into this turn's multipart content (respecting the
            # per-turn cap) and routes the failures through the failed-files notice.
            if batched_image_inputs:
                trigger.metadata["batched_image_inputs"] = batched_image_inputs
            if batched_unsupported_files:
                trigger.metadata["batched_unsupported_files"] = batched_unsupported_files
            if batched_history:
                # A requeued trigger keeps what its earlier drain saved (by ts, in ts order).
                merged = {ts: content for ts, content in reversed(
                    [*(trigger.metadata.get("batched_history") or ()), *batched_history])}
                trigger.metadata["batched_history"] = sorted(
                    merged.items(), key=lambda item: ts_key(item[0]))
            # [r5-2] The two Responses calls this drain refused to make. The catch-up turn runs them
            # once its request has been admitted; if admission refuses it, they never run at all —
            # which is the contract, not a gap: a refused turn must not have spent anything.
            if batched_deferred_documents:
                trigger.metadata["batched_deferred_documents"] = batched_deferred_documents
            if batched_catalog_groups:
                trigger.metadata["batched_catalog_uploads"] = batched_catalog_groups
            # [r6-3] The FILE payloads of the absorbed messages. Slack may not have propagated them
            # into the window this turn fetches, and a cohort member the fetch missed would then have
            # its question answered with its own attachment unreadable — so the ids are carried off the
            # live events we are already holding and merged into the turn's canonical files. Channel
            # only: nothing on a DM turn reads them.
            if channel_batch and len(batch) > 1:
                from message_processor.channel_request import (COHORT_FILE_PAYLOADS_KEY,
                                                               stage_cohort_file_payloads)
                stage_cohort_file_payloads(
                    trigger.metadata,
                    [(entry.get("ts"), entry.get("attachments") or [])
                     for queued_msg in batch[:-1]
                     for entry in (queued_msg.metadata or {}).get(COHORT_FILE_PAYLOADS_KEY) or ()
                     if isinstance(entry, dict)]
                    + [((queued_msg.metadata or {}).get("ts"), queued_msg.attachments or [])
                       for queued_msg in batch[:-1]])

            self.log_info(f"Draining {len(batch)} queued message(s) on {thread_key} into one catch-up turn")
            # Admission (`begin_turn`) releases the batch. The task's done-callback releases it on
            # every other end — a raise, a refusal before admission, and a cancellation even
            # before the task's first step, which no `finally` inside it would ever see (R3-1).
            generation = manager.bind_dispatch(trigger, batch)
            task = self._schedule_async_call(_run_dispatch(handler, trigger, client, lock_released))
            if isinstance(task, asyncio.Future):
                task.add_done_callback(
                    lambda _t: manager.end_dispatch_for(trigger, generation))
            else:
                manager.end_dispatch_for(trigger, generation)   # ran to completion (no loop)
        except BaseException:
            manager.end_dispatch(batch)
            raise

    async def cleanup(self):
        """Clean up resources and close clients."""
        self.log_info("Cleaning up MessageProcessor resources...")
        # Spec §5: the generic background set holds receipt-producing work (image share
        # resolution), so it goes first — and main.py drains it again, earlier, so that work
        # cannot outlive the receipt service. Idempotent: a drained set is a no-op.
        try:
            await self.drain_background_tasks()
        except Exception as e:  # noqa: BLE001
            self.log_debug(f"Background task drain error: {e}")
        # F51: drain the ambient service FIRST — its workers call the OpenAI client + DB, so it
        # must finish (or be cancelled) before the client is closed under it.
        if getattr(self, "ambient_service", None):
            try:
                await self.ambient_service.shutdown()
            except Exception as e:  # noqa: BLE001
                self.log_debug(f"Ambient service shutdown error: {e}")
        # Track 1: drain background channel-summary builds too — they also call the OpenAI client
        # + DB, so they must finish (or be cancelled) before the client closes under them.
        if getattr(self, "channel_summary_service", None):
            try:
                await self.channel_summary_service.shutdown()
            except Exception as e:  # noqa: BLE001
                self.log_debug(f"Channel summary service shutdown error: {e}")
        if hasattr(self, 'openai_client') and self.openai_client:
            await self.openai_client.close()
        # Close thread manager resources if needed
        if hasattr(self.thread_manager, 'cleanup'):
            await self.thread_manager.cleanup()
        self.log_info("MessageProcessor cleanup completed")
    





















