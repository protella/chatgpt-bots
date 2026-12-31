# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [3.5.7] - 2026-12-31

### 🐛 Fixed

- **Scheduled posts give the real reason when they land in a thread.** In a channel set to thread
  replies only, a post scheduled for the main channel goes into the thread instead. The bot used to
  blame Slack for that. It now says the channel's "Reply placement" setting is why.
- **Changing that setting takes effect right away.** Asking the bot to allow main-channel posts and
  schedule one in the same message now works.

### 🔧 Changed

- **Dependencies:** openai 3.77.0, httpx2 and httpcore2 2.18.4, types-croniter 8.0.1.20261223.

## [3.5.6] - 2026-12-21

### ✨ Added

- **The bot can post videos.** An mp4 it builds in the sandbox, in a reply or a background job, is
  now delivered instead of rejected. The bot is also told which file types it can post, so it
  picks a format Slack supports.
- **Files up to 100 MB can be posted** (was 25 MB). The bot knows the limit while it works, and if
  a background job's file still comes out too big, it says so instead of leaving it out silently.
  `ARTIFACT_MAX_MB` changes the limit. A posted file over 50 MB can't be reopened for edits later,
  because OpenAI's sandbox takes 50 MB at most.

### 🐛 Fixed

- **Background build jobs no longer start over.** A job forgot the code it had already run each
  time it updated its checklist, and rebuilt everything from scratch. Each step now sees the
  earlier code, printed output and images.
- **No more double answers in channels.** A message that arrived just before the bot's reply
  could get a second, near-identical answer. The bot now sees its own reply first.

### 🔧 Changed

- **Dependencies:** openai 3.74.1, slack-sdk 3.53.0, slack-bolt 1.31.2, pypdf 7.4.2, croniter
  8.0.1, types-croniter 8.0.0.20261217, pytest-env 1.11.2.

## [3.5.5] - 2026-12-14

### 🔧 Changed

- **Dependencies:** pypdf 7.3.1 (security: caps the work a malformed PDF can force), slack-sdk
  3.51.0, slack-bolt 1.31.1, pytest-env 1.11.0.

## [3.5.4] - 2026-12-12

### 🗑️ Removed

- **All GPT-5 models** (GPT-5.6 Sol, Terra and Luna, and GPT-5.5). Anyone on one moves to the
  same-tier GPT-6 model: 5.6 Sol to GPT-6.2 Sol, 5.6 Terra to GPT-6.1 Terra, 5.6 Luna to GPT-6
  Luna, and 5.5 to GPT-6.3 Astra.

## [3.5.3] - 2026-12-12

### ✨ Added

- **GPT-6.3 Astra** is the new default model and tops the settings picker (effort low to max).

### 🔧 Changed

- **Everyone on GPT-6.2 Astra moves to GPT-6.3 Astra once.** Saved user, thread and channel
  picks move automatically; GPT-6.2 Astra stays in the model picker, so picking it again sticks.
- A retired model id in `.env` (`GPT_MODEL`, `UTILITY_MODEL`, `WEB_SEARCH_MODEL`) now maps to its
  successor with a warning instead of stopping the bot.
- **Dependencies:** openai 3.67.0.

## [3.5.2] - 2026-12-07

### 🔧 Changed

- **Dependencies:** every pin bumped to its latest release, including openai 3.65.0, slack-sdk
  3.49.0, slack-bolt 1.31.0, pypdf 7.3.0, lxml 6.2.1, pandas 3.1.2 and cryptography 51.0.1.

## [3.5.1] - 2026-11-28

### 🐛 Fixed

- **No "Tools Used" line under a plan card on name-woken replies.** Replies held for a moment
  before posting (name-woken channel messages) still printed the line under their plan card.

## [3.5.0] - 2026-11-23

### ✨ Added

- **Stop button.** Slack's own Stop control shows while the bot works; pressing it ends the reply
  where it is and stops that thread's background work. Needs the `agent_session_stopped` event in
  the app manifest (`SLACK_STOP_BUTTON`).
- **Live plan card.** On multi-step work the bot writes a short plan ("<name> (n of m done)") whose
  steps tick off as it goes, with a one-line result per step. Background jobs use the same card
  (`SLACK_NATIVE_PLAN_CARD`).
- **Step cards.** When there's no plan, each tool step shows as a live card inside the streamed
  reply; repeated steps merge ("Searching Slack (5 searches)"), and only the pages the answer
  actually cites are listed as sources, titled and deduped (`SLACK_STREAM_TASK_CARDS`).
- **Wider Slack search on @mentions.** An @mention in a channel also searches Slack's own index, so
  relevant discussion from other channels can be found (`SLACK_CHANNEL_NATIVE_SEARCH`).
- **Progress on name-woken channel messages.** When the bot is called by name (no @) it adds 👀 as
  soon as it commits to work; in a thread a temporary progress card shows until the answer lands
  (`SLACK_HELD_TURN_PROGRESS`).

### 🔧 Changed

- **The settings button rides the reply itself,** on the last part of a long reply, instead of a
  separate message (`SLACK_BUFFERED_ONESHOT_STREAM`).
- **No "Tools Used" line** under replies that show a plan or step cards.
- **Dependencies:** openai 3.57.0, slack-sdk 3.48.0, pypdf 7.1.1.

### 🐛 Fixed

- **The bot can edit its own streamed replies again.** Asked to edit a reply that carried the
  settings button, it refused because the message shape wasn't recognised.
- **Re-sending the bot's own file works.** Asked for its earlier file again under a new name (the
  same CSV as a .tsv, say), the copy was blocked as if it were the user's own upload, so the reply
  named a file that never arrived. Only the user's own files are held back now.

## [3.4.13] - 2026-11-17

### ✨ Added

- **GPT-6.2 Astra and GPT-6.2 Sol.** Both are in the model picker (personal, channel and thread
  settings). GPT-6.2 Astra is the new default. Picking either one shows the Low–Max effort list,
  hides Temperature/Top P, and keeps the fast-tier option.

### 🔧 Changed

- **Everyone on GPT-6 Astra or GPT-6.1 Sol moves to the 6.2 release of the same model,** whether
  they picked it or inherited it — personal settings, thread overrides and channel settings alike.
  GPT-6 Astra and GPT-6.1 Sol leave the picker. A saved "None" effort lands on "Low", which the
  6.2 models require.
- **Dependencies:** openai 3.54.0.

### 🐛 Fixed

- **Switching a channel's model no longer resets its effort.** Moving a channel set to "None"
  effort onto a model without "None" showed the effort as "inherit", so saving silently switched
  the channel to the workspace default. It now shows "Low", as the personal settings do.

## [3.4.11] - 2026-11-09

### 🐛 Fixed

- **No second answer to a follow-up the reply already covered.** When a follow-up arrived while
  the bot was still answering, the bot rewrote its reply to cover both messages, then answered the
  follow-up again on its own a few seconds later. When the rewritten reply already answers the
  waiting follow-up, that follow-up is now dropped. One with a file attached, or one the reply
  didn't fully answer, is still answered as before.
- **Tags in a rewritten draft stay real tags.** Asked to tidy up a message that @-mentioned people
  or other bots, the reply dropped the bot's own tag and turned the others into plain text, so the
  draft couldn't be pasted as-is. Tags that are part of the text, the bot's own included, now come
  back as real mentions, including in streamed replies. The bot still never responds to its own
  posts.

### 🔧 Changed

- **Dependencies:** openai 3.46.0, pypdf 7.0.0, pandas 3.1.1 (plus coverage and pytest-env).

## [3.4.10] - 2026-11-03

### 🐛 Fixed

- **An OpenAI overload says so.** When OpenAI's servers are overloaded (and the one retry also
  fails), a DM or a message addressed to the bot now gets "OpenAI Is Overloaded … please try again
  in a few minutes" instead of the generic "Something Went Wrong".

## [3.4.9] - 2026-11-03

### 🐛 Fixed

- **No error cards in conversations the bot wasn't asked into.** When a reply failed on a channel
  message nobody addressed to the bot (an ambient wake, or a thread it was only a member of), it
  posted "Something Went Wrong" anyway — so an OpenAI outage put a card under every channel
  message it looked at. Those failures are now recorded and stay silent. DMs, @mentions, name
  wakes and batches that owe someone an answer still get the card.
- **One retry when OpenAI is overloaded.** A 503 "servers are overloaded" is re-sent once after a
  short pause. Only that single request is retried, never the whole reply, and image generation
  and edits are never retried, so nothing is posted or generated twice.

## [3.4.8] - 2026-11-03

### 🐛 Fixed

- **Channel replies are fast again.** The 3.4.7 wake-gate rule spelled out "@-mention", and an `@`
  in the gate's instructions sent its requests down a much slower path at OpenAI (often 10-15s
  instead of about 2s, with the same decision). The rule now says "mention"; what it decides is
  unchanged.

## [3.4.7] - 2026-11-02

### 🐛 Fixed

- **The bot no longer answers messages meant for someone else.** In an always-on channel, a
  message that opened with an @mention of another assistant (or a colleague) could still wake the
  bot, which then answered as if the question were its own. The wake gate was never told the
  bot's own name, so it could not tell "@Claude" was not itself. The gate now gets the bot's
  configured names (`BOT_NAME_ALIASES`), a message put to a different person or assistant stays
  theirs at both the gate and the reply step, and a message that also names or @mentions the bot
  is still answered.

## [3.4.6] - 2026-11-02

### 🔒 Security

- **pypdf 6.21.4** — hardening against crafted PDFs (page-attribute and cross-reference limits,
  loop detection, EOF checks in the xref trailer).

### 🔧 Changed

- **Dependencies updated:** `openai` 3.42.1, `slack-sdk` 3.46.0, `pytz` 2026.6, plus test and
  type-stub tooling (`pytest` 9.2.0, `pytest-asyncio`, `pytest-env`, `pandas-stubs`). No behavior
  changes.

## [3.4.5] - 2026-10-28

### ✨ Added

- **GPT-6.1 Terra** (`gpt-6.1-terra`) in the model picker: the balanced, everyday tier. It takes
  the full `none`..`max` reasoning ladder, temperature/top_p only at `none`, and the fast service
  tier. The default model is unchanged.

### 🔧 Changed

- **Thread settings are back within reach.** The ⚙️ model button under a DM reply now opens
  settings for that conversation, with "This thread" preselected and Global one click away.
- **Chat replies get more room for tools:** up to 50 tool calls (`MAX_TOOL_CALLS_PER_TURN`) and
  50 rounds (`MAX_TOOL_ROUNDS`) per reply, up from 20.
- **Dependencies updated:** `openai` 3.40.0 (adds GPT-6.1 Terra).

## [3.4.4] - 2026-10-27

### 🔧 Changed

- **Backstop for canvas work.** Canvas reads and edits stay outside the call limits, but a turn
  that reaches 200 canvas calls (`MAX_CANVAS_CALLS_PER_TURN`) now stops and answers with what it
  has, so a stuck loop cannot run forever. Real edits never come near it.

## [3.4.3] - 2026-10-26

### 🐛 Fixed

- **Research jobs no longer forget what they found.** Between steps, the bot dropped the text of
  its own web searches (and MCP results), so a job could lose its findings, restart its plan and
  search the same things for over an hour. Each step's search results now carry into the next.
  Chat replies that search across several steps get the same fix.
- **Large canvas edits finish.** Several changes to one canvas used to fire at once: Slack refused
  some as "editing locked" and the bot's per-step call limit refused the rest, leaving the edit half
  done. Changes to a canvas now apply one at a time, in order, until all are made; canvas reads and
  edits no longer count against the call limits, and a brief Slack edit lock is retried.

### 🔧 Changed

- **Dependencies updated:** `pandas` 3.1.0, `striprtf`, `concurrent-log-handler` and test tooling.
  No behavior changes.

## [3.4.2] - 2026-10-22

### 🔒 Security

- **Pillow 13.0.0** — patches 39 Dependabot alerts in image decoding and encoding (heap overflows,
  use-after-free, decompression-bomb bypasses and DoS loops), 4 of them critical.
- **aiohttp 3.14.5** (with `yarl` 1.25.1) — patches 8 alerts (request smuggling, memory and
  descriptor exhaustion, cookie scope) in the HTTP layer under Slack Socket Mode.
- **pypdf 6.21.2** — patches 4 alerts (memory and runtime blow-ups on crafted PDFs).

### 🔧 Changed

- **OpenAI SDK 3.37.0** and test tooling updates. No behavior changes.

## [3.4.1] - 2026-10-15

### 🔧 Changed

- **Dependencies updated:** the OpenAI SDK (3.29.0), `slack-sdk` (3.45.0, Socket Mode reconnect
  fixes), `pypdf` (6.20.1), `concurrent-log-handler`, `python-dotenv`, `pytz` and test tooling.
  No behavior changes.

### 🔒 Security

- **`multidict` 6.9.1** — patches a reference leak (Dependabot alert #30) in a transitive
  dependency of `aiohttp`.

## [3.4.0] - 2026-10-07

### 🐛 Fixed

- **Quick follow-ups in threads and DMs get one complete answer.** Inside a thread or a DM, a
  follow-up sent while the bot was still working used to wait in line; the bot could post a partial
  answer and leave the rest unanswered. Now a newer message from the same person stops the reply
  that hasn't been posted yet, and one reply answers everything — the same way top-level channel
  messages already worked.
- **Quick follow-ups no longer go unanswered.** Sending two or three messages in a row in a busy
  channel could leave the bot silent: every message made it re-read every thread in the channel
  from Slack, and Slack started refusing. The bot now remembers threads that haven't changed and
  re-reads only the ones that have, so a burst costs a handful of reads instead of hundreds.
- **One answer to a burst, not one per message.** When someone sends a few messages in quick
  succession, the reply being written for an earlier one now stops as soon as a newer one arrives,
  and the newest reply covers all of them — including replies that were busy searching the web.
- **The rethink pass keeps its web search.** When a reply is revised because new messages arrived,
  the revision can now search the web too, instead of answering as if search were unavailable.

### ✨ Added

- **"Waiting on Slack…" instead of silence.** If Slack is still slowing the bot down when someone
  talks to it, the bot posts a short "Waiting on Slack… I'll answer as soon as it catches up." note,
  answers on its own once Slack recovers, and removes the note. A newer message from the same
  person makes the note unnecessary, and it is removed then too.

### ⚡ Changed

- **Better judgment about when to chime in.** When deciding whether an unaddressed message calls
  for a reply, the bot now sees the few messages before it and whether it is already answering
  something, so its call fits the conversation instead of the lone message.

## [3.3.6] - 2026-10-05

### 🐛 Fixed

- **No more double answers to quick follow-ups.** When someone sent a second question right after
  the first, the bot could answer the second question twice — once in a rewritten reply to the
  first message, and again in its reply to the second. A held-back reply now leaves a newer
  message to the reply already being written for it.

## [3.3.5] - 2026-10-04

### 🐛 Fixed

- **A data source hiccup no longer ends a reply in an error.** When one of the bot's connected data
  sources (MCP servers) briefly failed, replies for people with streaming turned off showed an
  "MCP Connection Failed" error instead of an answer. The bot now retries without that source and
  answers, as it already did for streamed replies.

## [3.3.4] - 2026-10-02

### 🐛 Fixed

- **The settings button shows up right under the reply.** For longer threaded replies the "Channel
  settings" button is its own message, and it used to wait until the bot finished its after-reply
  bookkeeping — often 5–30 seconds, long enough for someone else's message to land in between. It
  now posts the moment the reply does.

### ⚡ Changed

- **The bot is ready for the next message sooner.** After a reply that used several web searches or
  data lookups, the notes it keeps on each result are now written all at once instead of one by
  one, so a busy thread's next message is picked up seconds sooner.

## [3.3.3] - 2026-10-02

### 🐛 Fixed

- **The bot no longer says web search is off when it isn't.** When a new message arrived while a
  reply was being written, the quick rethink pass that adjusts the reply (and runs without tools)
  was told web search was "disabled in your settings", and could repeat that to the user right
  after searching. The rethink pass now makes no claim about settings and knows which tools the
  draft already used.

## [3.3.2] - 2026-09-30

### ✨ Added

- **A channel can have more than one canvas.** Ask for a new canvas and the bot adds another tab
  instead of saying it can't. A canvas whose title matches an existing one is still refused, so a
  retry never makes a duplicate tab.

### 🐛 Fixed

- **Replies no longer wait on the token count.** The first reply in a new or restarted conversation
  used to wait 2–12 seconds for OpenAI's token counter; the count now always runs alongside the
  request. A request that turns out too large is still caught by OpenAI and summarized once.
- **Conversation size after web searches is measured correctly.** Replies that used web search or
  the code sandbox reported a billing total across several internal passes, which overstated the
  thread by 30–50% and could summarize it early. Those replies now keep the real count.

## [3.3.1] - 2026-09-29

### ✨ Added

- **GPT-6.1 Sol replaces GPT-6 Sol** in the model picker. It works like Astra: no `none`
  reasoning level and no temperature/top_p. Anyone on GPT-6 Sol (personal, thread or channel
  settings) moves to GPT-6.1 Sol at startup, and a saved `none` becomes `low`.

### 🐛 Fixed

- **Background job results post as soon as the delivery decision is made.** The delivery step
  used to make one extra empty model call after choosing what to post, which could hold the
  result back by up to 18 seconds and logged a misleading "tool loop cap hit" warning.

## [3.3.0] - 2026-09-28

### ✨ Added

- **Long channel threads stay in full view.** When a channel thread grows long, the bot now
  summarizes its oldest part and keeps the root, the newest messages and the rest of the channel
  as they are, so it can keep working in the thread without losing the room around it. The
  summary is rebuilt from Slack: editing or deleting a message inside the summarized part throws
  it away and starts over.

### 🔧 Changed

- **Conversation size is measured by OpenAI's own token counter.** Every request is counted in
  parallel and checked against what OpenAI reports back, replacing the bot's own estimate, which
  counted about three times too high.

### 🐛 Fixed

- **A long channel thread is no longer refused as "too long".** The inflated estimate could turn
  a thread away at about a third of the real limit. If a request ever does come back too large,
  the bot summarizes and retries once instead of showing an error.

### 🗑️ Removed

- The `tiktoken` dependency.

## [3.2.9] - 2026-09-28

### 🔧 Changed

- **Dependencies updated:** the OpenAI SDK (3.19.2, bug fixes), `pytz` (2026.4) and
  `pandas-stubs`. No behavior changes.

## [3.2.8] - 2026-09-23

### ✨ Added

- **GPT-6 Sol and GPT-6 Luna in the model picker.** OpenAI's two new GPT-6 models are now
  selectable in settings, next to Astra: Sol for everyday professional work, Luna for fast
  answers. Unlike Astra they offer a *None* reasoning level, and with it the Temperature and
  Top P controls. Astra stays the default, and nobody's current choice changes.

### 🔧 Changed

- **The bot's behind-the-scenes work runs on GPT-6 Luna.** Deciding whether to join a channel
  conversation, writing memory notes, summaries and image prompts all moved from GPT-5.6 Luna to
  the newer GPT-6 Luna.
- **The bot stays out of small talk more reliably.** When deciding whether to join a
  conversation it now treats a question only the people present can answer — "is it just me or
  is the VPN slow?" — as theirs, and leaves a "thanks everyone" or "morning all" to the people it
  was meant for. Real questions, requests and feedback about the bot still bring it in.
- **Dependencies updated:** the OpenAI SDK (3.19.0), which knows the new model names.

## [3.2.7] - 2026-09-22

### 🐛 Fixed

- **A full-resolution phone photo can be looked at.** OpenAI refuses an image whose pixel
  dimensions are over its processing budget (about 30 megapixels), and the bot sent every photo
  at the size it arrived. A modern phone camera shoots past that, so a picture straight off the
  phone failed three times over — the reply, the stored description and any later look at it —
  and the question about it went unanswered. An image confirmed to be over the budget is now
  scaled down just enough to fit before the bot looks at it: upright, with its colours and
  transparency intact. Anything within the budget is sent exactly as before, and the copy posted
  to Slack is never changed.
- **A picture that's too big says so, instead of "OpenAI is busy."** The error shown when a
  request failed picked "Too Many Requests — please wait a minute" for any error containing the
  word *limit* or *rate*, which caught an oversized image ("exceeding the limit") and anything
  mentioning *generate*. Waiting never fixed either. An oversized image now gets its own message
  saying what to do, and "Too Many Requests" appears only when OpenAI is actually throttling.

### 🔧 Changed

- **Dependencies updated**, including the OpenAI SDK (3.16.2) and `httpx2` (2.13.0), which
  clears three open security advisories in the HTTP client.

## [3.2.6] - 2026-09-16

### 🐛 Fixed

- **The code sandbox has room to work.** Every sandbox was running with one gigabyte of memory,
  the provider's default, which was never set deliberately. A job loading a real spreadsheet or
  rendering a large chart could push past that, and when it did the sandbox was killed
  mid-calculation — from the outside it looked like the request simply stopped, with nothing
  delivered and no explanation. Sandboxes now get sixteen gigabytes, comfortably above the worst
  case measured while tracking this down.
- **A dead sandbox no longer takes the whole job with it.** Once a sandbox was killed it kept
  reporting itself as healthy while refusing to run anything, so every later step failed and the
  answer came back empty — or the model narrated that something had gone wrong and stopped. The
  bot now recognizes a sandbox that can no longer run code, moves the conversation onto a fresh
  one, and for a background job saves the files already produced, swaps in a new sandbox and
  carries on to finish the deliverable.
- **The bot can look at a picture someone posted anywhere in the channel.** An image shared in one
  message was only reachable from that message's own thread, so asking about it from a different
  thread got "I can't reopen that here" — even though the bot had already looked at the image and
  knew it existed. Any image the channel has seen can now be opened, and older ones are found by
  searching for what they showed. Editing reaches them too: a chart a colleague posted last month
  can be revised without re-uploading it.
- **A screenshot is read, not just described.** The description kept for every shared image covered
  the layout — the colors, the panels, the typography — and skipped the words. Since most images
  pasted into a channel are screenshots, the useful part was the part being thrown away. Text is
  now transcribed first and kept whole, so a question about what a screenshot actually said gets
  answered from the screenshot. Text found inside an image is treated as quoted content and never
  as an instruction to the bot.
- **A spreadsheet that isn't one says so, instead of returning gibberish.** A file arriving under
  a `.xlsx` or `.xls` name is sometimes something else — most often a web error page saved by a
  failed download. When one of those began with a `<`, the bot tried it as a web table, and when
  that failed it fell back to reading the raw bytes as text and treated the resulting garbage as
  real content. The file is now reported as unreadable, with the offer to mount it in the sandbox,
  the same as any other file that can't be parsed. Genuine spreadsheets exported as CSV or as web
  tables under a spreadsheet name still open normally.
- **Analyzing a file in a channel no longer wastes a step.** The first attempt to open an
  uploaded file in the sandbox was rejected and silently retried, adding several seconds to every
  channel request that worked with a file. The file opens on the first try now.
- **Three limits that fired on ordinary work are gone.** The bot could look back at only two
  earlier images in a turn, see only two of the images it had just made, and its image
  descriptions were cut at 120 words. So "compare these three charts" failed on the third,
  "generate five variants and pick the best" hid the last three, and a long transcription was
  truncated mid-sentence. None of them had a reason a user would recognize.

### ✨ Added

- **`CODE_INTERPRETER_MEMORY_LIMIT`** sets how much memory the code sandbox gets — `1g`, `4g`,
  `16g` or `64g`, defaulting to `16g`.

## [3.2.5] - 2026-09-12

### 🐛 Fixed

- **A background job can edit an image again.** A job asked to change a picture and put it in a
  document had no image-editing tool at all, so it did the only thing available to it: it opened
  the picture in the code sandbox and painted over it. What came back was indistinguishable from
  the original — in the case that found this, 0.8% of pixels differed at all. Jobs now have an
  edit tool whose result lands in the sandbox as an ingredient, so the image model does the edit
  and the job builds the deliverable around it. Nothing is posted to the thread on its own; the
  file you asked for still decides what you see.
- **A revision keeps the file it is revising when the conversation holds a large PDF.** The
  check that decides whether a document fits alongside the request was charging a PDF for every
  byte of its container — compressed images, fonts and all — instead of for what the model
  actually reads. A six-megabyte attachment scored millions of tokens, so the file under revision
  was dropped for want of room nothing was occupying, and the job rebuilt the document from
  scratch instead of editing it. Attachments are now priced by their pages, the same way the
  rest of the bot prices them.
- **A job no longer thinks an image it made has already been delivered.** When a job generated or
  edited a picture for a document, the note attached to it said the picture was "now posted in the
  thread". It was not — it was sitting in the sandbox waiting to be built into the file that was
  asked for, and a job that believes delivery already happened can stop before producing it.

## [3.2.4] - 2026-09-09

### ✨ Added

- **The job status card now shows live activity between milestones.** Instead of sitting still
  for minutes at a time, the card's bottom line says what the model is searching, reading or
  building right now, refreshed about every 15 seconds — and it says how long ago that was when
  a stretch of work goes quiet. Milestone updates to the checklist no longer interrupt the
  model's work.

### 🐛 Fixed

- **A research job is no longer cut off for keeping its status card up to date.** Rounds whose
  real work happened in web search, an MCP server or the sandbox were being counted as pure
  bookkeeping, so ten rounds of research tripped a ceiling meant for a model looping on card
  updates alone. The loop then switched every tool off and forced the report, which came back
  saying it had found nothing, and the deck was built from that.
- **Deliverables ship as finished, client-ready files.** A requested file is either finished work
  or it does not ship; withholding it and explaining why is a failure too. Anything left out is
  explained in the accompanying message, never as placeholders, "unverified" labels or commentary
  about the research process inside the file itself.

### 🔧 Changed

- **Background jobs have no elapsed-time limit and no round ration.** The research and build
  phases run until the model returns its answer or you cancel the job. A long job is no longer
  cut off, wound down early or asked to wrap up against a clock. The remaining guards are a
  per-round burst limit, a cap on repeated card updates, and the per-request transport watchdog
  that ends a request which has stopped responding. `DEEP_RESEARCH_MAX_TOOL_ROUNDS`,
  `DEEP_RESEARCH_MAX_BUILD_ROUNDS`, `DEEP_RESEARCH_TIMEOUT` and `DEEP_RESEARCH_BUILD_TIMEOUT`
  are gone; remove them from `.env` if set.
- **The build phase is told what the sandbox contains** (languages, libraries, LibreOffice, fonts
  and OpenAI's slide, document and PDF toolkits) instead of discovering it every job. Tonight's
  production deck spent most of a 22-minute build probing for tools it already had.
- **Research verification guidance is now proportionate.** A material claim is checked against at
  most a couple of authoritative sources and the job moves on, instead of searching for further
  confirmation of something already established. Reports still separate established facts from
  inference and from what could not be resolved.
- **Background jobs log their per-request token usage and latency,** so the cost and duration of a
  long job can be read from the logs without extra API calls.
- **Status cards tell the truth about partial steps.** A step is marked done only when its
  outcome was achieved; otherwise it is reworded to what actually happened. Cards update on a
  meaningful change of step, outcome or plan, not per search.

## [3.2.3] - 2026-09-09

### 🐛 Fixed

- **A build job no longer throws away files it made beyond its declared list.** A job asked
  for a deck but dispatched with only its photos declared used to deliver the photos and drop
  the deck it had built. Undeclared outputs are now staged as extras and the delivery step
  decides whether they ship, so the file you actually wanted reaches you.
- **A photo folded into a delivered deck is no longer reported as missing.** The delivery
  message and the status card both said "couldn't deliver" a photo that was sitting on a slide
  of the deck they had just posted. Both now know which files went out inside which document.
- **Delivery honors the plan even when the model sends no message with it,** instead of
  falling back to posting everything.
- **Delivery uploads every file the plan names.** A cap meant for guessed publication was
  silently dropping the fifth file of an explicit plan.

### 🔧 Changed

- Build jobs may create up to ten sandbox images per run, up from four.
- The dispatcher is told to declare what the user will open, not the pieces that go into it.

## [3.2.2] - 2026-09-09

### 🐛 Fixed

- **Background-job deliveries no longer make two wasted model calls.** The one-round delivery
  step ends with an intentionally empty round, which the empty-reply safeguard mistook for a lost
  answer and retried twice before logging an "out of tool budget" note. Nothing reached Slack,
  but every job paid the extra calls. The safeguard now stays out of that step.

## [3.2.1] - 2026-09-09

### 🐛 Fixed

- **Builds in a DM can use files from earlier in the same conversation.** Slack splits a DM
  into a new thread per top-level message, so a deck requested one message after the images it
  needed could not reach them and the build gave up. The sandbox's file list now covers the
  whole DM for the last week, and the image tools' reach widens from a day to a week too.

## [3.2.0] - 2026-09-09

### ✨ Added

- **GPT-6 Astra is here, and it is the new default model.** Selectable in settings alongside the
  GPT-5.6 family and GPT-5.5. Its reasoning ladder runs `low` through `max` — it has no "None"
  level, so the settings modal stops offering one when Astra is selected and quietly moves an
  existing "None" setting to "Low".
- **GPT-Image-2.5, in two flavours.** **Sunburst** is the new default image model — the highest
  fidelity, and the one to pick when editing precision matters. **Flare** is the faster sibling.
  GPT-Image-2 and GPT-Image-1 remain available.
- **Two new image quality levels, Extra High and Maximum**, on the 2.5 models.
- **Image size is now a shape and a size, not a single dropdown.** Pick a shape — Square,
  Landscape, Portrait, Widescreen, Tall, Panorama or Skyscraper — and a size — Standard or Large.
  The exact resolution is shown underneath and updates as you change either one. (Sizes above
  2560x1440 are experimental per OpenAI's guide and render with visible artifacts, so they are
  held back for now.)
  On GPT-Image-1, which only accepts three fixed sizes, just the shape control appears.
  **With the shape on Auto, the bot picks the shape each request calls for** — a slide comes out
  widescreen, a phone wallpaper tall — and renders it at the size you chose.
- **Quality options show what they cost relative to High** (Low 0.1×, Medium 0.25×, Extra High
  2×, Maximum 4×), measured on the 2.5 models.
- **"Same prompt again" works.** The full prompt used for every generated or edited image is kept
  with the image, so the bot can reuse it verbatim later in the thread, even after a restart.
- **A "Fast responses" setting**, for workspaces whose administrator has enabled it. Where it is
  turned off, the setting says so rather than silently doing nothing.
- **Web search results the bot actually read are remembered in the thread.** Follow-up questions
  can build on what a search found without running it again, and the remembered passages are
  kept to the prose, not the transport noise around it.

### 🐛 Fixed

- **Transparent backgrounds work on GPT-Image-2.** They were being silently switched to automatic
  on the belief that the model could not do them. It can.
- **Custom image sizes near the top and bottom of the allowed range no longer fail.** Some
  requests were adjusted to dimensions the image API then rejected, and some legal sizes — large
  squares in particular — were reshaped into something else.

### 🔧 Changed

- **Everyone moves to GPT-6 Astra and GPT-Image-2.5 Sunburst on first start**, keeping the
  reasoning effort they had picked — "None" and "Minimal" become "Low", the lowest level Astra
  accepts. Image settings move to the new defaults too: shape Auto, size Large, background Auto,
  and quality High where none had been chosen. A shape you had chosen yourself is kept, at the
  Large size. The shipped defaults follow: `GPT_IMAGE_MODEL=gpt-image-2.5-sunburst`,
  `DEFAULT_IMAGE_SIZE=auto`, `DEFAULT_IMAGE_TIER=large`, `DEFAULT_IMAGE_QUALITY=high`.
- **Dependencies:** openai 3.10.0 (from 3.6.0), slack-sdk 3.44.1.

### ⬆️ Upgrading

- Add `OPENAI_SERVICE_TIER` to your `.env` and set it to `standard` or `fast`. This is the
  administrator switch behind the new "Fast responses" setting; without it, nobody can turn fast
  responses on.
- To keep the previous defaults, pin `GPT_MODEL` and `GPT_IMAGE_MODEL` in your `.env`. Otherwise
  the bot moves to GPT-6 Astra and GPT-Image-2.5 Sunburst on the next restart.

## [3.1.11] - 2026-09-08

### 🐛 Fixed

- **The bot no longer answers a hard question with total silence.** A reply that needed a lot of
  digging could spend its entire tool allowance on one burst of searches, leaving nothing to write
  the answer with. The empty answer was then rejected by Slack, so nothing was posted at all and
  the question simply went unanswered. Tool use is now spread across the reply instead of firing
  all at once, and a reply that still runs out of room says so rather than disappearing.
- **The bot no longer denies having looked something up.** Asked where a fact came from, it could
  claim it had invented an answer it had actually searched for and cited a source for. It now
  remembers the searches it ran and the pages it read, so it can tell you where an answer came
  from instead of guessing about its own work.
- **A roughly fifteen-second freeze after using a connected data service is gone.**

## [3.1.10] - 2026-09-03

### 🔧 Changed

- **Canvas tables can be edited cell by cell.** In a Slack canvas every table cell is its own
  editable block; there is no row or table block. The bot now knows that: to change a cell it
  anchors on that cell's text, and it says plainly when asked to add or remove rows, which the
  canvas API does not support. Quoting a whole row as the anchor is refused up front with the
  cell rule instead of burning a Slack round-trip on a lookup that can never match.
- **Larger per-turn tool budget.** `MAX_TOOL_ROUNDS` and `MAX_TOOL_CALLS_PER_TURN` default to 20
  (were 10). A column update across a table costs one call per cell, and the old budget ran out
  around nine cells.

## [3.1.9] - 2026-09-01

### 🔧 Changed

- **Corrections stay legible.** When the bot edits one of its own messages to fix a mistake, it
  now strikes the wrong words and puts the correction right after them instead of rewriting the
  message clean, so anyone reading the thread later can see both what was said and what is true.
  The public correction notice is unchanged.

### 🐛 Fixed

- **Large spreadsheets are no longer refused as "zip bombs".** The guard that protects against
  malicious Office archives keyed on decompressed size and turned away real 20–50 MB workbooks.
  It now keys on compression ratio, which real files never approach. Spreadsheet extraction
  reads at most the first 1,000 rows per sheet (what it could ever show anyway) and says so when
  a sheet was cut short, so the model does not report a capped count as the total.
- **Big files can be mounted into the sandbox.** `mount_file` was capped by the 25 MB outbound
  artifact limit, so a file the bot had already read could still not be analyzed in code. Mounts
  now allow the same 50 MB the document pipeline admits (`MOUNT_MAX_MB`, default 50).
- **No false "my last answer never finished" after a long turn.** The stuck-thread watchdog
  flagged any turn over 310 seconds — a multi-image edit legitimately runs longer — logged an
  error every 10 seconds, and marked the turn as timed out, which could post a bogus recovery
  notice on the next message. The threshold is now derived from the configured tool-round and
  API timeouts, it logs once per incident, and it no longer touches turn state.

## [3.1.8] - 2026-08-30

### ✨ Added

- **Workspace context file.** An optional, admin-authored file of durable background about your
  organization — what the company does, product names, an acronym glossary, team conventions —
  injected into every system prompt so the bot stops guessing at in-house shorthand. Point
  `WORKSPACE_CONTEXT_FILE` at a markdown or plain-text file; `workspace_context.example.md` is a
  commented template. Read once per process, so edits apply on restart; a missing file logs a
  warning and changes nothing. Optional but recommended.

### 🔧 Changed

- **Default reasoning effort is `medium`.** `DEFAULT_REASONING_EFFORT` moves from `low`, and the
  settings modal no longer falls back to `none` when Slack fails to report which effort was
  selected — it uses the workspace default instead of silently downgrading a stored setting.
- **The bot answers fewer questions that were not for it.** An unaddressed question in a room of
  colleagues usually has a person in mind — whoever owns that system, budget, or call — and the
  bot now leaves it to them unless nobody else is the obvious addressee.
- **Channel memory saves rules, not incidents.** A note is written only when someone actually
  stated a rule, and it is stored as stated — one rule per note, at their level of generality —
  rather than as the single case that prompted it.
- **Dependency refresh.** openai 3.6.0, pypdf 6.16.2, slack-sdk 3.44.0.

### 🐛 Fixed

- **No "Unsupported File Type" card when nobody asked.** Dropping a file the bot cannot read into
  a channel — a song, a video, a design file — no longer produces an error card from a bot nobody
  addressed. It stays silent and records the outcome. Anyone who actually asked still gets told,
  and if that notice fails to post the bot now retries it rather than leaving the asker in
  silence.
- **No invented workarounds for files the bot can't read.** Told a file type was unsupported, the
  bot would sometimes send the person off to convert or re-upload it as something it also cannot
  read (a `.mp3` "re-upload it as WAV"). It now only suggests a fix it can actually carry out.

### ⬆️ Upgrade note

- Optional: create a `workspace_context.md` on each deployment (copy `workspace_context.example.md`)
  and set `WORKSPACE_CONTEXT_FILE` in that environment's `.env`. Without it, nothing changes.

## [3.1.7] - 2026-08-26

### ✨ Added

- **Background builds retry transient failures.** A deep-research build that dies on a
  transient API error (connection drop, timeout, 5xx) now retries up to
  `DEEP_RESEARCH_BUILD_RETRIES` times (default 2) within the same overall build deadline,
  instead of failing the whole job on the first hiccup. The status card says so while it
  happens ("retrying after a connection error…"), steering sent mid-build is carried into the
  retry, and work already staged out of the container is not redone blindly — the retry is told
  what was already applied. Errors that can't succeed on retry (a dead container, an explicit
  do-not-retry from the API, a spent time budget) still fail immediately and honestly.

### 🔧 Changed

- **PDF admission cost comes from real page counts.** A PDF sent to the model natively is now
  budgeted at its actual page count (plus its extracted text) instead of a bytes-based guess
  that overpriced text-heavy PDFs by ~40× — a 16-page PDF was being priced at 1.17M tokens and
  refused. Normal documents now pass admission with room to spare; genuinely oversized batches
  are still refused.

### 🐛 Fixed

- **No more error cards nobody asked for.** When the bot wakes on its own in a channel (ambient
  gate, membership wake) and then can't build the request — over budget, history fetch failed —
  it now stays silent and records the outcome, instead of posting a "Too Much For One Request"
  card into a conversation where nobody addressed it. Anyone who actually asked (@mention, DM,
  name, strict 1:1 continuation, or an absorbed question the bot owed an answer to) still gets
  the honest error card.

## [3.1.6] - 2026-08-25

### 🔧 Changed

- **Dependency refresh.** OpenAI SDK 3.1.0 → 3.3.1, tiktoken 0.13.0 → 0.14.0, lxml 6.1.1 →
  6.1.2, python-dotenv 1.2.2 → 1.2.3, striprtf 0.0.32 → 0.0.33. No code, config, or `.env`
  changes; verified on prod for a full day of traffic (DMs, channels, streaming, background
  builds, document extraction).

## [3.1.5] - 2026-08-21

### 🔧 Changed

- **Quiet by default when nobody asked.** In a channel or thread where it was not addressed,
  the bot now speaks only when it has something the room does not already have: a fact it
  actually retrieved or verified this turn, or a fact about its own prior words and actions.
  Being able to answer a general question is no longer a reason to answer it, an inference
  anyone in the thread could draw is not new information, public documentation it just looked
  up is not evidence of how this workplace is set up, and it no longer @-mentions people or
  hands out next steps unasked. DMs and @mentions are unchanged.
- **A message to someone's team is the team's.** A manager's mandate or reminder, a team
  check-in or Friday ritual, a "react so I know you've read this", an @here meant for the people
  who work with the sender — the bot is not on anyone's team, so it neither answers nor reacts
  unless someone names it. Casual questions and for-fun polls thrown open to whoever is around
  are still fair game to play along with briefly. (Replaces the earlier "an open invitation to
  the room is addressed to you too" rule, which produced a first-person answer to a team
  reflection poll and a ✅ on a compliance reminder.)
- **It remembers its corrections.** When the bot corrects a factual claim it made, it stores
  the corrected fact in memory (channel memory in a channel, personal memory in a DM) as one
  concise line, without announcing it — so the same mistake is not repeated next week.
- **Memory limits are settings, not code.** `MEMORY_FACT_MAX_CHARS` (default 500) caps one
  note; `MEMORY_STORE_MAX_CHARS` (default 2900) caps a whole channel or personal store,
  measured exactly as the settings modal shows it, so everything stored is always visible and
  editable there. A write that would overflow the store is refused with its full contents so
  the model consolidates instead; the old 25-row cap no longer gates the memory tools or the
  settings modal.

### 🐛 Fixed

- **Editing a note in a large memory store could lose it.** The settings modal still applied
  the old 25-row cap, so editing one note in a store of more than 25 would delete the original
  and refuse the replacement. The modal is now bounded by characters only.

## [3.1.4] - 2026-08-20

### 🔧 Changed

- **Knowing a product is not knowing our setup.** The bot no longer presents guesses about how
  this workspace has configured, licensed, or administered a tool — including the AI tools it
  knows best — as fact. What someone shows in the conversation or a tool actually returns still
  counts as evidence, and general product questions are still answered; only confident
  reconstruction of unseen internal state is off the table.

## [3.1.3] - 2026-08-18

### 🔧 Changed

- **Dependency refresh.** OpenAI SDK 2.53.0 → 3.1.0 and pypdf 6.15.0 → 6.16.1. The SDK's
  new major swaps its internal HTTP client (httpx → httpx2); the bot doesn't touch that layer,
  so no code, config, or `.env` changes are involved. Verified live on both the DM and channel
  paths, including PDF extraction.

## [3.1.2] - 2026-08-14

### 🔧 Changed

- **The bot no longer rules on decisions that belong to people.** When an open question in a
  channel asks for a judgment owned by the people accountable for it, or turns on internal
  facts the bot can't verify, it now stays out of it — it can still contribute a verifiable
  fact, but it won't prescribe the call. Ordinary factual questions to the room are unaffected.
- **"Summarize this channel's last month" now actually covers the month.** Requests to analyze
  or summarize Slack conversation history are routed to the full-history export instead of a
  background research job (which can't read Slack and could only see a recent snapshot). The
  bot computes over the complete record and states the coverage window honestly.

## [3.1.1] - 2026-08-13

### 🔧 Changed

- **Repository restructure — no behavior change.** Fourteen root modules moved into the
  packages that own them (`message_processor/` — including a new `ingestion/` subpackage for
  document and image intake — `slack_client/`, `openai_client/`); `base_client.py` is now
  `message_processor/client_contract.py`. The repo root is down to six Python files
  (`slackbot.py`, `main.py`, `config.py`, `logger.py`, `database.py`, `runtime_identity.py`).
  `message_processor` and `slack_client` resolve their package classes lazily, which removes a
  latent circular-import ordering hazard. Imports, tests, and docs follow; nothing else changed.

### 🔥 Removed

- **Tracked editor configuration** (`.cursor/`, 23 files) and stale test documentation
  (`tests/TEST_REQUEST_TEMPLATE.md`; `tests/README.md` is now a short, current run guide).

## [3.1.0] - 2026-08-13

### ✨ Added

- **Scheduled messages.** Ask for a reminder or a future post and the bot schedules it through
  Slack itself, so delivery survives restarts. It confirms the resolved time in your own
  timezone, and can list or cancel pending ones on request.
- **Personal memory in DMs.** The bot can remember, update, and forget facts about you — private
  to your DMs, never shown in channels. View and delete everything from personal settings
  (next to Custom Instructions), including a "forget everything" option. A `list_facts` tool
  also reads back channel memory with the same ids the bot acts on. New `ENABLE_USER_MEMORY`
  flag (default on).
- **`export_conversation` — complete channel reads for report-scale work.** The bot can now
  pull a conversation's full history (every page, every thread reply, names resolved) into its
  code sandbox as a data file and compute from it — exact counts, timelines, full-coverage
  summaries, built documents. Works wherever the person asking and the bot are both members;
  anything else is refused without confirming the channel exists. Big channels just take
  minutes; nothing is truncated.
- **Share an image link and the bot can now post the picture itself.** A new import tool
  fetches a direct image URL (PNG, JPEG, WebP, single-frame GIF), posts it into the
  conversation, and the imported image can be viewed or edited on later turns like any other.
  The bot checks the fetched pixels first and confirms they actually show what was asked for;
  a wrong image is refused with a one-line description of what the picture really shows, and
  the bot tries a better source instead of posting it. Pages, documents, and animated GIFs
  are declined honestly.
- **`fetch_url_to_sandbox` — web assets the sandbox can work on.** Any fetchable URL's raw
  bytes (an SVG logo, an odd image format, a data file) can be staged into the sandbox for
  conversion or analysis — closing the gap where official assets were SVGs the bot could only
  link to. Fetched files are ingredients: only genuinely transformed outputs get posted; the
  as-is route remains `import_web_image` with its pixel check.
- **Stored-knowledge search.** The bot can find files and images from earlier threads by
  searching what it wrote about them (summaries and image descriptions) — "which file was the
  broken spreadsheet?" now gets an answer instead of a shrug.
- **Legacy and mislabeled spreadsheets now parse.** Old binary `.xls` opens (new `xlrd`
  dependency), and an HTML table exported under a `.xlsx` name — the shape many BI tools
  produce — is recovered and read (new `lxml`/`html5lib`). See UPGRADING.md for the reinstall.
- **Sandbox management.** The bot can list what's in its code sandbox and, when one is genuinely
  wedged, replace it with a fresh one on request.
- **Self-delete and reaction removal.** On an explicit ask, the bot deletes a message it posted
  (channels only, never anyone else's) or takes one of its own reactions back off.
- **Bookmarks.** List, add, and remove entries in the channel bookmark bar, on request only.
- **Channel topic & purpose.** Set on a direct human request only; the confirmation quotes the
  previous value verbatim so any change is one ask away from restored.

### 🐛 Fixed

- **The bot now sees its own delivered scheduled messages.** Slack Bolt silently drops an app's
  own message events, so a fired reminder was invisible to the bot's rebuilt context — it would
  deny the reminder ever fired. Deliveries are now reconciled from channel history.
- **A corrupt spreadsheet no longer kills the whole message.** Files whose bytes don't match
  their claimed format are never uploaded to OpenAI (this caused a 400 that took every other
  attachment down with it). The reply now answers the good attachments and names the bad file
  with the actual reason — and offers the sandbox conversion route — instead of a generic
  "Something Went Wrong".
- **Timestamps no longer fall back to UTC after a restart** for users whose timezone was loaded
  from the database.
- **One reply can no longer fire more tool calls than its budget allows.** Both tool loops
  now enforce the per-turn cap before dispatch, so a single model response can't shotgun a
  burst of paid fetches past the limit.
- **Background jobs no longer misreport held-back files.** When the publisher declines to post
  a fetched file that came back unchanged, the delivering model is now told exactly that, so it
  stops claiming the file "didn't survive the build".
- **Files OpenAI's container API refuses by content (SVGs, notably) now stage anyway**,
  gzip-wrapped automatically with instructions to decompress in the sandbox — measured live:
  the API rejects SVG bytes under any filename.

### 🔧 Changed

- **Background build jobs get 30 minutes** (was 10). A full-channel export alone can spend five
  minutes honoring Slack's rate limits, which starved report-scale builds mid-work.
- **The default per-reply tool budget is now 10 calls and 10 rounds** (was 8 and 4) — the old
  round cap silently forced final answers while call budget remained.
- **The bot posts the picture when the question is what something looks like.** "What does X
  look like?" now gets the photo itself (checked before posting, as always) with the words as
  caption, instead of a link to go look at.
- **The bot notices when a channel is joking about it specifically.** Banter unmistakably
  about the bot now wakes it for a possible reaction or comeback; talk about AI or other
  bots in general still leaves it asleep.
- **Work-in-progress is visible.** The 👀 acknowledgment appears on the first web search, on
  long multi-search hunts, and on canvas work as soon as it starts; the progress line on an
  image re-words itself every so often instead of sitting frozen, and says so plainly once a
  render runs long.
- **Receipt bookkeeping now tracks Slack's retention.** The nightly cleanup prunes internal
  receipt rows for messages Slack's retention has already deleted (one cheap probe per active
  channel; workspaces with unlimited retention never prune).

## [3.0.3] - 2026-08-11

### 🩹 Fixed

- **Replies the bot volunteers in a channel now credit their sources.** A regression had
  suppressed the "Tools Used" footer and the settings chrome on any reply the bot chose to
  make without being addressed; both now attach, including the MCP server name when company
  data was used.
- **Fewer duplicate answers after a correction.** When you correct a request mid-flight, the
  review step now prefers acknowledging the original quietly over posting a second copy of
  the same answer.

## [3.0.2] - 2026-08-10

### 🩹 Fixed

- **A suppressed answer is now reviewed instead of silently dropped, on every surface.**
  When a newer message from the same person arrives while the bot is still composing an
  earlier answer, the earlier draft used to be discarded outright on the native-streaming
  path and in DMs. Now the generation finishes silently, and a review step decides whether
  to post it (independent questions each get their answer), rework it, or drop it (a
  correction supersedes the original ask). Applies to channels and DMs alike.
- **Ledger completeness for DMs**: DM turns now record the same start/outcome bookkeeping
  as channel turns (with their own denominator in the health checker), so no suppression
  can end without a terminal row.

## [3.0.1] - 2026-08-10

### 🩹 Fixed

- **A background job's posted text no longer leaks the internal `[[reply:thread]]` placement
  marker.** Both delivery surfaces — the job's reply message and a report posted as text —
  now strip it before anything reaches Slack.

## [3.0.0] - 2026-08-10

> **v3.0.0** is a major release. The headlines: a new model lineup
> (GPT-5.6 Sol/Terra/Luna), an opt-in **channel teammate** mode,
> **deep research and document builds that run in the background**, a code sandbox that
> computes real charts from real data, and conversation history moved out of the
> database — Slack is now the only transcript.
> **Upgrading from v2? Follow [UPGRADING.md](UPGRADING.md) in order** — it has the `.env`
> deltas, the manifest rebuild, and the migration log lines to watch for. (Existing clones:
> `master` was rewritten during the v3 cycle, so re-clone or
> `git fetch origin && git reset --hard origin/master`.)

### 📦 Upgrade Instructions

Moved to [UPGRADING.md](UPGRADING.md).

### 🚀 Added - GPT-5.6 model family (Sol / Terra / Luna)

- **The model picker offers four models**: GPT-5.6 Sol (flagship, the new default),
  GPT-5.6 Terra (balanced), GPT-5.6 Luna (fast — it also runs the bot's internal utility
  calls, replacing `gpt-5-mini`), and GPT-5.5.
- **New `max` reasoning effort** on the 5.6 family; the effort list in settings adapts to
  the selected model.
- **One-time migration**: all users move to `gpt-5.6-sol` with `medium` reasoning; a startup
  normalizer also clamps any stored model/effort a model no longer accepts, so stale
  settings can never cause API errors.
- **Prompt caching is automatic** on 5.6 models (no cache-retention parameter); GPT-5.5
  keeps its 24-hour retention behavior.
- **Context budgets audited against verified model specs**: all four models use their full
  1,050,000-token window (~920k usable after the reserve for output, tool results, and
  estimator error), and the bot logs once per thread when a conversation crosses the 272k
  long-context billing tier (2× input / 1.5× output past it — informational only).
- **Optional fast mode for Sol** (`OPENAI_SERVICE_TIER=fast`, ships `standard`): up to 2.5×
  faster output at double the token price. Applies only to the user-facing reply — background
  jobs, research, and utility calls never pay for it — and the bot logs whether each reply
  actually got the fast pool or was silently downgraded.

### 🗄️ Changed - Slack is now the only transcript

- **The database no longer mirrors conversations.** Context is rebuilt from Slack history on
  demand; long threads are compacted into rolling summaries (file and image references
  preserved) instead of trimmed silently. What the DB still holds: settings, per-channel
  memory, derived artifacts (image analyses, document summaries), and thread summaries.
- **Full context in every call, never "the last N messages."** Channel answers are built
  from the room as a single time-ordered stream — the most recent ~50 conversations with
  their replies in place (`CHANNEL_WINDOW_TARGET` / `CHANNEL_WINDOW_CEILING`) plus the
  complete thread being answered, however far back it goes. Messages inside the window
  arrive whole, and history tools return oldest-first and say so. Busy channels that used to
  fail outright with "Couldn't Load Conversation History" just work now — a turn fetches the
  newest conversations and stops, whether the channel holds a hundred messages or a million.
- **Token budgeting is usage-driven** (exact counts from API responses; tiktoken remains
  only for the channel-admission estimate, which degrades to a byte ratio without it).
- **People have names in rebuilt conversations** — no more `U01AB2CD3EF:` in transcripts
  after a restart; participants resolve to names on every path (history, search, live).
- **A deleted thread can't wedge a channel**: a thread Slack says no longer exists is
  skipped and its stale record cleaned up (including "tombstone" edits, which Slack sends
  when a root message with replies is deleted). Real fetch errors still stop the turn loudly.

### 🤝 Added - Channel teammate mode (opt-in)

Everything here is inert unless `ENABLE_CHANNEL_LISTENING=true` (code default `false`, so an
upgraded `.env` without the key behaves as before; the shipped `.env.example` sets it `true`).
With listening on, channels default to full participation (`CHANNEL_RESPONSE_MODE=auto_respond`);
any member can set a channel to mentions-only or off via the ⚙️ button.

#### Judgment — when it speaks, reacts, or stays out

- **A lightweight wake-up check watches the channel** and answers exactly one question —
  "should the bot look at this?" The full model then decides *how* to engage with all the
  context in front of it: reply, react, both, or stay silent. Silence is the default.
- **The judgment is staged**: whose message is this, is the exchange still open to me, can I
  actually supply what's being asked — settled in that order, and the chosen action is
  checked against those answers, so it can't reply to a message it concluded belongs to
  someone else. On a replay of 43 real channel situations, unwanted replies dropped from 27
  to 3 with no loss on messages it should answer.
- **Ownership beats helpfulness.** A message aimed at the room's humans or at another
  assistant by name gets nothing, however much it had to offer. An explicit @-mention of
  someone else outranks ground rules and standing instructions to be proactive. A bare
  follow-up after you turn to someone else stays theirs until you name the bot again.
- **It only speaks when it can supply the kind of answer asked for.** Questions asking for
  teammates' firsthand experience or human authority stay with the humans; "I searched and
  found nothing" is not an answer; opinions it has no standing to hold (what a product is
  like to use, whether one tool beats another) are not its to endorse or dispute — in words
  or by reaction. But being addressed by name always gets an honest reply.
- **It reads the room's moments**: it joins a welcome or a send-off the way a teammate would
  (usually one fitting reaction or a short warm line), banters back only when the banter is
  aimed at it, lets you have the last word, and never jokes at a coworker's expense.
- **A correction that lands is finished** — no agreeing with the criticism, no apology tour.
  Told to be quieter, it records that as the channel's standing preference and adjusts.
- **It doesn't borrow answers from adjacent messages.** Two messages count as the same
  conversation only when something actually says so — never because they landed near each
  other. A claim stays exactly as strong as its source ("might be the cache" never becomes
  "the cache was the culprit"), and what it read is treated as evidence, not the whole truth
  ("I don't see it in what I have" instead of "nobody discussed that").
- **No message in a burst is dropped**: rapid-fire messages are judged and answered as one
  conversation, each thread debounced on its own, and a queued @-mention can't be discarded
  by a verdict on surrounding chatter.
- **A fulfilled request is spent.** When what was asked for is already visibly done — the
  room shows it, or the bot's own tool reports it already so — being the addressee doesn't
  earn a second answer or an announcement that it was already done; a reaction, or nothing,
  closes it. (This is how two rapid asks for the same thing get one answer, not two.)
- Internal context that sharpens these calls: a wake note saying why it woke
  (`ENABLE_WAKE_ENVELOPE`), the thread's recent back-and-forth
  (`PARTICIPATION_THREAD_TAIL`), thread markers on messages that carry discussions, who's
  in the room and recently active, and a living per-channel gist (what the channel is for,
  who works on what, threads still in the air) built strictly from that channel.

#### Reactions

- **An emoji can be the whole reply** — a 👍 on "cover for me, brb", a 🎉 on a ship — and it
  can react *and* reply in one beat when each carries something the other can't. Reactions
  are held to a lower bar than words but the same ownership rules.
- **It picks emoji that fit the moment** rather than reflexively 👍 — including **your
  workspace's custom emoji**, found by meaning ("a deploy that went badly" can surface your
  `:dumpster-fire:`). Which custom names it knows follows what the workspace actually uses;
  the moment decides the pick. Needs the `emoji:read` scope; without it standard emoji work.
- **Reactions carry meaning**: agreement-by-emoji counts as endorsement and follows the same
  standing rules as words. It sees its own reactions in the record ("(you)"), so "why did
  you react with 🎉?" gets an answer instead of a denial. Up to `REACTION_MAX_PER_MESSAGE`
  (default 4) when asked for several; `REACTION_EMOJIS` restricts the palette if set.
- **👀 means "I'm on this."** The ack reaction lands when genuinely slow work starts (a
  build, a background job, reading your file) and comes off if the work comes to nothing.
  Quick answers get no eye — the answer is the acknowledgment. (`ENABLE_ACK_REACTION`,
  `ACK_REACTION_EMOJI`.)

#### Where the answer lands

- **Placement is part of answering**: thread vs. channel top level is the answering model's
  own call, message by message, with balanced calls defaulting to the thread. Channels where
  top-level replies are switched off are unaffected.
- **It can answer in the thread that's owed the answer** — an open question there, a promise
  made there, an earlier answer of its own that's now wrong — posting directly into that
  thread with at most a brief acknowledgment where it was standing. Same channel only, with
  receipts kept across restarts. (`ENABLE_POST_TO_THREAD_TOOL`.)
- **It can edit its own messages, never silently.** Reserved for a detail that would keep
  misleading people; the default correction is still a new message. Every edit posts an
  announcement in the edited message's thread first — a silent edit is structurally
  impossible — and only its own finalized replies from this turn are editable.
- **It can pin and unpin messages — only when asked.** Someone asks for it by message,
  it happens, and the reply says what happened; "already pinned" and "nothing pinned to
  remove" are honest answers, not errors. It never pins on its own initiative and never
  calls the tool just to check a pin. If Slack's answer is ambiguous mid-flight, the bot
  reads the pin list back before claiming success.
- **A finished answer survives being raced.** If new messages land between composing and
  posting, the bot re-reads and decides: post as written, revise, or drop because the room
  no longer needs it. An overtaken half-composed reply is dropped before it reaches Slack;
  unprompted channel replies post only when complete and still current. Every
  reconsideration and drop is recorded in the participation ledger.

#### Settings, policy, and memory

- **Per-channel participation levels — `on` / `mentions_only` / `off`** — set by anyone via
  the ⚙️ Configure button under bot replies, alongside reply placement and the channel's
  model, effort, and verbosity (hierarchy: personal < channel < per-thread; "each person's
  own setting" keeps the asker's preferences). `off` really means off — no replies even to
  @-mentions in that channel.
- **One standing channel policy** — the channel's ground rules as one authoritative text,
  editable from the modal or by telling the bot directly, and read by *both* the wake-up
  check and the reply, so the two can't diverge. Conditional grants ("jump in when it's
  clearly about the bots") are remembered with the condition intact instead of flipping a
  blanket setting; explicit instructions ("only reply when I tag you") change the setting.
  Any human whose message reached the bot can adjust settings — bots and apps can't, and a
  passing name-drop or quoted text can never flip anything.
- **Per-channel memory, model-managed and yours to edit**: durable facts (decisions,
  conventions, preferences) remembered, recalled, and updated by the bot's own tools, with a
  plain text box in the modal to review or correct them.
- **It knows its own settings**: asked "what's your participation setting here?", it reads
  the actual values instead of guessing from chat history.
- **It introduces itself when added to a channel** — once, publicly: a short hello, then a
  threaded read on what the channel is about composed from the channel's own messages, with
  a Configure button. Fires only for its own join, never in DMs, exactly once per channel.
  Needs the `member_joined_channel` event.
- **Newcomers aren't stopped at the door**: the first @-mention just gets answered; the
  settings invitation arrives quietly in a DM, once ever, clearly optional. First contact in
  a DM keeps the full walk-through.

#### Ambient memory (`ENABLE_AMBIENT_MEMORY`, on by default)

- **Links, images, and files shared in channels get quietly summarized in the background** —
  even when the bot doesn't reply — so a later "what did that chart say?" has real context.
  Only the summary and a pointer to the original are kept; content never persists. Notes age
  out (30-day default), deletions and edits propagate (`file_deleted` event), and a
  per-channel toggle sits in the ⚙️ modal.
- **Links are actually opened** by a hardened fetcher (private/internal addresses refused,
  size- and time-capped, redirects re-checked hop by hop); when a site blocks bots, Slack's
  link preview fills in. A `fetch_url` tool does the same on demand.

#### Boundaries

- **It only reads conversations you and it are both in**, declines the rest with uniform
  wording, and won't repeat a private channel's or DM's content into a shared room even when
  it could — it offers to continue in a DM instead. Search follows the same rule: full power
  in a DM; in a channel, hits from private conversations are left out.
- **`search_slack` is split by surface**: in a DM it searches the workspace through Slack's
  own index (permission-scoped, via the agent surface's `action_token`); in a channel it
  runs a keyword scan of *that channel* — history plus the replies inside its threads —
  which works on every turn, reports how much of the channel it managed to read, and reaches
  exactly what everyone in the room can already see.

#### Operator visibility

- **A participation ledger** (`logs/participation.jsonl`, `ENABLE_PARTICIPATION_TELEMETRY`)
  records every unprompted-message decision — woke or declined, replied/reacted/stayed
  silent, and why (silence carries one of eight explicit reasons) — plus stream builds,
  outbound receipts, reply reconsiderations, and message edits, with a checker
  (`tools/participation_ledger_check.py`) that validates a ledger end-to-end. A provider
  outage during the wake-up check is recorded as a failure, never scored as chosen
  restraint. Coalesced bursts link to the turn that covered them.

### 🔬 Added - Deep research and background jobs

Some questions deserve more than a fifteen-second answer. The bot recognizes those and
detaches the work — in DMs and channels alike.

- **It detaches the job and keeps talking.** Research and document builds run as background
  jobs; the thread stays usable the whole time, and a short "On it — working on this in the
  background." message lands before the status card so the card never just materializes.
- **The status card is a live to-do list**: the plan it wrote when it set off, steps ticking
  from ◦ to ✓, the current one called out, and a running tally (*23 web searches · 2
  MCP calls*). It revises the list as it learns. The card closes with a ✅ and what
  it delivered, or an honest ❌ and the reason — and a terminal card stops animating.
- **It comes back with the thing, not just the findings**: a deck, spreadsheet, or PDF built
  from what it researched, charts computed from real data, delivered without the scratch
  files. Findings arrive under their own byline — "ChatGPT [research: …]" — closing with
  what it used (*deep research · 4m 56s · effort high · tools: web_search*).
- **A running job can take mid-run updates** ("drop that section") via
  `update_background_job` — they appear on the card, prompt a todo revision, and updates
  that arrive too late are surfaced in the delivery reply as not-applied rather than
  silently claimed.
- **Work can be cancelled mid-run** via `cancel_background_job` — a job or an in-flight
  image generation, by id, with the reason on the card. A job already posting its results
  refuses the cancel; cancelling mid-build releases its container.
- **Corrections edit, not rewrite**: a job revising a file it already produced starts from
  that file's current content (fetched from Slack, extracted in memory, never stored) and
  makes point edits instead of rebuilding from scratch. Jobs are held to their sources — a
  claim the material doesn't establish is left out or marked unverified.
- **It knows what it has running**, so a passing remark can't spawn a duplicate build; a
  second job takes an actual ask, and two jobs can never write the same filename. Build-only
  jobs pass their worker's notes to the reply, so it can say what the build showed.
- **Nothing fails silently**: API errors, timeouts, empty results, and failed posts each
  surface as one honest line. Two jobs per thread at once.

Flags: `ENABLE_DEEP_RESEARCH` (default **on**), `DEEP_RESEARCH_REASONING_EFFORT` (high),
`DEEP_RESEARCH_TIMEOUT` (600s), `DEEP_RESEARCH_MAX_PER_THREAD` (2), `ENABLE_RESEARCH_LABEL`
(on — the byline needs `chat:write.customize`; without it the bot posts plainly).

### 📊 Added - It can write and run code, and hand you the file

- **Charts are computed, never drawn.** "Chart this" goes to a Python sandbox working on
  your actual data — previously it could be routed to the image model, which drew a
  plausible chart with invented numbers. Anything the code writes (`.png`, `.xlsx`,
  `.docx`, `.pptx`, `.csv`, `.pdf`) uploads back into the thread; executables, archives,
  and macro-enabled Office files are never handed back.
- **The scratch space survives the turn**: each thread gets its own sandbox, so "now add a
  trendline" reuses what was computed. It goes cold after ~20 minutes idle (an API limit);
  a revived thread quietly gets a fresh one.
- **Long builds don't freeze the reply**: work that takes minutes goes to a background job
  with a live status card; quick sandbox work stays inline. Running code is not an outside
  source, so it doesn't appear in the "Tools Used" footer.

Flags: `ENABLE_CODE_INTERPRETER` (on), `ARTIFACT_MAX_FILES` (4), `ARTIFACT_MAX_MB` (25),
`ARTIFACT_ALLOWED_EXTENSIONS`, `CODE_INTERPRETER_CONTAINER_TTL_MINUTES` (20 — the API
maximum), `CODE_INTERPRETER_CONTAINER_REUSE_MINUTES` (15).

### 🎨 Changed - Images and code are the same conversation now

- **The pre-flight image/text router is gone.** Generating, editing, and running code are
  tools the model picks while thinking — so one turn can generate a cover image, compute a
  chart from your numbers, and assemble both into a `.pptx`. (`ENABLE_IMAGE_TOOLS`, on;
  off restores the old classifier.)
- **Image generation runs in the background**: the image posts itself when ready and the
  thread keeps moving; several can cook at once (`MAX_CONCURRENT_IMAGE_GENERATIONS`,
  default 5 per thread; `API_TIMEOUT_IMAGE`, 300s). Edits wait their turn, and an
  acknowledgment mid-generation ("thanks!") is no longer misread as another image request.
- **It edits the image you meant** — picked by name from the thread's actual images, asking
  when genuinely ambiguous — and **it looks at what it produced**, so it can flag a result
  that drifted off the brief instead of presenting it as a success. It can also re-open an
  older image when a question turns on fine detail, and in DMs it finds images from earlier
  top-level messages.
- **Images are read at full resolution** — screenshots of tables, logs, and serial numbers
  stop coming back subtly wrong. Formats the API won't take (BMP, TIFF, ICO, anything
  Pillow decodes) convert to PNG in memory; truly corrupt files get an honest note.
- **Your image settings reach the API on every path** (quality on edits, format and
  compression on generation), the "Enhanced Prompt" wall of text is gone, and image jobs
  show a live ticking checklist (`ENABLE_PROGRESS_CHECKLIST`) with an "Uploading…" stage
  that waits for the image to actually land in Slack instead of guessing.

### 📄 Changed - Smarter, lighter document handling

- **Uploads become a concise summary in the conversation** (spreadsheets show
  sheets/columns/sample rows); when you ask for specifics the bot re-reads the original from
  Slack on demand. PDFs are read natively by the model (`ENABLE_NATIVE_FILE_INPUT`, on) —
  tables, charts, and scanned pages are actually visible to it.
- **Content is never stored and never touches disk** — the DB keeps only a summary and a
  Slack reference; files process in memory. Deleting a file from Slack removes it from the
  bot's reach entirely. Old summaries slim down after `DOCUMENT_RETENTION_DAYS` (90) instead
  of vanishing.
- **Scanned PDFs stay readable after the first turn**: image-only pages are OCR'd on demand
  (`ENABLE_PDF_OCR`, on; `OCR_MAX_PAGES`, 20 — past the cap it says so loudly). Needs the
  `tesseract-ocr` + `poppler-utils` system packages; without them it degrades to an honest
  "text not extractable" note.
- **~100 file extensions extract inline** — code and config files, `.rtf`, `.eml`, Jupyter
  notebooks, tab/pipe-separated data, and more. Secrets are deliberately refused: `.env`,
  `.pem`, `.key` and friends are never ingested, even mislabeled.
- **Slack canvases are readable documents** — converted to markdown on arrival, via
  `read_document`, in cold rebuilds, and in ambient memory (previously every canvas read as
  "deleted/unavailable" because Slack serves them as HTML, which looked like a login page).
- **Files are readable across the channel**, not just the thread they landed in — and
  findable, because filenames ride the channel history the bot sees. Same channel only;
  DMs stay private to the DM.
- **Slack-native tables, forwarded posts, link unfurl cards, and webhook attachments**
  render into context on every path — previously all silently dropped.
- **Failed attachments are news for the reply, not a warning card**: the reply itself says
  which file failed, why, and what to do. The static card remains only where no reply can
  carry the news. A message permalink pasted in chat is recognized as a conversation
  reference, not downloaded as a file.

### 🧾 Added - Canvases, for work that outlives the thread

- The bot can create the channel canvas (the one that gets a pinned tab), read, edit, and
  list canvases — including yours — amending in place instead of posting another copy. It
  names the canvas at creation, because Slack has no rename. (`ENABLE_CANVAS_TOOLS`, on;
  needs `canvases:read` / `canvases:write`.)

### 🧠 Added - Time, provenance, and tool memory

- **Every message it reads is stamped with when it was said**, in the sender's timezone —
  "last night" and "you asked an hour ago" mean something, and it can tell a stale thread
  from a live one (`ENABLE_MESSAGE_TIMESTAMPS`).
- **It remembers which tools it used** — each reply (and each image it posts) records the
  tools it ran, reinjected as a compact note when the thread is reread, so "did you actually
  look that up?" gets a real answer. Only tool names and neutral hints are kept, never
  results or your content (`ENABLE_TOOL_PROVENANCE`).
- **It stops retracting what it looked up**: results from data servers are remembered
  alongside the reply, and it's forbidden from taking back a fact it already gave because a
  fresh search missed. Overlong tool results are summarized preserving every URL, title,
  date, figure, and ID verbatim — not chopped at a character count.

### ⚡ Changed - Replies start seconds sooner, everywhere

Three dead waits were cut from every turn: the code sandbox is created lazily instead of up
front (the 1–15s pause in front of DM replies is gone), channel replies carry their own
placement instead of spending a model round on it, and the wake-up gate no longer sleeps a
flat 3 seconds on every ambient message. Measured on the dev bot: DMs 4–5s (was 4–18s),
mentions 7–10s (was 8–20s), ambient replies ~12s (was 15–22s).

### 💬 Changed - Slack surfaces, streaming, and delivery

- **Migrated to Slack's current agent view** (June 2026): greeting and suggested prompts on
  the `app_home_opened` surface; the assistant split-view and the per-message `action_token`
  behind DM workspace search come with it (see README — easy to lose on upgrade).
- **Native streaming** (`chat.startStream`/`appendStream`/`stopStream`) fully wired behind
  `SLACK_NATIVE_STREAMING` (code default `false`; the shipped `.env.example` turns it on) —
  classic edit-loop streaming remains the automatic fallback either way. Streamed replies
  credit their tools the same as non-streamed ones.
- **One clean "working" indicator**: Slack's native status bubble, rotating through a
  100-message pool (brand it with `STATUS_LOADING_MESSAGES_FILE`; per-stage texts in
  `status_messages/pipeline_messages.txt`; a missing or broken file can never break the
  bot). Nothing shows until the bot has committed to replying — no "Thinking…" flash on
  messages it declines, and the public context-usage banner is gone.
- **Replies come out once, and clean**: no "(edited)" stamps on channel-level replies, no
  double answers after a retry (it continues the reply you're already reading), no glued
  sentences around tool calls, and a staged reply keeps its opening words with streaming
  off. Long threaded replies no longer collapse behind "Show more" (the ⚙️ footer rides
  short replies; long ones post as plain text with the footer separate).
- **No busy rejections anywhere**: messages arriving mid-response are queued and answered
  together — DMs, threads, and channels. The "I'm busy, try again" behavior is retired.
- **Sturdier delivery**: links stay inline (`ENABLE_LINK_PREVIEWS=false` default), split
  replies retry a failed middle part and say so loudly if it stays lost, the same answer
  can't post twice after a transport hiccup, and a reply that never sent isn't remembered
  as said.
- **Feedback**: 👍/👎 under DM/assistant responses (`ENABLE_FEEDBACK_BUTTONS`, off by default; the strip
  appears once per thread), and thumbs reactions on any bot message count as the same
  signal. Feedback lands in a local table; nothing leaves your workspace.
- **A socket-liveness watchdog** logs a clear "socket presumed dead — restart likely
  required" if the Slack connection ever goes half-open (`SOCKET_LIVENESS_TIMEOUT`, 600s;
  0 disables), and a fatal startup error exits non-zero so supervisors restart it.

### 🩹 Fixed - Error messages that respect the reader

- The `Error Code / Type / Details` scaffold is retired; every user-facing error is one
  friendly line with a next step, and technical details stay in the logs. Nothing fails
  silently: an undownloadable file says so, a failed catch-up asks you to re-send, a broken
  Configure button tells you.

### 🔌 Changed - MCP hardening

- **Secrets out of `mcp_config.json`**: `${VAR_NAME}` placeholders in `headers` expand from
  `.env` at load; a server with unresolved variables is skipped with a warning naming them.
  Per-server `"enabled": false` parks a server without deleting it.
- **Startup health probe**: one reachable/unreachable line per server plus its discovered
  tools.
- **Failover survives multiple failing servers** (exclusions accumulate across retries),
  failures are detected from structured error codes first, and a config requesting
  `require_approval` other than "never" logs a clear warning instead of being silently
  ignored. The README's old `authorization` config shape never worked — corrected to
  `headers`.

### ✨ Changed - Prompts modernized for current models

- Brief and conversational at channel top level, fuller detail in threads; the
  always-use-section-headers rule is gone. Image edits state exactly what changes and
  preserve everything else; generation prompts keep your explicit specifications verbatim.
  Multi-user threads no longer lose prompt-cache hits on every speaker change.

### 🛡️ Fixed - Pre-release hardening (full adversarial review)

A ground-up review of the whole codebase before v3 goes live — all fixes to unreleased v3
behavior, condensed: the channel-settings modal can't be bricked by a stored value or an
overlong description; bold/links/parentheses format correctly on every path; background
jobs can't silently drop a declared deliverable and slow multi-file builds keep what they
staged; thread history survives compaction with its images and documents; image-URL
fetching validates against internal addresses and caps downloads (SSRF/memory-exhaustion);
streaming handles the `incomplete`/`failed` terminal states; concurrent tool calls can't
exceed image caps or double-create a channel canvas; nightly backup/cleanup doesn't block
the event loop; and `beautifulsoup4` — imported but never declared — is in the lockfile.

Upgrade safety got the same pass: the v3 migrations back up **before** any write, a failed
migration step fails loudly by name instead of silently skipping the rest, nightly backups
actually run (the docs had promised them for years), retention never deletes the tagged
migration backups, and `.gitignore` now covers every `.env*` variant (with `.env.example`
explicitly re-included) so nothing env-shaped can slip into a commit.

### 🧹 Removed

- **Discord support** — the V2 Discord bot was never built (the launcher was a "Coming
  Soon" stub). The bot is Slack-only.
- **All pre-5.5 model support**: GPT-4 series, `gpt-5`, `gpt-5-nano`, `gpt-5-chat-*`,
  `gpt-5.1`–`5.4`, and `gpt-5-mini`, plus their dead API branches and one-off migration
  scripts.
- **`legacy/` (V1 bots)** and **`extract_metrics.py`** (it read the dropped `messages`
  table) — both still in git history.
- **`python-magic`** — nothing imported it, and it pulled in a `libmagic` system
  requirement for no reason.
- **Dead `.env` entries** (`DALLE_MODEL`, `DEBUG_MODE`, `MAX_CONCURRENT_THREADS`,
  `MESSAGE_TIMEOUT`) and stale settings-modal remnants from the GPT-4/5.x era;
  `.env.example` is reordered by audience — credentials up top, tuning at the bottom.

### 🧪 Changed - Test suite restored

- The unit suite is fully green again (1,185 tests, 0 failures) after years of rot;
  `make test` runs the entire suite instead of stopping at the first failure. Stale tests
  of removed behavior were deleted; tests of real behavior were repaired.

## [2.5.1] - 2026-05-11

### 🚀 Feature - GPT-5.5 Support

#### Added
- **`gpt-5.5` added to the model picker** in `/settings` (top of dropdown, above GPT-5.4)
- **`gpt-5.5` is the new default model** for new users and all existing users
- **MODEL_KNOWLEDGE_CUTOFFS entry**: `gpt-5.5` → "August 31, 2025"
- **One-time DB migration**: existing users on any pre-5.5 model are auto-swapped to `gpt-5.5` on first startup. Gated by a `gpt55_migrated` sentinel column so users who later pick another model via `/settings` aren't reset on subsequent restarts.

#### Changed
- **`GPT_MODEL` env default**: `gpt-5.4` → `gpt-5.5`
- **API parameter handling**: `gpt-5.5` follows the same hybrid pattern as `gpt-5.4` — supports `temperature`/`top_p` when `reasoning_effort=none`, otherwise forces temp=1.0. Same prompt caching (`prompt_cache_retention: 24h`).
- **Token limits**: `gpt-5.5` reuses the existing 1.05M context window config (`GPT54_MAX_TOKENS`) since it has the same context size

#### Not supported
- `gpt-5.5-pro` (different pricing tier, deferred)
- `gpt-5.5-instant` (ChatGPT-only, not on the API)

#### Cost impact
GPT-5.5 input pricing is roughly 2× GPT-5.4 ($5 vs $2.50 per 1M tokens). Output is ~1.5× ($30 vs ~$20). Expect API spend per conversation to roughly double after this upgrade.

#### Upgrade Instructions
Update your `.env`:
```
GPT_MODEL=gpt-5.5
```
On first startup, watch the logs for the one-time swap:
```
DB: One-time migration — swapped N user(s) to gpt-5.5
```
Users can still pick `gpt-5.4` (or any older supported model) per-user in `/settings`.

## [2.5.0] - 2026-05-11

### 🚀 Feature - GPT Image 2 Support with Per-User Model Picker

#### Added
- **gpt-image-2 as default image model**: Latest OpenAI image generation model (released April 21, 2026) with agentic reasoning, near-perfect text rendering, and multilingual support
- **Image model picker in `/settings`**: Users can toggle between `gpt-image-2` (latest) and `gpt-image-1` (legacy) per-user
- **`image_model` column in `user_preferences`**: New schema column with automatic migration for existing databases
- **Model-aware parameter filtering**: Dropdown options dynamically filter based on selected image model — modal rebuilds when picker changes

#### Changed
- **`GPT_IMAGE_MODEL` env var default**: `gpt-image-1` → `gpt-image-2`
- **Backend parameter guards**: `gpt-image-2` doesn't support `background=transparent` (coerced to `auto` with warning) and ignores `input_fidelity` (auto-handled by model)
- **UI behavior on v2 selection**: "Transparent" background option hidden; "Image edit style" radio block hidden (model auto-handles fidelity)

#### Fixed
- **OpenAIClient wrapper signatures**: Added `model` kwarg to `generate_image()` and `edit_image()` wrapper methods to propagate user selection through to API calls

### 🐛 Bug Fix - "Please configure your settings" Warning Loop

#### Fixed
- **Thread-scope save now flags user as onboarded**: Previously, saving `/settings` with scope = "thread" updated only the thread config and never flipped `user_preferences.settings_completed`. Users who only ever saved in-thread kept seeing the "⚠️ Please configure your settings" reminder on every DM, forever. Now any save (thread or global) marks the user as onboarded.
- **One-time backfill on startup**: Any user whose `user_preferences` row was created more than 24 hours ago is auto-flagged `settings_completed=1`. Long-standing users who got stuck in the warning loop are unstuck immediately on the next deploy. New users (<24h) still see the welcome flow as intended.

### 🔒 Security - CodeQL High-Severity Fixes

#### Fixed
- **Slack URL hostname check** (`image_url_handler.py`): Replaced substring matching (`'slack.com/files/' in url`) with proper `urlparse()` hostname validation. Attacker URLs like `https://evil.com/slack.com/files/x` could previously have leaked the Slack auth token off-platform. (CodeQL #2)
- **API key leak in test output** (`tests/integration/test_intent_classification.py`): Removed `print(f"API Key: {key[:20]}...")` which exposed the first 20 chars (sk- prefix + 16 chars of secret) in test stdout. Replaced with set/MISSING boolean. (CodeQL #1)

### 🔧 Improvement - Dependency Hygiene + pip-tools Lockfile

#### Added
- **pip-tools two-file layout**: `requirements.in` (human-edited source of truth) + `requirements.txt` (autogenerated lockfile with exact pins + sha256 hashes for every dep including transitives)
- **`make install`** — uses `--require-hashes` against the lockfile for reproducible + supply-chain-safe installs
- **`make lock`** — regenerates `requirements.txt` from `requirements.in` (run after editing the manifest)
- **`make lock-upgrade`** — bumps all deps to latest within `requirements.in` constraints
- **Dependabot v2 config** (`.github/dependabot.yml`): weekly Monday scan, grouped minor+patch updates, `versioning-strategy: lockfile-only`
- **Dependabot security updates enabled** on the repo (auto-PRs for CVEs)

#### Changed
- **All unpinned deps now have floor versions** (`python-dotenv`, `openai`, `slack_bolt`, `Pillow`, `requests`, `croniter`, `pytz`, `discord`) — improves reproducibility and CVE audit clarity
- **`openai>=2.0.0`** floor pinned explicitly to lock in Responses-API-compatible SDK family
- **Bumped floors** to current-installed versions across the board (tiktoken, aiohttp, aiosqlite, pytest, pytest-asyncio, pytest-mock, pytest-env, coverage, pdfplumber, python-docx, pandas)
- **`PyPDF2` → `pypdf`** migration: PyPDF2 was deprecated in 2022 and replaced by `pypdf` (same `PdfReader` API). Updated imports in `document_handler.py` + tests. `extraction_method` field renamed `PyPDF2_fallback` → `pypdf_fallback`.

#### Removed
- **`asyncio` from requirements.in**: it's a stdlib module; the PyPI package is an abandoned 2015 backport that shadows stdlib

#### Developer Workflow
When adding/removing a dep:
1. Edit `requirements.in`
2. Run `make lock`
3. Commit both `requirements.in` and `requirements.txt` together

#### Upgrade Instructions

**1. Update `.env`:**
```
GPT_IMAGE_MODEL=gpt-image-2
```

**2. Backup the database before deploying** (schema migration auto-runs on startup):
```bash
cp data/slack.db data/slack.db.bak-$(date +%Y%m%d)
```

**3. Install dependencies via the new lockfile workflow:**
```bash
make install
```
Old `pip install -r requirements.txt` still works but loses hash verification.

**4. On first startup, watch the logs for these one-time migration entries:**
```
DB: Successfully added image_model column and migrated N existing user(s) to gpt-image-2
DB: Backfilled settings_completed=1 for M pre-existing user(s)
```
Subsequent startups skip both (gated by column-exists check and the `WHERE settings_completed=0` filter).

## [2.4.0] - 2026-03-06

### 🚀 Feature - GPT-5.4 Support with 1M Context Window

#### Added
- **GPT-5.4 as default model**: 1.05M token context window (~920k usable input)
- **Temperature/Top P for GPT-5.4**: Available when reasoning is set to None, dynamically shown/hidden in settings modal
- **Migration script**: `migrate_to_gpt54.py` to bump existing users (dry run by default)
- **Prompt caching**: Enabled for GPT-5.4 (24h retention)

#### Changed
- **Token limits fully model-aware**: Removed legacy flat `thread_max_token_count` usage; all paths now use `get_model_token_limit(model)`
- **API parameter handling**: GPT-5.4 with reasoning=none passes through temperature/top_p, otherwise forces temp=1.0

#### Fixed
- **Reasoning level compatibility**: Migration converts `minimal` (GPT-5/5-mini only) to `low` for GPT-5.4

#### Upgrade Instructions
Add these new environment variables to your `.env`:
```
GPT_MODEL = "gpt-5.4"
GPT54_MAX_TOKENS = "1050000"
GPT54_TOKEN_BUFFER_PERCENTAGE = "0.876"
```
Existing variables (`TOKEN_BUFFER_PERCENTAGE`, `TOKEN_CLEANUP_THRESHOLD`, etc.) do not need to change.

Run the migration to update existing user preferences:
```bash
python3 migrate_to_gpt54.py --db data/slack.db          # dry run
python3 migrate_to_gpt54.py --db data/slack.db --apply   # apply
```

## [2.3.6] - 2026-01-07

### 🐛 Bug Fix - MCP Error Handling & Retry UX

#### Fixed
- **MCP Graceful Fallback**: Improved error handling when MCP servers fail
  - Errors no longer shown directly to Slack users
  - Bot gracefully retries without the failing MCP server
  - Clear attribution shows which tools succeeded vs failed
- **Streaming on MCP Retry**: Fixed unnecessary fallback to non-streaming
  - Previously ANY retry fell back to non-streaming path
  - Now streaming continues when only MCP failed (streaming itself worked)
- **Retry Status Messages**: Non-streaming retries now show cycling progress updates
  - Added progress updater for retry scenarios
  - Uses proper emojis from config instead of hardcoded values

#### Changed
- **Status Message Emojis**: Now uses `circle_loader_emoji` from config for retry states
- **Tools Attribution**: Shows "(failed: server-name)" when MCP server couldn't be reached

## [2.3.5] - 2026-01-07

### 🐛 Bug Fix - MCP Authentication Headers

#### Fixed
- **MCP Headers Support**: Fixed authentication not being passed to MCP servers
  - Code was looking for `authorization` key but OpenAI expects `headers` object
  - Now correctly passes `headers` (including `Authorization: Bearer ...`) to OpenAI API
  - MCP servers requiring authentication will now work properly

#### Changed
- **MCP Example Config**: Updated `mcp_config.example.json` with correct format
  - Changed from incorrect `authorization` object to proper `headers` format
  - Simplified from ~225 lines to 39 lines with clear, copy-paste-ready examples
  - Shows four common patterns: public server, Bearer auth, custom header, tool whitelist

## [2.3.4] - 2025-12-16

### 🔧 Improvement - Image Quality Auto Option

#### Changed
- **Auto Quality Default**: Added 'auto' option for image quality and set as new default
  - Lets the model decide quality level based on prompt complexity
  - Available options now: auto, low, medium, high

## [2.3.3] - 2025-12-16

### 🚀 Feature - Image Quality & Background Settings

#### Added
- **Image Quality Setting**: User-configurable quality for image generation
  - Options: Auto, Low (faster/cheaper), Medium (balanced), High (best quality)
  - Exposed in `/chatgpt-settings` modal under Image Generation
- **Image Background Setting**: User-configurable background type
  - Options: Auto, Transparent, Opaque
  - Exposed in `/chatgpt-settings` modal under Image Generation
- **Database Migrations**: Automatic schema updates for existing users
  - New columns added with smart defaults on bot startup
  - No manual intervention required

#### Changed
- **Default Image Model**: Updated to `gpt-image-1.5` in `.env.example`
- **Documentation**: Updated README with GPT-5.2 model references

#### Removed
- **Deprecated Settings**: Removed `image_style` parameter (was DALL-E 3 only)

## [2.3.2] - 2025-12-15

### 🐛 Bug Fix - Streaming Blank Message & Pagination Orphan

#### Fixed
- **Vision Streaming Blank Updates**: Fixed race condition causing messages to briefly go blank during streaming
  - Root cause: `progress_task.cancel()` only requests cancellation, takes effect at next await point
  - Without awaiting, progress_task could overwrite streamed content with stale text
  - Now properly awaits cancellation before proceeding with streaming updates
- **Vision Pagination Orphan**: Fixed "Continued in next message..." appearing without Part 2
  - Vision handler had no overflow/pagination logic
  - Added full overflow handling matching text.py pattern with intelligent split points
- **Async Callback Support for Vision**: Added async callback support to vision API
  - Vision streaming callbacks can now properly await async operations
  - Matches pattern already used in responses.py for text streaming

#### Changed
- **Safety Margin Increase**: Increased overflow detection margin from 330 to 600 chars
  - Ensures overflow triggers before messaging layer's backup truncation at 3700 chars
  - Prevents orphaned "continued" messages from backup truncation

## [2.3.1] - 2025-12-15

### 🔧 Improvements - MCP Citation Stripping & Tool Attribution

#### Changed
- **MCP Citation Stripping**: Moved citation stripping from streaming layer to Slack messaging layer
  - Single point of control for all message types (streaming, non-streaming, updates)
  - Enhanced regex patterns to catch additional MCP citation formats
  - Properly handles tool-generated citations (`read_documentation`, `get_library`, etc.)
  - Web search citations preserved as clickable links
- **MCP Tool Attribution**: "Used Tools" footer now shows specific MCP server names
  - Format changed from `Used Tools: mcp` to `Used Tools: MCP (aws_knowledge, context7)`
  - Groups multiple MCP servers under single "MCP" label
  - Extracts server_label from `response.output_item.done` events for accurate attribution

#### Fixed
- **Citation Display**: Fixed MCP citations rendering as emoji + backend strings in Slack messages
- **Tool Attribution Accuracy**: Now correctly identifies which MCP servers were invoked during a response

## [2.3.0] - 2025-01-15

### 🚀 Feature - GPT-5.1 Model Support & Performance Optimizations

#### Added
- **GPT-5.1 Model Support**: Added GPT-5.1 as a new model option with enhanced capabilities
  - New "None" reasoning_effort option with adaptive reasoning
  - Automatic reasoning depth adjustment based on query complexity
  - 24-hour prompt caching for GPT-5.1 across all API calls (chat, vision, intent classification)
  - Web search now works with all reasoning levels including "none"
  - Separate settings UI for GPT-5.1 with dedicated reasoning options
  - Future-proof support for gpt-5.1-mini (not yet released)
- **Migration Script**: Created `scripts/migrate_users_to_gpt51.py` for automated user migration from GPT-5 to GPT-5.1
- **Configuration Updates**:
  - Added `gpt-5.1` to MODEL_KNOWLEDGE_CUTOFFS
  - Updated model dropdown in settings modal to include GPT-5.1 as top option
  - Added `_add_gpt51_settings()` method with new reasoning options
  - Changed default UTILITY_MODEL from gpt-4.1-mini to gpt-5-mini in .env.example

#### Changed
- **Reasoning Options**:
  - GPT-5.1 uses "none/low/medium/high" (replaces "minimal" with "none")
  - GPT-5 retains "minimal/low/medium/high" (backward compatible)
  - GPT-5.1 removes web_search + minimal reasoning constraint
- **API Integration**:
  - Added prompt caching (`prompt_cache_retention="24h"`) for GPT-5.1 in:
    - Main chat responses (streaming and non-streaming)
    - Vision analysis (streaming and non-streaming)
    - Intent classification (for future gpt-5.1-mini support)
  - Enhanced model detection logic in responses.py
  - Added `reasoning_level_gpt51` action handler for Slack modal interactions
- **System Prompt Optimization**: Moved date/time context to end of system prompt to maximize prompt caching effectiveness (90% cost savings on cached tokens)

#### Fixed
- **MCP Settings Preservation**: Fixed bug where MCP settings were lost when switching between GPT-4 and GPT-5 models
  - Validation no longer forces `enable_mcp=False` for GPT-4 users
  - Preserves user's MCP preference when switching back to GPT-5
  - Database now retains MCP setting even when using non-GPT-5 models

#### Notes
- GPT-5 model remains unchanged for backward compatibility
- Users can explicitly opt into GPT-5.1 via settings modal
- Run migration script manually to update existing GPT-5 users to GPT-5.1
- Reasoning effort preferences are model-specific and may need adjustment when switching models

## [2.2.3] - 2025-11-10

### 🐛 Bug Fix - MCP Settings Persistence

#### Fixed
- **MCP Toggle Persistence**: Fixed bug where MCP toggle changes in settings modal were not persisting to the database
  - Added `enable_mcp` to boolean fields list in `update_user_preferences()` (sync/async)
  - Added boolean conversion in `get_user_preferences()` (sync/async)
  - Added to thread config propagation in `get_or_create_thread_async()`
- MCP settings now correctly save and load across sessions for both global and thread-specific configurations

## [2.2.2] - 2025-11-07

### 🐛 Bug Fix - MCP Tool Attribution

#### Fixed
- **MCP Tool Attribution Accuracy**: Fixed bug where bot reported all available MCP servers in "Used Tools" footer instead of only servers actually invoked
  - Non-streaming: Detects tools via response.output inspection
  - Streaming: Detects tools via search_counts tracking
  - Both modes now show "Used Tools: mcp" only when MCP was actually invoked

#### Changed
- Simplified MCP attribution to show generic "mcp" label instead of individual server names
- Added `return_metadata` parameter to response API for tool usage tracking

## [2.2.1] - 2025-11-07

### 📝 Configuration & Documentation

#### Added
- **MCP Environment Variables**: Added MCP configuration to `.env.example`
  - `MCP_ENABLED_DEFAULT`: Enable MCP by default for new users
  - `MCP_CONFIG_PATH`: Path to MCP server configuration file
- MCP architecture documentation

## [2.2.0] - 2025-11-07

### 🎉 Major Feature - Model Context Protocol (MCP) Integration

#### Added
- **MCP Support (Beta)**: Full Model Context Protocol integration for GPT-5 models
  - Server configuration management via `mcp_config.json`
  - Database schema for caching MCP tool definitions
  - MCPManager handles server validation and tool discovery
  - Settings UI toggle for enabling/disabling MCP (GPT-5 only)
  - Dynamic MCP server inclusion in tools array
- **Citation & Attribution System**:
  - Strip MCP citations while preserving web_search citations (clickable links)
  - Unified tools attribution at end of responses
  - Clean API messages by removing attribution before OpenAI submission
- **Error Handling & Retry Logic**:
  - Graceful MCP connection failure handling with retry logic
  - Exclude failed MCP servers from retry attempts
  - User-friendly error messages for connection issues
  - Show failed servers in tools attribution
- **UI & Status Updates**:
  - MCP status messages during tool discovery and execution
  - Track MCP call counts with generic "MCP call #N" messages
  - Settings modal integration for GPT-5 models
  - Beta feature notice in documentation

#### Changed
- Updated README with MCP configuration instructions and Slack scope requirements
- Enhanced MCP config example with comprehensive documentation
- Added MCP metrics gathering for monitoring

## [2.1.5] - 2025-09-30

### 🐛 Bug Fix - Message Pagination

#### Fixed
- **Overflow Message Display**: Fixed continuation messages not appearing in thread when response exceeded Slack's message length limit
  - Changed thread_id parameter from thinking_id (status message timestamp) to message.thread_id (actual thread timestamp)
  - Continuation messages now properly appear in correct thread and trigger pagination if still too long
  - Full message content was always correctly stored in database - this was purely a display bug affecting Slack message delivery

## [2.1.4] - 2025-09-24

### 🎯 Configuration, Session Management & Licensing Update

#### Added
- **MIT License**: Added open source MIT license to the project
- **Database Directory Configuration**: New `DATABASE_DIR` environment variable for customizable database location
- **Modal Session Database Storage**: Settings modal sessions now stored in database instead of Slack metadata
- **Modal Session Cleanup**: Automatic cleanup of orphaned settings modal sessions during daily maintenance

#### Fixed
- **Hardcoded Timeouts Removed**: All text operations now respect configured `API_TIMEOUT_STREAMING_CHUNK` value instead of hardcoded 150s
- **Dead Code Cleanup**: Removed unused `text_high_reasoning` operation type that was never utilized
- **Slack Metadata Size Limits**: Resolved issues with oversized private_metadata by moving session data to database

#### Changed
- **Settings Modal Architecture**: Migrated from storing full session state in Slack's private_metadata to database-backed sessions with UUID references
- **Timeout Configuration**: Text operations (intent classification, prompt enhancement, normal text, text with tools) now use environment-configured timeouts
- **Database Path Flexibility**: Database and backup directories now use configurable path from `DATABASE_DIR` setting

## [2.1.3] - 2025-09-18

### 🐛 Settings & Configuration Fixes

#### Fixed
- **Default Values Correction**: Fixed incorrect default values for `reasoning_effort` and `verbosity` in user preferences
- **Settings Modal Defaults**: Ensured proper default values are applied when creating new user preferences

## [2.1.2] - 2025-09-17

### 🔧 Logging & Thread Safety Improvements

#### Fixed
- **Logger Thread Safety**: Updated logger implementation for async/thread safety paradigms after refactor
- **Log Rotation Issues**: Fixed problems with log file rotation under concurrent access
- **Import Errors**: Fixed missing imports in refactored modules

#### Changed
- **Message Processor Restoration**: Reverted accidental restoration of monolithic message processor, re-applied modular version

## [2.1.1] - 2025-09-16

### 🚀 Enhanced Streaming Reliability & UX Improvements

#### Fixed
- **User Context**: Fixed user timezone/context not being injected after async refactor
- **Settings Modal**: Fixed reasoning level being lost on mobile when toggling web search
- **Streaming Reliability**: Fixed text truncation when Slack API updates fail (17/18 success case)
- **Message Overflow**: Fixed transitions with proper continuation handling
- **Part Labels**: Fixed "Part X" labels disappearing during streaming updates
- **Loading Indicators**: Fixed enhanced prompt loading indicators not being removed properly

#### Changed
- **Timeout Adjustments**: Increased all text operation timeouts to 2.5 minutes minimum
- **Progress Feedback**: Added humorous progress messages after 30s and 60s+ for long operations
- **Image Analysis**: Added progress monitoring to image analysis operations
- **Timeout Handling**: Improved to only warn (never fail) on chunk timeouts

## [2.1.0] - 2025-09-16

### 🎉 Major Async/Await Refactor & Critical Stability Fixes

#### Changed
- **Async/Await Migration**: Migrated critical components to async/await pattern to fix concurrency issues
- **Thread Management**: Added AsyncThreadStateManager and AsyncThreadLockManager for proper synchronization
- **Database Operations**: Implemented async database methods running in parallel with sync versions

#### Fixed
- **Database Commits**: Fixed missing commits in async methods (save_thread_config_async, cache_message_async, etc.)
- **Settings Modal**: Fixed not preserving pending messages for new user flow
- **Web Search Persistence**: Fixed checkbox not persisting after save
- **Boolean Conversions**: Fixed issues in async database methods
- **Thread Config**: Fixed retrieval issues under concurrent load
- **Race Conditions**: Eliminated crashes under concurrent load

#### Added
- **Comprehensive Testing**: Expanded test coverage for async operations
- **Load Testing**: Verified stability under production workloads

## [2.0.4] - 2025-09-16

### 🐛 Critical Bug Fix - Bot Hanging Resolution

#### Fixed
- **Removed problematic `timeout_wrapper` that was causing zombie threads and bot hanging**
  - The wrapper was creating daemon threads that continued running after timeouts
  - These threads held HTTP connections, eventually exhausting the connection pool
  - Bot would become unresponsive after multiple timeouts, requiring manual restart
- Now using OpenAI SDK's native timeout handling via httpx
- Bot no longer hangs after consecutive timeout errors

#### Changed
- Improved timeout error messages to clearly indicate OpenAI as the source
  - "OpenAI Timeout" instead of generic "Taking Too Long"
  - "OpenAI's API is not responding" with specific timeout duration
  - All user-facing messages now explicitly mention OpenAI service issues
- Updated tests to remove references to deleted `timeout_wrapper`

#### Added
- Integration tests for intent classification model comparison
- Better timeout tracking and logging for diagnostics

## [2.0.3] - 2024-12-15

### 🔧 Code Quality & Reliability Improvements

#### Changed
- Refactored codebase to improve maintainability and reliability
- Cleaned up unused imports across all modules
- Fixed unused variables (`channel`, `truncated`, `content_preview`, `removed_msg`, etc.)
- Replaced bare except clauses with specific `Exception` handling
- Cleaned up f-string placeholders without variables
- Improved custom instructions handling in main prompt

#### Added
- Comprehensive timeout error handling test suite (`test_timeout_error_handling.py`)
- 586 new test cases covering various error scenarios
- Better error context and recovery strategies

#### Fixed
- All linting issues identified by ruff and pyright diagnostics
- Improved exception propagation throughout the codebase

## [2.0.2] - 2024-12-14

### 🐛 Bug Fixes

#### Fixed
- Prevented infinite retry loop on OpenAI timeout errors
- Reduced duplicate logging in error scenarios
- Improved timeout handling with proper circuit breaker implementation

## [2.0.1] - 2024-12-13

### ✨ Features & Documentation

#### Added
- Context-aware vision enhancement for better screenshot handling
- Slack app manifest file for easy app configuration
- Slack app commands documentation in README

#### Changed
- Made vision prompt enhancement more intelligent based on image context
- Improved handling of screenshot analysis

#### Developer
- Added debugging capabilities for Slack shortcut handlers (later reverted)

## [2.0.0] - 2024-09-12

### 🎉 Major Release - Complete V2 Rewrite

This release represents a complete rewrite of the ChatGPT Bots project, focusing on production stability, user experience, and advanced AI capabilities.

### ✨ New Features

#### Core Architecture
- **Responses API Migration**: Migrated from OpenAI's Chat Completions API to the new Responses API for advanced tool calling. The Chat Completions API is now deprecated.
- **Stateless Design**: Platform (Slack) as source of truth with dynamic context rebuilding
- **Abstract Base Client**: Modular architecture supporting multiple platforms
- **SQLite Persistence**: User preferences, thread settings, and message caching
- **Thread Management**: Concurrent request handling with proper locking mechanisms

#### User Experience
- **Interactive Settings Modal**: Configure preferences via `/chatgpt-settings` command
- **Thread-Specific Settings**: Different configurations per conversation
- **Custom Instructions**: Personalized AI behavior per user
- **Multi-User Context**: Proper handling of shared conversations with username tracking
- **Welcome Flow**: First-time user onboarding with guided setup

#### AI Capabilities
- **Intelligent Intent Classification**: Automatic detection of image/text/vision/edit requests
- **Image Generation & Editing**: Natural language image creation and modification
- **Vision Analysis**: Process uploaded images with detailed descriptions
- **Document Processing**: Extract and analyze PDFs, Office files, code files
- **Web Search Integration**: Current information retrieval (GPT-5 models)
- **Streaming Responses**: Real-time message updates with circuit breaker protection

#### Models & Configuration
- **Multi-Model Support**: GPT-5, GPT-5 Mini, GPT-4.1, GPT-4o
- **Dynamic Parameters**: Model-specific settings (reasoning_effort, verbosity for GPT-5)
- **Token Management**: Smart trimming with configurable thresholds
- **Utility Models**: Separate models for different tasks (analysis, utilities)

### 🔧 Technical Improvements

#### Performance
- Thread-safe operations with comprehensive locking
- SQLite WAL mode for concurrent database access
- Automatic message trimming at 80% token capacity
- Circuit breaker pattern for streaming failures

#### Testing
- 100+ unit tests with 80%+ coverage
- Integration tests for OpenAI API interactions
- Load testing verified with production workloads
- Comprehensive test fixtures and mocks

#### Developer Experience
- Makefile for common operations
- Structured logging with rotation
- Environment-based configuration
- Comprehensive error handling
- Type hints throughout codebase

### 📝 Configuration Changes

#### New Environment Variables
- `SETTINGS_SLASH_COMMAND`: Customizable settings command
- `DEFAULT_REASONING_EFFORT`: GPT-5 reasoning depth
- `DEFAULT_VERBOSITY`: Response detail level
- `UTILITY_REASONING_EFFORT`: For quick operations
- `ANALYSIS_REASONING_EFFORT`: For complex tasks
- `TOKEN_BUFFER_PERCENTAGE`: Dynamic token limits
- `ENABLE_WEB_SEARCH`: Web search capability
- `ENABLE_STREAMING`: Real-time responses
- Multiple streaming configuration options

#### New Slack Scopes
- `groups:history`: Private channel access
- `users:read`: Workspace member information
- `users:read.email`: Email address access

### 🐛 Bug Fixes
- Fixed race conditions in concurrent message processing
- Resolved settings persistence issues under load
- Fixed scope selection logic for new vs existing users
- Addressed oversized Slack message handling
- Fixed thread context mixing in shared conversations

### 📚 Documentation
- Comprehensive README with setup instructions
- Detailed CLAUDE.md for AI assistant guidance
- SQLite integration plan
- User settings modal design document
- Responses API implementation details
- Test documentation and templates

### ⚠️ Breaking Changes
- Discord support temporarily removed (V2 rewrite in progress)
- Changed from Chat Completions to Responses API
- New database schema
- Updated environment variable structure
- Modified logging configuration

### 🔄 Migration Guide

1. **Database Migration**: No migration path from V1 - fresh install
2. **Environment Variables**: Update `.env` using `.env.example` as template
3. **Slack App**: Add new required scopes in Slack App settings
4. **Model Selection**: Choose appropriate GPT model and defaults in configuration
5. **Custom Instructions**: Users should configure via `/chatgpt-settings`


### 🙏 Acknowledgments
Special thanks to all testers who participated in load testing and helped identify edge cases.

---

## Previous Versions

For changes prior to v2.0.0, please refer to git history.