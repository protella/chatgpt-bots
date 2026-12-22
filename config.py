"""
Configuration module for Slack Bot V2
Handles all environment variables and default settings
"""
import logging
import math
import os
import random
import re
from functools import lru_cache
from dotenv import load_dotenv
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

load_dotenv()


def _env_list(var_name: str, default: list, sep: str = ",") -> list:
    """Parse a comma-separated env var into a clean list, falling back to `default`.

    Trims whitespace and drops empty entries. If the var is unset or resolves to an
    empty list, the sane `default` is used.
    """
    raw = os.getenv(var_name)
    if raw is None:
        return list(default)
    items = [part.strip() for part in raw.split(sep)]
    items = [item for item in items if item]
    return items or list(default)


# F20: syntactic gate for a Slack emoji shorthand name (no colons). Any name that passes
# is offered to Slack's reactions.add, whose own invalid_name error is the semantic
# backstop; this only rejects obvious garbage so a malformed model arg never hits the API.
_EMOJI_NAME_RE = re.compile(r"^[a-z0-9_+'-]{1,64}$")


def valid_emoji_name(name: str) -> bool:
    """True if `name` is a syntactically plausible Slack emoji shorthand (lowercase name
    charset, sane length; no colons)."""
    return bool(name) and bool(_EMOJI_NAME_RE.match(name))


def _resolve_repo_path(path: str) -> str:
    """Resolve a relative path against the repo root (this file's directory)."""
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), path)


@lru_cache(maxsize=8)
def _load_message_file(path: str) -> tuple:
    """Load a message file: one message per line, '#' comments and blanks skipped.

    Returns a tuple (hashable for the cache); empty on any read problem — callers
    fall back to their defaults, a missing file must never break the bot.
    """
    try:
        with open(_resolve_repo_path(path), encoding="utf-8") as f:
            return tuple(
                line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")
            )
    except OSError:
        return ()


@lru_cache(maxsize=8)
def _load_stage_map(path: str) -> dict:
    """Parse a [stage]-sectioned message file into {stage: (variants...)}."""
    stages: Dict[str, list] = {}
    current: Optional[str] = None
    for line in _load_message_file(path):
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            stages.setdefault(current, [])
        elif current:
            stages[current].append(line)
    return {k: tuple(v) for k, v in stages.items() if v}


def pipeline_status_markers() -> tuple:
    """Every pipeline variant text, for recognizing our own transient status lines
    when rebuilding history (templated variants truncated at their first
    placeholder; very short prefixes dropped — too generic to match on).
    """
    try:
        stage_map = _load_stage_map(config.pipeline_messages_file)
        markers = (
            v.split("{", 1)[0].strip() if "{" in v else v
            for variants in stage_map.values() for v in variants
        )
        return tuple(m for m in markers if len(m) >= 8)
    except Exception:
        return ()


def pipeline_status(stage: str, default: str, **fmt) -> str:
    """Pick a random status variant for a pipeline stage.

    Variants come from config.pipeline_messages_file ([stage] sections); `fmt`
    fills {placeholders} in the chosen variant. Any problem — unknown stage,
    unreadable file, placeholder mismatch — falls back to `default` (which the
    caller passes already formatted).
    """
    try:
        variants = _load_stage_map(config.pipeline_messages_file).get(stage)
        if not variants:
            return default
        text = random.choice(variants)
        return text.format(**fmt) if fmt else text
    except Exception:
        return default


# Model knowledge cutoff dates
# Supported models: gpt-6.3-astra (default), gpt-6.2-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna
# (gpt-6-luna doubles as the utility model)
MODEL_KNOWLEDGE_CUTOFFS = {
    # GPT-6.3 Astra (1.05M context, 128K max output, verified December 11, 2026)
    "gpt-6.3-astra": "May 18, 2026",
    # GPT-6.2 Astra + Sol (1.05M context, 128K max output, released November 17, 2026)
    "gpt-6.2-astra": "May 18, 2026",
    "gpt-6.2-sol": "June 1, 2026",
    "gpt-6.1-terra": "June 1, 2026",
    "gpt-6-luna": "May 18, 2026",

    # Default fallback
    "default": "January 1, 2024"
}

# The full user-selectable model set (order = modal display order)
SUPPORTED_CHAT_MODELS = ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra",
                         "gpt-6-luna"]

# What OPENAI_SERVICE_TIER may say. `standard` is OUR name for "send no service_tier at all" —
# the API's own default is the literal `"default"` and it does not accept `"standard"`, so the
# parameter is omitted rather than sent. `fast` buys up to 2.5x faster output at 2x price and is
# honored only on the models below; everything else pays standard rates for nothing.
SUPPORTED_SERVICE_TIERS = ("standard", "fast")
# All verified live: `service_tier="fast"` returns 200 on each (5.6-sol/astra 2026-09-08;
# gpt-6-luna 2026-09-23; gpt-6.1-sol 2026-09-29; gpt-6.1-terra 2026-10-28; gpt-6.2-astra and
# gpt-6.2-sol 2026-11-17; gpt-6.3-astra 2026-12-11; served tier echoes `fast`).
FAST_SERVICE_TIER_MODELS = frozenset({"gpt-6.1-terra", "gpt-6-luna",
                                      "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"})

# A retired chat model -> the model that replaced it. Lineup policy (owner, 2026-12-12): each
# model class keeps at most two versions, the current one and the one before it; everything older
# is retired, and a retired model is never brought back. That retired every GPT-5 model, each to
# the same-tier GPT-6 model (5.5 to Astra). GPT-6.2 Astra stays selectable as Astra's previous
# version; its users were moved to GPT-6.3 Astra once by the fenced "gpt-6.3 astra move" DB step.
# Read by the every-boot DB normalizer (user prefs, thread overrides, channel settings), which
# maps every retired id on every boot, and, through `canonical_model`, by config construction,
# the composed thread config and the settings modals. Every entry points straight at the CURRENT
# successor (gpt-6-sol and gpt-6-astra skip the intermediate releases), so one lookup is always
# enough: nothing here chains.
RETIRED_MODEL_SUCCESSORS = {
    "gpt-6-sol": "gpt-6.2-sol",
    "gpt-6.1-sol": "gpt-6.2-sol",
    "gpt-6-astra": "gpt-6.3-astra",
    "gpt-5.6-sol": "gpt-6.2-sol",
    "gpt-5.6-terra": "gpt-6.1-terra",
    "gpt-5.6-luna": "gpt-6-luna",
    "gpt-5.5": "gpt-6.3-astra",
}


def canonical_model(model: Optional[str]) -> Optional[str]:
    """`model` with a retired id replaced by its successor; anything else unchanged.

    ONE exact, single-step lookup in `RETIRED_MODEL_SUCCESSORS` (which never chains), shared by
    every place a stored or configured model id can still name a retired release. None and the
    empty string pass through as they are, so "inherit" and "no override" keep their meaning.
    """
    if not model:
        return model
    return RETIRED_MODEL_SUCCESSORS.get(model, model)

# The image models a channel or a person may select. Promoted here from the literal that used to
# live inside the personal modal so the modal's option list and the channel resolver's allowlist
# are the same object and cannot drift apart. Deliberately NOT a schema CHECK on
# `channel_settings.image_model`: the lineup changes, and a constraint would turn adding a model
# into a migration.
SUPPORTED_IMAGE_MODELS = ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst",
                          "gpt-image-2", "gpt-image-1")

# The verbosity vocabulary, for the same reason: the channel modal's option list, the channel
# resolver's allowlist and the boot check on DEFAULT_VERBOSITY are one list.
SUPPORTED_VERBOSITIES = ("low", "medium", "high")

# Reasoning-effort ladders per model family (verified live 2026-07-09:
# `max` returns 200 on ALL three 5.6 tiers; `minimal` 400s on all of them)
# GPT-6 Astra verified live 2026-09-08: low/medium/high/xhigh/max return 200; BOTH `none` and
# `minimal` 400 with "Supported values are: 'low', 'medium', 'high', 'xhigh', and 'max'".
# GPT-6.1 Sol verified live 2026-09-29: Astra's exact ladder (`none` and `minimal` both 400).
# GPT-6.2 Astra and GPT-6.2 Sol verified live 2026-11-17: the same ladder (`none`/`minimal` 400,
# temperature 400, verbosity / configuration_update / fast tier / prompt_cache_options all 200).
# GPT-6.3 Astra verified live 2026-12-11: the same ladder again (`none`/`minimal` 400;
# temperature=0.7 and top_p=0.9 400, temperature=1.0 tolerated; verbosity / configuration_update /
# fast tier / prompt_cache_options all 200).
# GPT-6 Luna verified live 2026-09-23: it carries the 5.6 ladder (`none` legal, `minimal` 400),
# so GPT6_EFFORTS is the Astra/6.1-Sol ladder, not the family's. GPT-6.1 Terra verified live
# 2026-10-28: Luna's shape (`none` legal, `minimal` 400, sampling only at `none`).
GPT6_EFFORTS = ["low", "medium", "high", "xhigh", "max"]
GPT56_EFFORTS = ["none", "low", "medium", "high", "xhigh", "max"]
GPT55_EFFORTS = ["none", "low", "medium", "high", "xhigh"]

# The two efforts that carry a MIGRATION rule rather than a ladder position. Neither is on
# GPT-6's ladder and `minimal` is on nobody's, so both are what a channel configured under an
# older family still has stored; OpenAI's own guidance is "if you use none or minimal, start
# with low", and spec 2.2 adopts it. They are translated by `clamp_effort` instead of falling
# back, which is NOT the respec 6.2 rule for an ordinary off-ladder rung: a stored `max` on
# gpt-5.5 is still refused for the global default, because `max` is a rung the modal renders
# and the resolver and the modal must agree about what a channel is running.
MIGRATED_EFFORTS = frozenset({"none", "minimal"})


def _no_none_ladder(model: str) -> bool:
    """Whether `model` is on the ladder without `none`: every Astra, 6.1 Sol and 6.2 Sol.

    ONE predicate, shared by `effort_ladder`, `clamp_effort` and `supports_sampling`. Astra and
    gpt-6.1-sol (verified live 2026-09-29: `none`/`minimal` 400, sampling 400), gpt-6.2-astra and
    gpt-6.2-sol (both verified live 2026-11-17, same shape) and gpt-6.3-astra (2026-12-11, same
    shape) are the named exceptions; Luna, 6.1 Terra and any other `gpt-6*` carry the full
    `none..max` ladder, so a `startswith("gpt-6")` test here would clamp their legal `none` away.
    Retired ids stay listed: they still pass through `clamp_effort` while being migrated.
    """
    return (model or "").startswith(("gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol",
                                     "gpt-6.3-astra"))


def effective_channel_model(stored: Optional[str], fallback: str) -> str:
    """The chat model a channel ACTUALLY runs on: the stored one when it is still selectable, its
    successor when it is a recognized retired id (`canonical_model`), the workspace default
    otherwise (NULL or an unknown id).

    ONE definition, called by both the capability resolver and the settings modal. They used to
    each decide this for themselves, and the modal's version read the raw stored value — so a
    channel inheriting the model (or holding a retired one) was offered the 5.6 effort ladder
    even on a workspace running gpt-5.5, and the resolver then refused the `max` the modal had
    just presented as a choice. What the modal shows and what the turn runs must be one answer.
    """
    stored = canonical_model(stored)
    return stored if stored in SUPPORTED_CHAT_MODELS else fallback


def effort_ladder(model: str) -> List[str]:
    """The reasoning efforts `model` accepts.

    Keyed on the 5.6 family carrying `max`, so an unrecognised model gets the conservative
    ladder. The resolver and the modal share it for the same reason they share
    `effective_channel_model`: two spellings of this test disagreed about anything that was
    neither 5.5 nor 5.6.

    Astra and the 6.1/6.2 Sols are tested FIRST because their ladder is the odd one out: they are the
    only models with no `none`, so falling through to either 5.x ladder would advertise a value
    that 400s. Every other GPT-6 model (Luna, 6.1 Terra) carries the 5.6 ladder.
    """
    name = model or ""
    if _no_none_ladder(name):
        return GPT6_EFFORTS
    return GPT56_EFFORTS if name.startswith(("gpt-6", "gpt-5.6")) else GPT55_EFFORTS


def clamp_effort(model: str, effort: Optional[str]) -> str:
    """Coerce a stored/legacy reasoning effort into one the model accepts.

    Guarantees bad stored settings can never reach the API:
    - Every GPT-6 Astra and the 6.1/6.2 Sols: neither `none` nor `minimal` exists (both 400) -> `low`, per
      OpenAI's own migration guidance ("if you use none or minimal, start with low"). Load-bearing:
      UTILITY_REASONING_EFFORT defaults to `none`, and every `none` already stored in
      user_preferences / channel_settings / threads.config_json will meet Astra. The same
      clamp covers a `configuration_update` override (6.1 Sol: -> none 400s, 2026-09-29).
    - 5.6 family and every other GPT-6 model (Luna, 6.1 Terra): `minimal` is unsupported (400)
      -> `none`; full ladder incl. `max`.
    - gpt-5.5 / gpt-5-mini and anything else: `max` doesn't exist -> `xhigh`;
      `minimal` stays valid on gpt-5-mini and maps to `low` on gpt-5.5 (its modal
      never offered minimal).
    Unknown values fall back to `medium`.
    """
    effort = (effort or "medium").lower()
    if _no_none_ladder(model):
        if effort in ("none", "minimal"):
            return "low"
        return effort if effort in GPT6_EFFORTS else "medium"
    if model.startswith(("gpt-6", "gpt-5.6")):
        if effort == "minimal":
            return "none"
        return effort if effort in GPT56_EFFORTS else "medium"
    if effort == "max":
        return "xhigh"
    if effort == "minimal" and model.startswith("gpt-5.5"):
        return "low"
    valid = GPT55_EFFORTS + ["minimal"]
    return effort if effort in valid else "medium"


def translate_migrated_effort(model: str, effort: Optional[str]) -> Optional[str]:
    """An explicit `none`/`minimal` (MIGRATED_EFFORTS) translated for `model`; anything else,
    NULL included, unchanged.

    ONE rule for the channel modal's render and its save: both carry the migration rule rather
    than a fallback, so a channel at `none` moved to a no-`none` model lands on `low` instead of
    rendering as inherit (and a stale submission never writes an effort the model rejects).
    NULL stays NULL (inheritance is a choice), and other off-ladder rungs are left alone.
    """
    if effort in MIGRATED_EFFORTS:
        return clamp_effort(model, effort)
    return effort


def supports_sampling(model: str, effort: str) -> bool:
    """Whether `temperature`/`top_p` may be sent at all.

    Verified live 2026-09-08: GPT-6 Astra rejects both unconditionally — `temperature=1.0` is
    tolerated but any other value 400s ("'temperature' is not supported with this model"),
    and `top_p` 400s at every value including 1.0. So neither key is sent on Astra;
    relying on a tolerated value is how the next release breaks us. GPT-6.1 Sol behaves
    identically (verified live 2026-09-29), as do GPT-6.2 Astra and Sol (2026-11-17). GPT-6.3
    Astra (2026-12-11) was probed with temperature=0.7 and top_p=0.9 (both 400; temperature=1.0
    tolerated); omitting both keys there is our policy, not a per-value probe result.

    5.5, the 5.6 family, GPT-6 Luna (verified live 2026-09-23) and GPT-6.1 Terra (2026-10-28) accept them only at
    `effort == "none"`; every other effort is a reasoning turn where temperature is forced to 1.0.
    """
    if _no_none_ladder(model):
        return False
    return model.startswith(("gpt-5.5", "gpt-5.6", "gpt-6")) and effort == "none"


def supports_cache_breakpoints(model: Optional[str]) -> bool:
    """Whether `prompt_cache_breakpoint` content parts are legal on `model`.

    ONE definition: the request builder's channel allowlist and `attach_cache_breakpoint` each
    used to spell this as an inline `startswith("gpt-5.6")`, which meant a new family had to be
    added in two places or the marker would be stripped from parts that were allowed to keep it.
    """
    return str(model or "").startswith(("gpt-5.6", "gpt-6"))


# Spec §3b: on a channel turn these settings belong to the CHANNEL, not to whoever happened to
# speak. Enumerated rather than derived — the list is a policy statement, and a key that quietly
# joined it by pattern would silently move a capability out of a user's control. Every name is an
# existing thread-config key.
# The dev-only epoch fence's enable flag, and THE ONE DEFINITION of what "enabled" means.
#
# It lives here rather than in `message_processor/epoch_fence.py` because its whole job is to
# decide whether that module gets IMPORTED — by `main.py`, `slack_client/messaging.py` and
# `database.py`. A predicate cannot gate its own import, and three private copies would be three
# chances to drift. `config` is a leaf that imports nothing from this project and that all three
# already import, so it costs them nothing. `epoch_fence.fence_enabled()` delegates here.
#
# Empty means DISABLED, and that is the production reading: with this unset, the fence module is
# never imported at all, so nothing in it can run and no defect in it can reach a production boot.
DEV_EPOCH_FENCE_ENV = "DEV_EPOCH_FENCE_ENABLE"
_DEV_EPOCH_FENCE_OFF = ("", "0", "false", "no", "off")


# The four sizes the containers API accepts for `memory_limit`. Anything else is a 400, so a
# typo in the env var must not reach the API.
_CONTAINER_MEMORY_LIMITS = ("1g", "4g", "16g", "64g")
_DEFAULT_CONTAINER_MEMORY_LIMIT = "16g"


def resolve_container_memory_limit() -> str:
    """The `memory_limit` every code sandbox is created with.

    Probed 2026-09-14: the API default is `1g`, and a kernel there dies at ~768 MB of Python
    heap — which looks like nothing but a generic "issue with your request" on every later exec.
    An unset var is not a mistake and says nothing; a value the API would reject is, and gets
    named so whoever set it can see why it was ignored.
    """
    raw = os.getenv("CODE_INTERPRETER_MEMORY_LIMIT")
    if raw is None:
        return _DEFAULT_CONTAINER_MEMORY_LIMIT
    value = raw.strip().lower()
    if value in _CONTAINER_MEMORY_LIMITS:
        return value
    logging.getLogger("bot.config").warning(
        f"CODE_INTERPRETER_MEMORY_LIMIT={raw!r} is not one of "
        f"{'|'.join(_CONTAINER_MEMORY_LIMITS)} — using {_DEFAULT_CONTAINER_MEMORY_LIMIT}")
    return _DEFAULT_CONTAINER_MEMORY_LIMIT


def dev_epoch_fence_requested() -> bool:
    """True when DEV_EPOCH_FENCE_ENABLE asks for a fence.

    Read from `os.environ` on every call rather than cached: the flag is set before the process
    starts in real use, but the harness and its demonstrations flip it in-process, and a value
    frozen at import time would answer for the wrong one.
    """
    return (os.getenv(DEV_EPOCH_FENCE_ENV) or "").strip().lower() not in _DEV_EPOCH_FENCE_OFF


# "this column is NULL" as a value distinct from every value a column could legally hold, so the
# capability resolver can tell "inherit" from "stored something unusable" without a second lookup.
_UNSET_SETTING = object()

# (channel_id, column) pairs already reported by `_warn_unusable_channel_setting`. Process-local
# and never cleared: the resolver runs on every channel turn, and one bad row would otherwise
# write the same warning until someone fixed it.
_REPORTED_UNUSABLE_CHANNEL_SETTINGS: set = set()


CHANNEL_CAPABILITY_KEYS = (
    "model",
    "reasoning_effort",
    "verbosity",
    "enable_web_search",
    "enable_mcp",
    "image_model",
    "enable_code_interpreter",
)


@dataclass
class BotConfig:
    """Central configuration for the Slack bot"""
    
    # Slack credentials
    slack_bot_token: str = field(default_factory=lambda: os.getenv("SLACK_BOT_TOKEN", ""))
    slack_app_token: str = field(default_factory=lambda: os.getenv("SLACK_APP_TOKEN", ""))
    
    # OpenAI credentials
    # Standard name first; OPENAI_KEY is the legacy pre-v3 name, still accepted so existing
    # deployments keep working without editing their .env.
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY") or "")
    
    # Model configuration
    gpt_model: str = field(default_factory=lambda: os.getenv("GPT_MODEL", "gpt-6.3-astra"))
    utility_model: str = field(default_factory=lambda: os.getenv("UTILITY_MODEL", "gpt-6-luna"))
    image_model: str = field(
        default_factory=lambda: os.getenv("GPT_IMAGE_MODEL", "gpt-image-2.5-sunburst"))

    # Service tier. `standard` (the default, and what prod ships) omits the parameter entirely;
    # `fast` attaches `service_tier: "fast"` to the user-facing responder call ONLY, and only on
    # a FAST_SERVICE_TIER_MODELS member. It is also the ADMIN GATE for the per-user fast-tier
    # setting: `standard` here means no user may turn fast on, whatever their preference says.
    # Normalized in __post_init__ — an unusable value warns and falls
    # back to `standard` rather than 400ing every turn.
    openai_service_tier: str = field(
        default_factory=lambda: os.getenv("OPENAI_SERVICE_TIER", "standard"))

    # Default parameters for text generation
    default_temperature: float = field(default_factory=lambda: float(os.getenv("DEFAULT_TEMPERATURE", "0.8")))
    default_max_tokens: int = field(default_factory=lambda: int(os.getenv("DEFAULT_MAX_TOKENS", "32768")))
    default_top_p: float = field(default_factory=lambda: float(os.getenv("DEFAULT_TOP_P", "1.0")))
    
    # GPT-5 specific parameters
    default_reasoning_effort: str = field(default_factory=lambda: os.getenv("DEFAULT_REASONING_EFFORT", "medium"))
    default_verbosity: str = field(default_factory=lambda: os.getenv("DEFAULT_VERBOSITY", "medium"))
    
    # Utility function parameters (for quick checks, image intent, etc.)
    # `none` = zero reasoning tokens — right default for classifiers (5.6 dropped `minimal`)
    utility_reasoning_effort: str = field(default_factory=lambda: os.getenv("UTILITY_REASONING_EFFORT", "none"))
    utility_verbosity: str = field(default_factory=lambda: os.getenv("UTILITY_VERBOSITY", "low"))
    utility_max_tokens: int = field(default_factory=lambda: int(os.getenv("UTILITY_MAX_TOKENS", "20")))
    # Participation judgment gets its own effort: referent resolution ("is 'you' me
    # or the other agent?") reliably fails at `none`, and this call sits behind the
    # debounce window — not on the response critical path — so `low` costs nothing
    # the user can feel. Verified live 2026-07-10: none = 0/3, low = 3/3 on the
    # mid-exchange follow-up case.
    # `medium`, matching .env.example and the deploy checklist. `low` used to be the code
    # default, so any deployment that omitted the variable silently got the measurably worse
    # setting (low scored 46/66 on the misfire replay, medium 49/66). NOT monotonic — `high`
    # scores worse than `low`, so do not raise this.
    participation_reasoning_effort: str = field(default_factory=lambda: os.getenv("PARTICIPATION_REASONING_EFFORT", "medium"))


    # F51 — Ambient memory. Images/links/files posted in a channel or thread are looked at,
    # summarized, and kept as derived artifacts in the running context even when the bot does
    # NOT respond ("nothing seen is forgotten"). Master kill switch below; participation `off`
    # does NOT mean memory-off (they are distinct settings — see per-channel opt-out).
    enable_ambient_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_AMBIENT_MEMORY", "true").lower() == "true")
    # Sub-switches: image capture rides the gate-vision call (near-zero cost) or a detached
    # worker; link fetch opens URLs (SSRF-hardened); file summaries run bounded extraction.
    enable_ambient_image_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_AMBIENT_IMAGE_MEMORY", "true").lower() == "true")
    enable_link_fetch: bool = field(default_factory=lambda: os.getenv("ENABLE_LINK_FETCH", "true").lower() == "true")
    enable_ambient_file_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_AMBIENT_FILE_MEMORY", "true").lower() == "true")
    # fetch_url is the model-callable half of the SAME hardened fetcher (a directly-asked
    # "read this link" opens it instead of relying on web_search luck). Not a free tool.
    enable_fetch_url_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_FETCH_URL_TOOL", "true").lower() == "true")

    # Bounds — every cap that fires persists an honest `omitted`/`failed` status, never a silent drop.
    ambient_queue_capacity: int = field(default_factory=lambda: int(os.getenv("AMBIENT_QUEUE_CAPACITY", "256")))
    ambient_fetch_workers: int = field(default_factory=lambda: int(os.getenv("AMBIENT_FETCH_WORKERS", "2")))
    ambient_vision_workers: int = field(default_factory=lambda: int(os.getenv("AMBIENT_VISION_WORKERS", "1")))
    ambient_document_workers: int = field(default_factory=lambda: int(os.getenv("AMBIENT_DOCUMENT_WORKERS", "1")))
    ambient_max_links_per_message: int = field(default_factory=lambda: int(os.getenv("AMBIENT_MAX_LINKS_PER_MESSAGE", "2")))
    ambient_max_images_per_message: int = field(default_factory=lambda: int(os.getenv("AMBIENT_MAX_IMAGES_PER_MESSAGE", "4")))
    ambient_max_files_per_message: int = field(default_factory=lambda: int(os.getenv("AMBIENT_MAX_FILES_PER_MESSAGE", "3")))
    ambient_summary_max_chars: int = field(default_factory=lambda: int(os.getenv("AMBIENT_SUMMARY_MAX_CHARS", "600")))
    ambient_extract_max_chars: int = field(default_factory=lambda: int(os.getenv("AMBIENT_EXTRACT_MAX_CHARS", "16000")))
    # Link fetch caps. Bytes ceiling is SMALLER than the addressed-document 50MB ceiling.
    link_fetch_max_bytes: int = field(default_factory=lambda: int(os.getenv("LINK_FETCH_MAX_BYTES", str(2 * 1024 * 1024))))
    link_fetch_connect_timeout_s: float = field(default_factory=lambda: float(os.getenv("LINK_FETCH_CONNECT_TIMEOUT_S", "5")))
    link_fetch_read_timeout_s: float = field(default_factory=lambda: float(os.getenv("LINK_FETCH_READ_TIMEOUT_S", "8")))
    link_fetch_total_timeout_s: float = field(default_factory=lambda: float(os.getenv("LINK_FETCH_TOTAL_TIMEOUT_S", "12")))
    link_fetch_max_redirects: int = field(default_factory=lambda: int(os.getenv("LINK_FETCH_MAX_REDIRECTS", "5")))
    # import_web_image — the same hardened fetcher again, but keeping the pixels fetch_url has to
    # discard, so an image that lives at a URL can actually be posted into the conversation.
    enable_image_import_tool: bool = field(default_factory=lambda: os.getenv(
        "ENABLE_IMAGE_IMPORT_TOOL", "true").lower() == "true")
    image_import_max_bytes: int = field(default_factory=lambda: int(os.getenv(
        "IMAGE_IMPORT_MAX_BYTES", str(10 * 1024 * 1024))))
    image_import_caption_max_chars: int = field(default_factory=lambda: int(os.getenv(
        "IMAGE_IMPORT_CAPTION_MAX_CHARS", "500")))
    image_import_filename_max_chars: int = field(default_factory=lambda: int(os.getenv(
        "IMAGE_IMPORT_FILENAME_MAX_CHARS", "80")))
    image_import_upload_margin_s: float = field(default_factory=lambda: float(os.getenv(
        "IMAGE_IMPORT_UPLOAD_MARGIN_S", "30")))
    # Ambient file byte ceiling (streamed pre-download gate) — much smaller than addressed docs.
    ambient_file_max_bytes: int = field(default_factory=lambda: int(os.getenv("AMBIENT_FILE_MAX_BYTES", str(8 * 1024 * 1024))))
    ambient_artifact_retention_days: int = field(default_factory=lambda: int(os.getenv("AMBIENT_ARTIFACT_RETENTION_DAYS", "30")))
    # Link summaries older than this re-fetch on next sighting (staleness window).
    ambient_link_stale_days: int = field(default_factory=lambda: int(os.getenv("AMBIENT_LINK_STALE_DAYS", "7")))

    # Analysis function parameters (for vision analysis, complex tasks)
    analysis_reasoning_effort: str = field(default_factory=lambda: os.getenv("ANALYSIS_REASONING_EFFORT", "medium"))
    analysis_verbosity: str = field(default_factory=lambda: os.getenv("ANALYSIS_VERBOSITY", "medium"))
    vision_max_tokens: int = field(default_factory=lambda: int(os.getenv("VISION_MAX_TOKENS", "8192")))
    
    # Image generation parameters (gpt-image-2 / gpt-image-1)
    # `auto` is the shipped default: the model names the SHAPE per request (the `aspect`
    # tool argument) and it renders at `default_image_tier`. A WxH here pins the shape instead.
    default_image_size: str = field(default_factory=lambda: os.getenv("DEFAULT_IMAGE_SIZE", "auto"))
    # The size tier a model-chosen shape renders at: standard / large / max
    # (`image_service.TIERS`). Personal setting, never a channel capability — a channel is not
    # one person. Only consulted while the saved size is `auto`.
    default_image_tier: str = field(default_factory=lambda: os.getenv("DEFAULT_IMAGE_TIER", "large"))
    default_image_quality: str = field(default_factory=lambda: os.getenv("DEFAULT_IMAGE_QUALITY", "high"))  # auto, low, medium, high
    default_image_background: str = field(default_factory=lambda: os.getenv("DEFAULT_IMAGE_BACKGROUND", "auto"))  # transparent, opaque, auto
    default_image_number: int = field(default_factory=lambda: int(os.getenv("DEFAULT_IMAGE_NUMBER", "1")))  # Number of images
    default_image_format: str = field(default_factory=lambda: os.getenv("DEFAULT_IMAGE_FORMAT", "png"))
    default_image_compression: int = field(default_factory=lambda: int(os.getenv("DEFAULT_IMAGE_COMPRESSION", "100")))  # 100 for PNG, can be less for JPEG/WebP
    default_input_fidelity: str = field(default_factory=lambda: os.getenv("DEFAULT_INPUT_FIDELITY", "high"))  # high or low
    
    # Vision parameters — the detail every image part rides at (stamped in utilities.api_part).
    #
    # AUTO, and that is the HIGHEST fidelity, not a compromise: on the 5.6 family `auto` and an
    # omitted detail are equivalent to `original` — the image is sent at its own dimensions, with
    # no resize. `high` and `low` both resize under a finite limit, so pinning `high` here would
    # CAP large screenshots, not sharpen them. (This was set to "high" on the belief that `auto`
    # downsampled; it doesn't, on these models.)
    #
    # The transcription bug that started all this was never on this path — it was the old
    # participation gate looking at a 512px thumbnail of its own. That gate is gone: the binary
    # wake gate never looks at an image at all, so this is now the only detail setting there is.
    #
    # Set this to `high` only as a deliberate cost cap on very large images.
    default_detail_level: str = field(default_factory=lambda: os.getenv("DEFAULT_DETAIL_LEVEL", "auto"))
    
    # System behavior (will be overridden by platform-specific prompts)
    default_system_prompt: str = field(default_factory=lambda: os.getenv(
        "DEFAULT_SYSTEM_PROMPT",
        ""  # Empty default, will use prompts.py
    ))
    
    # UI Configuration
    # Reserved auxiliary indicator (kept configurable for future use; core status
    # flow uses circle_loader_emoji)
    thinking_emoji: str = field(default_factory=lambda: os.getenv("THINKING_EMOJI", ":hourglass_flowing_sand:"))
    web_search_emoji: str = field(default_factory=lambda: os.getenv("WEB_SEARCH_EMOJI", ":web_search:"))
    loading_ellipse_emoji: str = field(default_factory=lambda: os.getenv("LOADING_ELLIPSE_EMOJI", ":loading-ellipse:"))
    circle_loader_emoji: str = field(default_factory=lambda: os.getenv("CIRCLE_LOADER_EMOJI", ":circle-loader:"))
    analyze_emoji: str = field(default_factory=lambda: os.getenv("ANALYZE_EMOJI", ":analyze:"))
    error_emoji: str = field(default_factory=lambda: os.getenv("ERROR_EMOJI", ":warning:"))
    
    # Web search configuration
    enable_web_search: bool = field(default_factory=lambda: os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true")
    web_search_model: str = field(default_factory=lambda: os.getenv("WEB_SEARCH_MODEL", ""))  # Empty = the turn's selected model, falling back to GPT_MODEL

    # MCP (Model Context Protocol) configuration
    mcp_enabled_default: bool = field(default_factory=lambda: os.getenv("MCP_ENABLED_DEFAULT", "true").lower() == "true")
    mcp_config_path: str = field(default_factory=lambda: os.getenv("MCP_CONFIG_PATH", "mcp_config.json"))

    # Slack settings configuration
    settings_slash_command: str = field(default_factory=lambda: os.getenv("SETTINGS_SLASH_COMMAND", "/chatgpt-settings"))
    
    # Workspace context file — path to an admin-authored markdown/plain-text file of durable
    # background about this workspace (company, products, acronym glossary), injected into every
    # Slack system prompt. Empty (the default) means the feature is off. Read once per process,
    # so edits apply on restart.
    workspace_context_file: str = field(default_factory=lambda: os.getenv("WORKSPACE_CONTEXT_FILE", "").strip())

    # Database configuration
    database_dir: str = field(default_factory=lambda: os.getenv("DATABASE_DIR", "data"))

    # Logging configuration
    log_level: str = field(default_factory=lambda: os.getenv("BOT_LOG_LEVEL", "INFO"))
    slack_log_level: str = field(default_factory=lambda: os.getenv("SLACK_LOG_LEVEL", "INFO"))
    utils_log_level: str = field(default_factory=lambda: os.getenv("UTILS_LOG_LEVEL", "INFO"))
    console_logging_enabled: bool = field(default_factory=lambda: os.getenv("CONSOLE_LOGGING_ENABLED", "TRUE").upper() == "TRUE")
    log_directory: str = field(default_factory=lambda: os.getenv("LOG_DIRECTORY", "logs"))

    # Cleanup settings
    cleanup_schedule: str = field(default_factory=lambda: os.getenv("CLEANUP_SCHEDULE", "0 0 * * 0"))  # Default: midnight Sunday (weekly)
    cleanup_max_age_hours: float = field(default_factory=lambda: float(os.getenv("CLEANUP_MAX_AGE_HOURS", "24")))
    
    # API Timeout settings (in seconds)
    api_timeout_read: float = field(default_factory=lambda: float(os.getenv("API_TIMEOUT_READ", "180")))  # Overall timeout for API requests
    api_timeout_streaming_chunk: float = field(default_factory=lambda: float(os.getenv("API_TIMEOUT_STREAMING_CHUNK", "30")))  # Max time between streaming chunks
    # Image generation/edit can legitimately run past the general read timeout. Applied
    # BOTH as the outer asyncio.wait_for and as a per-request SDK timeout (the AsyncOpenAI
    # client is built with api_timeout_read, so wait_for alone can't extend past it).
    api_timeout_image: float = field(default_factory=lambda: float(os.getenv("API_TIMEOUT_IMAGE", "300")))
    # --- Socket-liveness monitor (F9, detection-only) ---
    # Seconds without ANY inbound Socket Mode envelope before the liveness monitor speaks
    # up: if slack_sdk's ping-pong is ALSO frozen for the same window it logs an ERROR
    # (unambiguous half-open death — restart likely required); if pings are still fresh it
    # logs ONE WARNING per drought episode (idle or half-open, passively indistinguishable).
    # Detection only — the monitor NEVER touches the socket. 0 disables the monitor.
    socket_liveness_timeout: int = field(default_factory=lambda: int(os.getenv("SOCKET_LIVENESS_TIMEOUT", "600")))

    # Model token limits (verified 2026-07-09 against developers.openai.com/api/docs/models/*)
    # GPT-5.6 family (sol/terra/luna) AND GPT-5.5: 1,050,000 total context window,
    #   128,000 max output tokens (window is shared between input, output, and reasoning)
    # gpt-5-mini (legacy/fallback only): 400,000 total / 128,000 max output
    # (env var names kept as GPT54_*/GPT5_* so existing .env files keep working)
    gpt54_max_tokens: int = field(default_factory=lambda: int(os.getenv("GPT54_MAX_TOKENS", "1050000")))  # 5.6-family + 5.5 context window
    gpt5_max_tokens: int = field(default_factory=lambda: int(os.getenv("GPT5_MAX_TOKENS", "400000")))  # fallback window for unknown/legacy models

    # Token management configuration
    # Reserve formula (documented here, enforced by tests/unit/test_context_windows.py):
    #   usable input = window * buffer_pct; reserve = window - usable input.
    #   The reserve must cover: the configured output cap (DEFAULT_MAX_TOKENS /
    #   VISION_MAX_TOKENS, 32,768 each — reasoning tokens bill inside that output
    #   budget), chars/4 estimator error on large threads (~5-8%), and per-request
    #   overhead (system prompt growth, tool schemas/results, doc summary expansion).
    # 1.05M window: 0.876 → ~919.8k usable, ~130.2k reserved (32.8k output + ~97k headroom)
    # 400k fallback: 0.875 → 350k usable, 50k reserved (32.8k output + ~17k headroom)
    gpt54_token_buffer_percentage: float = field(default_factory=lambda: float(os.getenv("GPT54_TOKEN_BUFFER_PERCENTAGE", "0.876")))
    token_buffer_percentage: float = field(default_factory=lambda: float(os.getenv("TOKEN_BUFFER_PERCENTAGE", "0.875")))
    token_cleanup_threshold: float = field(default_factory=lambda: float(os.getenv("TOKEN_CLEANUP_THRESHOLD", "0.8")))
    token_trim_message_count: int = field(default_factory=lambda: int(os.getenv("TOKEN_TRIM_MESSAGE_COUNT", "5")))
    # Phase S: chunky compaction target — when over the cleanup threshold, compact down to
    # this fraction of the model limit in ONE pass (per-turn micro-trims would bust the
    # OpenAI prefix cache every turn)
    token_compaction_target: float = field(default_factory=lambda: float(os.getenv("TOKEN_COMPACTION_TARGET", "0.7")))


    # Streaming configuration
    enable_streaming: bool = field(default_factory=lambda: os.getenv("ENABLE_STREAMING", "true").lower() == "true")
    slack_streaming: bool = field(default_factory=lambda: os.getenv("SLACK_STREAMING", "true").lower() == "true")
    streaming_update_interval: float = field(default_factory=lambda: float(os.getenv("STREAMING_UPDATE_INTERVAL", "2.0")))
    streaming_min_interval: float = field(default_factory=lambda: float(os.getenv("STREAMING_MIN_INTERVAL", "1.0")))
    streaming_max_interval: float = field(default_factory=lambda: float(os.getenv("STREAMING_MAX_INTERVAL", "30.0")))
    streaming_buffer_size: int = field(default_factory=lambda: int(os.getenv("STREAMING_BUFFER_SIZE", "500")))
    streaming_circuit_breaker_threshold: int = field(default_factory=lambda: int(os.getenv("STREAMING_CIRCUIT_BREAKER_THRESHOLD", "5")))
    streaming_circuit_breaker_cooldown: int = field(default_factory=lambda: int(os.getenv("STREAMING_CIRCUIT_BREAKER_COOLDOWN", "300")))

    # --- Native Slack streaming (Phase 3.1): chat.startStream/appendStream/stopStream ---
    # Replaces the chat.update edit-loop (Tier-3 rate-limited org-wide) with Slack's native
    # streaming API. DEFAULT OFF: the capability is built + unit-tested, but the streamed UX
    # must be verified live on the dev bot before enabling. Flip to true after that.
    slack_native_streaming: bool = field(default_factory=lambda: os.getenv("SLACK_NATIVE_STREAMING", "false").lower() == "true")

    # --- Slack agent surfaces round (Docs/specs/slack_agent_surfaces_round.md) ---
    # Each DEFAULT OFF; on in dev for the owner demo. Off = byte-identical to before.
    # Native Stop button: handle agent_session_stopped (cancel the requester's turn + the
    # thread's background work, then clear the session status).
    slack_stop_button: bool = field(default_factory=lambda: os.getenv("SLACK_STOP_BUTTON", "false").lower() == "true")
    # Background-job status card rendered as Slack's native plan block of task cards.
    slack_native_plan_card: bool = field(default_factory=lambda: os.getenv("SLACK_NATIVE_PLAN_CARD", "false").lower() == "true")
    # Tool steps shown as task_update cards inside natively streamed replies.
    slack_stream_task_cards: bool = field(default_factory=lambda: os.getenv("SLACK_STREAM_TASK_CARDS", "false").lower() == "true")
    # @mentioned channel turns also query Slack's native index (assistant.search.context).
    slack_channel_native_search: bool = field(default_factory=lambda: os.getenv("SLACK_CHANNEL_NATIVE_SEARCH", "false").lower() == "true")
    # Buffered (gate-woken) threaded replies post via a one-shot native stream so the
    # settings button rides the reply instead of a separate message.
    slack_buffered_oneshot_stream: bool = field(default_factory=lambda: os.getenv("SLACK_BUFFERED_ONESHOT_STREAM", "false").lower() == "true")
    # §G: a held turn (silence-capable or destination-open) shows a temporary progress card
    # once it commits to work, deleted on back-out or right after the answer lands. Acts only
    # with SLACK_STREAM_TASK_CARDS on.
    slack_held_turn_progress: bool = field(default_factory=lambda: os.getenv("SLACK_HELD_TURN_PROGRESS", "false").lower() == "true")

    # --- Assistant status indicator (Phase 3.2): assistant.threads.setStatus ---
    # Transient "thinking/working" status on the assistant-thread surface. Additive + best-effort:
    # it no-ops gracefully in plain channels (where the visible progress comes from streaming text).
    enable_assistant_status: bool = field(default_factory=lambda: os.getenv("ENABLE_ASSISTANT_STATUS", "true").lower() == "true")
    # --- Edit-in-place progress checklist (F4) ---
    # Accumulating "✓ done / loader active" checklist on the image-pipeline status
    # message instead of a single replaced status line + rotating "still working"
    # strings. Off → today's single-line _update_status/rotator behavior.
    enable_progress_checklist: bool = field(default_factory=lambda: os.getenv("ENABLE_PROGRESS_CHECKLIST", "true").lower() == "true")
    # Image-pipeline checklists post a real visible thread message even where Slack's
    # assistant-status surface is available (dual display: persistent checklist message +
    # live composer status). Off → status-only surfaces degrade to the composer status line
    # alone (the pre-2026-07 behavior). Only meaningful when enable_progress_checklist is on.
    progress_checklist_prefer_message: bool = field(default_factory=lambda: os.getenv("PROGRESS_CHECKLIST_PREFER_MESSAGE", "false").lower() == "true")
    # --- Wake envelope (F3) ---
    # Compact "[Wake context]" block in the volatile developer suffix telling the model
    # WHY it woke (trigger reason, sender role, bot-vs-human). Text-handler turns only;
    # never in the system prompt or history. Off → suffix unchanged.
    enable_wake_envelope: bool = field(default_factory=lambda: os.getenv("ENABLE_WAKE_ENVELOPE", "true").lower() == "true")
    # F13 — how many background image generations may run concurrently in ONE thread.
    # Enforced by the generate_image tool (message_processor/image_tools.py), which returns an
    # "at_capacity" error the model relays in its own words. Per-thread; there is deliberately
    # NO global cap (F14).
    max_concurrent_image_generations: int = field(default_factory=lambda: int(os.getenv("MAX_CONCURRENT_IMAGE_GENERATIONS", "5")))
    # Show the model-rewritten ("enhanced") image prompt as a caption under the image. The
    # enhancement ALWAYS runs — this only decides whether the user has to read it. Off by
    # default: it used to be posted as its own block above every image, which was noise.
    show_enhanced_prompt: bool = field(default_factory=lambda: os.getenv("SHOW_ENHANCED_PROMPT", "false").lower() == "true")
    # After a DETACHED generate_image posts, hand the picture back to the model for one short
    # turn so it can actually see what it made and say a line about it (or flag that the image
    # model missed the brief). The synchronous image tools stage their output into the round
    # they were called from and need no callback; a detached generation finishes after its turn
    # has ended, so without this the model never sees a single image it generates. Set
    # ENABLE_PRODUCED_IMAGE_REVIEW=false to go back to posting the picture with no comment.
    enable_produced_image_review: bool = field(default_factory=lambda: os.getenv("ENABLE_PRODUCED_IMAGE_REVIEW", "true").lower() == "true")
    # F36: Slack canvases (create/read/edit/list). A canvas is the right home for something the
    # thread keeps returning to — a spec, a checklist — where a message gets buried and a file
    # forks into _final_v3. Needs canvases:read + canvases:write.
    enable_canvas_tools: bool = field(default_factory=lambda: os.getenv("ENABLE_CANVAS_TOOLS", "true").lower() == "true")
    # Canvas DELETION is irreversible and public. It is withheld on unprompted turns regardless
    # (the model must never tidy up a channel it was only listening in) — this flag turns it off
    # entirely, even when asked directly.
    enable_canvas_delete: bool = field(default_factory=lambda: os.getenv("ENABLE_CANVAS_DELETE", "true").lower() == "true")
    # Rotating loading messages shown in the assistant thread's transient bubble.
    # Sourced from a message file (one per line, # comments ok) — see
    # status_messages/loading_messages.generic.txt. Brand them by pointing
    # STATUS_LOADING_MESSAGES_FILE at your own file; an explicit inline
    # STATUS_LOADING_MESSAGES (comma-separated) takes precedence over the file.
    # NOTE: the surface renders PLAIN TEXT — no emoji/:shortcodes: (known
    # shortcodes auto-convert to Unicode, unknown ones are stripped).
    status_loading_messages_file: str = field(default_factory=lambda: os.getenv(
        "STATUS_LOADING_MESSAGES_FILE", "status_messages/loading_messages.generic.txt"))
    status_loading_messages_inline: bool = field(default_factory=lambda: bool(os.getenv("STATUS_LOADING_MESSAGES")))
    status_loading_messages: list = field(default_factory=lambda: _env_list("STATUS_LOADING_MESSAGES", [
        "crunching the data…",
        "connecting the dots…",
        "pulling it together…",
    ]))
    # Last-resort single status text when no pool resolves (plain text, no emoji).
    status_loading_fallback: str = field(default_factory=lambda: os.getenv("STATUS_LOADING_FALLBACK", "working on it…"))
    # Stage-keyed pipeline status variants ([stage] sections, one variant per line).
    pipeline_messages_file: str = field(default_factory=lambda: os.getenv(
        "PIPELINE_MESSAGES_FILE", "status_messages/pipeline_messages.txt"))
    # How often an image progress checklist re-words its active step from the same stage
    # pool — an image render is minutes long, and one frozen line reads like a hang.
    # 0 disables rotation (the step text is picked once and kept).
    image_status_rotate_seconds: float = field(default_factory=lambda: float(os.getenv("IMAGE_STATUS_ROTATE_SECONDS", "25")))
    # Past this many seconds the wording switches to the honest [image_taking_longer] pool
    # instead of the stage pool: still working, just slower than usual.
    image_status_long_wait_seconds: float = field(default_factory=lambda: float(os.getenv("IMAGE_STATUS_LONG_WAIT_SECONDS", "90")))

    def get_loading_messages(self) -> list:
        """Resolve the loading-message pool: inline env wins, then the file, then defaults."""
        if not self.status_loading_messages_inline and self.status_loading_messages_file:
            msgs = _load_message_file(self.status_loading_messages_file)
            if msgs:
                return list(msgs)
        return self.status_loading_messages

    def random_loading_message(self) -> str:
        """One random pick from the loading pool (fallback text if the pool is empty).
        Placeholder messages use this so every waiting surface draws from the same
        variance pool as the native status."""
        msgs = self.get_loading_messages()
        return random.choice(msgs) if msgs else self.status_loading_fallback

    # --- Assistant surface (agent split-view) adapter ---
    # Greets the user + sets suggested prompts when they open the split view, and titles
    # assistant threads from the first message. Additive/best-effort; messages themselves
    # still flow through the normal DM path.
    enable_assistant_surface: bool = field(default_factory=lambda: os.getenv("ENABLE_ASSISTANT_SURFACE", "true").lower() == "true")
    # Keep this copy honest: on the agent_view surface, suggested prompts only render
    # when the manifest's agent_view.suggested_prompts is filled (app_home_opened has
    # no thread_ts, so they can't be set dynamically there).
    assistant_greeting: str = field(default_factory=lambda: os.getenv(
        "ASSISTANT_GREETING",
        "👋 Hi! Ask me anything to get started."))
    # Starter prompts shown in the split view (comma-separated env).
    assistant_suggested_prompts: list = field(default_factory=lambda: _env_list("ASSISTANT_SUGGESTED_PROMPTS", [
        "What's trending in food & beverage right now?",
        "Summarize this document for me",
        "Generate an image of …",
    ]))

    # --- Emoji reactions as a response (Phase 4) ---
    enable_reactions: bool = field(default_factory=lambda: os.getenv("ENABLE_REACTIONS", "true").lower() == "true")
    # F20: OPTIONAL reaction allowlist (names, no colons). Default EMPTY = unrestricted —
    # the bot may pick any standard Slack emoji (picking the right one is the judgment).
    # When set via REACTION_EMOJIS, it is honored in both places a reaction can come from
    # (the react tool's schema enum and its executor) for workspaces wanting brand control.
    reaction_emojis: list = field(default_factory=lambda: _env_list("REACTION_EMOJIS", []))
    # F6: max distinct emoji the bot may place on a single message. Guards against
    # over-reaction while still letting a user who asks for several get several.
    reaction_max_per_message: int = field(default_factory=lambda: int(os.getenv("REACTION_MAX_PER_MESSAGE", "4")))
    # C1/C6: workspace CUSTOM-emoji surfacing. The bot fetches emoji.list once at startup and
    # refreshes lazily; the names are choices for the REACT TOOL — the answering model looks one
    # up by name when it wants one (only when REACTION_EMOJIS is empty: a set allowlist is the
    # exact hard constraint and customs are never injected over it). Nothing pre-selects a
    # shortlist any more; that existed to paste names into the retired gate prompt. No explicit
    # off-switch: absent the emoji:read scope the fetch fails soft and the name set stays empty.
    workspace_emoji_ttl_seconds: int = field(default_factory=lambda: int(os.getenv("WORKSPACE_EMOJI_TTL_SECONDS", "3600")))
    # Cap of custom names listed in the react_to_message tool-schema description (also budgeted
    # by a per-request char budget so surfacing customs never bloats every main-model request).

    # --- Outbound self-prefix hygiene (Phase 3.4) ---
    # Leading "Name:" prefixes to strip from the model's reply so it never answers as "ChatGPT: …"
    # (other bots now appear as "Name:" user turns in history, which the model may try to mimic).
    # Env: SELF_PREFIX_NAMES (comma-separated).
    self_prefix_names: list = field(default_factory=lambda: _env_list("SELF_PREFIX_NAMES", ["ChatGPT", "ChatGPT-Dev", "Assistant", "Bot"]))

    # --- Dev/test harness only ---
    # bot_ids whose messages classify as HUMAN. Posts made via a user token (xoxp) carry the
    # app's bot_id/app_id, so the live-test harness — which posts as a real user — reads as
    # a bot everywhere sender type matters (participation judgment, edit-triggered replies).
    # Listing that bot_id here restores the truth: those posts ARE a human's. NEVER set in prod.
    # Env: DEV_TREAT_BOT_IDS_AS_HUMAN (comma-separated).
    dev_treat_bot_ids_as_human: list = field(default_factory=lambda: _env_list("DEV_TREAT_BOT_IDS_AS_HUMAN", []))

    # --- Channel listening + wake classifier (Phase 5) ---
    # MASTER SWITCH (default OFF): when False the bot only acts on @mentions (app_mention) and
    # DMs, exactly as before — restarting the bot changes nothing. Flip on to let the bot see
    # and (per channel_response_mode) respond to non-mention public/private channel messages.
    enable_channel_listening: bool = field(default_factory=lambda: os.getenv("ENABLE_CHANNEL_LISTENING", "false").lower() == "true")
    # Default response mode for channels with no explicitly saved level (per-channel settings win):
    #   "auto_respond" - the wake-up check decides respond/react/ignore per message. DEFAULT —
    #                    the teammate behavior is v3's headline; feedback memory and the ⚙️
    #                    modal are the dial-down paths.
    #   "tag_only"     - respond only when clearly addressed (name / reply in our thread); no LLM.
    #   "off"          - never respond in channels.
    channel_response_mode: str = field(default_factory=lambda: os.getenv("CHANNEL_RESPONSE_MODE", "auto_respond").strip().lower())
    # Default for channels with no explicit setting: may the bot answer a top-level
    # message at channel level? This is an ALLOWANCE, not a decision: where both destinations
    # are legal the MODEL chooses per reply (set_reply_destination). A channel's saved setting
    # overrides this default.
    reply_in_channel_default: bool = field(default_factory=lambda: os.getenv("REPLY_IN_CHANNEL_DEFAULT", "true").lower() == "true")
    # Names the bot answers to without an @mention (case-insensitive whole-word match), so
    # "ChatGPT, can you…" wakes it. Keep in sync with the bot's display name(s).
    # Env: BOT_NAME_ALIASES (comma-separated) — SET THIS per environment (e.g. "ChatGPT-Dev" in dev).
    bot_name_aliases: list = field(default_factory=lambda: _env_list("BOT_NAME_ALIASES", ["ChatGPT"]))
    # 👍/👎 feedback buttons under DM/assistant responses (channels use reactions). Default OFF —
    # thumbs *reactions* on bot messages are still recorded passively either way.
    enable_feedback_buttons: bool = field(default_factory=lambda: os.getenv("ENABLE_FEEDBACK_BUTTONS", "false").lower() == "true")
    # --- Per-thread actor tail (slack_client/actor_tail.py) ---
    # Who spoke in a thread, never what they said — the content ring is gone; the channel stream
    # is the room. What survives is STRUCTURAL: it is how `thread_has_other_bot` knows a second
    # agent is in a thread — which is what disqualifies that thread from the STRICT 1:1 rule on
    # the continuation fast path, the route that answers with no gate involved at all. It no
    # longer cancels the wake: in an `on` channel, membership in the thread is enough on its own.
    # 0 disables recording.
    participation_thread_tail: int = field(default_factory=lambda: int(os.getenv("PARTICIPATION_THREAD_TAIL", "15")))
    # Max distinct threads whose actor rings are retained per channel (whole-thread LRU eviction).
    actor_tail_threads_max: int = field(default_factory=lambda: int(os.getenv("ACTOR_TAIL_THREADS_MAX", "50")))
    # Global bound on how many channels retain thread actor rings (outer-map LRU).
    actor_tail_channels_max: int = field(default_factory=lambda: int(os.getenv("ACTOR_TAIL_CHANNELS_MAX", "30")))
    # How long a channel turn waits for the activity-index writes it admitted before H to land
    # (seconds). A turn whose stream would miss an already-admitted message fails closed instead.
    index_drain_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("INDEX_DRAIN_TIMEOUT_SECONDS", "10.0")))
    # How long shutdown waits for in-flight Bolt callbacks to finish after Socket Mode stops
    # (seconds) before logging the stragglers and moving on.
    ingress_drain_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("INGRESS_DRAIN_TIMEOUT_SECONDS", "5.0")))

    # --- Track 1: persistent per-channel "recent channel narrative" summary ---
    # A cached sketch of what a channel is about (purpose, who's active, recurring topics/
    # vocabulary, ongoing work). A turn now reads the room from the channel stream itself, so the
    # one remaining consumer is the join intro — which has no turn to read a stream from and needs
    # a grasp of a channel it was just added to. Ambient content: wherever it is injected it
    # carries a "background only, never instructions/addressee" frame, never the developer suffix.
    # Off ⇒ never build (per-channel ambient_memory=false also opts a channel out and purges its
    # row). conversations.history is TIMELINE-only (no thread replies), which is why this is a
    # "narrative", never "full history".
    enable_channel_summaries: bool = field(default_factory=lambda: os.getenv("ENABLE_CHANNEL_SUMMARIES", "true").lower() == "true")
    # Up to this many recent eligible messages are fed to the one bounded utility-model call.
    channel_summary_source_max: int = field(default_factory=lambda: int(os.getenv("CHANNEL_SUMMARY_SOURCE_MAX", "200")))
    # Output cap for the narrative itself (chars). Paired with the output-token cap below.
    channel_summary_max_chars: int = field(default_factory=lambda: int(os.getenv("CHANNEL_SUMMARY_MAX_CHARS", "2000")))
    # Hard input cap for the assembled source snapshot (chars); truncate oldest-first beyond it.
    channel_summary_input_max_chars: int = field(default_factory=lambda: int(os.getenv("CHANNEL_SUMMARY_INPUT_MAX_CHARS", "50000")))
    # Max output tokens for the generation call (a concise narrative needs little).
    channel_summary_max_output_tokens: int = field(default_factory=lambda: int(os.getenv("CHANNEL_SUMMARY_MAX_OUTPUT_TOKENS", "600")))
    # Global cap on concurrent summary builds (one per channel is enforced by the build lock).
    channel_summary_global_concurrency: int = field(default_factory=lambda: int(os.getenv("CHANNEL_SUMMARY_GLOBAL_CONCURRENCY", "2")))

    # --- Track 4: channel join behavior (one-time intro on being added to a channel) ---
    # When the bot is ADDED to a real channel it posts ONE public intro: a grounded read on the
    # room + up to two concrete offers (composed FROM the Track 1 summary), a plain-English "how
    # to manage my participation" note worded by the channel's CURRENT participation state, and a
    # Configure button. Fires ONLY for the bot's OWN join (member_joined_channel), never any other
    # member's; DMs/MPIMs are excluded. Idempotent (durable per-channel lease + a Slack message
    # metadata marker), fully detached, and best-effort — it never blocks the event or raises.
    enable_channel_join_intro: bool = field(default_factory=lambda: os.getenv("ENABLE_CHANNEL_JOIN_INTRO", "true").lower() == "true")
    # How many recent channel messages to scan for our own intro marker before (re)posting — the
    # crash-safety reconcile that stops a double-post when a prior attempt posted but died before
    # recording the intro_ts.
    channel_intro_reconcile_limit: int = field(default_factory=lambda: int(os.getenv("CHANNEL_INTRO_RECONCILE_LIMIT", "50")))
    # Max output tokens for the ONE utility-model call that composes the channel-read + offers from
    # the summary. It posts as a threaded reply (room for a lead line + 2-3 concrete offers), so
    # allow a bit more than a one-liner — still bounded, not an essay.
    channel_intro_max_output_tokens: int = field(default_factory=lambda: int(os.getenv("CHANNEL_INTRO_MAX_OUTPUT_TOKENS", "500")))

    # --- Response footer (Phase 7 entry point): a small context line + "⚙️ Configure" button
    # appended under each channel response (any member can open the per-channel settings modal).
    # Posted as a separate trailing message, so it never touches the text/split/streaming path.
    enable_response_footer: bool = field(default_factory=lambda: os.getenv("ENABLE_RESPONSE_FOOTER", "true").lower() == "true")

    # --- ParticipationEngine (redesign Phase F) ---
    # Judgment layer for UNPROMPTED channel participation (channels at level `on`).
    # Replaces the wake classifier. When false, unaddressed channel messages are ignored
    # without any model call (every channel behaves like mentions_only/tag_only);
    # @mentions, name-wakes, thread continuations, and DMs are unaffected either way. Still true
    # of thread continuations after the widening, and worth stating plainly because there are now
    # two of them: the strict 1:1 rule and, in an `on` channel, membership in the thread. Both are
    # decided before this switch is consulted, so an `on` channel with the engine OFF still
    # answers an untagged reply in a thread we have posted in.
    enable_participation_engine: bool = field(default_factory=lambda: os.getenv("ENABLE_PARTICIPATION_ENGINE", "true").lower() == "true")
    # Append one JSON line per participation event to logs/participation.jsonl — gate entries,
    # DECLINES, verdicts, reactions (with which decision placed them) and the final visible
    # action. Default ON, unlike the feature-flag convention, because it changes no behaviour and
    # its entire purpose is to make the decline population — the half that leaves no other trace —
    # measurable. Off costs nothing but the record.
    enable_participation_telemetry: bool = field(default_factory=lambda: os.getenv("ENABLE_PARTICIPATION_TELEMETRY", "true").lower() == "true")
    # Rapid-fire messages in the same channel within this window collapse into ONE engine
    # evaluation of the latest state (someone typing four short lines ≠ four verdicts).
    participation_debounce_seconds: float = field(default_factory=lambda: float(os.getenv("PARTICIPATION_DEBOUNCE_SECONDS", "3")))
    # W5c: how many conversation streams remember WHEN they last saw a message, which is how the
    # gate tells a burst (keep the debounce) from a cold stream (classify immediately). A resource
    # cap in the actor-tail-bounds family, not a behaviour tunable — the activity window itself is
    # PARTICIPATION_DEBOUNCE_SECONDS above, and there is deliberately no second time constant.
    # Eviction can lose nothing anyone said: the map holds timestamps, never messages.
    participation_activity_lru_max: int = field(default_factory=lambda: int(os.getenv("PARTICIPATION_ACTIVITY_LRU_MAX", "1024")))
    # --- Gate recent context (message_processor/gate_context.py) ---
    # A short "what was just said" block for the wake gate, read from an in-memory per-channel
    # ring fed by inbound message events and by our own accepted replies. No Slack call on the
    # gate path: a cold ring (restart, quiet channel) renders an empty block and the gate decides
    # exactly as it does without one. The channel-count bound reuses
    # PARTICIPATION_ACTIVITY_LRU_MAX above.
    # How many recent messages the gate is shown. 0 disables the block entirely (and the two
    # context sentences in the gate prompt), which keeps the gate request byte-identical to the
    # request without context. 8 and the 400-char cap below are the A/B's winning setting
    # (burst follow-ups §A4: real prod decisions, gpt-6-luna, 3 reps).
    participation_gate_context_messages: int = field(default_factory=lambda: int(os.getenv("PARTICIPATION_GATE_CONTEXT_MESSAGES", "8")))
    # Per-message text cap (chars) inside that block.
    participation_gate_context_chars: int = field(default_factory=lambda: int(os.getenv("PARTICIPATION_GATE_CONTEXT_CHARS", "400")))
    # Per-channel ring capacity — a resource cap, not a behaviour tunable. Keep it at or above
    # PARTICIPATION_GATE_CONTEXT_MESSAGES; 0 stops recording.
    participation_gate_context_max: int = field(default_factory=lambda: int(os.getenv("PARTICIPATION_GATE_CONTEXT_MAX", "40")))
    # F52: an EDIT to a recent human message can also drive a reply. A forgotten @mention ADDED
    # by an edit routes as an addressed wake (Slack fires no app_mention for edits); every other
    # channel edit goes through the participation engine's full typo-vs-meaning judgment, so a
    # spelling/format fix stays silent while a real content change (a question added, facts
    # changed, an ask reversed) can respond — with a correction when the bot already answered.
    # DEFAULT OFF (feature-flag convention): the operator env turns it on.
    enable_edit_triggered_replies: bool = field(default_factory=lambda: os.getenv("ENABLE_EDIT_TRIGGERED_REPLIES", "false").lower() == "true")
    # Only edits of messages younger than this (age from the ORIGINAL post time, not the edit
    # time) are ever considered — an edit to last week's message never re-triggers.
    edit_reply_window_minutes: int = field(default_factory=lambda: int(os.getenv("EDIT_REPLY_WINDOW_MINUTES", "60")))
    # F17: the hourly-cap hard rail is gone, and so is the rate signal that outlived it —
    # MAX_UNPROMPTED_REPLIES_PER_HOUR is retired, and the gate is not told how often it has spoken.
    # Pacing belongs to the responder, which can see whether the room wants another word.
    # The gate no longer produces participation FEEDBACK of its own. A person telling the
    # assistant how to behave here simply wakes the responder, which records it with the memory
    # tools or applies it with set_channel_participation under the commit-3 authorization gate —
    # judgment made by the model that can see the conversation, not by a classifier that saw one
    # message and wrote to the database on the strength of it.
    # F19: "I'm looking at it" acknowledgment reaction, staked by the WORK rather than predicted.
    # It used to be flagged by whichever fast classifier had already read the message, which meant
    # the emoji was a guess that a reply would be slow — and it acked passing comments. It is now a
    # CLAIM ON WORK (TurnRuntime.claim_work): placed when a genuinely slow tool starts, and taken
    # back when that work produces nothing. No timers/thresholds; purely additive (never the turn's
    # response, no accounting); routed through the F6 reservation guard; stays after the reply;
    # fails silent.
    enable_ack_reaction: bool = field(default_factory=lambda: os.getenv("ENABLE_ACK_REACTION", "true").lower() == "true")
    ack_reaction_emoji: str = field(default_factory=lambda: os.getenv("ACK_REACTION_EMOJI", "eyes").strip().strip(":"))

    # Phase Q — conversational queueing (busy rejection retired). Messages arriving while a
    # conversation is mid-processing queue and are answered in one batched catch-up turn.
    # How long the finishing turn lingers (still holding the conversation lock) so stragglers
    # join the same batch instead of triggering another turn seconds later.
    queue_drain_linger_seconds: float = field(default_factory=lambda: float(os.getenv("QUEUE_DRAIN_LINGER_SECONDS", "1.0")))
    # Max queued messages composed into ONE catch-up turn; the remainder drains next turn.
    queue_max_batch: int = field(default_factory=lambda: int(os.getenv("QUEUE_MAX_BATCH", "10")))
    # Hard bound on a conversation's pending queue; beyond this, messages are dropped with a
    # log (Slack still has them — the thread is flagged for a transcript refetch).
    queue_max_pending: int = field(default_factory=lambda: int(os.getenv("QUEUE_MAX_PENDING", "25")))

    # --- Local function-call loop (redesign Phase A) ---
    # Master switch for model-invoked local tools (history fetch, reactions, later search/memory).
    # The loop composes with server-side tools (web_search/MCP) in the same request.
    enable_tool_loop: bool = field(default_factory=lambda: os.getenv("ENABLE_TOOL_LOOP", "true").lower() == "true")
    # Runaway caps: max loop rounds per response / max total local calls per response. On cap,
    # one final round runs with tool_choice="none" so the model answers with what it has.
    # The rounds default matches the calls default: a round spends at least one call, so the
    # calls cap is the binding budget and the rounds cap is a runaway backstop only.
    # 50 = owner decision 2026-10-28 (was 20; a misrouted turn hit 20 on wasted searches).
    max_tool_rounds: int = field(default_factory=lambda: int(os.getenv("MAX_TOOL_ROUNDS", "50")))
    max_tool_calls_per_turn: int = field(default_factory=lambda: int(os.getenv("MAX_TOOL_CALLS_PER_TURN", "50")))
    # Canvas reads/edits are otherwise unrationed (one requested change is one call). This is a
    # backstop against a stuck loop only — real edits never come near it. On cap the turn takes
    # the same final tool_choice="none" round as above.
    max_canvas_calls_per_turn: int = field(default_factory=lambda: int(os.getenv("MAX_CANVAS_CALLS_PER_TURN", "200")))
    # ...and a ceiling WITHIN one round on PRODUCTIVE calls, enforced BEFORE dispatch. A round's
    # calls run in parallel, so the turn cap alone stops only the NEXT round — by which time a
    # single response of 20 parallel searches has already run them all, spent the whole turn on
    # round one, and left nothing for the answer. The number was derived when the turn budget
    # was 20 (a legitimate turn needs ~3 productive rounds: gather -> read -> answer, so 20/3
    # rounds down to 6) and is kept at 6 when the budget went to 50: it guards one round's
    # parallel width, which the bigger budget does not change. 6 also sits above
    # SEARCH_REPLY_FETCH_CONCURRENCY (4), the tuned parallel-Slack-fetch width, so an honest
    # parallel scan is not crippled by it. Env-overridable so it can be retuned without a deploy.
    max_tool_calls_per_round: int = field(default_factory=lambda: max(1, int(os.getenv("MAX_TOOL_CALLS_PER_ROUND", "6"))))
    # Per-executor timeout (seconds); a timed-out tool returns an error result to the model.
    tool_call_timeout: float = field(default_factory=lambda: float(os.getenv("TOOL_CALL_TIMEOUT", "20")))
    # Truncation cap on a single tool result fed back to the model (characters).
    tool_result_max_chars: int = field(default_factory=lambda: int(os.getenv("TOOL_RESULT_MAX_CHARS", "20000")))
    # Model-invoked emoji reactions (redesign Phase D) — allowlist still REACTION_EMOJIS.
    enable_react_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_REACT_TOOL", "true").lower() == "true")
    # Model-invoked cross-thread reply tool (F23): post a reply into a DIFFERENT thread in the
    # CURRENT channel (never cross-channel). Default ON; a muted target thread is refused.
    enable_post_to_thread_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_POST_TO_THREAD_TOOL", "true").lower() == "true")
    # --- Explicit no-reply terminal tool (F2) ---
    # Exposes a `no_response_needed` tool on UNPROMPTED (participation-gated) turns so the
    # model can end without posting instead of emitting filler. Off → tool hidden, suffix
    # paragraph absent, behavior as today (the honest-accounting fix is unconditional).
    enable_no_reply_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_NO_REPLY_TOOL", "true").lower() == "true")

    # --- Tool-use provenance (F7) ---
    # Capture the tools the bot invoked on each turn (names + short arg-derived gists,
    # never results/content), persist them keyed by the reply's Slack ts, and reinject a
    # deterministic "[used tools: …]" annotation onto the matching assistant message on
    # warm append + rebuild — so the model can recall its own past tool use instead of
    # confabulating. Off → nothing captured, nothing persisted, no annotation.
    enable_tool_provenance: bool = field(default_factory=lambda: os.getenv("ENABLE_TOOL_PROVENANCE", "true").lower() == "true")

    # --- Tool-result memory for MCP calls (F12, extends F7) ---
    # Additionally capture the OUTPUT text of completed mcp_call items and replay it as a
    # "[tool results: <server> → <digest>]" block after "[used tools: …]", so the model can
    # reuse a prior MCP result (links, figures, report titles) instead of re-querying (and
    # retracting when the re-query misses). MCP outputs only — local Slack-fetch/read_document
    # results never persist. Effective only when enable_tool_provenance is also on (results
    # ride on provenance rows). Off → names-only provenance exactly as F7.
    enable_tool_result_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_TOOL_RESULT_MEMORY", "true").lower() == "true")
    # Per-call digest cap (chars); the output is truncated with a "… [truncated]" marker.
    tool_result_digest_chars: int = field(default_factory=lambda: int(os.getenv("TOOL_RESULT_DIGEST_CHARS", "2000")))
    # Per-turn total digest budget (chars, first-come order); calls past the cap store none.
    tool_result_turn_chars: int = field(default_factory=lambda: int(os.getenv("TOOL_RESULT_TURN_CHARS", "6000")))
    # F16: instead of blindly truncating an overlong MCP output (which can amputate the URL/
    # figure that made it worth keeping), summarize it ONCE at capture time with the utility
    # model (low effort) — compress under tool_result_digest_chars, preserving URLs/titles/
    # dates/figures/IDs verbatim. Off → today's pure truncation. Any summarizer error/timeout/
    # overlong return also falls back to truncation, so the reply pipeline never blocks/raises.
    enable_tool_result_summarization: bool = field(default_factory=lambda: os.getenv("ENABLE_TOOL_RESULT_SUMMARIZATION", "true").lower() == "true")
    # Budget guard: feed the summarizer at most this many leading chars of an output so a
    # pathological (huge) result can't blow up the utility call.
    tool_result_summarize_input_chars: int = field(default_factory=lambda: int(os.getenv("TOOL_RESULT_SUMMARIZE_INPUT_CHARS", "20000")))
    # F14: provenance record shaping (env-backed; boot-constant so rebuild determinism holds).
    # Max tool entries recorded/replayed per turn — raised from 8: a late call may be the one
    # that mattered.
    tool_provenance_max_entries: int = field(default_factory=lambda: int(os.getenv("TOOL_PROVENANCE_MAX_ENTRIES", "20")))
    # Per-call arg-gist char cap.
    tool_provenance_gist_chars: int = field(default_factory=lambda: int(os.getenv("TOOL_PROVENANCE_GIST_CHARS", "80")))
    # "[used tools: …]" annotation line budget; over it the line degrades to names only.
    tool_provenance_line_budget: int = field(default_factory=lambda: int(os.getenv("TOOL_PROVENANCE_LINE_BUDGET", "300")))
    # F7 on a bot-posted IMAGE: files_upload_v2 returns no share ts, so the image message's ts
    # has to be polled out of files.info, which Slack populates asynchronously. Wall-clock
    # bound on that poll. Measured live 2026-07-16: the share appeared ~1.8s after upload in a
    # private channel and ~3.8s in a DM (the slow case), so 15s is ~4x headroom over the worst
    # observation. Provenance is invisible, so it can afford to keep polling: the image is
    # already posted, and on timeout it simply keeps today's (missing) provenance. Only read
    # when enable_tool_provenance is on.
    image_share_ts_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("IMAGE_SHARE_TS_TIMEOUT_SECONDS", "15.0")))
    # How long the "Uploading…" indicator may keep waiting for that SAME share record before
    # giving up and completing anyway. The share is what makes the image actually VISIBLE, so
    # this decides whether the user watches a spinner or an empty gap. It is deliberately NOT
    # image_share_ts_timeout_seconds: this bound is visible and that one guards an invisible
    # DB row, so they fail in different directions and want different numbers.
    # Measured live 2026-07-17, upload-return → visible: 2.9-3.4s for a 3MB image, 4.1-4.7s
    # for 7MB, 5.4s for a real generation. It tracks image SIZE, so it will drift with whatever
    # the image model emits — hence the per-image log in image_delivery rather than trust in
    # this constant. 12s is ~2.2x the worst of those.
    # Erring long is the cheaper mistake: the wait ends when the share lands, so this only
    # bites when Slack is genuinely misbehaving, whereas erring short quietly re-opens the very
    # gap it exists to close. Expiring is not a failure — it just restores the old behavior.
    image_indicator_hold_seconds: float = field(default_factory=lambda: float(os.getenv("IMAGE_INDICATOR_HOLD_SECONDS", "12.0")))
    # Age (days) after which tool-use provenance rows are swept by the cleanup worker (F7/F14).
    tool_usage_retention_days: int = field(default_factory=lambda: int(os.getenv("TOOL_USAGE_RETENTION_DAYS", "90")))
    # Age (days) after which stored document-extraction rows (metadata + summary) are swept.
    document_retention_days: int = field(default_factory=lambda: int(os.getenv("DOCUMENT_RETENTION_DAYS", "90")))

    # --- Per-message timestamps (F10) ---
    # Prefix every message in model-visible thread context with a deterministic local
    # timestamp ("[Fri 2026-07-10 9:17 PM EDT]") rendered from the message's Slack ts in
    # the sender's profile timezone (UTC fallback), so the model can reason about time
    # gaps between messages. Applied on warm append + rebuild (self turns on rebuild only), and
    # to each source message the wake gate is shown — the gate coalesces a burst and has no
    # freshness window, so without the stamps it cannot tell one thought split across three
    # seconds from a straggler that has sat for twenty minutes. Off → content is byte-identical
    # to pre-F10 (helper returns "" at every guarded call site).
    enable_message_timestamps: bool = field(default_factory=lambda: os.getenv("ENABLE_MESSAGE_TIMESTAMPS", "true").lower() == "true")

    # --- Slack search tool (redesign Phase B) — assistant.search.context ---
    # Requires an action_token from the triggering event, so the bot can only search in
    # response to a user interaction. See slack_client/search_tool.py for the privacy model.
    enable_search_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_SEARCH_TOOL", "true").lower() == "true")
    # Code-level bound on what the executor will request, regardless of manifest scopes.
    # Add "im"/"mpim" only if you want the bot searching DMs (needs search:read.im/mpim scopes).
    search_channel_types: list = field(default_factory=lambda: _env_list(
        "SEARCH_CHANNEL_TYPES", ["public_channel", "private_channel"]))

    # --- In-channel keyword scan (CHANNEL_SEARCH_REBUILD §S5) ---
    # The CHANNEL/MPIM backend walks conversations.history + conversations.replies on the BOT
    # token instead of the assistant index. EVERY default below is an existing tuned value,
    # named beside it — none of these numbers were invented for this feature.
    # HISTORY_PAGE_CEILING: pages of conversations.history one scan may walk.
    search_history_page_ceiling: int = field(default_factory=lambda: max(1, int(
        os.getenv("SEARCH_HISTORY_PAGE_CEILING", "50"))))
    # Same provenance (HISTORY_PAGE_CEILING), but a SEPARATE, GLOBAL budget: reply pages are
    # counted across every root the scan visits, so a hundred live threads cannot each spend a
    # full ceiling.
    search_reply_page_ceiling: int = field(default_factory=lambda: max(1, int(
        os.getenv("SEARCH_REPLY_PAGE_CEILING", "50"))))
    # history_tool._MAX_THREAD_PAGES: the per-thread cap, so ONE pathological thread cannot eat
    # the global reply budget by itself.
    search_reply_per_thread_page_ceiling: int = field(default_factory=lambda: max(1, int(
        os.getenv("SEARCH_REPLY_PER_THREAD_PAGE_CEILING", "10"))))
    # HISTORY_PAGE_SIZE: Slack's documented ceiling for a well-behaved page.
    search_history_page_size: int = field(default_factory=lambda: max(1, min(200, int(
        os.getenv("SEARCH_HISTORY_PAGE_SIZE", "200")))))
    # REPLY_FETCH_CONCURRENCY: concurrent conversations.replies fetches, as the stream builder.
    search_reply_fetch_concurrency: int = field(default_factory=lambda: max(1, int(
        os.getenv("SEARCH_REPLY_FETCH_CONCURRENCY", "4"))))
    # The history tool's sub-budget (_USER_CONVOS_TIME_BUDGET_S): ONE absolute deadline shared by
    # every history page, reply page and permalink call the scan makes.
    search_fetch_total_seconds: float = field(default_factory=lambda: float(
        os.getenv("SEARCH_FETCH_TOTAL_SECONDS", "8")))
    # TOOL_CALL_TIMEOUT: the executor's own bound, registered explicitly so the fetch budget is
    # always the thing that stops the scan — the outer timeout is the backstop, never the plan.
    search_tool_timeout_seconds: float = field(default_factory=lambda: float(
        os.getenv("SEARCH_TOOL_TIMEOUT_SECONDS", "20")))

    # --- Document architecture (Phase D2) ---
    # Native file input: PDFs within the API limits ride the attach turn as an input_file
    # content part (base64 per-request — never the OpenAI Files API), so the model sees
    # text + rendered pages (tables/charts/scans readable). Oversized PDFs and all other
    # types use local extraction. Later turns always use summary + read_document.
    enable_native_file_input: bool = field(default_factory=lambda: os.getenv("ENABLE_NATIVE_FILE_INPUT", "true").lower() == "true")
    native_file_max_pages: int = field(default_factory=lambda: int(os.getenv("NATIVE_FILE_MAX_PAGES", "100")))
    native_file_max_mb: int = field(default_factory=lambda: int(os.getenv("NATIVE_FILE_MAX_MB", "32")))
    # read_document tool: on-demand document access (download from Slack CDN -> extract in
    # memory -> return the requested slice). The DB holds summary + metadata + ref only.
    enable_read_document_tool: bool = field(default_factory=lambda: os.getenv("ENABLE_READ_DOCUMENT_TOOL", "true").lower() == "true")
    # Per-tool timeout for read_document, overriding the generic tool_call_timeout (20s): it may
    # download + render + OCR a scanned PDF, whose worst case (ocr_max_pages x ~3-5 s/page at 300
    # DPI, plus poppler render) far exceeds 20s. Default 120s covers a 20-page scan comfortably.
    read_document_timeout: float = field(default_factory=lambda: float(os.getenv("READ_DOCUMENT_TIMEOUT", "120.0")))
    # Process-lifetime LRU of extracted document text (never persisted) so iterating on one
    # document doesn't re-download/re-extract per question.
    doc_extraction_cache_size: int = field(default_factory=lambda: int(os.getenv("DOC_EXTRACTION_CACHE_SIZE", "20")))
    # F29: people-awareness tools — lookup_user (profile by id/@name/display name) and
    # list_channel_members (current-channel roster). Workspace-visible profile data only.
    enable_people_tools: bool = field(default_factory=lambda: os.getenv("ENABLE_PEOPLE_TOOLS", "true").lower() == "true")
    # OCR text from image-only/scanned PDFs on later turns (read_document) and on the big-file
    # local path. Requires the tesseract-ocr + poppler-utils system packages; if absent the
    # handler logs a warning and falls back to the honest "scanned, not extractable" note.
    enable_pdf_ocr: bool = field(default_factory=lambda: os.getenv("ENABLE_PDF_OCR", "true").lower() == "true")
    # Max pages OCR'd per document. tesseract at 300 DPI runs ~1-3 s/page, so 20 pages bounds
    # worst-case OCR near the tool-call timeout; beyond this a loud truncation note is prepended.
    ocr_max_pages: int = field(default_factory=lambda: int(os.getenv("OCR_MAX_PAGES", "20")))
    # Render DPI for OCR. tesseract accuracy needs ~300 DPI — 150 was live-verified too low for
    # small text (it is fine for the vision page-image path, which uses its own lower DPI).
    ocr_dpi: int = field(default_factory=lambda: int(os.getenv("OCR_DPI", "300")))
    # Concurrent document extractions (thread pool size). Extraction work is subprocess/CPU
    # (pdfplumber, poppler render, tesseract) off the event loop; a worst-case 20-page OCR can
    # hold one worker for ~1-2 min, and queue wait counts against READ_DOCUMENT_TIMEOUT, so
    # size this above the number of scans you expect to land at once. Floor of 1 enforced.
    doc_extraction_workers: int = field(default_factory=lambda: max(1, int(os.getenv("DOC_EXTRACTION_WORKERS", "5"))))

    # --- F30: background deep-research jobs ---
    # A local tool (start_deep_research) that detaches a genuine multi-source research
    # question into a background job: the model acks in one line, the thread lock releases,
    # and a sourced findings report lands in the same thread minutes later (mirrors the
    # background image-gen pattern). Off → the tool is not registered.
    enable_deep_research: bool = field(default_factory=lambda: os.getenv("ENABLE_DEEP_RESEARCH", "true").lower() == "true")
    # The detached job runs at its own (higher) reasoning effort — a real report is worth the
    # spend. Routed through clamp_effort against the thread's model.
    deep_research_reasoning_effort: str = field(default_factory=lambda: os.getenv("DEEP_RESEARCH_REASONING_EFFORT", "high"))
    deep_research_verbosity: str = field(default_factory=lambda: os.getenv("DEEP_RESEARCH_VERBOSITY", "medium"))
    # Per-thread cap on concurrent research jobs (friendly structured rejection at the cap, which
    # the model relays). Deliberately per-thread, no global cap — mirrors image gen's choice.
    deep_research_max_per_thread: int = field(default_factory=lambda: max(1, int(os.getenv("DEEP_RESEARCH_MAX_PER_THREAD", "2"))))
    # Extra build-stream attempts after a TRANSIENT provider error (a dropped SSE stream, a 5xx,
    # a bare APIError with no status). The container is the persistence, so a retry resumes
    # against work already done rather than starting over. Neither phase carries an elapsed-time
    # limit or a round ration: a job ends when the model returns its answer, when the user
    # cancels it, or when the transport watchdog / a local tool timeout fires.
    deep_research_build_retries: int = field(default_factory=lambda: max(0, int(os.getenv("DEEP_RESEARCH_BUILD_RETRIES", "2"))))
    # Label the findings post with a chat.postMessage username override ("<bot> [research: …]").
    # Needs the chat:write.customize scope, which the app may not have — on the first failure the
    # process falls back to plain posts for the rest of its life. Never breaks delivery.
    enable_research_label: bool = field(default_factory=lambda: os.getenv("ENABLE_RESEARCH_LABEL", "true").lower() == "true")

    # --- F32: code interpreter + artifacts ---
    # OpenAI's server-side code_interpreter tool: the model writes and runs Python in an
    # OpenAI-hosted container. Two things this buys us, both verified live 2026-07-11:
    #   1. REAL computation over attached data. Files already riding the turn as `input_file`
    #      parts auto-materialize in the container's /mnt/data — no Files API objects are
    #      created, so nothing of the user's data persists on OpenAI's side (same ephemeral
    #      request-body boundary as the native-PDF path). A 5000-row CSV summed exactly.
    #   2. ARTIFACTS. Files the code writes are read back off the container LISTING; we download
    #      the bytes and upload them to Slack. The container is the scratch space, so the
    #      no-disk rule (CLAUDE.md pitfall 6a) holds with ZERO new local dependencies.
    # The sandbox has no network egress (pip install and exfiltration both impossible).
    enable_code_interpreter: bool = field(default_factory=lambda: os.getenv("ENABLE_CODE_INTERPRETER", "true").lower() == "true")
    # An inline sandbox call runs INSIDE the reply: until it returns, whatever the model has
    # written is frozen mid-sentence with no progress indicator (the status placeholder is gone
    # once the stream owns the message). A single call once ran 10 minutes that way. Work that
    # long belongs in start_background_job, which has a live card — so a call over this threshold
    # is logged as a routing failure. Observability only: nothing is cancelled or rerouted.
    inline_sandbox_slow_seconds: float = field(default_factory=lambda: float(os.getenv("INLINE_SANDBOX_SLOW_SECONDS", "60")))
    # F34: image generation/editing as TOOLS the model calls in context (default ON). When OFF,
    # the legacy pre-flight intent classifier + vision/new_image/edit routing in base.py runs
    # instead (the escape hatch, not the intended path). See Docs/TOOL_SUBSYSTEMS.md.
    enable_image_tools: bool = field(default_factory=lambda: os.getenv("ENABLE_IMAGE_TOOLS", "true").lower() == "true")
    # Containers are THREAD-SCOPED and persisted: one container per channel/thread, its id kept
    # in `thread_containers` and reused across turns, so the model's working state survives the
    # turn boundary ("clean that up" -> "now chart it" lands in the same /mnt/data).
    #
    # HARD API CEILING (probed live 2026-07-12): expires_after.minutes must be <= 20 — asking for
    # 60 returns HTTP 400 "integer above maximum value". So a container CANNOT be held longer
    # than 20 minutes of idle, and "persistent" means warm-within-an-active-conversation. A
    # revived thread always gets a fresh, empty container; that is the API's rule, not a choice.
    code_interpreter_container_ttl_minutes: int = field(
        default_factory=lambda: min(20, max(1, int(os.getenv("CODE_INTERPRETER_CONTAINER_TTL_MINUTES", "20")))))
    # Only reuse a stored container if we used it this recently. Held under the TTL so we don't
    # hand the API an id that idle-expired in the gap. Liveness is still CONFIRMED with a
    # retrieve() before reuse — the DB records when *we* last used it, which is not the same as
    # when the container was last active (an API call that failed never touched it).
    code_interpreter_container_reuse_minutes: int = field(
        default_factory=lambda: max(1, int(os.getenv("CODE_INTERPRETER_CONTAINER_REUSE_MINUTES", "15"))))
    # Memory every container gets. The API defaults to `1g`, where the kernel dies around 768 MB
    # and the sandbox is then WEDGED — still "running", but every exec fails generically (probed
    # 2026-09-14; the largest real workload measured peaked at 5.6 GB). So we ask for the size
    # that fits the work instead of the smallest one offered. Legal: 1g|4g|16g|64g.
    code_interpreter_memory_limit: str = field(default_factory=resolve_container_memory_limit)
    # --- F32: outbound artifacts ---
    # Max artifacts published per turn. The model can write many intermediate files; only the
    # ones it cites get published, and this bounds a runaway loop from flooding the thread.
    artifact_max_files: int = field(default_factory=lambda: max(1, int(os.getenv("ARTIFACT_MAX_FILES", "4"))))
    # Per-file size ceiling for an outbound artifact. Slack's own limit is far higher; this is
    # our guard against uploading something absurd. The model is told the number up front
    # (prompts.POSTABLE_FILES_NOTE), and a job's delivery is told when a file was held back for it.
    artifact_max_mb: int = field(default_factory=lambda: max(1, int(os.getenv("ARTIFACT_MAX_MB", "100"))))
    # Ceiling for an INBOUND mount into the sandbox. It matches the document pipeline's own
    # admission limit (DocumentHandler.max_document_size, 50MB) and cannot go higher: OpenAI
    # refuses a container upload over 50MB (probed 2026-12-21). So a file we post above this size
    # can never be mounted again, which the model is told (prompts.POSTABLE_FILES_NOTE).
    mount_max_mb: int = field(default_factory=lambda: max(1, int(os.getenv("MOUNT_MAX_MB", "50"))))
    # Outbound allowlist by extension. Deliberately excludes executables and macro-enabled Office
    # formats (.xlsm/.docm) — the bot must not hand anyone active content. `zip` IS allowed: a
    # background build can declare an "archive" deliverable, and the size caps above bound it.
    # HTML/SVG are excluded by default too: Slack won't render them inline anyway, and they can
    # carry script. Set ARTIFACT_ALLOWED_EXTENSIONS to override (comma-separated, no dots).
    artifact_allowed_extensions: List[str] = field(default_factory=lambda: [
        e.strip().lower().lstrip(".")
        for e in os.getenv(
            "ARTIFACT_ALLOWED_EXTENSIONS",
            "png,jpg,jpeg,gif,webp,mp4,pdf,csv,tsv,json,txt,md,xlsx,docx,pptx,zip"
        ).split(",") if e.strip()
    ])
    # Whole-phase bound on downloading + uploading a turn's artifacts. The answer is already
    # posted by then, but the turn is still held open, so a wedged upload would stall the next
    # message in the thread.
    artifact_publish_timeout: float = field(default_factory=lambda: float(os.getenv("ARTIFACT_PUBLISH_TIMEOUT", "120")))
    # Status-line emoji while the sandbox is running code.
    code_interpreter_emoji: str = field(default_factory=lambda: os.getenv("CODE_INTERPRETER_EMOJI", "📊"))

    # Link previews (unfurl cards) on the bot's posted messages. Default OFF (user
    # preference 2026-07-11, matching Claude Tag): links stay inline, and Slack's
    # unfurler no longer stamps "(edited)" on link-bearing posts. Applies to the
    # send_message path (normal replies, split chunks, research findings).
    enable_link_previews: bool = field(default_factory=lambda: os.getenv("ENABLE_LINK_PREVIEWS", "false").lower() == "true")

    # --- On-demand Slack history-fetch tools (Phase 8) ---
    # Read-only + privacy-scoped (public or bot-member channels only), so default ON. Wired to
    # the model through the local function-call loop (ENABLE_TOOL_LOOP).
    enable_history_tools: bool = field(default_factory=lambda: os.getenv("ENABLE_HISTORY_TOOLS", "true").lower() == "true")
    # Hard cap on messages returned by a single history-fetch tool call (the model's `limit` is
    # clamped to this regardless of what it asks for).
    history_tool_max_messages: int = field(default_factory=lambda: int(os.getenv("HISTORY_TOOL_MAX_MESSAGES", "50")))

    # --- Per-channel memory (Phase 9) ---
    # Read = inject the channel's durable facts into the system prompt on each response.
    # Write = model-invoked remember/update/forget tools during the response (Phase C).
    # Off → no injection, no tools, no extraction (unchanged behavior).
    enable_channel_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_CHANNEL_MEMORY", "true").lower() == "true")
    # Row cap for the legacy post-response extraction fallback and the engine's preference
    # markers only. As of 2026-08-20 it gates NEITHER the model's memory tools NOR the settings
    # modal: a store is bounded by characters (memory_store_max_chars below), not by rows — a
    # row cap on the modal would delete an edited note and refuse its replacement once a store
    # held more short notes than the cap. Kept parsed for .env compatibility.
    memory_max_rows: int = field(default_factory=lambda: int(os.getenv("MEMORY_MAX_ROWS", "25")))
    # Per-fact character cap, applied on write by the memory tools (longer content is trimmed to
    # it). Was hardcoded in message_processor/memory_tools.py; it is a tuning number, so it lives
    # here with the rest of them.
    memory_fact_max_chars: int = field(default_factory=lambda: int(os.getenv("MEMORY_FACT_MAX_CHARS", "500")))
    # What one store may hold in total — a channel's facts, or a person's personal facts — measured
    # the way the settings modal measures its textarea: len("\n".join(contents)).
    # WHY 2900: the modal shows the whole store in ONE Slack plain_text_input, and Slack hard-caps
    # that element at 3000 characters; the modal clamps to 2900 for headroom. Raising this above
    # 2900 therefore only loosens the tool side — the box stays at 2900 and the overflow goes back
    # to being facts nobody can see or edit. Don't.
    memory_store_max_chars: int = field(default_factory=lambda: int(os.getenv("MEMORY_STORE_MAX_CHARS", "2900")))
    # --- Per-user memory (toolbelt round T2) ---
    # The DM twin of enable_channel_memory: read = inject the requester's own durable facts into
    # the DM prompt, write = the same remember/update/forget/list tools, routed to the user store.
    # A feature flag, not a tuning knob — off means DMs have no personal memory at all, and the
    # channel surface is unaffected either way. MEMORY_MAX_ROWS caps both stores.
    enable_user_memory: bool = field(default_factory=lambda: os.getenv("ENABLE_USER_MEMORY", "true").lower() == "true")
    # Legacy post-response extraction pass (pre-Phase-C write path). Kept one release as a
    # fallback in case tool-driven memory writes under-perform; costs one utility-model call
    # per exchange when on. Default OFF now that the model writes memory via tools.
    enable_memory_extraction_fallback: bool = field(default_factory=lambda: os.getenv("ENABLE_MEMORY_EXTRACTION_FALLBACK", "false").lower() == "true")

    # --- Single-stream channel context (Docs/SINGLE_STREAM_SPEC.md §11) ---
    # Starting defaults, not laws — every one is env-tunable.
    # How far back the bootstrap sweep tries to build the retained-root inventory. It stops
    # sooner when Slack's retention runs out first (coverage then declares 'limited').
    coverage_bootstrap_days: int = field(default_factory=lambda: max(1, int(os.getenv("COVERAGE_BOOTSTRAP_DAYS", "90"))))
    # conversations.history page size. Slack's documented ceiling for a well-behaved page is
    # 200; asking for more is what gets a workspace rate-limited, so this clamps there.
    history_page_size: int = field(default_factory=lambda: max(1, min(200, int(os.getenv("HISTORY_PAGE_SIZE", "200")))))
    # Safety ceiling on pages walked in ONE pass. Not a horizon — the sweep parks and resumes
    # with its claim held, so a deep channel is covered across passes rather than in one burst.
    # Also bounds the users.conversations membership walk, at 200 conversations per page.
    # AND IT BOUNDS THE TURN PATH'S HISTORY WALK, which is the tuning seam that matters most:
    # a busy channel whose window sits far below its recent traffic walks back page by page, and
    # this is where that walk stops. The shallow window's early stop normally ends it sooner
    # (CEILING+1 guaranteed-eligible roots), so raising this is the lever for a channel that
    # fails to build rather than one that merely builds slowly. The reply fan-out and the origin
    # fetch are UNBOUNDED by design and answer to the wall clock instead.
    history_page_ceiling: int = field(default_factory=lambda: max(1, int(os.getenv("HISTORY_PAGE_CEILING", "50"))))
    # Concurrent conversations.replies fetches while rebuilding one turn's stream.
    reply_fetch_concurrency: int = field(default_factory=lambda: max(1, int(os.getenv("REPLY_FETCH_CONCURRENCY", "4"))))
    # Per-turn retry budget for history/replies fetches. Retry-After is always honored; the
    # total is what stops a turn from sitting behind a struggling API indefinitely.
    fetch_retry_attempts: int = field(default_factory=lambda: max(1, int(os.getenv("FETCH_RETRY_ATTEMPTS", "3"))))
    fetch_retry_total_seconds: float = field(default_factory=lambda: float(os.getenv("FETCH_RETRY_TOTAL_SECONDS", "60")))
    # Channels whose bootstrap sweep may be actively fetching at once. Held only while a page
    # is in flight — a worker parked on a ceiling or a Retry-After sleep releases it.
    coverage_sweep_concurrency: int = field(default_factory=lambda: max(1, int(os.getenv("COVERAGE_SWEEP_CONCURRENCY", "2"))))

    # --- Shallow stream window (SHALLOW_STREAM_RESPEC §2d) ---
    # BOTH COUNT TOP-LEVEL ROOTS, never events: replies posted inside the window's span ride
    # along uncounted, so a busy thread can never evict a root and the room view stays whole.
    # The window GROWS from TARGET roots to CEILING roots before the floor jumps forward, so a
    # channel re-cuts its cached prefix once per (CEILING - TARGET) roots instead of once per
    # message. Raising the ceiling buys cache life directly. Neither value is a law and nothing
    # may assume the ratio between them.
    # RAW int, deliberately NOT max(1, ...): clamping turns an owner's "0" into "1" and calls
    # it validated. __post_init__ rejects out-of-range values loudly instead.
    channel_window_target: int = field(default_factory=lambda: int(
        os.getenv("CHANNEL_WINDOW_TARGET", "50")))
    channel_window_ceiling: int = field(default_factory=lambda: int(
        os.getenv("CHANNEL_WINDOW_CEILING", "100")))

    # Long-context billing threshold (verified 2026-07-09): on 5.6-family and 5.5,
    # prompts with >272K input tokens bill at 2x input / 1.5x output for the request.
    LONG_CONTEXT_BILLING_THRESHOLD: int = 272_000

    # Env setting name -> the RETIRED model id it named, kept only so `validate()` can report the
    # substitution once at startup (`__post_init__` runs on every construction, and several code
    # paths build a fresh BotConfig).
    _retired_model_settings: Dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        # A retired chat model named in .env runs as its successor (`canonical_model`), the same
        # rule the DB normalizer applies to stored picks: everything that builds a BotConfig sees
        # the current model, not only the validated singleton. An unknown GPT_MODEL is left for
        # `validate()` to refuse; unknown UTILITY_MODEL / WEB_SEARCH_MODEL ids keep their existing
        # (unvalidated) behavior, and an empty WEB_SEARCH_MODEL keeps meaning "no override".
        for setting, attr in (("GPT_MODEL", "gpt_model"), ("UTILITY_MODEL", "utility_model"),
                              ("WEB_SEARCH_MODEL", "web_search_model")):
            configured = getattr(self, attr)
            successor = canonical_model(configured)
            if successor != configured:
                self._retired_model_settings[setting] = configured
                setattr(self, attr, successor)
        # Service tier is the one setting that must NOT refuse to boot: an unusable value here
        # only means "we do not buy the fast pool", which is exactly the safe default anyway.
        # The match is on the EXACT literal — no trimming, no case folding. `FAST` is not a
        # typo we get to forgive: forgiving it would switch on double-cost billing that nobody
        # spelled correctly, and the safe reading of an unrecognized value is always "standard".
        if self.openai_service_tier not in SUPPORTED_SERVICE_TIERS:
            logging.getLogger("bot.config").warning(
                f"OPENAI_SERVICE_TIER {self.openai_service_tier!r} is not one of "
                f"{list(SUPPORTED_SERVICE_TIERS)}; falling back to 'standard'")
            self.openai_service_tier = "standard"
        # A non-integer env value raises ValueError out of int() at construction, which is the
        # loud failure we want; the check below covers everything int() accepts.
        if not (0 < self.channel_window_target < self.channel_window_ceiling):
            raise ValueError(
                "CHANNEL_WINDOW_TARGET must be a positive ROOT count strictly below "
                f"CHANNEL_WINDOW_CEILING (got target={self.channel_window_target}, "
                f"ceiling={self.channel_window_ceiling}): a ceiling at or below the target "
                "re-anchors on every new root, which throws away the cached prefix the "
                "hysteresis exists to protect.")
        # The in-channel scan's fetch budget must expire INSIDE the tool timeout. Equal values
        # are rejected too: at equality the outer timeout can fire first, and a scan killed from
        # outside returns no honest coverage block at all — the one failure mode the coverage
        # block exists to prevent.
        if not (0 < self.search_fetch_total_seconds < self.search_tool_timeout_seconds):
            raise ValueError(
                "SEARCH_FETCH_TOTAL_SECONDS must be positive and strictly below "
                f"SEARCH_TOOL_TIMEOUT_SECONDS (got fetch={self.search_fetch_total_seconds}, "
                f"tool={self.search_tool_timeout_seconds}): the scan has to run out of fetch "
                "budget while it can still report what it covered.")
        # `float()` happily accepts 'inf' and 'nan', and both are worse here than a typo that
        # fails to parse: a non-finite value is ADDED into the tool's registered timeout, so it
        # silently removes the deadline from a call that posts a picture — the one place a
        # missing deadline cannot be taken back.
        if not (math.isfinite(self.image_import_upload_margin_s)
                and self.image_import_upload_margin_s > 0):
            raise ValueError(
                "IMAGE_IMPORT_UPLOAD_MARGIN_S must be a positive, finite number of seconds "
                f"(got {self.image_import_upload_margin_s}): it is the upload's share of the "
                "import tool's registered timeout, and without it a slow Slack upload surfaces "
                "to the model as the import having failed while the picture still lands.")

    def is_long_context(self, tokens: int) -> bool:
        """True when an input of `tokens` crosses OpenAI's long-context billing tier
        (>272K input → 2x input / 1.5x output on 5.5, the 5.6 family and GPT-6)."""
        return tokens > self.LONG_CONTEXT_BILLING_THRESHOLD

    def get_model_token_limit(self, model: str) -> int:
        """Get the effective input token limit for a specific model

        This returns the maximum number of input tokens we should send.
        GPT-6, the GPT-5.6 family (sol/terra/luna) and GPT-5.5 all share the
        verified 1.05M window: 1.05M total - ~130k reserved = ~920k usable.
        Anything else (unknown/legacy, e.g. gpt-5-mini): the conservative
        400k window with a 50k reserve.

        Args:
            model: Model name (e.g., 'gpt-6.3-astra', 'gpt-6-luna')

        Returns:
            Buffered token limit for safe operation
        """
        if model.startswith(('gpt-6', 'gpt-5.6', 'gpt-5.5')):
            return int(self.gpt54_max_tokens * self.gpt54_token_buffer_percentage)
        # Unknown/legacy models: use the conservative 400k window
        return int(self.gpt5_max_tokens * self.token_buffer_percentage)
    
    def validate(self) -> bool:
        """Validate required configuration.

        The three allowlist checks are what make the channel capability resolver's fallbacks
        safe: `_channel_capability_profile` answers an unusable stored value with the GLOBAL
        default, so an unusable global would turn one bad row into a turn that 400s. Refusing to
        boot is the only place that can be ruled out — by the time a turn is composing a request
        there is nothing left to fall back to.
        """
        if not self.slack_bot_token:
            raise ValueError("SLACK_BOT_TOKEN is required")
        if not self.slack_app_token:
            raise ValueError("SLACK_APP_TOKEN is required")
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required (the legacy name OPENAI_KEY also works)")
        # ONE warning per retired id `__post_init__` substituted, naming every setting that held it.
        settings_by_retired: Dict[str, List[str]] = {}
        for setting, retired in self._retired_model_settings.items():
            settings_by_retired.setdefault(retired, []).append(setting)
        for retired, settings in settings_by_retired.items():
            logging.getLogger("bot.config").warning(
                f"Retired model {retired!r} configured in {', '.join(settings)}; "
                f"using {canonical_model(retired)!r}")
        if self.gpt_model not in SUPPORTED_CHAT_MODELS:
            raise ValueError(
                f"GPT_MODEL {self.gpt_model!r} is not a supported model; "
                f"choose one of {', '.join(SUPPORTED_CHAT_MODELS)}")
        if self.image_model not in SUPPORTED_IMAGE_MODELS:
            raise ValueError(
                f"GPT_IMAGE_MODEL {self.image_model!r} is not a supported image model; "
                f"choose one of {', '.join(SUPPORTED_IMAGE_MODELS)}")
        if self.default_verbosity not in SUPPORTED_VERBOSITIES:
            raise ValueError(
                f"DEFAULT_VERBOSITY {self.default_verbosity!r} is not a supported verbosity; "
                f"choose one of {', '.join(SUPPORTED_VERBOSITIES)}")
        return True
    
    def _default_thread_config(self) -> Dict[str, Any]:
        """System-default thread config (hierarchy level 1)."""
        return {
            # Text generation
            "model": self.gpt_model,
            "temperature": self.default_temperature,
            "max_tokens": self.default_max_tokens,
            "top_p": self.default_top_p,
            "system_prompt": self.default_system_prompt,
            
            # GPT-5 specific
            "reasoning_effort": self.default_reasoning_effort,
            "verbosity": self.default_verbosity,

            # Fast tier. PERSONAL setting, never channel-scoped — a channel is not one person.
            # "standard" means off; the admin gate (OPENAI_SERVICE_TIER) can veto it regardless.
            "service_tier": "standard",


            # Image generation
            "image_model": self.image_model,
            "image_size": self.default_image_size,
            "image_tier": self.default_image_tier,
            "image_quality": self.default_image_quality,
            "image_background": self.default_image_background,
            "image_number": self.default_image_number,
            "image_format": self.default_image_format,
            "image_compression": self.default_image_compression,
            "input_fidelity": self.default_input_fidelity,
            
            # Vision
            "detail_level": self.default_detail_level,
            
            # Streaming
            "enable_streaming": self.enable_streaming,
            "slack_streaming": self.slack_streaming,
            "streaming_update_interval": self.streaming_update_interval,
            "streaming_min_interval": self.streaming_min_interval,
            "streaming_max_interval": self.streaming_max_interval,
            "streaming_buffer_size": self.streaming_buffer_size,
            "streaming_circuit_breaker_threshold": self.streaming_circuit_breaker_threshold,
            "streaming_circuit_breaker_cooldown": self.streaming_circuit_breaker_cooldown,

            # MCP
            "enable_mcp": self.mcp_enabled_default,
        }
        
    @staticmethod
    def _map_user_prefs(user_prefs: Dict[str, Any]) -> Dict[str, Any]:
        """Map database user-preference fields to config keys (hierarchy level 2)."""
        user_config = {}

        # Model and generation settings
        if user_prefs.get('model'):
            user_config['model'] = user_prefs['model']
        if user_prefs.get('reasoning_effort'):
            user_config['reasoning_effort'] = user_prefs['reasoning_effort']
        if user_prefs.get('verbosity'):
            user_config['verbosity'] = user_prefs['verbosity']
        if user_prefs.get('temperature') is not None:
            user_config['temperature'] = user_prefs['temperature']
        if user_prefs.get('top_p') is not None:
            user_config['top_p'] = user_prefs['top_p']
        # NULL means "never chose" and leaves the system default ("standard") standing.
        if user_prefs.get('service_tier'):
            user_config['service_tier'] = user_prefs['service_tier']

        # Feature toggles
        if user_prefs.get('enable_web_search') is not None:
            user_config['enable_web_search'] = bool(user_prefs['enable_web_search'])
        if user_prefs.get('enable_mcp') is not None:
            user_config['enable_mcp'] = bool(user_prefs['enable_mcp'])
        if user_prefs.get('enable_streaming') is not None:
            user_config['enable_streaming'] = bool(user_prefs['enable_streaming'])
            user_config['slack_streaming'] = bool(user_prefs['enable_streaming'])

        # Image settings
        if user_prefs.get('image_model'):
            user_config['image_model'] = user_prefs['image_model']
        if user_prefs.get('image_size'):
            user_config['image_size'] = user_prefs['image_size']
        if user_prefs.get('image_tier'):
            user_config['image_tier'] = user_prefs['image_tier']
        if user_prefs.get('image_quality'):
            user_config['image_quality'] = user_prefs['image_quality']
        if user_prefs.get('image_background'):
            user_config['image_background'] = user_prefs['image_background']
        if user_prefs.get('input_fidelity'):
            user_config['input_fidelity'] = user_prefs['input_fidelity']
        if user_prefs.get('vision_detail'):
            user_config['detail_level'] = user_prefs['vision_detail']

        # Custom instructions
        if user_prefs.get('custom_instructions'):
            user_config['custom_instructions'] = user_prefs['custom_instructions']

        return user_config

    # Channel-shared override keys: the only channel_settings columns that join the
    # generation-config hierarchy (level 2.5). Everything else in channel_settings is
    # participation/UX config consumed elsewhere.
    _CHANNEL_OVERRIDE_KEYS = ("model", "reasoning_effort", "verbosity")

    def _map_channel_settings(self, channel_settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract the shared generation overrides from a channel_settings row
        (NULL columns = inherit → omitted)."""
        if not channel_settings:
            return {}
        return {k: channel_settings[k] for k in self._CHANNEL_OVERRIDE_KEYS
                if channel_settings.get(k)}

    # The `channel_settings` columns the capability profile resolves from. `enable_code_interpreter`
    # is a capability KEY but has no column: nothing sets it per channel, so it stays global.
    _CHANNEL_CAPABILITY_COLUMNS = ("model", "reasoning_effort", "verbosity",
                                   "enable_web_search", "enable_mcp", "image_model")

    def _warn_unusable_channel_setting(self, channel_id: Optional[str], column: str,
                                       stored: Any, used: Any) -> None:
        """ONE warning per (channel, column) per process.

        The resolver runs on every channel turn, so a single bad row would otherwise write the
        same line forever. Bounded by a process-local set — deliberately not a cache of the
        RESOLUTION, only of the fact that it was reported, so a row that gets fixed resolves
        correctly on the very next turn and merely stays quiet about the old value.
        """
        key = (channel_id, column)
        if key in _REPORTED_UNUSABLE_CHANNEL_SETTINGS:
            return
        _REPORTED_UNUSABLE_CHANNEL_SETTINGS.add(key)
        logging.getLogger("bot.config").warning(
            f"channel {channel_id} stored {column} {stored!r} is not supported; using {used!r}")

    def _channel_capability_profile(self, channel_settings: Optional[Dict[str, Any]],
                                    channel_id: Optional[str] = None) -> Dict[str, Any]:
        """The capability values a CHANNEL turn runs on: channel settings, else global defaults.

        `is not None` rather than truthiness, so a channel that explicitly turned something off
        keeps it off — an explicit `0` for web search is a decision, and truthiness would read it
        as "unset" and hand the channel back a capability it switched off.

        A stored value that is not in its allowlist falls back to the GLOBAL default and says so
        once (`_warn_unusable_channel_setting`). Two layers guard the two booleans — the column's
        CHECK constraint makes `2`/`-1` unstorable, and this validation catches the legacy row
        written before that constraint existed, where `bool(2)` would silently mean "enabled".

        The globals are always safe fallback targets: `validate()` refuses to boot on a GPT_MODEL,
        GPT_IMAGE_MODEL or DEFAULT_VERBOSITY outside its allowlist. So a turn never 400s over a
        settings value, however old the row is.
        """
        profile: Dict[str, Any] = {
            "enable_web_search": self.enable_web_search,
            "enable_mcp": self.mcp_enabled_default,
            "image_model": self.image_model,
            "enable_code_interpreter": self.enable_code_interpreter,
            "model": self.gpt_model,
            "reasoning_effort": self.default_reasoning_effort,
            "verbosity": self.default_verbosity,
        }
        if not channel_settings:
            return profile

        # The columns this profile consults, read once, through the declared tuple rather than by
        # reaching into the row ad hoc — so `_CHANNEL_CAPABILITY_COLUMNS` is the statement of what
        # a channel can override, not documentation sitting next to code that ignores it. A column
        # dropped from the tuple stops being consulted everywhere at once.
        stored_row = {column: channel_settings.get(column)
                      for column in self._CHANNEL_CAPABILITY_COLUMNS}

        def _stored(column: str) -> Any:
            value = stored_row[column]
            return _UNSET_SETTING if value is None else value

        def _resolve(column: str, allowed, fallback: Any) -> Any:
            stored = _stored(column)
            if stored is _UNSET_SETTING:
                return fallback
            if stored in allowed:
                return stored
            self._warn_unusable_channel_setting(channel_id, column, stored, fallback)
            return fallback

        # The MODEL first: the legal effort ladder depends on it (GPT56_EFFORTS carries `max`,
        # GPT55_EFFORTS does not), so an effort can only be judged once the model is known.
        # Resolved through the shared `effective_channel_model` rather than a private copy of the
        # rule — the settings modal renders its ladder from the same call, and the two disagreeing
        # is how the modal came to offer an effort the resolver would refuse.
        stored_model = _stored("model")
        model = effective_channel_model(
            None if stored_model is _UNSET_SETTING else stored_model, self.gpt_model)
        # Against the CANONICAL stored id: a recognized retired model resolving to its successor
        # is not an unusable setting, and must not spend the (channel, "model") warning slot.
        if stored_model is not _UNSET_SETTING and model != canonical_model(stored_model):
            self._warn_unusable_channel_setting(channel_id, "model", stored_model, model)
        profile["model"] = model
        profile["verbosity"] = _resolve("verbosity", SUPPORTED_VERBOSITIES,
                                        self.default_verbosity)
        profile["image_model"] = _resolve("image_model", SUPPORTED_IMAGE_MODELS,
                                          self.image_model)

        # The two booleans are tri-state INTEGERs. `in (0, 1)` rather than `bool()`: a legacy `-1`
        # would otherwise turn web search ON for a channel that never asked for it.
        for column, default in (("enable_web_search", self.enable_web_search),
                                ("enable_mcp", self.mcp_enabled_default)):
            stored = _stored(column)
            if stored is _UNSET_SETTING:
                profile[column] = default
            elif stored in (0, 1):
                profile[column] = bool(stored)
            else:
                self._warn_unusable_channel_setting(channel_id, column, stored, default)
                profile[column] = default

        # THE EFFORT RULE. `clamp_effort` answers an unrecognised effort with the literal
        # "medium", which is not necessarily what the operator configured — so the fallback is the
        # global default CLAMPED AGAINST THE RESOLVED MODEL, never a literal.
        # `none` and `minimal` are the exception to the refusal rule, per spec 2.2: they are
        # legacy stored values rather than rungs anyone chose off this model's ladder, and
        # OpenAI's migration guidance translates them to `low`. Every other off-ladder value
        # still falls back to the clamped global default, which is respec 6.2 unchanged.
        ladder = effort_ladder(model)
        effort = _stored("reasoning_effort")
        if effort is not _UNSET_SETTING and effort in ladder:
            profile["reasoning_effort"] = effort
        elif effort is not _UNSET_SETTING and effort in MIGRATED_EFFORTS:
            profile["reasoning_effort"] = clamp_effort(model, effort)
        else:
            fallback = clamp_effort(model, self.default_reasoning_effort)
            if effort is not _UNSET_SETTING:
                self._warn_unusable_channel_setting(channel_id, "reasoning_effort", effort,
                                                    fallback)
            profile["reasoning_effort"] = fallback
        return profile

    def _compose_thread_config(self, user_prefs: Optional[Dict[str, Any]],
                               overrides: Optional[Dict[str, Any]],
                               channel_settings: Optional[Dict[str, Any]] = None,
                               channel_turn: bool = False,
                               channel_id: Optional[str] = None) -> Dict[str, Any]:
        """Compose the config hierarchy:
        defaults <- user prefs <- channel shared settings <- thread overrides.

        Channel settings beat personal prefs (a channel behaves the same for
        everyone in it); an explicit thread override still wins. The composed
        reasoning_effort is clamped against the composed model so a cross-layer
        mix (e.g. channel model gpt-6.3-astra + user effort none) can never 400.

        On a channel turn (spec §3b) the capability keys leave the hierarchy entirely: they are
        stripped from the requester's prefs AND from the thread overrides, then resolved from
        the channel. Two people asking the same channel the same question must get the same
        machine — otherwise the shared stream's answers depend on who spoke last. Cosmetic
        image prefs (size/quality/background/…) stay user-scoped.

        `channel_id` is carried only so an unusable stored value can be reported against the
        channel it came from — a warning that named the column but not the room would leave an
        operator with nothing to go fix."""
        config = self._default_thread_config()
        if user_prefs:
            mapped = self._map_user_prefs(user_prefs)
            if channel_turn:
                mapped = {k: v for k, v in mapped.items() if k not in CHANNEL_CAPABILITY_KEYS}
            config.update(mapped)
        if channel_turn:
            config.update(self._channel_capability_profile(channel_settings, channel_id))
        else:
            config.update(self._map_channel_settings(channel_settings))
        if overrides:
            if channel_turn:
                overrides = {k: v for k, v in overrides.items()
                             if k not in CHANNEL_CAPABILITY_KEYS}
            config.update(overrides)
        # Safety net for a stored pick the DB normalizer has not renamed yet (or a stale write):
        # a retired id runs as its successor, and the effort is clamped against THAT model.
        config["model"] = canonical_model(config.get("model", self.gpt_model))
        config["reasoning_effort"] = clamp_effort(config["model"],
                                                  config.get("reasoning_effort"))
        return config

    def get_thread_config(self, overrides: Optional[Dict[str, Any]] = None, user_id: Optional[str] = None,
                          db = None, channel_id: Optional[str] = None,
                          channel_turn: bool = False) -> Dict[str, Any]:
        """Get configuration for a specific thread with settings hierarchy:
        1. System defaults (from .env)
        2. User preferences (from database)
        3. Channel shared settings (model/effort/verbosity — anyone in the channel can set them)
        4. Thread overrides (passed as parameter)

        `channel_turn=True` swaps the capability keys onto the channel profile (§3b). The
        default is the DM/legacy path, unchanged.
        """
        user_prefs = None
        channel_settings = None
        if user_id and db:
            try:
                user_prefs = db.get_user_preferences(user_id)
            except Exception as e:
                logging.getLogger("bot.config").warning(f"Error fetching user preferences: {e}")
        if channel_id and db:
            try:
                channel_settings = db.get_channel_settings(channel_id)
            except Exception as e:
                logging.getLogger("bot.config").warning(f"Error fetching channel settings: {e}")
        return self._compose_thread_config(user_prefs, overrides, channel_settings,
                                           channel_turn, channel_id)

    async def get_thread_config_async(self, overrides: Optional[Dict[str, Any]] = None,
                                      user_id: Optional[str] = None, db = None,
                                      channel_id: Optional[str] = None,
                                      channel_turn: bool = False) -> Dict[str, Any]:
        """Async get_thread_config — awaits the aiosqlite reads instead of
        blocking the event loop with sync sqlite on every message."""
        user_prefs = None
        channel_settings = None
        if user_id and db:
            try:
                user_prefs = await db.get_user_preferences_async(user_id)
            except Exception as e:
                logging.getLogger("bot.config").warning(f"Error fetching user preferences: {e}")
        if channel_id and db:
            try:
                channel_settings = await db.get_channel_settings_async(channel_id)
            except Exception as e:
                logging.getLogger("bot.config").warning(f"Error fetching channel settings: {e}")
        return self._compose_thread_config(user_prefs, overrides, channel_settings,
                                           channel_turn, channel_id)


# Global config instance
config = BotConfig()