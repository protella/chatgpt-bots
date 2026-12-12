"""Shared per-channel response settings (model / reasoning effort / verbosity).

Anyone in a channel can set them via the channel settings modal; they apply to
everyone there. Hierarchy: env defaults < user prefs < channel shared < thread
overrides, with the composed effort clamped against the composed model.
"""
import sqlite3
from unittest.mock import patch

import pytest

from config import BotConfig, SUPPORTED_CHAT_MODELS
from database import DatabaseManager


@pytest.fixture
def db(tmp_path):
    with patch("os.makedirs"):
        d = DatabaseManager("test")
        d.db_path = str(tmp_path / "test.db")
        if getattr(d, "conn", None):
            d.conn.close()
        d.conn = sqlite3.connect(d.db_path, check_same_thread=False, isolation_level=None)
        d.conn.row_factory = sqlite3.Row
        d.conn.execute("PRAGMA journal_mode=WAL")
        d.init_schema()
        yield d
        if getattr(d, "conn", None):
            d.conn.close()


# ---------------- DB roundtrip ----------------

def test_channel_settings_store_and_clear_shared_overrides(db):
    db.set_channel_settings("C1", model="gpt-5.5", reasoning_effort="high",
                            verbosity="low", updated_by="U1")
    cs = db.get_channel_settings("C1")
    assert (cs["model"], cs["reasoning_effort"], cs["verbosity"]) == ("gpt-5.5", "high", "low")

    # Omitted fields are preserved; explicit None clears to NULL (inherit)
    db.set_channel_settings("C1", model=None)
    cs = db.get_channel_settings("C1")
    assert cs["model"] is None
    assert cs["reasoning_effort"] == "high"  # untouched


def test_channel_settings_shared_fields_default_null(db):
    db.set_channel_settings("C2", participation_level="judicious")
    cs = db.get_channel_settings("C2")
    assert cs["model"] is None and cs["reasoning_effort"] is None and cs["verbosity"] is None


@pytest.mark.asyncio
async def test_channel_settings_async_roundtrip(db):
    await db.set_channel_settings_async("C3", model="gpt-5.6-terra", reasoning_effort="max")
    cs = await db.get_channel_settings_async("C3")
    assert cs["model"] == "gpt-5.6-terra" and cs["reasoning_effort"] == "max"


# ---------------- hierarchy ----------------

@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("GPT_MODEL", "gpt-6.2-sol")
    monkeypatch.setenv("DEFAULT_REASONING_EFFORT", "medium")
    return BotConfig()


def test_channel_settings_beat_user_prefs(cfg):
    user_prefs = {"model": "gpt-6-luna", "reasoning_effort": "low", "verbosity": "low"}
    channel = {"model": "gpt-6.1-terra", "reasoning_effort": "high", "verbosity": None}
    composed = cfg._compose_thread_config(user_prefs, None, channel)
    assert composed["model"] == "gpt-6.1-terra"
    assert composed["reasoning_effort"] == "high"
    assert composed["verbosity"] == "low"  # NULL channel column → user pref survives


def test_thread_overrides_beat_channel_settings(cfg):
    channel = {"model": "gpt-6.1-terra", "reasoning_effort": "high"}
    overrides = {"model": "gpt-6.2-astra"}
    composed = cfg._compose_thread_config(None, overrides, channel)
    assert composed["model"] == "gpt-6.2-astra"


def test_cross_layer_effort_is_clamped_to_model(cfg, monkeypatch):
    # Channel pins gpt-6.3-astra while a user's personal effort is `none` (not on Astra's
    # ladder): the composed config must clamp, never 400. The workspace default is Luna, where
    # `none` is legal, so clamping against the wrong model cannot pass.
    monkeypatch.setattr(cfg, "gpt_model", "gpt-6-luna")
    user_prefs = {"reasoning_effort": "none"}
    channel = {"model": "gpt-6.3-astra"}
    composed = cfg._compose_thread_config(user_prefs, None, channel)
    assert composed["model"] == "gpt-6.3-astra"
    assert composed["reasoning_effort"] == "low"


def test_no_channel_settings_is_a_noop(cfg):
    baseline = cfg._compose_thread_config({"model": "gpt-6-luna"}, None, None)
    assert baseline["model"] == "gpt-6-luna"
    assert cfg._map_channel_settings(None) == {}
    # Participation-only rows contribute nothing to generation config
    assert cfg._map_channel_settings({"participation_level": "active", "model": None}) == {}


def test_get_thread_config_fetches_channel_row(cfg, db):
    db.set_channel_settings("C9", model="gpt-6.1-terra")
    composed = cfg.get_thread_config(user_id=None, db=db, channel_id="C9")
    assert composed["model"] == "gpt-6.1-terra"
    # And a DM/unknown channel falls back to defaults
    composed = cfg.get_thread_config(user_id=None, db=db, channel_id="D_NOPE")
    assert composed["model"] == "gpt-6.2-sol"


# ---------------- modal ----------------

def test_channel_modal_offers_shared_selects_and_personal_button():
    from slack_client.settings_modal import SettingsModal
    modal = SettingsModal.__new__(SettingsModal)  # builder needs no db
    view = modal.build_channel_settings_modal(
        "C1", {"model": "gpt-6.2-astra", "reasoning_effort": "high", "verbosity": None},
        "tag_only",
    )
    by_block = {b.get("block_id"): b for b in view["blocks"] if b.get("block_id")}

    model_el = by_block["channel_model_block"]["element"]
    assert model_el["initial_option"]["value"] == "gpt-6.2-astra"
    assert {o["value"] for o in model_el["options"]} == {"inherit", *SUPPORTED_CHAT_MODELS}

    assert by_block["channel_effort_block"]["element"]["initial_option"]["value"] == "high"
    # NULL verbosity renders as inherit
    assert by_block["channel_verbosity_block"]["element"]["initial_option"]["value"] == "inherit"

    # Personal settings button rides top-right as the header section's accessory
    header = view["blocks"][0]
    assert header["accessory"]["action_id"] == "open_user_settings_push"
    assert "personal_settings_link_block" not in by_block  # bottom button removed

    # gpt-6.2-astra selected → its ladder (no `none`); model select dispatches rebuilds
    effort_opts = {o["value"] for o in by_block["channel_effort_block"]["element"]["options"]}
    assert "none" not in effort_opts and "max" in effort_opts
    assert by_block["channel_model_block"].get("dispatch_action") is True


def test_channel_modal_full_ladder_on_56_and_inherit(monkeypatch):
    """An inheriting channel gets the ladder of the model it will actually run on.

    The workspace default is pinned rather than read from the ambient .env: since the ladder
    started following the EFFECTIVE model, "inherit shows `max`" is only true while that default
    is a 5.6 model, and a test that quietly depended on the developer's config would pass here
    and fail on a workspace running gpt-5.5.
    """
    from config import config
    from slack_client.settings_modal import SettingsModal
    monkeypatch.setattr(config, "gpt_model", "gpt-5.6-sol")
    modal = SettingsModal.__new__(SettingsModal)
    for cs in ({"model": "gpt-5.6-terra"}, {}, {"model": None}):
        view = modal.build_channel_settings_modal("C1", cs, "tag_only")
        by_block = {b.get("block_id"): b for b in view["blocks"] if b.get("block_id")}
        opts = {o["value"] for o in by_block["channel_effort_block"]["element"]["options"]}
        assert "max" in opts, cs

    # …and on a workspace whose default is gpt-5.5, the same inheriting channel is not offered an
    # effort that model cannot run. This is the blocker the modal/resolver split produced.
    monkeypatch.setattr(config, "gpt_model", "gpt-5.5")
    monkeypatch.setattr(config, "default_reasoning_effort", "max")
    view = modal.build_channel_settings_modal("C1", {}, "tag_only")
    by_block = {b.get("block_id"): b for b in view["blocks"] if b.get("block_id")}
    effort = by_block["channel_effort_block"]["element"]
    assert "max" not in {o["value"] for o in effort["options"]}
    # The inherit LABEL is clamped against the same model. Naming the raw global here would tell
    # the operator the channel inherits `max` while the resolver runs `xhigh` — the modal and the
    # resolver disagreeing again, just in prose instead of in the option list.
    assert effort["options"][0]["text"]["text"] == "Use the workspace default (currently: xhigh)"


def test_channel_modal_stored_max_survives_model_swap_as_inherit():
    # A stored effort off the model's ladder (was `max` on gpt-5.5 until GPT-5 retired,
    # 2026-12-12; every selectable model has `max` now) falls back to inherit instead of
    # crashing.
    from slack_client.settings_modal import SettingsModal
    modal = SettingsModal.__new__(SettingsModal)
    view = modal.build_channel_settings_modal(
        "C1", {"model": "gpt-6.3-astra", "reasoning_effort": "turbo"}, "tag_only")
    by_block = {b.get("block_id"): b for b in view["blocks"] if b.get("block_id")}
    assert by_block["channel_effort_block"]["element"]["initial_option"]["value"] == "inherit"
