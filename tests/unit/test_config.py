"""
Unit tests for config.py module
"""
import os
import pytest
from unittest.mock import patch
from config import BotConfig


class TestBotConfig:
    """Test BotConfig class"""
    
    def test_default_initialization(self, mock_env):
        """Test config initialization with default values"""
        config = BotConfig()
        
        # Check Slack credentials
        assert config.slack_bot_token == 'xoxb-test-token'
        assert config.slack_app_token == 'xapp-test-token'
        
        
        # Check OpenAI credentials
        assert config.openai_api_key == 'sk-test-key'
        
        # Check model configuration
        assert config.gpt_model == 'gpt-6.2-sol'
        assert config.default_reasoning_effort == 'medium'
        assert config.default_verbosity == 'medium'
    
    def test_temperature_float_conversion(self, mock_env):
        """Test that temperature is properly converted to float"""
        config = BotConfig()
        assert isinstance(config.default_temperature, float)
        assert config.default_temperature == 0.7
    
    def test_max_tokens_int_conversion(self, mock_env):
        """Test that max_tokens is properly converted to int"""
        config = BotConfig()
        assert isinstance(config.default_max_tokens, int)
        assert config.default_max_tokens == 4096
    
    def test_boolean_conversion(self, mock_env):
        """Test boolean environment variable conversion"""
        config = BotConfig()
        assert config.enable_web_search is True
        assert config.enable_streaming is True
    
    def test_progress_checklist_default_enabled(self, mock_env):
        """ENABLE_PROGRESS_CHECKLIST defaults to True"""
        config = BotConfig()
        assert config.enable_progress_checklist is True

    @patch.dict(os.environ, {"ENABLE_PROGRESS_CHECKLIST": "false"})
    def test_progress_checklist_disabled(self, mock_env):
        """ENABLE_PROGRESS_CHECKLIST=false disables the checklist"""
        config = BotConfig()
        assert config.enable_progress_checklist is False

    def test_progress_checklist_prefer_message_default_enabled(self, mock_env):
        """PROGRESS_CHECKLIST_PREFER_MESSAGE defaults to False — where Slack's native
        assistant status exists it is the ONLY progress surface (a forced checklist
        message triple-displays the same text: message + in-thread status + composer)."""
        config = BotConfig()
        assert config.progress_checklist_prefer_message is False

    @patch.dict(os.environ, {"PROGRESS_CHECKLIST_PREFER_MESSAGE": "false"})
    def test_progress_checklist_prefer_message_disabled(self, mock_env):
        """PROGRESS_CHECKLIST_PREFER_MESSAGE=false reverts to status-only degradation"""
        config = BotConfig()
        assert config.progress_checklist_prefer_message is False

    def test_api_timeout_image_default(self, mock_env):
        """API_TIMEOUT_IMAGE defaults to 300 and exceeds the general read timeout"""
        config = BotConfig()
        assert config.api_timeout_image == 300.0
        assert config.api_timeout_image > config.api_timeout_read

    def test_thread_tail_defaults(self, mock_env):
        """F17: thread-tail default raised 6 → 15 (50 / 30 unchanged, now actor_tail_*)."""
        config = BotConfig()
        assert config.participation_thread_tail == 15
        assert config.actor_tail_threads_max == 50
        assert config.actor_tail_channels_max == 30

    @patch.dict(os.environ, {"PARTICIPATION_THREAD_TAIL": "9"})
    def test_thread_tail_env_override(self, mock_env):
        """PARTICIPATION_THREAD_TAIL honors env overrides."""
        config = BotConfig()
        assert config.participation_thread_tail == 9

    @patch.dict(os.environ, {"PARTICIPATION_THREAD_TAIL": "0"})
    def test_thread_tail_disabled(self, mock_env):
        """PARTICIPATION_THREAD_TAIL=0 disables the tail recording + signal."""
        config = BotConfig()
        assert config.participation_thread_tail == 0

    def test_index_drain_timeout_default(self, mock_env, monkeypatch):
        """INDEX_DRAIN_TIMEOUT_SECONDS defaults to 10.0."""
        monkeypatch.delenv("INDEX_DRAIN_TIMEOUT_SECONDS", raising=False)
        config = BotConfig()
        assert isinstance(config.index_drain_timeout_seconds, float)
        assert config.index_drain_timeout_seconds == 10.0

    @patch.dict(os.environ, {"INDEX_DRAIN_TIMEOUT_SECONDS": "3.5"})
    def test_index_drain_timeout_env_override(self, mock_env):
        """INDEX_DRAIN_TIMEOUT_SECONDS honors env overrides."""
        config = BotConfig()
        assert config.index_drain_timeout_seconds == 3.5

    def test_reaction_max_per_message_default(self, mock_env):
        """F6 per-message reaction cap defaults to 4."""
        config = BotConfig()
        assert config.reaction_max_per_message == 4

    def test_f14_cap_overhaul_defaults(self, mock_env, monkeypatch):
        """F14 defaults: 5 / 20 / 80 / 300 / 90 (the hourly cap knob is gone entirely; the
        channel-pulse truncation knobs are gone too — the pulse module was retired).

        mock_env only SETS its own keys — it never clears the developer's real .env, so
        these CODE defaults have to be read with the backing vars removed or a tuned local
        .env fails a test that is about the fallbacks."""
        for key in ("MAX_CONCURRENT_IMAGE_GENERATIONS",
                    "TOOL_PROVENANCE_MAX_ENTRIES", "TOOL_PROVENANCE_GIST_CHARS",
                    "TOOL_PROVENANCE_LINE_BUDGET", "TOOL_USAGE_RETENTION_DAYS"):
            monkeypatch.delenv(key, raising=False)
        config = BotConfig()
        assert config.max_concurrent_image_generations == 5
        assert config.tool_provenance_max_entries == 20
        assert config.tool_provenance_gist_chars == 80
        assert config.tool_provenance_line_budget == 300
        assert config.tool_usage_retention_days == 90

    def test_hourly_cap_config_removed(self, mock_env):
        """F17: MAX_UNPROMPTED_REPLIES_PER_HOUR is retired — no config attribute."""
        config = BotConfig()
        assert not hasattr(config, "max_unprompted_replies_per_hour")

    @patch.dict(os.environ, {
        "TOOL_PROVENANCE_MAX_ENTRIES": "7", "TOOL_PROVENANCE_GIST_CHARS": "40",
        "TOOL_PROVENANCE_LINE_BUDGET": "150", "TOOL_USAGE_RETENTION_DAYS": "30",
    })
    def test_f14_env_overrides_respected(self, mock_env):
        """F14 caps are env-backed and honor overrides."""
        config = BotConfig()
        assert config.tool_provenance_max_entries == 7
        assert config.tool_provenance_gist_chars == 40
        assert config.tool_provenance_line_budget == 150
        assert config.tool_usage_retention_days == 30

    def test_no_reply_tool_default_enabled(self, mock_env):
        """ENABLE_NO_REPLY_TOOL defaults to True"""
        config = BotConfig()
        assert config.enable_no_reply_tool is True

    @patch.dict(os.environ, {"ENABLE_NO_REPLY_TOOL": "false"})
    def test_no_reply_tool_disabled(self, mock_env):
        """ENABLE_NO_REPLY_TOOL=false hides the tool"""
        config = BotConfig()
        assert config.enable_no_reply_tool is False

    def test_wake_envelope_default_enabled(self, mock_env):
        """ENABLE_WAKE_ENVELOPE defaults to True"""
        config = BotConfig()
        assert config.enable_wake_envelope is True

    @patch.dict(os.environ, {"ENABLE_WAKE_ENVELOPE": "false"})
    def test_wake_envelope_disabled(self, mock_env):
        """ENABLE_WAKE_ENVELOPE=false disables the wake envelope"""
        config = BotConfig()
        assert config.enable_wake_envelope is False

    def test_validate_success(self, mock_env):
        """Test successful validation with all required fields"""
        config = BotConfig()
        assert config.validate() is True
    
    def test_validate_missing_slack_bot_token(self, monkeypatch):
        """Test validation fails when SLACK_BOT_TOKEN is missing"""
        monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
        config = BotConfig()
        
        with pytest.raises(ValueError, match="SLACK_BOT_TOKEN is required"):
            config.validate()
    
    def test_validate_missing_slack_app_token(self, mock_env, monkeypatch):
        """Test validation fails when SLACK_APP_TOKEN is missing"""
        monkeypatch.delenv("SLACK_APP_TOKEN", raising=False)
        config = BotConfig()
        
        with pytest.raises(ValueError, match="SLACK_APP_TOKEN is required"):
            config.validate()
    
    def test_validate_missing_openai_key(self, mock_env, monkeypatch):
        """Test validation fails when neither OPENAI_API_KEY nor legacy OPENAI_KEY is set"""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_KEY", raising=False)
        config = BotConfig()

        with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
            config.validate()

    def test_standard_key_name_wins_over_legacy(self, mock_env, monkeypatch):
        """OPENAI_API_KEY (standard) is preferred; OPENAI_KEY still works alone."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-standard")
        monkeypatch.setenv("OPENAI_KEY", "sk-legacy")
        assert BotConfig().openai_api_key == "sk-standard"
        monkeypatch.delenv("OPENAI_API_KEY")
        assert BotConfig().openai_api_key == "sk-legacy"

    def test_boot_rejects_an_invalid_global_default(self, mock_env, monkeypatch):
        """T104 (respec §6.2). GPT_MODEL, GPT_IMAGE_MODEL and DEFAULT_VERBOSITY must each be a
        value the application actually supports.

        This is what makes the channel capability resolver's fallbacks safe: it answers an
        unusable STORED value with the GLOBAL default, so an unusable global would turn one bad
        channel row into a request the API refuses. Refusing to boot is the only place that can
        be ruled out.
        """
        good = {"GPT_MODEL": "gpt-5.6-sol", "GPT_IMAGE_MODEL": "gpt-image-2",
                "DEFAULT_VERBOSITY": "medium"}
        for var, value in good.items():
            monkeypatch.setenv(var, value)
        assert BotConfig().validate() is True

        for var, bad in (("GPT_MODEL", "gpt-4o"),
                         ("GPT_IMAGE_MODEL", "dall-e-3"),
                         ("DEFAULT_VERBOSITY", "verbose")):
            monkeypatch.setenv(var, bad)
            with pytest.raises(ValueError, match=var):
                BotConfig().validate()
            monkeypatch.setenv(var, good[var])

    def test_get_thread_config_default(self, mock_env):
        """Test get_thread_config returns default configuration"""
        config = BotConfig()
        thread_config = config.get_thread_config()
        
        assert thread_config["model"] == 'gpt-6.2-sol'
        assert thread_config["temperature"] == 0.7
        assert thread_config["max_tokens"] == 4096
        assert thread_config["reasoning_effort"] == 'medium'
        assert thread_config["verbosity"] == 'medium'
        assert thread_config["enable_streaming"] is True
        assert thread_config["image_size"] == "auto"
        assert thread_config["image_tier"] == "large"
        assert thread_config["image_quality"] == "auto"
        assert thread_config["image_background"] == "auto"
    
    def test_get_thread_config_with_overrides(self, mock_env):
        """Test get_thread_config with overrides"""
        config = BotConfig()
        overrides = {
            "model": "gpt-5-nano",
            "temperature": 0.3,
            "max_tokens": 2048,
            "custom_param": "custom_value"
        }
        
        thread_config = config.get_thread_config(overrides)
        
        assert thread_config["model"] == "gpt-5-nano"
        assert thread_config["temperature"] == 0.3
        assert thread_config["max_tokens"] == 2048
        assert thread_config["custom_param"] == "custom_value"
        # Check that non-overridden values remain default
        assert thread_config["reasoning_effort"] == 'medium'
        assert thread_config["verbosity"] == 'medium'
    
    def test_utility_parameters(self, mock_env):
        """Test utility-specific parameters"""
        config = BotConfig()
        assert config.utility_reasoning_effort == 'low'
        assert config.utility_verbosity == '1'
    
    def test_analysis_parameters(self, mock_env):
        """Test analysis-specific parameters"""
        config = BotConfig()
        assert config.analysis_reasoning_effort == 'high'
        assert config.analysis_verbosity == '3'
    
    def test_streaming_configuration(self, mock_env):
        """Test streaming-related configuration"""
        config = BotConfig()
        assert config.enable_streaming is True
        assert config.slack_streaming is True
        assert config.streaming_update_interval == 2.0
        assert config.streaming_buffer_size == 500
        assert config.streaming_circuit_breaker_threshold == 5
    
    def test_image_generation_parameters(self, mock_env):
        """Test image generation parameters"""
        config = BotConfig()
        # `auto` size means the SHAPE is chosen per request and rendered at the tier below.
        assert config.default_image_size == "auto"
        assert config.default_image_tier == "large"
        assert config.default_image_quality == "auto"  # mock_env pins it; the shipped fallback is below
        assert config.default_image_background == "auto"  # auto, transparent, opaque
        assert config.default_image_number == 1
        assert config.default_image_format == "png"

    def test_image_size_and_tier_ship_auto_at_large(self, mock_env, monkeypatch):
        """The shipped fallbacks, with nothing in the environment: the shape is chosen per
        request (`auto`) and rendered at `large`, on Sunburst."""
        monkeypatch.delenv("DEFAULT_IMAGE_SIZE", raising=False)
        monkeypatch.delenv("DEFAULT_IMAGE_TIER", raising=False)
        monkeypatch.delenv("GPT_IMAGE_MODEL", raising=False)
        config = BotConfig()
        assert config.default_image_size == "auto"
        assert config.default_image_tier == "large"
        assert config.image_model == "gpt-image-2.5-sunburst"

    def test_user_prefs_bridge_carries_the_image_tier(self, mock_env):
        """A saved tier has to reach thread_config, or the modal's Size select would set a
        value nothing ever reads."""
        config = BotConfig()
        bridged = config._map_user_prefs({"image_tier": "max"})
        assert bridged["image_tier"] == "max"

    def test_image_quality_ships_high_when_unset(self, mock_env, monkeypatch):
        """The shipped fallback is `high` (owner ruling 2026-09-09); the env var only overrides it."""
        monkeypatch.delenv("DEFAULT_IMAGE_QUALITY", raising=False)
        assert BotConfig().default_image_quality == "high"
    
    def test_emoji_configuration(self, mock_env):
        """Test emoji settings"""
        config = BotConfig()
        # Just verify these properties exist and have values
        assert config.thinking_emoji
        assert config.circle_loader_emoji
        assert config.web_search_emoji
        assert config.loading_ellipse_emoji
    
    @patch.dict(os.environ, {"DEFAULT_TEMPERATURE": "not_a_number"})
    def test_invalid_float_conversion(self):
        """Test handling of invalid float values"""
        with pytest.raises(ValueError):
            BotConfig()
    
    @patch.dict(os.environ, {"DEFAULT_MAX_TOKENS": "not_a_number"})
    def test_invalid_int_conversion(self):
        """Test handling of invalid int values"""
        with pytest.raises(ValueError):
            BotConfig()
    
    @pytest.mark.critical
    def test_config_contract_interface(self, mock_env):
        """Contract test: Ensure BotConfig provides expected interface for other components"""
        config = BotConfig()
        
        # Verify all required attributes exist for OpenAIClient
        assert hasattr(config, 'openai_api_key')
        assert hasattr(config, 'gpt_model')
        assert hasattr(config, 'default_temperature')
        assert hasattr(config, 'default_max_tokens')
        assert hasattr(config, 'api_timeout_read')
        assert hasattr(config, 'api_timeout_streaming_chunk')
        
        # Verify all required attributes exist for SlackClient
        assert hasattr(config, 'slack_bot_token')
        assert hasattr(config, 'slack_app_token')
        
        # Verify all required attributes exist for ThreadStateManager
        assert hasattr(config, 'default_reasoning_effort')
        assert hasattr(config, 'default_verbosity')
        
        # Verify get_thread_config method signature hasn't changed
        assert callable(config.get_thread_config)
        # Test it accepts optional overrides
        result = config.get_thread_config()
        assert isinstance(result, dict)
        result_with_overrides = config.get_thread_config({"test": "value"})
        assert isinstance(result_with_overrides, dict)
    
    def test_timeout_configuration(self, mock_env):
        """Test timeout configuration values are properly loaded"""
        config = BotConfig()
        
        # Check timeout values are floats and reasonable
        assert isinstance(config.api_timeout_read, float)
        assert isinstance(config.api_timeout_streaming_chunk, float)
        
        assert config.api_timeout_read == 180.0
        assert config.api_timeout_streaming_chunk == 30.0
        
        # Ensure read timeout is greater than streaming chunk timeout
        assert config.api_timeout_read > config.api_timeout_streaming_chunk
    
    def test_config_persistence_state(self, mock_env):
        """State test: Verify config values remain consistent across multiple instantiations"""
        config1 = BotConfig()
        initial_model = config1.gpt_model
        initial_temp = config1.default_temperature
        
        # Create new instance
        config2 = BotConfig()
        
        # Values should be identical (loaded from same env)
        assert config2.gpt_model == initial_model
        assert config2.default_temperature == initial_temp
        
        # Overrides should not affect base config
        overridden = config1.get_thread_config({"model": "different-model"})
        assert overridden["model"] == "different-model"
        assert config1.gpt_model == initial_model  # Original unchanged
    
    @pytest.mark.smoke
    def test_smoke_basic_config_load(self, mock_env):
        """Smoke test: Verify config can be instantiated and validated"""
        try:
            config = BotConfig()
            assert config.validate() is True
            assert config.openai_api_key is not None
            assert config.slack_bot_token is not None
        except Exception as e:
            pytest.fail(f"Basic config loading failed: {e}")
    
    def test_get_thread_config_with_user_preferences(self, mock_env):
        """Test get_thread_config with user preferences from database"""
        from unittest.mock import Mock
        
        config = BotConfig()
        mock_db = Mock()
        
        # Mock user preferences from database (legacy stored model — the
        # compose-time clamp coerces the effort against whatever model wins)
        mock_db.get_user_preferences.return_value = {
            'model': 'gpt-5-nano',
            'reasoning_effort': 'high',
            'verbosity': 'high',
            'temperature': 0.5,
            'top_p': 0.9,
            'enable_web_search': 0,  # False in DB
            'enable_streaming': 1,   # True in DB
            'image_size': '512x512',
            'input_fidelity': 'low',
            'vision_detail': 'low'
        }
        
        thread_config = config.get_thread_config(
            overrides={},
            db=mock_db,
            user_id='U123'
        )
        
        # Verify user preferences are applied ('high' is valid on every family,
        # so it survives the compose-time clamp)
        assert thread_config["model"] == 'gpt-5-nano'
        assert thread_config["reasoning_effort"] == 'high'
        assert thread_config["verbosity"] == 'high'
        assert thread_config["temperature"] == 0.5
        assert thread_config["top_p"] == 0.9
        assert thread_config["enable_web_search"] is False
        assert thread_config["enable_streaming"] is True
        assert thread_config["slack_streaming"] is True
        assert thread_config["image_size"] == '512x512'
        assert thread_config["input_fidelity"] == 'low'
        assert thread_config["detail_level"] == 'low'
        
        # Verify database was queried with correct user ID
        mock_db.get_user_preferences.assert_called_once_with('U123')
    
    def test_get_thread_config_with_user_preferences_error(self, mock_env):
        """Test get_thread_config handles database errors gracefully"""
        from unittest.mock import Mock
        
        config = BotConfig()
        mock_db = Mock()
        
        # Mock database error
        mock_db.get_user_preferences.side_effect = Exception("Database error")
        
        # Should not raise, but use defaults
        thread_config = config.get_thread_config(
            overrides={},
            db=mock_db,
            user_id='U123'
        )
        
        # Verify defaults are used
        assert thread_config["model"] == 'gpt-6.2-sol'
        assert thread_config["reasoning_effort"] == 'medium'
        assert thread_config["verbosity"] == 'medium'
        
    def test_get_thread_config_priority_order(self, mock_env):
        """Test that override priority is: thread > user > system"""
        from unittest.mock import Mock
        
        config = BotConfig()
        mock_db = Mock()
        
        # Mock user preferences
        mock_db.get_user_preferences.return_value = {
            'model': 'gpt-5-nano',
            'temperature': 0.5
        }
        
        # Thread overrides should take precedence
        thread_config = config.get_thread_config(
            overrides={'model': 'gpt-5-mini', 'temperature': 0.3},
            db=mock_db,
            user_id='U123'
        )
        
        assert thread_config["model"] == 'gpt-5-mini'  # Thread override wins
        assert thread_config["temperature"] == 0.3  # Thread override wins
        assert thread_config["reasoning_effort"] == 'medium'  # System default

    def test_diagnostic_config_values(self, mock_env):
        """Diagnostic test: Log all config values for debugging"""
        config = BotConfig()

        # Capture important values for debugging
        diagnostic_info = {
            "model": config.gpt_model,
            "temperature": config.default_temperature,
            "max_tokens": config.default_max_tokens,
            "reasoning_effort": config.default_reasoning_effort,
            "verbosity": config.default_verbosity,
            "timeouts": {
                "read": config.api_timeout_read,
                "streaming_chunk": config.api_timeout_streaming_chunk
            },
            "features": {
                "web_search": config.enable_web_search,
                "streaming": config.enable_streaming
            }
        }

        # This would help diagnose config issues
        print(f"\nDiagnostic Config Info: {diagnostic_info}")

        # Verify critical values are present
        assert diagnostic_info["model"] is not None
        assert diagnostic_info["temperature"] > 0
        assert diagnostic_info["max_tokens"] > 0

    def test_get_model_token_limit_gpt55(self, mock_env):
        """gpt-5.5 uses the 1.05M window with its dedicated buffer percentage"""
        config = BotConfig()

        limit = config.get_model_token_limit("gpt-5.5")
        expected = int(config.gpt54_max_tokens * config.gpt54_token_buffer_percentage)
        assert limit == expected

    def test_get_model_token_limit_gpt5_mini(self, mock_env):
        """gpt-5-mini (utility) uses the 400k window with the standard buffer"""
        config = BotConfig()

        limit = config.get_model_token_limit("gpt-5-mini")
        expected = int(config.gpt5_max_tokens * config.token_buffer_percentage)
        assert limit == expected

    def test_get_model_token_limit_unknown_model(self, mock_env):
        """Unknown models fall back to the conservative 400k window"""
        config = BotConfig()

        expected = int(config.gpt5_max_tokens * config.token_buffer_percentage)

        # Test unknown model
        limit = config.get_model_token_limit("unknown-model")
        assert limit == expected

        # Test empty model name
        limit = config.get_model_token_limit("")
        assert limit == expected

    def test_get_thread_config_with_custom_instructions(self, mock_env):
        """Test get_thread_config handles custom instructions from user preferences"""
        from unittest.mock import Mock

        config = BotConfig()
        mock_db = Mock()

        # Mock user preferences with custom instructions
        mock_db.get_user_preferences.return_value = {
            'model': 'gpt-5-mini',
            'custom_instructions': 'Always be helpful and concise'
        }

        thread_config = config.get_thread_config(
            overrides={},
            db=mock_db,
            user_id='U123'
        )

        # Verify custom instructions are included
        assert thread_config["custom_instructions"] == 'Always be helpful and concise'
        assert thread_config["model"] == 'gpt-5-mini'

    def test_get_thread_config_without_custom_instructions(self, mock_env):
        """Test get_thread_config when user has no custom instructions"""
        from unittest.mock import Mock

        config = BotConfig()
        mock_db = Mock()

        # Mock user preferences without custom instructions
        mock_db.get_user_preferences.return_value = {
            'model': 'gpt-5-mini',
            'temperature': 0.5
        }

        thread_config = config.get_thread_config(
            overrides={},
            db=mock_db,
            user_id='U123'
        )

        # Verify custom instructions are not included if not set
        assert "custom_instructions" not in thread_config
        assert thread_config["model"] == 'gpt-5-mini'
        assert thread_config["temperature"] == 0.5

class TestDocExtractionWorkers:
    """DOC_EXTRACTION_WORKERS sizes the shared extraction thread pool (user-exposed:
    OCR can hold a worker 1-2 min, and queue wait counts against READ_DOCUMENT_TIMEOUT)."""

    def test_default_is_five(self):
        config = BotConfig()
        assert config.doc_extraction_workers == 5

    @patch.dict(os.environ, {"DOC_EXTRACTION_WORKERS": "8"})
    def test_env_override(self):
        config = BotConfig()
        assert config.doc_extraction_workers == 8

    @patch.dict(os.environ, {"DOC_EXTRACTION_WORKERS": "0"})
    def test_floor_of_one(self):
        config = BotConfig()
        assert config.doc_extraction_workers == 1


# ============================================ the shallow window's two values (§2d, §4.1)

class TestChannelWindowConfig:
    """The window REJECTS a bad value rather than clamping it.

    `max(1, int(...))` would silently turn an owner's `0` into `1` and call it validated — the
    bot would then run a policy nobody chose, and the misconfiguration would surface as odd
    context sizing months later rather than as a refusal to start.
    """

    def test_the_defaults_are_the_pinned_ones(self):
        """THE ONE TEST ALLOWED TO NAME THESE NUMBERS. Nothing else may assume 50/100 or that
        the ratio between them is 2:1 — the owner intends to raise the ceiling."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CHANNEL_WINDOW_TARGET", None)
            os.environ.pop("CHANNEL_WINDOW_CEILING", None)
            config = BotConfig()
        assert config.channel_window_target == 50
        assert config.channel_window_ceiling == 100

    @pytest.mark.parametrize("target,ceiling", [
        ("0", "100"),      # zero roots is not a window
        ("-1", "100"),     # negative
        ("50", "50"),      # equal: re-anchors on every new root
        ("100", "50"),     # inverted
        ("-5", "-1"),      # both negative, still ordered
    ])
    def test_an_out_of_range_pair_raises_and_names_both_values(self, target, ceiling):
        with patch.dict(os.environ, {"CHANNEL_WINDOW_TARGET": target,
                                     "CHANNEL_WINDOW_CEILING": ceiling}):
            with pytest.raises(ValueError) as excinfo:
                BotConfig()
        message = str(excinfo.value)
        assert target in message and ceiling in message, (
            "the refusal must name BOTH values — an operator reading it needs to know which one "
            f"to change, got: {message}")
        assert "CHANNEL_WINDOW_TARGET" in message and "CHANNEL_WINDOW_CEILING" in message

    @pytest.mark.parametrize("target,ceiling", [("1", "2"), ("50", "100"), ("200", "400")])
    def test_a_valid_pair_loads(self, target, ceiling):
        with patch.dict(os.environ, {"CHANNEL_WINDOW_TARGET": target,
                                     "CHANNEL_WINDOW_CEILING": ceiling}):
            config = BotConfig()
        assert (config.channel_window_target, config.channel_window_ceiling) == (
            int(target), int(ceiling))

    @pytest.mark.parametrize("bad", ["abc", "", "1.5", "fifty"])
    def test_a_non_integer_raises_out_of_int(self, bad):
        """int() is the loud failure we want, and it fires at CONSTRUCTION — before any channel
        turn can render a window sized by a value nobody could parse."""
        with patch.dict(os.environ, {"CHANNEL_WINDOW_TARGET": bad}):
            with pytest.raises(ValueError):
                BotConfig()

    def test_the_values_are_not_clamped(self):
        """The mutation this test exists to catch: restoring `max(1, int(...))` makes the zero
        case load as 1 instead of raising, and the refusal above becomes unreachable."""
        with patch.dict(os.environ, {"CHANNEL_WINDOW_TARGET": "0",
                                     "CHANNEL_WINDOW_CEILING": "100"}):
            with pytest.raises(ValueError):
                BotConfig()


# ================================================================ W2 — fast service tier

class TestServiceTier:
    """`standard` is our name for "send nothing".

    The API's own default is the literal `"default"` and it does not accept `"standard"`, so an
    unusable value must never become a request parameter — it degrades to the tier we do not
    send, loudly enough to find in the log.
    """

    def test_default_is_standard(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_SERVICE_TIER", None)
            config = BotConfig()
        assert config.openai_service_tier == "standard"

    def test_fast_is_accepted(self):
        with patch.dict(os.environ, {"OPENAI_SERVICE_TIER": "fast"}):
            config = BotConfig()
        assert config.openai_service_tier == "fast"

    @pytest.mark.parametrize("raw", ["FAST", "Fast", " fast", "fast ", "  fast  ", "fast\n"])
    def test_a_near_miss_spelling_of_fast_does_NOT_buy_the_fast_tier(self, raw):
        """The one leniency we must not have. Trimming or case-folding here would switch on
        double-cost billing off a value nobody spelled correctly, and the operator who typed it
        would see the bill rather than the warning. Only the exact literal `fast` counts."""
        with patch.dict(os.environ, {"OPENAI_SERVICE_TIER": raw}):
            config = BotConfig()
        assert config.openai_service_tier == "standard"

    @pytest.mark.parametrize("raw", ["Standard", "STANDARD", " standard "])
    def test_a_near_miss_spelling_of_standard_also_falls_back(self, raw):
        """Same rule from the harmless side — the value is unrecognized, so it is reported."""
        with patch.dict(os.environ, {"OPENAI_SERVICE_TIER": raw}):
            config = BotConfig()
        assert config.openai_service_tier == "standard"

    @pytest.mark.parametrize("bad", ["priority", "default", "", "flex", "true", "FAST",
                                     "  fast  ", "Standard"])
    def test_an_unusable_value_falls_back_to_standard_with_a_warning(self, bad, caplog):
        with patch.dict(os.environ, {"OPENAI_SERVICE_TIER": bad}):
            with caplog.at_level("WARNING", logger="bot.config"):
                config = BotConfig()
        assert config.openai_service_tier == "standard"
        messages = [r.getMessage() for r in caplog.records]
        assert any("OPENAI_SERVICE_TIER" in m for m in messages), (
            f"an unusable tier must warn, got records: {messages}")

    def test_a_good_value_warns_about_nothing(self, caplog):
        with patch.dict(os.environ, {"OPENAI_SERVICE_TIER": "fast"}):
            with caplog.at_level("WARNING", logger="bot.config"):
                BotConfig()
        assert not [r for r in caplog.records if "OPENAI_SERVICE_TIER" in r.getMessage()]


# ============================================ import_web_image's knobs

class TestImageImportConfig:
    """Limits approved by the owner (10 MB / 500 / 80 / +30s). The byte cap is deliberately
    LARGER than LINK_FETCH_MAX_BYTES: a page's text fits in 2 MB and a radar loop does not."""

    def test_defaults(self):
        config = BotConfig()
        assert config.enable_image_import_tool is True
        assert config.image_import_max_bytes == 10 * 1024 * 1024
        assert config.image_import_caption_max_chars == 500
        assert config.image_import_filename_max_chars == 80
        assert config.image_import_upload_margin_s == 30.0

    @patch.dict(os.environ, {
        "ENABLE_IMAGE_IMPORT_TOOL": "false",
        "IMAGE_IMPORT_MAX_BYTES": "1024",
        "IMAGE_IMPORT_CAPTION_MAX_CHARS": "40",
        "IMAGE_IMPORT_FILENAME_MAX_CHARS": "12",
        "IMAGE_IMPORT_UPLOAD_MARGIN_S": "5.5",
    })
    def test_env_overrides(self):
        config = BotConfig()
        assert config.enable_image_import_tool is False
        assert config.image_import_max_bytes == 1024
        assert config.image_import_caption_max_chars == 40
        assert config.image_import_filename_max_chars == 12
        assert config.image_import_upload_margin_s == 5.5

    @pytest.mark.parametrize("var,bad", [
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "0"),
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "-30"),
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "inf"),
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "nan"),
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "-inf"),
    ])
    def test_an_unusable_value_refuses_to_boot_and_names_itself(self, var, bad):
        """`float()` accepts 'inf' and 'nan', so parsing is not validation. The margin is ADDED
        into the import tool's registered timeout — a non-finite one silently removes the
        deadline from the one call that posts a picture, and there is no taking that back."""
        with patch.dict(os.environ, {var: bad}):
            with pytest.raises(ValueError) as excinfo:
                BotConfig()
        message = str(excinfo.value)
        assert var in message, f"the refusal must name the variable to change, got: {message}"
        assert bad in message, f"the refusal must quote the value it rejected, got: {message}"

    @pytest.mark.parametrize("var,good", [
        ("IMAGE_IMPORT_UPLOAD_MARGIN_S", "0.5"),
    ])
    def test_a_small_but_usable_value_still_loads(self, var, good):
        """The check rejects unusable, not unusual — a short deadline is an owner's choice."""
        with patch.dict(os.environ, {var: good}):
            BotConfig()


# ============================================================== GPT-6 Astra registry + ladders

class TestGpt6Astra:
    """Astra's ladder is the odd one out: it is the only family with NO `none`.

    `UTILITY_REASONING_EFFORT` defaults to `none`, and every `none` already sitting in
    user_preferences / channel_settings / threads.config_json will meet Astra, so the clamp is
    the thing standing between a stored legacy value and a 400 on every turn.
    """

    def test_astra_is_the_first_supported_model(self):
        from config import SUPPORTED_CHAT_MODELS
        assert SUPPORTED_CHAT_MODELS[0] == "gpt-6.3-astra"

    @pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"])
    def test_the_ladder_has_no_none(self, model):
        from config import effort_ladder
        ladder = effort_ladder(model)
        assert ladder == ["low", "medium", "high", "xhigh", "max"]
        assert "none" not in ladder and "minimal" not in ladder

    @pytest.mark.parametrize("stored, expected", [
        # OpenAI's own migration guidance: "if you use none or minimal, start with low".
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),            # unlike 5.5, Astra has `max`
        ("wildly-wrong", "medium"),
        (None, "medium"),
    ])
    def test_clamp_effort_on_astra(self, stored, expected):
        from config import clamp_effort
        assert clamp_effort("gpt-6.3-astra", stored) == expected
        assert clamp_effort("gpt-6.2-sol", stored) == expected   # probed 2026-11-17: same ladder

    @pytest.mark.parametrize("model, effort, expected", [
        # GPT-6 rejects temperature and top_p at every effort — `temperature=1.0` is tolerated,
        # but the API's own error text calls the parameter unsupported, and relying on a
        # tolerated value is how the next release breaks us.
        ("gpt-6.3-astra", "none", False),
        ("gpt-6.3-astra", "low", False),
        ("gpt-6.3-astra", "max", False),
        ("gpt-6.2-sol", "none", False),
        ("gpt-6.2-sol", "low", False),
        # Luna, 5.5 and 5.6 accept both, but only on a non-reasoning turn.
        ("gpt-6-luna", "none", True),
        ("gpt-6-luna", "low", False),
        ("gpt-6.1-terra", "none", True),      # probed 2026-10-28: Luna's rule
        ("gpt-6.1-terra", "low", False),
        ("gpt-5.6-sol", "none", True),
        ("gpt-5.6-sol", "medium", False),
        ("gpt-5.5", "none", True),
        ("gpt-5.5", "high", False),
        ("gpt-5-mini", "none", False),
    ])
    def test_supports_sampling_truth_table(self, model, effort, expected):
        from config import supports_sampling
        assert supports_sampling(model, effort) is expected

    @pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-terra"])
    def test_luna_carries_the_full_ladder(self, model):
        from config import GPT56_EFFORTS, clamp_effort, effort_ladder
        assert effort_ladder(model) == GPT56_EFFORTS
        assert clamp_effort(model, "none") == "none"
        assert clamp_effort(model, "minimal") == "none"
        assert clamp_effort(model, "max") == "max"

    def test_the_knowledge_cutoff_is_registered(self):
        from config import MODEL_KNOWLEDGE_CUTOFFS
        assert MODEL_KNOWLEDGE_CUTOFFS["gpt-6.3-astra"] == "May 18, 2026"
        assert MODEL_KNOWLEDGE_CUTOFFS["gpt-6.2-astra"] == "May 18, 2026"
        assert MODEL_KNOWLEDGE_CUTOFFS["gpt-6.2-sol"] == "June 1, 2026"
        assert MODEL_KNOWLEDGE_CUTOFFS["gpt-6.1-terra"] == "June 1, 2026"

    def test_get_model_token_limit_takes_the_1_05m_branch(self, mock_env):
        config = BotConfig()
        assert config.get_model_token_limit("gpt-6.3-astra") == int(
            config.gpt54_max_tokens * config.gpt54_token_buffer_percentage)
        # …which is NOT the conservative 400k window an unknown model would get.
        assert config.get_model_token_limit("gpt-6.3-astra") != config.get_model_token_limit(
            "unknown-model")



class TestRetiredModelIds:
    """A retired id in .env runs as its successor from construction on (every BotConfig, not only
    the validated singleton), with ONE startup warning from `validate()`. conftest pins
    GPT_MODEL=gpt-5.6-sol, so each case overrides it explicitly."""

    @staticmethod
    def _retired_warnings(caplog):
        return [r.getMessage() for r in caplog.records if "Retired model" in r.getMessage()]

    @pytest.mark.parametrize("retired", ["gpt-6-astra"])
    def test_a_retired_gpt_model_maps_before_validate_and_warns_once(
            self, mock_env, monkeypatch, caplog, retired):
        monkeypatch.setenv("GPT_MODEL", retired)
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            assert config.gpt_model == "gpt-6.3-astra"
            assert self._retired_warnings(caplog) == []   # construction stays quiet
            assert config.validate() is True
        warnings = self._retired_warnings(caplog)
        assert len(warnings) == 1
        assert retired in warnings[0] and "gpt-6.3-astra" in warnings[0]

    def test_a_canonical_gpt_model_is_untouched_and_silent(self, mock_env, monkeypatch, caplog):
        monkeypatch.setenv("GPT_MODEL", "gpt-6.3-astra")
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            config.validate()
        assert config.gpt_model == "gpt-6.3-astra"
        assert self._retired_warnings(caplog) == []

    def test_an_unknown_gpt_model_still_refuses_to_boot(self, mock_env, monkeypatch):
        monkeypatch.setenv("GPT_MODEL", "gpt-4o")
        config = BotConfig()
        assert config.gpt_model == "gpt-4o"
        with pytest.raises(ValueError, match="GPT_MODEL"):
            config.validate()

    def test_web_search_model_maps_and_empty_stays_empty(self, mock_env, monkeypatch, caplog):
        monkeypatch.setenv("WEB_SEARCH_MODEL", "gpt-6-astra")
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            assert config.web_search_model == "gpt-6.3-astra"
            config.validate()
        warnings = self._retired_warnings(caplog)
        assert len(warnings) == 1 and "WEB_SEARCH_MODEL" in warnings[0]
        monkeypatch.setenv("WEB_SEARCH_MODEL", "")
        assert BotConfig().web_search_model == ""

    def test_utility_model_maps_and_luna_is_untouched(self, mock_env, monkeypatch, caplog):
        monkeypatch.setenv("UTILITY_MODEL", "gpt-6-astra")
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            assert config.utility_model == "gpt-6.3-astra"
            config.validate()
        warnings = self._retired_warnings(caplog)
        assert len(warnings) == 1 and "UTILITY_MODEL" in warnings[0]
        monkeypatch.setenv("UTILITY_MODEL", "gpt-6-luna")
        assert BotConfig().utility_model == "gpt-6-luna"

    def test_two_settings_sharing_one_retired_id_warn_once_naming_both(
            self, mock_env, monkeypatch, caplog):
        monkeypatch.setenv("GPT_MODEL", "gpt-6-astra")
        monkeypatch.setenv("UTILITY_MODEL", "gpt-6-astra")
        monkeypatch.setenv("WEB_SEARCH_MODEL", "")
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            assert (config.gpt_model, config.utility_model) == ("gpt-6.3-astra", "gpt-6.3-astra")
            config.validate()
        warnings = self._retired_warnings(caplog)
        assert len(warnings) == 1
        assert "GPT_MODEL" in warnings[0] and "UTILITY_MODEL" in warnings[0]
        assert "gpt-6-astra" in warnings[0] and "gpt-6.3-astra" in warnings[0]

    def test_different_retired_ids_warn_separately(self, mock_env, monkeypatch, caplog):
        monkeypatch.setenv("GPT_MODEL", "gpt-6-astra")
        monkeypatch.setenv("UTILITY_MODEL", "gpt-6-luna")
        monkeypatch.setenv("WEB_SEARCH_MODEL", "gpt-6.1-sol")
        with caplog.at_level("WARNING", logger="bot.config"):
            config = BotConfig()
            assert (config.gpt_model, config.web_search_model) == ("gpt-6.3-astra", "gpt-6.2-sol")
            config.validate()
        warnings = sorted(self._retired_warnings(caplog))
        assert len(warnings) == 2
        gpt = next(w for w in warnings if "GPT_MODEL" in w)
        search = next(w for w in warnings if "WEB_SEARCH_MODEL" in w)
        assert "gpt-6-astra" in gpt and "gpt-6.3-astra" in gpt
        assert "gpt-6.1-sol" in search and "gpt-6.2-sol" in search

    def test_every_successor_is_supported_and_never_itself_retired(self):
        from config import RETIRED_MODEL_SUCCESSORS, SUPPORTED_CHAT_MODELS
        assert set(RETIRED_MODEL_SUCCESSORS) == {
            "gpt-6-sol", "gpt-6.1-sol", "gpt-6-astra",
            "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5"}
        for successor in RETIRED_MODEL_SUCCESSORS.values():
            assert successor in SUPPORTED_CHAT_MODELS
            assert successor not in RETIRED_MODEL_SUCCESSORS

    def test_gpt_6_2_astra_is_selectable_not_retired(self):
        """Owner, 2026-12-12: 6.2 Astra stays in the picker; its users moved to 6.3 once (DB)."""
        from config import RETIRED_MODEL_SUCCESSORS, SUPPORTED_CHAT_MODELS
        assert "gpt-6.2-astra" in SUPPORTED_CHAT_MODELS
        assert "gpt-6.2-astra" not in RETIRED_MODEL_SUCCESSORS

    @pytest.mark.parametrize("retired, successor", [
        ("gpt-5.6-sol", "gpt-6.2-sol"),
        ("gpt-5.6-terra", "gpt-6.1-terra"),
        ("gpt-5.6-luna", "gpt-6-luna"),
        ("gpt-5.5", "gpt-6.3-astra"),
    ])
    def test_every_gpt5_model_maps_to_its_same_tier_gpt6_model(
            self, mock_env, monkeypatch, retired, successor):
        """Owner, 2026-12-12: all GPT-5 models retired; none stays selectable."""
        from config import SUPPORTED_CHAT_MODELS, canonical_model
        assert retired not in SUPPORTED_CHAT_MODELS
        assert canonical_model(retired) == successor
        monkeypatch.setenv("GPT_MODEL", retired)
        config = BotConfig()
        assert config.gpt_model == successor
        config.validate()


class TestFastTierPreference:
    """`service_tier` is a PERSONAL setting that rides the config hierarchy like any other."""

    def test_fast_tier_eligible_models(self):
        from config import FAST_SERVICE_TIER_MODELS
        assert FAST_SERVICE_TIER_MODELS == frozenset(
            {"gpt-6.1-terra", "gpt-6-luna", "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"})
        assert "gpt-5.6-luna" not in FAST_SERVICE_TIER_MODELS
        assert "gpt-5.5" not in FAST_SERVICE_TIER_MODELS

    def test_the_system_default_is_off(self, mock_env):
        config = BotConfig()
        assert config._default_thread_config()["service_tier"] == "standard"

    def test_a_saved_preference_is_mapped_through(self, mock_env):
        config = BotConfig()
        assert config._map_user_prefs({"service_tier": "fast"})["service_tier"] == "fast"
        assert config._map_user_prefs({"service_tier": "standard"})["service_tier"] == "standard"

    def test_a_null_preference_leaves_the_system_default_standing(self, mock_env):
        # NULL is every pre-existing row: "never chose", not "chose standard".
        config = BotConfig()
        assert "service_tier" not in config._map_user_prefs({"service_tier": None})
        assert "service_tier" not in config._map_user_prefs({})


class TestChannelEffortAcrossFamilies:
    """A stored channel effort off the resolved model's ladder is translated, not discarded.

    Spec 2.2: `none` and `minimal` become `low` on GPT-6. Both are exactly what a channel
    configured under a 5.x model carries, so answering them with the workspace default would
    quietly move the channel to a machine it never chose. Only a token no family has ever
    accepted is corruption, and only corruption earns the fallback.
    """

    @pytest.mark.parametrize("model, stored, expected", [
        ("gpt-6.3-astra", "none", "low"),      # no `none` on this ladder -> migration guidance
        ("gpt-6.3-astra", "minimal", "low"),   # legacy token, same landing
        ("gpt-6.3-astra", "high", "high"),     # on the ladder: untouched
        ("gpt-6.3-astra", "max", "max"),       # Astra has `max`, unlike 5.5
        ("gpt-6-luna", "minimal", "none"),     # Luna translates `minimal` its own way
        ("gpt-5.5", "max", "max"),             # retired 5.5 resolves to Astra, which has `max`
    ])
    def test_a_known_effort_is_clamped_against_the_resolved_model(
            self, mock_env, model, stored, expected):
        from config import BotConfig
        config = BotConfig()
        profile = config._channel_capability_profile(
            {"model": model, "reasoning_effort": stored}, "C_TEST")
        assert profile["reasoning_effort"] == expected

    @pytest.mark.parametrize("model, stored", [
        ("gpt-6.3-astra", "turbo"),  # no family has ever accepted it: corruption
    ])
    def test_an_off_ladder_value_still_falls_back_to_the_clamped_default(
            self, mock_env, model, stored):
        """The exception is `none`/`minimal` and nothing else.

        (The gpt-5.5 `max` row left with GPT-5, 2026-12-12: every selectable model has `max`.)
        """
        from config import BotConfig, clamp_effort
        config = BotConfig()
        profile = config._channel_capability_profile(
            {"model": model, "reasoning_effort": stored}, "C_TEST")
        assert profile["reasoning_effort"] == clamp_effort(
            model, config.default_reasoning_effort)


# ============================================================== sandbox memory size

class TestContainerMemoryLimit:
    """The API's default is the smallest size it offers, 1g, where the Python kernel dies around
    768 MB — and a dead kernel leaves the container "running" while every later exec fails
    generically, so the symptom never names the cause (probed 2026-09-14; the largest real
    workload measured peaked at 5.6 GB)."""

    def test_default_is_16g(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CODE_INTERPRETER_MEMORY_LIMIT", None)
            assert BotConfig().code_interpreter_memory_limit == "16g"

    @patch.dict(os.environ, {"CODE_INTERPRETER_MEMORY_LIMIT": " 4G "})
    def test_a_legal_size_is_honoured(self):
        assert BotConfig().code_interpreter_memory_limit == "4g"

    @patch.dict(os.environ, {"CODE_INTERPRETER_MEMORY_LIMIT": "8g"})
    def test_a_size_the_api_would_reject_falls_back(self):
        """`8g` is not one of the four the API accepts, so sending it would 400 every create —
        every container, for the life of the deployment."""
        assert BotConfig().code_interpreter_memory_limit == "16g"
