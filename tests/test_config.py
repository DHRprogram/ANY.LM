"""Tests for Phase 7 — config: retry policy + log format sections."""

import pathlib

from arena_bridge.config import BridgeConfig


class TestRetryAndLoggingConfig:
    def test_defaults(self):
        cfg = BridgeConfig()
        assert cfg.retry_max_attempts == 3
        assert cfg.retry_base_delay == 1.0
        assert cfg.retry_max_delay == 120.0
        assert cfg.log_format == "text"
        assert cfg.log_level == "info"

    def test_loads_retry_section(self, tmp_path: pathlib.Path):
        p = tmp_path / "config.toml"
        p.write_text(
            "[retry]\n"
            "max_attempts = 5\n"
            "base_delay = 0.25\n"
            "max_delay = 30\n"
        )
        cfg = BridgeConfig.load(p)
        assert cfg.retry_max_attempts == 5
        assert cfg.retry_base_delay == 0.25
        assert cfg.retry_max_delay == 30

    def test_loads_logging_section(self, tmp_path: pathlib.Path):
        p = tmp_path / "config.toml"
        p.write_text('[logging]\nlevel = "debug"\nformat = "json"\n')
        cfg = BridgeConfig.load(p)
        assert cfg.log_level == "debug"
        assert cfg.log_format == "json"

    def test_legacy_top_level_log_level_still_works(self, tmp_path: pathlib.Path):
        p = tmp_path / "config.toml"
        p.write_text('log_level = "warning"\n')
        cfg = BridgeConfig.load(p)
        assert cfg.log_level == "warning"
        assert cfg.log_format == "text"

    def test_logging_section_wins_over_top_level(self, tmp_path: pathlib.Path):
        p = tmp_path / "config.toml"
        p.write_text('log_level = "warning"\n[logging]\nlevel = "debug"\n')
        cfg = BridgeConfig.load(p)
        assert cfg.log_level == "debug"


class TestPhase8Config:
    def test_defaults(self):
        cfg = BridgeConfig()
        assert cfg.gateway_mode == "auto"
        assert cfg.models_path == ""
        assert cfg.api_key == ""

    def test_loads_mode_models_path_and_api_key(self, tmp_path: pathlib.Path):
        p = tmp_path / "config.toml"
        p.write_text(
            '[server]\napi_key = "sekrit"\n'
            '[arena]\nmode = "live"\nmodels_path = "/tmp/m.json"\n'
        )
        cfg = BridgeConfig.load(p)
        assert cfg.api_key == "sekrit"
        assert cfg.gateway_mode == "live"
        assert cfg.models_path == "/tmp/m.json"
