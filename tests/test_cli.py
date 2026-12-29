"""Tests for Phase 8 — Typer CLI (help/models/doctor/login/env)."""

import json
import pathlib

import pytest
from typer.testing import CliRunner

import arena_bridge.cli as cli
from arena_bridge.arena.session import ArenaSession, save_session
from arena_bridge.cli import _load_config, app_typer

runner = CliRunner()
DEFAULT_UUID = "11111111-2222-3333-4444-555555555555"
REGISTRY_UUID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def write_config(tmp_path: pathlib.Path, extra_toml: str = "") -> pathlib.Path:
    p = tmp_path / "config.toml"
    p.write_text(extra_toml)
    return p


class TestHelp:
    def test_help_lists_all_commands(self):
        result = runner.invoke(app_typer, ["--help"])
        assert result.exit_code == 0
        for command in ("start", "login", "models", "doctor"):
            assert command in result.output


class TestModelsCommand:
    def test_lists_registry_and_default(self, tmp_path: pathlib.Path):
        registry = tmp_path / "models.json"
        registry.write_text(json.dumps({
            "models": [
                {"id": REGISTRY_UUID, "name": "Claude Sonnet", "modality": "chat"},
            ]
        }))
        cfg = write_config(
            tmp_path,
            "[arena]\n"
            f'default_model_id = "{DEFAULT_UUID}"\n'
            f'models_path = "{registry}"\n',
        )
        result = runner.invoke(app_typer, ["models", "--config", str(cfg)])
        assert result.exit_code == 0, result.output
        assert "Claude Sonnet" in result.output
        assert REGISTRY_UUID in result.output
        assert DEFAULT_UUID in result.output
        assert "(default)" in result.output

    def test_no_models_exits_1(self, tmp_path: pathlib.Path):
        cfg = write_config(
            tmp_path, f'[arena]\nmodels_path = "{tmp_path}/missing.json"\n'
        )
        result = runner.invoke(app_typer, ["models", "--config", str(cfg)])
        assert result.exit_code == 1
        assert "No Arena models configured" in result.output


class TestDoctorCommand:
    def test_doctor_healthy_exit_0(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        save_session(ArenaSession(auth_chunk_0="a", auth_chunk_1="b"), session_file)
        cfg = write_config(
            tmp_path,
            "[arena]\n"
            f'default_model_id = "{DEFAULT_UUID}"\n'
            f'session_path = "{session_file}"\n',
        )
        result = runner.invoke(app_typer, ["doctor", "--config", str(cfg)])
        assert result.exit_code == 0, result.output
        assert "arena session" in result.output
        assert "arena models" in result.output

    def test_doctor_broken_exit_1(self, tmp_path: pathlib.Path):
        cfg = write_config(
            tmp_path,
            "[arena]\n"
            f'session_path = "{tmp_path}/missing-session.json"\n'
            f'models_path = "{tmp_path}/missing-models.json"\n',
        )
        result = runner.invoke(app_typer, ["doctor", "--config", str(cfg)])
        assert result.exit_code == 1
        assert "arena session" in result.output


class FakeLoginClient:
    def __init__(self, session):
        self.session = session
        self.headless_used = None

    async def login(self, *, headless=False):
        self.headless_used = headless
        return self.session

    async def close(self):
        pass


class TestLoginCommand:
    def test_login_success(self, tmp_path: pathlib.Path, monkeypatch):
        fake = FakeLoginClient(ArenaSession(auth_chunk_0="x", auth_chunk_1="y"))
        monkeypatch.setattr(cli, "_build_client", lambda cfg: fake)
        cfg = write_config(tmp_path)
        result = runner.invoke(app_typer, ["login", "--config", str(cfg)])
        assert result.exit_code == 0, result.output
        assert "Login successful" in result.output
        assert fake.headless_used is False

    def test_login_headless_flag(self, tmp_path: pathlib.Path, monkeypatch):
        fake = FakeLoginClient(ArenaSession(auth_chunk_0="x"))
        monkeypatch.setattr(cli, "_build_client", lambda cfg: fake)
        cfg = write_config(tmp_path)
        result = runner.invoke(
            app_typer, ["login", "--headless", "--config", str(cfg)]
        )
        assert result.exit_code == 0, result.output
        assert fake.headless_used is True

    def test_login_failure_exit_1(self, tmp_path: pathlib.Path, monkeypatch):
        fake = FakeLoginClient(ArenaSession())
        monkeypatch.setattr(cli, "_build_client", lambda cfg: fake)
        cfg = write_config(tmp_path)
        result = runner.invoke(app_typer, ["login", "--config", str(cfg)])
        assert result.exit_code == 1
        assert "Login failed" in result.output


class TestEnvOverrides:
    def test_api_key_and_mode_env_win(self, tmp_path: pathlib.Path, monkeypatch):
        cfg_path = write_config(
            tmp_path, '[server]\napi_key = "from-file"\n[arena]\nmode = "echo"\n'
        )
        monkeypatch.setenv("ARENA_BRIDGE_API_KEY", "from-env")
        monkeypatch.setenv("ARENA_BRIDGE_MODE", "live")
        cfg = _load_config(str(cfg_path))
        assert cfg.api_key == "from-env"
        assert cfg.gateway_mode == "live"
