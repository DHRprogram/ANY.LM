"""Tests for Phase 8 — doctor diagnostics."""

import pathlib

import pytest

from arena_bridge.arena.session import ArenaSession, save_session
from arena_bridge.config import BridgeConfig
from arena_bridge.doctor import doctor_failed, run_doctor

DEFAULT_UUID = "11111111-2222-3333-4444-555555555555"


def by_name(checks):
    return {c.name: c for c in checks}


def write_session(path: pathlib.Path) -> None:
    save_session(ArenaSession(auth_chunk_0="a", auth_chunk_1="b"), path)


class FakeClient:
    def __init__(self, reply="OK", error=None):
        self.reply = reply
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def send_message(self, text: str, model_id: str) -> str:
        self.calls.append((text, model_id))
        if self.error is not None:
            raise self.error
        return self.reply

    async def close(self):
        pass


class TestRunDoctor:
    @pytest.mark.asyncio
    async def test_healthy_setup(self, tmp_path: pathlib.Path):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("")
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            session_path=str(session_file), default_model_id=DEFAULT_UUID
        )
        checks = await run_doctor(cfg, config_path=cfg_file)
        result = by_name(checks)
        assert result["config file"].status == "ok"
        assert result["arena session"].status == "ok"
        assert result["arena models"].status == "ok"
        assert result["gateway mode"].status == "ok"
        assert doctor_failed(checks) is False

    @pytest.mark.asyncio
    async def test_missing_session_fails(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(
            session_path=str(tmp_path / "nope.json"),
            default_model_id=DEFAULT_UUID,
        )
        checks = await run_doctor(cfg, config_path=tmp_path / "config.toml")
        result = by_name(checks)
        assert result["arena session"].status == "fail"
        assert "login" in result["arena session"].detail
        assert doctor_failed(checks) is True

    @pytest.mark.asyncio
    async def test_no_model_fails_in_auto(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            session_path=str(session_file),
            default_model_id="",
            models_path=str(tmp_path / "missing-models.json"),
        )
        checks = await run_doctor(cfg, config_path=tmp_path / "config.toml")
        result = by_name(checks)
        assert result["arena models"].status == "fail"
        assert doctor_failed(checks) is True

    @pytest.mark.asyncio
    async def test_no_model_only_warns_in_echo(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            session_path=str(session_file),
            default_model_id="",
            models_path=str(tmp_path / "missing-models.json"),
            gateway_mode="echo",
        )
        checks = await run_doctor(cfg, config_path=tmp_path / "config.toml")
        assert by_name(checks)["arena models"].status == "warn"

    @pytest.mark.asyncio
    async def test_exposed_host_without_key_fails(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            host="0.0.0.0",
            session_path=str(session_file),
            default_model_id=DEFAULT_UUID,
        )
        checks = await run_doctor(cfg, config_path=tmp_path / "config.toml")
        assert by_name(checks)["api key"].status == "fail"

    @pytest.mark.asyncio
    async def test_invalid_mode_fails(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(gateway_mode="bogus")
        checks = await run_doctor(cfg, config_path=tmp_path / "config.toml")
        assert by_name(checks)["gateway mode"].status == "fail"

    @pytest.mark.asyncio
    async def test_probe_success(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            session_path=str(session_file), default_model_id=DEFAULT_UUID
        )
        fake = FakeClient(reply="OK")
        checks = await run_doctor(
            cfg, config_path=tmp_path / "config.toml", probe=True, arena_client=fake
        )
        result = by_name(checks)
        assert result["live probe"].status == "ok"
        assert fake.calls == [("Reply with OK", DEFAULT_UUID)]

    @pytest.mark.asyncio
    async def test_probe_failure_reported(self, tmp_path: pathlib.Path):
        session_file = tmp_path / "session.json"
        write_session(session_file)
        cfg = BridgeConfig(
            session_path=str(session_file), default_model_id=DEFAULT_UUID
        )
        fake = FakeClient(error=RuntimeError("arena down"))
        checks = await run_doctor(
            cfg, config_path=tmp_path / "config.toml", probe=True, arena_client=fake
        )
        result = by_name(checks)
        assert result["live probe"].status == "fail"
        assert "RuntimeError" in result["live probe"].detail
        assert doctor_failed(checks) is True

    @pytest.mark.asyncio
    async def test_probe_skipped_without_session(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(
            session_path=str(tmp_path / "nope.json"),
            default_model_id=DEFAULT_UUID,
        )
        fake = FakeClient()
        checks = await run_doctor(
            cfg, config_path=tmp_path / "config.toml", probe=True, arena_client=fake
        )
        result = by_name(checks)
        assert result["live probe"].status == "warn"
        assert "skipped" in result["live probe"].detail
        assert fake.calls == []
