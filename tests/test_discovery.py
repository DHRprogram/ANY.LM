"""Tests for post-v1 — live model discovery + `models --refresh`."""

import json
import pathlib

import pytest
from typer.testing import CliRunner

import arena_bridge.arena.models as models_mod
import arena_bridge.cli as cli
from arena_bridge.arena.models import (
    ModelDiscoveryError,
    ModelInfo,
    discover_models,
    fetch_live_models,
)
from arena_bridge.arena.session import ArenaSession
from arena_bridge.cli import app_typer

runner = CliRunner()
UUID1 = "11111111-2222-3333-4444-555555555555"
UUID2 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
UUID3 = "12345678-9abc-def0-1234-56789abcdef0"


# ── discover_models: JSON walker layer ──────────────────────────────


class TestDiscoverJsonLayer:
    def test_next_data_script(self):
        html = (
            '<html><script id="__NEXT_DATA__" type="application/json">'
            + json.dumps({"props": {"models": [
                {"id": UUID1, "name": "Claude Sonnet", "modality": "chat"},
                {"id": UUID2, "displayName": "Search Pro",
                 "outputCapabilities": {"text": False, "web": True}},
            ]}})
            + "</script></html>"
        )
        infos = discover_models(html)
        assert [(m.id, m.name, m.modality) for m in infos] == [
            (UUID1, "Claude Sonnet", "chat"),
            (UUID2, "Search Pro", "search"),
        ]

    def test_rsc_escaped_chunk(self):
        inner = json.dumps({"data": [{"id": UUID3, "name": "Vision One",
                                       "outputCapabilities": {"image": True}}]})
        chunk = inner.replace("\\", "\\\\").replace('"', '\\"')
        html = f'<script>self.__next_f.push([1,"{chunk}"])</script>'
        infos = discover_models(html)
        assert len(infos) == 1
        assert infos[0].id == UUID3
        assert infos[0].name == "Vision One"
        assert infos[0].modality == "image"

    def test_deeply_nested_and_deduped(self):
        payload = {"a": [{"b": {"c": [
            {"modelId": UUID1, "title": "First Name"},
            {"modelId": UUID1, "title": "Duplicate Name"},
            {"id": "not-a-uuid", "name": "Bogus"},
            {"id": UUID2},  # no name -> skipped
        ]}}]}
        html = f'<script type="application/json">{json.dumps(payload)}</script>'
        infos = discover_models(html)
        assert [(m.id, m.name) for m in infos] == [(UUID1, "First Name")]

    def test_explicit_modality_wins_over_capabilities(self):
        html = (
            '<script type="application/json">'
            + json.dumps([{"id": UUID1, "name": "X", "modality": "image",
                           "outputCapabilities": {"web": True}}])
            + "</script>"
        )
        assert discover_models(html)[0].modality == "image"


# ── discover_models: regex fallback layer ───────────────────────────


class TestDiscoverRegexLayer:
    def test_pairs_uuid_with_nearby_name(self):
        html = (
            f'<div>{{"modelId": "{UUID1}", "title": "Regex Model", '
            f'"modality": "search"}}</div>'
        )
        infos = discover_models(html)
        assert len(infos) == 1
        assert infos[0].id == UUID1
        assert infos[0].name == "Regex Model"
        assert infos[0].modality == "search"

    def test_no_models_in_page(self):
        assert discover_models("<html><body>nothing here</body></html>") == []


# ── fetch_live_models ───────────────────────────────────────────────


class FakeResp:
    def __init__(self, status_code=200, text=""):
        self.status_code = status_code
        self.text = text


def install_fake_http(monkeypatch, resp):
    instances: list[dict] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.record: dict = {}
            instances.append(self.record)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, headers=None):
            self.record["url"] = url
            self.record["headers"] = headers or {}
            return resp

    monkeypatch.setattr(models_mod.httpx, "AsyncClient", FakeAsyncClient)
    return instances


PAGE = (
    '<script type="application/json">'
    + json.dumps([{"id": UUID1, "name": "Claude Sonnet"}])
    + "</script>"
)


class TestFetchLiveModels:
    @pytest.mark.asyncio
    async def test_success_sends_session_cookie(self, monkeypatch):
        records = install_fake_http(monkeypatch, FakeResp(200, PAGE))
        session = ArenaSession(auth_chunk_0="c0", auth_chunk_1="c1")
        infos = await fetch_live_models(session, "https://arena.ai")
        assert [m.name for m in infos] == ["Claude Sonnet"]
        assert records[0]["url"] == "https://arena.ai/"
        assert "arena-auth-prod-v1.0=c0" in records[0]["headers"]["Cookie"]

    @pytest.mark.asyncio
    async def test_non_200_raises(self, monkeypatch):
        install_fake_http(monkeypatch, FakeResp(403, "blocked"))
        with pytest.raises(ModelDiscoveryError, match="403"):
            await fetch_live_models(None)

    @pytest.mark.asyncio
    async def test_empty_page_raises(self, monkeypatch):
        install_fake_http(monkeypatch, FakeResp(200, "<html></html>"))
        with pytest.raises(ModelDiscoveryError, match="No models found"):
            await fetch_live_models(None)


# ── CLI: models --refresh ───────────────────────────────────────────


class TestModelsRefreshCommand:
    def _config(self, tmp_path: pathlib.Path) -> pathlib.Path:
        cfg = tmp_path / "config.toml"
        registry = tmp_path / "models.json"
        cfg.write_text(f'[arena]\nmodels_path = "{registry}"\n')
        return cfg

    def test_refresh_writes_registry(self, tmp_path: pathlib.Path, monkeypatch):
        discovered = [
            ModelInfo(id=UUID1, name="Claude Sonnet", modality="chat"),
            ModelInfo(id=UUID2, name="Search Pro", modality="search"),
        ]

        async def fake_fetch(session=None, base_url="https://arena.ai", **kw):
            return discovered

        monkeypatch.setattr(cli, "fetch_live_models", fake_fetch)
        cfg = self._config(tmp_path)
        result = runner.invoke(
            app_typer, ["models", "--refresh", "--config", str(cfg)]
        )
        assert result.exit_code == 0, result.output
        assert "Discovered 2" in result.output
        assert "Claude Sonnet" in result.output
        registry = json.loads((tmp_path / "models.json").read_text())
        assert registry["models"][0] == {
            "id": UUID1, "name": "Claude Sonnet", "modality": "chat",
        }

    def test_refresh_failure_exit1_registry_untouched(
        self, tmp_path: pathlib.Path, monkeypatch
    ):
        registry = tmp_path / "models.json"
        registry.write_text('{"sentinel": true}')

        async def fake_fetch(session=None, base_url="https://arena.ai", **kw):
            raise ModelDiscoveryError("cloudflare blocked")

        monkeypatch.setattr(cli, "fetch_live_models", fake_fetch)
        cfg = self._config(tmp_path)
        result = runner.invoke(
            app_typer, ["models", "--refresh", "--config", str(cfg)]
        )
        assert result.exit_code == 1
        assert "cloudflare blocked" in result.output
        assert registry.read_text() == '{"sentinel": true}'
