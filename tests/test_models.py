"""Tests for Phase 8 — model registry + resolution."""

import json
import pathlib

from arena_bridge.arena.models import (
    is_uuid_like,
    list_models,
    load_model_infos,
    registry_path_for,
    resolve_model_id,
)
from arena_bridge.config import BridgeConfig

UUID1 = "11111111-2222-3333-4444-555555555555"
UUID2 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class TestIsUuidLike:
    def test_valid(self):
        assert is_uuid_like(UUID1)
        assert is_uuid_like(UUID2.upper())

    def test_invalid(self):
        assert not is_uuid_like("arena/test")
        assert not is_uuid_like("not-a-uuid")
        assert not is_uuid_like("")
        assert not is_uuid_like(None)


class TestLoadModelInfos:
    def test_missing_file(self, tmp_path: pathlib.Path):
        assert load_model_infos(tmp_path / "nope.json") == []

    def test_list_shape(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({
            "models": [
                {"id": UUID1, "name": "Claude Sonnet", "modality": "chat"},
                {"id": UUID2, "name": "Vision One", "modality": "image"},
            ]
        }))
        infos = load_model_infos(p)
        assert [(m.name, m.id, m.modality) for m in infos] == [
            ("Claude Sonnet", UUID1, "chat"),
            ("Vision One", UUID2, "image"),
        ]

    def test_mapping_shape(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({"claude-sonnet": UUID1, "gpt-5": UUID2}))
        infos = load_model_infos(p)
        assert [(m.name, m.id) for m in infos] == [
            ("claude-sonnet", UUID1),
            ("gpt-5", UUID2),
        ]

    def test_invalid_json_returns_empty(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text("{nope")
        assert load_model_infos(p) == []

    def test_entries_without_id_skipped(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({"models": [{"name": "no-id"}, {"id": UUID1, "name": "ok"}]}))
        infos = load_model_infos(p)
        assert [m.name for m in infos] == ["ok"]


class TestListModels:
    def test_default_inserted_when_configured(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(default_model_id=UUID1, models_path=str(tmp_path / "m.json"))
        infos = list_models(cfg)
        assert len(infos) == 1
        assert infos[0].id == UUID1
        assert infos[0].name == "default"

    def test_default_not_duplicated_when_in_registry(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({"models": [{"id": UUID1, "name": "Main"}]}))
        cfg = BridgeConfig(default_model_id=UUID1, models_path=str(p))
        infos = list_models(cfg)
        assert len(infos) == 1
        assert infos[0].name == "Main"

    def test_no_default_no_registry_empty(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(models_path=str(tmp_path / "m.json"))
        assert list_models(cfg) == []


class TestResolveModelId:
    def test_uuid_passthrough(self):
        assert resolve_model_id(UUID1, BridgeConfig(default_model_id=UUID2)) == UUID1

    def test_alias_exact_and_case_insensitive(self, tmp_path: pathlib.Path):
        p = tmp_path / "models.json"
        p.write_text(json.dumps({"My-Model": UUID2}))
        cfg = BridgeConfig(models_path=str(p))
        assert resolve_model_id("My-Model", cfg) == UUID2
        assert resolve_model_id("my-model", cfg) == UUID2

    def test_falls_back_to_default(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(
            default_model_id=UUID1, models_path=str(tmp_path / "missing.json")
        )
        assert resolve_model_id("arena/whatever", cfg) == UUID1
        assert resolve_model_id("", cfg) == UUID1
        assert resolve_model_id(None, cfg) == UUID1

    def test_none_when_nothing_configured(self, tmp_path: pathlib.Path):
        cfg = BridgeConfig(models_path=str(tmp_path / "missing.json"))
        assert resolve_model_id("arena/test", cfg) is None

    def test_registry_path_expands_tilde(self):
        cfg = BridgeConfig(models_path="~/models.json")
        path = registry_path_for(cfg)
        assert "~" not in str(path)
        assert path.name == "models.json"
