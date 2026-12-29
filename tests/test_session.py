"""Tests for Phase 2 — session persistence and cookie handling."""

from __future__ import annotations

import json
import pathlib
import tempfile

import pytest

from arena_bridge.arena.session import (
    ArenaSession,
    load_session,
    save_session,
)


# ── ArenaSession unit tests ─────────────────────────────────────────


class TestArenaSession:
    def test_empty_session_is_not_valid(self):
        s = ArenaSession()
        assert not s.is_valid
        assert s.cookie_header == ""

    def test_auth_token_setter_splits_evenly(self):
        s = ArenaSession()
        s.auth_token = "abcdefgh"
        assert s.auth_chunk_0 == "abcd"
        assert s.auth_chunk_1 == "efgh"
        assert s.auth_token == "abcdefgh"

    def test_cookie_header_format(self):
        s = ArenaSession(
            auth_chunk_0="chunk0val",
            auth_chunk_1="chunk1val",
            cf_clearance="cfval",
        )
        header = s.cookie_header
        assert "arena-auth-prod-v1.0=chunk0val" in header
        assert "arena-auth-prod-v1.1=chunk1val" in header
        assert "cf_clearance=cfval" in header

    def test_from_cookie_dict(self):
        cookies = {
            "arena-auth-prod-v1.0": "abc",
            "arena-auth-prod-v1.1": "def",
            "cf_clearance": "cf123",
            "other_cookie": "xyz",
        }
        s = ArenaSession.from_cookie_dict(cookies)
        assert s.auth_chunk_0 == "abc"
        assert s.auth_chunk_1 == "def"
        assert s.cf_clearance == "cf123"
        assert s.extra_cookies["other_cookie"] == "xyz"
        assert s.is_valid

    def test_from_cookie_header(self):
        header = "arena-auth-prod-v1.0=abc; arena-auth-prod-v1.1=def; cf_clearance=cf"
        s = ArenaSession.from_cookie_header(header)
        assert s.auth_chunk_0 == "abc"
        assert s.auth_chunk_1 == "def"
        assert s.cf_clearance == "cf"

    def test_serialization_roundtrip(self):
        s = ArenaSession(
            auth_chunk_0="c0",
            auth_chunk_1="c1",
            cf_clearance="cf",
            deployment_id="dpl-123",
            extra_cookies={"foo": "bar"},
        )
        d = s.to_dict()
        s2 = ArenaSession.from_dict(d)
        assert s2.auth_chunk_0 == "c0"
        assert s2.auth_chunk_1 == "c1"
        assert s2.cf_clearance == "cf"
        assert s2.deployment_id == "dpl-123"

    def test_from_dict_ignores_unknown_fields(self):
        d = {
            "auth_chunk_0": "c0",
            "auth_chunk_1": "c1",
            "unknown_future_field": "ignored",
        }
        s = ArenaSession.from_dict(d)
        assert s.auth_chunk_0 == "c0"

    def test_is_valid_with_only_chunk0(self):
        s = ArenaSession(auth_chunk_0="something")
        assert s.is_valid

    def test_extra_cookies_in_header(self):
        s = ArenaSession(
            auth_chunk_0="c0",
            extra_cookies={"__cfduid": "abc"},
        )
        assert "__cfduid=abc" in s.cookie_header


# ── File I/O tests ──────────────────────────────────────────────────


class TestSessionPersistence:
    def test_save_and_load(self, tmp_path: pathlib.Path):
        p = tmp_path / "session.json"
        s = ArenaSession(
            auth_chunk_0="chunk0",
            auth_chunk_1="chunk1",
            cf_clearance="cf",
            deployment_id="dpl-42",
        )
        save_session(s, p)
        assert p.exists()

        loaded = load_session(p)
        assert loaded.auth_chunk_0 == "chunk0"
        assert loaded.auth_chunk_1 == "chunk1"
        assert loaded.cf_clearance == "cf"
        assert loaded.deployment_id == "dpl-42"

    def test_load_missing_returns_empty(self, tmp_path: pathlib.Path):
        p = tmp_path / "nonexistent.json"
        s = load_session(p)
        assert not s.is_valid
        assert s.auth_chunk_0 == ""

    def test_load_corrupted_returns_empty(self, tmp_path: pathlib.Path):
        p = tmp_path / "bad.json"
        p.write_text("{invalid json")
        s = load_session(p)
        assert not s.is_valid

    def test_save_creates_parent_dirs(self, tmp_path: pathlib.Path):
        p = tmp_path / "deep" / "nested" / "session.json"
        s = ArenaSession(auth_chunk_0="test")
        save_session(s, p)
        assert p.exists()
        loaded = load_session(p)
        assert loaded.auth_chunk_0 == "test"


# ── Phase 7: update_from_cookie_dict (rotation capture) ─────────────


class TestUpdateFromCookieDict:
    def test_reports_change_and_updates(self):
        s = ArenaSession(auth_chunk_0="old0", auth_chunk_1="old1")
        changed = s.update_from_cookie_dict(
            {"arena-auth-prod-v1.0": "new0", "cf_clearance": "cf9"}
        )
        assert changed is True
        assert s.auth_chunk_0 == "new0"
        assert s.auth_chunk_1 == "old1"
        assert s.cf_clearance == "cf9"

    def test_no_change_reported_for_identical_values(self):
        s = ArenaSession(auth_chunk_0="a", auth_chunk_1="b", cf_clearance="c")
        changed = s.update_from_cookie_dict(
            {
                "arena-auth-prod-v1.0": "a",
                "arena-auth-prod-v1.1": "b",
                "cf_clearance": "c",
            }
        )
        assert changed is False

    def test_unknown_cookies_go_to_extras(self):
        s = ArenaSession()
        assert s.update_from_cookie_dict({"other": "v"}) is True
        assert s.extra_cookies["other"] == "v"

    def test_from_cookie_dict_still_works_via_update(self):
        s = ArenaSession.from_cookie_dict(
            {"arena-auth-prod-v1.0": "x", "arena-auth-prod-v1.1": "y"}
        )
        assert s.auth_token == "xy"
