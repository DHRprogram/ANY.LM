"""Tests for Phase 8 — ArenaClient token streaming (send_message_stream)."""

from __future__ import annotations

import pathlib
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from arena_bridge.arena.client import (
    ArenaClient,
    ArenaAuthError,
    ArenaConnectionError,
    ArenaRateLimitError,
)
from arena_bridge.arena.session import ArenaSession, save_session

REQ = httpx.Request("POST", "https://arena.ai/test")


class FakeStreamResponse:
    def __init__(self, status_code=200, lines=(), headers=None):
        self.status_code = status_code
        self._lines = list(lines)
        self.headers = httpx.Headers(headers or [])
        self.cookies = httpx.Cookies()

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self) -> bytes:
        return "\n".join(self._lines).encode()


class BrokenStreamResponse(FakeStreamResponse):
    async def aiter_lines(self):
        yield 'data: a0:{"text":"partial"}'
        raise httpx.ConnectError("reset by peer", request=REQ)


class FakeStreamCtx:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *exc):
        return False


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def stream(self, method, url, *, json=None, headers=None):
        self.calls.append({"method": method, "url": url, "json": json, "headers": headers})
        return FakeStreamCtx(self.responses.pop(0))


def sse_lines(*texts: str) -> list[str]:
    import json as _json

    lines = [f"data: a0:{_json.dumps({'text': t})}" for t in texts]
    lines.append('data: ad:{"stop":"end_turn"}')
    return lines


def make_client(tmp_path: pathlib.Path, **kwargs):
    session_file = tmp_path / "session.json"
    save_session(
        ArenaSession(auth_chunk_0="auth0", auth_chunk_1="auth1", deployment_id="dpl"),
        session_file,
    )
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    kwargs.setdefault("sleep", fake_sleep)
    kwargs.setdefault("retry_base_delay", 0.01)
    client = ArenaClient(session_path=str(session_file), **kwargs)
    return client, delays


def patch_http(client, fake_http):
    return patch.object(client, "_get_http", return_value=fake_http)


# ── streaming happy path ────────────────────────────────────────────


class TestSendMessageStream:
    @pytest.mark.asyncio
    async def test_yields_deltas_in_order(self, tmp_path: pathlib.Path):
        client, _ = make_client(tmp_path)
        fake = FakeHTTP([FakeStreamResponse(200, sse_lines("Hel", "lo", "!"))])
        with patch_http(client, fake):
            chunks = [c async for c in client.send_message_stream("Hi", "model-uuid")]
        assert chunks == ["Hel", "lo", "!"]
        assert len(fake.calls) == 1
        assert "create-evaluation" in fake.calls[0]["url"]
        assert "arena-auth-prod-v1.0=auth0" in fake.calls[0]["headers"]["Cookie"]

    @pytest.mark.asyncio
    async def test_empty_stream_yields_nothing(self, tmp_path: pathlib.Path):
        client, _ = make_client(tmp_path)
        fake = FakeHTTP([FakeStreamResponse(200, [])])
        with patch_http(client, fake):
            chunks = [c async for c in client.send_message_stream("Hi", "m")]
        assert chunks == []

    @pytest.mark.asyncio
    async def test_retryable_status_retried_before_first_delta(self, tmp_path: pathlib.Path):
        client, delays = make_client(tmp_path, max_attempts=3)
        fake = FakeHTTP([
            FakeStreamResponse(503, ["service unavailable"]),
            FakeStreamResponse(200, sse_lines("ok")),
        ])
        with patch_http(client, fake):
            chunks = [c async for c in client.send_message_stream("Hi", "m")]
        assert chunks == ["ok"]
        assert len(fake.calls) == 2
        assert delays == [0.01]

    @pytest.mark.asyncio
    async def test_rate_limit_exhaustion_carries_retry_after(self, tmp_path: pathlib.Path):
        client, delays = make_client(tmp_path, max_attempts=2, retry_max_delay=None)
        resp = lambda: FakeStreamResponse(429, ["slow down"], headers=[("Retry-After", "9")])
        fake = FakeHTTP([resp(), resp(), resp()])
        with patch_http(client, fake):
            with pytest.raises(ArenaRateLimitError) as ei:
                [c async for c in client.send_message_stream("Hi", "m")]
        assert ei.value.retry_after == 9.0
        assert delays == [9.0]
        assert len(fake.calls) == 2

    @pytest.mark.asyncio
    async def test_401_refreshes_once_then_streams(self, tmp_path: pathlib.Path):
        calls = {"n": 0}

        async def refresher():
            calls["n"] += 1
            return ArenaSession(auth_chunk_0="new0", auth_chunk_1="new1")

        client, _ = make_client(tmp_path, session_refresher=refresher)
        fake = FakeHTTP([
            FakeStreamResponse(401, ["User not found"]),
            FakeStreamResponse(200, sse_lines("fresh")),
        ])
        with patch_http(client, fake):
            chunks = [c async for c in client.send_message_stream("Hi", "m")]
        assert chunks == ["fresh"]
        assert calls["n"] == 1
        assert "arena-auth-prod-v1.1=new1" in fake.calls[1]["headers"]["Cookie"]

    @pytest.mark.asyncio
    async def test_mid_stream_failure_not_retried(self, tmp_path: pathlib.Path):
        client, delays = make_client(tmp_path, max_attempts=3)
        fake = FakeHTTP([BrokenStreamResponse(200)])
        chunks: list[str] = []
        with patch_http(client, fake):
            with pytest.raises(ArenaConnectionError):
                async for chunk in client.send_message_stream("Hi", "m"):
                    chunks.append(chunk)
        assert chunks == ["partial"]  # already-delivered delta stays delivered
        assert len(fake.calls) == 1  # no retry after first delta
        assert delays == []

    @pytest.mark.asyncio
    async def test_not_authenticated_raises_without_http(self, tmp_path: pathlib.Path):
        client = ArenaClient(session_path=str(tmp_path / "missing.json"))
        fake = FakeHTTP([FakeStreamResponse(200, sse_lines("x"))])
        with patch_http(client, fake):
            with pytest.raises(ArenaAuthError, match="Not authenticated"):
                [c async for c in client.send_message_stream("Hi", "m")]
        assert fake.calls == []


# ── has_valid_session ───────────────────────────────────────────────


class TestHasValidSession:
    @pytest.mark.asyncio
    async def test_true_when_session_file_valid(self, tmp_path: pathlib.Path):
        client, _ = make_client(tmp_path)
        assert await client.has_valid_session() is True

    @pytest.mark.asyncio
    async def test_false_when_missing(self, tmp_path: pathlib.Path):
        client = ArenaClient(session_path=str(tmp_path / "missing.json"))
        assert await client.has_valid_session() is False
