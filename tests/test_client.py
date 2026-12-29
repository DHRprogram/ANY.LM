"""Tests for Phase 2 — ArenaClient (mocked HTTP responses)."""

from __future__ import annotations

import json
import pathlib
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from arena_bridge.arena.client import (
    ArenaClient,
    ArenaAuthError,
    ArenaConnectionError,
    ArenaError,
    ArenaRateLimitError,
    ArenaServerError,
    _build_headers,
    _build_payload,
    _parse_sse_stream,
    _uuid7,
)
from arena_bridge.arena.session import ArenaSession, load_session


# ── UUIDv7 tests ────────────────────────────────────────────────────


class TestUUID7:
    def test_format(self):
        uid = _uuid7()
        # Should be a valid UUID string
        parts = uid.split("-")
        assert len(parts) == 5
        assert len(parts[0]) == 8
        assert len(parts[1]) == 4
        assert len(parts[2]) == 4
        assert len(parts[3]) == 4
        assert len(parts[4]) == 12

    def test_version_field(self):
        uid = _uuid7()
        # Version is the first char of the third group
        version_char = uid.split("-")[2][0]
        assert version_char == "7"

    def test_variant_field(self):
        uid = _uuid7()
        # Variant is the first char of the fourth group (8, 9, a, or b)
        variant_char = uid.split("-")[3][0]
        assert variant_char in "89ab"

    def test_uniqueness(self):
        ids = {_uuid7() for _ in range(100)}
        assert len(ids) == 100

    def test_time_ordering(self):
        """UUIDv7s generated in sequence should sort correctly."""
        import time
        ids = []
        for _ in range(5):
            ids.append(_uuid7())
            time.sleep(0.002)
        assert ids == sorted(ids)


# ── Payload construction tests ──────────────────────────────────────


class TestBuildPayload:
    def test_required_fields(self):
        payload = _build_payload("sess-1", "model-uuid", "Hello world")
        assert payload["id"] == "sess-1"
        assert payload["mode"] == "direct-battle"
        assert payload["modelAId"] == "model-uuid"
        assert payload["userMessage"]["content"] == "Hello world"
        assert payload["modality"] == "chat"
        assert payload["recaptchaV3Token"] == ""

    def test_uuid_fields_present(self):
        payload = _build_payload("s", "m", "t")
        assert payload["userMessageId"]
        assert payload["modelAMessageId"]
        # Must NOT include modelBMessageId
        assert "modelBMessageId" not in payload

    def test_user_message_structure(self):
        payload = _build_payload("s", "m", "hi")
        um = payload["userMessage"]
        assert um["content"] == "hi"
        assert um["experimentalAttachments"] == []
        assert um["metadata"] == {}


# ── Header construction tests ───────────────────────────────────────


class TestBuildHeaders:
    def test_with_full_session(self):
        session = ArenaSession(
            auth_chunk_0="c0",
            auth_chunk_1="c1",
            cf_clearance="cf",
            deployment_id="dpl-42",
        )
        headers = _build_headers(session)
        assert "arena-auth-prod-v1.0=c0" in headers["Cookie"]
        assert "arena-auth-prod-v1.1=c1" in headers["Cookie"]
        assert "cf_clearance=cf" in headers["Cookie"]
        assert headers["x-arena-web-deployment"] == "dpl-42"
        assert headers["x-deployment-id"] == "dpl-42"
        assert headers["Accept"] == "text/event-stream"

    def test_without_deployment_id(self):
        session = ArenaSession(auth_chunk_0="c0", auth_chunk_1="c1")
        headers = _build_headers(session)
        assert "x-arena-web-deployment" not in headers
        assert "x-deployment-id" not in headers

    def test_without_cookies(self):
        session = ArenaSession()
        headers = _build_headers(session)
        assert "Cookie" not in headers


# ── SSE parsing tests ───────────────────────────────────────────────


class TestParseSSEStream:
    def test_simple_text(self):
        lines = [
            "data: a0:{\"text\":\"Hello\"}",
            "data: a0:{\"text\":\" world\"}",
            "data: ad:{\"stop\":\"end_turn\"}",
        ]
        text, stop = _parse_sse_stream(lines)
        assert text == "Hello world"
        assert stop == "end_turn"

    def test_empty_response(self):
        text, stop = _parse_sse_stream([])
        assert text == ""
        assert stop == ""

    def test_ignores_non_data_lines(self):
        lines = [
            ": keep-alive",
            "",
            "data: a0:{\"text\":\"Hi\"}",
            "event: ping",
        ]
        text, stop = _parse_sse_stream(lines)
        assert text == "Hi"

    def test_malformed_json_skipped(self):
        lines = [
            "data: a0:{bad json}",
            "data: a0:{\"text\":\"good\"}",
        ]
        text, stop = _parse_sse_stream(lines)
        assert text == "good"

    def test_stop_without_text(self):
        lines = ["data: ad:{\"stop\":\"end_turn\"}"]
        text, stop = _parse_sse_stream(lines)
        assert text == ""
        assert stop == "end_turn"

    def test_multiline_response(self):
        lines = [
            "data: a0:{\"text\":\"Line 1\\n\"}",
            "data: a0:{\"text\":\"Line 2\\n\"}",
            "data: a0:{\"text\":\"Line 3\"}",
            "data: ad:{\"stop\":\"end_turn\"}",
        ]
        text, stop = _parse_sse_stream(lines)
        assert "Line 1" in text
        assert "Line 2" in text
        assert "Line 3" in text


# ── ArenaClient integration tests (mocked) ──────────────────────────


def _mock_sse_response(text: str, status: int = 200) -> httpx.Response:
    """Build a mock httpx.Response with SSE content."""
    lines = []
    for char in text:
        lines.append(f'data: a0:{{"text":{json.dumps(char)}}}')
    lines.append('data: ad:{"stop":"end_turn"}')
    body = "\n".join(lines)
    return httpx.Response(
        status_code=status,
        text=body,
        request=httpx.Request("POST", "https://arena.ai/test"),
    )


class TestArenaClient:
    @pytest.mark.asyncio
    async def test_send_message_requires_auth(self, tmp_path: pathlib.Path):
        """send_message should raise if session is empty."""
        client = ArenaClient(session_path=str(tmp_path / "session.json"))
        with pytest.raises(RuntimeError, match="Not authenticated"):
            await client.send_message("hi", "model-uuid")

    @pytest.mark.asyncio
    async def test_send_message_success(self, tmp_path: pathlib.Path):
        """send_message should work with a valid session and mocked HTTP."""
        session_file = tmp_path / "session.json"
        session = ArenaSession(
            auth_chunk_0="auth0",
            auth_chunk_1="auth1",
            cf_clearance="cf",
            deployment_id="dpl",
        )
        from arena_bridge.arena.session import save_session
        save_session(session, session_file)

        client = ArenaClient(session_path=str(session_file))
        mock_resp = _mock_sse_response("Hello back!")

        with patch.object(client, "_get_http") as mock_http:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_http.return_value = mock_client

            result = await client.send_message("Hi", "model-uuid")

        assert result == "Hello back!"
        mock_client.post.assert_called_once()
        call_kwargs = mock_client.post.call_args
        assert "create-evaluation" in call_kwargs.args[0]

    @pytest.mark.asyncio
    async def test_send_message_auth_failure(self, tmp_path: pathlib.Path):
        """send_message should raise on 401."""
        session_file = tmp_path / "session.json"
        session = ArenaSession(auth_chunk_0="auth0", auth_chunk_1="auth1")
        from arena_bridge.arena.session import save_session
        save_session(session, session_file)

        client = ArenaClient(session_path=str(session_file))
        mock_resp = httpx.Response(
            status_code=401,
            text='{"message":"User not found"}',
            request=httpx.Request("POST", "https://arena.ai/test"),
        )

        with patch.object(client, "_get_http") as mock_http:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_http.return_value = mock_client

            with pytest.raises(RuntimeError, match="Authentication failed"):
                await client.send_message("Hi", "model-uuid")

    @pytest.mark.asyncio
    async def test_send_message_server_error(self, tmp_path: pathlib.Path):
        """send_message should raise on non-200 responses."""
        session_file = tmp_path / "session.json"
        session = ArenaSession(auth_chunk_0="auth0", auth_chunk_1="auth1")
        from arena_bridge.arena.session import save_session
        save_session(session, session_file)

        # Phase 7: 500s are retryable — keep the test fast with a tiny base delay.
        client = ArenaClient(
            session_path=str(session_file), retry_base_delay=0.01
        )
        mock_resp = httpx.Response(
            status_code=500,
            text="Internal Server Error",
            request=httpx.Request("POST", "https://arena.ai/test"),
        )

        with patch.object(client, "_get_http") as mock_http:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_http.return_value = mock_client

            with pytest.raises(RuntimeError, match="Arena returned 500"):
                await client.send_message("Hi", "model-uuid")

    @pytest.mark.asyncio
    async def test_close(self):
        client = ArenaClient()
        await client.close()  # should not raise


# ── Phase 7: retry, refresh, cookie capture ─────────────────────────


def _resp(status: int, text: str = "", headers=None) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        text=text,
        headers=headers or [],
        request=httpx.Request("POST", "https://arena.ai/test"),
    )


def _authed_client(tmp_path: pathlib.Path, **kwargs):
    """Client with a persisted session + recording fake sleep."""
    session_file = tmp_path / "session.json"
    from arena_bridge.arena.session import save_session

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
    return client, session_file, delays


def _patch_http(client, mock_client):
    return patch.object(client, "_get_http", return_value=mock_client)


class TestArenaClientResilience:
    @pytest.mark.asyncio
    async def test_succeeds_after_retryable_500s(self, tmp_path: pathlib.Path):
        client, _, delays = _authed_client(tmp_path, max_attempts=3)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[
                _resp(500, "boom"),
                _resp(502, "boom"),
                _mock_sse_response("recovered"),
            ]
        )
        with _patch_http(client, mock_client):
            result = await client.send_message("Hi", "model-uuid")
        assert result == "recovered"
        assert mock_client.post.call_count == 3
        assert delays == [0.01, 0.02]

    @pytest.mark.asyncio
    async def test_exhausts_retries_on_persistent_503(self, tmp_path: pathlib.Path):
        client, _, delays = _authed_client(tmp_path, max_attempts=3)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[_resp(503, "down")] * 5)
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaServerError, match="Arena returned 503") as ei:
                await client.send_message("Hi", "model-uuid")
        assert ei.value.status_code == 503
        assert mock_client.post.call_count == 3
        assert delays == [0.01, 0.02]

    @pytest.mark.asyncio
    async def test_rate_limit_honours_retry_after(self, tmp_path: pathlib.Path):
        client, _, delays = _authed_client(tmp_path, max_attempts=3)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[
                _resp(429, "slow down", headers=[("Retry-After", "7")]),
                _mock_sse_response("ok"),
            ]
        )
        with _patch_http(client, mock_client):
            assert await client.send_message("Hi", "model-uuid") == "ok"
        assert delays == [7.0]

    @pytest.mark.asyncio
    async def test_rate_limit_exhaustion_carries_retry_after(self, tmp_path: pathlib.Path):
        client, _, _ = _authed_client(tmp_path, max_attempts=2)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[_resp(429, "slow", headers=[("Retry-After", "7")])] * 3
        )
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaRateLimitError) as ei:
                await client.send_message("Hi", "model-uuid")
        assert ei.value.retry_after == 7.0
        assert ei.value.status_code == 429

    @pytest.mark.asyncio
    async def test_non_retryable_400_raises_immediately(self, tmp_path: pathlib.Path):
        client, _, delays = _authed_client(tmp_path, max_attempts=3)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[_resp(400, "bad payload"), _mock_sse_response("unused")]
        )
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaError) as ei:
                await client.send_message("Hi", "model-uuid")
        assert type(ei.value) is ArenaError  # not a retryable subclass
        assert mock_client.post.call_count == 1
        assert delays == []

    @pytest.mark.asyncio
    async def test_connection_error_retried(self, tmp_path: pathlib.Path):
        client, _, delays = _authed_client(tmp_path, max_attempts=3)
        req = httpx.Request("POST", "https://arena.ai/test")
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[httpx.ConnectError("refused", request=req), _mock_sse_response("ok")]
        )
        with _patch_http(client, mock_client):
            assert await client.send_message("Hi", "model-uuid") == "ok"
        assert mock_client.post.call_count == 2
        assert delays == [0.01]

    @pytest.mark.asyncio
    async def test_connection_error_exhaustion(self, tmp_path: pathlib.Path):
        client, _, _ = _authed_client(tmp_path, max_attempts=2)
        req = httpx.Request("POST", "https://arena.ai/test")
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[httpx.ConnectError("refused", request=req)] * 3
        )
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaConnectionError, match="HTTP request failed"):
                await client.send_message("Hi", "model-uuid")
        assert mock_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_401_refreshes_via_injected_refresher(self, tmp_path: pathlib.Path):
        calls = {"n": 0}

        async def refresher():
            calls["n"] += 1
            return ArenaSession(auth_chunk_0="new0", auth_chunk_1="new1")

        client, _, _ = _authed_client(tmp_path, session_refresher=refresher)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[_resp(401, "User not found"), _mock_sse_response("ok")]
        )
        with _patch_http(client, mock_client):
            assert await client.send_message("Hi", "model-uuid") == "ok"
        assert calls["n"] == 1
        assert mock_client.post.call_count == 2
        # Second attempt went out with the refreshed cookie
        cookie = mock_client.post.call_args_list[1].kwargs["headers"]["Cookie"]
        assert "arena-auth-prod-v1.1=new1" in cookie

    @pytest.mark.asyncio
    async def test_401_refresher_none_raises_once(self, tmp_path: pathlib.Path):
        calls = {"n": 0}

        async def refresher():
            calls["n"] += 1
            return None

        client, _, _ = _authed_client(tmp_path, session_refresher=refresher)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[_resp(401, "User not found"), _mock_sse_response("unused")]
        )
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaAuthError, match="Authentication failed"):
                await client.send_message("Hi", "model-uuid")
        assert calls["n"] == 1
        assert mock_client.post.call_count == 1  # no blind retry

    @pytest.mark.asyncio
    async def test_401_still_failing_after_refresh_raises(self, tmp_path: pathlib.Path):
        calls = {"n": 0}

        async def refresher():
            calls["n"] += 1
            return ArenaSession(auth_chunk_0="new0", auth_chunk_1="new1")

        client, _, _ = _authed_client(tmp_path, session_refresher=refresher)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[_resp(401, "no")] * 3)
        with _patch_http(client, mock_client):
            with pytest.raises(ArenaAuthError):
                await client.send_message("Hi", "model-uuid")
        assert calls["n"] == 1  # refresh attempted exactly once
        assert mock_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_401_reloads_changed_session_file(self, tmp_path: pathlib.Path):
        client, session_file, _ = _authed_client(tmp_path)
        from arena_bridge.arena.session import save_session

        attempts = {"n": 0}

        async def dispatch(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                # Simulate `arena-bridge login` in another terminal
                # writing a fresh session file between the 401 and
                # the client's refresh reload.
                save_session(
                    ArenaSession(auth_chunk_0="new0", auth_chunk_1="new1"),
                    session_file,
                )
                return _resp(401, "User not found")
            return _mock_sse_response("ok")

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=dispatch)
        with _patch_http(client, mock_client):
            assert await client.send_message("Hi", "model-uuid") == "ok"
        current = await client._get_session()
        assert current.auth_token == "new0new1"

    @pytest.mark.asyncio
    async def test_response_cookies_captured_and_persisted(
        self, tmp_path: pathlib.Path, caplog
    ):
        import logging

        client, session_file, _ = _authed_client(tmp_path)
        base = _mock_sse_response("hi")
        resp = _resp(
            200,
            base.text,
            headers=[
                ("set-cookie", "arena-auth-prod-v1.0=s3cr3t-new0; Path=/; HttpOnly"),
                ("set-cookie", "arena-auth-prod-v1.1=s3cr3t-new1; Path=/; HttpOnly"),
                ("set-cookie", "cf_clearance=newcf; Path=/"),
            ],
        )
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=resp)
        with caplog.at_level(logging.DEBUG, logger="arena_bridge.arena.client"):
            with _patch_http(client, mock_client):
                assert await client.send_message("Hi", "model-uuid") == "hi"
        loaded = load_session(session_file)
        assert loaded.auth_chunk_0 == "s3cr3t-new0"
        assert loaded.auth_chunk_1 == "s3cr3t-new1"
        assert loaded.cf_clearance == "newcf"
        # Token values are never logged
        assert "s3cr3t-new0" not in caplog.text
        assert "s3cr3t-new1" not in caplog.text

    @pytest.mark.asyncio
    async def test_unrelated_cookies_not_persisted(self, tmp_path: pathlib.Path):
        client, session_file, _ = _authed_client(tmp_path)
        base = _mock_sse_response("hi")
        resp = _resp(200, base.text, headers=[("set-cookie", "analytics=track; Path=/")])
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=resp)
        with _patch_http(client, mock_client):
            await client.send_message("Hi", "model-uuid")
        loaded = load_session(session_file)
        assert loaded.auth_token == "auth0auth1"
        assert "analytics" not in loaded.extra_cookies

    def test_constructor_rejects_bad_max_attempts(self):
        with pytest.raises(ValueError):
            ArenaClient(max_attempts=0)

    def test_errors_are_runtime_error_subclasses(self):
        for cls in (ArenaError, ArenaAuthError, ArenaRateLimitError, ArenaConnectionError):
            assert issubclass(cls, RuntimeError)
        assert issubclass(ArenaServerError, RuntimeError)
