"""Arena HTTP client — sends prompts and parses SSE responses.

Implements the core communication with LM Arena's evaluation API.

Phase 7 adds resilience around the raw request:

* transient failures (429/5xx, connection errors) retry with
  exponential backoff, honouring ``Retry-After``;
* a ``401`` triggers exactly one session refresh (injected refresher
  or a changed on-disk session file) before giving up;
* rotated ``Set-Cookie`` values on any response update the persisted
  session;
* post-v1: ``send_message_stream`` token streaming and optional
  image ``attachments`` forwarded into the payload.

Failures raise typed subclasses of :class:`ArenaError`
(itself a ``RuntimeError`` for backward compatibility).  Prompt text
and token values are never written to logs.
"""

from __future__ import annotations

import json
import logging
import pathlib
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from ..utils.logging import log_event
from ..utils.retry import (
    backoff_delay,
    is_retryable_status,
    log_retry_attempt,
    parse_retry_after,
    retry_with_backoff,
)
from .session import ArenaSession, load_session, save_session

logger = logging.getLogger(__name__)

ARENA_BASE_URL = "https://arena.ai"
CREATE_EVALUATION_PATH = "/nextjs-api/stream/create-evaluation"

# SSE event prefixes
SSE_TEXT_PREFIX = "a0:"
SSE_STOP_PREFIX = "ad:"

# Cookies whose rotation we persist whenever Arena sends new values.
_SESSION_COOKIE_NAMES = (
    "arena-auth-prod-v1.0",
    "arena-auth-prod-v1.1",
    "cf_clearance",
)


# ── Errors ──────────────────────────────────────────────────────────


class ArenaError(RuntimeError):
    """Base class for Arena client failures."""


class ArenaAuthError(ArenaError):
    """Not authenticated, or the session was rejected (401)."""


class ArenaRateLimitError(ArenaError):
    """Arena returned 429.  Carries the server-directed wait."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int = 429,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status_code = status_code


class ArenaServerError(ArenaError):
    """Arena returned a retryable 5xx status."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after: float | None = None


class ArenaConnectionError(ArenaError):
    """Transport-level failure (timeout, DNS, reset …). Retryable."""

    retry_after: float | None = None


def _error_for_response(
    status_code: int,
    body_text: str,
    headers: Any = None,
) -> ArenaError:
    """Map a non-200 Arena response to the right typed error."""
    snippet = (body_text or "")[:500]
    if status_code == 401:
        return ArenaAuthError(
            "Authentication failed (401). Session may be expired. "
            "Run `arena-bridge login` to refresh."
        )
    if status_code == 429:
        return ArenaRateLimitError(
            f"Arena returned 429: {snippet}",
            retry_after=parse_retry_after(headers),
        )
    message = f"Arena returned {status_code}: {snippet}"
    if is_retryable_status(status_code):
        return ArenaServerError(message, status_code=status_code)
    return ArenaError(message)


def _uuid7() -> str:
    """Generate a UUIDv7 (time-ordered) string.

    UUIDv7 format: first 48 bits are unix timestamp in ms.
    """
    timestamp_ms = int(time.time() * 1000)
    # Build the 128-bit UUID
    # time_high (32 bits) | time_mid (16 bits) | version (4 bits) | time_low (12 bits)
    # | variant (2 bits) | random (62 bits)
    time_high = (timestamp_ms >> 16) & 0xFFFFFFFF
    time_mid = timestamp_ms & 0xFFFF
    version = 7
    time_low = (timestamp_ms & 0xFFF) << 4  # 12 bits, shifted for version

    # Random bits for the rest
    import secrets
    rand_bytes = secrets.token_bytes(8)
    rand_int = int.from_bytes(rand_bytes, "big")

    # Construct the UUID bytes
    uuid_bytes = bytearray(16)
    # Time high (bytes 0-3)
    uuid_bytes[0] = (time_high >> 24) & 0xFF
    uuid_bytes[1] = (time_high >> 16) & 0xFF
    uuid_bytes[2] = (time_high >> 8) & 0xFF
    uuid_bytes[3] = time_high & 0xFF
    # Time mid (bytes 4-5)
    uuid_bytes[4] = (time_mid >> 8) & 0xFF
    uuid_bytes[5] = time_mid & 0xFF
    # Version + time_low (bytes 6-7)
    uuid_bytes[6] = ((version << 4) | ((time_low >> 8) & 0xF)) & 0xFF
    uuid_bytes[7] = time_low & 0xFF
    # Variant + random (bytes 8-15)
    uuid_bytes[8] = 0x80 | ((rand_int >> 56) & 0x3F)  # variant bits 10xxxxxx
    uuid_bytes[9] = (rand_int >> 48) & 0xFF
    uuid_bytes[10] = (rand_int >> 40) & 0xFF
    uuid_bytes[11] = (rand_int >> 32) & 0xFF
    uuid_bytes[12] = (rand_int >> 24) & 0xFF
    uuid_bytes[13] = (rand_int >> 16) & 0xFF
    uuid_bytes[14] = (rand_int >> 8) & 0xFF
    uuid_bytes[15] = rand_int & 0xFF

    return str(uuid.UUID(bytes=bytes(uuid_bytes)))


def _build_payload(
    session_id: str,
    model_id: str,
    user_message: str,
    attachments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the Arena create-evaluation request payload.

    ``attachments`` (post-v1 image forwarding) are placed verbatim in
    ``userMessage.experimentalAttachments``; ``None``/empty keeps the
    historical empty list so text-only requests are unchanged.
    """
    return {
        "id": session_id,
        "mode": "direct-battle",
        "modelAId": model_id,
        "userMessageId": _uuid7(),
        "modelAMessageId": _uuid7(),
        "userMessage": {
            "content": user_message,
            "experimentalAttachments": attachments or [],
            "metadata": {},
        },
        "modality": "chat",
        "recaptchaV3Token": "",
    }


def _build_headers(session: ArenaSession) -> dict[str, str]:
    """Build HTTP headers for the Arena request."""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/event-stream",
        "Origin": ARENA_BASE_URL,
        "Referer": f"{ARENA_BASE_URL}/",
    }
    if session.cookie_header:
        headers["Cookie"] = session.cookie_header
    if session.deployment_id:
        headers["x-arena-web-deployment"] = session.deployment_id
        headers["x-deployment-id"] = session.deployment_id
    return headers


def _parse_arena_sse_line(line: str) -> tuple[str | None, Any]:
    """Parse one Arena SSE line.

    Returns:
        ``("text", delta)``, ``("stop", reason)``, or ``(None, None)``
        for anything else (keep-alives, malformed deltas).
    """
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None, None
    data = stripped[5:].strip()  # Remove "data:" prefix

    if data.startswith(SSE_TEXT_PREFIX):
        # Text delta: a0:{"text":"..."}
        try:
            payload = json.loads(data[len(SSE_TEXT_PREFIX):])
        except (json.JSONDecodeError, ValueError):
            logger.debug("Failed to parse Arena text delta")
            return None, None
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            return "text", payload["text"]
        return None, None

    if data.startswith(SSE_STOP_PREFIX):
        # Stop signal: ad:{"stop":"..."}
        try:
            payload = json.loads(data[len(SSE_STOP_PREFIX):])
        except (json.JSONDecodeError, ValueError):
            return "stop", "end_turn"
        if isinstance(payload, dict):
            return "stop", payload.get("stop", "end_turn")
        return "stop", "end_turn"

    return None, None


def _parse_sse_stream(lines: list[str]) -> tuple[str, str]:
    """Parse SSE response lines into (text, stop_reason).

    Returns:
        Tuple of (accumulated text, stop reason or empty string).
    """
    text_parts: list[str] = []
    stop_reason = ""

    for line in lines:
        kind, value = _parse_arena_sse_line(line)
        if kind == "text":
            text_parts.append(value)
        elif kind == "stop":
            stop_reason = value

    return "".join(text_parts), stop_reason


class ArenaClient:
    """HTTP client for LM Arena.

    Lifecycle:
        client = ArenaClient(session_path=..., max_attempts=3)
        await client.login()        # opens browser, persists session
        reply = await client.send_message("Hello", model_id="...")
    """

    def __init__(
        self,
        config: dict | None = None,
        session_path: str | None = None,
        *,
        max_attempts: int = 3,
        retry_base_delay: float = 1.0,
        retry_max_delay: float | None = 120.0,
        session_refresher: Callable[[], Awaitable[ArenaSession | None]] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.config = config or {}
        self._session_path = session_path
        self._session: ArenaSession | None = None
        self._http: httpx.AsyncClient | None = None
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self._session_refresher = session_refresher
        self._sleep = sleep

    # ── plumbing ────────────────────────────────────────────────────

    def _session_file_path(self) -> pathlib.Path | None:
        if not self._session_path:
            return None
        return pathlib.Path(self._session_path).expanduser()

    async def has_valid_session(self) -> bool:
        """True if a (persisted) login session is available."""
        return (await self._get_session()).is_valid

    async def _get_http(self) -> httpx.AsyncClient:
        """Lazily create the HTTP client."""
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=120.0)
        return self._http

    async def _get_session(self) -> ArenaSession:
        """Load or return the current session."""
        if self._session is None:
            self._session = load_session(self._session_file_path())
        return self._session

    def _capture_response_cookies(
        self, resp: httpx.Response, session: ArenaSession
    ) -> None:
        """Persist rotated session cookies from a response, if any.

        Arena refreshes the chunked auth cookie via ``Set-Cookie``
        headers; capturing them here is what keeps a long-running
        gateway authenticated without manual re-login (Phase 7).
        Values are never logged.
        """
        try:
            cookies = {
                cookie.name: cookie.value
                for cookie in resp.cookies.jar
                if cookie.name in _SESSION_COOKIE_NAMES
                and isinstance(cookie.value, str)
            }
        except Exception:
            logger.debug("Could not read cookies from Arena response", exc_info=True)
            return
        if not cookies:
            return
        if session.update_from_cookie_dict(cookies):
            save_session(session, self._session_file_path())
            log_event(logger, logging.DEBUG, "arena_session_updated", source="response_cookies")

    # ── session refresh ─────────────────────────────────────────────

    async def refresh_session(self) -> bool:
        """Try to obtain a fresher session.  Returns True on success.

        Strategy, in order:
        1. The injected ``session_refresher`` callable (e.g. a
           browser re-login supplied by the CLI layer in Phase 8).
        2. Reload the on-disk session file — picks up a login done
           by another process/terminal since we first loaded it.

        Returns False when neither yields a (changed/valid) session.
        """
        if self._session_refresher is not None:
            refreshed = await self._session_refresher()
            if refreshed is not None and refreshed.is_valid:
                self._session = refreshed
                log_event(logger, logging.INFO, "arena_session_refreshed", source="refresher")
                return True

        current = await self._get_session()
        loaded = load_session(self._session_file_path())
        if loaded.is_valid and (
            loaded.auth_token != current.auth_token
            or loaded.cf_clearance != current.cf_clearance
        ):
            self._session = loaded
            log_event(logger, logging.INFO, "arena_session_refreshed", source="disk")
            return True
        return False

    async def login(self, *, headless: bool = False) -> ArenaSession:
        """Open a browser and wait for user to log in.

        Args:
            headless: Run browser without visible UI.

        Returns:
            The authenticated session.
        """
        from .auth import login_interactive

        session = await login_interactive(
            headless=headless, session_path=self._session_file_path()
        )
        self._session = session
        return session

    # ── messaging ───────────────────────────────────────────────────

    async def _send_once(
        self,
        text: str,
        model_id: str,
        sid: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        """One Arena request attempt.  Raises typed ArenaErrors."""
        session = await self._get_session()
        if not session.is_valid:
            raise ArenaAuthError(
                "Not authenticated. Run `arena-bridge login` first."
            )

        http = await self._get_http()
        payload = _build_payload(sid, model_id, text, attachments)
        headers = _build_headers(session)
        url = f"{ARENA_BASE_URL}{CREATE_EVALUATION_PATH}"

        log_event(
            logger, logging.INFO, "arena_request",
            model_id=model_id, text_chars=len(text),
            attachment_count=len(attachments or []),
        )

        try:
            resp = await http.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise ArenaConnectionError(f"HTTP request failed: {exc}") from exc

        self._capture_response_cookies(resp, session)

        if resp.status_code != 200:
            raise _error_for_response(resp.status_code, resp.text, resp.headers)

        lines = resp.text.split("\n")
        response_text, stop_reason = _parse_sse_stream(lines)

        if not response_text:
            log_event(
                logger, logging.WARNING, "arena_empty_response",
                model_id=model_id, response_chars=len(resp.text),
            )

        log_event(
            logger, logging.INFO, "arena_response",
            model_id=model_id,
            response_chars=len(response_text),
            stop_reason=stop_reason or None,
        )
        return response_text

    async def send_message(
        self,
        text: str,
        model_id: str,
        *,
        session_id: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        """Send a message to Arena and return the response text.

        Transient failures (429/5xx/transport) are retried with
        exponential backoff (honouring ``Retry-After``); a 401 triggers
        one session refresh (see :meth:`refresh_session`) and a single
        re-attempt before failing.

        Args:
            text: The user message to send.
            model_id: UUID of the model to query.
            session_id: Optional conversation ID (generates new if omitted).

        Returns:
            The model's text response.

        Raises:
            ArenaAuthError: not authenticated / session rejected.
            ArenaRateLimitError: still rate limited after retries.
            ArenaServerError: still failing with 5xx after retries.
            ArenaConnectionError: transport failure after retries.
            ArenaError: any other non-200 response.
        """
        sid = session_id or _uuid7()
        auth_refresh_used = False
        while True:
            try:
                return await retry_with_backoff(
                    lambda: self._send_once(text, model_id, sid, attachments),
                    max_attempts=self._max_attempts,
                    base_delay=self._retry_base_delay,
                    max_delay=self._retry_max_delay,
                    exceptions=(
                        ArenaConnectionError,
                        ArenaRateLimitError,
                        ArenaServerError,
                    ),
                    sleep=self._sleep,
                )
            except ArenaAuthError:
                if auth_refresh_used or not await self.refresh_session():
                    raise
                auth_refresh_used = True
                log_event(logger, logging.INFO, "arena_auth_retry", model_id=model_id)

    async def _stream_once(
        self,
        text: str,
        model_id: str,
        sid: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        """One streaming Arena request; yields text deltas as they arrive."""
        session = await self._get_session()
        if not session.is_valid:
            raise ArenaAuthError(
                "Not authenticated. Run `arena-bridge login` first."
            )

        http = await self._get_http()
        payload = _build_payload(sid, model_id, text, attachments)
        headers = _build_headers(session)
        url = f"{ARENA_BASE_URL}{CREATE_EVALUATION_PATH}"

        log_event(
            logger, logging.INFO, "arena_request",
            model_id=model_id, text_chars=len(text), stream=True,
            attachment_count=len(attachments or []),
        )

        total_chars = 0
        stop_reason = ""
        try:
            async with http.stream("POST", url, json=payload, headers=headers) as resp:
                self._capture_response_cookies(resp, session)
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _error_for_response(resp.status_code, body, resp.headers)
                async for line in resp.aiter_lines():
                    kind, value = _parse_arena_sse_line(line)
                    if kind == "text" and value:
                        total_chars += len(value)
                        yield value
                    elif kind == "stop":
                        stop_reason = value or ""
        except httpx.HTTPError as exc:
            raise ArenaConnectionError(f"HTTP request failed: {exc}") from exc

        log_event(
            logger, logging.INFO, "arena_response",
            model_id=model_id, response_chars=total_chars,
            stop_reason=stop_reason or None, stream=True,
        )

    async def send_message_stream(
        self,
        text: str,
        model_id: str,
        *,
        session_id: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        """Stream a message response as text deltas (Phase 8).

        Retry/refresh semantics mirror :meth:`send_message`, except
        that once the first delta has been yielded a failure cannot be
        retried (the caller already saw partial output) — the error
        propagates instead.
        """
        sid = session_id or _uuid7()
        attempt = 1
        auth_refresh_used = False
        while True:
            started = False
            try:
                async for delta in self._stream_once(text, model_id, sid, attachments):
                    started = True
                    yield delta
                return
            except ArenaAuthError:
                if started or auth_refresh_used or not await self.refresh_session():
                    raise
                auth_refresh_used = True
                log_event(logger, logging.INFO, "arena_auth_retry", model_id=model_id)
            except (ArenaConnectionError, ArenaRateLimitError, ArenaServerError) as exc:
                if started or attempt >= self._max_attempts:
                    raise
                delay = backoff_delay(
                    attempt,
                    base_delay=self._retry_base_delay,
                    max_delay=self._retry_max_delay,
                    retry_after=getattr(exc, "retry_after", None),
                )
                log_retry_attempt(
                    exc, attempt=attempt, max_attempts=self._max_attempts, delay=delay
                )
                sleeper = self._sleep
                if sleeper is None:
                    import asyncio

                    sleeper = asyncio.sleep
                await sleeper(delay)
                attempt += 1

    async def close(self) -> None:
        """Release HTTP resources."""
        if self._http is not None:
            await self._http.aclose()
            self._http = None
