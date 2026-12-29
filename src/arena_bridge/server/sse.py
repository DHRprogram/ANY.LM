"""Anthropic SSE streaming emitter (Phase 6).

Serialises a completed ``MessagesResponse`` into the Anthropic
Messages streaming wire format::

    event: message_start
    data: {"type":"message_start","message":{...,"content":[],...}}

    event: content_block_start
    data: {"type":"content_block_start","index":0,
           "content_block":{"type":"text","text":""}}

    event: content_block_delta
    data: {"type":"content_block_delta","index":0,
           "delta":{"type":"text_delta","text":" chunk"}}

    event: content_block_stop
    data: {"type":"content_block_stop","index":0}

    event: message_delta
    data: {"type":"message_delta",
           "delta":{"stop_reason":"end_turn","stop_sequence":null},
           "usage":{"output_tokens":42}}

    event: message_stop
    data: {"type":"message_stop"}

Tool-use blocks follow the same shape, except the block starts with
``"input": {}`` and the arguments stream as ``input_json_delta``
fragments (``partial_json``) that the client concatenates and parses
when the block stops — exactly what Claude Code's SDK expects.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Mapping
from typing import Any

from .schemas import (
    MessagesResponse,
    ResponseTextBlock,
    ResponseToolUseBlock,
)

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 32


# ── Wire framing ────────────────────────────────────────────────────


def format_sse_event(data: Any, event: str | None = None) -> str:
    """Format a single SSE frame (``event:`` line + ``data:`` line).

    Args:
        data: Payload — a pre-serialised string, a dict, or a
            Pydantic model (serialised via ``model_dump``).
        event: Optional event type name.
    """
    if isinstance(data, str):
        payload = data
    else:
        if hasattr(data, "model_dump"):
            data = data.model_dump()
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    lines.append(f"data: {payload}")
    return "\n".join(lines) + "\n\n"


def parse_sse_stream(source: str | Iterable[str]) -> list[tuple[str, Any]]:
    """Parse SSE text back into ``(event_name, payload)`` pairs.

    The inverse of :func:`format_sse_event` — useful for tests and as
    the seed of the Phase 8 ``doctor`` diagnostics.  JSON payloads are
    decoded; anything else is returned as the raw string.  Comment
    lines (``: ...``) and blank lines are ignored; multi-line ``data``
    fields are joined with ``\\n`` per the SSE spec.
    """
    lines = source.splitlines() if isinstance(source, str) else list(source)
    events: list[tuple[str, Any]] = []
    name: str | None = None
    data_lines: list[str] = []

    def flush() -> None:
        if data_lines:
            raw = "\n".join(data_lines)
            try:
                payload: Any = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                payload = raw
            events.append((name or "message", payload))

    for line in lines:
        line = line.rstrip("\r")
        if line == "":
            flush()
            name = None
            data_lines = []
        elif line.startswith(":"):
            continue  # comment / keep-alive
        elif line.startswith("event:"):
            name = line[len("event:"):].strip()
        elif line.startswith("data:"):
            value = line[len("data:"):]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
        # other fields (id:, retry:) are ignored
    flush()
    return events


# ── Chunking ────────────────────────────────────────────────────────


def chunk_text(text: str, chunk_size: int | None = DEFAULT_CHUNK_SIZE) -> list[str]:
    """Split ``text`` into fixed-size chunks (concatenation is lossless).

    ``chunk_size`` of ``None`` or ``<= 0`` means "one whole chunk".
    """
    if not text:
        return []
    if chunk_size is None or chunk_size <= 0:
        return [text]
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


# ── Event payload builders ──────────────────────────────────────────


def message_start_event(*, message_id: str, model: str, input_tokens: int = 0) -> dict:
    return {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    }


def ping_event() -> dict:
    return {"type": "ping"}


def error_event(error_type: str, message: str) -> dict:
    return {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }


def _block_start_payload(block: Any) -> dict:
    """Protocol start-of-block content (empty text / empty tool input)."""
    if isinstance(block, ResponseTextBlock) or (
        isinstance(block, Mapping) and block.get("type") == "text"
    ):
        return {"type": "text", "text": ""}
    if isinstance(block, ResponseToolUseBlock) or (
        isinstance(block, Mapping) and block.get("type") == "tool_use"
    ):
        get = block.get if isinstance(block, Mapping) else lambda k, d=None: getattr(block, k, d)
        return {
            "type": "tool_use",
            "id": get("id", ""),
            "name": get("name", ""),
            "input": {},
        }
    # Fallback for unexpected block shapes: echo as-is minus content.
    if isinstance(block, Mapping):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    return dump() if callable(dump) else {"type": "text", "text": str(block)}


def content_block_start_event(index: int, block: Any) -> dict:
    return {
        "type": "content_block_start",
        "index": index,
        "content_block": _block_start_payload(block),
    }


def text_delta_event(index: int, text: str) -> dict:
    return {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "text_delta", "text": text},
    }


def input_json_delta_event(index: int, partial_json: str) -> dict:
    return {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "input_json_delta", "partial_json": partial_json},
    }


def content_block_stop_event(index: int) -> dict:
    return {"type": "content_block_stop", "index": index}


def message_delta_event(
    *,
    stop_reason: str | None,
    output_tokens: int,
    stop_sequence: str | None = None,
) -> dict:
    return {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
        "usage": {"output_tokens": output_tokens},
    }


def message_stop_event() -> dict:
    return {"type": "message_stop"}


# ── Stream generators ───────────────────────────────────────────────


def _is_text_block(block: Any) -> bool:
    return isinstance(block, ResponseTextBlock) or (
        isinstance(block, Mapping) and block.get("type") == "text"
    )


def _block_text(block: Any) -> str:
    if isinstance(block, Mapping):
        return str(block.get("text", "") or "")
    return getattr(block, "text", "") or ""


def _block_input(block: Any) -> Any:
    if isinstance(block, Mapping):
        return block.get("input", {}) or {}
    return getattr(block, "input", {}) or {}


def iter_stream_events(
    response: MessagesResponse,
    *,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    include_ping: bool = False,
) -> Iterable[str]:
    """Yield the full Anthropic SSE sequence for a completed response."""
    usage = getattr(response, "usage", None)
    yield format_sse_event(
        message_start_event(
            message_id=response.id,
            model=response.model,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
        ),
        event="message_start",
    )
    if include_ping:
        yield format_sse_event(ping_event(), event="ping")

    for index, block in enumerate(response.content or []):
        yield format_sse_event(
            content_block_start_event(index, block), event="content_block_start"
        )
        if _is_text_block(block):
            for chunk in chunk_text(_block_text(block), chunk_size):
                yield format_sse_event(
                    text_delta_event(index, chunk), event="content_block_delta"
                )
        else:
            partial = json.dumps(
                _block_input(block), ensure_ascii=False, separators=(",", ":")
            )
            for chunk in chunk_text(partial, chunk_size):
                yield format_sse_event(
                    input_json_delta_event(index, chunk),
                    event="content_block_delta",
                )
        yield format_sse_event(
            content_block_stop_event(index), event="content_block_stop"
        )

    yield format_sse_event(
        message_delta_event(
            stop_reason=response.stop_reason,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            stop_sequence=getattr(response, "stop_sequence", None),
        ),
        event="message_delta",
    )
    yield format_sse_event(message_stop_event(), event="message_stop")


def build_sse_stream(response: MessagesResponse, **kwargs: Any) -> str:
    """The full SSE body as one string (tests/debugging convenience)."""
    return "".join(iter_stream_events(response, **kwargs))


def _error_type_for(exc: BaseException) -> str:
    """Anthropic error type for a mid-stream failure."""
    if isinstance(exc, TimeoutError) or getattr(exc, "status_code", None) == 429:
        return "rate_limit_error"
    if getattr(exc, "retry_after", None) is not None:
        return "rate_limit_error"
    if type(exc).__name__ == "ArenaAuthError":
        return "authentication_error"
    return "api_error"


async def stream_text_deltas(
    deltas: AsyncIterable[str],
    *,
    message_id: str | None = None,
    model: str = "arena/default",
    input_tokens: int = 0,
    include_ping: bool = False,
) -> AsyncIterator[str]:
    """Stream live text deltas through the Anthropic event sequence.

    Emits ``message_start`` + text block start, one ``text_delta`` per
    incoming upstream delta (true token passthrough), then block stop,
    ``message_delta`` (stop_reason ``end_turn``, output tokens estimated
    from received characters) and ``message_stop``.

    If the delta source fails mid-stream, an ``error`` event is emitted
    and the stream ends (no ``message_stop``) — the status line is
    already sent, so a protocol error frame is the only signal left.
    """
    mid = message_id or f"msg_{uuid.uuid4().hex[:24]}"
    yield format_sse_event(
        message_start_event(message_id=mid, model=model, input_tokens=input_tokens),
        event="message_start",
    )
    if include_ping:
        yield format_sse_event(ping_event(), event="ping")
    yield format_sse_event(
        content_block_start_event(0, ResponseTextBlock(text="")),
        event="content_block_start",
    )

    total_chars = 0
    try:
        async for delta in deltas:
            if not delta:
                continue
            total_chars += len(delta)
            yield format_sse_event(text_delta_event(0, delta), event="content_block_delta")
    except Exception as exc:  # noqa: BLE001 - reported as protocol error event
        logger.exception("Live text streaming failed mid-response")
        yield format_sse_event(
            error_event(_error_type_for(exc), str(exc)), event="error"
        )
        return

    yield format_sse_event(content_block_stop_event(0), event="content_block_stop")
    yield format_sse_event(
        message_delta_event(
            stop_reason="end_turn",
            output_tokens=max(1, total_chars // 4) if total_chars else 0,
        ),
        event="message_delta",
    )
    yield format_sse_event(message_stop_event(), event="message_stop")


async def stream_response_events(
    response: MessagesResponse,
    *,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    include_ping: bool = False,
) -> AsyncIterator[str]:
    """Async-stream a completed response as Anthropic SSE events.

    Failures mid-stream (e.g. a broken upstream object once the live
    Arena client is wired in — Phase 7/8) are reported as a protocol
    ``error`` event instead of a dropped connection, since the HTTP
    status line has already been sent by then.
    """
    try:
        for event in iter_stream_events(
            response, chunk_size=chunk_size, include_ping=include_ping
        ):
            yield event
    except Exception as exc:  # noqa: BLE001 - must not drop the stream silently
        logger.exception("Streaming failed mid-response")
        yield format_sse_event(
            error_event("internal_error", str(exc)), event="error"
        )
