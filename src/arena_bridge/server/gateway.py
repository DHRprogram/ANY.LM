"""Gateway service — request → Arena (live) or echo simulation (Phase 8).

The route layer stays thin: it parses/validates the Anthropic request,
checks the optional local API key, then delegates here.

Modes (``BridgeConfig.gateway_mode``):

* ``auto`` — live when a valid Arena session **and** a resolvable
  model id are available, echo simulation otherwise (dev without an
  Arena account still works end-to-end);
* ``live`` — always call Arena; configuration problems raise
  :class:`GatewayUnavailable` *before* any response is sent;
* ``echo`` — never call Arena (tests/development).

Live completions run the Arena output through the Phase 4 tool-call
parser (only when tools were supplied — the Phase 5 lesson: never
harvest tool calls from text that isn't fresh model output).  Live
*streaming* passes text deltas straight through for plain-text
answers.  For tool turns it streams *speculatively*: prose deltas are
emitted immediately, but anything that could be the start of a tool
call (a code fence, a bare ``{"tool_calls"`` object, a ``<tool_call>``
tag) is held back until the full output is parsed — so tool JSON
never leaks to the client as text, while prose still streams live.

Post-v1: images from the latest user turn are forwarded to Arena as
payload attachments (transcript history keeps ``[image]``
placeholders).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..arena.client import (
    ArenaAuthError,
    ArenaClient,
    ArenaConnectionError,
    ArenaError,
    ArenaRateLimitError,
)
from ..arena.models import resolve_model_id
from ..config import BridgeConfig
from ..translator import (
    build_arena_prompt_from_request,
    extract_last_user_text,
    parse_tool_calls_from_text,
)
from ..utils.logging import log_event
from .schemas import (
    MessagesRequest,
    MessagesResponse,
    ResponseTextBlock,
    ResponseToolUseBlock,
    Usage,
)
from .sse import (
    chunk_text,
    content_block_start_event,
    content_block_stop_event,
    error_event,
    format_sse_event,
    input_json_delta_event,
    message_delta_event,
    message_start_event,
    message_stop_event,
    stream_response_events,
    stream_text_deltas,
    text_delta_event,
)

logger = logging.getLogger(__name__)

VALID_MODES = ("auto", "live", "echo")


class GatewayUnavailable(Exception):
    """Live mode was requested but cannot be served (config/session)."""


@dataclass(frozen=True)
class GatewayPlan:
    mode: str  # "live" | "echo"
    prompt: str
    model_id: str | None
    requested_model: str
    attachments: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


def anthropic_error_for(exc: BaseException) -> tuple[int, str]:
    """Map an Arena failure to (HTTP status, Anthropic error type)."""
    if isinstance(exc, ArenaAuthError):
        return 401, "authentication_error"
    if isinstance(exc, ArenaRateLimitError):
        return 429, "rate_limit_error"
    if isinstance(exc, ArenaConnectionError):
        return 502, "api_error"
    return 500, "api_error"


# ── Image forwarding (post-v1) ──────────────────────────────────────

MAX_IMAGES_PER_REQUEST = 4
_MAX_IMAGE_B64_CHARS = 15_000_000  # ~11 MB decoded; guard against prompt blowup


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _image_attachment(block: Any) -> dict[str, Any] | None:
    """Convert an Anthropic image block to an Arena attachment dict."""
    if _get(block, "type") != "image":
        return None
    source = _get(block, "source") or {}
    source_type = _get(source, "type")
    if source_type == "base64":
        data = _get(source, "data")
        if not isinstance(data, str) or not data or len(data) > _MAX_IMAGE_B64_CHARS:
            return None
        media_type = _get(source, "media_type") or "image/png"
        return {
            "type": "image",
            "mediaType": media_type,
            "url": f"data:{media_type};base64,{data}",
        }
    if source_type == "url":
        url = _get(source, "url")
        if isinstance(url, str) and url:
            return {"type": "image", "url": url}
        return None
    # Non-standard shapes: a direct url field is still forwardable.
    url = _get(block, "url")
    if isinstance(url, str) and url:
        return {"type": "image", "url": url}
    return None


def extract_latest_user_images(messages: Any) -> list[dict[str, Any]]:
    """Attachments from the most recent user turn (incl. tool results).

    Only the latest user turn is mined: earlier images were already
    "seen" in their turns, and re-sending every historical image on
    each stateless Arena request would duplicate large payloads.
    Capped at :data:`MAX_IMAGES_PER_REQUEST`.
    """
    for message in reversed(list(messages or [])):
        if str(_get(message, "role", "")).lower() != "user":
            continue
        content = _get(message, "content", [])
        blocks = list(content) if isinstance(content, (list, tuple)) else [content]
        found: list[dict[str, Any]] = []
        for block in blocks:
            attachment = _image_attachment(block)
            if attachment is not None:
                found.append(attachment)
                continue
            if _get(block, "type") == "tool_result":
                result_content = _get(block, "content", [])
                if isinstance(result_content, (list, tuple)):
                    for sub in result_content:
                        sub_attachment = _image_attachment(sub)
                        if sub_attachment is not None:
                            found.append(sub_attachment)
            if len(found) >= MAX_IMAGES_PER_REQUEST:
                return found[:MAX_IMAGES_PER_REQUEST]
        return found[:MAX_IMAGES_PER_REQUEST]
    return []


# ── Speculative streaming holdback (post-v1) ────────────────────────

_TOOLCALL_MARKERS = ("```", "<tool_call>")
_BARE_TOOLCALL_PREFIX = '{"tool_calls"'


def _could_be_bare_toolcall(tail: str) -> bool:
    """True if ``tail`` (starting at a ``{``) could still become a
    ``{"tool_calls": ...}`` object (whitespace-insensitive)."""
    compact = re.sub(r"\s+", "", tail)
    return (
        compact == ""
        or _BARE_TOOLCALL_PREFIX.startswith(compact)
        or compact.startswith(_BARE_TOOLCALL_PREFIX)
    )


def _safe_prefix_len(text: str) -> int:
    """Length of the prefix of ``text`` safe to emit as prose right now.

    Everything from the first potential tool-call start onward is
    held: code fences, ``<tool_call>`` tags (including markers split
    across deltas), and line-start ``{`` that could still grow into
    a bare ``{"tool_calls"}`` object.
    """
    candidates: list[int] = []
    for marker in _TOOLCALL_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            candidates.append(idx)
        # Marker split across deltas: text ends with a prefix of it.
        for k in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:k]):
                candidates.append(len(text) - k)
                break
    # Bare JSON at line start.
    start = 0
    while True:
        idx = text.find("{", start)
        if idx < 0:
            break
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip() == "" and _could_be_bare_toolcall(text[idx:]):
            candidates.append(idx)
        start = idx + 1
    return min(candidates) if candidates else len(text)


class ArenaGateway:
    """Holds config + a (singleton) Arena client; serves completions."""

    def __init__(
        self,
        config: BridgeConfig | None = None,
        *,
        arena_client: ArenaClient | None = None,
    ) -> None:
        self.config = config or BridgeConfig()
        self._client = arena_client or self._build_client()

    # ── client plumbing ─────────────────────────────────────────────

    def _build_client(self) -> ArenaClient:
        cfg = self.config
        return ArenaClient(
            session_path=cfg.session_path or None,
            max_attempts=cfg.retry_max_attempts,
            retry_base_delay=cfg.retry_base_delay,
            retry_max_delay=cfg.retry_max_delay,
        )

    @property
    def client(self) -> ArenaClient:
        return self._client

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()

    # ── planning ────────────────────────────────────────────────────

    async def prepare(self, body: MessagesRequest) -> GatewayPlan:
        """Resolve mode/model and build the Arena prompt for a request."""
        cfg = self.config
        prompt = build_arena_prompt_from_request(body, max_chars=cfg.max_prompt_chars)
        attachments = tuple(extract_latest_user_images(body.messages))
        mode = (cfg.gateway_mode or "auto").lower()

        if mode not in VALID_MODES:
            raise GatewayUnavailable(
                f"Invalid gateway mode {mode!r} (expected one of {VALID_MODES})"
            )
        if mode == "echo":
            return GatewayPlan("echo", prompt, None, body.model, attachments)

        model_id = resolve_model_id(body.model, cfg)
        session_ok = await self._client.has_valid_session()

        if mode == "live":
            if not model_id:
                raise GatewayUnavailable(
                    "No Arena model configured: set arena.default_model_id "
                    "in config, add models.json, or pass a model UUID"
                )
            if not session_ok:
                raise GatewayUnavailable(
                    "Not authenticated: run `arena-bridge login` first"
                )
            log_event(logger, logging.DEBUG, "gateway_plan", mode="live", model_configured=True, attachment_count=len(attachments))
            return GatewayPlan("live", prompt, model_id, body.model, attachments)

        # auto
        if model_id and session_ok:
            log_event(logger, logging.DEBUG, "gateway_plan", mode="live", model_configured=True, attachment_count=len(attachments))
            return GatewayPlan("live", prompt, model_id, body.model, attachments)
        log_event(
            logger, logging.DEBUG, "gateway_plan", mode="echo",
            model_configured=model_id is not None, session_valid=session_ok,
            attachment_count=len(attachments),
        )
        return GatewayPlan("echo", prompt, model_id, body.model, attachments)

    # ── completion building ─────────────────────────────────────────

    def _response_from_output(
        self,
        body: MessagesRequest,
        prompt: str,
        model_output: str,
        *,
        parse_tools: bool,
    ) -> MessagesResponse:
        if parse_tools:
            tool_calls, remaining_text = parse_tool_calls_from_text(model_output)
        else:
            tool_calls, remaining_text = [], model_output

        content_blocks: list[ResponseTextBlock | ResponseToolUseBlock] = []
        if remaining_text:
            content_blocks.append(ResponseTextBlock(text=remaining_text))
        content_blocks.extend(tool_calls)

        return MessagesResponse(
            id=f"msg_{uuid.uuid4().hex[:24]}",
            content=content_blocks,
            model=body.model,
            stop_reason="tool_use" if tool_calls else "end_turn",
            usage=Usage(
                # Arena reports no token usage; estimate as before.
                input_tokens=_estimate_tokens(prompt),
                output_tokens=_estimate_tokens(model_output),
            ),
        )

    def _echo_response(self, body: MessagesRequest, prompt: str) -> MessagesResponse:
        """Synthetic completion (pre-Phase 8 behaviour, kept for echo mode)."""
        if body.tools:
            first_tool = body.tools[0]
            query_text = extract_last_user_text(body.messages) or prompt
            model_output = (
                f"I'll use {first_tool.name} to help with that.\n\n"
                f"```json\n"
                f'{{"tool_calls": [{{"name": "{first_tool.name}", '
                f'"arguments": {{"query": {json.dumps(query_text, ensure_ascii=False)}}}}}]}}\n'
                f"```\n"
            )
        else:
            model_output = f"[echo] {prompt}"
        # Parse only the simulated call in the tools branch — in the
        # plain echo branch the output is the transcript itself and
        # parsing would resurrect historical tool_use blocks.
        return self._response_from_output(
            body, prompt, model_output, parse_tools=bool(body.tools)
        )

    # ── serving ─────────────────────────────────────────────────────

    async def complete(self, body: MessagesRequest, plan: GatewayPlan) -> MessagesResponse:
        """Full (non-streamed) completion for a prepared request."""
        if plan.mode == "echo":
            return self._echo_response(body, plan.prompt)
        assert plan.model_id is not None
        output = await self._client.send_message(
            plan.prompt,
            plan.model_id,
            attachments=list(plan.attachments) or None,
        )
        return self._response_from_output(
            body, plan.prompt, output, parse_tools=bool(body.tools)
        )

    async def _stream_live_tools(
        self, body: MessagesRequest, plan: GatewayPlan
    ) -> AsyncIterator[str]:
        """Speculative streaming for live tool turns (post-v1).

        Prose deltas are emitted as soon as they are known not to be
        part of a tool call; everything from the first potential
        tool-call marker onward is held until the stream ends and the
        full output is parsed.  Held-back non-tool text (e.g. an
        innocent code fence) is flushed at the end, so the client's
        reconstructed text matches the buffered parse.
        """
        assert plan.model_id is not None
        yield format_sse_event(
            message_start_event(
                message_id=f"msg_{uuid.uuid4().hex[:24]}",
                model=body.model,
                input_tokens=_estimate_tokens(plan.prompt),
            ),
            event="message_start",
        )

        buffer_all = ""
        pending = ""   # received but not yet emitted (held back)
        emitted = ""   # text already sent as text_delta events
        text_started = False
        next_index = 0

        try:
            async for delta in self._client.send_message_stream(
                plan.prompt,
                plan.model_id,
                attachments=list(plan.attachments) or None,
            ):
                if not delta:
                    continue
                buffer_all += delta
                pending += delta
                safe = _safe_prefix_len(pending)
                if safe > 0:
                    if not text_started:
                        yield format_sse_event(
                            content_block_start_event(0, ResponseTextBlock(text="")),
                            event="content_block_start",
                        )
                        text_started = True
                        next_index = 1
                    chunk, pending = pending[:safe], pending[safe:]
                    emitted += chunk
                    yield format_sse_event(
                        text_delta_event(0, chunk), event="content_block_delta"
                    )
        except ArenaError as exc:
            _, error_type = anthropic_error_for(exc)
            yield format_sse_event(error_event(error_type, str(exc)), event="error")
            return

        tool_calls, remaining = parse_tool_calls_from_text(buffer_all)

        if tool_calls:
            # Flush whatever part of the parsed plain text hasn't been
            # emitted yet (post-tool text, innocent held-back fences).
            flush = ""
            if remaining.startswith(emitted):
                flush = remaining[len(emitted):]
            elif emitted and remaining.startswith(emitted.strip()):
                flush = remaining[len(emitted.strip()):]
            elif not emitted:
                flush = remaining
            if flush:
                if not text_started:
                    yield format_sse_event(
                        content_block_start_event(0, ResponseTextBlock(text="")),
                        event="content_block_start",
                    )
                    text_started = True
                    next_index = 1
                yield format_sse_event(
                    text_delta_event(0, flush), event="content_block_delta"
                )
            if text_started:
                yield format_sse_event(
                    content_block_stop_event(0), event="content_block_stop"
                )
            for tool_call in tool_calls:
                idx = next_index
                next_index += 1
                yield format_sse_event(
                    content_block_start_event(idx, tool_call),
                    event="content_block_start",
                )
                partial = json.dumps(
                    tool_call.input, ensure_ascii=False, separators=(",", ":")
                )
                for piece in chunk_text(partial):
                    yield format_sse_event(
                        input_json_delta_event(idx, piece),
                        event="content_block_delta",
                    )
                yield format_sse_event(
                    content_block_stop_event(idx), event="content_block_stop"
                )
            yield format_sse_event(
                message_delta_event(
                    stop_reason="tool_use",
                    output_tokens=_estimate_tokens(buffer_all),
                ),
                event="message_delta",
            )
            yield format_sse_event(message_stop_event(), event="message_stop")
            return

        # No tool calls: flush everything held back.
        if pending:
            if not text_started:
                yield format_sse_event(
                    content_block_start_event(0, ResponseTextBlock(text="")),
                    event="content_block_start",
                )
                text_started = True
            yield format_sse_event(
                text_delta_event(0, pending), event="content_block_delta"
            )
            emitted += pending
        if text_started:
            yield format_sse_event(
                content_block_stop_event(0), event="content_block_stop"
            )
        yield format_sse_event(
            message_delta_event(
                stop_reason="end_turn",
                output_tokens=_estimate_tokens(buffer_all) if buffer_all else 0,
            ),
            event="message_delta",
        )
        yield format_sse_event(message_stop_event(), event="message_stop")

    async def stream_sse(
        self, body: MessagesRequest, plan: GatewayPlan
    ) -> AsyncIterator[str]:
        """SSE frames for a prepared request.

        * live + no tools → true token passthrough;
        * live + tools → speculative streaming (prose live, tool
          calls held back and emitted structured at the end);
        * echo → Phase 6 emitter over the simulated completion.
        """
        try:
            if plan.mode == "live" and not body.tools:
                assert plan.model_id is not None
                deltas = self._client.send_message_stream(
                    plan.prompt,
                    plan.model_id,
                    attachments=list(plan.attachments) or None,
                )
                async for frame in stream_text_deltas(
                    deltas,
                    model=body.model,
                    input_tokens=_estimate_tokens(plan.prompt),
                ):
                    yield frame
                return

            if plan.mode == "live":
                async for frame in self._stream_live_tools(body, plan):
                    yield frame
                return

            response = self._echo_response(body, plan.prompt)
            async for frame in stream_response_events(response):
                yield frame
        except ArenaError as exc:
            _, error_type = anthropic_error_for(exc)
            yield format_sse_event(error_event(error_type, str(exc)), event="error")
