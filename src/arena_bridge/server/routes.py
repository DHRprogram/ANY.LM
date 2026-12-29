"""FastAPI route handlers — Phases 1+3+4+5+6+7+8.

Behaviour:
  * ``GET /health`` → ``{"status": "ok"}``
  * ``POST /v1/messages`` → Anthropic-compatible completion.
      Phase 8: served by :class:`~arena_bridge.server.gateway.ArenaGateway`
      — live Arena inference when configured/authenticated, echo
      simulation otherwise (``gateway_mode`` in config).  Streaming
      (``stream: true``) emits Anthropic SSE events; live text answers
      stream token-by-token, tool turns are collected and emitted
      structured.  Optional ``api_key`` config requires a matching
      ``x-api-key``/``Authorization: Bearer`` header.
"""

from __future__ import annotations

import logging
import secrets
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..arena.client import ArenaError
from ..config import BridgeConfig
from ..utils.logging import log_event
from .gateway import ArenaGateway, GatewayUnavailable, anthropic_error_for
from .schemas import MessagesRequest

logger = logging.getLogger(__name__)

router = APIRouter()


def _error_body(error_type: str, message: str) -> dict:
    return {"type": "error", "error": {"type": error_type, "message": message}}


def _gateway(request: Request) -> ArenaGateway:
    gateway = getattr(request.app.state, "gateway", None)
    if gateway is None:  # router mounted without create_app()
        gateway = ArenaGateway(BridgeConfig())
        request.app.state.gateway = gateway
    return gateway


def _presented_api_key(request: Request) -> str:
    presented = request.headers.get("x-api-key", "") or ""
    authorization = request.headers.get("authorization", "") or ""
    if authorization.lower().startswith("bearer "):
        presented = authorization[len("bearer "):].strip() or presented
    return presented


def _is_authorized(request: Request, config: BridgeConfig) -> bool:
    if not config.api_key:
        return True
    presented = _presented_api_key(request)
    return bool(presented) and secrets.compare_digest(presented, config.api_key)


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.post("/v1/messages")
async def create_message(request: Request) -> Response:
    """Anthropic-compatible ``POST /v1/messages`` (JSON or SSE stream)."""
    started = time.perf_counter()
    gateway = _gateway(request)
    config = gateway.config

    if not _is_authorized(request, config):
        log_event(logger, logging.WARNING, "message_unauthorized")
        return JSONResponse(
            status_code=401,
            content=_error_body("authentication_error", "Invalid API key"),
        )

    raw_body = await request.json()
    body = MessagesRequest.model_validate(raw_body)

    # Metadata only — never log message/prompt content (Phase 7).
    log_event(
        logger, logging.INFO, "message_request",
        model=body.model,
        stream=body.stream,
        message_count=len(body.messages),
        tool_count=len(body.tools),
    )

    try:
        plan = await gateway.prepare(body)
    except GatewayUnavailable as exc:
        log_event(
            logger, logging.WARNING, "gateway_unavailable",
            reason=str(exc), gateway_mode=config.gateway_mode,
        )
        return JSONResponse(
            status_code=503, content=_error_body("api_error", str(exc))
        )

    if body.stream:
        log_event(logger, logging.INFO, "message_streaming", gateway_mode=plan.mode)
        return StreamingResponse(
            gateway.stream_sse(body, plan),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        response = await gateway.complete(body, plan)
    except ArenaError as exc:
        status, error_type = anthropic_error_for(exc)
        log_event(
            logger, logging.WARNING, "arena_error",
            error_type=error_type, status=status,
            exc_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=status, content=_error_body(error_type, str(exc))
        )

    log_event(
        logger, logging.INFO, "message_response",
        model=body.model,
        stream=body.stream,
        gateway_mode=plan.mode,
        stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return JSONResponse(content=response.model_dump(exclude_none=True))
