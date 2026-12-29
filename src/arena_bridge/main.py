"""FastAPI application factory (Phase 8).

``create_app(config, arena_client=...)`` builds the gateway app with
its config + Arena gateway attached to ``app.state``.  The module-level
``app`` keeps the classic uvicorn target working::

    uvicorn arena_bridge.main:app --host 127.0.0.1 --port 8787

The Typer CLI lives in :mod:`arena_bridge.cli` (entry point
``arena-bridge``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .arena.client import ArenaClient
from .config import BridgeConfig
from .server.gateway import ArenaGateway
from .server.routes import router as api_router


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    gateway = getattr(app.state, "gateway", None)
    if gateway is not None:
        await gateway.aclose()


def create_app(
    config: BridgeConfig | None = None,
    *,
    arena_client: ArenaClient | None = None,
) -> FastAPI:
    """Build the gateway app.  ``arena_client`` is injectable for tests."""
    cfg = config or BridgeConfig()
    app = FastAPI(
        title="arena-agent-bridge",
        version="0.1.0",
        description="Anthropic-compatible gateway backed by LM Arena",
        lifespan=_lifespan,
    )
    app.state.config = cfg
    app.state.gateway = ArenaGateway(cfg, arena_client=arena_client)
    app.include_router(api_router)
    return app


app = create_app()
