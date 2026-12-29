"""Typer CLI — ``arena-bridge`` entry point (Phase 8).

Commands:
  * ``arena-bridge start``   run the gateway (config-aware)
  * ``arena-bridge login``   browser login to LM Arena, persist session
  * ``arena-bridge models``  list configured Arena models
  * ``arena-bridge doctor``  diagnose config/session/models/port

Environment overrides: ``ARENA_BRIDGE_API_KEY``, ``ARENA_BRIDGE_MODE``,
``ARENA_BRIDGE_LOG_LEVEL``, ``ARENA_BRIDGE_LOG_FORMAT``.
"""

from __future__ import annotations

import asyncio
import os
import pathlib

import typer

from .arena.client import ArenaClient
from .arena.models import ModelInfo, fetch_live_models, list_models, registry_path_for
from .arena.session import load_session
from .config import BridgeConfig
from .doctor import doctor_failed, run_doctor
from .main import create_app
from .utils.logging import setup_logging

app_typer = typer.Typer(name="arena-bridge", help="Arena ↔ Anthropic bridge gateway")


def _load_config(config: str | None = None) -> BridgeConfig:
    cfg = BridgeConfig.load(pathlib.Path(config).expanduser() if config else None)
    if os.environ.get("ARENA_BRIDGE_API_KEY"):
        cfg.api_key = os.environ["ARENA_BRIDGE_API_KEY"]
    if os.environ.get("ARENA_BRIDGE_MODE"):
        cfg.gateway_mode = os.environ["ARENA_BRIDGE_MODE"]
    return cfg


def _build_client(cfg: BridgeConfig) -> ArenaClient:
    return ArenaClient(
        session_path=cfg.session_path or None,
        max_attempts=cfg.retry_max_attempts,
        retry_base_delay=cfg.retry_base_delay,
        retry_max_delay=cfg.retry_max_delay,
    )


@app_typer.command()
def start(
    host: str | None = typer.Option(None, help="Bind host (default: config)"),
    port: int | None = typer.Option(None, help="Bind port (default: config)"),
    config: str | None = typer.Option(None, "--config", help="Config TOML path"),
) -> None:
    """Start the gateway server."""
    import uvicorn

    cfg = _load_config(config)
    setup_logging(
        level=os.environ.get("ARENA_BRIDGE_LOG_LEVEL", cfg.log_level),
        json_format=(
            os.environ.get("ARENA_BRIDGE_LOG_FORMAT", cfg.log_format).lower() == "json"
        ),
    )
    eff_host = host or cfg.host
    eff_port = port if port is not None else cfg.port
    typer.echo(
        f"Starting arena-bridge on {eff_host}:{eff_port} "
        f"(mode={cfg.gateway_mode}, model={cfg.default_model_id or 'unset'})"
    )
    uvicorn.run(create_app(cfg), host=eff_host, port=eff_port, log_level="info")


@app_typer.command()
def login(
    headless: bool = typer.Option(False, "--headless", help="Run browser headless"),
    config: str | None = typer.Option(None, "--config", help="Config TOML path"),
) -> None:
    """Log in to LM Arena in a browser and persist the session."""
    cfg = _load_config(config)

    async def _run_login():
        client = _build_client(cfg)
        try:
            return await client.login(headless=headless)
        finally:
            await client.close()

    session = asyncio.run(_run_login())
    if session.is_valid:
        typer.echo("Login successful — session saved.")
    else:
        typer.echo("Login failed — no session captured.", err=True)
        raise typer.Exit(code=1)


def _print_models(infos: list[ModelInfo], cfg: BridgeConfig) -> None:
    for info in infos:
        marker = " (default)" if cfg.default_model_id and info.id == cfg.default_model_id else ""
        typer.echo(f"{info.name}\t{info.id}\t{info.modality}{marker}")


@app_typer.command()
def models(
    config: str | None = typer.Option(None, "--config", help="Config TOML path"),
    refresh: bool = typer.Option(
        False, "--refresh", help="Scrape the live Arena model list into the registry"
    ),
) -> None:
    """List configured Arena models (registry + default)."""
    cfg = _load_config(config)

    if refresh:
        import json

        session = load_session(
            pathlib.Path(cfg.session_path).expanduser() if cfg.session_path else None
        )
        try:
            discovered = asyncio.run(
                fetch_live_models(session, cfg.arena_base_url)
            )
        except Exception as exc:  # noqa: BLE001 - CLI reports and exits
            typer.echo(f"Model discovery failed: {exc}", err=True)
            raise typer.Exit(code=1)

        registry_path = registry_path_for(cfg)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(
            json.dumps(
                {
                    "models": [
                        {"id": m.id, "name": m.name, "modality": m.modality}
                        for m in discovered
                    ]
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        typer.echo(f"Discovered {len(discovered)} model(s); wrote {registry_path}")
        _print_models(list_models(cfg), cfg)
        return

    infos = list_models(cfg)
    if not infos:
        typer.echo(
            "No Arena models configured. Set arena.default_model_id in your "
            "config or add ~/.config/arena-bridge/models.json.",
            err=True,
        )
        raise typer.Exit(code=1)
    _print_models(infos, cfg)


@app_typer.command()
def doctor(
    config: str | None = typer.Option(None, "--config", help="Config TOML path"),
    probe: bool = typer.Option(False, "--probe", help="Also send one tiny live prompt"),
) -> None:
    """Diagnose config, session, models and the bind address."""
    cfg = _load_config(config)
    cfg_path = pathlib.Path(config).expanduser() if config else None
    checks = asyncio.run(run_doctor(cfg, config_path=cfg_path, probe=probe))
    symbols = {"ok": "✓", "warn": "⚠", "fail": "✗"}
    for check in checks:
        typer.echo(f"{symbols.get(check.status, '?')} {check.name}: {check.detail}")
    if doctor_failed(checks):
        raise typer.Exit(code=1)
