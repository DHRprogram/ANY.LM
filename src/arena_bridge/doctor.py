"""``arena-bridge doctor`` diagnostics (Phase 8).

A fixed battery of offline checks (config file, session, models,
Playwright availability, port bindability, security posture) plus an
optional ``--probe`` that sends one tiny live prompt to Arena.
Returns :class:`CheckResult` rows; the CLI prints them and exits
non-zero when any check failed.
"""

from __future__ import annotations

import importlib.util
import logging
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arena.client import ArenaClient
from .arena.models import list_models, registry_path_for, resolve_model_id
from .arena.session import load_session
from .config import DEFAULT_CONFIG_PATH, BridgeConfig
from .utils.logging import log_event

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str


def doctor_failed(checks: list[CheckResult]) -> bool:
    return any(c.status == "fail" for c in checks)


def _build_client(config: BridgeConfig) -> ArenaClient:
    return ArenaClient(
        session_path=config.session_path or None,
        max_attempts=config.retry_max_attempts,
        retry_base_delay=config.retry_base_delay,
        retry_max_delay=config.retry_max_delay,
    )


def _port_bindable(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


async def run_doctor(
    config: BridgeConfig,
    *,
    config_path: Path | None = None,
    probe: bool = False,
    arena_client: Any = None,
) -> list[CheckResult]:
    """Run all checks.  ``arena_client`` is injectable for the probe."""
    checks: list[CheckResult] = []
    mode = (config.gateway_mode or "auto").lower()

    cfg_path = config_path or DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        checks.append(CheckResult("config file", "ok", str(cfg_path)))
    else:
        checks.append(
            CheckResult("config file", "warn", f"{cfg_path} not found — using defaults")
        )

    if mode in ("auto", "live", "echo"):
        checks.append(CheckResult("gateway mode", "ok", mode))
    else:
        checks.append(
            CheckResult("gateway mode", "fail", f"invalid mode {mode!r} (auto|live|echo)")
        )

    checks.append(
        CheckResult(
            "python version",
            "ok" if sys.version_info >= (3, 11) else "fail",
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        )
    )

    # Security posture: a non-loopback bind without an API key is a fail.
    if config.host in _LOOPBACK_HOSTS:
        checks.append(
            CheckResult(
                "api key",
                "ok" if config.api_key else "warn",
                "set (local auth on)" if config.api_key else "not set (loopback bind)",
            )
        )
    else:
        checks.append(
            CheckResult(
                "api key",
                "ok" if config.api_key else "fail",
                "set" if config.api_key else f"not set but host {config.host} is exposed",
            )
        )

    # Session
    session_path = (
        Path(config.session_path).expanduser() if config.session_path else None
    )
    session = load_session(session_path)
    if session.is_valid:
        checks.append(CheckResult("arena session", "ok", f"logged in ({session_path or 'default path'})"))
    else:
        checks.append(
            CheckResult("arena session", "fail", "no valid session — run `arena-bridge login`")
        )

    # Models
    models = list_models(config)
    model_id = resolve_model_id("default", config) if config.default_model_id else None
    if models:
        checks.append(
            CheckResult(
                "arena models", "ok",
                f"{len(models)} configured (registry: {registry_path_for(config)})",
            )
        )
    else:
        checks.append(
            CheckResult(
                "arena models",
                "warn" if mode == "echo" else "fail",
                "none configured — set arena.default_model_id or models.json",
            )
        )

    # Playwright (only needed for the interactive login command)
    if importlib.util.find_spec("playwright") is not None:
        checks.append(CheckResult("playwright", "ok", "installed"))
    else:
        checks.append(
            CheckResult("playwright", "warn", "not installed — `arena-bridge login` unavailable")
        )

    # Port
    if _port_bindable(config.host, config.port):
        checks.append(CheckResult("bind address", "ok", f"{config.host}:{config.port} free"))
    else:
        checks.append(
            CheckResult(
                "bind address", "warn",
                f"{config.host}:{config.port} in use (server already running?)",
            )
        )

    # Optional live probe: one tiny real prompt.
    if probe:
        if not session.is_valid or not model_id:
            checks.append(
                CheckResult("live probe", "warn", "skipped — session/model unavailable")
            )
        else:
            client = arena_client or _build_client(config)
            owns_client = arena_client is None
            try:
                reply = await client.send_message("Reply with OK", model_id)
                checks.append(
                    CheckResult("live probe", "ok", f"Arena replied ({len(reply)} chars)")
                )
            except Exception as exc:  # noqa: BLE001 - doctor reports, never crashes
                checks.append(
                    CheckResult("live probe", "fail", f"{type(exc).__name__}: {exc}")
                )
            finally:
                if owns_client:
                    close = getattr(client, "close", None)
                    if close is not None:
                        await close()
            log_event(logger, logging.INFO, "doctor_probe_done", probe=True)

    return checks
