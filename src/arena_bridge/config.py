"""Configuration loader — Phase 1 stub.

Reads ~/.config/arena-bridge/config.toml when it exists.
Returns sensible defaults otherwise so the server can start
without any config file during development.
"""

from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass, field

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib  # type: ignore[import]
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]


DEFAULT_CONFIG_PATH = pathlib.Path.home() / ".config" / "arena-bridge" / "config.toml"


@dataclass
class BridgeConfig:
    """Top-level configuration for the bridge."""

    host: str = "127.0.0.1"
    port: int = 8787
    arena_base_url: str = "https://arena.ai"
    session_path: str = ""
    log_level: str = "info"
    log_format: str = "text"
    max_prompt_chars: int = 100_000
    default_model_id: str = ""
    gateway_mode: str = "auto"
    models_path: str = ""
    api_key: str = ""
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 120.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: pathlib.Path | None = None) -> "BridgeConfig":
        """Load config from TOML file, falling back to defaults."""
        cfg_path = path or DEFAULT_CONFIG_PATH
        if cfg_path.exists():
            with open(cfg_path, "rb") as f:
                data = tomllib.load(f)
            server = data.get("server", {})
            arena = data.get("arena", {})
            retry = data.get("retry", {})
            logging_cfg = data.get("logging", {})
            return cls(
                host=server.get("host", cls.host),
                port=server.get("port", cls.port),
                arena_base_url=arena.get("base_url", cls.arena_base_url),
                session_path=arena.get("session_path", cls.session_path),
                default_model_id=arena.get("default_model_id", cls.default_model_id),
                gateway_mode=arena.get("mode", cls.gateway_mode),
                models_path=arena.get("models_path", cls.models_path),
                api_key=server.get("api_key", cls.api_key),
                log_level=logging_cfg.get(
                    "level", data.get("log_level", cls.log_level)
                ),
                log_format=logging_cfg.get("format", cls.log_format),
                retry_max_attempts=retry.get("max_attempts", cls.retry_max_attempts),
                retry_base_delay=retry.get("base_delay", cls.retry_base_delay),
                retry_max_delay=retry.get("max_delay", cls.retry_max_delay),
                max_prompt_chars=data.get("max_prompt_chars", cls.max_prompt_chars),
                extra=data,
            )
        return cls()
