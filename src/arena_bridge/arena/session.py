"""Session / cookie persistence for LM Arena.

Handles the chunked ``arena-auth-prod-v1.0`` + ``.1`` cookies and the
``cf_clearance`` token.  Cookies are persisted to a JSON file so the
user only has to log in once per session lifetime.
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_SESSION_PATH = (
    pathlib.Path.home() / ".config" / "arena-bridge" / "session.json"
)


@dataclass
class ArenaSession:
    """Holds the cookies/tokens needed to talk to Arena."""

    # arena-auth-prod-v1 split into chunks
    auth_chunk_0: str = ""
    auth_chunk_1: str = ""

    # Cloudflare clearance
    cf_clearance: str = ""

    # Deployment ID captured from the Arena page (data-dpl-id)
    deployment_id: str = ""

    # Raw extras (other cookies we might need later)
    extra_cookies: dict[str, str] = field(default_factory=dict)

    # ── Serialisation ───────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArenaSession":
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        known = {k: v for k, v in data.items() if k in known_fields}
        return cls(**known)

    # ── Cookie header construction ──────────────────────────────────

    @property
    def auth_token(self) -> str:
        """Reassembled auth cookie value (chunk 0 + chunk 1)."""
        return self.auth_chunk_0 + self.auth_chunk_1

    @auth_token.setter
    def auth_token(self, value: str) -> None:
        """Store a combined token, splitting it evenly into two chunks.

        Arena splits at roughly the midpoint; we split in half which
        is good enough for round-tripping.
        """
        mid = len(value) // 2
        self.auth_chunk_0 = value[:mid]
        self.auth_chunk_1 = value[mid:]

    @property
    def cookie_header(self) -> str:
        """Build the ``Cookie:`` header value."""
        parts: list[str] = []
        if self.auth_chunk_0:
            parts.append(f"arena-auth-prod-v1.0={self.auth_chunk_0}")
        if self.auth_chunk_1:
            parts.append(f"arena-auth-prod-v1.1={self.auth_chunk_1}")
        if self.cf_clearance:
            parts.append(f"cf_clearance={self.cf_clearance}")
        for k, v in self.extra_cookies.items():
            parts.append(f"{k}={v}")
        return "; ".join(parts)

    @property
    def is_valid(self) -> bool:
        """Quick check that we have *some* auth material."""
        return bool(self.auth_chunk_0)

    # ── Parse cookies from a dict or header string ──────────────────

    def update_from_cookie_dict(self, cookies: dict[str, str]) -> bool:
        """Merge cookies into this session.  Returns True if anything changed.

        Used both for initial extraction and for Arena's rotated
        ``Set-Cookie`` values captured from responses (Phase 7).
        """
        changed = False
        for name, value in cookies.items():
            if name == "arena-auth-prod-v1.0":
                if self.auth_chunk_0 != value:
                    self.auth_chunk_0 = value
                    changed = True
            elif name == "arena-auth-prod-v1.1":
                if self.auth_chunk_1 != value:
                    self.auth_chunk_1 = value
                    changed = True
            elif name == "cf_clearance":
                if self.cf_clearance != value:
                    self.cf_clearance = value
                    changed = True
            else:
                if self.extra_cookies.get(name) != value:
                    self.extra_cookies[name] = value
                    changed = True
        return changed

    @classmethod
    def from_cookie_dict(cls, cookies: dict[str, str]) -> "ArenaSession":
        """Build a session from a ``{name: value}`` cookie dict."""
        session = cls()
        session.update_from_cookie_dict(cookies)
        return session

    @classmethod
    def from_cookie_header(cls, header: str) -> "ArenaSession":
        """Parse a raw ``Cookie: ...`` header string."""
        cookies: dict[str, str] = {}
        for pair in header.split(";"):
            pair = pair.strip()
            if "=" in pair:
                k, v = pair.split("=", 1)
                cookies[k.strip()] = v.strip()
        return cls.from_cookie_dict(cookies)


# ── File I/O ────────────────────────────────────────────────────────


def load_session(path: pathlib.Path | None = None) -> ArenaSession:
    """Load session from disk, returning an empty session if missing."""
    p = path or DEFAULT_SESSION_PATH
    if p.exists():
        try:
            data = json.loads(p.read_text())
            session = ArenaSession.from_dict(data)
            logger.info("Loaded session from %s (auth=%s)", p, session.is_valid)
            return session
        except Exception:
            logger.warning("Failed to load session from %s", p, exc_info=True)
    return ArenaSession()


def save_session(session: ArenaSession, path: pathlib.Path | None = None) -> None:
    """Persist session to disk."""
    p = path or DEFAULT_SESSION_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(session.to_dict(), indent=2))
    logger.info("Saved session to %s", p)
