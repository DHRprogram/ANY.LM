"""Arena model registry + model-id resolution (Phase 8).

Arena identifies models by UUID.  The bridge resolves the Anthropic
request's ``model`` field to an Arena model UUID by, in order:

1. the requested value itself, if it already is a UUID;
2. a name/alias in the local registry file (`models.json`);
3. the configured ``default_model_id``.

Registry file (default ``~/.config/arena-bridge/models.json``) accepts
either shape::

    {"models": [{"id": "<uuid>", "name": "Claude Sonnet", "modality": "chat"}]}
    {"claude-sonnet": "<uuid>", "gpt-5": "<uuid>"}

Post-v1: :func:`discover_models` scrapes the live Arena page for
model entries (best-effort — the page is a Next.js app whose embedded
data shapes change over time), and :func:`fetch_live_models` pulls
the page with the persisted session cookies.  ``arena-bridge models
--refresh`` writes the result into the registry file.
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MODELS_PATH = (
    pathlib.Path.home() / ".config" / "arena-bridge" / "models.json"
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def is_uuid_like(value: str | None) -> bool:
    return bool(value and _UUID_RE.match(value.strip()))


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    modality: str = "chat"


def registry_path_for(config: Any = None, path: pathlib.Path | str | None = None) -> pathlib.Path:
    """Resolve the registry path: explicit arg > config > default."""
    if path is not None:
        return pathlib.Path(path).expanduser()
    configured = getattr(config, "models_path", "") if config is not None else ""
    if configured:
        return pathlib.Path(configured).expanduser()
    return DEFAULT_MODELS_PATH


def load_model_infos(path: pathlib.Path | str | None = None) -> list[ModelInfo]:
    """Load registry entries; ``[]`` when missing/unreadable."""
    p = pathlib.Path(path).expanduser() if path is not None else DEFAULT_MODELS_PATH
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
    except Exception:
        logger.warning("Could not parse models registry at %s", p, exc_info=True)
        return []

    infos: list[ModelInfo] = []
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        for entry in data["models"]:
            if not isinstance(entry, dict):
                continue
            model_id = entry.get("id") or entry.get("uuid") or entry.get("model_id")
            if not model_id:
                continue
            name = entry.get("name") or entry.get("display") or str(model_id)
            infos.append(
                ModelInfo(
                    id=str(model_id),
                    name=str(name),
                    modality=str(entry.get("modality") or "chat"),
                )
            )
    elif isinstance(data, dict):
        # Alias mapping shape: {"alias": "<uuid>"}
        for name, model_id in data.items():
            if isinstance(model_id, str) and model_id:
                infos.append(ModelInfo(id=model_id, name=str(name)))
    else:
        logger.warning("Models registry at %s has unexpected shape", p)
    return infos


def list_models(config: Any = None, path: pathlib.Path | str | None = None) -> list[ModelInfo]:
    """Registry models, with the configured default included first if set."""
    infos = load_model_infos(registry_path_for(config, path))
    default_id = getattr(config, "default_model_id", "") if config is not None else ""
    if default_id and not any(m.id == default_id for m in infos):
        infos.insert(0, ModelInfo(id=default_id, name="default"))
    return infos


def resolve_model_id(
    requested: str | None,
    config: Any = None,
    path: pathlib.Path | str | None = None,
) -> str | None:
    """Resolve a request ``model`` value to an Arena model UUID (or None)."""
    if is_uuid_like(requested):
        return (requested or "").strip()

    infos = load_model_infos(registry_path_for(config, path))
    if requested:
        wanted = requested.strip()
        for info in infos:
            if info.name == wanted:
                return info.id
        lowered = wanted.lower()
        for info in infos:
            if info.name.lower() == lowered:
                return info.id

    default_id = getattr(config, "default_model_id", "") if config is not None else ""
    return default_id or None


# ── Live discovery (post-v1) ────────────────────────────────────────


class ModelDiscoveryError(RuntimeError):
    """Fetching or scraping the Arena model list failed."""


_UUID_PATTERN = (
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_ID_KEYS = ("id", "modelId", "model_id", "uuid")
_NAME_KEYS = ("displayName", "display_name", "name", "title", "label")
_MODALITIES = ("chat", "search", "image")


def _infer_modality(entry: dict[str, Any]) -> str:
    explicit = entry.get("modality")
    if isinstance(explicit, str) and explicit.lower() in _MODALITIES:
        return explicit.lower()
    output_caps = (
        entry.get("outputCapabilities")
        or entry.get("output_capabilities")
        or {}
    )
    if isinstance(output_caps, dict):
        if output_caps.get("web") and not output_caps.get("text"):
            return "search"
        if output_caps.get("image") and not output_caps.get("text"):
            return "image"
    return "chat"


def _model_info_from_entry(entry: Any) -> ModelInfo | None:
    """Recognise a dict as a model entry: UUID id + human name."""
    if not isinstance(entry, dict):
        return None
    model_id = None
    for key in _ID_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and is_uuid_like(value):
            model_id = value
            break
    if not model_id:
        return None
    name = None
    for key in _NAME_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip() and len(value.strip()) <= 100:
            name = value.strip()
            break
    if not name:
        return None
    return ModelInfo(id=model_id, name=name, modality=_infer_modality(entry))


def _walk_for_models(node: Any, found: dict[str, ModelInfo], depth: int = 0) -> None:
    if depth > 12:
        return
    if isinstance(node, dict):
        info = _model_info_from_entry(node)
        if info is not None and info.id not in found:
            found[info.id] = info
        for value in node.values():
            _walk_for_models(value, found, depth + 1)
    elif isinstance(node, list):
        for item in node:
            _walk_for_models(item, found, depth + 1)


_SCRIPT_RE = re.compile(r"<script[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_RSC_PUSH_RE = re.compile(r"""__next_f\.push\(\[1,"((?:\\.|[^"\\])*)"\]\)""")


def _json_blob_candidates(html: str) -> list[Any]:
    """Parseable JSON structures embedded in the page (best effort)."""
    candidates: list[Any] = []
    for script in _SCRIPT_RE.findall(html):
        text = script.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                candidates.append(json.loads(text))
            except (json.JSONDecodeError, ValueError):
                pass
    for chunk in _RSC_PUSH_RE.findall(html):
        try:
            decoded = json.loads(f'"{chunk}"')
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(decoded, str) and decoded.strip().startswith(("{", "[")):
            try:
                candidates.append(json.loads(decoded))
            except (json.JSONDecodeError, ValueError):
                pass
    return candidates


_NAME_IN_TEXT_RE = re.compile(
    r'"(?:displayName|display_name|name|title|label)"\s*:\s*"([^"\\]{1,100})"'
)
_MODALITY_IN_TEXT_RE = re.compile(r'"modality"\s*:\s*"(chat|search|image)"')


def _regex_scan_models(text: str, found: dict[str, ModelInfo]) -> None:
    """Fallback: pair each UUID with its nearest plausible name label."""
    unescaped = text.replace('\\"', '"')
    for match in re.finditer(_UUID_PATTERN, unescaped):
        model_id = match.group(0)
        if model_id in found:
            continue
        best_name: str | None = None
        best_distance: int | None = None
        for name_match in _NAME_IN_TEXT_RE.finditer(unescaped):
            distance = abs(name_match.start() - match.start())
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_name = name_match.group(1).strip()
        if not best_name or best_distance is None or best_distance > 1500:
            continue
        modality = "chat"
        modality_match = _MODALITY_IN_TEXT_RE.search(
            unescaped[max(0, match.start() - 200): match.end() + 200]
        )
        if modality_match:
            modality = modality_match.group(1)
        found[model_id] = ModelInfo(id=model_id, name=best_name, modality=modality)


def discover_models(html: str) -> list[ModelInfo]:
    """Scrape model entries from Arena page HTML (best effort).

    Layer 1 walks every parseable embedded JSON structure
    (``__NEXT_DATA__`` / script JSON / decoded RSC chunks) looking
    for dicts with a UUID id + a name.  Layer 2 (only if layer 1
    found nothing) pairs UUIDs with nearby name labels by regex —
    resilient to the fragmented JSON of RSC streams.  Results are
    de-duplicated by model id, first occurrence wins.
    """
    found: dict[str, ModelInfo] = {}
    for blob in _json_blob_candidates(html):
        _walk_for_models(blob, found)
    if not found:
        _regex_scan_models(html, found)
    return list(found.values())


async def fetch_live_models(
    session: Any = None,
    base_url: str = "https://arena.ai",
    *,
    timeout: float = 30.0,
) -> list[ModelInfo]:
    """Fetch the Arena landing page (with session cookies) and scrape it.

    Raises:
        ModelDiscoveryError: on transport failure, non-200 response,
            or when no models could be extracted from the page.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
    }
    cookie_header = getattr(session, "cookie_header", "") if session is not None else ""
    if cookie_header:
        headers["Cookie"] = cookie_header

    url = base_url.rstrip("/") + "/"
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise ModelDiscoveryError(f"Failed to fetch Arena page: {exc}") from exc

    if resp.status_code != 200:
        raise ModelDiscoveryError(
            f"Arena page returned HTTP {resp.status_code} "
            "(login session expired or Cloudflare challenge?)"
        )
    infos = discover_models(resp.text)
    if not infos:
        raise ModelDiscoveryError(
            "No models found in the Arena page — its structure may have "
            "changed, or a login/Cloudflare clearance is required"
        )
    return infos
