"""Multi-turn history → single Arena prompt (Phase 5).

Arena's chat endpoint takes one user message, so the whole Anthropic
conversation has to be flattened into a single transcript prompt::

    [SYSTEM]
    <system prompt>

    You have access to the following tools. ...
    [/SYSTEM]

    [USER]
    fix the bug in cache.py
    [/USER]

    [ASSISTANT]
    I'll take a look.
    ```json
    {"tool_calls": [{"name": "Read", "arguments": {"file_path": "cache.py"}}]}
    ```
    [/ASSISTANT]

    [USER]
    [TOOL RESULT: Read (toolu_01abc)]
    <file contents>
    [/TOOL RESULT]
    [/USER]

Assistant ``tool_use`` blocks are serialised in exactly the fenced-JSON
format Phase 3 teaches the model to emit, and ``tool_result`` blocks
are labelled with the originating tool's name (see
:mod:`arena_bridge.translator.tool_results_to_text`).

Trimming: when the assembled prompt exceeds ``max_chars`` the oldest
turns are dropped first (with an omission marker).  The system/tools
header is always preserved; only as a last resort — a single message
that still does not fit — is that message middle-truncated.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from ..server.schemas import ToolDefinition
from ..utils.logging import log_event
from .tool_results_to_text import (
    IMAGE_PLACEHOLDER,
    format_tool_result,
    format_tool_result_content,
    truncate_middle,
)
from .tools_to_text import format_tools_instructions

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_PROMPT_CHARS",
    "build_arena_prompt",
    "build_arena_prompt_from_request",
    "collect_tool_use_names",
    "extract_last_user_text",
    "extract_system_text",
    "serialize_message",
]

# Mirrors BridgeConfig.max_prompt_chars; kept here so the translator
# does not need a config file to know its limit.  Phase 8 wires the
# real config value through.
DEFAULT_MAX_PROMPT_CHARS = 100_000

OMITTED_MARKER_TEMPLATE = "[... omitted {count} earlier message(s) ...]"


# ── Duck-typed accessors (Pydantic models *or* raw dicts) ───────────


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _role_of(message: Any) -> str:
    return str(_get(message, "role", "") or "").lower()


def _blocks_of(message: Any) -> list[Any]:
    """Normalise message content to a list of blocks (str → [str])."""
    content = _get(message, "content", "")
    if content is None:
        return []
    if isinstance(content, (list, tuple)):
        return list(content)
    return [content]


# ── System prompt ───────────────────────────────────────────────────


def extract_system_text(system: Any) -> str:
    """Flatten an Anthropic ``system`` value to plain text.

    Accepts ``None``, a plain string, or a list of text blocks
    (dicts or Pydantic models).
    """
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, (list, tuple)):
        parts: list[str] = []
        for block in system:
            if isinstance(block, str):
                parts.append(block)
            else:
                text = _get(block, "text", "")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return str(system)


def _normalise_tools(tools: Sequence[Any] | None) -> list[ToolDefinition]:
    normalised: list[ToolDefinition] = []
    for tool in tools or []:
        if isinstance(tool, ToolDefinition):
            normalised.append(tool)
        elif isinstance(tool, Mapping):
            normalised.append(ToolDefinition.model_validate(tool))
        elif hasattr(tool, "name"):
            normalised.append(
                ToolDefinition(
                    name=tool.name,
                    description=getattr(tool, "description", "") or "",
                    input_schema=getattr(tool, "input_schema", {}) or {},
                )
            )
    return normalised


def _build_system_header(system: Any, tools: Sequence[Any] | None) -> str:
    """Build the ``[SYSTEM]...[/SYSTEM]`` header, or ``""`` if empty."""
    system_text = extract_system_text(system)
    tool_block = format_tools_instructions(_normalise_tools(tools))

    parts = [p for p in (system_text, tool_block) if p]
    if not parts:
        return ""
    return "[SYSTEM]\n" + "\n\n".join(parts) + "\n[/SYSTEM]"


# ── Tool-use name index ─────────────────────────────────────────────


def collect_tool_use_names(messages: Sequence[Any] | None) -> dict[str, str]:
    """Map every ``tool_use`` id in the history to its tool name.

    Lets a later ``tool_result`` be labelled with the tool that
    produced it, e.g. ``[TOOL RESULT: Read (toolu_…)]``.  Built from
    the *full* history before trimming, so a result whose call was
    trimmed away still carries its tool name.
    """
    names: dict[str, str] = {}
    for message in messages or []:
        for block in _blocks_of(message):
            if isinstance(block, str):
                continue
            if _get(block, "type") == "tool_use":
                tool_id = _get(block, "id", "")
                name = _get(block, "name", "")
                if tool_id and name:
                    names[str(tool_id)] = str(name)
    return names


# ── Message serialisation ───────────────────────────────────────────


def _serialize_tool_use(block: Any) -> str:
    """Serialise an assistant ``tool_use`` block in the P3 call format."""
    payload = {
        "tool_calls": [
            {
                "name": _get(block, "name", ""),
                "arguments": _get(block, "input", {}) or {},
            }
        ]
    }
    body = json.dumps(payload, ensure_ascii=False)
    return f"```json\n{body}\n```"


def _serialize_block(block: Any, tool_names: Mapping[str, str]) -> str:
    if isinstance(block, str):
        return block

    block_type = _get(block, "type")

    if block_type == "text":
        return _get(block, "text", "") or ""
    if block_type == "tool_use" and _get(block, "name"):
        return _serialize_tool_use(block)
    if block_type == "tool_result":
        return format_tool_result(block, tool_names)
    if block_type == "image":
        return IMAGE_PLACEHOLDER

    # Unknown block shape: prefer a text field, else compact JSON.
    text = _get(block, "text")
    if isinstance(text, str):
        return text
    if isinstance(block, Mapping):
        return json.dumps(block, ensure_ascii=False, default=str)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return json.dumps(dump(), ensure_ascii=False, default=str)
    return str(block)


def serialize_message(
    message: Any,
    tool_names: Mapping[str, str] | None = None,
) -> str:
    """Serialise one Anthropic message as a labelled transcript turn.

    Returns ``""`` for messages with no visible content so callers can
    skip them.
    """
    names = tool_names or {}
    fragments = [
        frag
        for frag in (_serialize_block(b, names) for b in _blocks_of(message))
        if frag != ""
    ]
    body = "\n\n".join(fragments)
    if not body.strip():
        return ""

    role = _role_of(message)
    if role == "user":
        label = "USER"
    elif role == "assistant":
        label = "ASSISTANT"
    else:
        label = (role or "message").upper()
    return f"[{label}]\n{body}\n[/{label}]"


def extract_last_user_text(messages: Sequence[Any] | None) -> str:
    """Text of the most recent user turn (text blocks, else results).

    Used by the echo simulator in ``routes``; the real prompt always
    comes from :func:`build_arena_prompt`.
    """
    tool_names = collect_tool_use_names(messages)
    for message in reversed(list(messages or [])):
        if _role_of(message) != "user":
            continue
        blocks = _blocks_of(message)
        text_parts = [
            _get(b, "text", "")
            for b in blocks
            if not isinstance(b, str) and _get(b, "type") == "text"
        ]
        text_parts = [t for t in text_parts if isinstance(t, str) and t]
        if text_parts:
            return "\n".join(text_parts)
        str_parts = [b for b in blocks if isinstance(b, str) and b]
        if str_parts:
            return "\n".join(str_parts)
        result_parts = [
            format_tool_result_content(_get(b, "content", ""))
            for b in blocks
            if not isinstance(b, str) and _get(b, "type") == "tool_result"
        ]
        result_parts = [r for r in result_parts if r]
        if result_parts:
            return "\n".join(result_parts)
        # A user turn with no extractable text — keep looking is wrong
        # (it *is* the last user turn), so return what we have: "".
        return ""
    return ""


# ── Prompt assembly + trimming ──────────────────────────────────────


def build_arena_prompt(
    messages: Sequence[Any] | None,
    system: Any = None,
    tools: Sequence[Any] | None = None,
    *,
    max_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
) -> str:
    """Build the single Arena prompt for a whole conversation.

    Args:
        messages: Anthropic messages (Pydantic ``Message`` objects or
            raw dicts), oldest first.
        system: Anthropic ``system`` value (string, block list, None).
        tools: Tool definitions (``ToolDefinition`` objects or dicts).
        max_chars: Maximum prompt length.  Oldest turns are dropped
            first; the system/tools header is always kept if it fits.
            ``None`` means unlimited.

    Returns:
        The flattened transcript prompt, guaranteed
        ``len(result) <= max_chars`` when ``max_chars`` is positive.
    """
    header = _build_system_header(system, tools)
    tool_names = collect_tool_use_names(messages)
    turns = [
        turn
        for turn in (serialize_message(m, tool_names) for m in messages or [])
        if turn
    ]

    def assemble(turns_: list[str], omitted: int) -> str:
        chunks: list[str] = []
        if header:
            chunks.append(header)
        if omitted:
            chunks.append(OMITTED_MARKER_TEMPLATE.format(count=omitted))
        chunks.extend(turns_)
        return "\n\n".join(chunks)

    full = assemble(turns, 0)
    if max_chars is None or len(full) <= max_chars:
        log_event(
            logger, logging.DEBUG, "history_built",
            turns=len(turns), prompt_chars=len(full),
        )
        return full

    # Drop oldest turns until it fits or only the newest remains.
    omitted = 0
    remaining = list(turns)
    while remaining and len(assemble(remaining, omitted)) > max_chars:
        if len(remaining) == 1:
            break
        remaining.pop(0)
        omitted += 1

    result = assemble(remaining, omitted)
    if len(result) <= max_chars:
        log_event(
            logger, logging.WARNING, "history_trimmed",
            omitted_messages=omitted, truncated=False,
            max_chars=max_chars, prompt_chars=len(result),
        )
        return result

    # Last resort: the newest turn (or the header alone) is too big.
    # Middle-truncate the newest turn inside the preserved header.
    if remaining:
        overhead = len(assemble([], omitted))
        separator = 2 if overhead else 0  # "\n\n" before the turn
        budget = max_chars - overhead - separator
        if budget >= 40:
            truncated = truncate_middle(remaining[-1], budget)
            final = assemble([truncated], omitted)
            log_event(
                logger, logging.WARNING, "history_trimmed",
                omitted_messages=omitted, truncated=True,
                max_chars=max_chars, prompt_chars=len(final),
            )
            return final
    final = truncate_middle(result, max_chars)
    log_event(
        logger, logging.WARNING, "history_trimmed",
        omitted_messages=omitted, truncated=True,
        max_chars=max_chars, prompt_chars=len(final),
    )
    return final


def build_arena_prompt_from_request(
    request: Any,
    *,
    max_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
) -> str:
    """Build an Arena prompt from a ``MessagesRequest``-shaped object."""
    return build_arena_prompt(
        _get(request, "messages", []) or [],
        system=_get(request, "system"),
        tools=_get(request, "tools", []) or [],
        max_chars=max_chars,
    )
