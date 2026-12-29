"""Tool result blocks → text (Phase 5).

Serialises Anthropic ``tool_result`` content blocks into a delimited
text format that can be embedded in the single prompt sent to Arena::

    [TOOL RESULT: Bash (toolu_01abc)]
    <result content>
    [/TOOL RESULT]

Errors are flagged on the opening tag so the model can tell a failed
tool call from a successful one::

    [TOOL RESULT: Bash (toolu_01abc) ERROR]
    ...

Blocks may be Pydantic models (``ToolResultBlock``, ``TextBlock`` …)
or the raw ``dict``\\ s produced from request JSON — both shapes are
accepted, mirroring what Claude Code actually sends.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

# Placeholder emitted for blocks that have no text representation
# (images, documents …) in a text-only Arena prompt.
IMAGE_PLACEHOLDER = "[image]"


def truncate_middle(text: str, max_chars: int | None) -> str:
    """Truncate ``text`` to at most ``max_chars`` characters, head + tail.

    Keeps roughly the first two-thirds and the last third, joined by a
    marker recording how many characters were omitted::

        <head>
        [... truncated 1234 chars ...]
        <tail>

    Head + tail (rather than head-only) matters for tool output, where
    the interesting part is often at the end (a traceback, a final
    summary line).  The result is guaranteed to be
    ``len(result) <= max_chars`` whenever ``max_chars`` is positive.

    Args:
        text: The text to truncate.
        max_chars: Maximum allowed length, or ``None`` for unlimited.

    Returns:
        The original text if it already fits, otherwise the truncated
        head/marker/tail form (or a hard cut for very small limits).
    """
    if max_chars is None or len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    if max_chars < 40:
        # Too small for a meaningful marker — hard cap still honoured.
        return text[:max_chars]

    # Reserve room for the marker.  Its length depends on the digit
    # count of the omitted count, so estimate, build, then shrink the
    # head if the marker turned out longer than estimated.
    marker_len = len("\n[... truncated 0000000000 chars ...]\n")
    budget = max_chars - marker_len
    head_len = (budget * 2) // 3
    tail_len = budget - head_len

    omitted = len(text) - head_len - tail_len
    marker = f"\n[... truncated {omitted} chars ...]\n"

    head = text[:head_len]
    tail = text[len(text) - tail_len:] if tail_len > 0 else ""
    result = head + marker + tail

    # Marker digit-count may differ from the estimate — trim head.
    while len(result) > max_chars and head:
        head = head[:-1]
        result = head + marker + tail
    return result


def _get(block: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or a Pydantic/object block."""
    if isinstance(block, Mapping):
        return block.get(key, default)
    return getattr(block, key, default)


def format_tool_result_content(content: Any) -> str:
    """Serialise the ``content`` of a ``tool_result`` block to text.

    Handles every shape Anthropic allows there:

    * plain string — returned as-is;
    * list of blocks — text blocks contribute their text, images
      become ``[image]``, anything else falls back to JSON;
    * a single block dict/model — formatted like a one-item list;
    * ``None`` — empty string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = [_format_content_block(b) for b in content]
        return "\n".join(p for p in parts if p != "")
    if isinstance(content, Mapping) or hasattr(content, "type"):
        return _format_content_block(content)
    return str(content)


def _format_content_block(block: Any) -> str:
    """Format one block inside a tool result's content list."""
    if isinstance(block, str):
        return block

    block_type = _get(block, "type")

    if block_type == "text":
        return _get(block, "text", "") or ""
    if block_type == "image":
        return IMAGE_PLACEHOLDER
    if block_type == "tool_result":
        # Nested result (not produced by Claude Code, but cheap to support)
        return format_tool_result(block)

    # Unknown block: prefer a text field if present, else JSON.
    text = _get(block, "text")
    if isinstance(text, str):
        return text
    if isinstance(block, Mapping):
        return json.dumps(block, ensure_ascii=False, default=str)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return json.dumps(dump(), ensure_ascii=False, default=str)
    return str(block)


def format_tool_result(
    block: Any,
    tool_names: Mapping[str, str] | None = None,
) -> str:
    """Serialise a single ``tool_result`` block to delimited text.

    Args:
        block: A ``ToolResultBlock``, a raw dict with the same keys,
            or any object exposing ``tool_use_id`` / ``content`` /
            ``is_error`` attributes.
        tool_names: Optional ``tool_use_id -> tool name`` map (usually
            built by :func:`arena_bridge.translator.history.collect_tool_use_names`)
            so the result can be labelled with the tool that produced it.

    Returns:
        Text of the form::

            [TOOL RESULT: <name> (<tool_use_id>)]
            <content>
            [/TOOL RESULT]
    """
    tool_use_id = _get(block, "tool_use_id", "") or ""
    is_error = bool(_get(block, "is_error", False))
    content = format_tool_result_content(_get(block, "content", ""))

    name = (tool_names or {}).get(tool_use_id, "")

    label = "[TOOL RESULT"
    if name:
        label += f": {name}"
    if tool_use_id:
        label += f" ({tool_use_id})"
    if is_error:
        label += " ERROR"
    label += "]"

    if content:
        return f"{label}\n{content}\n[/TOOL RESULT]"
    return f"{label}\n[/TOOL RESULT]"


def format_tool_results(
    blocks: Sequence[Any],
    tool_names: Mapping[str, str] | None = None,
) -> str:
    """Serialise several ``tool_result`` blocks, joined by blank lines."""
    return "\n\n".join(format_tool_result(b, tool_names) for b in blocks)
