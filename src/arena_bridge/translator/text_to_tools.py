"""Parse tool calls from model text response (Phase 4).

Extracts tool calls from the model's text output, handling three formats
in order of priority:
  1. Fenced JSON blocks: ```json ... ```
  2. Bare JSON objects at line boundaries
  3. XML tags: <tool_call>{...}<tool_call>

Returns parsed tool calls and any remaining non-tool text.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from ..server.schemas import ResponseToolUseBlock


def parse_tool_calls_from_text(
    text: str,
) -> tuple[list[ResponseToolUseBlock], str]:
    """Parse tool calls from model response text.

    Tries three formats in order:
      1. Fenced JSON: ```json {"tool_calls": [...]} ```
      2. Bare JSON: {"tool_calls": [...]} at line start
      3. XML tags: <tool_call>{"name": "...", "arguments": {...}}<tool_call>

    Args:
        text: Raw text from the model.

    Returns:
        Tuple of (tool_calls, remaining_text):
          - tool_calls: List of ResponseToolUseBlock objects
          - remaining_text: Any non-tool content to emit as text block
    """
    if not text or not text.strip():
        return [], ""

    # Try each format in priority order
    tool_calls, remaining = _try_fenced_json(text)
    if tool_calls:
        return tool_calls, remaining

    tool_calls, remaining = _try_bare_json(text)
    if tool_calls:
        return tool_calls, remaining

    tool_calls, remaining = _try_xml_tags(text)
    if tool_calls:
        return tool_calls, remaining

    # No tool calls found
    return [], text


def _try_fenced_json(text: str) -> tuple[list[ResponseToolUseBlock], str]:
    """Try to extract tool calls from fenced JSON blocks."""
    # Pattern: ```json ... ``` or ``` ... ``` (non-greedy, captures content between fences)
    pattern = r"```(?:json)?\s*\n?([\s\S]*?)\n?\s*```"
    matches = list(re.finditer(pattern, text))

    if not matches:
        return [], text

    tool_calls: list[ResponseToolUseBlock] = []
    matched_spans: list[tuple[int, int]] = []

    for m in matches:
        content = m.group(1).strip()
        try:
            data = json.loads(content)
            calls = _extract_calls_from_dict(data)
            if calls:
                tool_calls.extend(calls)
                matched_spans.append((m.start(), m.end()))
        except (json.JSONDecodeError, KeyError, ValueError):
            continue

    if not tool_calls:
        return [], text

    # Remove only the matched fenced blocks (in reverse to preserve indices)
    remaining = text
    for start, end in reversed(matched_spans):
        remaining = remaining[:start] + remaining[end:]
    remaining = remaining.strip()

    return tool_calls, remaining


def _try_bare_json(text: str) -> tuple[list[ResponseToolUseBlock], str]:
    """Try to extract tool calls from bare JSON at line boundaries.

    Detects JSON objects starting with ``{`` at the beginning of a line,
    then accumulates lines until the braces are balanced.
    """
    lines = text.split("\n")
    tool_calls: list[ResponseToolUseBlock] = []
    remaining_lines: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check if this line starts a JSON object at a line boundary
        if stripped.startswith("{"):
            # Try to accumulate a complete JSON object
            accumulated, end_idx = _accumulate_json(lines, i)
            if accumulated is not None:
                try:
                    data = json.loads(accumulated)
                    if "tool_calls" in data:
                        calls = _extract_calls_from_dict(data)
                        tool_calls.extend(calls)
                        i = end_idx + 1
                        continue
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass

        # Regular text line
        remaining_lines.append(line)
        i += 1

    if not tool_calls:
        return [], text

    return tool_calls, "\n".join(remaining_lines).strip()


def _accumulate_json(lines: list[str], start: int) -> tuple[str | None, int]:
    """Try to accumulate a balanced JSON object starting at ``lines[start]``.

    Returns:
        Tuple of (json_string, end_line_index) if successful,
        or (None, -1) if no complete JSON found within 50 lines.
    """
    accumulated = ""
    for j in range(start, min(start + 50, len(lines))):
        if accumulated:
            accumulated += "\n" + lines[j]
        else:
            accumulated = lines[j]

        if _is_complete_json(accumulated):
            return accumulated, j

    return None, -1


def _try_xml_tags(text: str) -> tuple[list[ResponseToolUseBlock], str]:
    """Try to extract tool calls from XML tags."""
    # Pattern: <tool_call>...</tool_call>
    pattern = r"<tool_call>(.*?)</tool_call>"
    matches = re.findall(pattern, text, re.DOTALL)

    if not matches:
        return [], text

    tool_calls: list[ResponseToolUseBlock] = []
    remaining = text

    for match in matches:
        try:
            data = json.loads(match.strip())
            # XML format expects a single tool call object
            call = _make_tool_use_block(
                data.get("name", ""),
                data.get("arguments", {}),
            )
            tool_calls.append(call)
        except (json.JSONDecodeError, KeyError, ValueError):
            continue

    if not tool_calls:
        return [], text

    # Remove all <tool_call> tags from remaining
    remaining = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text).strip()

    return tool_calls, remaining


def _is_complete_json(s: str) -> bool:
    """Check if a string is a complete JSON object (balanced braces)."""
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False


def _extract_calls_from_dict(data: dict[str, Any]) -> list[ResponseToolUseBlock]:
    """Extract tool calls from a parsed JSON dict.

    Expects format: {"tool_calls": [{"name": "...", "arguments": {...}}, ...]}
    """
    calls_data = data.get("tool_calls", [])
    if not isinstance(calls_data, list):
        raise ValueError("tool_calls must be a list")

    tool_calls: list[ResponseToolUseBlock] = []
    for call in calls_data:
        name = call.get("name")
        arguments = call.get("arguments", {})
        if not name:
            continue
        block = _make_tool_use_block(name, arguments)
        tool_calls.append(block)

    return tool_calls


def _make_tool_use_block(name: str, arguments: dict[str, Any]) -> ResponseToolUseBlock:
    """Create a ResponseToolUseBlock with a generated ID."""
    return ResponseToolUseBlock(
        id=f"toolu_{uuid.uuid4().hex[:12]}",
        name=name,
        input=arguments,
    )
