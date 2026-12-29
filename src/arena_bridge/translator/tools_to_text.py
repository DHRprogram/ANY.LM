"""Tool definition → text instruction block (Phase 3).

Converts Anthropic ``tools[]`` definitions into a deterministic text
block that gets appended to the system prompt sent to Arena.
"""

from __future__ import annotations

import json
from typing import Any

from ..server.schemas import ToolDefinition


def format_tools_instructions(tools: list[ToolDefinition]) -> str:
    """Format tool definitions as a text instruction block.

    Produces a deterministic block of the form::

        You have access to the following tools. To call a tool, respond with
        ONLY a JSON object in this exact format:
        {"tool_calls": [{"name": "tool_name", "arguments": {...}}]}

        Available tools:
        - name: <name>
          description: <description>
          parameters: <JSON schema, one line>
        ...

    Args:
        tools: List of Anthropic tool definitions.

    Returns:
        Formatted instruction string, or empty string if no tools.
    """
    if not tools:
        return ""

    lines = [
        "You have access to the following tools. To call a tool, respond with",
        "ONLY a JSON object in this exact format:",
        '{"tool_calls": [{"name": "tool_name", "arguments": {...}}]}',
        "",
        "Available tools:",
    ]

    for tool in tools:
        lines.append(f"- name: {tool.name}")
        if tool.description:
            lines.append(f"  description: {tool.description}")
        if tool.input_schema:
            # Compact single-line JSON schema
            schema_str = json.dumps(tool.input_schema, separators=(",", ":"))
            lines.append(f"  parameters: {schema_str}")
        lines.append("")  # blank line between tools

    return "\n".join(lines).rstrip()


def inject_tools_into_prompt(
    prompt: str,
    tools: list[ToolDefinition],
    system_prompt: str | None = None,
) -> str:
    """Inject tool instructions into a prompt.

    If tools are provided, appends the tool instruction block to the
    system prompt (or creates one if none exists), then prepends it
    to the user prompt.

    Args:
        prompt: The user's message text.
        tools: Tool definitions to inject.
        system_prompt: Optional existing system prompt.

    Returns:
        Combined prompt with tool instructions if tools exist,
        otherwise just the original prompt.
    """
    if not tools:
        return prompt

    tool_block = format_tools_instructions(tools)

    # Build the full system section
    if system_prompt:
        full_system = f"{system_prompt}\n\n{tool_block}"
    else:
        full_system = tool_block

    # Prepend system instructions to the user prompt
    return f"[SYSTEM]\n{full_system}\n[/SYSTEM]\n\n{prompt}"
