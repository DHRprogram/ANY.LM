# Translator package — Anthropic <-> Arena format conversion

from .history import (
    build_arena_prompt,
    build_arena_prompt_from_request,
    collect_tool_use_names,
    extract_last_user_text,
    extract_system_text,
    serialize_message,
)
from .text_to_tools import parse_tool_calls_from_text
from .tool_results_to_text import (
    format_tool_result,
    format_tool_result_content,
    format_tool_results,
    truncate_middle,
)
from .tools_to_text import format_tools_instructions, inject_tools_into_prompt

__all__ = [
    # Phase 3 — tools -> text
    "format_tools_instructions",
    "inject_tools_into_prompt",
    # Phase 4 — text -> tool calls
    "parse_tool_calls_from_text",
    # Phase 5 — tool results -> text, history -> prompt
    "build_arena_prompt",
    "build_arena_prompt_from_request",
    "collect_tool_use_names",
    "extract_last_user_text",
    "extract_system_text",
    "format_tool_result",
    "format_tool_result_content",
    "format_tool_results",
    "serialize_message",
    "truncate_middle",
]
