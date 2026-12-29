"""Tests for Phase 3 — tool definition → text instruction block."""

import pytest

from arena_bridge.server.schemas import ToolDefinition
from arena_bridge.translator.tools_to_text import (
    format_tools_instructions,
    inject_tools_into_prompt,
)


# ── format_tools_instructions tests ─────────────────────────────────


class TestFormatToolsInstructions:
    def test_empty_tools_returns_empty_string(self):
        result = format_tools_instructions([])
        assert result == ""

    def test_single_tool_format(self):
        tools = [
            ToolDefinition(
                name="read_file",
                description="Read a file from disk",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path"}
                    },
                    "required": ["path"],
                },
            )
        ]
        result = format_tools_instructions(tools)

        # Check structure
        assert "You have access to the following tools" in result
        assert '{"tool_calls": [{"name": "tool_name", "arguments": {...}}]}' in result
        assert "Available tools:" in result
        assert "- name: read_file" in result
        assert "description: Read a file from disk" in result
        assert "parameters:" in result

    def test_single_tool_parameters_are_compact_json(self):
        tools = [
            ToolDefinition(
                name="test_tool",
                description="Test",
                input_schema={
                    "type": "object",
                    "properties": {
                        "arg1": {"type": "string"},
                        "arg2": {"type": "integer"},
                    },
                },
            )
        ]
        result = format_tools_instructions(tools)

        # Parameters should be compact JSON (no extra spaces)
        assert '"type":"object"' in result
        assert '"properties":{' in result
        assert '"arg1":{"type":"string"}' in result
        assert '"arg2":{"type":"integer"}' in result

    def test_multiple_tools_format(self):
        tools = [
            ToolDefinition(
                name="tool_a",
                description="First tool",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="tool_b",
                description="Second tool",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="tool_c",
                description="Third tool",
                input_schema={"type": "object", "properties": {}},
            ),
        ]
        result = format_tools_instructions(tools)

        # All three tools should be listed
        assert "- name: tool_a" in result
        assert "- name: tool_b" in result
        assert "- name: tool_c" in result
        assert "description: First tool" in result
        assert "description: Second tool" in result
        assert "description: Third tool" in result

    def test_tool_without_description(self):
        tools = [
            ToolDefinition(
                name="no_desc_tool",
                description="",
                input_schema={"type": "object", "properties": {}},
            )
        ]
        result = format_tools_instructions(tools)

        # Should still list the tool, just without description line
        assert "- name: no_desc_tool" in result
        assert "description:" not in result

    def test_tool_without_schema(self):
        tools = [
            ToolDefinition(
                name="no_schema_tool",
                description="A tool with no schema",
                input_schema={},
            )
        ]
        result = format_tools_instructions(tools)

        # Should list the tool with description but no parameters line
        assert "- name: no_schema_tool" in result
        assert "description: A tool with no schema" in result
        assert "parameters:" not in result

    def test_deterministic_output(self):
        """Same input should always produce same output."""
        tools = [
            ToolDefinition(
                name="test_tool",
                description="Test tool",
                input_schema={
                    "type": "object",
                    "properties": {"arg": {"type": "string"}},
                },
            )
        ]
        result1 = format_tools_instructions(tools)
        result2 = format_tools_instructions(tools)
        assert result1 == result2

    def test_header_includes_call_format(self):
        tools = [
            ToolDefinition(
                name="test",
                description="Test",
                input_schema={},
            )
        ]
        result = format_tools_instructions(tools)

        # Should include the exact call format
        assert "To call a tool, respond with" in result
        assert "ONLY a JSON object" in result
        assert "tool_calls" in result
        assert "name" in result
        assert "arguments" in result


# ── inject_tools_into_prompt tests ──────────────────────────────────


class TestInjectToolsIntoPrompt:
    def test_no_tools_returns_original_prompt(self):
        prompt = "Hello, world!"
        result = inject_tools_into_prompt(prompt, [])
        assert result == prompt

    def test_with_tools_no_system_prompt(self):
        prompt = "Read the file"
        tools = [
            ToolDefinition(
                name="read_file",
                description="Read a file",
                input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
            )
        ]
        result = inject_tools_into_prompt(prompt, tools, None)

        # Should wrap in [SYSTEM] tags
        assert "[SYSTEM]" in result
        assert "[/SYSTEM]" in result
        assert "You have access to the following tools" in result
        assert "- name: read_file" in result
        assert prompt in result

    def test_with_tools_and_system_prompt(self):
        prompt = "Read the file"
        system_prompt = "You are a helpful assistant."
        tools = [
            ToolDefinition(
                name="read_file",
                description="Read a file",
                input_schema={},
            )
        ]
        result = inject_tools_into_prompt(prompt, tools, system_prompt)

        # Should include both system prompt and tool instructions
        assert system_prompt in result
        assert "You have access to the following tools" in result
        assert prompt in result

    def test_system_prompt_before_tool_instructions(self):
        prompt = "Test"
        system_prompt = "System instructions"
        tools = [
            ToolDefinition(
                name="tool",
                description="Tool",
                input_schema={},
            )
        ]
        result = inject_tools_into_prompt(prompt, tools, system_prompt)

        # System prompt should come before tool instructions
        system_pos = result.find(system_prompt)
        tools_pos = result.find("You have access to the following tools")
        assert system_pos < tools_pos
        assert system_pos >= 0
        assert tools_pos >= 0

    def test_prompt_at_end(self):
        prompt = "User message"
        tools = [
            ToolDefinition(
                name="tool",
                description="Tool",
                input_schema={},
            )
        ]
        result = inject_tools_into_prompt(prompt, tools, None)

        # User prompt should be at the end
        assert result.endswith(prompt)

    def test_empty_prompt_with_tools(self):
        tools = [
            ToolDefinition(
                name="tool",
                description="Tool",
                input_schema={},
            )
        ]
        result = inject_tools_into_prompt("", tools, None)

        # Should still inject tools even with empty prompt
        assert "You have access to the following tools" in result
