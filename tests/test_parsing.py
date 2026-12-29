"""Tests for Phase 4 — parse tool calls from text."""

import pytest

from arena_bridge.translator.text_to_tools import parse_tool_calls_from_text


# ── parse_tool_calls_from_text tests ────────────────────────────────


class TestParseToolCallsFromText:
    def test_empty_text_returns_empty(self):
        tool_calls, remaining = parse_tool_calls_from_text("")
        assert tool_calls == []
        assert remaining == ""

    def test_whitespace_only_returns_empty(self):
        tool_calls, remaining = parse_tool_calls_from_text("   \n\t  ")
        assert tool_calls == []
        assert remaining == ""

    def test_no_tool_calls_returns_text(self):
        text = "This is just regular text without any tool calls."
        tool_calls, remaining = parse_tool_calls_from_text(text)
        assert tool_calls == []
        assert remaining == text

    def test_fenced_json_single_tool(self):
        text = """I'll help you with that.

```json
{"tool_calls": [{"name": "read_file", "arguments": {"path": "/etc/hosts"}}]}
```

Done!"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "read_file"
        assert tool_calls[0].input == {"path": "/etc/hosts"}
        assert tool_calls[0].id.startswith("toolu_")
        assert "I'll help you with that." in remaining
        assert "Done!" in remaining
        assert "read_file" not in remaining  # tool call removed from remaining

    def test_fenced_json_multiple_tools(self):
        text = """Let me execute multiple tools.

```json
{"tool_calls": [
  {"name": "read_file", "arguments": {"path": "file1.txt"}},
  {"name": "read_file", "arguments": {"path": "file2.txt"}},
  {"name": "write_file", "arguments": {"path": "output.txt", "content": "done"}}
]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 3
        assert tool_calls[0].name == "read_file"
        assert tool_calls[0].input == {"path": "file1.txt"}
        assert tool_calls[1].name == "read_file"
        assert tool_calls[1].input == {"path": "file2.txt"}
        assert tool_calls[2].name == "write_file"
        assert tool_calls[2].input == {"path": "output.txt", "content": "done"}

    def test_fenced_json_without_language_tag(self):
        text = """```
{"tool_calls": [{"name": "test", "arguments": {}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "test"

    def test_bare_json_at_line_start(self):
        text = """Let me read that file.

{"tool_calls": [{"name": "read_file", "arguments": {"path": "/tmp/test.txt"}}]}

That should work."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "read_file"
        assert tool_calls[0].input == {"path": "/tmp/test.txt"}
        assert "Let me read that file." in remaining
        assert "That should work." in remaining

    def test_bare_json_multiline(self):
        text = """Here's a tool call:

{
  "tool_calls": [
    {
      "name": "complex_tool",
      "arguments": {
        "arg1": "value1",
        "arg2": 42
      }
    }
  ]
}

End of message."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "complex_tool"
        assert tool_calls[0].input == {"arg1": "value1", "arg2": 42}

    def test_xml_tags_single_tool(self):
        text = """I need to call a tool.

<tool_call>
{"name": "bash", "arguments": {"command": "ls -la"}}
</tool_call>

That's it."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "bash"
        assert tool_calls[0].input == {"command": "ls -la"}
        assert "I need to call a tool." in remaining
        assert "That's it." in remaining

    def test_xml_tags_multiple_tools(self):
        text = """Let me run several commands.

<tool_call>{"name": "bash", "arguments": {"command": "cd /tmp"}}</tool_call>
<tool_call>{"name": "bash", "arguments": {"command": "pwd"}}</tool_call>

Done."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 2
        assert tool_calls[0].name == "bash"
        assert tool_calls[0].input == {"command": "cd /tmp"}
        assert tool_calls[1].name == "bash"
        assert tool_calls[1].input == {"command": "pwd"}

    def test_xml_tags_multiline_json(self):
        text = """<tool_call>
{
  "name": "write_file",
  "arguments": {
    "path": "test.txt",
    "content": "hello\\nworld"
  }
}
</tool_call>"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "write_file"
        assert tool_calls[0].input == {"path": "test.txt", "content": "hello\nworld"}

    def test_fenced_json_priority_over_bare_json(self):
        """Fenced JSON should be parsed first."""
        text = """```json
{"tool_calls": [{"name": "fenced_tool", "arguments": {}}]}
```

{"tool_calls": [{"name": "bare_tool", "arguments": {}}]}"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        # Should only parse fenced JSON
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "fenced_tool"

    def test_bare_json_priority_over_xml(self):
        """Bare JSON should be parsed before XML."""
        text = """{"tool_calls": [{"name": "bare_tool", "arguments": {}}]}

<tool_call>{"name": "xml_tool", "arguments": {}}</tool_call>"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        # Should only parse bare JSON
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "bare_tool"

    def test_malformed_json_in_fenced_block(self):
        """Malformed JSON should be skipped gracefully."""
        text = """```json
{"tool_calls": [{"name": "invalid"
```

Regular text."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        # Should not parse the malformed JSON
        assert len(tool_calls) == 0
        assert "Regular text." in remaining

    def test_malformed_json_in_bare_block(self):
        """Malformed bare JSON should be skipped."""
        text = """Some text.

{"tool_calls": [{"name": "invalid"

More text."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 0
        assert "Some text." in remaining
        assert "More text." in remaining

    def test_malformed_json_in_xml_tags(self):
        """Malformed JSON in XML tags should be skipped."""
        text = """<tool_call>{"name": "invalid"</tool_call>

Text."""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 0
        assert "Text." in remaining

    def test_tool_call_with_empty_arguments(self):
        text = """```json
{"tool_calls": [{"name": "simple_tool", "arguments": {}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "simple_tool"
        assert tool_calls[0].input == {}

    def test_tool_call_missing_arguments_field(self):
        """Tool call without arguments field should default to empty dict."""
        text = """```json
{"tool_calls": [{"name": "no_args"}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "no_args"
        assert tool_calls[0].input == {}

    def test_tool_call_missing_name(self):
        """Tool call without name should be skipped."""
        text = """```json
{"tool_calls": [{"arguments": {"path": "test.txt"}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 0

    def test_tool_calls_not_a_list(self):
        """tool_calls field that's not a list should be skipped."""
        text = """```json
{"tool_calls": "not a list"}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 0

    def test_tool_use_block_has_id(self):
        """Each tool call should have a unique ID."""
        text = """```json
{"tool_calls": [
  {"name": "tool1", "arguments": {}},
  {"name": "tool2", "arguments": {}}
]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 2
        assert tool_calls[0].id != tool_calls[1].id
        assert tool_calls[0].id.startswith("toolu_")
        assert tool_calls[1].id.startswith("toolu_")

    def test_complex_nested_arguments(self):
        """Tool call with deeply nested arguments."""
        text = """```json
{"tool_calls": [{"name": "complex", "arguments": {
  "nested": {
    "level1": {
      "level2": {
        "value": 42,
        "items": [1, 2, 3]
      }
    }
  }
}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].input["nested"]["level1"]["level2"]["value"] == 42
        assert tool_calls[0].input["nested"]["level1"]["level2"]["items"] == [1, 2, 3]

    def test_unicode_in_tool_call(self):
        """Tool call with unicode in arguments."""
        text = """```json
{"tool_calls": [{"name": "unicode_tool", "arguments": {"text": "你好世界 🌍"}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].input["text"] == "你好世界 🌍"

    def test_special_characters_in_path(self):
        """Tool call with special characters in file path."""
        text = """```json
{"tool_calls": [{"name": "read_file", "arguments": {"path": "/tmp/file with spaces & symbols!.txt"}}]}
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert tool_calls[0].input["path"] == "/tmp/file with spaces & symbols!.txt"

    def test_remaining_text_preserves_formatting(self):
        """Remaining text should preserve original formatting."""
        text = """First paragraph.

Second paragraph with **bold** and *italic*.

```json
{"tool_calls": [{"name": "tool", "arguments": {}}]}
```

Third paragraph.

- List item 1
- List item 2

```python
code block
```"""

        tool_calls, remaining = parse_tool_calls_from_text(text)

        assert len(tool_calls) == 1
        assert "First paragraph." in remaining
        assert "**bold**" in remaining
        assert "*italic*" in remaining
        assert "Third paragraph." in remaining
        assert "- List item 1" in remaining
        assert "```python\ncode block\n```" in remaining
