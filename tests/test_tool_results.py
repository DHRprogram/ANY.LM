"""Tests for Phase 5 — tool_result serialisation + truncation."""

from arena_bridge.server.schemas import TextBlock, ToolResultBlock
from arena_bridge.translator.tool_results_to_text import (
    format_tool_result,
    format_tool_result_content,
    format_tool_results,
    truncate_middle,
)

NAMES = {"toolu_1": "Read", "toolu_2": "Bash"}


# ── format_tool_result_content ──────────────────────────────────────


class TestFormatToolResultContent:
    def test_plain_string_passthrough(self):
        assert format_tool_result_content("hello\nworld") == "hello\nworld"

    def test_none_is_empty(self):
        assert format_tool_result_content(None) == ""

    def test_list_of_text_block_dicts(self):
        content = [
            {"type": "text", "text": "line one"},
            {"type": "text", "text": "line two"},
        ]
        assert format_tool_result_content(content) == "line one\nline two"

    def test_list_of_text_block_models(self):
        content = [TextBlock(text="a"), TextBlock(text="b")]
        assert format_tool_result_content(content) == "a\nb"

    def test_list_of_strings(self):
        assert format_tool_result_content(["a", "b"]) == "a\nb"

    def test_image_block_becomes_placeholder(self):
        content = [
            {"type": "text", "text": "screenshot:"},
            {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
        ]
        result = format_tool_result_content(content)
        assert "screenshot:" in result
        assert "[image]" in result
        assert "AAAA" not in result

    def test_single_block_dict_not_in_list(self):
        assert format_tool_result_content({"type": "text", "text": "solo"}) == "solo"

    def test_unknown_block_dict_falls_back_to_json(self):
        result = format_tool_result_content([{"type": "mystery", "value": 3}])
        assert "mystery" in result
        assert "3" in result

    def test_block_with_text_field_but_unknown_type(self):
        result = format_tool_result_content([{"type": "other", "text": "kept"}])
        assert result == "kept"

    def test_empty_list_is_empty(self):
        assert format_tool_result_content([]) == ""

    def test_empty_text_blocks_skipped_in_join(self):
        content = [{"type": "text", "text": ""}, {"type": "text", "text": "x"}]
        assert format_tool_result_content(content) == "x"

    def test_unicode_preserved(self):
        assert format_tool_result_content("你好 🌍") == "你好 🌍"


# ── format_tool_result ──────────────────────────────────────────────


class TestFormatToolResult:
    def test_string_content_with_known_name(self):
        block = ToolResultBlock(
            tool_use_id="toolu_1", content="file contents", is_error=False
        )
        out = format_tool_result(block, NAMES)
        assert out == (
            "[TOOL RESULT: Read (toolu_1)]\n"
            "file contents\n"
            "[/TOOL RESULT]"
        )

    def test_unknown_tool_id_labelled_by_id_only(self):
        block = {"type": "tool_result", "tool_use_id": "toolu_zzz", "content": "out"}
        out = format_tool_result(block, NAMES)
        assert out.startswith("[TOOL RESULT (toolu_zzz)]\n")
        assert "out" in out

    def test_no_name_map_at_all(self):
        block = ToolResultBlock(tool_use_id="toolu_9", content="data")
        out = format_tool_result(block)
        assert "[TOOL RESULT (toolu_9)]" in out

    def test_error_flagged_on_opening_tag(self):
        block = ToolResultBlock(
            tool_use_id="toolu_2", content="exit 1: nope", is_error=True
        )
        out = format_tool_result(block, NAMES)
        first_line = out.splitlines()[0]
        assert first_line == "[TOOL RESULT: Bash (toolu_2) ERROR]"
        assert "exit 1: nope" in out

    def test_success_not_flagged_as_error(self):
        block = ToolResultBlock(tool_use_id="toolu_2", content="ok", is_error=False)
        out = format_tool_result(block, NAMES)
        assert "ERROR" not in out.splitlines()[0]

    def test_list_content_blocks_joined(self):
        block = {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": [
                {"type": "text", "text": "part one"},
                {"type": "text", "text": "part two"},
            ],
        }
        out = format_tool_result(block, NAMES)
        assert "part one\npart two" in out

    def test_empty_content_still_tagged(self):
        block = ToolResultBlock(tool_use_id="toolu_1", content="")
        out = format_tool_result(block, NAMES)
        assert out == "[TOOL RESULT: Read (toolu_1)]\n[/TOOL RESULT]"

    def test_missing_tool_use_id(self):
        block = {"type": "tool_result", "content": "orphan"}
        out = format_tool_result(block, NAMES)
        assert out.startswith("[TOOL RESULT]\n")
        assert "orphan" in out

    def test_long_content_not_truncated_at_this_layer(self):
        # Truncation lives in the history builder, not here.
        content = "x" * 50_000
        block = ToolResultBlock(tool_use_id="toolu_1", content=content)
        out = format_tool_result(block, NAMES)
        assert content in out


class TestFormatToolResults:
    def test_multiple_results_blank_line_separated(self):
        blocks = [
            ToolResultBlock(tool_use_id="toolu_1", content="one"),
            ToolResultBlock(tool_use_id="toolu_2", content="two", is_error=True),
        ]
        out = format_tool_results(blocks, NAMES)
        assert "one" in out and "two" in out
        assert "[/TOOL RESULT]\n\n[TOOL RESULT: Bash (toolu_2) ERROR]" in out

    def test_empty_list(self):
        assert format_tool_results([]) == ""


# ── truncate_middle ─────────────────────────────────────────────────


class TestTruncateMiddle:
    def test_short_text_unchanged(self):
        assert truncate_middle("short", 100) == "short"

    def test_exact_fit_unchanged(self):
        assert truncate_middle("x" * 100, 100) == "x" * 100

    def test_none_limit_unlimited(self):
        text = "y" * 10_000
        assert truncate_middle(text, None) == text

    def test_long_text_head_and_tail_kept(self):
        text = "HEAD|" + "m" * 5000 + "|TAIL"
        out = truncate_middle(text, 500)
        assert len(out) <= 500
        assert out.startswith("HEAD|")
        assert out.endswith("|TAIL")
        assert "truncated" in out
        assert "chars" in out

    def test_omitted_count_matches(self):
        text = "a" * 1000
        out = truncate_middle(text, 200)
        # Extract the claimed omission count and verify approximate fit:
        # kept chars + omitted == original length.
        import re

        m = re.search(r"\n\[\.\.\. truncated (\d+) chars \.\.\.\]\n", out)
        assert m is not None
        omitted = int(m.group(1))
        kept = len(out) - len(m.group(0))
        assert kept + omitted == len(text)

    def test_zero_and_negative_limit(self):
        assert truncate_middle("abc", 0) == ""
        assert truncate_middle("abc", -5) == ""

    def test_tiny_limit_hard_cut_within_bound(self):
        out = truncate_middle("abcdefghij" * 10, 10)
        assert len(out) <= 10

    def test_result_never_exceeds_limit_sweep(self):
        text = "z" * 10_000
        for limit in (40, 41, 50, 63, 100, 1000, 9999):
            assert len(truncate_middle(text, limit)) <= limit, limit
