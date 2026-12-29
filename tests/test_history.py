"""Tests for Phase 5 — multi-turn history builder + trimming."""

import json

import pytest

from arena_bridge.server.schemas import (
    Message,
    MessagesRequest,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
)
from arena_bridge.translator import parse_tool_calls_from_text
from arena_bridge.translator.history import (
    build_arena_prompt,
    build_arena_prompt_from_request,
    collect_tool_use_names,
    extract_last_user_text,
    extract_system_text,
    serialize_message,
)

READ_TOOL = ToolDefinition(
    name="Read",
    description="Read a file",
    input_schema={
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
    },
)


def user(content):
    return Message(role="user", content=content)


def assistant(content):
    return Message(role="assistant", content=content)


# ── extract_system_text ─────────────────────────────────────────────


class TestExtractSystemText:
    def test_none(self):
        assert extract_system_text(None) == ""

    def test_string(self):
        assert extract_system_text("Be brief.") == "Be brief."

    def test_block_dicts(self):
        system = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
        assert extract_system_text(system) == "one\ntwo"

    def test_text_block_models(self):
        assert extract_system_text([TextBlock(text="hi")]) == "hi"


# ── collect_tool_use_names ──────────────────────────────────────────


class TestCollectToolUseNames:
    def test_maps_ids_to_names(self):
        messages = [
            user("read it"),
            assistant(
                [
                    ToolUseBlock(
                        id="toolu_1", name="Read", input={"file_path": "a.py"}
                    ),
                    ToolUseBlock(id="toolu_2", name="Bash", input={"command": "ls"}),
                ]
            ),
        ]
        assert collect_tool_use_names(messages) == {
            "toolu_1": "Read",
            "toolu_2": "Bash",
        }

    def test_raw_dict_messages(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                ],
            }
        ]
        assert collect_tool_use_names(messages) == {"t1": "Bash"}

    def test_no_tool_uses(self):
        assert collect_tool_use_names([user("hi")]) == {}

    def test_none_messages(self):
        assert collect_tool_use_names(None) == {}


# ── serialize_message ───────────────────────────────────────────────


class TestSerializeMessage:
    def test_user_string(self):
        assert serialize_message(user("hello")) == "[USER]\nhello\n[/USER]"

    def test_assistant_string(self):
        out = serialize_message(assistant("hi there"))
        assert out == "[ASSISTANT]\nhi there\n[/ASSISTANT]"

    def test_user_text_blocks(self):
        out = serialize_message(user([TextBlock(text="one"), TextBlock(text="two")]))
        assert "[USER]\none\n\ntwo\n[/USER]" == out

    def test_empty_content_skipped(self):
        assert serialize_message(user("")) == ""
        assert serialize_message(user([TextBlock(text="")])) == ""
        assert serialize_message(user([])) == ""

    def test_assistant_tool_use_becomes_fenced_tool_calls(self):
        msg = assistant(
            [
                TextBlock(text="Let me read it."),
                ToolUseBlock(id="toolu_1", name="Read", input={"file_path": "a.py"}),
            ]
        )
        out = serialize_message(msg)
        assert "Let me read it." in out
        assert "```json" in out
        # Round-trip: Phase 4 parser must read it back.
        calls, _ = parse_tool_calls_from_text(out)
        assert len(calls) == 1
        assert calls[0].name == "Read"
        assert calls[0].input == {"file_path": "a.py"}

    def test_user_tool_result_uses_tool_name(self):
        msg = user(
            [
                ToolResultBlock(
                    tool_use_id="toolu_1", content="file body", is_error=False
                )
            ]
        )
        out = serialize_message(msg, {"toolu_1": "Read"})
        assert "[TOOL RESULT: Read (toolu_1)]" in out
        assert "file body" in out

    def test_user_tool_result_error_flag(self):
        msg = user(
            [ToolResultBlock(tool_use_id="toolu_2", content="boom", is_error=True)]
        )
        out = serialize_message(msg, {"toolu_2": "Bash"})
        assert "ERROR" in out.splitlines()[1]  # inside [USER] wrapper

    def test_mixed_user_text_and_tool_result(self):
        msg = user(
            [
                TextBlock(text="here is the output:"),
                ToolResultBlock(tool_use_id="toolu_1", content="data"),
            ]
        )
        out = serialize_message(msg, {"toolu_1": "Read"})
        assert "here is the output:" in out
        assert "[TOOL RESULT: Read (toolu_1)]" in out

    def test_raw_dict_message(self):
        out = serialize_message({"role": "user", "content": "raw hello"})
        assert out == "[USER]\nraw hello\n[/USER]"

    def test_raw_dict_tool_result(self):
        msg = {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [{"type": "text", "text": "result text"}],
                    "is_error": False,
                }
            ],
        }
        out = serialize_message(msg, {"toolu_1": "Read"})
        assert "[TOOL RESULT: Read (toolu_1)]" in out
        assert "result text" in out

    def test_image_block_placeholder(self):
        msg = user([{"type": "image", "source": {"type": "base64", "data": "xx"}}])
        out = serialize_message(Message.model_validate(msg))
        assert "[image]" in out

    def test_unknown_block_dict_json_fallback(self):
        msg = user([{"type": "weird", "payload": 7}])
        out = serialize_message(msg)
        assert "weird" in out and "7" in out


# ── build_arena_prompt ──────────────────────────────────────────────


class TestBuildArenaPrompt:
    def test_single_user_no_system_no_tools(self):
        out = build_arena_prompt([user("hello")])
        assert out == "[USER]\nhello\n[/USER]"
        assert "[SYSTEM]" not in out

    def test_empty_messages(self):
        assert build_arena_prompt([]) == ""
        assert build_arena_prompt(None) == ""

    def test_system_header_first(self):
        out = build_arena_prompt([user("hi")], system="Be brief.")
        assert out.startswith("[SYSTEM]\nBe brief.\n[/SYSTEM]")
        assert out.index("Be brief.") < out.index("[USER]")

    def test_system_block_list_header(self):
        out = build_arena_prompt(
            [user("hi")], system=[{"type": "text", "text": "sys text"}]
        )
        assert "sys text" in out

    def test_tools_in_header_with_system(self):
        out = build_arena_prompt([user("hi")], system="Sys.", tools=[READ_TOOL])
        assert "You have access to the following tools" in out
        assert "- name: Read" in out
        # System text precedes tool instructions (Phase 3 order)
        assert out.index("Sys.") < out.index("You have access")

    def test_tools_only_header_no_system(self):
        out = build_arena_prompt([user("hi")], tools=[READ_TOOL])
        assert out.startswith("[SYSTEM]\nYou have access")
        assert "- name: Read" in out

    def test_tools_as_raw_dicts(self):
        out = build_arena_prompt(
            [user("hi")],
            tools=[{"name": "Bash", "description": "run", "input_schema": {}}],
        )
        assert "- name: Bash" in out

    def test_multi_turn_order_and_labels(self):
        messages = [
            user("first question"),
            assistant("first answer"),
            user("second question"),
            assistant("second answer"),
        ]
        out = build_arena_prompt(messages)
        positions = [
            out.index("first question"),
            out.index("first answer"),
            out.index("second question"),
            out.index("second answer"),
        ]
        assert positions == sorted(positions)
        assert out.count("[USER]") == 2
        assert out.count("[ASSISTANT]") == 2
        assert "[/USER]" in out and "[/ASSISTANT]" in out

    def test_full_agentic_loop(self):
        """The Claude Code loop: ask → tool_use → tool_result → continue."""
        messages = [
            user("why does cache.py fail?"),
            assistant(
                [
                    TextBlock(text="I'll inspect it."),
                    ToolUseBlock(
                        id="toolu_1", name="Read", input={"file_path": "cache.py"}
                    ),
                ]
            ),
            user(
                [
                    ToolResultBlock(
                        tool_use_id="toolu_1",
                        content="def cache(): ...",
                        is_error=False,
                    )
                ]
            ),
        ]
        out = build_arena_prompt(messages, system="You are Claude.", tools=[READ_TOOL])

        # Header, turns and result all present, in order
        assert out.index("You are Claude.") < out.index("why does cache.py fail?")
        assert out.index("why does cache.py fail?") < out.index("I'll inspect it.")
        assert out.index("I'll inspect it.") < out.index("[TOOL RESULT: Read (toolu_1)]")
        assert "def cache(): ..." in out
        # The prior tool call is replayed in the model's own format
        calls, _ = parse_tool_calls_from_text(out)
        assert [c.name for c in calls] == ["Read"]
        assert calls[0].input == {"file_path": "cache.py"}

    def test_tool_result_with_unknown_id_still_shown(self):
        messages = [
            user([ToolResultBlock(tool_use_id="toolu_gone", content="orphan data")])
        ]
        out = build_arena_prompt(messages)
        assert "[TOOL RESULT (toolu_gone)]" in out
        assert "orphan data" in out

    def test_empty_messages_skipped_but_header_kept(self):
        out = build_arena_prompt([user(""), user("real")], system="S")
        assert out.count("[USER]") == 1
        assert "real" in out

    def test_header_only_when_no_messages(self):
        out = build_arena_prompt([], system="only system")
        assert out == "[SYSTEM]\nonly system\n[/SYSTEM]"

    def test_raw_dict_messages_end_to_end(self):
        messages = [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Bash",
                        "input": {"command": "ls"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "file.txt",
                        "is_error": False,
                    }
                ],
            },
        ]
        out = build_arena_prompt(messages)
        assert "[TOOL RESULT: Bash (t1)]" in out
        assert "file.txt" in out

    def test_deterministic(self):
        messages = [user("a"), assistant("b")]
        assert build_arena_prompt(messages, tools=[READ_TOOL]) == build_arena_prompt(
            messages, tools=[READ_TOOL]
        )


# ── Trimming ────────────────────────────────────────────────────────


class TestBuildArenaPromptTrimming:
    def test_under_limit_unchanged_no_marker(self):
        out = build_arena_prompt([user("small")], max_chars=10_000)
        assert "omitted" not in out

    def test_drops_oldest_keeps_newest_and_header(self):
        messages = [user(f"message-{i} " + "x" * 200) for i in range(10)]
        out = build_arena_prompt(
            messages, system="HEADER", tools=[READ_TOOL], max_chars=1500
        )
        assert len(out) <= 1500
        # Header always preserved
        assert "HEADER" in out
        assert "- name: Read" in out
        # Newest kept, oldest dropped, marker present
        assert "message-9" in out
        assert "message-0" not in out
        assert "omitted" in out

    def test_omitted_count_in_marker(self):
        # Each turn ~220 chars; limit fits roughly the newest 3.
        messages = [user(f"turn-{i}-" + "y" * 200) for i in range(10)]
        out = build_arena_prompt(messages, max_chars=800)
        assert len(out) <= 800
        import re

        m = re.search(r"omitted (\d+) earlier", out)
        assert m is not None
        omitted = int(m.group(1))
        kept_turns = sum(f"turn-{i}-" in out for i in range(10))
        assert omitted + kept_turns == 10
        # Kept turns are the newest ones
        assert "turn-9-" in out

    def test_single_huge_message_middle_truncated(self):
        huge = "START" + "m" * 50_000 + "END"
        out = build_arena_prompt([user(huge)], system="SYS", max_chars=1000)
        assert len(out) <= 1000
        assert "SYS" in out  # header preserved
        assert "START" in out  # head kept
        assert "END" in out  # tail kept
        assert "truncated" in out

    def test_huge_tool_result_tail_preserved(self):
        result = "first lines\n" + "log line\n" * 5000 + "FINAL ERROR: boom"
        messages = [
            assistant([ToolUseBlock(id="t1", name="Bash", input={"command": "make"})]),
            user([ToolResultBlock(tool_use_id="t1", content=result)]),
        ]
        out = build_arena_prompt(messages, max_chars=1200)
        assert len(out) <= 1200
        assert "FINAL ERROR: boom" in out
        assert "[TOOL RESULT: Bash (t1)]" in out

    def test_tiny_limit_still_bounds_output(self):
        messages = [user("hello world this is a long-ish message" * 10)]
        out = build_arena_prompt(messages, system="S" * 500, max_chars=200)
        assert len(out) <= 200

    def test_none_limit_unlimited(self):
        messages = [user("q" * 5000), user("r" * 5000)]
        out = build_arena_prompt(messages, max_chars=None)
        assert len(out) > 10_000
        assert "omitted" not in out

    def test_tool_name_survives_trimming_of_its_call(self):
        # Only the tool_use turn is trimmed away (limit sized between
        # the full transcript ~727 chars and the post-drop ~658);
        # its result must still be labelled with the tool name
        # (map built pre-trim).
        filler = "filler " + "z" * 250
        messages = [
            assistant([ToolUseBlock(id="t1", name="Read", input={"file_path": "a"})]),
            user([ToolResultBlock(tool_use_id="t1", content="RESULT BODY")]),
            user(filler),
            user(filler + " newer"),
        ]
        out = build_arena_prompt(messages, max_chars=700)
        assert len(out) <= 700
        assert "[TOOL RESULT: Read (t1)]" in out
        assert "RESULT BODY" in out


# ── build_arena_prompt_from_request ─────────────────────────────────


class TestBuildFromRequest:
    def test_request_object(self):
        req = MessagesRequest(
            model="arena/test",
            system="Sys prompt",
            tools=[READ_TOOL],
            messages=[
                user("do it"),
                assistant(
                    [ToolUseBlock(id="toolu_1", name="Read", input={"file_path": "x"})]
                ),
                user([ToolResultBlock(tool_use_id="toolu_1", content="contents")]),
            ],
            max_tokens=100,
        )
        out = build_arena_prompt_from_request(req)
        assert "Sys prompt" in out
        assert "- name: Read" in out
        assert "[TOOL RESULT: Read (toolu_1)]" in out
        assert "contents" in out

    def test_request_with_max_chars(self):
        req = MessagesRequest(
            model="arena/test",
            messages=[user("a" * 3000)],
            max_tokens=100,
        )
        out = build_arena_prompt_from_request(req, max_chars=500)
        assert len(out) <= 500


# ── extract_last_user_text ──────────────────────────────────────────


class TestExtractLastUserText:
    def test_picks_last_user_text_block(self):
        messages = [user("first"), assistant("reply"), user([TextBlock(text="last")])]
        assert extract_last_user_text(messages) == "last"

    def test_string_content(self):
        assert extract_last_user_text([user("plain")]) == "plain"

    def test_tool_result_only_turn_returns_result_text(self):
        messages = [
            user("run it"),
            user([ToolResultBlock(tool_use_id="t1", content="tool output")]),
        ]
        assert extract_last_user_text(messages) == "tool output"

    def test_no_user_message(self):
        assert extract_last_user_text([assistant("only assistant")]) == ""
        assert extract_last_user_text([]) == ""
        assert extract_last_user_text(None) == ""
