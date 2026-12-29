"""Tests for Phase 6 — Anthropic SSE streaming emitter."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from arena_bridge.main import app
from arena_bridge.server.schemas import (
    MessagesResponse,
    ResponseTextBlock,
    ResponseToolUseBlock,
    Usage,
)
from arena_bridge.server.sse import (
    build_sse_stream,
    chunk_text,
    content_block_start_event,
    content_block_stop_event,
    error_event,
    format_sse_event,
    input_json_delta_event,
    iter_stream_events,
    message_delta_event,
    message_start_event,
    message_stop_event,
    parse_sse_stream,
    ping_event,
    stream_response_events,
    stream_text_deltas,
    text_delta_event,
)


@pytest.fixture()
def client():
    return TestClient(app)


def make_response(content, *, stop_reason="end_turn", input_tokens=10, output_tokens=5):
    return MessagesResponse(
        id="msg_test123",
        content=content,
        model="arena/test",
        stop_reason=stop_reason,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def reconstruct(events):
    """Reassemble a streamed message the way Anthropic's SDK does."""
    message = None
    blocks: dict[int, dict] = {}
    partials: dict[int, str] = {}
    stop_reason = None
    output_tokens = None
    for name, data in events:
        if name == "message_start":
            message = dict(data["message"])
        elif name == "content_block_start":
            idx = data["index"]
            blocks[idx] = dict(data["content_block"])
            if blocks[idx].get("type") == "tool_use":
                partials[idx] = ""
        elif name == "content_block_delta":
            idx = data["index"]
            delta = data["delta"]
            if delta["type"] == "text_delta":
                blocks[idx]["text"] = blocks[idx].get("text", "") + delta["text"]
            elif delta["type"] == "input_json_delta":
                partials[idx] = partials.get(idx, "") + delta["partial_json"]
        elif name == "content_block_stop":
            idx = data["index"]
            if partials.get(idx):
                blocks[idx]["input"] = json.loads(partials[idx])
        elif name == "message_delta":
            stop_reason = data["delta"]["stop_reason"]
            output_tokens = data["usage"]["output_tokens"]
    message = message or {}
    message["content"] = [blocks[i] for i in sorted(blocks)]
    message["stop_reason"] = stop_reason
    message["usage"] = {
        **(message.get("usage") or {}),
        "output_tokens": output_tokens,
    }
    return message


# ── format_sse_event / parse_sse_stream ─────────────────────────────


class TestFormatSSEEvent:
    def test_string_payload_with_event(self):
        out = format_sse_event('{"a":1}', event="message_stop")
        assert out == 'event: message_stop\ndata: {"a":1}\n\n'

    def test_string_payload_without_event(self):
        assert format_sse_event('{"a":1}') == 'data: {"a":1}\n\n'

    def test_dict_payload_compact_json(self):
        out = format_sse_event({"type": "ping"}, event="ping")
        assert out == 'event: ping\ndata: {"type":"ping"}\n\n'

    def test_unicode_not_escaped(self):
        out = format_sse_event({"text": "你好 🌍"}, event="content_block_delta")
        assert "你好 🌍" in out


class TestParseSSEStream:
    def test_roundtrip(self):
        raw = 'event: ping\ndata: {"type":"ping"}\n\n'
        events = parse_sse_stream(raw)
        assert events == [("ping", {"type": "ping"})]

    def test_comments_ignored_and_multiline_data_joined(self):
        raw = (
            ": keep-alive\n"
            "event: message_stop\n"
            'data: {"type":\n'
            'data: "message_stop"}\n'
            "\n"
        )
        events = parse_sse_stream(raw)
        assert events == [("message_stop", {"type": "message_stop"})]

    def test_accepts_line_iterable(self):
        lines = ['event: ping', 'data: {"type":"ping"}', ""]
        assert parse_sse_stream(lines) == [("ping", {"type": "ping"})]

    def test_trailing_event_without_blank_line_flushed(self):
        events = parse_sse_stream('event: ping\ndata: {"type":"ping"}')
        assert events == [("ping", {"type": "ping"})]


# ── chunk_text ──────────────────────────────────────────────────────


class TestChunkText:
    def test_empty(self):
        assert chunk_text("") == []

    def test_fixed_size_slices(self):
        assert chunk_text("abcdefghij", 3) == ["abc", "def", "ghi", "j"]

    def test_exact_multiple(self):
        assert chunk_text("aabbcc", 2) == ["aa", "bb", "cc"]

    def test_none_means_whole(self):
        assert chunk_text("hello world", None) == ["hello world"]

    def test_nonpositive_means_whole(self):
        assert chunk_text("hello", 0) == ["hello"]
        assert chunk_text("hello", -2) == ["hello"]

    def test_concatenation_lossless(self):
        text = "héllo 🌍\nline two " * 20
        assert "".join(chunk_text(text, 7)) == text


# ── Event builders ──────────────────────────────────────────────────


class TestEventBuilders:
    def test_message_start_shape(self):
        ev = message_start_event(message_id="msg_x", model="m", input_tokens=42)
        assert ev == {
            "type": "message_start",
            "message": {
                "id": "msg_x",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 42, "output_tokens": 0},
            },
        }

    def test_text_block_start_is_empty(self):
        ev = content_block_start_event(0, ResponseTextBlock(text="not yet"))
        assert ev["content_block"] == {"type": "text", "text": ""}

    def test_tool_block_start_has_empty_input(self):
        block = ResponseToolUseBlock(id="toolu_1", name="Read", input={"p": 1})
        ev = content_block_start_event(2, block)
        assert ev["index"] == 2
        assert ev["content_block"] == {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "Read",
            "input": {},
        }

    def test_delta_shapes(self):
        assert text_delta_event(1, "abc")["delta"] == {
            "type": "text_delta",
            "text": "abc",
        }
        assert input_json_delta_event(1, '{"a":')["delta"] == {
            "type": "input_json_delta",
            "partial_json": '{"a":',
        }

    def test_stop_and_delta_shapes(self):
        assert content_block_stop_event(3) == {
            "type": "content_block_stop",
            "index": 3,
        }
        assert message_delta_event(stop_reason="tool_use", output_tokens=9) == {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        }
        assert message_stop_event() == {"type": "message_stop"}
        assert ping_event() == {"type": "ping"}

    def test_error_shape(self):
        assert error_event("overloaded_error", "busy") == {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "busy"},
        }


# ── iter_stream_events ──────────────────────────────────────────────


class TestIterStreamEvents:
    def test_text_only_sequence(self):
        resp = make_response([ResponseTextBlock(text="hello world")])
        events = parse_sse_stream(build_sse_stream(resp, chunk_size=5))
        names = [n for n, _ in events]
        assert names[0] == "message_start"
        assert names[1] == "content_block_start"
        assert names[-2:] == ["message_delta", "message_stop"]
        # 11 chars / 5 = 3 text deltas, then block stop
        assert names[2:-2] == [
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
        ]
        for name, data in events:
            assert data["type"] == name

    def test_text_reconstruction(self):
        resp = make_response([ResponseTextBlock(text="hello world")], output_tokens=7)
        msg = reconstruct(parse_sse_stream(build_sse_stream(resp, chunk_size=4)))
        assert msg["id"] == "msg_test123"
        assert msg["model"] == "arena/test"
        assert msg["content"] == [{"type": "text", "text": "hello world"}]
        assert msg["stop_reason"] == "end_turn"
        assert msg["usage"] == {"input_tokens": 10, "output_tokens": 7}

    def test_tool_use_sequence_and_reconstruction(self):
        resp = make_response(
            [
                ResponseTextBlock(text="Let me read it."),
                ResponseToolUseBlock(
                    id="toolu_1",
                    name="Read",
                    input={"file_path": "cache.py", "limit": 20},
                ),
            ],
            stop_reason="tool_use",
        )
        events = parse_sse_stream(build_sse_stream(resp, chunk_size=8))
        names = [n for n, _ in events]
        assert names[0] == "message_start"
        assert names[-2:] == ["message_delta", "message_stop"]
        # Tool block starts with empty input; args arrive as partial_json
        starts = [d for n, d in events if n == "content_block_start"]
        assert starts[1]["index"] == 1
        assert starts[1]["content_block"]["input"] == {}

        msg = reconstruct(events)
        assert msg["content"][0] == {"type": "text", "text": "Let me read it."}
        tool = msg["content"][1]
        assert tool["type"] == "tool_use"
        assert tool["id"] == "toolu_1"
        assert tool["name"] == "Read"
        assert tool["input"] == {"file_path": "cache.py", "limit": 20}
        assert msg["stop_reason"] == "tool_use"

    def test_multiple_tool_blocks(self):
        resp = make_response(
            [
                ResponseToolUseBlock(id="toolu_a", name="A", input={"x": 1}),
                ResponseToolUseBlock(id="toolu_b", name="B", input={"y": [1, 2]}),
            ],
            stop_reason="tool_use",
        )
        msg = reconstruct(parse_sse_stream(build_sse_stream(resp, chunk_size=6)))
        assert [b["name"] for b in msg["content"]] == ["A", "B"]
        assert msg["content"][0]["input"] == {"x": 1}
        assert msg["content"][1]["input"] == {"y": [1, 2]}

    def test_empty_content_has_no_block_events(self):
        resp = make_response([])
        events = parse_sse_stream(build_sse_stream(resp))
        assert [n for n, _ in events] == [
            "message_start",
            "message_delta",
            "message_stop",
        ]

    def test_empty_text_block_no_deltas(self):
        resp = make_response([ResponseTextBlock(text="")])
        events = parse_sse_stream(build_sse_stream(resp))
        names = [n for n, _ in events]
        assert "content_block_delta" not in names
        msg = reconstruct(events)
        assert msg["content"] == [{"type": "text", "text": ""}]

    def test_chunk_size_none_single_delta(self):
        resp = make_response([ResponseTextBlock(text="x" * 5000)])
        events = parse_sse_stream(build_sse_stream(resp, chunk_size=None))
        deltas = [d for n, d in events if n == "content_block_delta"]
        assert len(deltas) == 1
        assert deltas[0]["delta"]["text"] == "x" * 5000

    def test_unicode_and_newlines_roundtrip(self):
        text = '你好 "quoted"\nsecond line 🌍'
        resp = make_response([ResponseTextBlock(text=text)])
        body = build_sse_stream(resp, chunk_size=4)
        # No raw newlines inside data payloads: every data line is JSON
        for line in body.splitlines():
            if line.startswith("data: "):
                json.loads(line[len("data: "):])
        msg = reconstruct(parse_sse_stream(body))
        assert msg["content"][0]["text"] == text

    def test_ping_after_message_start_when_enabled(self):
        resp = make_response([ResponseTextBlock(text="hi")])
        events = parse_sse_stream(build_sse_stream(resp, include_ping=True))
        assert events[1] == ("ping", {"type": "ping"})

    def test_no_ping_by_default(self):
        resp = make_response([ResponseTextBlock(text="hi")])
        names = [n for n, _ in parse_sse_stream(build_sse_stream(resp))]
        assert "ping" not in names

    def test_build_sse_stream_is_join_of_iter(self):
        resp = make_response([ResponseTextBlock(text="abc")])
        assert build_sse_stream(resp) == "".join(iter_stream_events(resp))

    def test_sync_iter_propagates_errors(self):
        class Boom:
            @property
            def id(self):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            list(iter_stream_events(Boom()))


# ── stream_response_events (async) ──────────────────────────────────


@pytest.mark.asyncio
async def test_async_stream_matches_sync():
    resp = make_response([ResponseTextBlock(text="streaming text here")])
    chunks = [c async for c in stream_response_events(resp, chunk_size=5)]
    assert "".join(chunks) == build_sse_stream(resp, chunk_size=5)


@pytest.mark.asyncio
async def test_async_stream_emits_error_event_on_failure():
    class Boom:
        @property
        def id(self):
            raise RuntimeError("upstream exploded")

    chunks = [c async for c in stream_response_events(Boom())]
    events = parse_sse_stream("".join(chunks))
    assert len(events) == 1
    name, data = events[0]
    assert name == "error"
    assert data["type"] == "error"
    assert data["error"]["type"] == "internal_error"
    assert "upstream exploded" in data["error"]["message"]


# ── Route integration ───────────────────────────────────────────────


class TestStreamingRoute:
    def test_stream_text_reconstructs_echo(self, client: TestClient):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "max_tokens": 100,
        }
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert "no-cache" in r.headers.get("cache-control", "")
        assert r.headers.get("x-accel-buffering") == "no"

        msg = reconstruct(parse_sse_stream(r.text))
        assert msg["type"] == "message"
        assert msg["role"] == "assistant"
        assert msg["model"] == "arena/test"
        assert msg["stop_reason"] == "end_turn"
        text = msg["content"][0]["text"]
        assert text.startswith("[echo] ")
        assert "Hello" in text
        assert msg["usage"]["input_tokens"] >= 1
        assert msg["usage"]["output_tokens"] >= 1

    def test_stream_with_tools_reconstructs_tool_use(self, client: TestClient):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "read /etc/hosts"}],
            "stream": True,
            "max_tokens": 100,
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
        }
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        msg = reconstruct(parse_sse_stream(r.text))
        assert msg["stop_reason"] == "tool_use"
        tool_blocks = [b for b in msg["content"] if b["type"] == "tool_use"]
        assert len(tool_blocks) == 1
        assert tool_blocks[0]["name"] == "read_file"
        assert tool_blocks[0]["input"] == {"query": "read /etc/hosts"}
        assert tool_blocks[0]["id"].startswith("toolu_")

    def test_stream_first_line_is_message_start(self, client: TestClient):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "max_tokens": 100,
        }
        with client.stream("POST", "/v1/messages", json=body) as r:
            assert r.status_code == 200
            first_lines = []
            for line in r.iter_lines():
                if line:
                    first_lines.append(line)
                if len(first_lines) >= 2:
                    break
        assert first_lines[0] == "event: message_start"
        assert first_lines[1].startswith("data: ")

    def test_non_stream_still_json(self, client: TestClient):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "max_tokens": 100,
        }
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        assert r.json()["type"] == "message"


# ── stream_text_deltas (Phase 8 live passthrough) ───────────────────


async def _delta_gen(chunks, error=None):
    for chunk in chunks:
        yield chunk
    if error is not None:
        raise error


class TestStreamTextDeltas:
    @pytest.mark.asyncio
    async def test_passthrough_events_and_reconstruction(self):
        frames = [
            f
            async for f in stream_text_deltas(
                _delta_gen(["Hel", "lo", "!"]), model="arena/test", input_tokens=9
            )
        ]
        events = parse_sse_stream("".join(frames))
        names = [n for n, _ in events]
        assert names == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        # Deltas pass through untouched (true token streaming)
        delta_texts = [
            d["delta"]["text"] for n, d in events if n == "content_block_delta"
        ]
        assert delta_texts == ["Hel", "lo", "!"]
        msg = reconstruct(events)
        assert msg["content"] == [{"type": "text", "text": "Hello!"}]
        assert msg["stop_reason"] == "end_turn"
        assert msg["usage"]["input_tokens"] == 9
        assert msg["id"].startswith("msg_")

    @pytest.mark.asyncio
    async def test_empty_deltas(self):
        frames = [f async for f in stream_text_deltas(_delta_gen([]), model="m")]
        msg = reconstruct(parse_sse_stream("".join(frames)))
        assert msg["content"] == [{"type": "text", "text": ""}]
        assert msg["usage"]["output_tokens"] == 0

    @pytest.mark.asyncio
    async def test_mid_stream_error_event_no_message_stop(self):
        frames = [
            f
            async for f in stream_text_deltas(
                _delta_gen(["a"], error=RuntimeError("boom")), model="m"
            )
        ]
        events = parse_sse_stream("".join(frames))
        names = [n for n, _ in events]
        assert names[0] == "message_start"
        assert "content_block_delta" in names
        assert names[-1] == "error"
        assert "message_stop" not in names
        error = events[-1][1]
        assert error["error"]["type"] == "api_error"
        assert "boom" in error["error"]["message"]

    @pytest.mark.asyncio
    async def test_rate_limit_error_type_mapping(self):
        class Throttled(Exception):
            retry_after = 5.0

        frames = [
            f
            async for f in stream_text_deltas(
                _delta_gen([], error=Throttled("slow down")), model="m"
            )
        ]
        events = parse_sse_stream("".join(frames))
        assert events[-1][0] == "error"
        assert events[-1][1]["error"]["type"] == "rate_limit_error"

    @pytest.mark.asyncio
    async def test_ping_when_enabled(self):
        frames = [
            f
            async for f in stream_text_deltas(
                _delta_gen(["x"]), model="m", include_ping=True
            )
        ]
        events = parse_sse_stream("".join(frames))
        assert events[1] == ("ping", {"type": "ping"})
