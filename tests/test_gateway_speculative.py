"""Tests for post-v1 — speculative tool streaming + image forwarding."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from arena_bridge.arena.client import ArenaConnectionError, _build_payload
from arena_bridge.config import BridgeConfig
from arena_bridge.main import create_app
from arena_bridge.server.gateway import (
    _safe_prefix_len,
    extract_latest_user_images,
)
from arena_bridge.server.schemas import MessagesRequest
from arena_bridge.server.sse import parse_sse_stream

TOOLS = [{
    "name": "Read",
    "description": "Read a file",
    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
}]
DEFAULT_UUID = "11111111-2222-3333-4444-555555555555"


class FakeArenaClient:
    def __init__(self, *, chunks=None, error=None, error_after=None):
        self.chunks = chunks or []
        self.error = error
        self.error_after = error_after
        self.stream_calls: list[tuple[str, str]] = []
        self.attachments_seen: list = []

    async def has_valid_session(self) -> bool:
        return True

    async def send_message(self, text: str, model_id: str, attachments=None) -> str:
        self.attachments_seen.append(attachments)
        return "".join(self.chunks)

    async def send_message_stream(self, text: str, model_id: str, attachments=None):
        self.stream_calls.append((text, model_id))
        self.attachments_seen.append(attachments)
        for i, chunk in enumerate(self.chunks):
            if self.error_after is not None and i == self.error_after:
                raise self.error
            yield chunk
        if self.error_after is not None and self.error_after >= len(self.chunks):
            raise self.error


def make_client(fake: FakeArenaClient) -> TestClient:
    app = create_app(
        BridgeConfig(gateway_mode="live", default_model_id=DEFAULT_UUID),
        arena_client=fake,
    )
    return TestClient(app)


def reconstruct(events):
    blocks: dict[int, dict] = {}
    partials: dict[int, str] = {}
    stop_reason = None
    for name, data in events:
        if name == "content_block_start":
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
    return [blocks[i] for i in sorted(blocks)], stop_reason


def delta_texts(events):
    return [
        d["delta"]["text"]
        for n, d in events
        if n == "content_block_delta" and d["delta"]["type"] == "text_delta"
    ]


def stream_with_tools(client: TestClient, content="go"):
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "max_tokens": 100,
        "tools": TOOLS,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    return parse_sse_stream(r.text)


def norm(text: str) -> str:
    return " ".join(text.split())


# ── _safe_prefix_len holdback logic ─────────────────────────────────


class TestSafePrefixLen:
    def test_plain_text_fully_safe(self):
        assert _safe_prefix_len("hello world") == len("hello world")

    def test_fence_start_held(self):
        assert _safe_prefix_len("abc```json") == 3

    def test_split_fence_suffix_held(self):
        assert _safe_prefix_len("abc``") == 3
        assert _safe_prefix_len("abc`") == 3

    def test_bare_toolcall_partial_held(self):
        assert _safe_prefix_len('abc\n{"tool_') == 4

    def test_innocent_line_start_json_not_held(self):
        text = 'abc\n{"other": 1}'
        assert _safe_prefix_len(text) == len(text)

    def test_xml_partial_held(self):
        assert _safe_prefix_len("abc<tool_") == 3

    def test_midline_brace_not_held(self):
        text = 'value is {"tool_calls": x}'
        assert _safe_prefix_len(text) == len(text)


# ── Speculative streaming behaviour ─────────────────────────────────


class TestSpeculativeStreaming:
    def test_fence_split_across_deltas(self):
        fake = FakeArenaClient(chunks=[
            "I'll read it.\n",
            "``",
            '`json\n{"tool_calls": [{"name": "Read", "arguments": {"fi',
            'le_path": "x.py"}}]}\n```\n',
        ])
        events = stream_with_tools(make_client(fake))
        # No tool-call syntax ever leaked as text
        for text in delta_texts(events):
            assert "```" not in text
            assert "tool_calls" not in text
        content, stop_reason = reconstruct(events)
        assert stop_reason == "tool_use"
        assert norm(content[0]["text"]) == "I'll read it."
        tool = next(b for b in content if b["type"] == "tool_use")
        assert tool["input"] == {"file_path": "x.py"}

    def test_bare_json_split_across_deltas(self):
        fake = FakeArenaClient(chunks=[
            "Checking.\n{\"tool",
            '_calls": [{"name": "Bash", "arguments": {"command": "ls"}}]}',
        ])
        events = stream_with_tools(make_client(fake))
        for text in delta_texts(events):
            assert "tool_calls" not in text
        content, stop_reason = reconstruct(events)
        assert stop_reason == "tool_use"
        assert norm(content[0]["text"]) == "Checking."
        tool = next(b for b in content if b["type"] == "tool_use")
        assert tool["name"] == "Bash"
        assert tool["input"] == {"command": "ls"}

    def test_xml_tag_split_across_deltas(self):
        fake = FakeArenaClient(chunks=[
            "Using tool.\n<tool_",
            'call>{"name": "Read", "arguments": {"file_path": "y"}}</tool_call>',
        ])
        events = stream_with_tools(make_client(fake))
        for text in delta_texts(events):
            assert "<tool_call>" not in text
        content, _ = reconstruct(events)
        tool = next(b for b in content if b["type"] == "tool_use")
        assert tool["input"] == {"file_path": "y"}

    def test_innocent_code_fence_flushes_intact(self):
        output = "Here:\n```python\nprint(1)\n```\nAll done"
        fake = FakeArenaClient(chunks=[output[:10], output[10:]])
        events = stream_with_tools(make_client(fake))
        content, stop_reason = reconstruct(events)
        assert stop_reason == "end_turn"
        assert content == [{"type": "text", "text": output}]

    def test_pure_tool_call_has_no_text_block(self):
        fake = FakeArenaClient(chunks=[
            '```json\n{"tool_calls": [{"name": "Read", "arguments": {"file_path": "x"}}]}\n```'
        ])
        events = stream_with_tools(make_client(fake))
        content, stop_reason = reconstruct(events)
        assert stop_reason == "tool_use"
        assert len(content) == 1
        assert content[0]["type"] == "tool_use"

    def test_preamble_and_post_text_preserved(self):
        fake = FakeArenaClient(chunks=[
            'Before\n\n```json\n{"tool_calls": [{"name": "Read", "arguments": {}}]}\n```\n\nAfter'
        ])
        events = stream_with_tools(make_client(fake))
        content, _ = reconstruct(events)
        assert norm(content[0]["text"]) == "Before After"

    def test_mid_stream_error_after_prose(self):
        fake = FakeArenaClient(
            chunks=["Hello prose. ", "more"],
            error=ArenaConnectionError("down"),
            error_after=1,
        )
        events = stream_with_tools(make_client(fake))
        names = [n for n, _ in events]
        assert names[0] == "message_start"
        assert events[-1][0] == "error"
        assert events[-1][1]["error"]["type"] == "api_error"
        assert "message_stop" not in names
        # The prose delta before the failure was streamed live
        assert delta_texts(events) == ["Hello prose. "]


# ── Image extraction ────────────────────────────────────────────────


def request_with(messages) -> MessagesRequest:
    return MessagesRequest.model_validate(
        {"model": "arena/test", "messages": messages, "max_tokens": 10}
    )


class TestExtractLatestUserImages:
    def test_base64_direct_block(self):
        req = request_with([{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
            ],
        }])
        atts = extract_latest_user_images(req.messages)
        assert atts == [{
            "type": "image",
            "mediaType": "image/jpeg",
            "url": "data:image/jpeg;base64,QUJD",
        }]

    def test_url_source(self):
        req = request_with([{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
            ],
        }])
        assert extract_latest_user_images(req.messages) == [
            {"type": "image", "url": "https://x/y.png"}
        ]

    def test_only_latest_user_turn_mined(self):
        img = {"type": "image", "source": {"type": "url", "url": "https://x/a.png"}}
        req = request_with([
            {"role": "user", "content": [img]},
            {"role": "assistant", "content": "seen"},
            {"role": "user", "content": "no image now"},
        ])
        assert extract_latest_user_images(req.messages) == []

    def test_tool_result_image_in_latest_turn(self):
        req = request_with([{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    {"type": "text", "text": "screenshot"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "REVG"}},
                ],
            }],
        }])
        atts = extract_latest_user_images(req.messages)
        assert len(atts) == 1
        assert atts[0]["url"] == "data:image/png;base64,REVG"

    def test_cap_at_four(self):
        blocks = [
            {"type": "image", "source": {"type": "url", "url": f"https://x/{i}.png"}}
            for i in range(6)
        ]
        req = request_with([{"role": "user", "content": blocks}])
        assert len(extract_latest_user_images(req.messages)) == 4

    def test_oversized_base64_skipped(self):
        req = request_with([{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png",
                    "data": "A" * 15_000_001}},
            ],
        }])
        assert extract_latest_user_images(req.messages) == []

    def test_no_user_messages(self):
        req = request_with([{"role": "assistant", "content": "hi"}])
        assert extract_latest_user_images(req.messages) == []


# ── Attachment forwarding ───────────────────────────────────────────


class TestAttachmentForwarding:
    def test_live_request_carries_attachments(self):
        fake = FakeArenaClient(chunks=["seen it"])
        client = make_client(fake)
        body = {
            "model": "arena/test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "QUJD"}},
                ],
            }],
            "max_tokens": 100,
        }
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        assert fake.attachments_seen[0] == [{
            "type": "image",
            "mediaType": "image/png",
            "url": "data:image/png;base64,QUJD",
        }]

    def test_payload_shape(self):
        atts = [{"type": "image", "url": "data:image/png;base64,QUJD"}]
        payload = _build_payload("sid", "mid", "text", atts)
        assert payload["userMessage"]["experimentalAttachments"] == atts
        # Default stays the historical empty list
        assert _build_payload("sid", "mid", "text")["userMessage"][
            "experimentalAttachments"
        ] == []
