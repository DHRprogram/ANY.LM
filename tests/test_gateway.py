"""Tests for Phase 8 — gateway live/echo/auto wiring + optional API key."""

from __future__ import annotations

import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from arena_bridge.arena.client import (
    ArenaAuthError,
    ArenaConnectionError,
    ArenaRateLimitError,
)
from arena_bridge.config import BridgeConfig
from arena_bridge.main import create_app
from arena_bridge.server.sse import parse_sse_stream

DEFAULT_UUID = "11111111-2222-3333-4444-555555555555"
REGISTRY_UUID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class FakeArenaClient:
    def __init__(self, *, valid=True, output="Hello from Arena", chunks=None, error=None):
        self.valid = valid
        self.output = output
        self.chunks = chunks
        self.error = error
        self.calls: list[tuple[str, str]] = []
        self.stream_calls: list[tuple[str, str]] = []
        self.attachments_seen: list = []

    async def has_valid_session(self) -> bool:
        return self.valid

    async def send_message(self, text: str, model_id: str, attachments=None) -> str:
        self.calls.append((text, model_id))
        self.attachments_seen.append(attachments)
        if self.error is not None:
            raise self.error
        return self.output

    async def send_message_stream(self, text: str, model_id: str, attachments=None):
        self.stream_calls.append((text, model_id))
        self.attachments_seen.append(attachments)
        if self.error is not None:
            raise self.error
        for chunk in self.chunks if self.chunks is not None else [self.output]:
            yield chunk

    async def close(self):
        pass


def reconstruct(events):
    """Minimal SDK-style reassembly for assertions."""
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
    content = [blocks[i] for i in sorted(blocks)]
    return content, stop_reason


def make_client(fake: FakeArenaClient, **cfg_kwargs) -> TestClient:
    cfg_kwargs.setdefault("gateway_mode", "live")
    cfg_kwargs.setdefault("default_model_id", DEFAULT_UUID)
    app = create_app(BridgeConfig(**cfg_kwargs), arena_client=fake)
    return TestClient(app)


def msg_body(content="do the thing", **extra):
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 100,
    }
    body.update(extra)
    return body


# ── Live non-streamed ───────────────────────────────────────────────


class TestLiveComplete:
    def test_text_completion_uses_default_model_and_full_prompt(self):
        fake = FakeArenaClient(output="Hello from Arena")
        client = make_client(fake)
        r = client.post("/v1/messages", json=msg_body("fix the bug"))
        assert r.status_code == 200
        data = r.json()
        assert data["content"] == [{"type": "text", "text": "Hello from Arena"}]
        assert data["stop_reason"] == "end_turn"
        assert len(fake.calls) == 1
        prompt, model_id = fake.calls[0]
        assert model_id == DEFAULT_UUID
        assert "fix the bug" in prompt
        assert "[USER]" in prompt

    def test_tool_call_parsed_from_live_output(self):
        output = (
            "I'll read it.\n\n```json\n"
            '{"tool_calls": [{"name": "Read", "arguments": {"file_path": "x.py"}}]}\n'
            "```\n"
        )
        fake = FakeArenaClient(output=output)
        client = make_client(fake)
        body = msg_body(tools=[{
            "name": "Read",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
        }])
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        data = r.json()
        assert data["stop_reason"] == "tool_use"
        tool_block = next(b for b in data["content"] if b["type"] == "tool_use")
        assert tool_block["name"] == "Read"
        assert tool_block["input"] == {"file_path": "x.py"}

    def test_requested_uuid_model_wins_over_default(self):
        fake = FakeArenaClient()
        client = make_client(fake)
        body = msg_body()
        body["model"] = REGISTRY_UUID
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        assert fake.calls[0][1] == REGISTRY_UUID

    def test_registry_alias_resolved(self, tmp_path: pathlib.Path):
        registry = tmp_path / "models.json"
        registry.write_text(json.dumps({"my-model": REGISTRY_UUID}))
        fake = FakeArenaClient()
        client = make_client(fake, default_model_id="", models_path=str(registry))
        body = msg_body()
        body["model"] = "my-model"
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        assert fake.calls[0][1] == REGISTRY_UUID


# ── Live streaming ──────────────────────────────────────────────────


class TestLiveStream:
    def test_no_tools_true_passthrough(self):
        fake = FakeArenaClient(chunks=["Hel", "lo", "!"])
        client = make_client(fake)
        r = client.post("/v1/messages", json=msg_body(stream=True))
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = parse_sse_stream(r.text)
        delta_texts = [
            d["delta"]["text"] for n, d in events if n == "content_block_delta"
        ]
        assert delta_texts == ["Hel", "lo", "!"]  # untouched upstream deltas
        content, stop_reason = reconstruct(events)
        assert content == [{"type": "text", "text": "Hello!"}]
        assert stop_reason == "end_turn"
        assert fake.stream_calls and fake.calls == []

    def test_tools_collected_then_structured(self):
        chunks = [
            "Reading now.\n\n```json\n{\"tool_calls\": [{\"name\": \"Read\", "
            '"arguments": {"file_path": "x.py"}}]}\n```',
        ]
        fake = FakeArenaClient(chunks=chunks)
        client = make_client(fake)
        body = msg_body(
            stream=True,
            tools=[{
                "name": "Read",
                "description": "Read",
                "input_schema": {"type": "object", "properties": {}},
            }],
        )
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        content, stop_reason = reconstruct(parse_sse_stream(r.text))
        assert stop_reason == "tool_use"
        tool_block = next(b for b in content if b["type"] == "tool_use")
        assert tool_block["name"] == "Read"
        assert tool_block["input"] == {"file_path": "x.py"}
        # Transport really streamed; client-facing emission was structured
        assert fake.stream_calls

    def test_stream_error_becomes_error_event(self):
        fake = FakeArenaClient(error=ArenaConnectionError("down"))
        client = make_client(fake)
        body = msg_body(
            stream=True,
            tools=[{"name": "Read", "description": "r", "input_schema": {}}],
        )
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        events = parse_sse_stream(r.text)
        assert events[-1][0] == "error"
        assert events[-1][1]["error"]["type"] == "api_error"


# ── Mode resolution ─────────────────────────────────────────────────


class TestModeResolution:
    def test_auto_live_when_valid_and_model(self):
        fake = FakeArenaClient(output="live!")
        client = make_client(fake, gateway_mode="auto")
        r = client.post("/v1/messages", json=msg_body())
        assert r.json()["content"][0]["text"] == "live!"

    def test_auto_echo_when_no_session(self):
        fake = FakeArenaClient(valid=False, output="unused")
        client = make_client(fake, gateway_mode="auto")
        r = client.post("/v1/messages", json=msg_body("hi"))
        assert r.status_code == 200
        assert r.json()["content"][0]["text"].startswith("[echo] ")
        assert fake.calls == []

    def test_auto_echo_when_no_model(self):
        fake = FakeArenaClient(valid=True, output="unused")
        client = make_client(fake, gateway_mode="auto", default_model_id="")
        r = client.post("/v1/messages", json=msg_body("hi"))
        assert r.json()["content"][0]["text"].startswith("[echo] ")
        assert fake.calls == []

    def test_echo_mode_never_calls_arena(self):
        fake = FakeArenaClient(output="unused")
        client = make_client(fake, gateway_mode="echo")
        r = client.post("/v1/messages", json=msg_body("hi"))
        assert r.json()["content"][0]["text"].startswith("[echo] ")
        assert fake.calls == [] and fake.stream_calls == []

    def test_live_no_model_is_503(self):
        fake = FakeArenaClient()
        client = make_client(fake, gateway_mode="live", default_model_id="")
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 503
        err = r.json()["error"]
        assert err["type"] == "api_error"
        assert "No Arena model" in err["message"]
        assert fake.calls == []

    def test_live_no_session_is_503(self):
        fake = FakeArenaClient(valid=False)
        client = make_client(fake, gateway_mode="live")
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 503
        assert "Not authenticated" in r.json()["error"]["message"]

    def test_invalid_mode_is_503(self):
        fake = FakeArenaClient()
        client = make_client(fake, gateway_mode="bogus")
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 503
        assert "Invalid gateway mode" in r.json()["error"]["message"]


# ── Live error mapping ──────────────────────────────────────────────


class TestLiveErrorMapping:
    def test_auth_error_401(self):
        fake = FakeArenaClient(error=ArenaAuthError("Authentication failed (401)."))
        client = make_client(fake)
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "authentication_error"

    def test_rate_limit_429(self):
        fake = FakeArenaClient(error=ArenaRateLimitError("slow", retry_after=3))
        client = make_client(fake)
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 429
        assert r.json()["error"]["type"] == "rate_limit_error"

    def test_connection_error_502(self):
        fake = FakeArenaClient(error=ArenaConnectionError("down"))
        client = make_client(fake)
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "api_error"


# ── Optional local API key ──────────────────────────────────────────


class TestApiKey:
    def make_keyed_client(self):
        fake = FakeArenaClient(output="unused")
        return make_client(fake, gateway_mode="echo", api_key="sekrit")

    def test_missing_key_rejected(self):
        client = self.make_keyed_client()
        r = client.post("/v1/messages", json=msg_body())
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "authentication_error"

    def test_wrong_key_rejected(self):
        client = self.make_keyed_client()
        r = client.post(
            "/v1/messages", json=msg_body(), headers={"x-api-key": "wrong"}
        )
        assert r.status_code == 401

    def test_x_api_key_accepted(self):
        client = self.make_keyed_client()
        r = client.post(
            "/v1/messages", json=msg_body(), headers={"x-api-key": "sekrit"}
        )
        assert r.status_code == 200

    def test_bearer_accepted(self):
        client = self.make_keyed_client()
        r = client.post(
            "/v1/messages",
            json=msg_body(),
            headers={"Authorization": "Bearer sekrit"},
        )
        assert r.status_code == 200

    def test_health_open_without_key(self):
        client = self.make_keyed_client()
        assert client.get("/health").status_code == 200
