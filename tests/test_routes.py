"""Tests for Phase 1 — FastAPI echo endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from arena_bridge.main import app


@pytest.fixture()
def client():
    return TestClient(app)


# ── /health ─────────────────────────────────────────────────────────


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ── /v1/messages (echo mode) ────────────────────────────────────────


def test_echo_simple_string_message(client: TestClient):
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": "Hello, world!"}],
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    data = r.json()

    assert data["id"].startswith("msg_")
    assert data["type"] == "message"
    assert data["role"] == "assistant"
    assert data["model"] == "arena/test"
    assert data["stop_reason"] == "end_turn"
    assert len(data["content"]) == 1
    assert data["content"][0]["type"] == "text"
    # Phase 5: echo now carries the flattened transcript prompt
    text = data["content"][0]["text"]
    assert text.startswith("[echo] ")
    assert "Hello, world!" in text
    assert "[USER]" in text
    assert data["usage"]["input_tokens"] >= 1
    assert data["usage"]["output_tokens"] >= 1


def test_echo_block_content(client: TestClient):
    body = {
        "model": "arena/test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Block one."},
                    {"type": "text", "text": "Block two."},
                ],
            }
        ],
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    text = r.json()["content"][0]["text"]
    assert "Block one." in text
    assert "Block two." in text


def test_echo_includes_full_multi_turn_history(client: TestClient):
    """Phase 5 supersedes Phase 1's last-message-only echo: the whole
    transcript (minus anything trimmed) goes into the prompt."""
    body = {
        "model": "arena/test",
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Reply"},
            {"role": "user", "content": "Second"},
        ],
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    text = r.json()["content"][0]["text"]
    assert "First" in text
    assert "Reply" in text
    assert "Second" in text
    # Turn order preserved: First < Reply < Second
    assert text.index("First") < text.index("Reply") < text.index("Second")


def test_stream_returns_sse_events(client: TestClient):
    """Phase 6: stream=true returns an Anthropic SSE sequence (was 501)."""
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "event: message_start" in r.text
    assert "event: message_stop" in r.text
    assert "hi" in r.text


def test_tools_accepted_and_parsed_in_echo(client: TestClient):
    """Phase 3+4: tools are injected into prompt and parsed from response."""
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": "read /etc/hosts"}],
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
    data = r.json()

    # Should have both text and tool_use blocks
    assert len(data["content"]) >= 1
    block_types = [b["type"] for b in data["content"]]
    assert "text" in block_types
    assert "tool_use" in block_types

    # Find the tool_use block
    tool_block = next(b for b in data["content"] if b["type"] == "tool_use")
    assert tool_block["name"] == "read_file"
    assert "query" in tool_block["input"]

    # stop_reason should be "tool_use" when tools are called
    assert data["stop_reason"] == "tool_use"


def test_system_prompt_accepted(client: TestClient):
    body = {
        "model": "arena/test",
        "messages": [{"role": "user", "content": "hi"}],
        "system": "You are a pirate.",
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200


def test_agentic_loop_tool_result_turn(client: TestClient):
    """Phase 5: user -> assistant tool_use -> user tool_result round-trips."""
    body = {
        "model": "arena/test",
        "messages": [
            {"role": "user", "content": "why does cache.py fail?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I'll inspect it."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Read",
                        "input": {"file_path": "cache.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "def cache(): ..."}],
                        "is_error": False,
                    }
                ],
            },
        ],
        "max_tokens": 100,
    }
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    data = r.json()
    text = data["content"][0]["text"]
    assert "why does cache.py fail?" in text
    assert "[TOOL RESULT: Read (toolu_1)]" in text
    assert "def cache(): ..." in text
    # No tools defined in the request → the historical tool_use must
    # stay as transcript text, NOT be resurrected as a fresh call.
    assert data["stop_reason"] == "end_turn"
    assert all(b["type"] == "text" for b in data["content"])
    assert '"tool_calls"' in text
    # Order preserved across the loop
    assert text.index("why does cache.py fail?") < text.index(
        "[TOOL RESULT: Read (toolu_1)]"
    )


def test_long_history_echo_is_trimmed_to_bound(client: TestClient):
    """Phase 5 trimming is wired into the route (default 100k chars)."""
    messages = [
        {"role": "user", "content": f"turn-{i} " + "x" * 1000} for i in range(150)
    ]
    body = {"model": "arena/test", "messages": messages, "max_tokens": 100}
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    text = r.json()["content"][0]["text"]
    # Echo text = "[echo] " + prompt, prompt <= 100_000 chars
    assert len(text) <= 100_000 + len("[echo] ")
    assert "omitted" in text
    assert "turn-149" in text
    assert "turn-0 " not in text


def test_empty_messages(client: TestClient):
    body = {"model": "arena/test", "messages": [], "max_tokens": 100}
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200
    assert r.json()["content"][0]["text"] == "[echo] "
