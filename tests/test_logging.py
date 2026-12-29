"""Tests for Phase 7 — structured logging + route/history wiring."""

import io
import json
import logging

import pytest
from fastapi.testclient import TestClient

from arena_bridge.main import app
from arena_bridge.server.schemas import Message
from arena_bridge.translator.history import build_arena_prompt
from arena_bridge.utils.logging import JsonFormatter, log_event, setup_logging


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def restore_root_logging():
    """setup_logging tests rewire the root logger — put it back."""
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    yield
    root.handlers[:] = old_handlers
    root.setLevel(old_level)


def make_record(message="hello", **extras):
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname="x.py",
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in extras.items():
        setattr(record, key, value)
    return record


# ── JsonFormatter ───────────────────────────────────────────────────


class TestJsonFormatter:
    def test_basic_fields(self):
        out = JsonFormatter().format(make_record())
        payload = json.loads(out)
        assert payload["level"] == "INFO"
        assert payload["logger"] == "test.logger"
        assert payload["message"] == "hello"
        assert "timestamp" in payload
        # ISO-8601 UTC with offset
        assert payload["timestamp"].endswith("+00:00")

    def test_extra_fields_lifted(self):
        record = make_record("evt", event="evt", model="arena/x", chars=42)
        payload = json.loads(JsonFormatter().format(record))
        assert payload["event"] == "evt"
        assert payload["model"] == "arena/x"
        assert payload["chars"] == 42

    def test_standard_fields_not_duplicated(self):
        payload = json.loads(JsonFormatter().format(make_record()))
        for key in (
            "pathname", "lineno", "funcName", "args",
            "msecs", "relativeCreated", "thread", "process",
        ):
            assert key not in payload

    def test_exception_included(self):
        try:
            raise ValueError("kaput")
        except ValueError:
            record = make_record("failed")
            record.exc_info = __import__("sys").exc_info()
        payload = json.loads(JsonFormatter().format(record))
        assert "ValueError" in payload["exception"]
        assert "kaput" in payload["exception"]

    def test_non_serialisable_values_coerced(self):
        record = make_record("x", weird=object())
        payload = json.loads(JsonFormatter().format(record))
        assert "weird" in payload


# ── log_event ───────────────────────────────────────────────────────


class TestLogEvent:
    def test_event_becomes_message_and_field(self, caplog):
        logger = logging.getLogger("test.events")
        with caplog.at_level(logging.INFO, logger="test.events"):
            log_event(logger, "info", "thing_happened", count=3)
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.getMessage() == "thing_happened"
        assert record.event == "thing_happened"
        assert record.count == 3

    def test_int_level_accepted(self, caplog):
        logger = logging.getLogger("test.events2")
        with caplog.at_level(logging.WARNING, logger="test.events2"):
            log_event(logger, logging.WARNING, "careful")
        assert caplog.records[0].levelno == logging.WARNING

    def test_reserved_names_dropped_not_raised(self, caplog):
        logger = logging.getLogger("test.events3")
        with caplog.at_level(logging.INFO, logger="test.events3"):
            # "name"/"message" would raise via extra= if not filtered.
            log_event(logger, "info", "safe_event", name="sneaky", message="x")
        assert caplog.records[0].getMessage() == "safe_event"


# ── setup_logging ───────────────────────────────────────────────────


class TestSetupLogging:
    def test_json_format_writes_json_lines(self):
        stream = io.StringIO()
        setup_logging("debug", json_format=True, stream=stream)
        log_event(logging.getLogger("arena_bridge.test"), "info", "boot", version=1)
        lines = [l for l in stream.getvalue().splitlines() if l.strip()]
        assert len(lines) == 1
        payload = json.loads(lines[0])
        assert payload["message"] == "boot"
        assert payload["version"] == 1
        assert payload["level"] == "INFO"

    def test_text_format_is_human_readable(self):
        stream = io.StringIO()
        setup_logging("warning", json_format=False, stream=stream)
        log_event(logging.getLogger("arena_bridge.test"), "warning", "heads_up")
        out = stream.getvalue()
        assert "heads_up" in out
        assert "WARNING" in out

    def test_level_applied(self):
        setup_logging("error", json_format=True, stream=io.StringIO())
        assert logging.getLogger().level == logging.ERROR


# ── Route structured logs ───────────────────────────────────────────


class TestRouteLogging:
    def test_request_and_response_events(self, client: TestClient, caplog):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_tokens": 100,
            "tools": [{"name": "Bash", "description": "run", "input_schema": {}}],
        }
        with caplog.at_level(logging.INFO, logger="arena_bridge.server.routes"):
            r = client.post("/v1/messages", json=body)
        assert r.status_code == 200

        by_event = {}
        for record in caplog.records:
            event = getattr(record, "event", None)
            if event:
                by_event[event] = record

        assert "message_request" in by_event
        req = by_event["message_request"]
        assert req.model == "arena/test"
        assert req.stream is False
        assert req.message_count == 1
        assert req.tool_count == 1

        assert "message_response" in by_event
        resp = by_event["message_response"]
        assert resp.stop_reason in ("end_turn", "tool_use")
        assert resp.input_tokens >= 1
        assert isinstance(resp.duration_ms, float)

    def test_stream_request_logged_as_stream(self, client: TestClient, caplog):
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "max_tokens": 100,
        }
        with caplog.at_level(logging.INFO, logger="arena_bridge.server.routes"):
            client.post("/v1/messages", json=body)
        req = next(
            r for r in caplog.records if getattr(r, "event", None) == "message_request"
        )
        assert req.stream is True

    def test_message_content_never_logged(self, client: TestClient, caplog):
        secret = "TOP-SECRET-PROMPT-CONTENT-12345"
        body = {
            "model": "arena/test",
            "messages": [{"role": "user", "content": secret}],
            "max_tokens": 100,
        }
        with caplog.at_level(logging.DEBUG):
            client.post("/v1/messages", json=body)
        assert secret not in caplog.text


# ── History trimming logs ───────────────────────────────────────────


class TestHistoryTrimLogging:
    def test_trimming_logged_with_counts(self, caplog):
        messages = [Message(role="user", content=f"turn-{i} " + "x" * 300) for i in range(10)]
        with caplog.at_level(logging.WARNING, logger="arena_bridge.translator.history"):
            out = build_arena_prompt(messages, max_chars=800)
        assert len(out) <= 800
        records = [
            r for r in caplog.records if getattr(r, "event", None) == "history_trimmed"
        ]
        assert len(records) == 1
        assert records[0].omitted_messages >= 1
        assert records[0].max_chars == 800
        assert records[0].prompt_chars == len(out)
        # Content itself is never logged
        assert "turn-0" not in caplog.text

    def test_no_trim_no_warning(self, caplog):
        messages = [Message(role="user", content="small")]
        with caplog.at_level(logging.WARNING, logger="arena_bridge.translator.history"):
            build_arena_prompt(messages, max_chars=10_000)
        assert not any(
            getattr(r, "event", None) == "history_trimmed" for r in caplog.records
        )
