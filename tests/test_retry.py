"""Tests for Phase 7 — retry/backoff helpers."""

from datetime import datetime, timedelta, timezone

import pytest

from arena_bridge.utils.retry import (
    backoff_delay,
    is_retryable_status,
    parse_retry_after,
    retry_with_backoff,
)


class FakeSleep:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


# ── is_retryable_status ─────────────────────────────────────────────


class TestIsRetryableStatus:
    @pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
    def test_retryable(self, code):
        assert is_retryable_status(code)

    @pytest.mark.parametrize("code", [200, 400, 401, 403, 404, 422])
    def test_not_retryable(self, code):
        assert not is_retryable_status(code)


# ── parse_retry_after ───────────────────────────────────────────────


class TestParseRetryAfter:
    def test_delta_seconds(self):
        assert parse_retry_after({"Retry-After": "120"}) == 120.0

    def test_delta_seconds_zero(self):
        assert parse_retry_after({"retry-after": "0"}) == 0.0

    def test_missing_header(self):
        assert parse_retry_after({}) is None
        assert parse_retry_after(None) is None

    def test_unparseable(self):
        assert parse_retry_after({"Retry-After": "soon"}) is None

    def test_http_date(self):
        now = datetime(2030, 10, 21, 7, 28, 0, tzinfo=timezone.utc)
        when = now + timedelta(seconds=90)
        header = when.strftime("%a, %d %b %Y %H:%M:%S GMT")
        assert parse_retry_after({"Retry-After": header}, now=now) == 90.0

    def test_http_date_in_past_clamps_to_zero(self):
        now = datetime(2030, 10, 21, 7, 28, 0, tzinfo=timezone.utc)
        header = "Wed, 21 Oct 2030 07:00:00 GMT"
        assert parse_retry_after({"Retry-After": header}, now=now) == 0.0


# ── backoff_delay ───────────────────────────────────────────────────


class TestBackoffDelay:
    def test_exponential_growth(self):
        assert backoff_delay(1, base_delay=1.0, max_delay=None) == 1.0
        assert backoff_delay(2, base_delay=1.0, max_delay=None) == 2.0
        assert backoff_delay(3, base_delay=1.0, max_delay=None) == 4.0
        assert backoff_delay(4, base_delay=1.0, max_delay=None) == 8.0

    def test_capped_at_max_delay(self):
        assert backoff_delay(10, base_delay=1.0, max_delay=60.0) == 60.0

    def test_retry_after_wins_when_larger(self):
        assert backoff_delay(1, base_delay=1.0, max_delay=None, retry_after=30) == 30.0

    def test_retry_after_smaller_than_backoff_keeps_backoff(self):
        assert backoff_delay(3, base_delay=2.0, max_delay=None, retry_after=1) == 8.0

    def test_retry_after_capped_by_max_delay(self):
        assert backoff_delay(1, base_delay=1.0, max_delay=45, retry_after=600) == 45.0

    def test_jitter_within_bounds(self, monkeypatch):
        monkeypatch.setattr(
            "arena_bridge.utils.retry.random.uniform", lambda a, b: b
        )
        delay = backoff_delay(1, base_delay=10.0, max_delay=None, jitter=True)
        assert delay == pytest.approx(11.0)

    def test_never_negative(self):
        assert backoff_delay(1, base_delay=-5, max_delay=None) >= 0.0


# ── retry_with_backoff ──────────────────────────────────────────────


class TestRetryWithBackoff:
    @pytest.mark.asyncio
    async def test_success_first_try_no_sleep(self):
        sleep = FakeSleep()
        calls = 0

        async def fn():
            nonlocal calls
            calls += 1
            return "ok"

        result = await retry_with_backoff(fn, sleep=sleep)
        assert result == "ok"
        assert calls == 1
        assert sleep.delays == []

    @pytest.mark.asyncio
    async def test_succeeds_after_two_failures(self):
        sleep = FakeSleep()
        attempts = {"n": 0}

        async def fn():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise ConnectionError("flaky")
            return "recovered"

        result = await retry_with_backoff(fn, base_delay=0.5, sleep=sleep)
        assert result == "recovered"
        assert attempts["n"] == 3
        assert sleep.delays == [0.5, 1.0]

    @pytest.mark.asyncio
    async def test_exhaustion_raises_last_exception(self):
        sleep = FakeSleep()

        async def fn():
            raise ValueError("always broken")

        with pytest.raises(ValueError, match="always broken"):
            await retry_with_backoff(fn, max_attempts=3, base_delay=0.1, sleep=sleep)
        # Sleeps happen only *between* attempts: 2 sleeps for 3 attempts.
        assert sleep.delays == [0.1, 0.2]

    @pytest.mark.asyncio
    async def test_non_retryable_exception_propagates_immediately(self):
        sleep = FakeSleep()
        calls = 0

        async def fn():
            nonlocal calls
            calls += 1
            raise KeyError("nope")

        with pytest.raises(KeyError):
            await retry_with_backoff(
                fn, exceptions=(ConnectionError,), sleep=sleep
            )
        assert calls == 1
        assert sleep.delays == []

    @pytest.mark.asyncio
    async def test_max_attempts_one_never_sleeps(self):
        sleep = FakeSleep()

        async def fn():
            raise RuntimeError("x")

        with pytest.raises(RuntimeError):
            await retry_with_backoff(fn, max_attempts=1, sleep=sleep)
        assert sleep.delays == []

    @pytest.mark.asyncio
    async def test_invalid_max_attempts(self):
        async def fn():
            return 1

        with pytest.raises(ValueError):
            await retry_with_backoff(fn, max_attempts=0, sleep=FakeSleep())

    @pytest.mark.asyncio
    async def test_retry_after_attribute_honoured(self):
        sleep = FakeSleep()
        attempts = {"n": 0}

        class RateLimited(Exception):
            retry_after = 17.0

        async def fn():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RateLimited()
            return "ok"

        result = await retry_with_backoff(
            fn, base_delay=0.5, max_delay=None, sleep=sleep
        )
        assert result == "ok"
        assert sleep.delays == [17.0]

    @pytest.mark.asyncio
    async def test_retry_after_ignored_when_disabled(self):
        sleep = FakeSleep()
        attempts = {"n": 0}

        class RateLimited(Exception):
            retry_after = 999.0

        async def fn():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RateLimited()
            return "ok"

        await retry_with_backoff(
            fn,
            base_delay=0.25,
            max_delay=None,
            respect_retry_after=False,
            sleep=sleep,
        )
        assert sleep.delays == [0.25]

    @pytest.mark.asyncio
    async def test_attempt_failures_logged_structured(self, caplog):
        import logging

        async def fn():
            raise ConnectionError("secret response body")

        with caplog.at_level(logging.WARNING, logger="arena_bridge.utils.retry"):
            with pytest.raises(ConnectionError):
                await retry_with_backoff(
                    fn, max_attempts=2, base_delay=0.1, sleep=FakeSleep()
                )
        records = [r for r in caplog.records if getattr(r, "event", None) == "retry_attempt"]
        assert len(records) == 1
        assert records[0].attempt == 1
        assert records[0].max_attempts == 2
        assert records[0].error_type == "ConnectionError"
        # Exception *text* (may embed response bodies) is not logged.
        assert "secret response body" not in caplog.text
