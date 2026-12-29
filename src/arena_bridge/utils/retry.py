"""Retry helpers (Phase 7).

Exponential backoff with optional server-directed delays:

* :func:`retry_with_backoff` — retry an async callable, honouring a
  ``retry_after`` attribute on the exception when present
  (``ArenaRateLimitError`` sets one from the ``Retry-After`` header).
* :func:`backoff_delay` — pure delay computation (unit-testable).
* :func:`parse_retry_after` — ``Retry-After`` header parsing
  (delta-seconds or HTTP-date).
* :func:`is_retryable_status` — transient HTTP status classification.

Attempt failures are logged as structured ``retry_attempt`` events
(exception *type* only — exception text can embed response bodies).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from .logging import log_event

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def is_retryable_status(status_code: int) -> bool:
    """True for transient statuses worth retrying (429 + 5xx subset)."""
    return status_code in RETRYABLE_STATUS_CODES


def log_retry_attempt(
    exc: BaseException, *, attempt: int, max_attempts: int, delay: float
) -> None:
    """Emit the structured ``retry_attempt`` event (type only, no text)."""
    log_event(
        logger,
        logging.WARNING,
        "retry_attempt",
        attempt=attempt,
        max_attempts=max_attempts,
        delay_seconds=round(delay, 3),
        error_type=type(exc).__name__,
    )


def parse_retry_after(
    headers: Mapping[str, str] | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse a ``Retry-After`` header into seconds-from-now.

    Handles both forms (RFC 9110 §10.2.3): delta-seconds
    (``Retry-After: 120``) and HTTP-date
    (``Retry-After: Wed, 21 Oct 2015 07:28:00 GMT``).  Returns
    ``None`` when absent/unparseable, ``0.0`` for dates in the past.
    """
    if not headers:
        return None
    value: str | None = None
    for key, val in headers.items():
        if key.lower() == "retry-after":
            value = val
            break
    if value is None:
        return None
    value = value.strip()
    if value.isdigit():
        return float(int(value))
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    return max(0.0, (when - reference).total_seconds())


def backoff_delay(
    attempt: int,
    *,
    base_delay: float = 1.0,
    max_delay: float | None = 60.0,
    retry_after: float | None = None,
    jitter: bool = False,
) -> float:
    """Delay before the retry following failed attempt ``attempt`` (1-based).

    Exponential: ``base_delay * 2 ** (attempt - 1)``, capped at
    ``max_delay``.  A server-provided ``retry_after`` wins over the
    computed value (but is still capped), because retrying sooner
    than the server asked only prolongs rate limiting.
    """
    computed = base_delay * (2 ** max(0, attempt - 1))
    if retry_after is not None:
        computed = max(computed, retry_after)
    if max_delay is not None:
        computed = min(computed, max_delay)
    computed = max(0.0, computed)
    if jitter and computed > 0:
        computed += random.uniform(0, computed * 0.1)
    return computed


async def retry_with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float | None = 60.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
    respect_retry_after: bool = True,
    jitter: bool = False,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> T:
    """Retry an async callable with exponential backoff.

    Args:
        fn: Async callable to retry (called once per attempt).
        max_attempts: Maximum number of attempts (>= 1).
        base_delay: Initial delay in seconds (doubles each retry).
        max_delay: Cap on any single delay (``None`` = uncapped).
        exceptions: Exception types that trigger a retry; anything
            else propagates immediately.
        respect_retry_after: Honour ``exc.retry_after`` when present.
        jitter: Add up to +10% random jitter to computed delays.
        sleep: Sleep callable (injectable for tests; defaults to
            ``asyncio.sleep`` looked up at call time).

    Returns:
        The return value of ``fn()``.

    Raises:
        ValueError: if ``max_attempts < 1``.
        The last exception if all attempts fail.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    sleeper = sleep if sleep is not None else asyncio.sleep

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except exceptions as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            retry_after = (
                getattr(exc, "retry_after", None) if respect_retry_after else None
            )
            delay = backoff_delay(
                attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                retry_after=retry_after,
                jitter=jitter,
            )
            log_retry_attempt(exc, attempt=attempt, max_attempts=max_attempts, delay=delay)
            await sleeper(delay)
    raise last_exc  # type: ignore[misc]  # pragma: no cover - unreachable
