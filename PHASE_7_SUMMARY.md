# Phase 7 — Retry, Session Refresh, Structured Logging

## Overview
The Arena client is now resilient: transient failures retry with
backoff (honouring `Retry-After`), a 401 triggers exactly one session
refresh, rotated session cookies from responses are persisted, and
the whole gateway emits structured logs (JSON optional) under a strict
**metadata-only** rule — prompt text, tool output and token values are
never logged (enforced by tests).

## Retry — `src/arena_bridge/utils/retry.py` (rewritten)
- `retry_with_backoff(fn, max_attempts=3, base_delay=1.0, max_delay=60,
  exceptions=…, respect_retry_after=True, jitter=False, sleep=None)`
  — injectable `sleep` for tests; non-listed exceptions propagate
  immediately; `max_attempts < 1` → `ValueError`.
- `backoff_delay(attempt, …)` — pure computation: exponential
  `base * 2^(attempt-1)`, capped; a server `retry_after` wins over the
  computed value (still capped); optional +10% jitter.
- `parse_retry_after(headers)` — delta-seconds **and** HTTP-date forms.
- `is_retryable_status()` — `{429, 500, 502, 503, 504}`.
- Failures logged as structured `retry_attempt` events with attempt /
  max_attempts / delay / error_type (exception *text* is never logged —
  it can embed response bodies).

## ArenaClient resilience — `arena/client.py`
Typed errors (all `RuntimeError` subclasses, backward compatible):
`ArenaError`, `ArenaAuthError`, `ArenaRateLimitError` (carries
`retry_after`/`status_code`), `ArenaServerError` (`status_code`),
`ArenaConnectionError`.

`send_message()` flow:
1. One request attempt (`_send_once`) per try; 429 → rate-limit error
   with parsed `Retry-After`, retryable 5xx → server error, transport
   errors → connection error, other 4xx → plain `ArenaError` (no retry).
2. Retryable failures loop through `retry_with_backoff`
   (constructor-tunable `max_attempts`, `retry_base_delay`,
   `retry_max_delay`, `sleep`).
3. **401 → refresh exactly once**, then one re-attempt (no loop):
   `refresh_session()` tries (a) an injected `session_refresher`
   callable (Phase 8 CLI/browser hook), then (b) reloading the session
   file if its token/`cf_clearance` changed (e.g. `arena-bridge login`
   run in another terminal mid-flight).
4. **Cookie capture**: `Set-Cookie` values on *every* response are
   checked for `arena-auth-prod-v1.0/.1` + `cf_clearance`; changes are
   merged (`ArenaSession.update_from_cookie_dict`, returns changed?)
   and persisted — this is what keeps a long-running gateway
   authenticated through Arena's token rotation.
5. Structured logs: `arena_request` / `arena_response` /
   `arena_empty_response` / `arena_session_refreshed` /
   `arena_session_updated` / `arena_auth_retry` — model id and char
   counts only.

## Structured logging — `src/arena_bridge/utils/logging.py` (rewritten)
- `JsonFormatter` — one JSON object per line: `timestamp` (UTC ISO),
  `level`, `logger`, `message`, plus any `extra=` fields; exceptions
  rendered under `exception`.
- `log_event(logger, level, event, **fields)` — event name doubles as
  message + `event` field; reserved LogRecord names are dropped
  instead of raising.
- `setup_logging(level, json_format=False, stream=None)` — backward
  compatible text mode; wired into the CLI `start` command via
  `ARENA_BRIDGE_LOG_LEVEL` / `ARENA_BRIDGE_LOG_FORMAT=json` env vars.
- Wired through: routes (`message_request`/`message_response` with
  model, stream, counts, tokens, `duration_ms`), history
  (`history_built` debug, `history_trimmed` warning with omitted
  count — trimming itself landed in P5), retry, client, and session IO.

Verified live: `ARENA_BRIDGE_LOG_FORMAT=json arena-bridge --port 8788`
emits e.g.
```json
{"timestamp": "...", "level": "INFO", "logger": "arena_bridge.server.routes",
 "message": "message_response", "event": "message_response",
 "model": "arena/test", "stream": true, "stop_reason": "end_turn",
 "input_tokens": 4, "output_tokens": 6, "duration_ms": 0.45}
```

## Config — `config.py`
New (all with defaults, TOML `[retry]` / `[logging]` sections, legacy
top-level `log_level` still honoured and overridden by `[logging]`):
`retry_max_attempts=3`, `retry_base_delay=1.0`, `retry_max_delay=120.0`,
`log_format="text"`. Phase 8 passes these into `ArenaClient`/`setup_logging`.

## Tests — 274 passing (was 201; +73)
- `tests/test_retry.py` (new): status classification, `Retry-After`
  parsing (both forms, past-date clamp), backoff math/caps/jitter,
  success-after-failures, exhaustion, non-retryable propagation,
  `retry_after` honoured/ignored, structured attempt logs without
  exception text.
- `tests/test_logging.py` (new): JSON formatter fields/extras/
  exceptions, `log_event` filtering, `setup_logging` both formats,
  route request/response events, stream flag, **content-never-logged**
  assertion, history trim events.
- `tests/test_client.py` (extended): retry-then-succeed (500/502),
  exhaustion counts + fake-sleep delay assertions, `Retry-After`
  end-to-end (delay = 7.0s recorded, no real wait), 400 no-retry,
  connection-error retry/exhaustion, 401 via refresher (new cookie on
  attempt 2), refresher-returns-None, refresh-once-then-give-up,
  401→changed-session-file reload, response-cookie capture+persist
  with tokens asserted absent from logs, unrelated cookies ignored,
  constructor validation, error hierarchy. (Existing 500 test now
  passes a tiny `retry_base_delay` since 500s retry.)
- `tests/test_session.py`: `update_from_cookie_dict` change reporting.
- `tests/test_config.py` (new): defaults, `[retry]`, `[logging]`,
  legacy `log_level` precedence.

## Files Changed
```
src/arena_bridge/utils/retry.py          rewritten (stub → full policy + parsing)
src/arena_bridge/utils/logging.py        rewritten (text → text/JSON + log_event)
src/arena_bridge/arena/client.py         typed errors, retry loop, refresh, cookie capture
src/arena_bridge/arena/session.py        update_from_cookie_dict()
src/arena_bridge/translator/history.py   history_built/history_trimmed events
src/arena_bridge/server/routes.py        message_request/message_response events
src/arena_bridge/config.py               retry_* + log_format (+ TOML sections)
src/arena_bridge/main.py                 setup_logging via env in `start`
tests/test_retry.py                      NEW
tests/test_logging.py                    NEW
tests/test_config.py                     NEW
tests/test_client.py                     +TestArenaClientResilience (14 tests)
tests/test_session.py                    +TestUpdateFromCookieDict (4 tests)
PHASE_7_SUMMARY.md                       this file
```

## Project Status — 8 of 9 phases done
- ✅ P0–P6 · ✅ P7 retry/refresh/logging (trimming landed in P5)
- 🔲 **P8 (final):** CLI subcommands (`start` exists, add `login`,
  `models`, `doctor`), config-file wiring into client/server,
  launcher script — and wiring the **live ArenaClient** into
  `POST /v1/messages` (streaming tokens through the P6 emitter,
  parsing tool calls via P4) to replace the echo simulation.
