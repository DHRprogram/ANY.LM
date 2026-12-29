# Phase 8 — CLI, Config Wiring, Live Arena Integration (final)

## Overview
The gateway is now a complete, usable product: `arena-bridge`
subcommands (`start`/`login`/`models`/`doctor`), full config wiring
into the server and Arena client, an optional local API key, and —
stepping out of simulation — **live Arena inference** behind
`POST /v1/messages`, with token streaming for text answers and
structured emission for tool turns. Echo simulation remains as the
`auto`-mode fallback for machines without an Arena login.

## Live Wiring — `server/gateway.py` (new)
`ArenaGateway` owns the config + a singleton `ArenaClient` (retry
policy from config) and serves requests through three modes
(`gateway_mode`):

| Mode | Behaviour |
|---|---|
| `auto` (default) | Live iff session valid **and** model resolvable, else echo |
| `live` | Always Arena; missing model/session → clean `503 api_error` *before* any response bytes |
| `echo` | Never Arena (dev/tests) |

- `prepare(body)` builds the Phase 5 prompt (`max_prompt_chars` from
  config) and resolves the model (see registry below).
- `complete()` — `client.send_message()` → Phase 4 parse (only when
  tools were supplied) → `MessagesResponse`. Usage estimated (~4
  chars/token; Arena reports none).
- `stream_sse()`:
  - **live, no tools** → true token passthrough: Arena deltas stream
    straight into `text_delta` frames (`sse.stream_text_deltas`);
  - **live, with tools** → output collected via the streaming
    transport, tool calls parsed, then emitted structured via the
    Phase 6 emitter (tool JSON never leaks as text);
  - **echo** → Phase 6 emitter over the simulated completion.
  - Arena failures mid-stream become protocol `error` events
    (correct error *types*: `authentication_error`,
    `rate_limit_error`, `api_error`).
- Non-streamed Arena failures map to Anthropic errors:
  auth → `401 authentication_error`, rate limit → `429
  rate_limit_error`, connection → `502 api_error`, other → `500`.

## Client Streaming — `arena/client.py`
- `send_message_stream()` yields Arena text deltas as they arrive
  (`http.stream` + incremental `_parse_arena_sse_line`, shared with
  the buffered parser). Retry/401-refresh semantics mirror
  `send_message`, **except** retries stop once the first delta has
  been yielded (partial output can't be un-sent).
- `has_valid_session()` for mode resolution/doctor.
- Typed non-200 mapping factored into `_error_for_response()`,
  shared by buffered and streaming paths. Session paths `~`-expand.

## Models — `arena/models.py` (new)
Resolution order for a request's `model`: UUID-as-is → registry
alias (exact, then case-insensitive) → `default_model_id` →
unresolved. Registry (`models_path`, default
`~/.config/arena-bridge/models.json`) accepts
`{"models":[{"id","name","modality"}]}` or a flat alias→UUID map;
invalid/missing files degrade to `[]` with a warning.

## Config — `config.py`
New keys: `[arena] mode`, `[arena] models_path`, `[server] api_key`.
Everything is now wired: `create_app(config)` puts config + gateway
on `app.state`; retry settings flow into the client; `max_prompt_chars`
into the history builder; log level/format into `setup_logging`.
Env overrides: `ARENA_BRIDGE_API_KEY`, `ARENA_BRIDGE_MODE`,
`ARENA_BRIDGE_LOG_LEVEL`, `ARENA_BRIDGE_LOG_FORMAT`.

Optional local auth: when `api_key` is set, `/v1/messages` requires a
matching `x-api-key` or `Authorization: Bearer` header
(`compare_digest`), else `401 authentication_error`. `/health` stays
open for probes.

## CLI — `cli.py` (new; entry point moved from `main:app_typer`)
- `arena-bridge start [--host H] [--port P] [--config PATH]` —
  config-aware server (was the only command; note invocation is now
  with the `start` subcommand).
- `arena-bridge login [--headless]` — browser login via Playwright,
  persists the session; exit 1 if no session was captured.
- `arena-bridge models` — registry + default listing; exit 1 with
  setup guidance when nothing is configured.
- `arena-bridge doctor [--probe]` — checks config file, mode, Python
  version, API-key posture (fail when exposed without one), session,
  models, Playwright, port bindability; `--probe` sends one tiny live
  prompt. Exit 1 on any failure. Live-verified output:
  ```
  ✓ config file: /tmp/p8-live/config.toml
  ✓ gateway mode: live
  ✓ python version: 3.11.2
  ⚠ api key: not set (loopback bind)
  ✗ arena session: no valid session — run `arena-bridge login`
  ✓ arena models: 1 configured (…)
  ✓ playwright: installed
  ⚠ bind address: 127.0.0.1:8789 in use (server already running?)
  ```

## Launcher & Docs
- `arena-bridge.sh` — prefers `.venv/bin/arena-bridge`, falls back to
  `PATH`; executable.
- `README.md` — rewritten: install, annotated config example,
  Claude Code env setup, modes, resilience/logging notes, dev guide.
- `.gitignore` — `.venv`, caches, build artifacts.

## Tests — 345 passing (was 274; +71)
- `tests/test_gateway.py` (new): live text/tool completions (prompt
  contents + resolved model asserted on the fake client), UUID and
  registry-alias resolution, true-passthrough streaming (delta
  payloads byte-identical), tools-collected streaming, stream error
  event, auto/echo/live resolution matrix, 503 paths, invalid mode,
  error→HTTP mapping (401/429/502), API-key matrix (missing/wrong/
  x-api-key/Bearer, health open).
- `tests/test_client_stream.py` (new): delta ordering, 503/429 retry
  before first delta (fake sleep records `Retry-After`), 401 refresh
  with new cookie on attempt 2, mid-stream break ⇒ no retry and
  delivered deltas kept, unauthenticated ⇒ no HTTP call,
  `has_valid_session`.
- `tests/test_models.py` (new): UUID detection, both registry shapes,
  invalid/missing files, default insertion/de-dup, resolution order.
- `tests/test_doctor.py` (new): healthy/broken setups, exposed-host
  key failure, probe success/failure/skipped via fake client.
- `tests/test_cli.py` (new): `--help` lists commands, `models`
  output/exit codes, `doctor` exit codes end-to-end, `login`
  success/headless/failure via injected fake client (no browser in
  tests), env overrides.
- `tests/test_sse.py`: +`stream_text_deltas` (passthrough sequence,
  reconstruction, empty, mid-stream error types, ping).
- `tests/test_config.py`: +Phase 8 keys/defaults/TOML loading.
- All 274 pre-P8 tests pass unchanged: the default `app` runs in
  `auto` mode and — with no session/model in the test environment —
  every existing echo assertion still holds.

Live verification (this sandbox, no Arena credentials): `:8787`
auto/echo streaming intact via `./arena-bridge.sh start`; a
`mode=live` instance on `:8789` returns the designed
`503 {"type":"api_error","message":"Not authenticated: run
`arena-bridge login` first"}`; `doctor`/`models` outputs above.

## Files Changed
```
src/arena_bridge/main.py             create_app() factory + lifespan (app.state)
src/arena_bridge/cli.py              NEW — Typer subcommands
src/arena_bridge/doctor.py           NEW — diagnostics battery
src/arena_bridge/server/gateway.py   NEW — live/echo/auto service layer
src/arena_bridge/server/routes.py    thin: auth → gateway → JSON/SSE; error mapping
src/arena_bridge/server/sse.py       + stream_text_deltas passthrough emitter
src/arena_bridge/arena/client.py     send_message_stream, has_valid_session, shared error mapping
src/arena_bridge/arena/models.py     NEW — registry + resolution
src/arena_bridge/config.py           + gateway_mode, models_path, api_key
src/arena_bridge/utils/retry.py      + log_retry_attempt shared with streaming loop
pyproject.toml                       entry point → arena_bridge.cli:app_typer
README.md                            rewritten
arena-bridge.sh                      NEW launcher (executable)
.gitignore                           NEW
tests/test_gateway.py                NEW
tests/test_client_stream.py          NEW
tests/test_models.py                 NEW
tests/test_doctor.py                 NEW
tests/test_cli.py                    NEW
tests/test_sse.py                    +stream_text_deltas tests
tests/test_config.py                 +Phase 8 config tests
PHASE_8_SUMMARY.md                   this file
```

## Project Status — 9 of 9 phases complete ✅
P0 docs/stubs · P1 echo skeleton · P2 ArenaClient+login · P3 tool
injection · P4 tool parsing · P5 history builder · P6 SSE streaming ·
P7 retry/refresh/structured logging · **P8 CLI/config/live wiring**.

To use for real: `pip install -e . && playwright install chromium`,
set `arena.default_model_id` in config, `arena-bridge login`,
`arena-bridge doctor --probe`, then `arena-bridge start` and point
Claude Code at `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`.
Known remaining polish (post-v1): scraping Arena's live model list
into the registry, true tool-turn token streaming (needs a
speculative-parse buffer), and image-block forwarding to Arena.
