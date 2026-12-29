# Phase 2 — ArenaClient Implementation

## Overview
Implemented the core Arena HTTP client that can authenticate via Playwright browser automation and send messages to LM Arena's evaluation API.

## New Files

### Core Implementation
- **`src/arena_bridge/arena/session.py`** — Cookie/session persistence
  - `ArenaSession` dataclass managing chunked `arena-auth-prod-v1.0/.1` cookies
  - File I/O for `~/.config/arena-bridge/session.json`
  - Cookie header construction and parsing
  
- **`src/arena_bridge/arena/auth.py`** — Browser-based login flow
  - `login_interactive()` — Opens Playwright Chromium, waits for user login
  - Extracts auth cookies + deployment ID from `data-dpl-id` attribute
  - 5-minute timeout for user to complete login
  
- **`src/arena_bridge/arena/client.py`** — HTTP client for Arena API
  - `ArenaClient` class with `login()` and `send_message()` methods
  - UUIDv7 generation (time-ordered UUIDs required by Arena)
  - Payload construction matching Arena's `create-evaluation` endpoint
  - SSE stream parsing (`a0:` text deltas, `ad:` stop signals)
  - Proper error handling (401 auth failures, 500 server errors)

### Utilities
- **`src/arena_bridge/utils/logging.py`** — Structured logging setup
- **`src/arena_bridge/utils/retry.py`** — Exponential backoff retry helper (stub)

### Tests
- **`tests/test_session.py`** — 13 tests for session persistence
  - Cookie parsing, serialization, file I/O, corruption handling
  
- **`tests/test_client.py`** — 22 tests for ArenaClient
  - UUIDv7 format validation and time-ordering
  - Payload and header construction
  - SSE stream parsing (text deltas, stop signals, malformed JSON)
  - Mocked HTTP responses for success, auth failure, server errors

### Documentation
- **`docs/arena-api-notes.md`** — Comprehensive API documentation
  - Endpoint: `POST /nextjs-api/stream/create-evaluation`
  - Authentication: chunked cookies + Cloudflare clearance
  - Payload structure with all required fields
  - SSE response format
  - Rate limits and gotchas

## Key Design Decisions

### UUIDv7 Implementation
Python 3.11 doesn't have native UUIDv7, so implemented manually:
- First 48 bits = Unix timestamp in milliseconds
- Ensures time-ordered IDs as required by Arena
- No external dependencies needed

### Session Persistence
- Cookies split into `.0` and `.1` chunks (Arena's format)
- Stored as JSON at `~/.config/arena-bridge/session.json`
- `auth_token` property allows setting/getting combined value
- Graceful handling of missing/corrupted session files

### SSE Parsing
Arena returns streaming responses with custom prefixes:
- `a0:{"text":"..."}` — text delta
- `ad:{"stop":"..."}` — stop signal
- Parser accumulates text chunks and extracts stop reason
- Handles malformed JSON gracefully (logs and continues)

### Authentication Flow
1. User runs `arena-bridge login` (not yet implemented in CLI)
2. Playwright opens browser to `https://arena.ai`
3. User manually logs in (5-minute timeout)
4. Client extracts cookies + deployment ID from page
5. Session saved to disk for reuse

## API Details (from research)

### Endpoint
```
POST https://arena.ai/nextjs-api/stream/create-evaluation
```

### Required Headers
```http
Cookie: arena-auth-prod-v1.0=...; arena-auth-prod-v1.1=...; cf_clearance=...
x-arena-web-deployment: <from data-dpl-id>
x-deployment-id: <from data-dpl-id>
Content-Type: application/json
Accept: text/event-stream
```

### Payload
```json
{
  "id": "<session_id UUIDv7>",
  "mode": "direct-battle",
  "modelAId": "<model_uuid>",
  "userMessageId": "<UUIDv7>",
  "modelAMessageId": "<UUIDv7>",
  "userMessage": {
    "content": "Hello!",
    "experimentalAttachments": [],
    "metadata": {}
  },
  "modality": "chat",
  "recaptchaV3Token": ""
}
```

### Response Format
```
data: a0:{"text":"Hello"}
data: a0:{"text":" world"}
data: ad:{"stop":"end_turn"}
```

## Test Coverage
**43 tests total, all passing:**
- 5 UUIDv7 tests (format, version, variant, uniqueness, ordering)
- 3 payload construction tests
- 3 header construction tests
- 6 SSE parsing tests
- 5 ArenaClient integration tests (mocked HTTP)
- 13 session persistence tests
- 8 Phase 1 route tests (still passing)

## How to Test

```bash
cd /home/user/ANY.LM
source .venv/bin/activate

# Run all tests
PYTHONPATH=src pytest tests/ -v

# Run specific test file
PYTHONPATH=src pytest tests/test_client.py -v
PYTHONPATH=src pytest tests/test_session.py -v

# Run with coverage (if pytest-cov installed)
PYTHONPATH=src pytest tests/ --cov=src/arena_bridge --cov-report=term-missing
```

## Known Limitations

1. **No actual Arena access** — Tests use mocked HTTP responses since we can't hit arena.ai from this sandbox
2. **No model discovery** — `model_id` must be provided manually (Phase 8 will add model listing)
3. **No session refresh** — Cookies expire after ~20 minutes; Phase 7 will add auto-refresh
4. **No streaming to client** — Phase 6 will implement SSE streaming to the gateway client
5. **No tool support** — Phases 3-5 will add tool definition injection and parsing

## Next Phase (Phase 3)
Implement tool definition injection:
- `format_tools_instructions(tools)` → text block for system prompt
- Inject tool definitions into Arena prompt
- Update history builder to include tools

## Dependencies Added
- `playwright>=1.49` — Browser automation for login
- (Already had `httpx`, `fastapi`, `pydantic`, `typer`)

## Files Changed
```
pyproject.toml                          # Added playwright dependency
src/arena_bridge/config.py              # Added default_model_id, updated base URL
src/arena_bridge/arena/session.py       # NEW — cookie persistence
src/arena_bridge/arena/auth.py          # NEW — Playwright login
src/arena_bridge/arena/client.py        # NEW — HTTP client (replaced stub)
src/arena_bridge/utils/logging.py       # NEW — logging setup
src/arena_bridge/utils/retry.py         # NEW — retry helper
docs/arena-api-notes.md                 # NEW — comprehensive API docs
tests/test_session.py                   # NEW — 13 tests
tests/test_client.py                    # NEW — 22 tests
```
