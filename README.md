# ANY.LM — arena-agent-bridge

An Anthropic-compatible HTTP gateway backed by [LM Arena](https://arena.ai),
so tools like Claude Code can run against Arena models via
`ANTHROPIC_BASE_URL`. Arena has no tool-calling API, so the bridge
simulates it: tool definitions are injected into the prompt as text,
model replies are parsed back into structured `tool_use` blocks, and
`tool_result` turns are serialized into the conversation transcript.

## Install

```bash
python3.11+ -m venv .venv
source .venv/bin/activate
pip install -e .
playwright install chromium   # needed for `arena-bridge login`
```

## Configure

Config lives at `~/.config/arena-bridge/config.toml` (all values optional):

```toml
[server]
host = "127.0.0.1"
port = 8787
api_key = ""                # if set, clients must send it (x-api-key / Bearer)

[arena]
base_url = "https://arena.ai"
session_path = "~/.config/arena-bridge/session.json"
default_model_id = "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"   # Arena model UUID
mode = "auto"               # auto | live | echo
models_path = "~/.config/arena-bridge/models.json"          # optional registry

[retry]
max_attempts = 3
base_delay = 1.0
max_delay = 120.0

[logging]
level = "info"
format = "text"             # or "json"
```

Model resolution for a request's `model` field: a UUID is used as-is,
else a `models.json` alias, else `default_model_id`. Registry formats:

```json
{"models": [{"id": "<uuid>", "name": "Claude Sonnet", "modality": "chat"}]}
{"claude-sonnet": "<uuid>"}
```

## Use

```bash
arena-bridge login     # browser login to Arena; session persisted locally
arena-bridge models    # list configured models
arena-bridge doctor    # diagnose config/session/models/port (--probe = live ping)
arena-bridge start     # run the gateway on host/port from config
```

Or via the repo launcher (uses `.venv` when present): `./arena-bridge.sh start`

Then point Claude Code at it:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_API_KEY=placeholder        # or your configured api_key
export ANTHROPIC_MODEL=arena/default        # resolved via the rules above
claude
```

Endpoints: `GET /health`, `POST /v1/messages` (streaming SSE supported;
live text answers stream token-by-token, and tool turns stream
prose live while tool-call syntax is held back and emitted
structured after parsing). Images in the latest user turn
(base64 or URL, including tool-result images) are forwarded to
Arena as attachments.

## Modes

- `auto` (default): live Arena when you have a session + model, echo
  simulation otherwise — handy for smoke-testing the gateway itself.
- `live`: always call Arena; missing session/model returns a clear 503.
- `echo`: never call Arena.

Env overrides: `ARENA_BRIDGE_API_KEY`, `ARENA_BRIDGE_MODE`,
`ARENA_BRIDGE_LOG_LEVEL`, `ARENA_BRIDGE_LOG_FORMAT`.

Resilience: transient failures retry with exponential backoff
(honouring `Retry-After`), a 401 triggers one session refresh
(fresh login file or injected refresher), and rotated session cookies
are persisted automatically. Logs are structured and metadata-only —
prompt text and tokens are never logged.

## Development

```bash
source .venv/bin/activate
PYTHONPATH=src pytest tests/ -q
```

See `docs/arena-api-notes.md` for the reverse-engineered Arena API
shape, and `PHASE_*_SUMMARY.md` files for per-phase design notes.
