# Phase 6 — SSE Streaming Emitter

## Overview
`POST /v1/messages` with `stream: true` now returns a real Anthropic
SSE event stream instead of the Phase 1 `501`. Claude Code always
streams, so this is the phase that makes the gateway usable by it.

## Wire Format (verified live)
```
event: message_start        {message:{id,type,role,model,content:[],stop_reason:null,usage:{input_tokens,output_tokens:0}}}
event: content_block_start  {index, content_block:{type:text, text:""}}          (or tool_use with "input":{})
event: content_block_delta  {index, delta:{type:text_delta, text:"chunk"}}       (or input_json_delta/partial_json)
event: content_block_stop   {index}
event: message_delta        {delta:{stop_reason, stop_sequence:null}, usage:{output_tokens}}
event: message_stop
```
Protocol details that matter:
- **Tool calls** start with `"input": {}`; arguments stream as
  `input_json_delta` fragments the client concatenates + parses at
  block stop (how Anthropic's SDK reassembles `tool_use`).
- **Usage split**: input tokens at `message_start`, output tokens at
  `message_delta` — matching the real API.
- Headers: `text/event-stream`, `Cache-Control: no-cache`,
  `X-Accel-Buffering: no` (proxy buffer-busting).

## Implementation — `src/arena_bridge/server/sse.py` (rewritten)
- `format_sse_event(data, event)` — accepts str/dict/Pydantic payloads,
  compact JSON, `ensure_ascii=False`.
- Event builders: `message_start_event`, `content_block_start_event`,
  `text_delta_event`, `input_json_delta_event`, `content_block_stop_event`,
  `message_delta_event`, `message_stop_event`, `ping_event`, `error_event`.
- `chunk_text(text, chunk_size=32)` — fixed-size lossless slicing
  (`None`/`<=0` = whole text).
- `iter_stream_events(response, chunk_size=32, include_ping=False)` —
  sync generator of the full sequence for a completed
  `MessagesResponse` (block indices sequential; empty content →
  start/delta/stop only; empty text block → start/stop, no deltas).
- `build_sse_stream(response)` — joined-string convenience.
- `stream_response_events(response)` — async generator used by the
  route; catches mid-stream failures and emits a protocol `error`
  event (status line is already sent by then, so dropping silently
  would be worse). Real upstream failures get proper handling in P7.
- `parse_sse_stream(source)` — inverse parser (comments, multi-line
  `data:`, unterminated final event). Seeds the P8 `doctor` diagnostics.

## Route Integration (`server/routes.py`)
```python
response = _echo_response(body)          # same completion as non-stream
if body.stream:
    return StreamingResponse(
        stream_response_events(response),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
return JSONResponse(...)                 # unchanged
```
Both modes share one completion builder, so streamed and non-streamed
responses can never diverge. (When P7/P8 wire the live Arena client,
the async generator is where token-by-token upstream deltas will be
re-chunked into this emitter.)

## Tests — 201 passing (was 163; +38 new)
`tests/test_sse.py` (new):
- Framing: legacy string payloads, dict payloads, unicode; parser
  round-trip, comments, multi-line data, line-iterable input.
- `chunk_text`: slicing, exact multiples, `None`/non-positive, lossless.
- Builders: exact payload shapes incl. empty tool `input: {}`.
- `iter_stream_events`: full event-name sequence for text-only and
  text+tool responses; **SDK-style reassembly** (`reconstruct()` helper
  mirroring the Anthropic SDK) proves text concat and `partial_json`
  parsing reproduce the original content blocks, stop_reason and usage;
  multiple tool blocks; empty content; empty text block; single-delta
  mode; unicode/newline payloads stay single-line JSON; optional ping.
- Async: parity with sync output; exploding fake response →
  single `error` event (sync iterator propagates instead).
- Route: `stream:true` text echo reconstructs correctly with right
  headers; tools stream reconstructs `tool_use` + `tool_use` stop;
  first line off the wire is `event: message_start` (via
  `client.stream`); `stream:false` still plain JSON.

`tests/test_routes.py`: old `test_stream_returns_501` replaced by
`test_stream_returns_sse_events`.

## Try It
Server is running on :8787 with the new code:
```bash
curl -sN -X POST http://127.0.0.1:8787/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"arena/test","stream":true,"max_tokens":100,
       "messages":[{"role":"user","content":"read /etc/hosts"}],
       "tools":[{"name":"read_file","description":"Read a file",
                 "input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}]}'
# → message_start … tool_use start (input {}) … input_json_delta … message_delta (tool_use) … message_stop
```

## Files Changed
```
src/arena_bridge/server/sse.py        rewritten (stub → full emitter)
src/arena_bridge/server/routes.py     stream branch → StreamingResponse; Response return type
tests/test_sse.py                     NEW (38 tests)
tests/test_routes.py                  501 test → SSE test
PHASE_6_SUMMARY.md                    this file
```

## Project Status — 7 of 9 phases done
- ✅ P0–P5 (docs, echo, ArenaClient, tool injection, tool parsing, history)
- ✅ P6 SSE streaming
- 🔲 P7 retry with backoff around Arena calls, session refresh on 401,
     structured logging wired through routes/translator (trimming landed in P5)
- 🔲 P8 CLI (`start`/`login`/`models`/`doctor`), config wiring, launcher —
     and wiring the **live ArenaClient** into the route (replacing echo)
     with token streaming through this emitter
