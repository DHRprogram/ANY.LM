# Phase 5 — Tool Result Serialisation + Multi-Turn History Builder

## Overview
The bridge can now flatten a complete Anthropic conversation — system
prompt, tool definitions, text turns, `tool_use` blocks and
`tool_result` blocks — into the single transcript prompt Arena
receives, and keep that prompt within a character budget. This is the
piece that makes the Claude Code agentic loop (call tool → receive
result → call next tool) work across stateless Arena requests.

## New Files

### `src/arena_bridge/translator/tool_results_to_text.py`
- `format_tool_result(block, tool_names=None)` — one result →
  ```
  [TOOL RESULT: Read (toolu_1)]
  <content>
  [/TOOL RESULT]
  ```
  Errors are flagged on the opening tag: `[TOOL RESULT: Bash (toolu_2) ERROR]`.
  Unknown ids degrade to `[TOOL RESULT (toolu_x)]`.
- `format_tool_result_content(content)` — every content shape Anthropic
  allows: plain string, list of text blocks (dicts or Pydantic models),
  single block, image blocks → `[image]`, unknown blocks → JSON fallback.
- `format_tool_results(blocks, tool_names=None)` — blank-line join.
- `truncate_middle(text, max_chars)` — head (≈⅔) + `[... truncated N chars ...]`
  + tail (≈⅓); guaranteed `len(result) <= max_chars`. Head+tail matters
  for tool output (tracebacks/final lines live at the end).

### `src/arena_bridge/translator/history.py`
- `build_arena_prompt(messages, system, tools, max_chars=100_000)` — the
  full transcript:
  ```
  [SYSTEM]
  <system prompt>

  You have access to the following tools. ...   (Phase 3 block)
  [/SYSTEM]

  [USER]
  why does cache.py fail?
  [/USER]

  [ASSISTANT]
  I'll inspect it.
  ```json
  {"tool_calls": [{"name": "Read", "arguments": {"file_path": "cache.py"}}]}
  ```
  [/ASSISTANT]

  [USER]
  [TOOL RESULT: Read (toolu_1)]
  def cache(): ...
  [/TOOL RESULT]
  [/USER]
  ```
- `serialize_message(message, tool_names)` — one turn → `[USER]`/`[ASSISTANT]`
  block. Assistant `tool_use` is replayed in exactly the fenced-JSON
  format Phase 3 teaches (round-trips through the Phase 4 parser).
  Empty turns are skipped.
- `collect_tool_use_names(messages)` — `tool_use` id → tool name index,
  built from the *full* history before trimming, so a result whose call
  was trimmed away is still labelled (`[TOOL RESULT: Read (t1)]`).
- `extract_system_text(system)` — string / block list / models → text.
- `extract_last_user_text(messages)` — last user text (or result text
  for a tool-result-only turn); used by the echo simulator.
- `build_arena_prompt_from_request(request, max_chars)` — convenience
  wrapper for `MessagesRequest`-shaped objects.
- All helpers accept Pydantic models **or** raw request dicts.
- Tool definitions may be `ToolDefinition` objects or raw dicts.

### Trimming policy (inside `build_arena_prompt`)
1. Assemble header + turns; if it fits, done (no marker).
2. Drop **oldest turns first** until it fits, inserting one marker:
   `[... omitted N earlier message(s) ...]`. The system/tools header
   is always preserved.
3. Last resort (newest turn alone still too big): middle-truncate that
   turn within the preserved header. Absolute bound `len <= max_chars`
   always holds (even for a header larger than the limit).
`max_chars=None` disables trimming. Default mirrors
`BridgeConfig.max_prompt_chars` (100_000); Phase 8 wires config through.

## Route Integration (`server/routes.py`)
- `_echo_response` now builds the prompt with
  `build_arena_prompt_from_request(body)` — full history instead of
  Phase 1's last-user-message-only echo.
- **Bug caught by live smoke test:** in the no-tools echo branch the
  Phase 4 parser harvested the *historical* fenced tool call from the
  echoed transcript and resurrected it as a fresh `tool_use` block.
  Parsing now runs only in the tools branch (whose output is the
  simulated call); the plain echo stays byte-faithful.

## Tests — 163 passing (was 82)
- `tests/test_tool_results.py` (new, 24 tests): content shapes, image
  placeholder, error flag, unknown/missing ids, no truncation at this
  layer, `truncate_middle` bound sweep + omitted-count accounting.
- `tests/test_history.py` (new, 53 tests): system extraction, name
  index, per-message serialisation (incl. P4 round-trip of replayed
  calls), header composition, full agentic loop, raw-dict end-to-end,
  trimming (drop-oldest, header preservation, single-huge-message
  head/tail, tool-name survival after its call is trimmed, tiny/None
  limits), request wrapper, `extract_last_user_text`.
- `tests/test_routes.py` (updated + 2 new): simple echo now asserts
  transcript form; former "last message only" test replaced by
  full-history ordering test; new agentic-loop-over-HTTP test
  (incl. no-resurrection assertion) and long-history trimming test
  (150 turns → prompt ≤ 100k chars).

## Try It
```bash
cd /home/user/ANY.LM && source .venv/bin/activate
PYTHONPATH=src pytest tests/ -q            # 163 passed
PYTHONPATH=src uvicorn arena_bridge.main:app --host 127.0.0.1 --port 8787
curl -X POST http://127.0.0.1:8787/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"arena/test","max_tokens":100,"messages":[
        {"role":"user","content":"why does cache.py fail?"},
        {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Read","input":{"file_path":"cache.py"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"def cache(): ...","is_error":false}]}]}'
```

## Known Limitations
- Images/documents in history become `[image]` placeholders (text-only
  Arena prompts for now).
- Trimming drops whole oldest turns; it does not summarise them.
- Route still uses echo simulation — real Arena inference gets wired
  in with P6/P7/P8 (streaming, retry/session refresh, CLI).

## Files Changed
```
src/arena_bridge/translator/tool_results_to_text.py   NEW
src/arena_bridge/translator/history.py                NEW
src/arena_bridge/translator/__init__.py               exports Phase 5 API
src/arena_bridge/server/routes.py                     full-history prompt; parser only in tools branch
tests/test_tool_results.py                            NEW (24 tests)
tests/test_history.py                                 NEW (53 tests)
tests/test_routes.py                                  updated expectations + 2 integration tests
PHASE_5_SUMMARY.md                                    this file
```

## Project Status — 6 of 9 phases done
- ✅ P0 docs/stubs · ✅ P1 echo skeleton · ✅ P2 ArenaClient
- ✅ P3 tool injection · ✅ P4 tool-call parsing · ✅ P5 history builder
- 🔲 P6 SSE streaming emitter
- 🔲 P7 retry, session refresh, structured logging (trimming already in P5)
- 🔲 P8 CLI + config + launcher (+ wiring real ArenaClient into the route)
