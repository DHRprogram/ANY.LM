# Phases 3 & 4 — Tool Translation Implementation

## Overview
Implemented tool definition injection (Phase 3) and tool call parsing (Phase 4), enabling the bridge to convert between Anthropic's structured tool format and text-based instructions that LM Arena can understand.

## Phase 3: Tool Definition Injection

### Implementation
**File**: `src/arena_bridge/translator/tools_to_text.py`

**Function**: `format_tools_instructions(tools: list[ToolDefinition]) -> str`

Converts Anthropic tool definitions into a deterministic text block that gets appended to the system prompt. The format includes:
- Clear instructions on how to call tools
- Exact JSON format expected from the model
- Each tool's name, description, and parameters (compact JSON schema)

**Function**: `inject_tools_into_prompt(prompt, tools, system_prompt) -> str`

Wraps the tool instructions in `[SYSTEM]...[/SYSTEM]` tags and prepends them to the user prompt.

### Example Output
```
You have access to the following tools. To call a tool, respond with
ONLY a JSON object in this exact format:
{"tool_calls": [{"name": "tool_name", "arguments": {...}}]}

Available tools:
- name: read_file
  description: Read a file from disk
  parameters: {"type":"object","properties":{"path":{"type":"string"}},...}

- name: bash
  description: Execute a bash command
  parameters: {"type":"object","properties":{"command":{"type":"string"}},...}
```

## Phase 4: Tool Call Parsing

### Implementation
**File**: `src/arena_bridge/translator/text_to_tools.py`

**Function**: `parse_tool_calls_from_text(text: str) -> tuple[list[ResponseToolUseBlock], str]`

Extracts tool calls from model responses, supporting three formats in priority order:

1. **Fenced JSON**: ````json {"tool_calls": [...]} ````
2. **Bare JSON**: `{"tool_calls": [...]}` at line boundaries
3. **XML Tags**: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`

Returns:
- `tool_calls`: List of `ResponseToolUseBlock` objects with generated IDs
- `remaining_text`: Non-tool content to emit as a text block

### Key Features
- Graceful handling of malformed JSON (skips invalid blocks)
- Preserves formatting in remaining text
- Each tool call gets a unique `toolu_<uuid>` identifier
- Supports nested arguments, unicode, special characters
- Only removes tool call blocks from remaining text (preserves other code blocks)

### Parsing Strategy
1. **Fenced JSON** (highest priority): Regex matches ` ```json ... ``` ` blocks, extracts and removes only blocks containing valid tool calls
2. **Bare JSON**: Line-by-line scan for `{` at line start, accumulates until braces balance, validates complete JSON
3. **XML Tags** (lowest priority): Regex matches `<tool_call>...</tool_call>` blocks

## Integration with Routes

**File**: `src/arena_bridge/server/routes.py`

Updated `_echo_response()` to:
1. Extract system prompt text
2. Inject tool instructions into the prompt (Phase 3)
3. Simulate model output with tool calls (echo mode)
4. Parse tool calls from the output (Phase 4)
5. Return both text and tool_use content blocks
6. Set `stop_reason: "tool_use"` when tools are called

## Test Coverage

### Phase 3 Tests (14 tests)
**File**: `tests/test_translator.py`

- Empty tools returns empty string
- Single tool format with all fields
- Compact JSON parameter formatting
- Multiple tools in sequence
- Tools without description or schema
- Deterministic output
- Header includes call format instructions
- Injection with/without system prompt
- System prompt ordering
- Prompt placement at end

### Phase 4 Tests (25 tests)
**File**: `tests/test_parsing.py`

- Empty/whitespace text handling
- No tool calls returns original text
- Fenced JSON (single/multiple tools, with/without language tag)
- Bare JSON (single-line, multiline)
- XML tags (single, multiple, multiline)
- Format priority (fenced > bare > XML)
- Malformed JSON handling (all three formats)
- Empty/missing arguments
- Missing name (skipped)
- Non-list tool_calls (skipped)
- Unique tool IDs
- Complex nested arguments
- Unicode and special characters
- Formatting preservation

### Integration Tests (8 tests)
**File**: `tests/test_routes.py` (updated)

- Tools accepted and parsed in echo mode
- Both text and tool_use blocks returned
- Correct stop_reason ("tool_use" when tools called)

## Total Test Results
**82 tests passing** (up from 43 in Phase 2)

Breakdown:
- 5 UUIDv7 tests
- 3 payload construction tests
- 3 header construction tests
- 6 SSE parsing tests
- 5 ArenaClient integration tests
- 13 session persistence tests
- **14 tool formatting tests (Phase 3)**
- **25 tool parsing tests (Phase 4)**
- 8 route integration tests

## How to Test

```bash
cd /home/user/ANY.LM
source .venv/bin/activate

# Run all tests
PYTHONPATH=src pytest tests/ -v

# Run Phase 3 tests only
PYTHONPATH=src pytest tests/test_translator.py -v

# Run Phase 4 tests only
PYTHONPATH=src pytest tests/test_parsing.py -v

# Run integration tests
PYTHONPATH=src pytest tests/test_routes.py -v

# Start the server and test with curl
PYTHONPATH=src uvicorn arena_bridge.main:app --host 127.0.0.1 --port 8787

# In another terminal:
curl -X POST http://127.0.0.1:8787/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "arena/test",
    "messages": [{"role": "user", "content": "Read /etc/hosts"}],
    "tools": [{
      "name": "read_file",
      "description": "Read a file",
      "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}}
      }
    }],
    "max_tokens": 100
  }'
```

## Files Changed

### New Files
```
src/arena_bridge/translator/tools_to_text.py    # Phase 3: tool → text
src/arena_bridge/translator/text_to_tools.py    # Phase 4: text → tool calls
tests/test_translator.py                        # 14 tests for Phase 3
tests/test_parsing.py                           # 25 tests for Phase 4
```

### Modified Files
```
src/arena_bridge/translator/__init__.py         # Export new functions
src/arena_bridge/server/routes.py               # Integrate tool translation
tests/test_routes.py                            # Updated tool test
```

## Key Design Decisions

### 1. Deterministic Tool Formatting
Tool instructions are formatted deterministically so the model sees consistent patterns. Parameters use compact JSON (no extra spaces) to save tokens.

### 2. Priority-Based Parsing
Fenced JSON is tried first because it's the most explicit format. Bare JSON second (common in practice). XML last (less common but useful fallback).

### 3. Selective Block Removal
Only fenced blocks containing valid tool calls are removed from remaining text. Other code blocks (e.g., ` ```python `) are preserved.

### 4. Graceful Degradation
Malformed JSON is skipped rather than causing failures. This allows the model to output explanatory text even if some tool calls are malformed.

### 5. Unique Tool IDs
Each tool call gets a unique `toolu_<uuid>` identifier, matching Anthropic's format and allowing proper correlation in multi-turn conversations.

## Demo Output

Example tool injection and parsing:

```
Input: "Read the contents of /etc/hosts"
Tools: [read_file, bash]

Injected prompt:
[SYSTEM]
You have access to the following tools. To call a tool, respond with
ONLY a JSON object in this exact format:
{"tool_calls": [{"name": "tool_name", "arguments": {...}}]}

Available tools:
- name: read_file
  description: Read a file from disk
  parameters: {...}
[/SYSTEM]

Read the contents of /etc/hosts

Model output (simulated):
I'll read that file for you.

```json
{"tool_calls": [{"name": "read_file", "arguments": {"path": "/etc/hosts"}}]}
```

Done!

Parsed result:
- 1 tool call: read_file({'path': '/etc/hosts'})
- Remaining text: "I'll read that file for you.\n\nDone!"
```

## Next Steps

**Phase 5** (next): Tool result serialization + multi-turn history builder
- Serialize `tool_result` blocks back to text for Arena
- Build full conversation prompts from message history
- Trim history when exceeding character limits

## Project Status

**5 of 9 phases complete:**
- ✅ P0: Documentation + stubs
- ✅ P1: FastAPI skeleton with echo
- ✅ P2: ArenaClient with login
- ✅ P3: Tool definition injection
- ✅ P4: Tool call parsing
- 🔲 P5: Tool result serialization + history
- 🔲 P6: SSE streaming
- 🔲 P7: Retry, trimming, session refresh
- 🔲 P8: CLI + config + launcher
