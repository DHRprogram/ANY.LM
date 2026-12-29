# Post-v1 Polish Summary

Three items that were deferred at v1 (Phase 8) completion:

1. **Live model discovery** — scrape Arena's current model list into the registry.
2. **Speculative tool-turn streaming** — stream prose live during tool turns instead of collect-then-emit.
3. **Image forwarding** — send image blocks to Arena as payload attachments.

Test status: **379 passed** (345 at v1 + 34 new), 1 pre-existing warning.

## 1. Live model discovery (`arena/models.py`, `arena-bridge models --refresh`)

`discover_models(html)` extracts `{id, name, modality}` triples from a
fetched Arena page in layers:

1. **Embedded JSON** — `<script>` bodies (`__NEXT_DATA__`, RSC
   `self.__next_f.push(...)` chunks with slash-escaping undone, plain
   `application/json` scripts) are parsed and walked (depth ≤ 12) for
   dicts with a UUID `id`/`modelId` plus a `name`/`displayName`/`title`.
   Explicit `modality` wins; otherwise it's inferred from
   `outputCapabilities` (`web`→search, `image`→image, else chat).
2. **Regex fallback** — UUIDs paired with a nearby `"name"`/`"title"`
   label in raw HTML (name-capture window bounded so unrelated fields
   can't be stolen).

`fetch_live_models(session, base_url)` GETs the homepage with the
persisted session cookie and raises `ModelDiscoveryError` on
transport failure, non-200, or zero models found.
`arena-bridge models --refresh` writes the standard
`{"models": [...]}` registry; on failure it exits 1 and leaves any
existing registry untouched.

## 2. Speculative tool-turn streaming (`server/gateway.py`)

Live + tools no longer collects the whole stream before emitting.
`_stream_live_tools` emits prose deltas as soon as they are provably
not tool-call syntax (`_safe_prefix_len`): the first position from
which the buffer could still become a tool call — a ```` ``` ````
fence, a `<tool_call>` tag (including markers split across deltas),
or a line-start `{` that could still grow into `{"tool_calls": ...}` —
onward is held back until the stream ends, then the full output is
parsed with the Phase 4 parser and:

- held-back tool syntax is emitted as structured `tool_use` blocks
  (never as text deltas);
- held-back innocent text (e.g. a python code fence) is flushed
  verbatim, so the client's reconstructed text matches the buffered
  parse;
- preamble/postamble prose around a tool call is preserved, with
  whitespace-normalised join semantics.

Mid-stream errors after prose streamed produce the standard `error`
event (no `message_stop`). Live no-tools streaming is unchanged
(true passthrough).

## 3. Image forwarding (`server/gateway.py`, `arena/client.py`)

`extract_latest_user_images` mines the **most recent user turn**
for Anthropic image blocks (base64 → `data:` URL attachments, URL
sources → URL attachments, including images nested in tool results),
capped at 4 per request and ~15M base64 chars per image. Earlier
turns keep their `[image]` transcript placeholders (history is
unchanged; the stateless Arena prompt already carries them).

Attachments flow `GatewayPlan → send_message[_stream] →
_build_payload` into `userMessage.experimentalAttachments` (empty
list when absent — historical behaviour). Request logging carries
only `attachment_count`.

## Tests

- `tests/test_discovery.py` — JSON-walker layer (NEXT_DATA, RSC
  escapes, nesting/dedupe, modality precedence), regex layer,
  `fetch_live_models` (cookie header, 403, empty page → typed
  errors), CLI `--refresh` (writes registry; failure leaves it
  untouched, exit 1).
- `tests/test_gateway_speculative.py` — `_safe_prefix_len` holdback
  edges (split fences/tags, innocent JSON, mid-line braces),
  speculative streaming (fence/bare/XML tools split across deltas
  never leak, innocent fences flush intact, pure tool calls have no
  text block, preamble+postamble preserved, mid-stream error),
  image extraction (base64/URL/tool-result/latest-turn-only/cap/
  oversize), and end-to-end attachment forwarding + payload shape.

## Verified not here

Live Arena calls (discovery fetch, image attachments against the
real API) still require a logged-in session on the user's machine —
`arena-bridge models --refresh` and image requests are unit-tested
with fakes, matching the v1 live path.
