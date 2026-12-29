# LM Arena API Notes

## Endpoint

- **Base URL**: `https://arena.ai` (redirects from `lmarena.ai`)
- **Chat endpoint**: `POST /nextjs-api/stream/create-evaluation`
- **Authentication**: Cookie-based (`arena-auth-prod-v1` + Cloudflare clearance)
- **Response format**: Server-Sent Events (SSE) stream

## Request Shape

```jsonc
POST /nextjs-api/stream/create-evaluation
Content-Type: application/json
Cookie: arena-auth-prod-v1.0=<chunk0>; arena-auth-prod-v1.1=<chunk1>; cf_clearance=<token>
x-arena-web-deployment: <deployment-id>
x-deployment-id: <deployment-id>

{
  "id": "<session_id — UUIDv7>",
  "mode": "direct-battle",
  "modelAId": "<model_uuid>",
  "userMessageId": "<user_msg_uuid_v7>",
  "modelAMessageId": "<model_msg_uuid_v7>",
  "userMessage": {
    "content": "Hello!",
    "experimentalAttachments": [],
    "metadata": {}
  },
  "modality": "chat",
  "recaptchaV3Token": ""
}
```

### Key fields
| Field | Type | Notes |
|-------|------|-------|
| `id` | UUIDv7 string | Conversation session ID |
| `mode` | `"direct-battle"` | Must NOT include `modelBMessageId` |
| `modelAId` | UUID string | Model identifier from registry |
| `userMessageId` | UUIDv7 string | Unique per user turn |
| `modelAMessageId` | UUIDv7 string | Unique per model response slot |
| `userMessage.content` | string | The actual prompt text |
| `modality` | `"chat"` / `"search"` / `"image"` | Model capability type |
| `recaptchaV3Token` | string | reCAPTCHA v3 token (action: `chat_submit`) |

### Required headers
- `Cookie`: full `arena-auth-prod-v1.0` + `.1` + `cf_clearance`
- `x-arena-web-deployment` / `x-deployment-id`: captured from page HTML `data-dpl-id` attribute
- **Do NOT send** `X-Recaptcha-*` headers — they cause 429 errors

## Response Shape

SSE stream with custom prefixes:

```
a0:{"text":"Hello"}       ← text delta
a0:{"text":" world"}      ← more text
ad:{"stop":"end_turn"}    ← stop signal
```

Parse by reading SSE `data:` lines and splitting on `a0:` (content) and `ad:` (stop).

Error responses:
- `401` `{"message":"User not found"}` — expired/invalid auth token
- `401` `LOGIN_GATE` — no auth at all
- `429` `{"error":"prompt failed"}` — rate limited or bad headers

## Session

- **Cookie name**: `arena-auth-prod-v1` (split into `.0` and `.1` chunks)
- **Lifetime**: ~20 minutes
- **Refresh**: Arena returns refreshed session as chunked `Set-Cookie` headers (`arena-auth-prod-v1.0` + `.1`). Must reassemble from `resp.raw.headers.getlist("set-cookie")` since `resp.headers` merges them.
- **Persistence**: Save combined token to config; re-split on send.
- **Cloudflare**: `cf_clearance` cookie required, obtained via browser.

## Cloudflare

- **Challenge type**: Managed challenge + Turnstile
- **Workaround**: Must use real browser (Playwright/Camoufox) to pass initial challenge
- **Token lifetime**: Short; needs periodic refresh via browser
- **Detection**: Arena actively blocks non-browser user agents

## Models

Models are identified by UUIDs. The model registry is scraped from the Arena page.
Example IDs (these change — must be discovered at runtime):

| Arena UUID | Display Name | Modality |
|-----------|--------------|----------|
| (discovered at runtime) | (various) | chat / search / image |

### Model capabilities format
```json
{
  "inputCapabilities": {"text": true, "image": true},
  "outputCapabilities": {"text": true, "web": false}
}
```

## Rate Limits

- LMArena rate-limits chat creation aggressively
- Real `Retry-After` of ~20 minutes when hammered
- Keep request bursts small
- Daily user limits per model exist (e.g. 32 requests for some models)

## Notes

- The domain shifted from `lmarena.ai` to `arena.ai` — both resolve but API is at `arena.ai`
- Legacy anonymous/reCAPTCHA-only auth is rejected — must have real login session
- `mode: "direct"` was used previously; current API requires `"direct-battle"`
- UUIDv7 format required for IDs (time-ordered UUIDs)
- reCAPTCHA action must be `chat_submit` (not `sign_up`)
