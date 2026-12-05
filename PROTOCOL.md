# HTTP protocol

## Native inference

Send UTF-8 JSON over HTTP/1.1 to `POST /inference`, e.g. `{"text":"Hello","options":{"max_tokens":64}}`. Continue at `POST /inference/{checkpoint_id}` (32 lowercase hex digits).

- On start, supply optional `system` text and conversation `history`.
- Send current or historical `images` as `{mime,filename,data}` with base64 JPEG, PNG or WebP data. Limits per request are 32 images total and 32 MiB decoded per image.
- For `tools` (`{name,description,parameters}`, JSON Schema), start with `options.reasoning: true`. Default is `false`.
- Greedy decoding shares 262,144 tokens between prompt and output. Default output is min(65,536, remaining). Below 16,384 remaining, set `options.max_tokens` between 64 and the remainder. Below 64, shorten the prompt.

HTTP 200 streams `application/x-ndjson`, one event per line.

| `type` | Fields |
| --- | --- |
| `text` | Visible `text` fragment |
| `reasoning` | Reasoning `text` fragment and zero-based `block` |
| `call` | `name` and complete `arguments` object |
| `done` | `checkpoint_id`, `finish_reason`, `usage`, `log` |
| `error` | `code`, `message`, `log` |

After `done` and HTTP completion, the previous ID is retired. Use the new ID and execute any calls. A round that stops with calls ends with `finish_reason: "calls"`. Return exactly one string per call in stream order, even alongside text or images, e.g. `{"results":["19.90 EUR",""]}`. An empty result uses `""`.

Before streaming, failures return an HTTP error with a JSON `error` object. Retry temporary store failures with the same ID. On `404 checkpoint_not_found`, start over at `POST /inference` with the current input and the original `system`, `tools` and reasoning setting. Replay the conversation in `history` as an ordered array of client inputs (`text`, `images`, `results` and optional `options.max_tokens`) and streamed `text`, `reasoning` and `call` events. Omit `done` and `error`. If history ends with pending calls, send their results in the current request.

Continue on the VM that issued the ID. To move it, call `GET /saveCheckpoint/{checkpoint_id}` there. After `204`, continue on any VM sharing its checkpoint store. Starts without history can reuse system prefixes of at least 8,192 tokens.

## OpenAI compatibility and status

Set `model` from `GET /v1/models`. Each call takes the full `prompt` (`POST /v1/completions`) or `messages` (`POST /v1/chat/completions`). `stream: true` selects SSE ending in `data: [DONE]`.

For new conversations or handoffs, choose a VM returning `200` from `GET /health`. Check `GET /status` for `state` (`ready` or `shutting down`) and `stats` (0–90 one-second samples). The latest counts requests in decode (`sessions_inference`), GPU prefill/KV work (`sessions_kv`) and other phases (`sessions_other`).

## Checkpoint store

At `/{id}` (32 or 64 lowercase hex digits), `PUT` needs `Content-Length` (max 24 GiB). New uploads return `201`, existing objects `204` or `412` with `If-None-Match: *`. `GET` reads bytes or probes with that header (`304` present, `404` absent). `DELETE` returns `204` even if absent. The store acknowledges uploads in RAM and persists them asynchronously.
