# Serving text

For packed Qwen4, see [below](#packed-qwen4). For Gemma, follow these steps.

Use the [build and request example](../README.md#try-it) or run
`ribn serve --help`. Supply one checkpoint directory positionally or with
`--model`. The API model ID defaults to the directory name; use
`--model-name` for a stable ID. The server accepts loopback HTTP/1 only,
one request per connection. It has no authentication or TLS.

## Packed Qwen4

On Linux CUDA (sm_89 or newer), supply the two [pinned UD-IQ4_XS
shards](../benchmarks/qwen4-qualification.md#raw-http-completions) in order.
The loader verifies both digests. The API model ID defaults to `qwen4-35b-a3b`.

```sh
ribn serve "$RIBN_QWEN4_SHARD" --ple-shard "$RIBN_PLE_SHARD"
```

Use the completions example below with that model ID. Text is literal, including
strings such as `<think>`. Token IDs bypass encoding. For single-turn chat:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply yes."}],
       "reasoning_effort":"off","temperature":0,"max_tokens":32}'
```

Send one user message, optionally preceded by a system message. Content
must be a string. Set top-level `reasoning_effort` to `off` for a direct
answer or `low`, `high` (default) or `xhigh` for adaptive reasoning.
The latter modes return `reasoning_content` separately from `content`
(in SSE, the corresponding delta fields). Reasoning and control tokens
consume the output budget. If generation reaches the limit before reasoning
ends, the answer is empty and `finish_reason` is `length`. Allow enough
room for both the framed prompt and output; try 200 output tokens for
the short example in thinking modes.

History, tools, media, stop strings, response formats, chat logprobs and
`chat_template_kwargs` are unsupported. Responses, Messages and Messages
token counting return 404. Discovery and health routes remain available.

The default is one lane. Add `--max-concurrency 2` to share decode work
between two requests. A single lane takes up to 32 tokens per step. Two
lanes can take 33 in total, so a decode token and a full 32-token prompt
chunk can both advance. The runner executes those two operations serially:
the stream still waits for the prompt chunk. See the
[mixed-load gate](../benchmarks/qwen4-qualification.md#mixed-load-and-chunk-stability).
The default
[dense layout](../benchmarks/qwen4-qualification.md#dense-continuation)
allows **2,048 tokens per request**, including chat framing, reasoning
and requested output. A 2,045-token prompt leaves three output tokens.

For [indexed execution](../benchmarks/qwen4-qualification.md#indexed-serving),
pass `--max-model-len 2112`. This prepares every lane to retain the index
from the first token, even for short requests. A 2,108-token prompt leaves
four output tokens. The only accepted context sizes are 2,048 and 2,112.
Omit other scheduler overrides and `--quantize-fp8`. Connection, request
and output limits below still apply.

## Choosing capacity (Gemma)

| Flag | Default | What it limits |
| --- | ---: | --- |
| `--bind` | `127.0.0.1:8080` | Loopback host and port |
| `--max-connections` | 256 | Accepted HTTP connections, including incomplete requests and slow readers |
| `--connection-deadline-secs` | 300 | Time from accept through the response, not an idle timeout |
| `--max-requests` | 256 | Generation requests in preparation, queued, executing or holding an engine stream |
| `--max-concurrency` | 4 | Simultaneously running sequences, used to size KV storage |
| `--max-model-len` | 8192 | Prompt tokens plus requested generation per sequence |
| `--max-output-tokens` | unset | Optional generation ceiling; omitted request budgets default to 64 or the ceiling if lower |
| `--max-tokens-per-step` | 1024 | Shared decode and prefill work per step |
| `--prefill-cap-when-decoding` | unset | Optional positive prefill limit on steps containing decode work |

To reproduce older runs, set **both** request and concurrency limits explicitly.
Increasing queue capacity does not increase execution width. Reduce concurrency
or context for KV pressure and the step budget for activation pressure. The
server checks the checkpoint context and separate 4 GiB KV and scratch limits;
these are not a guarantee that weights, workspaces and runtime allocations fit.
CUDA `--quantize-fp8` is experimental and failed the answer-quality gate.
Use BF16 for the reference configuration.

## Responses and limits

Every generation request names the served model. Use `stream: true` for
server-sent events. For example:

```sh
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

These are text subsets, not full vendor API implementations:

- `POST /v1/completions`: one text prompt, a singleton text array or token IDs.
  Only one completion is supported. IDs bypass tokenization; include any
  required special tokens yourself.
- `POST /v1/chat/completions`: text messages, optional JSON-schema constraints
  when grammar setup succeeds, and optional logprobs. Both completion routes
  accept temperature, top-p, top-k, seed, stop strings and streaming usage.
- `POST /v1/responses`: stateless text or message input, temperature, top-p
  and `max_output_tokens`. A length stop reports an incomplete response.
- `POST /v1/messages`: text messages, optional system prompt and stop sequences,
  required `max_tokens`. Use `POST /v1/messages/count_tokens` for input counts.
- `GET /v1/models` and `GET /v1/models/{model}`: model discovery.
  `GET /healthz`, `GET /readyz` and `GET /metrics`: liveness, readiness
  and Prometheus metrics. Readiness is not a free-slot count.

See the [request types](../crates/ribn-server/src/api.rs) for exact fields.
Unknown fields and invalid controls are rejected. Generation requires a
nonempty token prompt and a positive output budget. Rendered prompt text is
limited to 256 KiB and serialized grammar schemas to 64 KiB. An unknown model
returns 404; exhausted admission returns 503. A stream can fail after headers:
require its terminal event rather than treating EOF as success.

The worker cancels abandoned streams and consumers that fill the token queue.
SIGINT or SIGTERM stops acceptance, gives connections up to one second to
finish within their original deadlines, then drops remaining peers and drains
the worker. This grace period does not bound a synchronous device call.
