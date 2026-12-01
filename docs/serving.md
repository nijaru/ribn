# Local text serving

```sh
cargo run --locked --release -p ribn-cli --features cuda -- serve /path/qwen.gguf \
  --bind 127.0.0.1:8000 --model-name ribn --context-length 4096
```

The first line reports the bound URL, selected backend and API model ID.
A listening socket does not mean the model is ready. From another terminal,
check that `/ready` returns HTTP 200, then use the ID in `/v1/models` as the
request's `model` (here, `ribn`, not the GGUF filename):

```sh
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ribn","messages":[{"role":"user","content":"Explain a mutex."}],"max_tokens":64,"stream":true}'
```

For Qwen GGUF on CUDA, `run` and `serve` accept
`--experimental-wide-prefill` to use the separately prepared 16-token prompt
lane. It requires extra GPU scratch, does not change decode batch sizes, and
is off by default. See the [pinned Qwen device checks](../benchmarks/runtime-contract.md#ordered-recurrence-in-the-width-16-lane)
for the tested scope.

For Gemma 4, pass the local package directory to the same command:
`serve /path/to/gemma-package`, built with `--features metal` on macOS or
`--features cuda` on NVIDIA. Gemma uses its prepared context (16K paged KV
with automatic exact prefix caching on Metal; 4K on CUDA) and default device.
`--device` and `--context-length` apply only to Qwen GGUF. On Metal, pre-quantized MLX affine
group-64 4-bit/8-bit packages (`mlx_lm convert -q --q-bits 4|8 --q-group-size 64`)
load directly at their native precision without `--quantize` (`~0.60 s` / `~0.90 s`
weight load on Gemma 4 E4B). For BF16 packages on Metal, optional
`--quantize bf16|q8|q4` (default `bf16`; also available on `run`) streams
weights directly into affine group-64 quantized GPU storage on load (`q8`: ~7.4 GiB
weights / ~9.6 GiB RSS; `q4`: ~3.9 GiB weights / ~6.1 GiB RSS on Gemma 4 E4B).
Mismatched `--quantize` overrides on pre-quantized packages and non-`bf16` values
on non-Metal builds are rejected explicitly.

For native model-wide Gemma Metal, `run` and `serve` accept
`--max-resident-bytes <n>`. It caps requested lengths for weights, constants,
KV and batch scratch, not host staging, driver memory or peak RSS. If the
layout does not fit, loading fails before device preparation. `serve` closes the
listener and exits nonzero on a startup error. Use `--kv-blocks <n>` to change
the fixed KV pool size (default 2,048 blocks of 16 tokens each). Fewer blocks reduce resident bytes
but also reduce shared cache capacity and the maximum reachable span for
an individual request. Requests that cannot fit even in an empty pool are
rejected; temporary pressure still uses deferral and preemption. Nothing
resizes the pool automatically to fit the byte cap. Successful loads report
total resident bytes, KV blocks, and KV bytes to stderr. Other loaders reject
both controls rather than falling back. `--max-sequences <n>` prepares and
limits active sequences on Qwen CUDA and native model-wide Gemma Metal
(1–16 on Metal, default 16). On Metal it does not resize the fixed KV pool.
`serve --max-requests` independently bounds outstanding HTTP generation
requests. If higher than the sequence limit, accepted requests can wait in the
bounded runtime queue instead of competing for another active sequence.

To calculate the same layout on the host before loading, run
`ribn inspect /path/to/gemma-package` with the same `--quantize`, `--max-sequences`
and `--kv-blocks` options. Pass `--max-resident-bytes` to check
a cap without reserving it; `inspect` prints the layout and exits nonzero if
it exceeds the cap. Inspection does not read weight data or tell you whether
the device is available, how much memory is free, or whether allocation will succeed.

The adapter binds only to loopback. It has no authentication, TLS or authorization
boundary; do not expose it through a proxy. This is an experimental OpenAI-style
subset, not a general OpenAI-compatible server.

## Requests

POST JSON to `/v1/completions` or `/v1/chat/completions`, or discover the loaded
model via `GET /v1/models` and `GET /v1/models/{model}` (`503` while loading;
`404` for unknown model IDs).

| Field | Accepted input |
| --- | --- |
| `model` | Exact `--model-name` value (default `ribn`) |
| `prompt` | One string or one nonempty, flat array of unsigned 32-bit token IDs (up to 65,536); completions only, no template |
| `messages` | 1–128 text messages; roles `system`, `user`, `assistant`; `content` accepts a string or up to 64 `{"type":"text","text":"..."}` parts; artifact template applies |
| `max_tokens` / `max_completion_tokens` | Positive integer, default 32; limited by server cap and remaining context. `max_completion_tokens` is accepted on `/v1/chat/completions` (specify one, not both) |
| `stream`, `stream_options` | Default false; streaming optionally accepts `{"include_usage":true/false}` |
| `temperature`, `top_p`, `top_k`, `n` | `n` must be `1`. On a sampling-capable executor (currently Gemma 4 Metal model-wide through this loader), accepts finite `temperature >= 0`, `top_p` in `(0, 1]`, and optional `top_k`; on greedy-only executors, only `temperature = 0`, `top_p = 1`, and omitted/`0` `top_k` are accepted |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logprobs` | Only `1`, `0`, `0`, and `null` respectively |
| `stop` | One string or up to four strings, 256 bytes total; matched against decoded text and excluded from output |
| `seed` | Deterministic sampling seed when stochastic sampling is active; accepted with no effect on greedy decoding |
| `ignore_eos` | Boolean; disables artifact/chat token stops, not explicit strings |

Unknown fields, query parameters, content encodings and request trailers reject.
Multimodal input, tools, batches of prompts and structured output are unsupported.
Token IDs must come from the loaded model's tokenizer. Ribn uses them as
supplied: it does not insert BOS or EOS, tokenize them again, or apply a chat
template. The model's prompt, context and output limits still apply.

To get the IDs that Ribn would use for a raw string completion, send:

```sh
curl -fsS http://127.0.0.1:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"model":"ribn","content":"Explain a mutex."}'
```

The response is `{"tokens":[...]}`. The request is not a chat template call;
it uses the loaded model's ordinary string-completion policy, including any
special tokens that policy adds. The model field is optional for this route.
This is a local compatibility subset, not an OpenAI endpoint; tokenizer
overrides such as `add_special`, `parse_special` and `with_pieces` are
unsupported. The request shares HTTP and preprocessing capacity with
generation, but does not reserve KV pages or change generation metrics.

## Responses and limits

JSON responses contain one choice, finish reason and usage. Streams are SSE:
ordered deltas (starting with assistant role for chat), a `stop` or `length`
finish chunk, an optional usage-only chunk with empty choices, then `data: [DONE]`.
Usage counts committed tokens, including suppressed stop tokens. A failure after
headers sends an error frame then `[DONE]` without successful finish or usage;
a broken connection or deadline can end delivery without a final frame.

For local diagnostics, send `X-Ribn-Timing: capture` on a streaming request.
The first nonempty delta can carry a `ribn_timing` object, correlated by the
existing response `id`. The marks are elapsed nanoseconds from the server's
HTTP request slot grant:

| Mark | Boundary |
| --- | --- |
| `body_ready_ns` | Body validated and HTTP request prepared |
| `enqueued_ns` | Encoded request queued by the runtime |
| `admitted_ns` | Runtime finished first successful model admission |
| `first_prefill_submit_ns` | Entry to the first successful executor submit containing this request's prefill |
| `first_token_ns` | First runtime-committed token, including a suppressed stop |
| `first_sse_ns` | First nonempty SSE content ready for serialization |

This is neither a device clock nor client receipt timing. Immediate EOS,
errors before any visible delta, and frames without room for the extra
fields omit the receipt. Ordinary requests do not emit these fields.

Before streaming headers: 400 for invalid input (including prompt plus output
beyond context or beyond the paged Gemma model's total KV-pool capacity), 413 for byte limits,
503 with `Retry-After: 1` for unavailable or overloaded admission, 500 for
generation failure, and 404 for unknown routes. An invalid request discovered
after SSE headers uses the `invalid_request` error code instead.

Each HTTP/1 connection serves one request. Defaults include a 256 KiB JSON
body, 4,096 output tokens, 32 generation slots, 64 connections and a 120-second
absolute connection deadline. See `serve --help` for options.
HTTP slots include body reading and response consumption; they are separate from
application admission and active sequences. Qwen defaults to one active sequence;
increasing that limit can increase state reservation without increasing physical
batch width. Connection saturation closes excess sockets; generation-slot
saturation returns 503 without reading the body.

- `GET /health`: 200 while loading or serving; otherwise 503.
- `GET /ready`: 200 only while serving. It does not promise admission capacity.
- `GET /v1/models` and `GET /v1/models/{model}`: OpenAI model discovery (`503` while loading; `404` for unknown IDs).
- `GET /metrics`: Prometheus counters, gauges, latency sums/counts (`ribn_ttft_seconds_*`, `ribn_request_duration_seconds_*`), and—on paged-KV executors—live KV-pool and prefix-cache telemetry (`ribn_kv_blocks_{total,free,cached,pinned}`, `ribn_prefix_cache_{hit_tokens,miss_tokens,evictions}_total`); successful terminal counts do
  not imply that the client received the response. A model refusal at initial
  admission counts as rejected even if the SSE headers already said HTTP 200.
- On Qwen CUDA and model-wide Gemma CUDA/Metal, `/metrics` also reports
  `ribn_model_work_{submissions,forwards,prefill_tokens,decode_tokens,shared_prefill_tokens,shared_decode_tokens}_total`.
  These are cumulative counters for successful whole offers. A forward is a
  full model-layer pass, not a kernel or an output-head call. Shared tokens
  reused projections with another sequence; a multi-request scheduler offer
  can still execute serially. The counters exclude padding and pending or
  failed offers, and can include completed work whose client disconnected.
  They are not request usage or device time. Unsupported executors omit them.

SIGINT/SIGTERM stop admission and abandon connections before model cleanup.
Disconnect or timeout cancels client interest, not pending device work.

See the [HTTP adapter contract](resource-protocol.md#text-http-adapter)
for ownership and bounds, and the [real-device qualification](../benchmarks/runtime-contract.md#initial-text-http-qualification-2026-10-13)
and [SDK gate](../benchmarks/README.md#http-sdk-compatibility-gate) for tested scope.
