# Serving text

For GGUF, see [Glimmer](#packed-glimmer) or [Qwen4](#packed-qwen4). For Gemma, follow these steps.

Use the [build and request example](../README.md#try-it) or run
`ribn serve --help`. Supply one checkpoint directory positionally or with
`--model`. The API model ID defaults to the directory name; use
`--model-name` for a stable ID. The server accepts loopback HTTP/1 only,
one request per connection. It has no authentication or TLS.

## Embed in Rust

For Gemma 4, use `ribn_engine::Gemma4Options::default().load(directory)?`
with the [checkpoint files](../README.md#serve-gemma). Enable `cuda` on
Linux; macOS selects Metal. The returned engine supports the same
`generate`, stream and drain calls below. For a literal local completion
use `ribn generate DIRECTORY --prompt TEXT` without `--ple-shard`.
The default Gemma context is 8,192 tokens including output.

For the [packed Qwen4 pair](#packed-qwen4) on Linux CUDA, use a path
dependency on `crates/ribn-engine` with feature `cuda` and Tokio 1 with
feature `rt`. The [complete application](../crates/ribn-engine/examples/embedded.rs)
needs no HTTP libraries. From the workspace root with both shard variables set:

```sh
cargo run --release --locked -p ribn-engine --features cuda --example embedded
```

`Qwen4Options::default().load(first, second)` blocks through verification,
upload and worker startup. Load once outside the async executor. On Tokio,
`engine.generate(prompt, max_tokens).await?` returns a bounded greedy
stream. Read `stream.recv().await` until `Finished` or `Failed`. Append
all text deltas, including final text with no token ID. A slow consumer
can receive `Finished` with reason `Cancelled`. Drop the stream to cancel
early or release its admission slot. Reuse the engine for subsequent
requests; `engine.drain().await?` closes admission and waits for teardown.

`ribn generate FIRST --ple-shard SECOND --prompt TEXT` uses this same
loader with one dense lane. It writes literal completion text to stdout
without adding a newline. Ctrl-C during generation cancels and drains.
`--json` buffers one result with `text`, `token_ids`, `finish_reason`,
`prompt_tokens` and `completion_tokens`. The default is 64 new tokens;
the prompt and output together must fit 2048 for Qwen4. Use HTTP for chat or indexed
history. A missing or unsupported flag exits 2; a loading or
generation error exits 1.

## Packed Glimmer

On Linux CUDA, pass the single [pinned Unsloth UD-Q4_K_XL file](../benchmarks/glimmer-reference.md)
without `--ple-shard`. With at least **18 GiB free** on the GPU at load time,
the engine preloads all decoder and output tensors before reporting ready.
Otherwise it streams most weights on every step, which can take seconds per
token. Placement stays fixed until reload. Embeddings stay on the host.

With cuBLAS available, the resident decoder uses
[grouped integer projections](../benchmarks/glimmer-serving.md#integrated-grouped-prefill)
from 193 rows and tiled attention for initial prompts of that size.
Without cuBLAS it keeps packed projections. On RTX 4090 the grouped
path passed all 45 [independent long-chat checks](../benchmarks/glimmer-reference.md#integrated-long-prefill-correction)
(peak logit error below 4.58e-4). Strict historical replay failed;
every out-of-tolerance difference moved closer to F64.

```sh
target/release/ribn generate "$RIBN_GLIMMER_GGUF" --prompt 'The capital of France is' --max-tokens 3 --json
target/release/ribn serve "$RIBN_GLIMMER_GGUF" --model-name glimmer
```

From another terminal:

```sh
curl -sS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","prompt":"The capital of France is","temperature":0,"max_tokens":3}'
```

The default model ID is `muse-glimmer-1.5-30b`. The engine verifies SHA-256
on startup; keep the file immutable while loaded. In Rust use
`ribn_engine::GlimmerOptions::default().load(path)?` outside the async executor.
One sequence runs at a time. Prompt and output together must fit 2,048
tokens. HTTP defaults to eight new tokens, subject to the output cap.
String prompts get BOS; explicit token arrays are used as supplied.
For `/v1/chat/completions`, supply one string user message, optionally
preceded by a string system message. Set `reasoning_effort` to `low`,
`medium`, `high` or `xhigh` (template default). The template runs without
a current date. Only the final user-directed message is delivered.
Headers, internal reasoning and commentary still count toward usage; a
length stop before the answer can return empty content. **Set an explicit
chat budget** and allow a long connection deadline for streamed weights.
For example, start the server with `--connection-deadline-secs 1200` and run:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Reply with just the number 7."}],
       "reasoning_effort":"low","max_tokens":128,"temperature":0}'
```

History, tools, media, chat stops, logprobs and response formats are
unsupported. No Responses, Messages, schema decoding or prefix sharing.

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

For repeated prompts on a **trusted, single-tenant server**, add
`--prefix-checkpoint 1024` or `--prefix-checkpoint 768`. This is off by
default and requires one lane and the 2,048-token dense context. All
clients of this server share one entry; a hit can reveal that a prefix
was previously submitted. Do not enable it across trust boundaries.
Restart to clear retained state.

The server saves one complete continuation after the chosen number of
prompt tokens, including chat framing. Longer prompts with identical
leading token IDs reuse it. A different eligible prefix replaces it;
shorter prompts and prompts ending exactly at the boundary bypass it.
Sampling always runs on fresh suffix logits. With the option enabled,
Chat Completions and Completions report
`usage.prompt_tokens_details.cached_tokens` (zero on a miss). For SSE
request `stream_options: {"include_usage": true}`. Prompt totals still
include reused tokens. The checkpoint is separate from live arena pages.
Both sizes added 96 MiB to measured ready process memory on the 4090.
See [checkpoint serving measurements](../benchmarks/qwen4-execution.md#bounded-checkpoint-serving)
for the trade-off between longer hits and earlier edits.

History, tools, media, stop strings, response formats, chat logprobs and
`chat_template_kwargs` are unsupported. Responses, Messages and Messages
token counting return 404. Discovery and health routes remain available.

The default is one lane. When a step contains only one request, dense
single-token decode uses [CUDA graph replay](../benchmarks/qwen4-execution.md#solo-replay-with-two-lane-capacity)
at either capacity. Indexed and two-request steps run eagerly.
Add `--max-concurrency 2` to share decode work
between two requests. A single lane takes up to 256 tokens per step. Two
lanes can take 257 in total, so a decode token and a full 256-token prompt
chunk can both advance. The runner executes those two operations serially:
the stream still waits for the prompt chunk. Prefill chunks of 64 or more
tokens use transient FP8 dense projections on the packed weights. This can
change generated text. See the [wide execution checks](../benchmarks/qwen4-execution.md#exact-active-widths-through-256).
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

Probes share the listener but need no generation permit. When all connection
slots are occupied, a probe can wait in the TCP backlog before its own
deadline starts. A probe timeout alone does not identify a stuck worker.
A stalled reader can also retain a request permit after generation cancels,
until the response is dropped or the connection deadline expires.

Generation admission is nonblocking. A request that gets a slot-exhaustion
503 has no place in the worker queue and accrues no scheduling priority.
If retrying, bound attempts by the caller's deadline and add jitter to
backoff. [Periodic offers](../benchmarks/README.md#class-order-and-arrival-timing)
can repeatedly miss free slots even while other requests complete.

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
  Compare `ribn_admission_in_use` with `ribn_admission_limit` for actual
  request permit occupancy. Preparation and retained responses can hold
  all permits while scheduler gauges are zero. Conversely, the worker
  refreshes scheduler and arena gauges after a step. During
  [lane turnover](../benchmarks/README.md#lane-turnover-during-continuation)
  a permit can return before those gauges refresh. A scrape is not an
  atomic snapshot or a retirement receipt. The counters
  `ribn_admission_slots_exhausted_total`, `ribn_admission_queue_full_total`
  and `ribn_admission_unavailable_total` separate permit pressure, a full
  execution command queue and drain or worker closure. They exclude invalid
  inputs and transport limits. `ribn_requests_total` counts successful
  publication, not every attempt. Embedded callers can read the same
  fields via `engine.metrics().snapshot()`; each engine owns its metrics.
  After successful drain, `ribn_requests_total` equals `ribn_completed_total`
  + `ribn_cancelled_total` + `ribn_failed_total`. The drain report gives
  the same three outcomes. Completion includes stop matches; cancellation
  includes disconnects observed by the worker and full response mailboxes.
  Failures include request-local errors and unresolved commands lost on
  worker exit. Worker failure does not produce a successful drain report.
  Live scrapes sample counters independently. A completed request need
  not have reached its client, and its stream may still hold a permit.
  After successful scheduler settlement, `ribn_prefill_tokens_total`
  and `ribn_decode_tokens_total` count input tokens in executed prompt
  slices and continuation steps. `ribn_reused_prompt_tokens_total`
  counts the prompt prefix skipped once at the first settled slice,
  whether restored from radix pages or a runner checkpoint. These
  aggregate counts include work before a later cancellation, exclude
  abandoned rows and failed steps.
  Multiply `ribn_prefix_cache_pages` by `ribn_arena_page_bytes` for
  radix storage **within** the arena. `ribn_checkpoint_capacity_bytes`
  is the configured device payload **outside** the arena, even before
  the first save. Zero radix pages does not imply zero retained state.
  These capacities exclude allocator overhead, weights and scratch;
  they are not live device memory readings or drain receipts. Restrict `/metrics` to trusted
  operators: differencing counters around an isolated request can reveal
  prefix reuse even when the response omits it. Decode inputs are not
  sampled outputs: the first decision comes
  from prefill and the final output need not be fed back.

See the [request types](../crates/ribn-server/src/api.rs) for exact fields.
Unknown fields and invalid controls are rejected. Generation requires a
nonempty token prompt and a positive output budget. Rendered prompt text is
limited to 256 KiB and serialized grammar schemas to 64 KiB. An unknown model
returns 404; exhausted admission returns 503. A stream can fail after headers:
require its terminal event rather than treating EOF as success.

The worker cancels abandoned streams and consumers that fill the token queue.
SIGINT or SIGTERM stops acceptance and closes generation admission before
the one-second HTTP grace period. An accepted connection that has not yet
published work can still receive 503. Published requests can finish within
the grace period and their original deadlines. The server drops remaining
connections and waits for worker teardown. On success it logs completed,
cancelled and failed publication counts and the free/total page count.
An execution-owner failure returns an error instead of a drain receipt.

Embedded callers can close admission with `engine.begin_drain()` and await
`engine.drain()` to verify retirement, or call `drain()` alone. Neither
the HTTP grace period nor cancelling a waiter bounds a synchronous device
call. Blocking CPU preparation can still delay runtime exit after worker
teardown; it cannot publish once admission closes.

## Live preparation and wait latency

`/metrics` exposes two cumulative Prometheus histograms in seconds without
`step-trace`. `ribn_preparation_seconds` covers engine submission through
preparation. `ribn_first_runner_wait_seconds` covers the interval from
there to the first runner call, including publication, queueing, planning
and grammar masks. For example, estimate p95 wait over five minutes:

```promql
histogram_quantile(0.95, rate(ribn_first_runner_wait_seconds_bucket[5m]))
```

Both histograms sample a request once when it first enters execution,
even if the first slice emits nothing or the call fails. They exclude
rejections and requests lost or cancelled before entry. Later cancellation
does not remove a sample. A stalled queue can therefore show **no new
samples**: also check `ribn_waiting_requests`, permit use and rejection
rates. These distributions do not measure time to visible text; do not
add their percentiles.

Embedded callers get `preparation` and `first_runner_wait` in the metrics
snapshot. Pair `LatencyHistogram::UPPER_US` with `cumulative` for inclusive
bounds in microseconds. `count` includes values above 30 s and `sum_us`
includes all observations. Only fixed bucket counts and sums are retained.
