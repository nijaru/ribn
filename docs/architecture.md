# Current implementation

The [numerical example](../examples/tensor-cpu/README.md) lives outside the
engine's Cargo workspace. Its [scoring function](../examples/tensor-cpu/src/compose.rs)
shares the projection with [tiled CPU retrieval](../examples/tensor-cpu/src/lib.rs).
Only full scoring has a CUDA control. The private operation interface and
the engine's scratch-backed views are not a public tensor API.

The workspace runs one prepared model per engine. One worker
owns logical progress and one synchronous runner owns physical execution.
The HTTP runtime never drives device work directly.

## Source owners

| Owner | Responsibility |
| --- | --- |
| [ribn-cli](../crates/ribn-cli/src/main.rs) | Parse flags, stream local completions and assemble the service. |
| [ribn-engine](../crates/ribn-engine/src/lib.rs) | Admission, blocking preparation, execution thread, response streams and drain. [Gemma loading](../crates/ribn-engine/src/gemma4.rs), its [tokenizer bridge](../crates/ribn-engine/src/gemma4/tokenizer.rs) and [packed Qwen4 loading](../crates/ribn-engine/src/qwen4.rs) are shared by local and HTTP callers. |
| [ribn-server](../crates/ribn-server/src) | HTTP lifetimes in `router.rs` and wire formats in `api.rs`. Depends on the engine, never the reverse. |
| [ribn-core](../crates/ribn-core/src) | Logical scheduling, state layouts, page ownership, radix reuse, step contracts, shared sampling and CPU reference operations. |
| [ribn-models](../crates/ribn-models/src) | Checkpoint inspection, model-specific preparation and forward execution, CPU oracle runner. |
| [ribn-cuda](../crates/ribn-cuda/src) | Linux device binding, streaming uploads, CUDA launches, graph reuse, sampling and readback. |
| [ribn-metal](../crates/ribn-metal/src) | Metal weights, buffers, command encoding and synchronous readback on macOS. |

## Text generation

1. [Gemma preparation](../crates/ribn-models/src/arch/gemma4/preparation.rs)
   validates the text tensor inventory, context and capacity. It runs the
   forward buffer allocation logic against a sizing cursor. CUDA streams the
   selected weights; Metal binds a filtered host store.
2. The engine reserves admission before tokenization and grammar compilation.
   The worker takes prepared commands and enqueues validated token prompts.
3. The [scheduler](../crates/ribn-core/src/scheduler.rs) budgets decode first,
   then continuing prefills and new work. It ranks waiting requests by reusable
   prefix depth with an age override. It owns allocation and pinning, not kernels.
4. A [StepPlan](../crates/ribn-core/src/runner.rs) describes ragged token
   ranges, page tables, sampling controls and emitting rows. The runner lowers
   one batch. Gemma puts emitting tokens first, in plan order, before
   embedding. KV writers process every row using its sequence and absolute
   position. The KV-sharing tail, final norm and output projection see only
   the emitting rows. Intermediate prompt chunks thus populate KV without
   running the tail. The scheduler validates the receipt before committing
   tokens, publishing blocks or retiring pages.
5. The worker handles grammar progress, detokenization, stops and bounded
   delivery. Disconnects and slow consumers do not block other sequences.

## Extending execution

Keep model semantics and physical sizing with the model. Keep device handles,
launches and synchronization with the runner. The shared
[model interface](../crates/ribn-models/src/registry.rs) and
[operations](../crates/ribn-core/src/ops.rs) support portable execution and
CPU comparisons. A specialized path can lower the same logical step without
making the scheduler choose kernels. It must preserve sequence identity,
state ownership, numerical quality and terminal behavior.

The [Glimmer engine loader](../crates/ribn-engine/src/glimmer.rs) verifies
a single GGUF and starts a [one-lane CUDA runner](../crates/ribn-cuda/src/glimmer/runner.rs).
It chooses resident or streamed weights at startup and uses shared host sampling. Both frontends accept
literal completions. For Chat Completions, the [Glimmer processor](../crates/ribn-models/src/arch/glimmer/chat.rs)
builds structural IDs and a per-request recipient filter. The request stream
delivers only the assistant's user-directed answer, so HTTP streaming and
collection never parse recipient headers.

The [packed Qwen4 runner](../crates/ribn-cuda/src/qwen4/runner.rs) is one
such specialization. The execution thread binds a decoder borrowing the
resident weight allocation. The [engine gate](../benchmarks/qwen4-qualification.md#single-lane-serving-engine)
submits literal text or token IDs through the ordinary scheduler and stream,
not a separate generation loop. With [two lanes](../benchmarks/qwen4-qualification.md#two-lane-serving-engine),
grants identify independent histories while row order determines scratch
and score placement. The CLI selects this runner with `--ple-shard` and
registers raw completions and single-turn Chat Completions. The model's
`TokenChat` processor creates structural IDs. `ServingEngine::submit_chat`
holds the request permit through encoding and returns the stream plus
the token ID that ends reasoning, if generation starts in that channel.
Both chat response formats switch channels by ID, never by matching text.

For optional single-lane dense reuse the runner advertises one immutable
[checkpoint](../crates/ribn-cuda/src/qwen4/block/decoder/snapshot.rs)
key. The scheduler checks all prefix IDs and the namespace at admission
and plans a save or restore. The runner owns physical storage and rejects
a stale restore. The engine reports actual restored coverage only after
the synchronous step succeeds. This does not make recurrent pages
independently shareable through the radix cache.

There is no distributed rank plan, speculative acceptance or asynchronous
submission API. The [resource protocol](resource-protocol.md) describes the
current invariants. The [target design](inference-engine-design.md) and
[roadmap](roadmap.md#decision-milestones) describe what needs evidence next.
