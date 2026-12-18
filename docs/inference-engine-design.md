# Inference engine design

Status: target design. The model-wide GPU execution decision dates to 2026-11-05.
[Resource protocol](resource-protocol.md) owns execution/resource transitions;
[roadmap](roadmap.md) owns delivery order, open implementation choices and gates;
[architecture](architecture.md) maps current source. Public v0 interfaces are unstable.

The six-crate runtime implements a synchronous text serving subset. Treat
older source references below as design context, not current APIs. For the
implemented boundary see [source owners](architecture.md#source-owners) and
[current resource ownership](resource-protocol.md#current-boundary).

## Scope and success criterion

Ribn is one Rust project for running and building models. The inference
engine is the main route to adoption. Develop the tensor framework against
both engine workloads and programs that never generate a token. Keep them
in one workspace while the interfaces evolve.

Judge engine competitiveness on the intended
workload: time to first token and memory footprint on a local machine, for example,
or throughput within latency objectives under concurrent load. Initial serving
comparisons target vLLM, SGLang and similar engines.

Reliability, memory efficiency and the speed of adding model support matter
alongside performance. Broad coverage is a long-term goal. A change can target
one model and device without introducing a general abstraction or requiring
every kernel to be written in Rust.

Qwen GGUF/CUDA and the development RTX 4090 are qualification workloads, not the
product boundary. Establish a matched competitive baseline now, expand qualified
workloads and support, and report gaps. Pin hardware, artifacts, quality policy,
competitor versions, protocol semantics and arrival distributions. Neither internal
speedups nor a feature checklist establishes competitiveness or optimality.

**Server-first** means designing for sustained concurrency, fairness, overload,
cancellation and bounded memory. Local inference needs neither a server process
nor IPC. CLI, Rust, Python and HTTP reuse model behavior and
execution ownership rather than implementing separate schedulers. Minimal serving and
competitive measurement must not wait for prefix caching, broad model coverage or a
kernel-language migration. The qualified contiguous path is a valid initial baseline.

All v0 APIs may be replaced. Remove superseded paths rather than adding compatibility
shims; retain correctness evidence and explicitly scoped qualified fallbacks.

## Three ways to use Ribn

| User task | What Ribn should provide | What the user should not have to do |
| --- | --- | --- |
| Run a model | CLI for local execution, inspection and serving | Write Rust, manage device buffers or start a server for local use |
| Embed inference | Rust engine library that loads a supported model and returns a handle for generation, streaming and cancellation | Invoke the CLI, link an HTTP stack or assemble a scheduler and runner |
| Write computation | Rust tensor operations that compose into model layers or ordinary numerical programs | Load a checkpoint, construct a request or depend on token scheduling |

These are target experiences, not package names. The arrows below show
who calls whom. HTTP is an adapter; it does not own the engine.

```text
CLI local ────────────────┐
CLI serve → HTTP adapter ─┼─→ engine → model implementation ─┬─→ tensor operations
Rust application ─────────┘                                 └─→ native region
Rust numerical program ───────────────────────────────────────→ tensor operations
```

A model can combine tensor operations with a native region on the same
device. The backend must honor the same storage, arithmetic and completion
contracts at the join. The framework never calls up into the scheduler.
A user who needs only tensor math should not pay for model loaders or
networking. A user who needs only inference should not have to choose
a tensor execution strategy.

**Current gap.** The [CLI](../crates/ribn-cli/src/main.rs) has `serve`,
`verify` and `doctor`, not a local generation command. It assembles
model-specific loaders and runners. [ServingEngine](../crates/ribn-server/src/engine.rs)
already serves Rust callers but lives in the HTTP package. Move construction
behind a library entry point shared with the CLI before adding another
frontend. A facade that still requires callers to wire device resources
or pulls in HTTP unconditionally does not close the gap.

## Four boundaries

1. **Artifacts and model definition:** validated configuration, processors, parameter
   interpretation, operations and continuation semantics; no serving lifecycle.
2. **Prepared execution:** owning a model-wide backend program, persistent sequence
   state, physical GPU batch layouts, kernels, workspaces and completion dependencies;
   CPU and qualified single-sequence device paths remain legitimate fallbacks.
3. **Execution policy:** specialized AR, batch/encoder and later iterative/training
   runtimes; own admission, progress, fairness and logical commitment.
4. **Application access:** operation-specific owned requests/results, bounded submission,
   cancellation, diagnostics and frontend adapters.

```text
CLI / Rust / Python / HTTP
            |
operation-specific model handle + processor
            |
   +--------+----------------+----------------+
   |                         |                |
AR token runtime       batch / encoder    iterative runtime
continuation           pooling / scores    diffusion / other
   |                         |                |
   +------ model/backend prepared execution --+
                         |
             storage / devices / kernels
```

A single-runtime model crosses one application boundary to one mutable execution owner.
Do not insert pass-through orchestrator/worker/executor layers. A shallow composition
owner is justified by actual cross-runtime dependencies, placement, bounded handoff,
cancellation or output ordering, not merely by a model having multiple components.

`crates/runtime` (`ribn`) remains the AR runtime, not the universal inference API.
Encoders, speech encoder-decoder models and iterative media generation have different
units of progress. Share mechanisms where concrete consumers demonstrate reuse, not
scheduling policy or fictional token requests.

### What two workloads actually share

Design test, not a new runtime API. Compare a second packed Qwen4 request
with a pooled embedding request. Both need bounded preparation, a decision
on capacity before submission, a completion check before publishing data,
and a way to abandon delivery without losing track of live storage. They
do **not** need the same queue, progress unit or result representation.

| Decision | Packed generation | Pooled embeddings |
| --- | --- | --- |
| Can this request fit alone? | Check complete prompt plus generation against a supported history. | Check input bytes, token limit and output shape × element size with checked arithmetic. |
| What can run together? | Schedule suffixes of live histories; backend maps rows to persistent lanes. | Pack compatible inputs within row, token, workspace and result-byte limits. No continuation. |
| What survives device completion? | A validated continuation for the next step and bounded stream events. | A result allocation until consumed or discarded, even if the caller already dequeued its handle. |
| What does cancellation release? | Unsubmitted work immediately; a lane only once its last use completes. | Suppress delivery for that row. Retain shared batch storage until all device and consumer uses finish. |

For example, a reader can retain the first embedding while requesting a
second. Releasing the byte charge at dequeue allows unbounded retained
results. Holding the entire device workspace until that reader drops a
copied host vector instead blocks unrelated work. Charge the owning
allocation: release staging after the copy completes, transfer the result
charge to the returned buffer, and keep a shared backing allocation charged
once until its last view drops. A caller-owned copy outside the service
budget is a separate, explicit boundary.

Keep the [current text path](architecture.md#text-generation) direct.
Do not pass embeddings through token sampling or expose a message route
merely because a tokenizer exists. Extract a common primitive only when
both callers agree on its release event and failure behavior. Test this
with a stalled reader, a cancelled sibling and a valid peer before claiming
the same resource bound for both. A downstream device consumer adds a
different lifetime; see [composition](pipeline-composition.md).

## Application API and serving

Users load or serve a model and invoke a supported operation. Internal runtime selection
is not a mandatory task-default ceremony.

- CLI: `ribn run <model>`, inspection and benchmark utilities.
- Server: `ribn serve <model>` with a documented protocol subset, streaming,
  health/readiness, metrics, bounded overload, disconnect cancellation and shutdown.
- Rust/Python: cloneable loaded handles and owned results/streams; operation-specific
  generate/chat/embed/score/transcribe methods as support exists. Preserve direct,
  channel-free runtime access.
- Use operation-appropriate protocols. Chat, embeddings, reranking, audio and media
  generation are not interchangeable payloads. Reject unsupported operations/options.

The initial HTTP adapter now serves the documented loopback text subset; wider
operations and general loading remain targets. Keep serving a thin adapter over the
owned text facade, not a second execution loop.

Python access has two roles: existing protocol clients for a separately served model,
and eventual native bindings for offline batches, evaluation, data generation and
custom Python servers. Native bindings must wrap the same Rust model handles,
admission, streams, cancellation and shutdown owners, not add another scheduler.
Python remains optional for Rust/CLI use. A Python API does not imply execution of
arbitrary Python model code or automatic support for every Transformers architecture.

Bound connections, request-body bytes, retained input/options, preprocessing, application
requests and buffered responses separately. Payload lengths do not bound spare capacity,
message containers or stop lists. Acquire admission before expensive processing and
validate retained allocations before queue insertion. Slow clients
cannot occupy unbounded transport buffers or prevent cancellation and healthy-peer
progress. Network/authentication/fetching policy stays above model execution.

Separate load/resource configuration, scheduler policy, request generation settings and
serving settings. Prefer ordinary typed structs/errors to typestate machinery or
`infer(Any) -> Any`. Async submission must not block an async executor with tokenization
or GPU polling. An owned stream yields ordered deltas and one terminal outcome;
abandoning it never asserts device completion. Direct access need not create a worker.

## Execution and scheduling


### Model-wide physical execution (selected 2026-11-05)

**The optimized GPU execution unit is a prepared model and a physical batch,
not a synchronous per-sequence decoder object.** Retain `GenerationExecutor`
for logical policy, bounded admission, output credits, cancellation and
commitment. The Gemma `GemmaDecode` interface and
`executor/batch.rs` serial loop remain CPU/reference and qualified
single-sequence GPU fallback mechanisms; they must not be the foundation
for multi-request CUDA/Metal execution. Do not build a second scheduler
or universal graph IR to replace them.

One model/backend owner binds (sequence identity and incarnation, executable
snapshot, committed prefix, accepted range, full continuation state) to
one or more **physical lanes**. Preparation records packed token and
position spans, continuation/state indices, original result destinations,
qualified kernel variant, immutable transfer staging and memory/output
grants for the aggregate offer. Compatibility follows concrete kernel,
dtype, KV/recurrent layout and attention constraints; different prefixes
or reachable capacities are not intrinsically incompatible. A mixed
logical offer may initially use separately packed prefill/decode lanes.

Submission consumes exactly that prepared transaction. Shared projections,
attention and state operations must perform actual multi-sequence work:
a loop of complete per-sequence model forwards is a *serial fallback*,
not physically batched serving. Each in-flight submission owns its
staging, descriptor/page-table versions, output slots, workspace and
completion dependencies. Partial enqueue is uncertain execution, not a
clean request rejection. After physical completion, validate all rows,
map them to their original stable identities and accepted boundaries,
and only then commit logical progress, sampling results, usage and output.
Cancellation never implies device completion; failed drain retains
every potentially device-visible owner and byte charge.

Begin depth one with whole-offer completion. Prepare ownership now so
bounded independent-sequence preparation/execution overlap can be
introduced without reusing in-flight buffers. Same-sequence work-ahead,
graph replay and speculation require stronger per-submission dependencies
and projected-versus-committed state contracts; they are not implied by
an async frontend.

Gemma's shared `Gemma4CudaModel` already owns weights, kernels, stream
and working sets: make it the nucleus of the new model-wide executor,
including physical sequence cache ownership, rather than acquiring the
model mutex for one complete per-sequence forward. Preserve CPU and
qualified CUDA serial implementations as numerical/lifecycle references.
Qwen retains its own paged, recurrent and quantized backend representation
but follows the same behavioral ownership and batching principles.

### Device dataflow, staging and numerical qualification

Prefer staging indexed tokens/positions and needed PLE rows *once per
physical batch*, keeping intermediate activations and layer dependencies
on device where they win. Ordinary greedy serving can return just sampled
token IDs and completion evidence; full logits/logprobs are separately
bounded, charged outputs. Device argmax/sampling must preserve the selected
model numerical semantics before replacing host processing.

Do not blindly copy complete model tables into HBM. Pinned Gemma 4 E4B's
BF16 per-layer embedding is 262144 × 42 × 256 × 2 = 5,637,144,576 bytes
(5.25 GiB), before weights, KV, workspace and transient copies. Compare
full-device residency against indexed-row staging with actual physical
peaks. The earlier synchronous device-side PLE-combine substitution
improved 64-token prefill only 0.16% and failed its advancement gate.
The new model-wide path may change the economics, but repeating that
isolated candidate is not selected work.

Qualify packed/ragged GEMMs and attention, vendor kernels, fusion and graph
capture end-to-end with actual goodput, TTFT/ITL, fallback frequency,
physical memory and independently justified numerical/quality acceptance.
Graphs own stable addresses, per-replay input metadata and retirement
fences. Qualification must delay cache/feature loads and shared-metadata consumers
rather than relying on copies usually winning a race. Replay must preserve the eager
path's dependencies; an early metadata-read fence is not whole-model completion.
Launch count alone does not establish improvement.

### One owner, bounded overlap

One mutable owner serializes authoritative state transitions, not all CPU and GPU work.
The target separates persistent sequence state from each submission's input ordering.
Backend request rows remain stable while live; batch indirection gathers the rows needed
by a prepared kernel lane. Row identity is not allocation lifetime. Preemption/reuse needs
completion-safe reclamation, and derived metadata follows its executable snapshot.

First remove avoidable per-step allocation, metadata rebuilding and synchronization.
Then qualify bounded preparation/execution overlap when timelines show a benefit.
Each outstanding submission owns immutable transfer staging, table versions, output
credits, workspace and completion dependencies. A later submission cannot overwrite an
older buffer. Same-sequence dependencies, ordered commitment, EOS/cancellation and
failed-drain retirement must be explicit before allowing dependent work ahead of host
commitment. Start at depth one; deeper execution is a qualified backend capability,
not an async API guarantee. See the [overlap contract](resource-protocol.md#bounded-overlap-and-submission-ownership).

### Logical policy and physical batching

Use one logical progress frontier per sequence and a bounded token budget across prefill,
decode and replay. Phase remains an execution distinction, not a reason for unrelated
ownership paths. Give decoding latency protection while aging prefills/replays so neither
starves. Select policy and chunk sizes from measured TTFT/ITL/goodput tradeoffs; a token
budget is not a universal estimate of bytes or execution time. Once physical costs are
stable enough to calibrate, compare measured-time chunk budgeting against token budgeting
on identical lanes and latency/fairness objectives; no cost formula is selected here.

The model/backend negotiates aggregate feasible ranges and lowers them into a bounded
set of compatible physical lanes. Packed/ragged work must amortize weight reads across
heterogeneous requests where qualified kernels permit it. Request lengths, positions and
reachable capacities are data, not inherent model incompatibility. Actual layout, dtype,
state shape and kernel constraints still determine compatibility. Never remove a check
without qualifying the replacement addressing path or pad every request to maximum
context merely to preserve a dense kernel.

For a serial executor, a phase-separated policy can bound each idle prefill
submission to one ready row, with a separate wider token cap. If decode is
runnable, offer decode alone except at the decode-only aging limit, when one
eligible prefill row uses the ordinary cap. Keep prefill in ready-queue order;
short final rows cannot repeatedly bypass unfinished long rows. Neither policy
preempts an already submitted offer or changes its settlement semantics. A
step limit is not a wall-clock latency guarantee.

A mixed logical batch is not evidence of mixed physical batching. Measure scheduled versus
actually batched rows/tokens, per-phase execution time, host dispatch gaps and fallback
frequency. Compare policy changes independently of lane changes, including workloads
where homogeneous batching wins. Keep the current scheduler as a baseline, not an API
to preserve or a policy to replace without evidence.

#### Decode cost test

Choose between improving native execution and integrating a prepared
executor using the same request path. First replay the [short control](../benchmarks/qwen4-qualification.md#short-endpoint-control)
at width one. A second lane cannot explain a gap observed with no queue.
Keep the numerical oracle, per-position history, placement and score policy
fixed. Separate the first prefill from the nine subsequent decode intervals.

- Time client arrivals, worker steps, host lookup, submission, completion
  wait, host sampling and publication on a monotonic clock. Record each
  token's position. A long wait may simply be the remainder of queued
  device work. Never add that wait to the duration of the same kernels.
- In a separate diagnostic run, bracket device work on the execution stream:
  input copies, recurrent and attention blocks, routed and shared expert
  work, vocabulary projection and score copy. Use non-overlapping intervals
  or report nested spans separately. Read timings after the existing
  completion point, not a synchronization per layer. Check instrumentation
  overhead against an uninstrumented run. Stream spans can include idle
  time; require a timeline or a controlled intervention to attribute gaps.
- Bound the upside before changing an interface. For example, if the head,
  score copy and sampling together occupy a small fraction of the critical
  path, device sampling alone cannot close most of the gap. Conversely,
  a large host interval warrants a replay with prepared inputs before a
  kernel rewrite. Report any unexplained time rather than assigning it to
  the scheduler.

If a few stages dominate, replace one in the native runner and retest
full scores and endpoint latency. If losses span the model, compare the
cost of a model-wide prepared path before porting kernels one by one.
An external HTTP server is a reference, not a drop-in executor. An
in-process candidate must accept the worker's actual histories, preserve
request identity and expose completion, reset and resource limits. Reject
a wrapper that adds another admission queue or silently changes the
precision policy. Compare load peaks, idle residency, recovery and ongoing
integration work as well as speed.

#### Two-lane Qwen4 design test

The [packed runner](../crates/ribn-cuda/src/qwen4/runner.rs) passes the
[bounded two-lane test](../benchmarks/qwen4-qualification.md#two-lane-serving-engine),
not a sustained capacity gate. Keep one synchronous worker and one weight
owner. Size two complete histories, shared workspace for the qualified
aggregate row count, host lookup staging, and logits for **each emitting
sequence** before enabling width two. A single last-row projection for
concatenated prompts loses the first result. Concatenating histories also
leaks attention and recurrent carry across requests.

1. **Grant.** For this fixed, non-cacheable layout, reserve two disjoint
   whole-history grants. Validate the complete offer before mutating either
   history: unique request and grant, correct width, expected position and
   enough output space. The scheduler owns occupancy. The backend binds each
   grant to its own state; plan order is not lane identity. Do not infer a
   device address from page numbers. In this layout only, the
   [recurrent pool](../crates/ribn-core/src/state.rs) requests one
   [contiguous run](../crates/ribn-core/src/memory.rs) of P pages in an
   initially empty 2P arena with no other consumers. Accept exactly
   [0, P) or [P, 2P) and map to slot 0 or 1 respectively. Mixing other
   allocations invalidates that proof. The [host grant test](../crates/ribn-core/tests/hybrid_history.rs)
   exercises this with three-page grants: after A cancels, B moves from
   row 1 to row 0 while keeping slot 1, and C takes slot 0 for a partial
   prefill. Synchronous settlement already retired the fence; waiting for
   another step to release A would strand capacity.
2. **Execute.** Start with two decode rows at unequal positions. Carry
   sequence boundaries through lookup, recurrent updates and attention.
   Share compatible projection and expert work, then scatter emitting rows
   by request ID. Compare with serialized execution; report actual shared
   rows and fallback per stage. Two calls to the existing decoder are a
   correctness control, not the batching deliverable.
3. **Settle.** Suppose A disconnects while A and B execute. Finish the
   submitted work and validate the complete receipt before logical commit.
   Discard A's undeliverable output; B advances exactly once. An uncertain
   device failure faults the owner, not just A. If A is removed before
   submission, B can be the only row even if its grant is the second one.
4. **Recycle.** A new C at position zero must reset all history associated
   with A's grant, including lookup history, without touching B. A missing
   row in a plan does not release a lane: it may be paused. Use completed
   grant reuse as the replacement boundary, not a second backend free list.
   Retained idle storage stays in the prepared capacity budget.

For the [current decoder](../crates/ribn-cuda/src/qwen4/block/decoder.rs),
P is 1,330 logical 64 KiB pages for dense history or 1,350 for indexed
history. A second history adds 87,130,112 or 88,466,432 device bytes,
respectively. A second simultaneous FP32 score row adds 993,280 bytes.
These are payload deltas, not a peak estimate. The physical workspace
still holds at most 32 rows. A two-lane scheduler step can cover 33
tokens because serial mixed execution reuses that workspace. Two independent decode tokens cannot
use the current two-token prefill path: [PLE lookup](../crates/ribn-cuda/src/qwen4/block/prefix.rs)
would advance one suffix twice, and [attention](../crates/ribn-cuda/src/qwen4/block/attention.rs)
would write consecutive positions in one KV history. Use per-lane suffixes,
positions and state views even when a projection consumes a packed matrix.
Mixed steps use the serial fallback; report them separately from paired decode.

Reject the design if grants cannot identify stable independent slots or
if workspace peaks exceed the budget. In that case change the grant
representation or retain width one; do not fall back to uncharged state.
Test row reversal, unequal lengths, non-emitting prefill, cancellation and
replacement against isolated continuations. Compare full scores at the same
prompt splits, then measure peer latency and useful throughput. No prefix
reuse, asynchronous submission or new scheduling policy is required for
this experiment.

### Computational foundation

The [tensor design](tensor-design.md) owns the framework's authoring
model and build-versus-adopt decisions. Its first test is an ordinary
numerical application. The engine adds constraints when it binds tensor
operations or a native block to an admitted execution.

Keep reusable computation independent of request identity, token scheduling,
HTTP and checkpoint naming. Start at the smallest
useful boundary: a region of computation with known inputs, outputs and
resource needs. Keep it local until another real caller needs it. Neither a
public tensor API nor a graph compiler is required to run a native model.

| Decision | Owner |
| --- | --- |
| Which rows advance, what history means, which results are needed, whether prior state must survive | Ribn workload and model |
| Logical shapes, decoded meaning of packed values, permitted arithmetic and state transitions | Mathematical definition of the region |
| Compatible kernels, physical layouts, conversions, workspace and submission order | Backend preparation |
| Permission to bind or overwrite storage, completion and retirement | Existing [execution owner](resource-protocol.md), including external implementations |

A program describes reusable execution; an instance binds resident weights
and execution resources. Each invocation binds actual rows, state and output
destinations. These are lifetimes, not a requirement for three new Rust types.
Before accepting work, account for resident representations, temporary
repacking peaks, per-flight scratch, state and retained outputs. Reject an
unsupported binding or return a smaller feasible range before submission;
never silently expand packed weights or grow an admitted workspace.

**Two examples that constrain the design:**

- [Qwen4 decoder](../crates/ribn-cuda/src/qwen4/block/decoder.rs) runs the
  head even when the [runner](../crates/ribn-cuda/src/qwen4/runner.rs)
  skips copying scores. A state-only prefill plan could omit the head, but
  must preserve recurrent and attention updates. An emitting plan needs
  the requested rows. Neither plan implies that the head explains decode
  latency. In-place state updates require permission to consume the old
  state; an input/output pair alone does not promise rollback.
- [Routed projection](#authoring-a-routed-projection) needs different
  arithmetic for the same shape. A backend can specialize the entire
  operation without exposing its scratch buffers to the model author.

For new NVIDIA kernels consider CUDA Rust first, under the existing
[migration gates](cuda-rust-migration.md). Keep qualified vendor and native
alternatives. Share mathematical contracts where they hold, not a physical
instruction set: Metal and CPU can choose different encodings and schedules.
A prepared external executor may replace a whole region or program without
wrapping each operation in a Ribn tensor. See the [source comparison](competitive-design.md)
and [extraction criteria](roadmap.md#when-to-extract-a-library).

#### Authoring a routed projection

**Decision:** keep the native implementation. For a model-specific
integration trial, try a prepared operation over borrowed tensor views. The model
author selects the arithmetic and supplies ranked routes. The backend owns
the physical schedule. Do not require a tensor graph or expose a device
buffer for every intermediate. This is a design to test, not a shipped API.

Consider just the routed branch, after routing and before shared-expert
injection. Its inputs are BF16 hidden rows of width 2,048 and eight
(expert ID, FP32 weight) pairs per row. It returns one BF16 row of the
same width per input. The [reference](../crates/ribn-models/src/arch/qwen4/experts.rs)
defines two operations even when the input shapes coincide:

| Operation | After Q8 input and packed gate/up projection | Weighted reduction |
| --- | --- | --- |
| Decode | Feed the 512 BF16 SwiGLU channels directly to Q4_K down | Accumulate even and odd ranks separately, then combine |
| Prefill | Requantize those channels to Q8 before Q4_K down | Accumulate in router rank order |

A one-row prefill invocation and one decode row have identical dimensions.
A cache keyed by shapes and dtypes alone would reuse the wrong program.
Bind the numerical operation before specializing for row count. This is
a property of the projection interface, not a change to how the serving
runner classifies a one-token request.

Here is the same block at three possible authoring boundaries (pseudocode):

```text
eager:    a = swiglu(gate_up(bank, ids, q8(x, mode), mode))
          y = rank_sum(down(bank, ids, down_input(a, mode)), weights, mode)

graph:    a = g.gated_projection(bank, ids, g.quantize(x, mode), mode)
          g.emit(g.ranked_down(bank, routes, a, mode), destination)

prepared: op = prepare(routed_swiglu(mode, bank_spec), resident_bank, max_rows)
          op.project(input_rows, ranked_routes, destination)
```

- **Eager:** useful for inspecting the reference. The author or tensor
  allocator must keep activation and projection results alive through
  their last device reads. Materializing each result in fresh storage
  loses the native memory bound unless the allocator can prove reuse.
- **Graph:** the strongest alternative if several blocks share lowerings.
  Nodes must preserve the rounding points and rank order. The planner
  must see the last read of each view, including reads outside the graph.
  An opaque native node preserves correctness but leaves the backend port
  intact. A graph earns its cost if it removes that work across blocks.
- **Prepared:** resolve packed formats, supported arithmetic, capacity and
  scratch before submission. Bind one validated route view pairing IDs
  and weights with the input row count. Reject incompatible spans, aliases
  or devices before enqueue. Keep completion with the execution owner.
  Separate prepared operations can use one workspace when ordered; they
  need not duplicate weights or reserve simultaneous scratch.

**Lifetime counterexample.** The [native CUDA path](../crates/ribn-cuda/src/qwen4/routed.rs)
reserves 49,664 bytes per row: 4,608 Q8 scratch, 8,192 activation,
32,768 expert slots and 4,096 output. Gate/up finishes reading the input
codes before prefill overwrites them with activation codes on the same
stream. The [shared expert](../crates/ribn-cuda/src/qwen4/routed/moe.rs)
later reuses scratch but must quantize again. Reusing a value merely because
its storage and shape match would change the arithmetic.

Today the output view borrows the mutable executor. That works for an
immediate consumer. If a caller needs A while submitting B, returning a
second handle to the same internal output does not preserve A. Require
distinct, budgeted destinations or keep the borrow and reject reuse.
A graph that marks A dead at its last internal read is wrong even when
the host has finished enqueueing. A destination remains live through
the last device consumer. Moving output outside scratch changes who pays
the 4,096 bytes, not the total storage required for one live result.

**Build or adopt.** [Luminal](competitive-design.md#luminal-is-the-strongest-alternative-to-owning-a-planner)
can bind external CUDA storage and a stream. Try it as a region executor
if it can replace the schedule, accounting for the arena and any repack.
Wrapping the existing kernel sequence alone adds a second lifetime
contract without eliminating a port. Keep the native path in that case.

**Second backend check.** [Gemma's gated FFN](../crates/ribn-models/src/layers/ffn.rs)
already describes projections and activation once, including an explicit
scratch option. [CUDA](../crates/ribn-cuda/src/ops.rs) and
[Metal](../crates/ribn-metal/src/runner.rs) supply device operations;
Metal records dispatches for later submission. Reuse logical view checks,
activation choice and output ownership. Leave packing, shader bindings
and synchronization to each backend. Dense GeGLU does not need route
metadata or Qwen's reduction modes. This comparison establishes no Metal
support for packed Qwen4.

### Backend-native optimized execution

Prioritize scalable prefill GEMM, tiled attention, packed/ragged work and persistent
metadata/workspace before micro-optimization. Evaluate qualified vendor/external kernels
alongside custom kernels; compare end-to-end costs, including format conversion,
repacking, workspace, startup and native Rust integration. A Python wrapper's existence
is not proof of a usable native dependency. GGUF-specific encodings need their own gates.

Resolve static compatibility at preparation where practical. Choose shape/device-specific
lanes without a universal tensor IR, operator registry, plugin ABI or compiler project.
Graph capture and fusion are backend-owned variants: stable storage, capture/replay
lifetimes and numerical scope are part of qualification. Tune in the actual eager or
captured execution mode; isolated kernel winners may lose in a dependent serving loop.

For non-AR batching, separate execution selection from result ordering. Bound owned input
bytes before acceptance, permit bounded bypass/bucketing of temporarily infeasible heads
with aging, and attach real readiness to every temporary wait. Model-local closure and
retryable cleanup must not close sibling pool authorities. The current BERT FIFO/count-only
runtime does not yet meet these application-access and healthy-peer-progress targets.

Speculation is a later bounded draft/verify/commit operation, not a flag on ordinary
decode. It needs target sampling semantics, rollback for every continuation component,
charged draft/verification storage and accepted-prefix-only delivery/usage. Permit zero
drafting; optimize committed tokens per complete round and SLO goodput, not acceptance
rate alone. Deterministic token replay and distribution-preserving sampling are distinct
contracts. No drafter or algorithm is selected by this design.

Learned target-conditioned drafters and workload-specific fine-tuning are candidate
experiments, not the default. Preserve exact generated token IDs (rather than
decoded/re-tokenized text), tokenizer/template identity and the target snapshot
in *authorized* training/evaluation traces. Compare full-round latency and net SLO
goodput on real workload cohorts with draft weights, intermediate buffers,
tentative state and verification charged. Draft quantization may reduce cost,
but correct target verification and full-state settlement remain mandatory.

## Continuation resources and prefix reuse

Dynamic storage, pressure progress and prefix-cache policy are separate deliveries.
Full-reachable reservation remains the current qualified Qwen fallback, not the destination.

- Initial Qwen paging uses bounded resident K/V arenas, matching the qualified common-base
  addressing primitive. Charge backing while resident; separately grant reusable slots.
  Reserve recurrence, workspace, staging and retirement overlap as well as KV occupancy.
  Do not grow arenas online until allocation/retirement and transient peaks qualify.
- Negotiate growth for the whole accepted range before launch. Abandonment releases only
  new unsubmitted ownership; partial enqueue retains old state and new growth until safe
  settlement. Declarations describe shape/bounds, never reservations.
- Use completion-safe recomputation as the initial live-pressure mechanism, with survivor
  growth ahead of victim readmission. Prove a survivor can finish within the granted
  continuation/workspace envelope. Waiting alone cannot break all-active-growth deadlock.
  Protection requires output readiness: completion-safely preempt/reselect a survivor
  whose consumer stalls, rather than letting it strand healthy victims. Retain one
  bounded replay history; do not duplicate output, usage or sampling.
- Prefix reuse initially uses snapshot-scoped immutable content blocks and sparse exact
  recurrent checkpoints. The index identifies content; live allocation owners establish
  residency. Full attention needs retained prefix coverage, sliding attention its required
  window, and recurrence its matching state. Reuse advances only to a boundary valid for
  every model-required component; physical page sizes need not be universal.
- Restore recurrence into private writable state. Stop before the final prompt sampling
  token and execute the suffix for logits; cached output/logit state is deferred.
- Cache admission has a byte budget and a measured benefit requirement. Initially retain
  selected completed boundaries, not periodic snapshots everywhere. Compare no reuse,
  simple bounded retention and overlap-aware placement. Cache eviction reclaims safe
  occupancy; it does not refund resident arena bytes or preempt a live sequence.

Treat transient device-memory waste, state encoding and host cache tiers as
separate candidate optimizations. Measure intermediate/copy/repacking peaks and
physical backing, not just nominal bytes per cached token. Lossy KV or recurrent
state quantization needs independent full-model numerical and task-quality gates,
with its numerical policy represented in cache compatibility. Host restoration
must beat recomputation or improve overload tails after transfer, memory and
retirement costs. Neither a CPU tier nor compressed state is a prerequisite
for the first qualified serving path.

The pinned hybrid's 149.6 MiB recurrent state per sequence versus 16.8 MiB KV at
257-token reach makes dense checkpoints unattractive. It does not prove that hybrid
reuse improves short-request concurrency. Measure checkpoint/copy peaks, retained
capacity, computed tokens, replay cost and net goodput on branching and continuation
traffic. A cache may decline a hit or retain nothing.

Approximate recurrent reconstruction, such as recent suffix-replay research, is not exact
prefix reuse. Keep it outside the initial production path. Any later experiment requires
an explicit numerical/quality policy, independent task-level acceptance, separate cache
identity and opt-in selection; existing numerical error grants no additional error budget.

## Model support and loading

For a supported architecture and backend, a compatible new checkpoint should load
without Rust changes. A new architecture or custom model should normally add model
semantics, processor/parameter mappings, backend bindings, registration and qualification,
not edit scheduling, cancellation or frontend lifecycle. A new execution regime or
unsupported device operation may require a shared-contract change; do not promise an
arbitrary-model plugin interface or hide missing support behind a registry entry.

Model families own configuration, parameter interpretation, processors, special tokens,
operations, continuation semantics and backend execution. Registration is central selection,
not family branches throughout lifecycle/routing. Prove this boundary with a real dense
second decoder, then a real VLM/processor; do not wait for all continuation optimizations.
`ribn-foundation` owns weight tensor metadata and the bounded F32 stream shared by
GGUF and NVIDIA. Gemma 4 uses the same metadata for native BF16 weights and, like
GGUF, has no direct dependency on `engine-core`; Gemma CUDA still reaches it
through `engine-nvidia`. The remaining `engine-core` contracts serve the
Qwen/NVIDIA seam: prepared batches, continuation state and device weight bindings.
They are not a universal model layer or a replacement for the removed
plan/description/capability layer.
Replace hard-coded geometry and obsolete bridge contracts with their actual model/backend
owners during those integrations, without creating another catch-all crate.

**Test native versus externally prepared model execution alongside the
model-wide backend work**, using the pinned Gemma decoder before hand-porting
many more architectures. An external tool may compile/export offline, but
the prepared program must be executable by the Rust-owned backend without
a Python request scheduler, unaccounted device allocations, independently
mutable continuation state or bypassed cancellation and retirement.
Pin compiler/exporter revisions, transitive native runtime ABIs, kernels,
model/processor, executable snapshot, dynamic-shape limits, numerical policy,
state layout and completion dependencies. Qualify persistent-state mutation and
alias ordering under replay; a matching package format is not a correctness proof.
Unsupported serving shapes must reject or take a qualified fallback,
not silently compile in a request's fast path.

Compare common-history and task-quality acceptance, mixed-request goodput,
latency, physical peaks, cold compile/load cost, re-specialization,
integration time and ongoing maintenance. Python eager/compiled forwards
are useful references, not proof of a production Rust handoff. Select
external preparation where the complete serving and model-support
economics win; retain native specializations where they win. Neither
path requires a universal compiler, tensor IR or plugin ABI. A CUDA
export does not prove Metal or CPU portability.

GGUF and SafeTensors expose artifact data. HF package resolution owns source/revision/files,
not model semantics. Target byte-aware streaming materialization with bounded concurrent
reads/conversion/upload staging; a shard-count LRU does not bound clones or transient peak
bytes. Loading and device preparation need failure owners before advertising memory bounds.
Tokenizer/processor metadata is part of the executable configuration, not frontend guesswork.

Raw media and fetching/preprocessing stay above token scheduling. Actual models determine
staged versus coupled execution; prompt-positioned VLM features may need just-in-time
encoder/AR preparation. Network types do not expose backend tensors. Outputs carry their
own representation and bounds. An optional external reference path can aid bring-up and
numerical comparison, but Python is not a mandatory production runtime.

## Composition, hardware and later training

[Composition counterexamples](pipeline-composition.md) do not establish a universal stage
graph. Concrete pipelines must prove device dependencies and shared-pool downstream
workspace progress before claiming composition support.

**Hardware order.** Build for NVIDIA first, including Rust authoring,
profiling and native integration. Prefer [CUDA Rust](cuda-rust-migration.md)
for new custom kernels when viable. Keep qualified libraries and native
kernels where they win. Apple is the second product target for development
and local use. CPU supports independent references and standalone numerical
programs. A second real backend must demonstrate any portability claim.

**Portability test.** A backend may accept a compiled region and opaque
buffers rather than individual launches. Can it bind inputs, declare state
placement and workspace, order dependent work and signal completion without
exposing a pointer, stream or host-visible intermediate to model code?
For example, decoding must keep history available for the next step, but
the caller need not know whether it occupies a contiguous device buffer.
Reject a plan that cannot honor the required arithmetic or storage bounds.

- For a future TPU investigation, distinguish [StableHLO](https://openxla.org/stablehlo)
  (operations a compiler can consume) from [PJRT](https://openxla.org/xla/pjrt/cpp_api_overview)
  (devices, memory spaces, buffers and executable runtime). Test a complete
  region with persistent state before proposing per-operation dispatch.
  Neither interface alone guarantees model coverage or bounded execution.
- OpenAI's [Jalapeño description](https://openai.com/index/jalapeno-first-results/)
  emphasizes local tensors, explicit communication, predictable synchronization
  and placement of KV state. Use that as a counterexample to assuming all
  state is equally accessible. It does not establish an external programming
  interface, PJRT compatibility or hardware access for Ribn.

These are design checks, not backend commitments. New targets such as AMD
need an accessible toolchain, a workload and device qualification before
they drive implementation. External systems allocate fleet resources;
Ribn executes within its grant. Collectives, sharding, expert/pipeline/context parallelism and disaggregated transfer
require implementations and qualification, not topology metadata. Local use needs no
synthetic distributed layers. Host cache tiers and remote transfer follow measured demand,
not the assumption that every cache should be hierarchical.

An accepted request pins one coherent executable snapshot: weights/adapters, processor
and numerical policy. Start drain-and-replace; overlapping versions need explicit extra
capacity and derived-state compatibility. Exact snapshot identity is the initial cache
policy, not a numeric label pretending to own storage.

### Multi-replica inference placement (conditional)

Model-aware request placement is a deployment concern distinct from fleet/GPU
allocation and a single replica's AR scheduler. When real multi-replica workload
justifies it, an optional inference router can balance **valid reusable-prefix
coverage** against projected uncached prefill, decode/queue work, cache pressure
and replica health. Keep useful affinity for sequential turns, spread highly
concurrent branches or hot sessions when queueing overwhelms reuse, and prefer
new sessions on newly started replicas rather than needlessly relocating warm
sessions. Compare random, load-only, fixed-affinity and combined routing instead
of assuming a fixed scoring formula wins.

If phase-specific pools later earn their cost, keep cache validity independent of a
worker's temporary prefill/decode role. Compare colocated execution and phase splits
with independently tuned batch/pool sizes on matched workloads and a stated resource
budget. Include transfer, switching, stranded capacity and recomputation costs; neither
P/D nor an additional attention/FFN boundary is an unconditional architectural goal.

Affinity depends on cache topology: locally resident reuse may avoid prefill, while a
shared accessible cache can reduce that advantage. Include retrieval/transfer cost and
queue imbalance rather than assuming every cache hit requires a particular replica.

Client session/parent identifiers are advisory locality hints, not proof of equal
content or authorization. Reuse requires exact compatible tokenized prefix,
processor/model/adapter/numerical snapshot, all required hybrid components and
tenant/trust namespace. Replica cache reports are bounded and eventually stale;
verify residency before use, expire state on eviction/restart/replacement and
fall back to safe recomputation on a miss. Do not retain raw prompts just to route.

Replicas remain authorities for admission, continuation, cache validity,
cancellation and retirement. An optional deployment router owns its placement,
retries and bounded queues; external infrastructure, possibly Archon, owns
provisioning and resource leases. No distributed coordinator, global event bus
or IPC is mandatory for the single-model local fast path. Cross-replica cache
transfer and placement protocols need independent workloads and qualification.

Training is a later execution system. Share artifact/device/storage/completion/collective
mechanisms where real implementations align. Gradients, autograd, activations, optimizer
scheduling and recovery remain outside inference policy. Trainer-to-rollout publication
and Python tensor/result interchange precede a real forward/backward/update experiment;
that experiment decides which inference primitives also serve training.

## Qualification and current evidence

Measure throughput within explicit latency objectives, TTFT/ITL/E2E distributions, fairness,
overload/cancellation, host cost, loading and physical peaks. Count cached versus freshly
computed input separately. Add multi-turn branching/tool-delay traces and job latency /
completed jobs per device where appropriate; the client owns agent orchestration. Structural
synthetic replay is insufficient for speculative acceptance, MoE routing or quality claims.
Use content-real cases for those risks and common input histories for numerical comparisons.
For agentic workloads distinguish per-request latency from closed-loop session
progress, actual compute from cache hits, and individual interactivity from
aggregate throughput. Compare deep growing-context coding and shared-prompt
workflow traces with tool delays, branches, modified prefixes and bursty arrivals.
Prerecorded future-turn replay measures serving, not autonomous task success.
Use real content and independent outcome checks when evaluating model quality;
do not extrapolate a vendor's 100k-token profile to an unqualified device/context.

Ordinary numerical correctness does not promise batch-invariant results or repeatable
stochastic sampling. A future optional reproducibility policy needs separate qualification
across batch shapes, sequence order and supported execution variants, with stable per-sequence
sampling identity and a measured performance cost. It is not the compulsory fast path.

Arithmetic-preserving changes require exact checks; reordered algorithms need independently
justified metrics/tolerances. Current long-prompt reference disagreement is a fidelity item,
not permission to widen optimized-variant gates. Follow [model qualification](../.agents/skills/model-integration/SKILL.md).
Expand to encoder-decoder speech, iterative/non-AR text/media, structured outputs, logprobs,
adapters, realtime sessions and wider hardware through concrete operation contracts, not a
universal execution API. The [roadmap](roadmap.md) defines the next delivery gates.

### Research basis

- [vLLM V1 architecture](https://docs.vllm.ai/en/latest/design/arch_overview/): separates logical scheduling from model runner execution.
- [TensorRT-LLM overlap](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/overlap-scheduler.md): device work-ahead needs explicit state and lifetime dependencies.
- [HiState (2026-10-30)](https://arxiv.org/abs/2610.41508): checkpoint storage versus per-reuse restoration; evaluate on real hybrid traffic later.
- [Evolving Infra, 2026-11-09 v1](https://arxiv.org/abs/2611.12304v1): agent context liveness and changing workload composition can defeat recency-only eviction and static phase splits. Its experiments use up to 256 GB300 GPUs; they motivate trace cases, not transferable Ribn gains or an immediate distributed cache.
- [Should You Split Decode?, 2026-11-05 v1](https://arxiv.org/abs/2611.08299v1): a calibrated modeling study, not a newly qualified engine, finds no robust general SLO-goodput-per-kW advantage for attention/FFN disaggregation under its assumptions. Keep boundaries and placement conditional on workload and provisioning costs.
- [SGLang replay/load fix, merged 2026-10-17](https://github.com/sgl-project/sglang/commit/ae28306a74fc9ba56daab9ccb06dcf45659f58af) and [shared-read fence, merged 2026-10-20](https://github.com/sgl-project/sglang/commit/bf145750a65245802dd21f3b850a604635181532): graph replay can bypass eager load waits; early metadata reuse needs a proven last reader, not an assumed layer boundary. These are source counterexamples, not Ribn qualification.
- [TensorRT-LLM retained-snapshot sizing, merged 2026-10-27](https://github.com/NVIDIA/TensorRT-LLM/commit/ab95e84be21fb8e8ded7cd5879cc543b937737cb): live sequence capacity alone can omit retained recurrent checkpoints. Account for physical copies and restore transients when sizing hybrid storage.
- [vLLM encoder disaggregation, 2026-11-11](https://vllm-project.github.io/2026/11/11/encoder-disaggregation-epd.html): metadata-only handoff binds embedding layout without repeating media preprocessing, and encoder completion is independent of token sampling. This informs a local VLM handoff first; release and development-head support differ.

DeepInfer, vLLM, SGLang and NVIDIA engines are complementary first-class design resources.
Choose source paths by the mechanism being investigated, not by matching the project's
entire deployment scope. Their designs justify experiments, not Ribn performance or
universal support. Repository ownership and reported rankings are not qualification.
Development-head features may differ from releases; pin deployed versions for comparisons.
Refresh this evidence when implementing the corresponding slice or when upstream contracts change.

- [vLLM MRV2 at `3e8e136`](https://github.com/vllm-project/vllm/blob/3e8e1364ff41330fb667b2d76d6645176d61fdd0/docs/design/model_runner_v2.md): persistent rows separate from step ordering, owned async staging and explicit graph lifecycle. The document explicitly remains incomplete and not rigorously qualified.
- [vLLM hybrid manager at the same revision](https://github.com/vllm-project/vllm/blob/3e8e1364ff41330fb667b2d76d6645176d61fdd0/vllm/v1/core/kv_cache_manager.py): group-valid cache hits, last-token replay, growth/lookahead reservations and progress headroom. One byte authority does not require one page geometry.
- [SGLang unified cache at `46a97e5`](https://github.com/sgl-project/sglang/blob/46a97e55400d871ba05537f21ed603321801da2d/python/sglang/srt/mem_cache/unified_radix_cache.py): full/sliding/recurrent component validity and transfer owners. Its component framework is not a Ribn requirement.
- [TensorRT-LLM overlap at `55279c1`](https://github.com/NVIDIA/TensorRT-LLM/blob/55279c109fe6115979dbf3f99102b513711f99f8/docs/source/features/overlap-scheduler.md) and [agentic trace study](https://github.com/NVIDIA/TensorRT-LLM/blob/55279c109fe6115979dbf3f99102b513711f99f8/docs/source/blogs/tech_blog/blog27_Evaluating_Agentic_Serving_with_Trace_Replay_and_Job_Level_Metrics.md): bounded work ahead of CPU result processing and job-level measurement. Reported GPU/workload results do not transfer to Ribn.
- [FlashInfer v0.7, 2026-09-22](https://flashinfer.ai/2026/09/22/flashinfer-v07.html): native kernel evaluation and execution-mode-aware tuning; neither Rust integration nor GGUF encoding compatibility is established.
- [Sarathi-Serve, v3](https://arxiv.org/abs/2403.02310v3): chunked prefill and decode batching under latency constraints, not evidence that one policy wins every workload.
- [Marconi, MLSys 2025](https://arxiv.org/abs/2411.19379v3) and [sparse exact checkpoints, v1](https://arxiv.org/abs/2605.05219v1): reuse-value/memory economics and overlap-aware placement. The latter's layer-group prototype is not full-serving qualification.
- [SuffixReplay, 2026-09-27 v1](https://arxiv.org/abs/2609.33477v1): approximate state reconstruction with reported quality retention below 100%; an experimental numerical policy, not transparent exact caching.
- [Modal, 2026-09-23](https://modal.com/blog/trillion-tokens-trillion-parameters): long-prefix coding-agent traffic; reducing temporary HBM, draft and KV quantization, host overflow caching, speculation and load-aware placement. Its Kimi/Blackwell results are workload-specific evidence, not default policies or transferable Ribn speedups.
- [NVIDIA Dynamo KV-aware router, v1.5.1](https://docs.dynamo.nvidia.com/dynamo/v1.5.1/knowledge-base/concepts/system-architecture/kv-aware-routing) and [session-aware inference, 2026-10-08](https://pytorch.org/blog/session-aware-agentic-inference-with-nvidia-dynamo/): cache overlap plus projected load; agent IDs inform locality, but do not establish resident state. A shared event bus is not automatically required.
- [MLPerf Agentic Inference, 2026-07-08](https://mlcommons.org/2026/07/agentic-inference-for-mlperf-inference/): closed-loop multi-turn pacing, coding and shared-prompt cohorts, interactivity/throughput frontiers and accuracy gates. Pin actual reference rules and version before comparison.
- [vLLM prefix-caching design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md): prefix hashes include model-dependent extras and tenant salts; this evolving design informs identity/isolation, not a substitute for Ribn's hybrid continuation proof.

#### DeepInfer and Recipe (reviewed 2026-10-20)

DeepInfer at [`774ce244`](https://github.com/deepseek-ai/DeepInfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01)
is a specialized, offline DeepSeek-V4.1-Flash release, not its complete production serving
system or a matched cross-engine performance result. The investigation below traced selected
implementation paths and descriptions; it was not an exhaustive audit or a reproduction of
performance/economics. Its release scope limits transfer of particular results, not its
value as an engine-design reference. The findings inform existing slices:

- [Worker](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/worker/worker.py) and [sequence remapping](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/zos.cpp): device-resident sampled tokens, stable sequence mapping, position correction and explicit events permit dependent work ahead of host result processing. This informs the later dependent-overlap contract, not just the first independent-sequence increment; “zero overhead” is not synchronization-free execution.
- [CPU verification policy](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/mtp_varlen.hpp) and [GPU confidence allocator](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py): choose a bounded verification budget on the CPU, then rank cumulative acceptance estimates using newer GPU-resident confidence within that budget. Reported workload-derived throughput estimates include a low-concurrency loss; they are not Ribn gains or an online-serving comparison.
- [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/doc/inference_deployment_qa.md): fitted prefill-time quotas and shared 3FS block KV plus host SWA storage describe production, not the released scheduler/cache service. The [released scheduler](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/scheduler.hpp) uses token/context limits. Approximate bounded SWA replay is not exact restoration; the Q&A's 128-token replay and the README's 140-token decoder compact setting describe different boundaries. Cache topology informs routing economics, not a mandatory storage hierarchy.
- [Reproducibility scope](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/README.md): deterministic sampling requires NVIDIA, batch-invariant execution, fixed sequence seeds and variable-length verification disabled. Reproducibility and sampling correctness remain distinct qualification policies.
- DeepSeek Recipe at [`935817c`](https://github.com/deepseek-ai/deepseek-recipe/tree/935817c66f5d6e64838f419692545f06787e485f): [encoding](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/tokenizer.rs) distinguishes structural token IDs from ordinary text; the [incremental parser](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe/src/stream/output_parser.rs) retains parser state and emits argument fragments. Token provenance matters: text-only parsing cannot distinguish a literal marker from a structural token. This informs future model-owned protocol/tool parsing, not a replacement for Ribn's processor boundary or a defense against semantic prompt injection.

#### NVIDIA Flare (reviewed 2026-10-21)

Flare at [`5f37bd1`](https://github.com/NVIDIA/flare-local-inference/tree/5f37bd14062334f7687d168d58ea00567b9aa7fe)
is a research prototype with Python preparation and Rust serving. This review checked
selected source paths and design contracts, not a build, GPU qualification or benchmark.
Its local-serving mission is not Ribn's product boundary.

**2026-11-11 update:** the repository is now
[NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference/tree/cbf21a12d118217b8ad4e6bfa565562a90addeec).
The earlier pinned mechanisms below remain useful, but subsequent source changes expose
additional external-preparation gates; this update is not a build or device qualification.

- [Persistent-copy ordering fix, November 5](https://github.com/NVIDIA/hyperflare-inference/commit/fa0eadaded4fbc18fbf58b4e505e752651043252):
  complete copies into persistent storage could be deferred past opaque consumers,
  producing wrong speculative outputs. Exported packages needed regeneration despite
  an unchanged format. Test state transitions and alias/mutation ordering, not only
  loadability or greedy output with speculation disabled.
- [Export lifetime separation, November 10](https://github.com/NVIDIA/hyperflare-inference/commit/b455be5e5f36e7dfde207e316bbd77e7164a024f):
  recorded metadata can outlive capture templates/executables while retaining pools and
  kernel owners. Treat compiler/capture machinery and replay backing as separate lifetimes;
  retain every replay dependency through terminal completion and failed drain.
- [Native dependency ABI repair, November 10](https://github.com/NVIDIA/hyperflare-inference/commit/e774a468cee4ade64393ba9d856788aaef974ed7):
  preparation emitted a proxy ABI newer than the runtime supported. Validate transitive
  native ABI compatibility before loading; format/schema checks alone are insufficient.
  This does not justify adding distributed transport to Ribn.

No SM89 program or full Gemma handoff was qualified in this review. These findings
strengthen the existing native-versus-external comparison, not a decision to adopt its
runtime, allocator, hardware scope or serving policy.

- **Preparation boundary:** [forward compilation](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/ignition/preparation/compilation.py#L280-L327) reuses PyTorch while exposing storage mutations and preserving selected ATen rounding boundaries. [Native execution](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/execution/transport.rs#L504-L655) submits captured graphs without a Python request loop. This motivates comparing model-integration and launch costs at Ribn's existing model/backend seam; compilation does not remove numerical qualification.
- **Scratch lifecycle:** [tuning](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/ignition/preparation/tuning.py#L170-L233) reserves the legal candidate envelope, then [trims, refreshes bindings and freezes](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/ignition/preparation/tuning.py#L317-L335) selected storage. Borrowed benchmark state is restored and synchronized before capture; failed restoration retains owners. Serial plans reuse scratch; simultaneous branches require disjoint regions. The principle transfers without adopting its allocator or package format.
- **Complete checkpoints:** the [endpoint contract](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/docs/core-design.md#a-checkpoint-represents-one-exact-consumed-prefix) includes recurrent/convolution state, private partial pages, position metadata and final hidden state, not only KV. Consumed history, sampled pending tokens and visible output are distinct. [Cache retirement](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/cache.rs#L430-L555) follows readiness and last-use fences, not just reference counts. Saving final hidden state is an alternative to last-token replay, not a change to Ribn's initial reuse policy.
- **Bounded overlap:** two pinned transport frames retain pending ownership before enqueue. The [executor](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/execution/transport.rs#L504-L840) poisons on partial failure and retains resources if compute/copy draining fails. This supports the completion-ownership contract; neither two slots nor its failed-drain leak is a required Ribn policy or recovery proof.
- **Useful service versus physical work:** [service accounting](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/scheduler/service.rs#L322-L376) prices tokens and reported output deliveries separately; an eight-token speculative burst is one delivery. [Cost learning](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/scheduler/cost.rs#L224-L251) separates device/readiness/handoff timing, while service uses experienced duration. These are implemented policies, not measured Ribn gains, client-receipt proof or latency guarantees. Fixed-shape cohort selection assumptions and exploration weights need workload evidence rather than transcription.
- **Transfer limits:** the [preparation gate](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/ignition/planning.py#L31-L32) lists SM103/120/121, not the RTX 4090's SM89. Packages reconstruct CUDA-specific execution and [recorded virtual-address reservations](https://github.com/NVIDIA/flare-local-inference/blob/5f37bd14062334f7687d168d58ea00567b9aa7fe/helios/src/runtime_package/mod.rs#L228-L247). Do not treat this as an unmodified 4090 baseline or a portable model IR. Study the mechanism before deciding whether importing executable packages earns its compatibility, trust and maintenance cost.
