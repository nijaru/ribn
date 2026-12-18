# Engineering roadmap

[Target design](inference-engine-design.md) owns product direction and architecture;
[resource protocol](resource-protocol.md) owns execution/resource ownership;
[architecture](architecture.md) maps current code. This document owns delivery order,
open implementation choices and acceptance gates. All v0 interfaces may change.

## Current execution order

Use the [decision milestones](#decision-milestones) for the active engineering
question. The sequence below describes what each answer unlocks, not parallel
assignments. The [historical record](#prior-delivery-and-qualification-record)
is not a backlog.

### Focused sprints

Keep the current engine usable while developing the [three user paths](inference-engine-design.md#three-ways-to-use-ribn).
Each sprint ends in a working example or a decision that changes the next
one. The order below supersedes the engine-only sprint sequence.

| Sprint | Deliverable | Exit or change of direction |
| --- | --- | --- |
| 1. Framework design (reviewed) | [Authoring and ownership decisions](tensor-design.md), alternatives and failure cases. | Test value semantics and direct evaluation first. No backend or dependency selected yet. |
| 2. CPU tensor program (verified) | [Standalone Rust example](../examples/tensor-cpu/README.md) independent of model loading and serving. | Use ndarray directly on CPU; keep Candle test-only. No new tensor wrapper. |
| 3. NVIDIA tensor execution (fixed fixtures verified) | Shared scoring composition over ndarray and CUDA. | Keep explicit device bindings private. No general portability or performance claim. |
| 4. Embedding and local CLI (packed Qwen4 verified) | One engine for Rust, local CLI and HTTP. | Verified interruption, reuse, input rejection and downstream dependencies. Compare only fields exposed by each adapter. |
| 5. Model authoring (CPU and synthetic CUDA verified) | Compose a dense gated residual and verify routed expert semantics. | Compare the shared layer with a native region. Repair or reject incorrect routed paths before reuse. Keep model-specific precision rules local. |
| 6. Competitive qualification | Replay matched mixed arrivals through Rust and HTTP on NVIDIA. | Attribute stalls before changing policy. Take one identified bottleneck through an end-to-end comparison against the [competitive matrix](#first-competitive-acceptance-matrix). Report regressions and rejected changes. |
| 7. Apple development and local inference | Run the numerical example on Metal, then one supported local generation path. | Check the same application code, numerical policy, cancellation, memory use and installation on an actual Mac. State precisely which models and operations work. |

The CPU example isolates authoring decisions cheaply. NVIDIA then tests
whether those decisions survive real device execution. Give users access
to the working engine before requiring a new model implementation. Keep
Gemma as an independent control. Maintain existing Metal coverage throughout;
expand Apple support after the NVIDIA path, not after every CUDA optimization.
Other hardware and distributed execution remain conditional on the existing
single-node gates and a concrete user, toolchain and qualification host.

**What ships with each result.** For a new capability, give someone outside
the project a short path from a clean checkout to a useful output, including
prerequisites, expected behavior and one actionable failure. For a performance
claim, publish the workload, baseline, command, correctness check, result and
limits alongside the [benchmark evidence](../benchmarks/README.md). Explain
what changed for the caller, not just the kernel. Prefer a reproducible
negative result to an unqualified speedup. Use installation failures, real
integrations and recurring user requests to revise priorities.

**Working rule:** one active outcome. Before starting, name the affected
caller, the relevant [upstream mechanism](competitive-design.md), what is
out of scope and the evidence that would stop or reverse the change. A
design sprint ends in a decision and counterexample; implementation ends in
a working path and regression coverage; qualification ends in scoped evidence
including failures and unrun gates. Do not substitute one for another.
At handoff, update the active decision below with the blocker or next action
and link the evidence. Parallel work must serve that same outcome.

### When to extract a library

The [standalone example](../examples/tensor-cpu/README.md) is a caller,
not a shipped Ribn tensor library. Judge framework work by what that caller
can do more easily or efficiently than with existing libraries.

1. **Use an existing library first** for the [numerical caller](tensor-design.md#start-with-a-program-not-an-operator-inventory).
   Do not add a wrapper just to change method names.
2. **Own a component** when an adapter cannot meet a concrete requirement.
   Share it when a second caller removes duplicated work. Computation must
   not import the scheduler, model registry or HTTP layer. If only the math
   agrees, share the specification and keep separate kernels.
3. **Publish independently** only with a useful standalone program,
   supportable API and a demonstrated advantage over integration. Neither
   a new repository nor a stable public API is needed to test this.

### Decision milestones

**CPU authoring result (Sprint 2).** The [standalone example](../examples/tensor-cpu/README.md)
uses ndarray for CPU computation. Candle remains an independent test
implementation alongside the scalar reference. Both pass the retained
output and shape checks. Neither is selected as the device runtime.

**NVIDIA authoring result (Sprint 3).** The [same Rust expression](../examples/tensor-cpu/src/compose.rs)
passed on ndarray and [RTX 4090](../examples/tensor-cpu/README.md#native-cuda-control).
Shape checks and operation order are shared. The device caller still binds
destinations and physical layouts. Keep that interface private until a
second workload tests whether the extra machinery pays for itself.

**Embedding result (Sprint 4).** [Packed Qwen4](../benchmarks/qwen4-qualification.md#embedded-and-local-generation)
ran through a downstream Rust application without HTTP dependencies, local
CLI and loopback serving. Rust and CLI expose sampled IDs; the HTTP check
compares text, counts and finish reason, not IDs. Gemma still uses CLI
construction. No framework migration was needed.

**Still unqualified:** standalone CUDA execution does not settle [engine
interop](tensor-tradeoffs.md#can-candle-execute-inside-the-current-engine)
or performance. Before ranking, separate [cancellation-sensitive reductions](tensor-tradeoffs.md#when-does-the-scalar-oracle-stop-deciding-correctness)
from the fixed fixtures and compare the full expression with scaled
[PyTorch](../benchmarks/tensor_scores.py) on the same GPU, eager and
compiled where available. Keep the engine's loading policy and existing
[CUDA Rust qualification gates](cuda-rust-migration.md).

**Model authoring result (Sprint 5).** [Dense and routed checks](tensor-tradeoffs.md#what-should-the-two-callers-share)
cover residual input reuse, raw gate retention, scratch conflicts and
independent two-expert arithmetic. A premature mixture in the portable
block failed the scalar oracle. The corrected block passed the synthetic
[RTX 4090 suite](../crates/ribn-cuda/tests/cuda_parity.rs) with both routed
activations. Metal shader verification remains open. This is not a routed
checkpoint qualification. Keep packed Qwen4 separate and do not promote
the private scoring interface.

**Active: serving comparison (Sprint 6).** The [matched replay](../benchmarks/qwen4-qualification.md#matched-rust-and-http-arrivals)
reproduced the two-lane peer gap without HTTP. [Six traced runs](../benchmarks/qwen4-qualification.md#synchronous-step-attribution)
placed the pause inside the synchronous runner. The [matched chat comparison](../benchmarks/qwen4-qualification.md#seppia-chat-comparison)
puts plain Seppia ahead of Ribn on the same 4090, packed weights and FP8
KV: 258 vs 92 tokens/s and 32 vs 606 ms to first text at 225 tokens.
With 32-token chunks and graphs disabled Seppia still reached 221–223
tokens/s and 137 ms. Keep the [llama.cpp control](../benchmarks/qwen4-qualification.md#natural-prompt-comparison)
for raw prompts, not as a performance ceiling.

[Wider chunks](../benchmarks/qwen4-qualification.md#wider-packed-prefill)
barely helped with the existing packed projections and changed logits.
Keep 32 rows and one lane by default. [Parallel IQ4_XS groups](../benchmarks/qwen4-qualification.md#parallel-iq4_xs-groups)
and integer tensor cores for [Q8 projections](../benchmarks/qwen4-qualification.md#q8-tensor-core-prefill)
and [Q6 mixing](../benchmarks/qwen4-qualification.md#q6-tensor-core-mixing)
cut 225-token TTFT to 314 ms and raised chat decode to 97 tokens/s.
[Q5_K tensor-core input](../benchmarks/qwen4-qualification.md#q5_k-tensor-core-input)
and [history-only prompt chunks](../benchmarks/qwen4-qualification.md#history-only-prompt-chunks)
reduced that latency to 273 ms. [Grouped experts](../benchmarks/qwen4-qualification.md#grouped-expert-prefill)
brought it to 251 ms with chat decode near 97 tokens/s. The
[execution audit](../benchmarks/qwen4-execution.md) still finds a 114 ms
prefill gap at equal chunk width and about 5.8 ms/token against eager
decode. [Stream timing](../benchmarks/qwen4-execution.md#decode-attribution)
puts about 9 ms before the head and only 0.10 ms in the drained download.
[Preparing Q5_K at load](../benchmarks/qwen4-qualification.md#prepared-gdn-inputs)
reached 105 chat tokens/s and 240 ms at 225 tokens. [Native 64-row FP8](../benchmarks/qwen4-qualification.md#native-64-row-dense-fp8)
matched the one-shot oracle and reached 196 ms in an experimental server,
but two-lane peer gaps rose from 42 to 62–66 ms at 50 ms spacing. It also
changes the synthetic winner. Keep serving at 32. Next measure route
reuse at 64 and test grouping without changing the verified arithmetic.
Require longer natural continuations and pressure recovery before a
serving decision; 100 ms spacing now lands near peer completion.
Keep the divergent synthetic prompt as a diagnostic.
Do not change chunk boundaries based on peer arrivals or publish a partial step. Keep the
offered schedule, record the admitted mix and require an independent
control before changing policy.

[Mixed progress](../benchmarks/qwen4-qualification.md#mixed-progress)
preserves full chunks alongside decode. [Direct pressure recovery](../benchmarks/qwen4-qualification.md#pressure-recovery)
passed five cycles with stable sampled device memory and full grant
return, but decoder p95 gaps rose from 47 to 441 ms. Keep one lane as
the default. The [earlier fixed arrivals](../benchmarks/qwen4-qualification.md#fixed-arrivals)
used a different step budget and cannot settle the current trade-off.
Retain the [width-one control](../benchmarks/qwen4-qualification.md#width-one-projection-qualification)
and Gemma as the independent physical-batching control.
Use the [qualification slice](../benchmarks/qwen4-qualification.md#first-qualification-slice)
for artifact, processor and reference controls. [Architecture](architecture.md)
and [serving](serving.md) describe what ships today.

The [native CUDA base decoder](../benchmarks/qwen4-qualification.md#native-cuda-base-decoder)
runs all 40 blocks on the packed GGUF on the RTX 4090. It matches full
vocabulary scores for reset decode and 4-, 33- and 32+32-token prefill
followed by continued decode. The [single-lane engine gate](../benchmarks/qwen4-qualification.md#single-lane-serving-engine)
checks literal text against token-ID submission, streaming, cancellation,
reuse and drain. [Single-turn chat](../benchmarks/qwen4-qualification.md#single-turn-chat)
uses structural IDs and separates reasoning from answers. History, tools
and media remain outside that gate.
Keep dense 2,048 as the default; opt into 2,112 before loading. Measure memory peaks and
matched endpoint performance before making capacity or competitive claims.

Compare the same prompt splits: [32+32 and one-shot 64](../benchmarks/qwen4-qualification.md#separate-prefill-calls)
are different numerical schedules. Keep recurrence as the accuracy oracle.
Do not enable prefix reuse without restoring the complete [hybrid state](resource-protocol.md#hybrid-state-and-placement).
The 4090 result does not qualify BF16 or FP8. Use [reference probes](../benchmarks/qwen4-qualification.md#local-quantized-reference)
for missing checks, not as standalone optimization targets.

[Paired decode](inference-engine-design.md#two-lane-qwen4-design-test)
shares device work; mixed prefill and decode still serialize. If executable
external preparation passes full state/lifetime/quality requirements
and wins overall serving *and* integration economics, adopt it for
its qualified scope; otherwise use model-wide native execution.
Select kernels/layout for measured device losses, graph/overlap for
actual launch gaps, and compatible packing for excessive fallback.
No SOTA claim without matched admission, quality, SLO goodput,
representative traffic and physical pressure recovery per the
[competitive matrix](#first-competitive-acceptance-matrix).

### When to extend the runtime

Keep Gemma BF16 as an independent batching and quality control. A packed
single-lane win cannot settle server scheduling or datacenter precision.
Separate arithmetic checks, matched endpoint measurements and the fastest
practical configuration (including speculation). Report a missing or
incompatible reference rather than silently substituting a different workload.

Before adding another architecture, identify the assumption it tests.
Record which processor, loader and backend paths it reuses, what shared
contracts changed, and which device and quality gates had to be repeated.
For a first non-generating workload, test a pooled embedding result against
the [ownership boundary](inference-engine-design.md#what-two-workloads-actually-share)
before extracting common machinery. This is a candidate, not a dependency
of the Qwen4 gate. Broader media support is not a delivery commitment.

### Gemma regression gates

These checks remain open. They do not block Qwen4 integration.

- **Quality.** Retain the CPU KL and per-question gates. The
  [repeatability fix](../benchmarks/gemma4-cuda-serving.md#clean-cache-replay-2026-12-12)
  did not resolve all losses against vLLM. Changing only the prefill GEMM
  row count can [flip a stop](../benchmarks/gemma4-cuda-serving.md#missed-stops-under-load-2026-12-12).
  Replay captured mixed steps before promoting a change. Decide how to
  constrain vendor GEMM numerics across batch shapes and whether to supplement
  the CPU oracle with higher precision: [CPU normalization](../benchmarks/gemma4-cuda-serving.md#first-layer-normalization-and-rope-2026-12-13)
  was less accurate than CUDA against FP64.
- **Mixed decode.** At 48 offers/s, all 19 deadline misses matched vLLM's
  answer text. With tokens and TTFT fixed, the [paired misses](../benchmarks/gemma4-cuda-serving.md#paired-deadline-budget-at-48-offers-per-second-2026-12-14)
  need a median 14.2% shorter decode span. Prioritize Gemma tuning only for
  a credible double-digit mixed-step reduction. Recheck answer quality and
  repeat longer arrival runs before inferring sustained capacity.
- **Device coverage.** Keep [cold starts and parity](../benchmarks/runtime-contract.md#current-workspace)
  green. Extend common histories to longer and mixed batches, verify served
  IDs, and test cancellation and memory recovery under load.

## Prior delivery and qualification record

The dated entries below describe their original revisions. Older numbered
work items include superseded implementations and proposals; they are not
the current backlog. Preserve the measurements and rejection criteria.

**Status (2026-12-09, merged to `main` 2026-12-10):** the six-crate v2 workspace
replaced the v0 tree on `main` (the numbered order below predates it and
remains the reference for unfinished items). Delivered: 6-crate
workspace, CPU oracle, Metal and CUDA (`sm_89`) Gemma 4 E4B execution with synthetic
and real-checkpoint parity (KL ≤ 1e-3 vs CPU), `ribn serve` on macOS/Metal and
Linux/CUDA (`--features cuda`), host weight-store drop after device binding, and a
Gate 0 pilot 8/8 on RTX 4090 (TTFT median 0.99 s; kernel performance is bring-up
grade, not yet competitive).

**2026-12-10 review:** CUDA graph replay, device greedy sampling, split-K attention,
compacted logits, vectorized WMMA prefill and streaming weight bind have substantial
reported local gains; matched incumbent goodput and numerical equivalence remain
unqualified. Prioritize runtime and numerical correctness over further GEMV/startup
tuning. The source fixes at `25ded6c` and `d281409` preserve BF16 storage, prevent
reuse of pending pages, protect planned rows and admission prefix pins, and reject
unexpected graph capture failure rather than silently falling back. Host gates
(boundaries, fmt, workspace tests, clippy incl. `cuda` feature) and device gates
(synthetic parity 7/7, real E4B parity) pass at `05046f3`.

**Direct-launch cold-start corruption fixed at `1c17f13`:** the first step after
construction copied the full scratch high-water mark through the legacy default
stream (`cuMemcpyHtoD_v2`) while kernels ran on the backend's non-blocking
stream. With serve-sized allocations and an immediate first step this corrupts
the first request on a fresh server (nondeterministically, graphs-off only);
later requests are correct. Removing the priming copy (device scratch is
zero-initialized at construction; dirty-slice copies already covered every
host-written range from step 2 on) eliminates it. Evidence: the new
`cold_start_parity` gate (serve construction, immediate first step, fresh
process) passes graphs-off and graphs-on; real E4B parity passes graphs-off;
a cold `ribn serve` chat-first request is correct in both modes. Capture
failure still fails closed (`d281409`); do not add automatic direct fallback.

**Execution-ownership progress (`bf6e62b`, `992a420`):** completion receipts
are validated in full before any logical state mutates (duplicate, missing,
unexpected and empty rows, logprob rows, step-id mismatch all reject with the
in-flight plan and committed progress untouched; rows for sequences cancelled
after planning may be absent or present). Grammar-aborted all-cancelled plans
settle via `Scheduler::abandon_in_flight_step` instead of wedging the
scheduler, and partially cancelled plans execute only surviving sequences.
Admission allocations are transactional: recurrent/KV allocation failure
rolls back pages and prefix pins with the request still queued. The dead
`ReloadWeights` engine command (swapped the runner under live scheduler
state) is removed. Slow clients can no longer stall the execution owner:
request mailboxes are bounded and delivery is nonblocking (`try_send`;
a full/closed mailbox cancels that request and reclaims its pages).
Remaining ownership work: prepared-state cancellation semantics beyond the
current depth-1 synchronous execution, output-capacity reservation proof
for the runner scratch path, and physical retirement/quarantine for
uncertain device completion once overlap exists.

**Continuation-state accounting (`fbf16b1`):** the capacity envelope now
matches allocation. `pages_for_sequence` counts sliding-window groups at
full history (the scheduler allocates absolute-addressed full-history blocks;
window-capped retention is future runner-addressing work, and counting it
made `Scheduler::new` accept infeasible configs). Prefix reuse is explicitly
disabled for layouts with `Recurrent` slots: admission allocates fresh
recurrent pages and forwards only the uncached suffix, so a prefix hit would
silently drop recurrent history — KV blocks are still inserted into the radix
(their contents are valid) but never matched for such layouts, until
checkpoint/restore parity exists. Layouts with `SparseIndexer` slots are
rejected fail-fast by `Scheduler::new` (no runner path consumes indexer pages
— `SeqStep` has no indexer page table — so charging capacity for them would
be fictitious). Prefix-cache identity now mixes a weights-snapshot
fingerprint (CLI: canonical model dir + config/index bytes + shard listing)
into the namespace id, so distinct checkpoints under one `--model-name`
never share KV entries.

**CUDA/sampling semantics (`dc8882a`, cleanups `1ccf245`/`7b187eb`):** the
CUDA Graph cache is bounded (128 execs, LRU eviction with destroy; the
signature already covered every kernel/grid/block/argument, so identity was
sound — only growth was not). Desktop `cargo clippy --features cuda
-D warnings` is now clean (two pre-existing `redundant_else` lints in the
capture block and an unused import were only visible under the linux+cuda
cfg). Sampling is honest: every runner samples greedily, so engine submit
now rejects non-greedy requests (`temperature > 0`, `top_p < 1`, `top_k`,
logprobs) and invalid ranges with `InvalidArgument`, and the HTTP layer maps
admission `InvalidArgument` to 400 instead of 500 (this also fixed the
grammar-factory-absent error, previously a 500). Grammar-mask application
landed (`40f73b7`): the CLI builds the llguidance factory from the HF
tokenizer at startup (failure only disables structured output), the
engine publishes each grammar sequence's current mask into a shared
`GrammarMaskRegistry` before every step (removed on every terminal path),
and the CUDA/Metal runners re-pick masked rows host-side with
softcap-aware `masked_greedy_argmax`, failing closed when no mask was
published. Verified on the 4090 with Gemma 4: schema requests return
valid JSON even under an adversarial prose prompt; plain requests
unaffected. Stochastic sampling landed (`2a4412c`): a shared core sampler
(temperature/top-k/top-p over softcapped, mask-filtered candidates; seeded
splitmix64 uniform at the absolute emission position, so results are
batch-invariant and reproducible per seed) runs host-side in all three
runners for non-greedy rows, forced onto sync-barrier steps by the
scheduler; greedy rows keep the device argmax fast path. Logprob reporting
landed (`76deb76`): sampled-token logprob plus top-k alternatives
(temperature-free model distribution; EOS terminators excluded) flow
runner → scheduler → engine → API as chat `logprobs.content` entries
(streaming and non-streaming) and the legacy completions parallel-array
object; `top_logprobs` is capped at 20 and requires `logprobs: true` on
chat. Both verified on the 4090 with Gemma 4 (seed-identical repeats,
`top_k=1` ≡ greedy, top-1 logprob ≡ greedy token). §5 is complete;
per-row device masked/stochastic sampling remains a possible optimization
(the host readback already reuses the qualified grammar contract).

**Gate 0 evidence at HEAD (`691c0b3`) vs pinned vLLM 0.34.0** (RTX 4090,
frozen 128-case SQuAD trace, greedy, cap 64, AIPerf 0.13.0; artifacts
`~/ribn-bench/gate0-head/{ribn,vllm}-c{1,4}` + `quality-c{1,4}` on desktop;
vLLM run with `VLLM_USE_FLASHINFER_SAMPLER=0` because its FlashInfer JIT
sampling build fails on this host):

| engine | conc | window | req/s | out tok/s | TTFT p50/p95 | ITL p50/p95 |
|--------|------|--------|-------|-----------|-------------|-------------|
| ribn   | 1    | 20.3 s | 6.30  | 42.6      | 59.5/133.2 ms | 10.8/13.7 ms |
| vLLM   | 1    | 17.5 s | 7.32  | 70.1      | 31.1/42.6 ms  | 9.4/10.6 ms |
| ribn   | 4    | 15.1 s | 8.50  | 55.2      | 130.7/228.4 ms | 44.5/55.7 ms |
| vLLM   | 4    | 5.5 s  | 23.20 | 224.3     | 47.5/78.1 ms  | 11.1/13.8 ms |

All runs 128/128 successful. Quality initially **failed** (per-question
EM/token-F1 losses on 63/128 cases at c1 and 58/128 at c4 vs the vLLM
baseline; answers coherent but different, avg 25.7 vs 39.3 chars, finish
mix identical). Root-caused to three shared-code bugs, all fixed and
re-verified against the HF reference (step0 KL ≤ 0.003, full rollouts
token-identical on sampled losing prompts):

1. Gemma4 `layer_scalar` (checkpoint values 0.06–0.84) was applied only
   inside the PLE tail; HF multiplies every layer output by it.
2. Proportional RoPE paired channel `j` with `j + rotary_dim/2`; HF
   `rotate_half` over the full head pairs `j` with `j + head_dim/2`
   (full layers only — sliding layers were unaffected).
3. CUDA split-K attention merge weighted each split by
   `exp(shift) * local_sum` in both numerator and denominator, squaring
   split contributions (hit decode and other rows=1/small-batch steps;
   prefill rows>128 used splits=1 and masked it).

Gate0 rerun after the fixes (artifacts `gate0-head/{ribn-c1,ribn-c4}-fixed`
+ `quality-c{1,4}-fixed`): **quality passes at c1 and c4** (0 losses,
1 gain each; completion tokens 1218/1227 ≈ vLLM's). Ribn fixed perf:
c1 5.07 req/s, 48.2 out tok/s, TTFT p50 59.3 ms, ITL p50 12.4 ms;
c4 6.43 req/s, 61.7 out tok/s, TTFT p50 125.4 ms, ITL p50 45.8 ms.
The c4 decode serialization was a kernel-dispatch cliff: rows≥2 used the
64-row-tile WMMA GEMM (~49 ms/step flat). A weight-stationary batched
GEMV for rows 2..=32 (`linear_gemv_b{2,4,8,16,32}`) fixes it; Gate0 c4
rerun (`ribn-c4-batched` + `quality-c4-batched`, quality still 0 losses):
10.18 req/s, 96.6 out tok/s, TTFT p50 92.8 ms, ITL p50 27.3 ms.

Concurrency scaling at `7227fa4` (same frozen trace, `--max-model-len
1024` both engines; artifacts `gate0-head/{ribn,vllm}-c{8,16,32,64}` +
`quality-c{8,16,32,64}`): Ribn req/s 13.13/15.99/16.15/16.09 with TTFT
p50 147/315/1313/3182 ms and ITL p50 40.4/63.2/66.0/66.3 ms — throughput
plateaus at c16 and TTFT degrades sharply past c16 (256-token step budget:
prefill chunking dominates). vLLM req/s 32.41/42.83/45.59/45.80, TTFT p50
57.4/76.5/134.4/555.8 ms, ITL p50 13.5/18.2/29.9/53.9 ms. Quality passes
vs same-concurrency vLLM at c8/c32/c64 (0 losses); the first c16 run had
one batch-composition-sensitive greedy flip (case `5725d8a3…`,
"Gemini and Apollo programs" vs "Mercury astronaut"), and an immediate
rerun (`ribn-c16b`) reproduced the baseline answer with 0 losses —
timing-dependent batching on a near-tie token, not a stable divergence.
Arrival-rate SLO screen (synthetic ISL 206±81 / OSL 16, constant
arrivals, 256 requests + 16 warmup, SLO TTFT≤500 ms ∧ ITL≤50 ms ∧
last-content≤1000 ms; artifacts `gate0-head/{ribn,vllm}-slo{8,16}`): at
8 req/s both engines meet SLO on 255/256 (Ribn 1 violated; vLLM 1
transport failure); at 16 req/s vLLM still meets 255/256 while Ribn
meets 0/256 (TTFT p50 1408 ms, ITL p50 80.9 ms) — Ribn's sustainable
offered rate under this SLO is between 8 and 16 req/s for this shape.
Scaling runs are single runs per point (no opposite-arm-order repeat).

Step-budget and decode-dispatch follow-ups at `979f25a`: the serve
default step budget rose 256→1024 tokens (evidence: c32 TTFT p50
1313→266 ms, throughput 16.2→22.8 req/s; 512 trades TTFT back for ITL
with no SLO gain, 2048 showed no further gain), decode rows 33..=64 now
dispatch as two ≤32-row batched-GEMV chunks instead of the 64-tile GEMM,
and the CUDA meta staging region grew 1→8 MiB (a full-budget c64 run
exhausted it: "meta region exhausted: 1052824 bytes needed, capacity
1048576" — the doubled per-chunk meta allocations tipped it over).
Ribn at c32: 22.80 req/s, TTFT p50 267 ms, ITL p50 91.7 ms; c64:
24.05 req/s, TTFT p50 919 ms, ITL p50 133.3 ms (artifacts
`ribn-c{32,64}-v3`, quality PASS both; `slo16` good improves 0→20/256).
ITL at high concurrency remains the weak axis (prefill chunks share
steps with decodes); vLLM c32/c64 ITL is 29.9/53.9 ms. A decode-
protective prefill cap (`prefill_cap_when_decoding`, scheduler option
off by default) was A/B'd at 256: ITL p50 improves (c32 91.7→64.4 ms,
c64 133.3→65.2 ms) but TTFT collapses (267→1182 ms, 919→2824 ms),
throughput drops (22.8→17.3, 24.1→17.1 req/s) and SLO goodput worsens
(20→7/256) — ITL at load is bound by decode step cost, not prefill
sharing, so the cap stays opt-in (artifacts `ribn-c{32,64}-cap256`,
`ribn-slo16-cap256`, quality PASS).

cuBLAS GEMM for decode rows 16..=64 followed (`8d7a3e5`): a standalone
bench showed the hand b32 kernel at ~240 GB/s effective vs cuBLAS
~850 GB/s (b16 ~500 GB/s, b8 at parity). Integrated via cudarc's
`cublasGemmEx` as a pending-launch kind (graph capture bypassed for
cuBLAS steps), f32 activations cast to bf16 staging (mixed bf16×f32
GemmEx is unsupported on sm_89), a 32 MiB workspace, and a hand-kernel
fallback when cuBLAS returns `NOT_SUPPORTED` for a shape. Cast/fallback
metadata is pre-staged at encode time — `sync_scratch` uploads the meta
region before drain, so staging during drain silently never reaches
the device (an early version corrupted outputs exactly that way).
Desktop at HEAD (artifacts `ribn-c{32,64}-blas`, `ribn-slo16-blas` +
`quality-c{32,64}-blas`): synthetic parity 7/7; c32 24.07 req/s, TTFT
p50 236.8 ms, ITL p50 86.0 ms (rerun 23.99/243.1/87.0, quality PASS;
the first run flipped the known unstable case `5725d8a3…` once);
c64 24.81 req/s, TTFT p50 877.1 ms, ITL p50 128.5 ms, quality PASS;
SLO16 good 25/256 (was 20), ITL p50 75.8 ms (was 83). End-to-end gains
are modest (+3–6% throughput): `RIBN_STEP_TIMING` attribution shows
host launch (~11 ms/step at c1, ~28 ms/step at c32 under
instrumentation) and non-linear kernels now dominate the step.

Host-overhead fix followed (`6dfb2fb`): cudarc event tracking is
disabled for the backend's context (single-stream, depth-1
synchronous — every `device_ptr` call previously waited on the slice
write event and recorded a read event, ~9.4k driver calls/step under
nsys), and launch argv building moved to a stack array. Decode-only
ITL probe at c32 drops 46.5→16.5 ms (wall 3.03→1.13 s); the mixed
Gate0 c32 bench moves only 24.07→24.54 req/s, ITL p50 86.0→85.2 ms
(quality PASS, artifact `ribn-c32-blas3`) — prefill steps (WMMA GEMM
rows>64) now dominate mixed-load step time, which is the next lever.

cuBLAS for prefill (rows > 64) followed (`49023eb`): a standalone
bench showed cast+cuBLAS beating the WMMA `linear_gemm` by 2.3–4.4x
at every Gemma 4 shape (rows 128–1024; e.g. K2560/N10240 rows=1024:
0.34 ms vs 0.77 ms). Prefill now routes through the same cuBLAS
pending-launch kind with row-tiled bf16 cast staging (tiles bound the
16 MiB staging buffer; one pre-staged `CastMeta` per tile) and a WMMA
`linear_gemm` fallback when cuBLAS refuses a shape. Desktop at HEAD
(artifacts `ribn-c{1,32,64}-pfblas`, `ribn-slo16-pfblas`, matching
quality dirs): synthetic parity 7/7; c1 6.88 req/s TTFT p50 22.4 ms
ITL p50 11.7 ms (first run flipped case `57292220…` once; reruns
`ribn-c1-pfblas{2,3}` PASS, 0 losses — same near-tie class as
`5725d8a3…`); c32 43.20 req/s TTFT 130.9 ms ITL 44.4 ms (was 24.54 /
259.4 / 85.2), quality PASS; c64 43.17 req/s TTFT 510.6 ms ITL
68.3 ms (was 24.81 / 877.1 / 128.5), quality PASS; SLO16 good
256/256 (was 25/256), TTFT p50 36.1 ms, ITL p50 18.6 ms. VLLM c32 sat
at 45.59 req/s under the original baseline runs — but see the
opposite-order repeats below, which supersede that comparison.

Scaling points re-run under the prefill-cuBLAS build (artifacts
`ribn-c{8,16}-pfblas` + `quality-c{8,16}-pfblas`, `ribn-slo8-pfblas`;
same frozen trace and vLLM baselines): c8 28.13 req/s TTFT p50 56.2 ms
ITL p50 20.2 ms, quality PASS (0 losses; vLLM c8 32.41 req/s); c16
37.82 req/s TTFT p50 84.1 ms ITL p50 29.7 ms, quality PASS (vLLM c16
42.83 req/s); SLO8 good 256/256 (TTFT p50 34.8 ms, ITL p50 14.9 ms —
matching the earlier budget-256 screen's 255/256 with no new
violations). No near-tie flips in these runs.

Opposite-order repeats (same-day paired reruns): Ribn repeats land
within ~5% of the first prefill-cuBLAS runs (c32 41.69 req/s TTFT
155.0 ms ITL 44.9 ms, quality PASS; c16 35.08 req/s, PASS), but fresh
vLLM serves (`vllm-c{8,16,32}-pf2`) run ~30–40% faster than the
original vLLM baselines (c8 38.51, c16 54.29, c32 59.90 req/s vs
32.41/42.83/45.59 originally; quality vs the pf2 baselines still
passes with 0 losses). The cause of the baseline drift is not
identified (serve flags per the manifests match; machine state may
have differed during the original runs), so same-day paired numbers
are the current honest comparison: Ribn trails vLLM by ~30% at
c8–c32 req/s (28.1 vs 38.5; 35–38 vs 54.3; 41.7–43.2 vs 59.9), with
ITL p50 at c32 44–45 ms vs vLLM 30.1 ms. Decode step attribution at
c32 (`RIBN_STEP_TIMING`, clean c32-only run): kernel_events
18.2 ms/step with `linear_cublas` 319.8/step at 13.0 ms (71% —
bandwidth-bound on weight reads at ~850 GB/s, so projection fusion
would save only launch overhead), `rms_norm` 343/step 1.41 ms,
`sdpa_paged` 1.24 ms, `narrow_copy`+`residual_add` ~0.5 ms each. An
earlier mixed run's high single-row `linear_gemv` count (105.7/step)
was pollution from a c1 probe on the same timing server (clean run:
16.1/step, 0.55 ms, from warmup/tail steps). Remaining decode levers:
weight quantization (FP8 path, §6) and norm/residual fusion (~2 ms/step
addressable); at this point mixed-load ITL is dominated by prefill
steps sharing the step budget, where scheduling policy matters more
than decode kernel cost.

Three-way Gate0 (SGLang 1.0.0, pinned `pypi-1.0.0-sglenv`, artifacts
`gate0-head/sglang-c{1,4}` + `quality-sglang-c{1,4}`; its JIT kernels
need a gcc-15 host shim on this box — nvcc rejects the default gcc-16):
SGLang c1 7.57 req/s, TTFT p50 31.6 ms, ITL p50 9.4 ms; c4 14.73 req/s,
TTFT p50 52.3 ms, ITL p50 14.2 ms. Quality vs same-concurrency vLLM:
SGLang loses 3/128 at c1 and 2/128 at c4 (gains 3/4) — it prepends a
BOS the frozen ids already contain (usage prompt_tokens = frozen+1),
shifting a few near-tie answers; Ribn and vLLM match the frozen token
ids exactly and hold 0 losses. Ordering at c1/c4: vLLM ≈ SGLang > Ribn
on latency/throughput; Ribn = vLLM > SGLang on answer identity.

Next gates, in order:
1. (done) Quality-divergence investigation: HF-reference rollouts matched
   vLLM and isolated the three bugs above (layer scalar, proportional-rope
   pairing, split-K merge). Gate0 quality now passes at c1/c4.
2. Concurrency scaling: (done) c4 decode serialization fixed via batched
   GEMV and matched evidence extended to c8/16/32/64, an arrival-rate
   SLO screen, and the SGLang three-way c1/c4 comparison (above).
   Remaining: FP8 dispatch path integrated opt-in but failed the
0-loss Gate0 quality gate (see Conditional work) — decode step cost
is now quantization-quality-bound, not bandwidth-bound, at the
current scheme; norm/residual fusion (~2 ms/step) is secondary. The
decode-protective cap was A/B'd and rejected as default (above). Note
   default KV sizing caps feasible concurrency at 9 at `--max-model-len
   8192` on the 4090 (use a smaller model-len cap for higher-concurrency
   local evidence).
2. Complete the transactional preparation/submission/settlement, physical retirement,
   hybrid state and bounded delivery contracts in the resource protocol. Do not enable
   overlap or unsupported state reuse until these are established.
3. Compare Gemma 4 E4B against pinned vLLM/SGLang on matched hardware and work, including
   offered-arrival SLO goodput, tails, pressure and cancellation. Profile before further
   kernel investment; qualify native BF16, vendor and Rust-CUDA candidates by operation.
4. Integrate Qwen4 on suitable hardware/artifacts (BF16/FP8 do not fit the 24 GiB
   RTX 4090). Retain Gemma as a regression control.

**Earlier priority: competitive serving goodput.** Use Qwen4-35B-A3B as the lead
integration and serving workload. Ribn remains a general inference engine:
keep one Rust serving owner across models and devices, and keep model-specific
semantics and physical execution behind that boundary. Retain Qwen3.8 and
Gemma 4 as regression and cross-model qualification workloads. Do not promote
a kernel on a component result alone.

1. **Establish the Qwen4 baseline before choosing an implementation.** Start
   with the [Qwen4 qualification plan](../benchmarks/qwen4-qualification.md):
   pin a text-only artifact, a tokenizer/processor, and a feasible incumbent
   configuration. First test llama.cpp on the same GGUF and hardware; compare
   vLLM, SGLang and TensorRT-LLM where the checkpoint, precision, and hardware
   are comparable, and treat Seppia only as the UD-IQ4_XS local oracle (see
   [reference engines](../benchmarks/qwen4-qualification.md#reference-engines)).
   Keep startup failures and unsupported configurations explicit. The existing
   Gemma CUDA and Metal results remain separate; they do not establish a
   three-engine quality-equivalent rank.
2. **Remove work before adding policy.** Separate offer width from physical
   forward width, then measure exact useful rows, shared decode, and where
   first-token and inter-token time go. Fix device work or launch/transfer
   gaps where they dominate. If native lowering still cannot close the gap,
   compare a vendor or externally prepared forward under the same Rust
   owner; do not build a general compiler to run that test.
3. **Select on the endpoint.** Require matched quality and repeated higher
   deadline goodput without worse peer latency or unsafe pressure recovery.
   Preserve losses, startup failures and untested workloads. The
   [competitive matrix](#first-competitive-acceptance-matrix) owns the
   acceptance scope; a win on one model or device is not an engine-wide claim.

**2026-11-05 decision: redesign the optimized GPU backend as model-wide
physical execution while retaining the Rust AR serving authority.**
The [model-wide design](inference-engine-design.md#model-wide-physical-execution-selected-2026-11-05)
and [physical resource protocol](resource-protocol.md#model-wide-physical-preparation-and-result-mapping)
are the implementation contracts. The depth-one Gemma CUDA owner now passes its
model-wide device, exact-row and fresh six-process serving gates. Ordinary CUDA
loading selects it within the qualified RTX 4090/E4B/prepared-4K scope; other
configurations retain serial execution. Competitive acceptance remains open.

The serial fallback in Gemma's `executor/batch.rs` executes each offered
sequence with a synchronous decoder call. Its CUDA sixteen/eight-row
prefill groups tokens from *one* request and still reads PLE to host,
uploads contexts each layer and reads full logits to host. The promoted
loopback c4/c8 cohort reached roughly 41 output tokens/s versus fresh
SGLang 281–291; the models were **not independently quality-equivalent**.
In the [Qwen equal-artifact follow-up](../benchmarks/runtime-contract.md#qwen-equal-artifact-diagnostic-without-http-slot-rejection-2026-11-21),
both engines complete 32/32 after the HTTP slot cap increases. Ribn still
misses the joint latency objective for eleven burst requests versus none
for llama.cpp, and first content is slower even outside the burst. Trace
short-prompt prefill on the current device path and resolve output
quality differences before choosing a kernel or scheduler change. A
[16-question Qwen pilot](../benchmarks/runtime-contract.md#qwen-equal-artifact-answer-quality-pilot-2026-11-30)
found that the exported tokenizer's single EOS lost the document stop.
Restoring it removes those seven losses. A
[held-out Qwen screen](../benchmarks/runtime-contract.md#qwen-held-out-answer-quality-at-c1-and-c4-2026-11-30)
then matches all 32 answers, finishes, and core token counts at c1 and c4.
With that work held constant, two opposite-order c4 pairs drain in about
59 s for Ribn versus 5.1–5.3 s for llama.cpp. The
[serial CUDA trace](../benchmarks/runtime-contract.md#qwen-serial-first-content-attribution-2026-11-30)
finds CUDA activity across 96–97% of Ribn's first-content window, led by
quantized projections, with recurrent updates and long-prompt attention
also material. A [width-16 IQ4_XS screen](../benchmarks/runtime-contract.md#width-16-projection-component-screen)
reduces time on captured FFN down-projection operands by about 25% without
changing output bits. The [full W16 lane with ordered recurrence](../benchmarks/runtime-contract.md#ordered-recurrence-in-the-width-16-lane)
matches the serial state and continuation on the pinned artifact and cuts
the equal-work c1/c4 request window by about 16%. It is opt-in; W8 remains
the default. The driver now offers already-committed events before its next
submit. Neither gain closes the external gap. The
[RTX 4090 component screen](../benchmarks/qwen-prefill-matmul/README.md#real-operand-rtx-4090-screen-2026-12-01)
shows stock GGML compact MMQ at W64–128 beating repeated W8 Warp by
7.6–17.9× on four real projections. It preserves encoded
weights, not the W8 numeric result: sampled relative L2 reaches 2.94%.
The [full-model pilot](../benchmarks/qwen-prefill-qualification.md#compact-mmq-full-model-pilot-2026-12-01)
separates width from arithmetic: wide Warp is bit-exact on the common-history
fixture, while compact MMQ changes logits and every checked state family.
Both IQ4_XS-only and all-four-encoding W64 replays match all 32 frozen answers,
finish reasons and token counts. The [on-stream follow-up](../benchmarks/qwen-prefill-qualification.md#on-stream-w64-full-model-timing-2026-12-01)
reduces direct median prompt-to-first-token time from 1.43 s to 0.51 s on the
same 32 prompts in two arm orders, with exact signatures. W64 Warp takes 1.09 s;
the chunk size alone does not explain the gain. The [HTTP follow-up](../benchmarks/qwen-prefill-qualification.md#compact-w64-through-the-http-owner-2026-12-01)
uses the existing serving owner and allows 64-token prefill offers. It matches
all held-out responses and cuts c4 drain from 59.37 to 34.43–34.63 s. Only
4,544 of 6,648 prompt tokens use W64 under the mixed budget; p95 inter-content
gaps grow from 372 to 685–686 ms. llama.cpp still drains in 5.19–5.47 s on the
same work. The [exact-range replay](../benchmarks/qwen-prefill-qualification.md#exact-range-replay-and-decode-protection)
reproduces the near-4K early stop in isolation when 61 compact chunks begin
at position 63 instead of 0. Warp matches across both plans. The separate
prefill policy cuts c4 p95 inter-content gaps from 682–684 to 141 ms at
similar drain but worsens first-content p95 from 2.9 to 7.0 s and lowers
joint goodput. The [fixed-offer gate](../benchmarks/qwen-prefill-qualification.md#fixed-w64-mixed-offers)
defers a row rather than clipping it. All three traced near-4K probes keep
the 61 aligned compact chunks and match W8, with the live peer and retry
intact. On the matched short c4 backlog it executes all 88 eligible chunks
and drains in 26.71–26.79 s versus 32.44–34.63 s clipped. The p95 visible
gap improves, but the worst gap increases and only 3–5 of 32 requests meet
both limits. Six longer assembled QA cases match W8 signatures and scores;
this is not broad quality or latency qualification. The [Q/K fusion gate](../benchmarks/qwen-prefill-qualification.md#fused-qk-normalization-in-fixed-w64)
removes 6,144 copies per traced W64 slice, preserves the tested state bits
and signatures, and trims matched short c4 drain by 2.9–4.0%. It does not
consistently improve peer gap tails. W8 stays the default; the earlier
llama.cpp result is still about 5× faster on the same short c4 backlog.
The default-off [packed W16 lane](../benchmarks/qwen-prefill-qualification.md#cross-request-packed-w16-prefill)
shares one forward across complete spans from different requests. The native
c4 trace packs 63% of prompt tokens and drains about 8% sooner with identical
emissions, but neither arm meets the joint latency targets.
[Fixed compact W64 packing](../benchmarks/qwen-prefill-qualification.md#fixed-compact-w64-across-requests)
keeps the tested logits and continuation bits across changes in peer count,
physical offset and span boundary. It cuts same-arithmetic native drain by
29%. The planned-arrival HTTP check matches llama.cpp's frozen signatures
and scores at 1 and 2.5 offers/s, but meets 15 and 3 deadlines out of 32
versus llama.cpp's 32 and 31. Padding consumes 52–70% of projection slots,
and over 88% of decode tokens still use a single-row call. Do not promote.
The later [HTTP cost attribution and external forward control](../benchmarks/qwen-prefill-qualification.md#http-cost-attribution-and-a-whole-forward-control)
puts most of the first-content tail in admission wait while the GPU is
busy. Before selection, require broader long-context quality and repeated
matched HTTP goodput sweeps. The vLLM/SGLang comparisons still need shared
model and precision configurations.
[Gemma evidence](../benchmarks/gemma4-cuda-baseline.md).

### Pinned loopback correctness

The 2026-11-30 checks exercised CLI startup, model discovery, streamed usage,
refusals, peer progress, disconnect recovery, and shutdown. The device runs
used the pinned Qwen and Gemma E4B BF16 artifacts on RTX 4090 CUDA, and Gemma
E4B BF16 on M3 Max Metal. See the
[CUDA recheck](../benchmarks/runtime-contract.md#pinned-cuda-cli-and-correctness-recheck-2026-11-30),
[Metal pressure and oracle checks](../benchmarks/gemma4-metal-baseline.md#public-cli-bf16-pressure-recheck-2026-11-30),
and [host overload check](../benchmarks/README.md#host-verification).

These are correctness checks for the tested histories and failure modes.
Device KV pressure, transport admission and numerical quality are separate
checks. They do not establish that Ribn can replace another engine for a
workload. That requires comparable answer quality and serving results on the
same workload, as well as the models, hardware, and API features it needs.

### Earlier delivery plan (historical)

1. **Matched quality/serving baseline.** Start with the Qwen4 reference plan
   above; the Gemma results below are cross-model controls, not prerequisites
   for Qwen4 bring-up. Preserve all offered, admitted/rejected, cancelled
   and completed arrivals with actual usage
   and terminal semantics. Match the admission envelope, artifact and
   quality policy; measure TTFT, ITL, E2E, SLO goodput, fairness, pressure,
   physical memory and recovery. Repair benchmark accounting rather
   than ranking only successful request subsets. Use the current single-turn
   runner for this first baseline; causal closed-loop agent replay and
   job-level metrics need separate client qualification, not an engine
   orchestrator or a new prerequisite for the first comparison. The
   [2026-11-11 frozen HTTP QA](../benchmarks/gemma4-cuda-baseline.md#frozen-corpus-http-qa-2026-11-11)
   completes 128/128 at c1/c4 for both engines, but retains two native lexical
   losses against SGLang. The [matched Metal comparison with llama.cpp](../benchmarks/gemma4-metal-baseline.md#matched-gemma-e4b-bf16-versus-llamacpp-on-metal-2026-12-01)
   verifies identical answers, finish reasons and token counts for 128 Gemma
   E4B requests at c1 and in both c4 orders. Ribn drains these runs about
   1.5–1.7× as fast on the M3 Max. The [planned-arrival replay](../benchmarks/gemma4-metal-baseline.md#planned-arrival-gemma-e4b-bf16-versus-llamacpp-2026-12-01)
   also observes higher goodput at the slower schedule, with substantial
   run-to-run Ribn variation. At the faster schedule neither engine meets
   the latency limits under the bounded client queue. Vary the load and
   separately qualify server admission, physical pressure and recovery;
   this is not general replacement acceptance or CUDA evidence.
   The [model-wide Metal BF16 screen](../benchmarks/gemma4-metal-baseline.md#frozen-endpoint-qa-at-concurrency-four-2026-11-30)
   shows no per-question loss to pinned MLX-LM at c1 or c4. Ribn's 128 c4
   terminal results match its c1 control; MLX-LM changes two answers.
   The [two BF16 c4 mixed-arrival pairs](../benchmarks/gemma4-metal-baseline.md#reverse-order-bf16-c4-mixed-arrival-repeat-2026-11-30)
   retain that quality result without rejection. Joint dispatch passes are
   123/128 and 100/128 for Ribn versus 73/128 and 72/128 for MLX-LM.
   The [frozen transport split](../benchmarks/gemma4-metal-baseline.md#offline-attribution-of-the-ribn-burst-ttft-change)
   places the Ribn burst TTFT change after client send completion. The
   [optional server receipt](serving.md#responses-and-limits) separates
   preparation/enqueue, admission/first token and first visible SSE in host
   TCP tests. Pinned AIPerf captures and revalidates those receipts on the
   actual Rust HTTP path with a host executor. A
   [single instrumented Metal run](../benchmarks/gemma4-metal-baseline.md#instrumented-ribn-mixed-c4-server-timing-2026-11-30)
   puts the largest interval after admission on 58/64 burst requests.
   The [first-submit diagnostic](../benchmarks/gemma4-metal-baseline.md#first-prefill-submit-in-the-mixed-c4-tail-2026-11-30)
   places almost all of the admission-to-token interval after executor submit
   in 14/16 long burst requests, but two spent 230–237 ms before submit.
   Distinguish time in submitted batches from time between them before tuning
   the larger interval; executor submit is not device launch. Planned-arrival
   timing remains open.
   The [host fixed-schedule overload gate](../benchmarks/README.md#host-verification)
   reconciles three adapter 503s and one completed stream with server counters.
   It observes model admission separately and verifies recovery on the same
   server. The [Gemma Metal server-side overload check](../benchmarks/gemma4-metal-baseline.md#server-side-gemma-metal-overload-and-recovery-2026-12-01)
   separates four active sequences from the HTTP cap. With 12 offers and a
   12-slot HTTP cap, Ribn queues and drains four matched bursts in 2.07–2.15 s
   versus llama.cpp's 2.85–3.29 s. Most offers still miss the joint objective,
   and one extra llama.cpp run changes a response. At four HTTP slots, Ribn
   sheds eight offers per burst without transport failure. Both servers recover
   after a separate peer-disconnect wave. Sustained overload, queued/stalled
   consumers, matched physical scarcity and peak-memory qualification remain open.
2. **Competitive packed device execution.** Qualify multi-request
   decode/prefill and compatible attention/state lanes. Measure
   physical rows/tokens, fallback rates, GPU work, transfers, host
   gaps, memory and actual HTTP goodput. Then choose indexed-row
   device PLE, sampled-token readout, capture or fusion from measured
   losses, not the launch count. Do not repeat unchanged negative
   M4, descriptors, PLE-only, attention and FFN graph candidates.
   On Metal, the single-command-buffer model-wide engine (`Gemma4MetalModelWide`
   + `Gemma4MetalModelWideExecutor`) is now the default `Native` loader path for
   `head_dim <= 512` with 16-token paged KV (16K context, 2,048 shared blocks),
   exact content-addressed radix prefix caching, exact KV-pool & slot admission
   backpressure (`Admission::Deferred` with `Readiness` wakeups and immediate
   refusal for requests exceeding total pool blocks), mixed-precision BF16 MMA
   prefill (`512`-token chunking), exact shared-KV tail pruning, bit-exact fused
   post-norm/residual and `M=1` decode kernels (`Gate+Up+GeGLU`, `PleGate+GeGLU`,
   `K+V`), parallel softcap/argmax, capability-gated HTTP stochastic sampling,
   and opt-in affine group-64 weight quantization (`--quantize bf16|q8|q4`,
   default `bf16` for BF16 packages) plus direct native loading of pre-quantized
   MLX affine group-64 Q4/Q8 safetensors packages (zero `--quantize` flag needed;
   mismatched overrides reject explicitly). On M3 Max E4B, BF16 matches 12/12
   archived CPU BF16 oracle winners (`2,100+ tok/s` direct 512-token prefill,
   `364+ tok/s` `M=16` decode) and beats `mlx-lm==0.32.2` across all 10 tested
   BF16 HTTP SSE cohorts on TTFT and batched throughput; both online and
   pre-quantized `q8` (`7.39 GiB` weights, `0.90 s` pre-quantized load) and `q4`
   (`3.91 GiB` weights, `0.60 s` pre-quantized load) match 12/12 BF16 oracle
   winners with bit-exact 512-token prefix caching. With unpack-once `M=2..4`
   GEMV (`Q4 M=4` `251.8 tok/s` direct) and native pre-quantized loading,
   same-day serialized live HTTP SSE on the identical 3.94 GiB MLX Q4 package
   beats `mlx-lm==0.32.2` Q4 across all concurrent cohorts (`c=4`: `217.9` vs
   `171.2 tok/s`; `c=8`: `307.2` vs `189.3 tok/s`; `c=16`: `444.3` vs
   `285.2 tok/s`; `c=32` burst: `449.9` vs `223.1 tok/s`; `Prefix burst c=8`:
   `258.5` vs `157.5 tok/s`; `Mixed c=8`: `263.0` vs `179.8 tok/s`; see
   [Metal baseline](../benchmarks/gemma4-metal-baseline.md#unpack-once-m24-gemv-and-native-pre-quantized-mlx-safetensors-loading-2026-11-24)).
   The [six-block HTTP gate](../benchmarks/gemma4-metal-baseline.md#pre-quantized-requalification-and-http-kv-pressure-2026-11-28)
   confirms deferral, preemption, cancellation and recovery on real E4B.
   BF16 matched its serial control in the tested burst. The
   [fixed-history probe](../benchmarks/gemma4-metal-baseline.md#fixed-history-packing-and-replay-isolation)
   reproduced Q4/Q8 winner changes with packed decode alone. The
   [Q4 row-grid control](../benchmarks/gemma4-metal-baseline.md#q4-shared-row-grid-gemv-screen-2026-11-29)
   was bit-exact at widths 2–4 but slowed short width-4 decode, even with axes
   swapped. Register reuse and threadgroup staging changed the stock singleton
   results. The [explicit reduction screen](../benchmarks/gemma4-metal-baseline.md#explicit-q4q8-reduction-on-captured-ffn-inputs-2026-11-29)
   preserved projection and fused outputs across widths 1–4 on real layer-0
   operands, but changed Q4 and Q8 stock singleton results. Stock shaders
   compiled with fast math off agreed across the sampled Q8 split and fused
   paths, but also changed stock results. Keep stock. A replacement must name
   the serial control it preserves or qualify a new numerical baseline against
   independent quality checks. Gate cold and cached replay separately before
   considering promotion.
   Formal multi-process matched-quality external serving cohorts, quantized task
   QA, multi-model Metal expansion, and CUDA/4090 packed-batch parity remain open.
3. **Native versus externally prepared executor, concurrently.**
   Test a pinned Gemma model and at least two contexts/shapes through
   a truly Rust-invocable prepared program; compare full numerical/
   task results, mixed-request goodput, cold compile/load, memory,
   state/retirement fidelity and integration/maintenance effort.
   Stock PyTorch is a reference, not the native production candidate.
   Choose the superior qualified method without prematurely building
   a universal IR/compiler.
4. **Capacity and safe overlap.** Close deferred-free accounting,
   qualify physical resident grants, recomputation progress and
   stalled-output recovery, then overlap independent submissions
   with immutable per-submission storage and real fences. Exact hybrid
   prefix reuse remains a separate workload-dependent experiment.
5. **Broader architecture/hardware.** Qwen4 is the next text integration.
   Defer the Inkling 2 Mini port without dropping its evidence. The fixed-loop
   checkpoint in the pinned [reference replay](../benchmarks/inkling-reference/README.md)
   is a starting point, not a model-support boundary. The
   [complete CPU replay](../benchmarks/inkling-reference/README.md#complete-stock-cpu-replay-2026-11-29)
   matched all ten argmaxes but missed the RMSE bound on six rows. Qualify
   continuation across loop passes and the sliding-window boundary before
   exposing support. Continue Gemma VLM's failed
   full-checkpoint numerical and feature-handoff gates, then test
   a different architecture and backend. Bind encoder features to processor/model/input
   identity and exact prompt layout, with bounded structural metadata and producer
   completion independent of sampled tokens. Gate mismatched grids/lengths/placeholders,
   delayed production and cancellation before consumer access. Track support velocity
   and ongoing maintenance, not just model registry entries.

### Model-wide CUDA cutover (complete for the qualified scope)

Ordinary loading selects the depth-one model-wide executor only for the qualified
RTX 4090/E4B/prepared-4K scope. The model-local scope check is independent of the
selected scratch lanes. Outside that scope, keep serial execution; a failure after
selecting the owning loader propagates without a second upload or serial retry.

The [device gate](../benchmarks/runtime-contract.md#model-wide-gemma-cuda-device-gate-2026-11-11)
proves cross-request weight sharing, separate KV/window routing and whole-offer
ownership, including reordered continuation at the 4K boundary. The
[ragged prefill gate](../benchmarks/runtime-contract.md#genuine-ragged-prefill-qualification-2026-11-12)
qualifies widths 2–16. Only the
[fresh six-process serving gate](../benchmarks/gemma4-cuda-baseline.md#genuine-ragged-prefill-serving-qualification-2026-11-12)
supports promotion; previous negative populations stay closed. Keep the serial
8/16/scalar serving control distinct from the all-width numerical reference.
Full-model failed-driver-drain remains composed native/owner evidence, not a directly
injected model-wide fault. Internal promotion does not establish external parity.

For later capture/replay or restore, delay the final cache/feature load and late
metadata reads, compare common-history results against eager, and test cancellation
and failed drain with dependencies pending. A passing undelayed replay does not
prove ordering; an early shared-read fence must not release model state.

## Completed foundations

| Slice | Result and retained evidence |
| --- | --- |
| 1. Ownership baseline | Positive partial progress, whole-completion validation, runtime-owned discard and retryable retirement. Completion-time blocking removed. [Runtime evidence](../benchmarks/runtime-contract.md) |
| 2. Concurrent application access | One token worker, bounded request/event counts, handles/streams, cancellation and shutdown retry; text preprocessing/decoding and ordered offline batching. Accepted allocation/options retention is now host-qualified; non-AR/physical gaps remain below. [Contract](resource-protocol.md#owned-ar-driver-contract) |
| 3. Encoder preparation | BERT CUDA fixture through `ribn-batch`: result leases, retryable shutdown and checked retirement after consumer discard or partial request construction. Not a complete encoder application lifecycle or hard physical-memory bound. [Qualification](../benchmarks/encoder-qualification.md) |
| 4a. Request-reachable continuation | Prompt plus output reach, not maximum context. Three reference-matching requests fit a 500 MiB authority that cannot hold two context-sized charges. [Evidence](../benchmarks/runtime-contract.md) |
| 4b host preparation | Aggregate accepted ranges, credit refunds, readiness/local rejection and uncertain ownership through the AR engine. Qwen validates/retains a fully reserved backend batch; no physical growth. [Host gate](../benchmarks/runtime-contract.md#ar-pre-submit-preparation-host-gate) |
| 4b host authority | Supplied `BytePool` authorities, atomic hybrid grants and sibling readiness/closure. Production Qwen remains private. [Host gate](../benchmarks/runtime-contract.md#ar-reservation-authority-host-gate) |
| 4b page addressing | Host continuation is page-granular and production Qwen decode appends and attends through a device page table (`e82f58d`, `e36e097`). Tables are identity-bound from a per-sequence run, so a shared arena, non-identity pages and page growth remain. [Addressing evidence](../benchmarks/runtime-contract.md#page-table-continuation-e36e097) |
| 4b recomputation preemption (host) | `ribn::Engine` implements opt-in completion-safe recomputation preemption (`GenerationExecutor::supports_preemption`) with bounded prompt+generated replay history, separate replay vs committed `Usage` counters, protected output-ready survivor priority (including queue-front/batch priority over non-survivor peers), LIFO victim selection, aged victim readmission ahead of fresh arrivals, consumer-stall survivor preemption, and fault retention on release failure (`crates/runtime/tests/preemption.rs`). `engine-gemma4` wires partial-envelope admission, pre-submit KV page growth/prefill-shrinking/rollback, and preemption opt-in via `PagedModelWideExecutor` (`crates/gemma4/src/paged_executor.rs`, host-qualified over `PagedBlockPool<16>`) backing `Gemma4MetalModelWideExecutor`; the [Metal device gate](../benchmarks/gemma4-metal-baseline.md#partial-envelope-device-requalification-2026-11-24) passed the synthetic pressure/replay test on M3 Max. The [later HTTP gate](../benchmarks/gemma4-metal-baseline.md#pre-quantized-requalification-and-http-kv-pressure-2026-11-28) forced real pool pressure and recovery; quantized numerical invariance remains open. |

Admission notification (`3e4dbec`) and shared batch/AR readiness (`e8e3b48`) are
host-qualified; their device requalification remains pending. Only pending device
completion retains timed polling; idle resource waits arm one-shot notifications.

The duplicate core scheduler/runtime and `ribn local` are removed. The Qwen benchmark
now uses the real AR engine. Migrated linear/GGUF/8–9-row retirement fixtures and the
nine-row AR cancellation case passed device re-execution; see the [current Qwen gate](../benchmarks/runtime-contract.md#mixed-arrival-native-qwen-gate).
Historical timings do not qualify the migrated harness.

GGUF and Gemma 4 no longer depend directly on `engine-core`; Gemma CUDA still
reaches it through `engine-nvidia`. The remaining contracts cover Qwen's backend
submission, continuation state and device weight bindings. Move them into the
Qwen/NVIDIA seam and dissolve the crate once the migrated full-model continuation,
cancellation and retirement gates pass.

## Immediate bounds and lifecycle repairs

Source audits at `093cd28` and `70e5586` found gaps that passing fixtures do not cover:

1. **Text accepted-allocation retention — repaired, host-qualified.**
   `ProcessorLimits::max_retained_bytes` bounds input/options heap capacity separately
   from payload length. Before queue insertion, reject spare capacity, chat containers,
   joint input/options overflow and stop storage that cannot fit the driver envelope.
   No normalization copy/peak is introduced. Validate model-added stops/encoded counts
   before prepared replies. Real-facade regressions failed on the original spare-capacity
   and blocked-worker options defects; host gates now cover these, exact joint bounds,
   runtime stop copies, local errors, permit return and invalid aggregate configuration.
   Decoded-text stop containers/string capacities now join that same pre-queue envelope.
   Their matcher and codec share the delivery grant; a matched stop cannot decode or
   finalize a discarded suffix, and released stop prefixes obey the delta bound.
   [Stop-boundary regressions](../benchmarks/runtime-contract.md#text-stop-ownership-repair-2026-10-22)
   exercise these gaps on the actual facade with GGUF/Gemma processors.
   This does not qualify allocator overhead, arbitrary processor workspace or process RSS.
2. **Non-AR application access.** `BatchRuntime` in `crates/batch/src/lib.rs` bounds counts
   and queued input heap capacity before admission. The BERT host gate checks spare
   capacity in all three input buffers and verifies that cancellation, rejection
   and execution return the budget independently of result retention.
   Executor contention carries a pre-check readiness registration through `step`.
   Local submission, queued cancellation, result dequeue and admission closure
   wake the driver. Host tests verify that closing one runtime leaves siblings
   usable and preserves accepted work, retained outputs and their leases.
   Pool and executor pressure permit bounded singleton bypass with a shared
   overtake limit. Host tests cover later progress, head priority and peer
   readiness before wake arming. `abandon` discards local delivery and transfers
   undelivered output leases to executor retirement without touching consumer-owned
   outputs or closing the pool. Host tests cover sibling pressure until drain.
   Explicit shutdown and consumer-result retirement are
   [fixture-qualified on CUDA](../benchmarks/encoder-qualification.md#cuda-shutdown-and-consumer-retirement-2026-11-28).
   Generic completions and typed BERT results keep storage and its lease
   inseparable. Once the consumer discards the result, it can retry retirement
   through a handle that outlives the encoder. The same gate now covers partial
   request allocation/upload failures and a sibling on a distinct stream.
   Queued cancellation settles before runnable
   selection even when the head is blocked on a sibling lease (host regression in
   `crates/batch/tests/cancellation.rs`); the terminal count bound still applies. The BERT
   sequence-limit preparation defect is repaired and [host-qualified](../benchmarks/encoder-qualification.md#host-sequence-limit-repair):
   one immutable preparation binds model geometry to the backend-owned 4096-token
   attention limit, rejecting oversized requests locally before accepting a range.
   Larger model position tables remain valid for shorter requests. The fixture
   exercises caller-driven batching; it does not establish a concurrent encoder
   application owner or downstream workspace headroom. These gates affect encoder
   exposure, not the text-only server. See the
   [non-AR contract](resource-protocol.md#non-ar-application-lifecycle).
3. **Physical release/accounting.** BERT's private request stream does not create
   cudarc tracking events after allocation, and its workspace uses checked
   retirement even on partial allocation or upload failure. This does not cover
   prepared-model bytes, pinned staging or allocator caching. Locked cudarc 0.19.9
   can lose an allocation pointer on tracking-event failure where tracking is
   enabled. Qualify the 0.19.10 pinned-allocation cleanup against the locked path
   before editing the lockfile. NVIDIA now reports `StateRelease::Deferred` while
   pending work references continuation state. Qwen waits for `Released` before
   refunding its `BytePool` reservation. The dispatcher faults after a partial
   enqueue, retains pinned slot leases through a single drain attempt, and keeps
   CUDA resources alive if the final Drop barrier fails. BERT serializes enqueue and
   retirement drain on the same encoder, waits on each submission's completion
   event, and finishes weight uploads before returning from `from_host`.
   At `8aeb8cd` on the RTX 4090, all 15 BERT CUDA fixture tests (including
   concurrent submission and consumer retirement, plus `BatchRuntime` faulting on
   partial-workspace `Uncertain`), both Qwen deferred-release/retirement device
   gates (`serves_qwen_tokens_asynchronously_matching_the_eager_path` and
   `retires_in_flight_members_without_losing_peers_or_state`), and the
   `ribn-server` CUDA HTTP gate passed. Injected failed-drain device coverage for
   Qwen partial enqueue and a hard shared-device peak claim remain open.

The 2026-10-15 audit repaired preprocessing insertion racing final-worker exit,
removed the unused charge-dropping `Completed::into_outcome` extraction, validated all
mutable BERT host parameters before CUDA initialization, and added the missing Qwen
quarantine settlement after a successful shutdown drain. Host regressions and bounded
CUDA success-path requalification passed for that audit. See
[audit qualification](../benchmarks/runtime-contract.md#audit-boundary-repairs-2026-10-15).

Qwen now normalizes model-owned numerical metadata and rejects mismatches against the
backend's declared execution profile before tokenizer/device access. `QwenCudaProfile`
owns that geometry and its numerical bits as data, and a mirror test fails if it drifts
from the compiled kernel constants; a second executable geometry still needs its own
kernel specialization. [Host preflight evidence](../benchmarks/runtime-contract.md#qwen-model-metadata-preflight-host-gate)
covers normalization/RoPE and same-width head decompositions. The actual pinned header
and affected Qwen/HTTP/BERT device gates [passed at `dc4aed0`](../benchmarks/runtime-contract.md#device-re-execution-2026-10-16-dc4aed0),
within their existing bounded reference scope—not broad-context qualification.
Qwen preparation now binds geometry, tokenizer/template, complete-artifact identity and
weight streams to one pinned GGUF source, and returns the tokenizer with its prepared
executor instead of reopening the text frontend's pathname. Host regressions cover
replacement/unlink, retained readers and independent cursors; the path-replacement test
fails on the old implementation. The selected file must remain unmodified in place
through every alias while artifact owners/readers live: this is descriptor retention,
not a copied or filesystem-enforced immutable snapshot. The staging budget now charges
every F32-materialized source at its four-bytes-per-element device footprint
instead of its encoded length, with host cases covering the mixed set, quantization and
overflow; host arithmetic is not device evidence, so no loader byte bound is claimed yet.
Device loading/retirement qualification and physical byte bounds remain separate gates.
The known long-prompt reference divergence after the eighteen-token agreed prefix is an
active baseline fidelity question, not indefinite conditional work. Classify it with
common-history distributions/state and independent task-quality evidence; do not infer
broad quality from short token equality or widen tolerances to hide disagreement. Timing
within an explicitly qualified scope can proceed; broader performance comparisons need
that scope independently justified.

Gemma executor preparation now validates the whole offered batch before decoder mutation,
retains the exact offer through submission and checks completion identity. Malformed later
rows no longer follow earlier continuation execution; logical state commits only after
all rows succeed. The initial blanket quarantine in `7abb830` incorrectly treated every
execution failure as unretired device access, permanently retaining even completed CPU
work. That policy and its retention assertions are replaced by backend-owned teardown:
execution stays faulted, but CPU and terminal-Metal resources can be destroyed. Failed
completion or sequence close retains the owner and its charges for another attempt;
defensive Drop retains the complete envelope only if cleanup fails or unwinds.
[Executor transaction and teardown qualification](../benchmarks/runtime-contract.md#gemma-executor-transaction-and-teardown-2026-10-22)
distinguishes the reproduced leak, internal-contract hardening and injected cleanup cases.

CUDA retirement now drains the associated stream, including transfer-only failure, retires
retained compute operations and explicitly closes sequence caches. Partial cache construction
is model-owned before allocating keys/values, so failed construction cleanup remains reachable
even without an admitted decoder; only one such bundle can remain pending. Retirement does
not reopen a poisoned model. The [CUDA device gate](../benchmarks/runtime-contract.md#cuda-device-requalification-2026-10-22)
now exercises partial cache construction under a restricted pool budget, idempotent cache
close and a real driver synchronization refusal during thread-local stream capture. Charges
remain held until capture ends and shutdown retry succeeds; execution stays closed. Captured
work is not executed: this is not running-kernel failure, driver OOM or failed-free evidence.
Uncertain free may correctly require permanent quarantine rather than an unsafe second free.
This is safe teardown plumbing, not an in-process device/model recovery framework.

The remaining defects/limitations do not weaken the owning contracts or block unrelated
qualified paths. The first bounded execution improvement is promoted; cross-engine
numerical qualification and remaining prefill/projection investigation remain open. Non-AR
and physical-accounting repairs gate their affected paths. Do not relabel count/payload
or post-enqueue tests as physical-release evidence.

## 4. Dynamic AR, physical execution and model-local integration

### 4b. Block storage, preparation and prefix reuse

Gemma 4 Metal already provides bounded paged storage, exact prefix reuse and
completion-safe recomputation under pressure. The remaining storage and
qualification steps here apply to Qwen and other unqualified CUDA paged paths.

1. **Bounded resident backing.** Use a bounded resident K/V arena per required backend
   layout, matching the qualified common-base reader. Charge physical arenas until safe
   retirement; maintain separate block-slot occupancy. Include private recurrent state,
   scratch, table/copy staging and retirement overlap. Qualify paged writes and table
   lifetime across all selected lanes, not just reads. Initial arena capacity is fixed
   within the load-time grant; online growth is deferred until peak/retirement evidence.
2. **Growth preparation.** Integrate physical block grants into the real AR preparation
   transaction. Reserve whole accepted ranges, settle only valid committed growth, and
   retain old continuation plus new growth after partial enqueue. Gate abandoned/invalid
   preparation, positive shortening, waits with healthy-peer progress and local rejection.
3. **Replay ownership and pressure progress.** `ribn::Engine` retains bounded prompt
   and committed generation history, protects an output-ready survivor during growth
   and gives replay priority over fresh admission. Gemma 4 Metal uses these mechanisms
   and preserves the sampling stream across replay. Qwen and other CUDA paged paths
   must demonstrate the same forward progress, local rejection of impossible demand
   and completion-safe retirement before adopting partial-envelope admission.
4. **Storage qualification with reuse disabled.** Compare real Qwen common histories with
   contiguous versus paged execution, mixed reaches/positions, tails, pressure, cancellation,
   failed enqueue and failed retirement. Demonstrate progress and capacity recovery and
   measure physical peaks, throughput and latency. Preserve the fallback outside scope.
5. **Exact reuse as a separate experiment.** Add snapshot-scoped immutable content blocks
   and selected sparse recurrent checkpoints. Require model-specific retained KV coverage
   and every hybrid component at the restore boundary; copy private recurrence and replay
   a suffix ending at the prompt's logits-producing token. Gate exact hits, partial tails,
   missing components, cancellation during restore and uncertain retirement. Size backing
   for live state plus all retained checkpoint copies and restore/copy peaks; test
   coincident boundaries, multiple retained turns and a budget that fits live sequences
   but not their checkpoints. Free checkpoint slots do not refund resident backing. Compare reuse
   off/on with equal grants, quality and traffic, including copy/retention peaks and replay
   cost. Enable only where repeated net TTFT/goodput or capacity benefit justifies retention;
   a nonbeneficial policy remains disabled rather than manufacturing a favorable workload.

Open implementation measurements: arena/block geometry, bounded history envelope,
workspace grant, victim ordering and checkpoint budget/placement. The decisions are
bounded resident backing, recomputation first and optional exact reuse—not a universal
continuation framework or cost vector.

Recorded hybrid geometry: 149.6 MiB recurrence per sequence, 16.8 MiB KV at 257-token
reach and 275 MiB KV at 4096. Three private recurrent copies plus one checkpoint exceed
500 MiB before KV. Dense snapshots and blanket short-request concurrency claims are
unjustified. Start with no reuse and a few selected completed boundaries; only compare
more elaborate overlap-aware retention when traces expose useful partial matches.

### 4c. Eviction and preemption

Gemma 4 Metal evicts unreferenced prefix pages before the engine considers live
recomputation. The resident arena remains allocated. The host and Metal pressure
gates under [completed foundations](#completed-foundations) cover survivor progress,
preempted cancellation, replay and recovery. The updated host tests also cover
sampling continuity and a pool blocked by output credits.

For Qwen/CUDA, qualify the physical release, all-active pressure, stalled-consumer
progress, aged readmission and replay contract with each backend's real continuation
layout. Revisit swap or tiered caching only after measuring replay and retention costs.

### 4d. Scheduling with real costs

**Make physical batches real before rewriting scheduling policy.**
The AR engine offers aggregate work. The qualified Gemma CUDA executor
shares physical model work; the fallback still serializes sequences.
Keep backend-owned physical lanes with exact sequence/state mapping and
whole-offer resource grants, and preserve the CPU/single-row oracles.

Compare physically packed/ragged decode, prefill and separated mixed
phases under identical logical offers. Track true batched rows/tokens,
fallback, transfer and kernel/host costs, pressure, queue age and
latency-objective goodput. Preserve continuation state and failure retirement.
Use the [numerical contract](inference-engine-design.md#qualification-and-current-evidence)
to distinguish arithmetic-preserving changes from reordered execution.
Do not pad to maximum context merely to batch.

Use [settled model-work counters](../benchmarks/runtime-contract.md#settled-model-work-across-qwen-and-gemma)
and request timing on Qwen and Gemma to distinguish physical sharing from
logical batching. On the initial mixed probe CUDA shares no prefill tokens
on either default path, while Gemma Metal shares both phases. Keep
an isolated prompt, mixed traffic with live decode peers, and overload
recovery in the comparison. Pair counters with device traces when
measuring padding, failed work, transfer or enqueue delays; a settled
receipt deliberately excludes them.

Do not widen logical offers on the current CUDA lanes. The [two-model
width-isolation gate](../benchmarks/runtime-contract.md#wider-offers-without-wider-cuda-forwards)
reduces isolated prefill submissions from nine to two, but physical
forwards do not change, first content barely moves, and a late peer waits
roughly 0.81 s longer on Qwen and 0.30 s longer on Gemma.

The [exact-fit compact projection gate](../benchmarks/qwen-prefill-qualification.md#exact-fit-compact-projection-widths)
removes 38–70% of Qwen's compact projection columns without changing the
checked bits, but cuts native drain by less than 0.5%. The rest of the
stack remains padded; this does not measure the cost of all padding.

Lower the number of full model forwards, not just the width of one
projection. [Gemma CUDA W32](../benchmarks/gemma4-cuda-baseline.md#exact-32-row-cuda-prefill)
cuts isolated first content from 175–177 ms to 105 ms by reducing nine
forwards to five; the offer-only control stays at nine. The late peer is
slower than default, and common-history logits change. Qualify that numerical
change against the independent reference and rerun matched load before any
selection change. In the [Qwen full-stack HTTP gate](../benchmarks/qwen-prefill-qualification.md#full-stack-exact-fit-over-http),
exact fit cuts drain 10–11% under the same offer policy at 2.5 offers/s,
but still meets both deadlines on only 3/32 matched requests. Wider lone
prefill offers reach 4/32 and add about 42 ms to the late peer versus exact
at the original cap. Both preserve the tested responses and disconnect
recovery; llama.cpp meets 31/32 deadlines. Keep both variants detached.

The [Qwen attribution trace](../benchmarks/qwen-prefill-qualification.md#http-cost-attribution-and-a-whole-forward-control)
observes 22.10 s of CUDA activity on exact versus 7.87 s on llama.cpp, on
matched endpoint work. The isolated libllama forward is faster at fixed
offer caps where output matches, but changes one 640-token prompt's output
at caps 16 and 128. The [mixed-offer replay](../benchmarks/qwen-prefill-qualification.md#recorded-mixed-offers-through-libllama)
matches all 374 sampled IDs with both slot mappings and in isolation.
Libllama takes 24–37% less host-visible step time despite splitting every
mixed offer; slot order changes the physical split count. Whole-slot reuse
preserves both tested rows' logits. A split-offer abort leaves both sequences
partially advanced.

The [detached external executor](../benchmarks/qwen-prefill-qualification.md#detached-libllama-executor-through-ribn-http)
runs under the same Rust owner and raises matched joint passes from 3/32 to
13/32 at the original cap; llama.cpp still passes 31/32. The adapter preserves
the near-4K stop, disconnect recovery and the tested overload retry. It
reproduces the 640-token output change in the late-pair fixture. The injected
split failure is never published as a completed offer; a denied drain leaves
the context quarantined. The [supervised child](../benchmarks/qwen-prefill-qualification.md#supervised-libllama-child-process)
contains an injected process abort and a missing reply at the HTTP boundary,
without changing the 13/32 matched deadline result in two normal runs. A
child exit is not a GPU recovery guarantee. Keep it detached.

The [640-token numerical check](../benchmarks/qwen-prefill-qualification.md#640-token-continuation-against-stock-and-cpu-arithmetic)
finds a third output from stock HTTP, matching the stock-shaped CUDA call
and CPU FP32 projection reference at that partition. The fourth-token
ranking changes with partition even in the CPU FP32 reference. Keep it as
a shape-sensitive check, not a requirement to reproduce the exact-fit's
backticks or a waiver of broader quality and stop parity.

[Matched shape tracing](../benchmarks/qwen-prefill-qualification.md#logical-offer-and-physical-split-attribution)
finds similar logical call counts (278 versus 262) but 515 prefill-bearing
sub-batches on the child versus 38 on stock. Observed CUDA activity is 15.63
versus 7.87 s. The child already co-locates more decode inputs across
sequences. [Lone-prefill width 64](../benchmarks/qwen-prefill-qualification.md#wider-lone-prefill-with-the-supervised-child)
keeps mixed offers capped at 16 and lifts matched passes from 13/32 to
19/32 in both arm orders. Physical sub-batches fall from 648–652 to 475.
It preserves the tested peer and overload recovery outputs, but changes
the 640-token continuation and stops after two tokens on the near-4K
probe. Control reaches eight but also misses the archived text. The
[near-4K capture and replay](../benchmarks/qwen-prefill-qualification.md#near-4k-offer-and-slot-replay)
reproduces its two first-token choices exactly without HTTP. It finds
slot-dependent `1+15` splits in the first 62 nominally width-16 spans on
control but only five on wide. Solo projections of both plans recover
the stock first token; uniform solo width 64 still changes it. The earlier
short stop did not recur and remains unqualified. Keep wide detached.
[Equal-width lowering](../benchmarks/qwen-prefill-qualification.md#equal-width-groups-inside-the-supervised-child)
keeps the original offers and removes the `1+15` cuts. At cap 16 it
raises matched deadline passes from 13/32 to 15/32, but the live near-4K
request stops after two tokens even though its first visible piece matches
stock. The [matched-history second-token probe](../benchmarks/qwen-prefill-qualification.md#near-4k-second-token-stop-with-matched-history)
reproduces that stop twice and bitwise in replay. Grouped and isolated
width 16 have identical logits after token 430 and select end ID 248046;
stock-shaped computes token 264 instead. The stop does not require peers
or HTTP. A [fixed-context width sweep](../benchmarks/qwen-prefill-qualification.md#physical-width-at-fixed-context-geometry)
finds only width 512 reproduces the tested stock logits and near-4K
response. Eight direct calls and two stock-shaped calls agree with the
same eight physical spans. Width 64 also loses F1 on one of six long-QA
cases. The [225 W HTTP shape gate](../benchmarks/qwen-prefill-qualification.md#stock-shaped-prefill-through-the-http-owner-at-225-w)
keeps all eight physical spans and matches the stock near-4K stop while
an overlapping peer completes. The trace shows a longer maximum peer
gap, and the canceled prompt never reaches device prefill on this arm.
In the [first 225 W arrival order](../benchmarks/qwen-prefill-qualification.md#matched-arrivals-at-225-w-first-order),
stock-shaped prefill meets both deadlines on 32/32 matched requests vs
30/32 for stock llama.cpp and 10/32 for the legacy child. Stock has faster
p95 first content, with two late 64-token completions. A separate
[both-order 450 W matrix](../benchmarks/qwen-prefill-qualification.md#matched-arrivals-at-450-w-both-orders)
finds 32/32 vs 31/32 vs 13/32 at matched work. Drain ties stock and
stock's one miss is just 1–3 ms late. This closes the gap on the short
Qwen3.8 trace, not a general win or a Qwen4 result. The
[uninstrumented 450 W peer check](../benchmarks/qwen-prefill-qualification.md#peer-latency-quality-and-pressure-at-450-w)
preserves the tested stock stops, six QA outputs, and overload recovery,
but max gap on the stream overlapping near-4K prefill grows 54→165 ms
against the legacy child; during overload it grows 57→103 ms. A
[separate stock HTTP peer comparison](../benchmarks/qwen-prefill-qualification.md#stock-http-peer-comparison-and-host-scopes-at-450-w)
finds two ~570–587 ms pauses on stock vs seven ~161–166 ms pauses on the
stock-shaped child. Stock changes the long continuation under overlap;
the child preserves it. No output-matched rank or CUDA time attribution.
[Buffered child receipts](../benchmarks/qwen-prefill-qualification.md#child-settlement-timing-at-450-w)
measure 57–61 ms in explicit completion wait after each full-width
prefill vendor return, versus under 0.4 ms from child reply to next peer
command. It is not IPC overhead or evidence that the fence is redundant.
Keep the pilot detached. Preserve output and settlement if exploring
better overlap, and measure gap frequency and maximum. The [isolated
post-submit cancellation probe](../benchmarks/qwen-prefill-qualification.md#disconnect-after-prefill-submission-at-450-w)
counts one submitted 512-token prefix, no canceled usage and a matching
same-slot retry. Zero active requests precedes the retry's vendor entry
by 56 ms; it is not device-retirement evidence. Concurrent cancellation,
residency and device faults remain separate gates. Do not change the
stop policy to fit this prompt. Before selection,
qualify idle-child death notification and coordinate device replacement;
preserve immutable artifact, residency and fault-retirement guarantees.
Test native same-offer decode grouping separately with physical sharing
receipts. No new scheduling abstraction is needed.

Compare replay aging and measured-time versus token budgets once the
physical costs are understood. Depth-two initially overlaps independent
sequences with separate immutable staging, metadata, workspace, outputs
and completion owners. Same-sequence work-ahead, graphs and speculation
need their own qualified state dependencies.

### 4e. Model-local integration and composition

For Gemma 4 E4B text, keep the model-local processor, independent CPU
oracle and qualified fallbacks. Exercise the sampling path under test:
[CUDA](../crates/ribn-cuda/src/runner.rs) can use device greedy selection,
but stochastic, grammar-masked and logprob rows use the
[shared host sampler](../crates/ribn-core/src/runner.rs). Retain historical
experiment data in [Gemma CUDA](../benchmarks/gemma4-cuda-baseline.md),
[Metal](../benchmarks/gemma4-metal-baseline.md) and
[model reference](../benchmarks/gemma4-reference/README.md).

Native and externally prepared physical executors must both preserve
the same Rust owner for admission, mutable state, submission, outputs,
cancellation and fallible device retirement. Pin compiler/artifact,
dynamic shapes, numerical scope and cold startup. Judge compiled
programs on quality, serving economics, integration speed and
maintenance, not just stock Python forward timing. Keep model
semantics/model-specific kernels local; no universal graph ABI.

Historical Gemma VLM reference and CPU vision results are not serving support:
the strict full-checkpoint numerical gate remains unresolved,
including normalization differences. Qualify numerical policy,
feature lifetime, media processor, shared workspace and complete
handoff before multimodal serving. A future encoder must separately qualify input-byte bounds,
readiness and shutdown.

## 5. Minimal serving, then wider systems

The bounded loopback HTTP adapter, text facade, shared AR owner,
cancellation and shutdown paths already exist and have host/
bounded CUDA qualification. [Serving](serving.md) owns the current
protocol and limits. Broader exposure, sampling/model breadth and
competitive SLO results remain unqualified. Do not add a second
frontend scheduler; instead measure real model-wide execution
through the existing text/HTTP owner alongside matched quality/
pressure baselines. Native Python bindings must reuse that same
execution lifecycle. Non-local use needs a separate security policy.

### First competitive acceptance matrix

Use the [audited endpoint runner](../benchmarks/README.md#audited-endpoint-runner)
and incumbent-native cross-checks.
Pin revisions, artifacts/tokenizer, numerical policy, device/software, protocol fields,
warmup and objectives. Compare identical artifacts where supported; otherwise report
quality-matched configurations as a separate comparison, never an equal-artifact ratio.

| Workload | Required evidence |
| --- | --- |
| Mixed short/balanced/prefill-heavy/decode-heavy/long-context arrivals and load sweeps | TTFT/ITL/E2E tails, SLO goodput, queue age/fairness, overload/failure/cancellation, host/device cost |
| Tight grant with cancellations, long reaches and stalled consumers | Positive progress, safe retirement, physical peak and recovery; no logical-byte proxy for device residency |
| Cold/warm shared-prefix, multi-turn continuation and branching/tool-delay traces | Actual computed/cached tokens, cache/copy peaks, replay, completed-job latency/throughput per device; client owns orchestration |
| Lane/policy/graph/overlap variants off versus on | Common-history numerical evidence, matched repeats, capacity/quality/SLO costs and qualified fallback |

Structural synthetic traces test load and prefix patterns; content-real cases are required
for speculative acceptance, MoE routing and output quality. Separate steady-state execution
from loading/warmup and network/tokenization from native diagnostics. Current eight-request
smoke traces do not satisfy this matrix. Report unsupported scope and competitor startup
failures explicitly rather than interpreting them as a Ribn win. No SOTA claim until matched
representative results establish it.

Complement open-loop sweeps with qualified closed-loop agent cohorts. Preserve
inter-turn delays, shared versus unique prefixes, output-length skew and
branching while recording which input tokens were actually computed versus
reused. Report both session progress and per-replica interactivity/throughput;
prerecorded future turns do not demonstrate agent task success. See
[agent-session methodology](../benchmarks/README.md#agent-session-workload-qualification).
This expands evidence, not the dependencies for the first matched endpoint baseline.

A materially different backend, real collectives/sharding and disaggregated transfer have
independent gates. External systems own fleet allocation. Do not make single-device use
traverse serialization or distributed-worker layers.

### Conditional multi-replica placement

This is **not** on the current serving, paging or single-device optimization
critical path. Revisit once matched single-replica measurements and a real
multi-replica demand expose routing/cache losses. External infrastructure owns
resource leases and fleet scaling; Ribn's optional inference-aware deployment
layer can own model-specific placement.

1. Establish backend/replica-local cache validity, exact snapshot/tenant isolation,
   bounded load/cache telemetry, fault and stale-report behavior. Advisory client
   session IDs never authorize reuse; actual valid prefix coverage decides hits.
2. On fixed multi-replica hardware compare random, load-only, fixed affinity and
   cache-plus-load policies under identical closed-loop and open-loop traces.
   Include long/short context skew, hot/concurrently branched sessions, cache
   pressure, cold replicas, scale-out and restart. Distinguish recomputation
   avoidance from queue-induced tail regression and relocation cost.
3. Qualify placement by p95/p99 TTFT/ITL/E2E, session and replica fairness,
   completed jobs/device-time, memory/transfer overhead, overload recovery and
   consistent correctness on cache misses/evictions/restarts. Keep stale metadata
   advisory, not authoritative for continuation. Show repeated net gain beyond
   run variability and no extra local-path dependency before promotion.

No router API, multi-node KV transfer, global cache index or general scheduler
framework is selected before this evidence. Consult the
[inference placement boundary](inference-engine-design.md#multi-replica-inference-placement-conditional).

## 6. Training integration, then execution

Start with coherent trainer-to-rollout publication and Python tensor/result interchange.
Drain-and-replace precedes overlapping snapshots; overlap requires explicit extra capacity
and cache compatibility. Never expose optimizer-mutating weights to inference.

A reference-backed forward/backward/update experiment decides useful shared mathematics.
Training owns gradients, activations, autograd and optimizer scheduling; checkpoint recovery
and distributed training need separate qualification. Training is not an AR scheduling mode.

## Conditional work and known non-promotions

- **Qwen3.8 GDN scan:** opt-in while full-model error `1.10e-2` exceeds `5.0e-3`. Compare captured
  common-history state against higher precision; no tolerance widening from baseline error.
- **Decode subgroups:** bounded device cases passed, but matched mixed traces showed no
  benefit and zero SLO goodput. Promotion also needs failed-drain evidence: no uncertain
  pinned-slot reuse and exactly-once recycling after proven drain. See [qualification](../benchmarks/runtime-contract.md#compatible-decode-subgroup-candidate).
- **Synchronous CUDA PLE:** replacing the projection readback and per-layer uploads with
  device combines [failed its predeclared 3% prefill gate](../benchmarks/gemma4-cuda-baseline.md#synchronous-device-ple-experiment-2026-10-22).
  The candidate preserved all 12 captured full rows, but 64-token prefill improved only
  0.16% and decode was 0.29% slower. All candidate code was reverted; this does not qualify
  a device-resident variant or isolate the original round trip's standalone cost.
- **Metal intermediate-prefill heads:** eliding discarded heads preserved all captured
  logits but [failed its 3% runtime prefill gate](../benchmarks/gemma4-metal-baseline.md#intermediate-prefill-output-head-elision-2026-10-22):
  64/129-token TTFT improved only 1.82%/0.94%. Candidate APIs, code and test changes were
  reverted. This does not measure CUDA head cost or justify changing the chunk policy.
- **Kernel losers:** do not repeat four rows per warp, shared IQ4 codebook or pre-elimination
  decayed keys without new evidence. Keep qualified small-M fallback while scaling work runs.
- **CPU SIMD (`fearless_simd`):** no current serving hot path. Revisit only if the CPU
  oracle or CPU serving becomes performance-relevant; preserve per-dot accumulation
  order when accelerating independent rows or columns.
- **Approximate hybrid replay:** recent suffix-replay research changes numerical/quality
  semantics. Outside initial production work; any experiment needs explicit policy/cache
  identity and independent task-level acceptance, not an exact-cache label.
- **Speculation:** select a concrete draft/verify backend only after target commitment,
  hybrid rollback, output/usage and sampling-state contracts qualify. Compare
  target-conditioned, learned and simpler drafters on content-real cohorts before
  selecting a training strategy. Measure whole-round net goodput with weights,
  intermediate/state/scratch charged; allow drafting to be disabled. Once draft/verify
  exists, compare fixed-length, adaptive-length and confidence-ranked GPU allocation
  within a CPU-reserved verification budget, including confidence calibration, accepted
  tokens, total work, latency and SLO goodput. This is a later candidate, not an immediate
  milestone or evidence of distribution-preserving sampling. Exact token-ID
  training traces require explicit content authority and snapshot/processor provenance.
- **FP8 inference path (CUDA):** integrated opt-in, NOT default —
  quality gate failed. Plain `cublasGemmEx` FP8 returns
  `NOT_SUPPORTED` on sm89; cuBLASLt scaled FP8 matmul
  (`CUDA_R_8F_E4M3` × `CUDA_R_8F_E4M3` → f32, internal heuristic
  selection — the CUDA 13.3 heuristic-query API returns
  `NOT_SUPPORTED` for these shapes even where the matmul itself
  succeeds) runs ~1.9x the bf16 GemmEx path at Gemma 4 shapes on the
  RTX 4090 (rows32 K2560 N10240: 0.013 vs 0.025 ms; rows32 vocab:
  0.802 vs 1.557 ms; rows256: 0.048 vs 0.090 ms; rows1024 K10240:
  0.176 vs 0.324 ms; standalone `/tmp/fp8ltbench.cu`). Implementation
  (`--quantize-fp8`, default off): bf16 weights are lazily quantized
  to FP8 e4m3 per output channel on first `linear` use (device-side,
  cached per buffer, bf16 originals retained for embedding/fallback);
  activations are quantized per token row by `quantize_act_fp8`;
  the matmul runs scalar-unit-scale cuBLASLt (cached desc/layouts per
  shape via cudarc `cublaslt` sys bindings) with per-channel/per-row
  scales applied by an `fp8_post_scale` epilogue kernel — `OUTER_VEC_32F`
  scale modes measured ~8x slower in-server (36.2 vs 7.0 ms/step for
  the matmul bracket) and return `INVALID_VALUE` for these layouts in
  the standalone bench (`/tmp/fp8vecbench.cu`); bf16 hand/cuBLAS
  fallback on `NOT_SUPPORTED`. Measured on the 4090 at `0a1e54a`:
  decode-only probe c32 ITL 12.6 ms (bf16 16.5); mixed-load c32
  100.77 req/s TTFT 38.3 ms ITL 15.3 ms (bf16 43.20 / 130.9 / 44.4);
  c1 6.75 req/s TTFT 20.1 ITL 11.8 (bf16 6.88 / 22.4 / 11.7). Gate0
  quality vs bf16 vLLM baseline FAILS the predeclared 0-loss
  criterion: 8 losses @c1, 5 @c32 (8 vs bf16 ribn @c32; coherent
  near-tie flips, no garbage) — artifacts `ribn-c{1,32}-fp8`,
  `quality-c{1,32}-fp8{,-vs-bf16}`. FP8 stays opt-in; revisit only
  with a finer quantization scheme (e.g. group scales) requalified
  against the same gate.
- **Lossy state and host tiers:** try FP8/other supported continuation
  encodings only after exact-cache and physical accounting gates, with independently qualified
  full-model quality. CPU/remote cache tiers are optional, evaluated against
  recompute/retention for tail benefit under pressure including transfer/retirement
  overhead; no universal cache hierarchy is required.
- **Reproducibility:** qualify optional batch-invariant execution independently of ordinary
  numerical correctness; keyed reproducible sampling additionally needs a usable sampling
  path. Specify supported batch shapes/orderings and speculation settings and report cost.
- **Text access:** thinking controls, thread-affine construction and offline-window throughput
  remain conditional. For richer tool/protocol operations, qualify structural token
  provenance versus literal markers and incremental parsing across token, UTF-8 and JSON
  argument boundaries. Keep this in model-owned processors above token scheduling; Recipe
  is a reference, not a processor replacement. These features do not justify replacing the
  owned facade or raising buffers without boundedness/progress evidence.
- **Research/reference backend:** evaluate when a concrete integration needs it, not as a
  parallel universal implementation backlog. Research sources/limits live in the
  [target design](inference-engine-design.md#research-basis).

## Required checks

Use the [maintainer verification guide](README.md#verification) and the affected
qualification gates above.
