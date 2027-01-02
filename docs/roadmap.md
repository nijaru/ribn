# Engineering roadmap

## Current execution order

**Sprint 6: competitive single-node inference.** Establish how much useful
work one NVIDIA GPU can sustain within quality and latency limits. Keep a
standalone Rust program moving alongside it. The engine need not migrate
to a new tensor API, and the framework need not load a checkpoint.

| Outcome | Verified boundary | What would close the gap |
| --- | --- | --- |
| Write numerical programs in Rust | [Full scoring](../examples/tensor-cpu/README.md#shared-computation) shares math across CPU and fixed CUDA fixtures. CPU retrieval also works with bounded score storage. | Reuse the retrieval computation on another device without exposing temporary buffers to the application. |
| Author a model | [Dense and routed controls](tensor-tradeoffs.md#what-should-the-two-callers-share) cover retained values and independent expert arithmetic on synthetic inputs. | Compare a framework-authored block with its native implementation inside a real model, including storage, accuracy and integration effort. |
| Run locally or serve | [Rust, CLI and HTTP](serving.md) share execution. Protocol support varies by model. | Pass [first-run and real-client checks](#product-acceptance) on each claimed configuration. |
| Serve concurrent traffic | In the [Gemma comparison](../benchmarks/gemma4-cuda-serving.md#sustained-interference-after-projection-staging-2026-12-29) at 72 offers/s, Ribn passed 3,024/3,072 vs vLLM's 2,894, but lost 12 individual QA scores. | Repeat with quality parity, independent client headroom and a second architecture. No capacity or overall win claimed. |
| Recover under load | [Pressure and shutdown](../benchmarks/README.md#shutdown-under-load) reconcile publications and final grants in bounded runs. | Show steady memory, fair progress and recovery through repeated long load cycles, including stalled clients and failed submissions. |

### Next decisions

1. **Engine: qualify paired continuation before enabling it.** One
   [shared snapshot](../benchmarks/README.md#restoring-a-snapshot-alongside-decode)
   met both deadlines on 12/16 pairs at 768 and 8/16 at 1,024, versus
   0/16 off. Only slot 1 restored. Reverse grant placement and check
   both widths with the turnover auditor. Then branch two independent
   suffixes from one image and replace it with a branch still live.
   Require cold-equivalent full rows, namespace and stale-key rejection,
   bounded storage, cancellation, failure and complete retirement.
   Keep one charged image, solo saves and the shipped single-lane guard
   until these pass. Neither width wins [across histories](../benchmarks/README.md#mixed-continuation-economics).
2. **Framework: test bounded retrieval on CUDA.** Match the
   [CPU caller](../examples/tensor-cpu/README.md#retrieve-the-best-match-without-retaining-all-scores)
   across batch and tile sizes, offset views, ties and partial tiles.
   Retain the first result while reusing workspace. Measure peak temporary
   bytes and complete latency against full scores plus reduction. Keep
   top-1 reduction on device; report preparation, transfer and readback.
   Separate [sensitive reductions](tensor-tradeoffs.md#when-does-the-scalar-oracle-stop-deciding-correctness)
   from well-separated winners. Compare with [PyTorch](../benchmarks/tensor_scores.py)
   on equivalent math before claiming an advantage. Keep bindings private.
3. **Capacity: repeat the [mixed QA sweep](../benchmarks/README.md#gemma-qa-mixed-sweep)**
   alongside both changes. Compare isolated classes with the same offers
   interleaved. Freeze quality, first content, streaming gaps, completion
   and failure objectives by class. Count refusals. At 80/s only the
   vLLM client saturated; repeat with spare clients before inferring
   server capacity. Resolve paired losses, cross-check SGLang and repeat
   on a distinct runner strategy. Report the highest sustained rate
   meeting every class's objectives, not just aggregate throughput.

### Decision milestones

- **Execution.** Shorten mixed runner calls before changing scheduling.
  At 48/s [9–16 ongoing streams](../benchmarks/gemma4-cuda-serving.md#runner-profile-at-48s)
  accounted for 43.7 of 64.3 runner seconds. At 72/s
  [all-row FFN](../benchmarks/gemma4-cuda-serving.md#wide-mixed-replay-and-batch-sensitivity-2026-12-29)
  took 11.76 of 28.54 event ms per wide call. Test fusion or dispatch
  against both frozen replays, CPU distributions and live QA. Splitting
  work changed decisions; [suffix width alone](../benchmarks/gemma4-cuda-serving.md#prefix-construction-versus-suffix-width-2026-12-31)
  reproduced two losses. Do not pad rows to force graph reuse.
- **Recovery.** Repeat [lane turnover](../benchmarks/README.md#lane-turnover-during-continuation)
  and [transport pressure](../benchmarks/README.md#tcp-pressure) through
  overload and drain. Separate queue age from execution and permit return
  from physical reclamation. Readiness needs spare connections. Keep the
  [retirement contract](resource-protocol.md#state-and-settlement) on
  reorder, cancellation and worker failure.
- **Authoring.** After the second device result, use the gated residual
  as a second independent caller of any proposed storage abstraction.
  Compare the portable and native regions with retained intermediates
  and a real checkpoint. Measure what a model author no longer has to
  implement. Keep packed layouts and model-specific precision local.
- **Apple development and local use.** Maintain existing Metal regressions.
  Run the [same scoring function](tensor-design.md#what-should-be-portable)
  on Metal, then separately check installation, local generation,
  cancellation and memory on a Mac. Neither gate implies the other.
  Distributed placement and training remain conditional.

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

## Qualification gates

### Model-local integration and composition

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

### Product acceptance

Test each claimed serving configuration through a real client. These checks complement the performance matrix; they don't
block first-block parity or require a new frontend.

- **Client compatibility:** Pin one unmodified coding client and its provider
  configuration. Stream a tool call, return its result, repeat, then cancel
  mid-stream and start another turn. Check call IDs, arguments, reasoning
  boundaries, terminal events and token accounting. Run an ordinary text
  conversation too. Report support by model and protocol, not route presence.
- **First run:** From a clean supported host with a local checkpoint, follow
  the public instructions through CLI generation and an SDK request. Record
  setup time separately from load and first-token latency. Require no internal
  tuning flags. Show resolved limits and test an actionable failure for a
  missing shard or oversized request.
- **Next model:** Record time to first correct output separately from time to
  competitive serving. Check a compatible checkpoint without code changes and
  explain any shared runtime changes a new architecture needs. Run the same
  client checks for the capabilities claimed.
- **Sustained service:** Repeat the mixed-load and cancellation cases across
  warmup, steady load and drain. Verify bounded memory, queue recovery and
  stable output quality. Report the run duration and failures.

### Model controls

- **Gemma 4 E4B BF16:** use the [eight histories](../benchmarks/gemma4-cuda-serving.md#fixed-projections-with-bf16-kv-2026-12-20)
  for batch-stability changes. Require stable rows, CPU winners and
  KL below 0.001 before timing that path. Keep [live quality and repeatability](../benchmarks/gemma4-cuda-serving.md#deciding-a-serving-change-2026-12-19)
  separate. The [fused staging variant](../benchmarks/gemma4-cuda-serving.md#full-block-attention-with-fused-staging-2026-12-19)
  failed live quality despite faster replay.
- **Packed Qwen4:** retain the [width-one control](../benchmarks/qwen4-qualification.md#width-one-projection-qualification)
  and compare identical [prefill splits](../benchmarks/qwen4-qualification.md#separate-prefill-calls).
  Require complete [hybrid state](resource-protocol.md#hybrid-state-and-placement)
  on reuse. Keep one dense 2,048 lane by default. [Paired decode](inference-engine-design.md#two-lane-qwen4-design-test)
  shares work; mixed prompt and decode still serialize. The RTX 4090
  GGUF results qualify neither BF16 nor FP8 Qwen4-35B-A3B.
- **New architectures:** name the assumption under test. Record processor,
  loader and backend reuse and any change to shared contracts. Test a
  [non-generating caller](inference-engine-design.md#what-two-workloads-actually-share)
  before extracting common scheduling machinery.

### Glimmer qualification controls

1. **Recheck the user-visible bottleneck with grouped prefill.**
   The [integrated decoder](../benchmarks/glimmer-serving.md#integrated-grouped-prefill)
   halved warm raw 1,064+1 and 1,800+1 latency versus split FP16 in
   both orders. The smaller margin was only 5.2 ms. At 2,047+1 the
   gain was 1.94×, and incremental decode lost up to 1.44%. Measure
   complete mixed chats on the new baseline before selecting more
   kernel work. Separate time to first visible answer, active gaps,
   hidden generation and peer queue time. Keep fixed arrival and
   output-triggered pressure results distinct. Do not pursue another
   small prefill gain at the expense of decode.

   Keep [strict replay and correction adjudication](../benchmarks/glimmer-reference.md#adjudicating-long-prefill-corrections)
   separate. The [integrated correction](../benchmarks/glimmer-reference.md#integrated-long-prefill-correction)
   failed historical long replay but improved every miss against F64.
   Require finite error <1e-3 on both full fixtures and identical
   greedy choices. Preserve the short replay, physical KV, 2,048+2,
   admission, cancellation and pressure gates. No silent rebaseline
   or per-prompt switches. Keep [shorter sums](../benchmarks/glimmer-reference.md#cost-of-the-accurate-control)
   as an accuracy control, not a timing denominator.
2. **Keep speculation test-only.** The [four-column resident pair](../benchmarks/glimmer-serving.md#four-column-resident-rounds)
   reached ~26 ms/round but missed 1.5× on a fresh 69-round chat.
   Score-based forks needed 66 rounds before tree overhead. [Longer
   assistant blocks](../benchmarks/glimmer-serving.md#longer-assistant-blocks-same-three-proposals)
   cost more than they saved and failed the residual gate. Keep the
   four-row assistant and selector. Reopen for a materially cheaper
   verifier or better proposals, not per-prompt tuning. Require ≥1.5×
   complete generation throughput including drafting on fresh chat,
   code and retrieval, full finite logits, greedy agreement, physical KV
   and suffix recovery before extending the one-token receipt. Check
   visible latency, cancellation, drain and memory before exposure.
3. **Keep one Glimmer lane as the control.** At 1,064 cached
   positions a solo call took 20.29 ms; a separate CUPTI run measured
   16.1 ms of non-head projection activity. That suggests only about
   1.26× even if all other work disappeared, not a measured bound. Revisit
   graphs, sampling or lane count when a new measured bottleneck warrants
   it, with varied arrivals and active-stream controls.

**Precision policy.** No approximate serving mode is approved. Before
considering one, freeze a same-GGUF evaluation: at least 100 held-out
prompts spanning 193–256, 512, 1,064 and 1,800 tokens, 128 teacher-forced
steps each. Proposed per-length limits: finite logits, mean KL(reference
to candidate) ≤1e-4 nats/token, p99 ≤1e-3 and ≥99.5% greedy agreement.
Also require at least 500 paired scored tasks across reasoning, code,
retrieval and structured answers, counting truncations as failures;
one-sided 95% upper bound on accuracy loss ≤1 percentage point and no
new malformed answers. These gates would support an opt-in decision,
not reference equivalence.

## Conditional work and known non-promotions

- **Keep stock admission and scheduling.** [Changing arrival order](../benchmarks/README.md#class-order-and-arrival-timing)
  changed rejection streaks. [Shorter steps](../benchmarks/README.md#prefill-step-budgets)
  and [reserving short prompts](../benchmarks/README.md#short-peer-fit-boundary)
  did not consistently help. Reopen with measured class-level gains.
- **Keep mixed vendor calls direct.** [Graph updates](../benchmarks/gemma4-cuda-serving.md#can-a-mixed-graph-follow-the-next-batch)
  accepted 83/516 transitions and increased time 4.58%. Perfect same-plan
  hits saved 2.41%. Keep the [one slot-bound solo graph](../benchmarks/qwen4-execution.md#solo-graph-lifetime-under-interruption).
  Skipping [greedy feedback](../benchmarks/README.md#greedy-feedback-between-decode-steps)
  at the existing fence saved under 1.3%. Reopen chaining for demonstrated
  overlap or fewer complete target rounds.
- **Speculation stays test-only.** Preserve [partial settlement](resource-protocol.md#host-rejection-control),
  rollback, sampling state, bounded delivery and cancellation. Charge
  draft, verification, rejected work and recovery against full rounds.
- **Gemma CUDA FP8:** opt-in only. At [aea4bbe](qualification-history.md#cuda-fp8-control-at-aea4bbe) the faster c32 path
  lost five questions against BF16 vLLM, c1 lost eight. Requalify a
  different scaling scheme against the same zero-loss gate.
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
- **Rejected kernels:** do not repeat four rows per warp, shared IQ4 codebook or pre-elimination
  decayed keys without new evidence. Keep qualified small-M fallback while scaling work runs.
- **CPU SIMD (`fearless_simd`):** no current serving hot path. Revisit only if the CPU
  oracle or CPU serving becomes performance-relevant; preserve per-dot accumulation
  order when accelerating independent rows or columns.
- **Approximate hybrid replay:** recent suffix-replay research changes numerical/quality
  semantics. Outside initial production work; any experiment needs explicit policy/cache
  identity and independent task-level acceptance, not an exact-cache label.
- **Lossy state and host tiers:** try FP8/other supported continuation
  encodings only after exact-cache and physical accounting gates, with independently qualified
  full-model quality. CPU/remote cache tiers are optional, evaluated against
  recompute/retention for tail benefit under pressure including transfer/retirement
  overhead; no universal cache hierarchy is required.
- **Reproducibility:** qualify optional batch-invariant execution independently of ordinary
  numerical correctness; keyed reproducible sampling additionally needs a usable sampling
  path. Specify supported batch shapes/orderings and speculation settings and report cost.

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

### Training (conditional)

Neither product needs training to ship. If a trainer needs to publish
weights for rollouts, start with coherent publication and result interchange.
Drain-and-replace precedes overlapping snapshots; overlap requires explicit extra capacity
and cache compatibility. Never expose optimizer-mutating weights to inference.

A reference-backed forward/backward/update experiment decides useful shared mathematics.
Training owns gradients, activations, autograd and optimizer scheduling; checkpoint recovery
and distributed training need separate qualification. Training is not an AR scheduling mode.

## Required checks

Use the [maintainer verification guide](README.md#verification) and the affected
qualification gates above.
