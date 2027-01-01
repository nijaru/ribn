# Engineering roadmap

[Target design](inference-engine-design.md) owns product direction and architecture;
[resource protocol](resource-protocol.md) owns execution/resource ownership;
[architecture](architecture.md) maps current code. This document owns delivery order,
open implementation choices and acceptance gates. All v0 interfaces may change.

## Current execution order

**Active: [Sprint 6 — competitive inference](#decision-milestones).**
The shared engine is the priority. Aim for state-of-the-art sustained
serving and local inference, judged against the [competitive matrix](#first-competitive-acceptance-matrix)
and [product gates](#product-acceptance). Gemma BF16 exercises paged
batching, packed Qwen4 tests hybrid state and paired decode, and Glimmer
tests dense execution and structural chat. None defines the engine.

### Next decisions

**Next: test restoring one complete snapshot alongside live decode.**
The [paired lookup budget](../benchmarks/README.md#budget-for-one-shared-snapshot)
leaves at least 96 ms on modeled 768-token hits. Start with a separately
charged, single-owner snapshot from a solo prime. Compare both widths
against paired misses on the same arrival schedule. Require exact cold
answers and survivor output, correct positions, bounded storage, and
better joint deadline attainment. Test cancellation during restore,
replacement and full retirement before considering a contract change.
Keep paired reuse disabled in production.

[Greedy feedback](../benchmarks/README.md#greedy-feedback-between-decode-steps)
was a small part of solo decode. Skipping selection and ID readback
while keeping the fence saved under 1.3% on both models. Do not count
an outstanding forward as removable host overhead. Revisit chaining
only with evidence for overlap or fewer complete target rounds.

[Mixed graph updates](../benchmarks/gemma4-cuda-serving.md#can-a-mixed-graph-follow-the-next-batch)
accepted only 83 of 516 transitions and increased runner time 4.58%.
Even same-plan warm hits saved just 2.41% on this workload, below the
3% screen. Keep mixed vendor calls direct. In contrast, [Qwen4 solo replay](../benchmarks/qwen4-execution.md#solo-graph-lifetime-under-interruption)
reused a stable binding 486 times during paired turnover. Keep its
one-executable limit and invalidate on lane changes. Do not pad batches,
coarsen graph keys or retain stale addresses to manufacture hits.

[Worker retirement](resource-protocol.md#state-and-settlement) now
invalidates request-private state independently of future plans. Keep
the [host rejection control](resource-protocol.md#host-rejection-control)
when testing device-resident verification, sampling and drafting. A
chained implementation must preserve accepted progress, bounded output
and cancellation without a host round trip per candidate. Speculative
serving remains disabled.

[Lane turnover](../benchmarks/README.md#lane-turnover-during-continuation)
preserved all 40 survivors and matched 40 cold replacement answers.
After interruption Gemma restored 992 of 1,006 settled inputs; paired
Qwen4 reused none. Permit recovery preceded the scheduler gauge refresh
in all paired cycles. Only the final drain certified full reclamation.

[Continuation alongside active decode](../benchmarks/README.md#continuation-alongside-active-decode)
met both deadlines on Gemma with two lanes, not one. Packed Qwen4 paired
execution removed most queueing but still missed the 200 ms lookup target
and stretched active gaps. Only late 1,024-token hits met both goals.
These modes have different memory grants. Keep defaults and single-lane
checkpoint ownership unchanged.

On the [mixed lookup gate](../benchmarks/README.md#mixed-continuation-economics),
a 768-token checkpoint survived a relevant edit
that invalidated the 1,024-token checkpoint. A 939-token unrelated
request replaced the shorter checkpoint but left the longer one intact.
Keep both single-lane and opt-in: neither dominates across histories.

[Aligned continuation controls](../benchmarks/README.md#continuation-under-pressure)
matched cold choices after branching, eviction and mid-prefill cancellation.
A 512-token interruption left 512 tokens of the old paged history and all
768 tokens of the old hybrid checkpoint. At 768 tokens both runners could
resume the new history. Neither depth alone predicts the value of retention.

[Shutdown under load](../benchmarks/README.md#shutdown-under-load) closed
admission before HTTP grace on both architectures, including stalled writes.
All 18 publications reconciled and all four arenas drained. Host injection
covers command saturation, blocked preparation, execution and teardown
failure. A process exit deadline is not a device retirement guarantee.

[Live entry histograms](../benchmarks/README.md#live-entry-histogram-checks)
matched 386 first entries under overload; they do not measure requests
that never reach the runner. Keep rejection counts and client deadlines
separate. The [mixed admission sweep](../benchmarks/README.md#admission-headroom-at-fixed-execution-width)
found long waits before runner entry. [Varying order and timing](../benchmarks/README.md#class-order-and-arrival-timing)
cut Qwen4's longest short-request rejection streak from 142 to 10 in
the swapped two-permit case. Neither the skew nor aggregate throughput
alone justifies a class-specific policy or a new permit default.

Keep stock scheduling. The [arrival sweep](../benchmarks/README.md#arrival-phase-sweep)
found only 2–6 µs between calls. [Shorter steps](../benchmarks/README.md#prefill-step-budgets)
did not consistently help across 120 pairs. [Reserving short prompts](../benchmarks/README.md#short-peer-fit-boundary)
shifted delay onto the incumbent without improving throughput across
320 Gemma pairs. Neither result warrants a production policy change.

[Forced TCP pressure](../benchmarks/README.md#tcp-pressure) preserved peer
progress and probes with spare connections on both models. Cancellation
preceded permit release at the connection deadline. Full listener capacity
delayed readiness even with an idle engine. If probes need an independent
latency bound, qualify a separately bounded listener; generation admission
cannot reserve capacity before HTTP headers arrive.

Keep competitive workloads running alongside this work. Replace existing
boundaries when they prevent a better implementation. Keep the shared Rust
owner, numerical controls and safe retirement as constraints, not the
current step API.

1. **Improve execution across requests.** Use [host scheduler scaling](../benchmarks/README.md#host-scheduler-scaling)
   to isolate planning and settlement. The [mixed QA screen](../benchmarks/gemma4-cuda-serving.md#mixed-qa-and-physical-execution-2026-12-29)
   found small inter-step gaps and slow mixed runner calls. [Shared-head
   attention and warp reduce-scatter](../benchmarks/gemma4-cuda-serving.md#shared-head-attention-and-warp-reduce-scatter-2026-12-29)
   cut mixed replay time 14.46% and recovered six long deadlines at 48/s.
   [Matched streams](../benchmarks/gemma4-cuda-serving.md#what-costs-deadlines-at-48s)
   still need shorter decode spans. At 48/s the 11 additional misses
   needed a median 11.4% cut with first content held fixed. Target
   [mixed calls with 9–16 existing streams](../benchmarks/gemma4-cuda-serving.md#runner-profile-at-48s)
   first: they took 43.7 of 64.3 runner seconds. [Projection attribution](../benchmarks/gemma4-cuda-serving.md#mixed-projection-attribution-2026-12-29)
   puts all-row projections at 11.0 ms and emitter-only projections at
   6.6 ms per instrumented target call. [Residual merging](../benchmarks/gemma4-cuda-serving.md#residual-merge-across-mixed-batches-2026-12-29)
   cut mixed replay time 3.87% and reduced streaming latency, but did
   not recover more burst deadlines. [Shared projection staging](../benchmarks/gemma4-cuda-serving.md#shared-projection-staging-2026-12-29)
   saved another 3.06% on replay with the same deadline counts.
   [Removing short traffic](../benchmarks/gemma4-cuda-serving.md#removing-short-traffic)
   recovered 24 of 39 long deadlines at 64/s, only six from suppressing
   short continuations alone. On the [72/s replay](../benchmarks/gemma4-cuda-serving.md#wide-mixed-replay-and-batch-sensitivity-2026-12-29)
   all-row FFN took 11.76 of 28.54 event ms per wide call. Keep joint
   execution: splitting prompt work from ongoing streams cost more and
   changed five decisions, one only after carrying forward KV changes.
   [Concurrent gate and up](../benchmarks/gemma4-cuda-serving.md#gate-and-up-concurrency)
   projected under 1% savings. [More KV space](../benchmarks/gemma4-cuda-serving.md#kv-budget-at-72-offers-per-second)
   avoided 11% of evaluated prompt rows but failed paired quality.
   [Crossed prefix and suffix controls](../benchmarks/gemma4-cuda-serving.md#prefix-construction-versus-suffix-width-2026-12-31)
   reproduced both repeatable losses at identical reuse depth. Suffix
   width alone flipped both decisions; CPU favored the lower QA score
   once. Treat these as qualification cases for changes to batching
   or projection dispatch. [Fixed algorithms](../benchmarks/gemma4-cuda-serving.md#fixed-cublaslt-algorithms-2026-12-12)
   already showed that stable rows alone do not ensure CPU accuracy.
   Keep both frozen replays, full-distribution CPU checks and paired
   live QA separate.
   Preserve stable sequence ownership across batch reorder, cancellation
   and failed submission. Promote by
   quality-qualified goodput and active-stream tails, not batch size.
2. **Measure competitive capacity.** Run the [mixed QA sweep](../benchmarks/README.md#gemma-qa-mixed-sweep)
   with heterogeneous prompts and output budgets. Compare
   isolated classes with the same population interleaved. Freeze quality,
   visible latency, stall and failure objectives before running. The
   [sustained comparison](../benchmarks/gemma4-cuda-serving.md#sustained-interference-after-projection-staging-2026-12-29)
   at 72/s recovered 130 passes versus vLLM but lost 12 individual scores.
   At 80/s only the vLLM client saturated. Separate queue delay from
   execution and test overload recovery with independent client headroom.
   Resolve paired QA losses before claiming a competitive win. Cross-check
   SGLang and repeat on a second architecture before generalizing. Count every
   offer, including client refusals, and report the highest sustained
   rate meeting every class's objectives. The [historical comparison](../benchmarks/gemma4-cuda-serving.md#planned-arrivals-2026-12-12)
   missed quality and completion deadlines; it is not a current baseline.
3. **Operate under pressure.** [Admission and execution counters](serving.md)
   distinguish rejections from completed, cancelled and failed publications.
   [Host contracts](../crates/ribn-server/tests/server_contract.rs) cover
   a full command queue on owner failure and request-local failure.
   With a blocked runner, in-process probes remained available at full
   admission. A peer completed after sharing a step with an unread stream.
   Dropping the cancelled stream allowed readmission. Live CUDA tests
   also reconciled all publications and reclaimed both arenas on drain.
   Distinguish sampled tokens from visible text. Preserve rejection,
   recovery and shutdown gates. Probe availability currently requires
   spare connection capacity. Never release state merely because a timer expired.
4. **Make continuation reusable.** Test repeated, branching and unrelated
   histories across paged and hybrid runners. Charge retained bytes,
   restore work and scratch. Require cold-equivalent results under eviction
   and pressure. Distinguish allocated, computed, committed and reusable
   progress. Design speculative settlement around accepted progress and
   suffix recovery; a prefix hit alone does not establish rollback safety.
5. **Keep optimizing the whole path.** Pursue kernel generation, fusion,
   quantization and verification where they move the end-to-end result.
   Preserve portable authoring, local use and the CLI/HTTP execution path.
   Test client compatibility and model integration cost alongside speed.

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

### Glimmer evidence

1. The pinned Unsloth UD-Q4_K_XL GGUF passes all 731 layout checks and the
   [CPU comparisons](../benchmarks/glimmer-reference.md): first block and
   52-layer logits on four tokens, then two cached greedy steps across the
   2,048-token window with a repeated prefix. This is test code, not a serving executor.
2. [CUDA decoder blocks with streamed weights](../benchmarks/glimmer-reference.md#cuda-decoder-blocks-with-streamed-weights)
   pass both comparisons and the first two local cache overwrites, including
   [distinct-token prefill](../benchmarks/glimmer-reference.md#distinct-token-prefill-and-continuation)
   with two teacher-forced steps. [Resident execution](../benchmarks/glimmer-reference.md#resident-execution)
   passes the same gate and is selected with at least 18 GiB free.
   [Literal text to CUDA logits](../benchmarks/glimmer-reference.md#literal-text-to-cuda-logits)
   and two greedy continuations pass on a reusable single-sequence decoder.
   [Shared engine, CLI and raw HTTP completions](../benchmarks/glimmer-reference.md#shared-engine-and-raw-completions)
   match the greedy fixture in both placements. [Single-turn chat](../benchmarks/glimmer-reference.md#single-turn-structural-chat)
   passes prompt ID and recipient-filtered HTTP checks. History and tools
   remain unqualified. The short warm HTTP check is not a competitive baseline.
3. The [single-lane Glimmer baseline](../benchmarks/glimmer-serving.md)
   against ordinary and speculative NInfer prioritizes prefill. Packed
   projections took 98% of the long prefill trace. Resident F32 SGEMM cut
   1,064+1 from 22.14 s to 1.73 s on RTX 4090; ordinary NInfer took 150 ms.
   Four-head attention cut 1.74 s to 1.61 s. Split FP16 projections from
   512 rows cut 1.61 s to 1.38 s in a second matched Ribn sweep. GEMMs took
   75% of that long prefill trace. [Eight-warp packed dots](../benchmarks/glimmer-serving.md#packed-decode)
   raised incremental decode from 24.38 to 44.75 tokens/s. [Launch and
   attention changes](../benchmarks/glimmer-serving.md#decode-launch-and-attention-costs)
   reached 50.38 tokens/s after 168 input tokens and 48.37 after 1,800.
   [Shared activation splits](../benchmarks/glimmer-serving.md#reuse-split-activations)
   saved about 1% at 1,064 and 1,800 rows. Dropping either FFN correction
   failed logit parity. Preserve the long numerical gate, common-history replay and endpoint
   sweep with `--long-decode`. Different artifacts do not establish quality parity.
4. In a [mixed Glimmer burst](../benchmarks/glimmer-serving.md#mixed-chat-arrivals)
   the early peer spent 6.52 s before first execution. Its visible answer
   took 7.93 s versus 1.41 s alone. The active stream's largest gap stayed
   near 21 ms. Preserve both measurements when evaluating concurrency.
   [Matched Rust replay](../benchmarks/glimmer-serving.md#direct-chat-replay-and-cancellation)
   reproduces that delay without HTTP. Dropping queued and running Rust
   streams under contention restored both admission slots and all pages.
   [Loopback disconnects](../benchmarks/glimmer-serving.md#http-disconnects-and-sampled-vram)
   passed three rounds. Sampled server VRAM reached 16,176 MiB in mixed
   bursts and 16,528 MiB at 2,047+1. These single-lane observations do not
   establish sustained throughput or multi-lane capacity. Multi-turn tool
   use and alternating cache reuse remain open.
5. [Keep one Glimmer lane](../benchmarks/glimmer-serving.md#two-serial-lanes-not-promoted).
   Serial execution across two KV grants cut early peer first text from
   7.93 to 3.34 s but delayed the count by 2.71 s. A late-only peer
   stretched the worst visible gap from 21 to 419 ms. Mixed prefill caps
   of 32 and one traded smaller gaps for slower bursts. Reduce mixed-step
   work or blocking before widening execution. Preserve the fixed arrivals
   and the separate visible interruption control (`--overlap`).
6. [Tiled short prefill](../benchmarks/glimmer-serving.md#tiled-short-prefill)
   reduced 160+1 from 397 to 346 ms and the experimental two-lane pause
   from 419 to 372 ms. The single-lane gap is still only 21 ms.
7. [Paired packed projections](../benchmarks/glimmer-serving.md#paired-packed-projections-not-promoted)
   let decode advance during peer prefill. One peer row per step kept
   gaps near 25 ms but delayed count first text by 874 ms. Three rows
   shortened the burst 4.4% but delayed the count by 1.32 s. Keep one
   lane. Target the extra cost per shared step before widening execution;
   check shared prompt rows, active latency and peer completion together.
   Preserve numerical, cancellation and visible-stream gates.
8. [Selecting only emitting outputs](../benchmarks/glimmer-serving.md#mixed-step-cost-and-output-selection)
   and retuning paired dots cut burst span by 6% but still delayed the
   active answer across all six prompt/offset controls. Non-head packed
   projections explain most extra GPU activity. Use `--pair-prompt`
   alongside `--overlap`; do not widen based on aggregate throughput alone.
9. [Packed row and column tiles](../benchmarks/glimmer-serving.md#packed-row-and-column-tiles)
   cut 16+1 raw latency from 211 to 85 ms without changing single-row
   decode. The paired probe cut burst span 11% and kept late-only gaps
   near 22 ms, but active first text still regressed across all six pair
   controls. Keep one lane.
10. [Positive greedy selection](../benchmarks/glimmer-serving.md#positive-greedy-selection)
    reached 51.79/49.83 tokens/s short/long without changing the full
    logit contract. A joint attention probe shortened the burst by 13%
    but delayed active first text by 105 ms. Before widening, compare
    against the faster solo baseline across arrival and lifecycle gates.
11. [DFlash proposals](../benchmarks/glimmer-reference.md#dflash-noncausal-proposals)
    passed independent four-row comparisons through all five layers,
    the shared head and the rank-256 selector. Test-only rejection at
    every depth matched fresh assistant KV and subsequent proposals.
    [Paired greedy replay](../benchmarks/glimmer-serving.md#ribn-greedy-rounds)
    matched ordinary target logits bit for bit. This does not qualify
    window wrap, a split-threshold crossover or speculative serving.
12. [Four-column verification](../benchmarks/glimmer-reference.md#four-column-resident-verification)
    preserves weight size and expands directly for dense prefill.
    Both layout and device shortlist are test-only. The combined pair
    matched all 3,096 retained rows in both-order comparisons; five
    of six fresh prompts cleared 1.5× generation, four with prefill.

The other sprints are not parallel assignments. [Prior qualifications and superseded plans](qualification-history.md)
are evidence, not a backlog.

### Focused sprints

The framework should let Rust callers reuse a numerical function across
devices. The engine should run supported models locally and under load.
Keep both usable as coverage grows. A sprint ends in a working path or a
decision that changes what we build next.

| Sprint | Deliverable | Exit or change of direction |
| --- | --- | --- |
| 1. Framework design (reviewed) | [Authoring and ownership decisions](tensor-design.md), alternatives and failure cases. | Test value semantics and direct evaluation first. No backend or dependency selected yet. |
| 2. CPU tensor program (verified) | [Standalone Rust example](../examples/tensor-cpu/README.md) independent of model loading and serving. | Use ndarray directly on CPU; keep Candle test-only. No new tensor wrapper. |
| 3. NVIDIA tensor execution (fixed fixtures verified) | Shared scoring composition over ndarray and CUDA. | Keep explicit device bindings private. No general portability or performance claim. |
| 4. Embedding and local CLI (packed Qwen4 verified) | One engine for Rust, local CLI and HTTP. | Verified interruption, reuse, input rejection and downstream dependencies. Compare only fields exposed by each adapter. |
| 5. Model authoring (CPU and synthetic CUDA verified) | Compose a dense gated residual and verify routed expert semantics. | Compare the shared layer with a native region. Repair or reject incorrect routed paths before reuse. Keep model-specific precision rules local. |
| 6. Competitive qualification | Qualify sustained mixed serving through Rust and HTTP on NVIDIA. | Compare quality, per-class goodput, resource recovery and client behavior against the [competitive matrix](#first-competitive-acceptance-matrix). Repeat across runner strategies. |
| 7. Apple development and local inference | Run the numerical example on Metal, then one supported local generation path. | Check the same application code, numerical policy, cancellation, memory use and installation on an actual Mac. State precisely which models and operations work. |

**Portability gate.** For the next backend, run the [same scoring function](tensor-design.md#what-should-be-portable)
from outside the engine. Change device setup, not the arithmetic. Retain the
first result across a different batch size and check it against the CPU
control. Record any device-specific caller code, copies and unsupported
layouts. Separately qualify a model through the existing engine. Neither
result proves the other. Maintain Metal regressions during CUDA work.

**Delivery.** Focus on one active outcome. Give a new caller a reproducible
example with prerequisites, expected output and an actionable failure.
For performance claims, keep matched controls, failures and unrun gates
with the [evidence](../benchmarks/README.md). Link the result and next
decision here. Additional targets need a user and a qualification host;
distributed execution remains conditional on the single-node gates.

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
compares text, counts and finish reason, not IDs. Gemma used CLI-specific construction at that milestone. No framework migration was needed.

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

**Qwen4 serving baseline (Sprint 6, before optimization).** The [matched replay](../benchmarks/qwen4-qualification.md#matched-rust-and-http-arrivals)
reproduced the two-lane peer gap without HTTP. [Six traced runs](../benchmarks/qwen4-qualification.md#synchronous-step-attribution)
placed the pause inside the synchronous runner. The [matched chat comparison](../benchmarks/qwen4-qualification.md#seppia-chat-comparison)
put plain Seppia ahead of Ribn on the same 4090, packed weights and FP8
KV: 258 vs 92 tokens/s and 32 vs 606 ms to first text at 225 tokens.
With 32-token chunks and graphs disabled Seppia still reached 221–223
tokens/s and 137 ms. Keep the [llama.cpp control](../benchmarks/qwen4-qualification.md#natural-prompt-comparison)
for raw prompts, not as a performance ceiling.

[Wider chunks](../benchmarks/qwen4-qualification.md#wider-packed-prefill)
barely helped with the existing packed projections and changed logits.
[Parallel IQ4_XS groups](../benchmarks/qwen4-qualification.md#parallel-iq4_xs-groups)
and integer tensor cores for [Q8 projections](../benchmarks/qwen4-qualification.md#q8-tensor-core-prefill)
and [Q6 mixing](../benchmarks/qwen4-qualification.md#q6-tensor-core-mixing)
cut 225-token TTFT to 314 ms and raised chat decode to 97 tokens/s.
[Q5_K tensor-core input](../benchmarks/qwen4-qualification.md#q5_k-tensor-core-input)
and [history-only prompt chunks](../benchmarks/qwen4-qualification.md#history-only-prompt-chunks)
reduced that latency to 273 ms. [Grouped experts](../benchmarks/qwen4-qualification.md#grouped-expert-prefill)
brought it to 251 ms with chat decode near 97 tokens/s. The
[execution audit](../benchmarks/qwen4-execution.md) initially found a 114 ms
prefill gap at equal chunk width and about 5.8 ms/token against eager
decode. [Stream timing](../benchmarks/qwen4-execution.md#decode-attribution)
puts about 9 ms before the head and only 0.10 ms in the drained download.
[Preparing Q5_K at load](../benchmarks/qwen4-qualification.md#prepared-gdn-inputs)
reached 105 chat tokens/s and 240 ms at 225 tokens. [Parallel branch reduction](../benchmarks/qwen4-execution.md#parallel-branch-reduction)
raised decode to 114–115 tokens/s and [warp-wide short output](../benchmarks/qwen4-execution.md#warp-per-short-output-projection)
to about 125 tokens/s. [Warp-wide vocabulary scoring](../benchmarks/qwen4-execution.md#warp-per-vocabulary-score)
reached 136–138 tokens/s. [Grouping independent expert outputs](../benchmarks/qwen4-execution.md#combined-decode-result)
brought decode to 141–142 tokens/s with unchanged full-logit controls.
[Shared expert Q8 dots](../benchmarks/qwen4-execution.md#shared-expert-prefill-at-32-rows)
cut 225-token TTFT to 226 ms at 143–144 tokens/s. The historical
equal-width eager gaps are now about 89 ms and 2.5 ms/token.
[Native 64-row FP8](../benchmarks/qwen4-qualification.md#native-64-row-dense-fp8)
matched the one-shot oracle and reached 196 ms in an experimental server,
but two-lane peer gaps rose from 42 to 62–66 ms at 50 ms spacing. It also
changes the synthetic winner. [Split expert grouping](../benchmarks/qwen4-qualification.md#wide-grouped-dispatch)
matched direct wide rank outputs and logits and cut experimental 225-token
chat TTFT to 168–169 ms. Whole grouping scheduled fewer jobs but was no
faster. At [matched arrivals](../benchmarks/qwen4-qualification.md#split-grouping-under-overlap)
the wide two-lane peer finished earlier but its median worst gap rose from
41.84 to 50.61 ms. [Fixed-history controls](../benchmarks/qwen4-qualification.md#fixed-history-width-sensitivity)
show chunk sensitivity even without FP8. Do not tune precision to one
synthetic winner. [Longer natural answers](../benchmarks/qwen4-qualification.md#natural-answers-across-widths)
retained the requested facts, but three of six changed wording and five
of 220 fixed histories changed winners. Keep width fixed across load;
[HTTP pressure recovery](../benchmarks/qwen4-qualification.md#wide-http-pressure-recovery)
passed at both widths, but equal two-lane totals at 60 ms hid different
admitted mixes (five long completions at 32 rows, three at 64).
[Exact active widths](../benchmarks/qwen4-execution.md#exact-active-widths-through-256)
and histogram routing brought delivery TTFT to 114 ms. Serving now uses
256-token chunks and one lane by default. [Paired extraction](../benchmarks/qwen4-qualification.md#paired-squad-extraction)
retained 118/144 exact matches in aggregate, with two gains and two losses.
Compare longer mixed loads and tasks beyond extraction; keep the divergent
synthetic prompt as a diagnostic.

[Device greedy selection](../benchmarks/qwen4-execution.md#device-greedy-selection)
reached 201 tokens/s without speculation on the one-lane 42-token count
case. The [matched refresh](../benchmarks/qwen4-execution.md#matched-chat-and-long-overlap)
measured 112 ms vs Seppia's 32 ms for 225-token delivery. A 1,536-token
peer raised the median worst count gap from 5 to 123 ms with two lanes.
Keep one lane. [Delivery profiling](../benchmarks/qwen4-execution.md#delivery-prefill-attribution)
points to routed experts, recurrent scan and HC down.
[Four-row HC reuse](../benchmarks/qwen4-execution.md#four-row-hc-down-screen)
regressed delivery. [Aligned routed gate tiles](../benchmarks/qwen4-execution.md#routed-gate-tile-loads)
reduced delivery to 108 ms. [Parallel scan preparation](../benchmarks/qwen4-execution.md#parallel-scan-preparation)
reduced it to 96 ms without changing carry order. The [updated profile](../benchmarks/qwen4-execution.md#delivery-after-parallel-scan)
puts routed projections first in aggregate and HC down first individually.
[Aligned Q8 reads](../benchmarks/qwen4-execution.md#packed-q8-quartet-loads)
brought delivery to 87 ms and count to 204 tokens/s.
[Routed Q4_K down](../benchmarks/qwen4-execution.md#routed-q4_k-down-projection)
reduced delivery to 82 ms. [Aligned Q6 reads](../benchmarks/qwen4-execution.md#q6-branch-mixing-and-vocabulary-reads)
reached 79 ms and 208 count tokens/s. [Integer MMA for wide HC down](../benchmarks/qwen4-execution.md#integer-mma-for-wide-hc-down)
reduced delivery to 73 ms. Keep the half-warp path for 9–63 rows.
[Fused scan application](../benchmarks/qwen4-execution.md#fused-recurrent-scan-application)
reached 70 ms. The [matched refresh](../benchmarks/qwen4-execution.md#matched-refresh-and-gpu-activity)
puts Seppia at 32 ms. [Preparing routed gate/up weights](../benchmarks/qwen4-execution.md#in-place-routed-iq4-layout)
in place reduced Ribn to 58 ms without growing the upload budget.
[Register-fed scan products](../benchmarks/qwen4-execution.md#register-fed-scan-products)
reached 52–53 ms. [Preparing routed down weights](../benchmarks/qwen4-execution.md#in-place-routed-q4_k-layout)
reached 50 ms without increasing device storage.
For decode, disabling Seppia's pruned head reduced 258 to 238 tokens/s,
still ahead of Ribn's 208.

Use [shared context, generation and peer latency](../benchmarks/qwen4-execution.md#shared-context-generation-and-peer-latency)
alongside short prompts and sustained arrivals to choose improvements.
[Solo replay](../benchmarks/qwen4-execution.md#solo-replay-with-two-lane-capacity)
restored 203 tokens/s with two lanes configured, but the active stream
still pauses about 58 ms during peer prefill. An isolated
[hybrid checkpoint](../benchmarks/qwen4-execution.md#dense-checkpoint-experiment)
cut repeated 1,115-token decoder work from 254 to 37 ms at a 1,024-token
boundary. Saving 768 tokens won across the edit-heavy sequence.
[Bounded serving reuse](../benchmarks/qwen4-execution.md#bounded-checkpoint-serving)
is opt-in for a trusted one-lane dense server. Both checkpoint sizes
passed exact logit, cancellation and eviction checks. Keep the uncached
default. [Interleaved files and queued hits](../benchmarks/qwen4-execution.md#interleaved-files-and-queued-hits)
showed no hits when alternating two files. Even a 1,024-token hit waited
1.30 s behind generation. Prioritize cold prefill work shared by misses
and active-stream stalls before reserving more entries. The down layout cut two-lane
peer first text from 276 to 264 ms but active gaps still reach 56 ms.
Further packed Qwen4 micro-kernel tuning is paused in favor of shared
serving work. If packed Qwen4 kernel work reopens, refresh the profile on full
chunks, restored tails and sustained decode before choosing the next
kernel, and check pair completion and isolated generation alongside exact
scores.
Keep the 2,048-token dense limit explicit.
[Repeating long overlap](../benchmarks/qwen4-execution.md#long-overlap-after-routed-down)
reduced the two-lane median worst gap to 86 ms versus 5 ms with one lane.
Keep one lane by default. At [sustained mixed arrivals](../benchmarks/qwen4-execution.md#sustained-mixed-arrivals)
140 ms apart, one lane completed 49/60 versus 38/60 with two. Both
rejected half the long prompts at 100 ms. [Irregular arrivals](../benchmarks/qwen4-execution.md#irregular-arrivals-and-overload-cancellation)
hit slot exhaustion even at 200 ms mean spacing. All 12 cancellation
bursts recovered. Do not infer capacity from periodic schedules.

Do not change chunk boundaries based on peer arrivals or publish a partial step. Keep the
offered schedule, record the admitted mix and require an independent
control before changing policy.

[Mixed progress](../benchmarks/qwen4-qualification.md#mixed-progress)
preserves full chunks alongside decode. [Direct pressure recovery](../benchmarks/qwen4-qualification.md#pressure-recovery)
originally saw decoder p95 gaps rise from 47 to 441 ms. The [latest five
cycles](../benchmarks/qwen4-execution.md#combined-decode-result) held sampled
device memory flat and returned every grant, with p95 rising from 9.8 to
41.8 ms. Keep one lane as the default. The [earlier fixed arrivals](../benchmarks/qwen4-qualification.md#fixed-arrivals)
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

- **Quality.** Retain the CPU KL and per-question gates. Separate
  [fixed-plan agreement, live coverage and repeatability](../benchmarks/gemma4-cuda-serving.md#deciding-a-serving-change-2026-12-19).
  The
  [repeatability fix](../benchmarks/gemma4-cuda-serving.md#clean-cache-replay-2026-12-12)
  did not resolve all losses against vLLM. Changing only the prefill GEMM
  row count can [flip a stop](../benchmarks/gemma4-cuda-serving.md#missed-stops-under-load-2026-12-12).
  [Fixed FP16 products with FP16 KV](../benchmarks/gemma4-cuda-serving.md#fixed-fp16-products-with-fp16-kv-2026-12-20)
  stabilized seven histories but cost 4.31× on mixed steps and missed
  the separate stop at step 3047. With [BF16 KV](../benchmarks/gemma4-cuda-serving.md#fixed-projections-with-bf16-kv-2026-12-20),
  both residual variants matched all eight winners but each exceeded KL
  0.001 once. Defer further Gemma-only tuning. Require width-stable rows, CPU winners
  and KL below 0.001 on all eight histories before timing. Decide how to
  constrain vendor GEMM numerics across batch shapes and whether to supplement
  the CPU oracle with higher precision: [CPU normalization](../benchmarks/gemma4-cuda-serving.md#first-layer-normalization-and-rope-2026-12-13)
  was less accurate than CUDA against FP64.
- **Mixed decode.** At 48 offers/s, all 19 deadline misses matched vLLM's
  answer text. With tokens and TTFT fixed, the [paired misses](../benchmarks/gemma4-cuda-serving.md#paired-deadline-budget-at-48-offers-per-second-2026-12-14)
  need a median 14.2% shorter decode span. [Combined attention and staging](../benchmarks/gemma4-cuda-serving.md#full-block-attention-with-fused-staging-2026-12-19)
  cut mixed replay time 10.29% and reached 471/480 passes at 48/s, but
  failed live quality at 16 and 64/s. Keep that variant rejected. The
  [64-client mixed sweep](../benchmarks/gemma4-cuda-serving.md#live-mixed-qa-64-clients)
  uses different prompts and budgets; passing it does not resolve drift
  on the original population. Repeat longer arrival runs before inferring
  sustained capacity.
- **Device coverage.** Keep [cold starts and parity](../benchmarks/runtime-contract.md#current-workspace)
  green. Extend common histories to longer and mixed batches, verify served
  IDs, and test cancellation and memory recovery under load.

## Qualification gates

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

### Serving scope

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
  fallback on `NOT_SUPPORTED`. Measured on the 4090 at `aea4bbe`:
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
