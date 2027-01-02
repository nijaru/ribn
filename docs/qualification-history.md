# Prior delivery and qualification record

For current priorities and acceptance gates, see the [roadmap](roadmap.md#next-decisions).

The dated entries below describe their original revisions. They are not current support claims. For the pre-rewrite client comparison,
trace and static inventory see the [Metal audit](GATE0_AUDIT.md).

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
tuning. The source fixes at `a7d7619` and `fa4e873` preserve BF16 storage, prevent
reuse of pending pages, protect planned rows and admission prefix pins, and reject
unexpected graph capture failure rather than silently falling back. Host gates
(boundaries, fmt, workspace tests, clippy incl. `cuda` feature) and device gates
(synthetic parity 7/7, real E4B parity) pass at `2235b59`.

**Direct-launch cold-start corruption fixed at `ce75a2f`:** the first step after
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
failure still fails closed (`fa4e873`); do not add automatic direct fallback.

**Execution-ownership progress (`9d561d7`, `06755a0`):** completion receipts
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

**Continuation-state accounting (`0e03d9f`):** the capacity envelope now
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

**CUDA/sampling semantics (`1115b94`, cleanups `08a926a`/`06aad57`):** the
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
landed (`7d04d76`): the CLI builds the llguidance factory from the HF
tokenizer at startup (failure only disables structured output), the
engine publishes each grammar sequence's current mask into a shared
`GrammarMaskRegistry` before every step (removed on every terminal path),
and the CUDA/Metal runners re-pick masked rows host-side with
softcap-aware `masked_greedy_argmax`, failing closed when no mask was
published. Verified on the 4090 with Gemma 4: schema requests return
valid JSON even under an adversarial prose prompt; plain requests
unaffected. Stochastic sampling landed (`1042b6d`): a shared core sampler
(temperature/top-k/top-p over softcapped, mask-filtered candidates; seeded
splitmix64 uniform at the absolute emission position, so results are
batch-invariant and reproducible per seed) runs host-side in all three
runners for non-greedy rows, forced onto sync-barrier steps by the
scheduler; greedy rows keep the device argmax fast path. Logprob reporting
landed (`e237f1c`): sampled-token logprob plus top-k alternatives
(temperature-free model distribution; EOS terminators excluded) flow
runner → scheduler → engine → API as chat `logprobs.content` entries
(streaming and non-streaming) and the legacy completions parallel-array
object; `top_logprobs` is capped at 20 and requires `logprobs: true` on
chat. Both verified on the 4090 with Gemma 4 (seed-identical repeats,
`top_k=1` ≡ greedy, top-1 logprob ≡ greedy token). §5 is complete;
per-row device masked/stochastic sampling remains a possible optimization
(the host readback already reuses the qualified grammar contract).

**Gate 0 evidence at HEAD (`f58c8a4`) vs pinned vLLM 0.34.0** (RTX 4090,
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

Concurrency scaling at `2183a3d` (same frozen trace, `--max-model-len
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

Step-budget and decode-dispatch follow-ups at `9c086d5`: the serve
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

cuBLAS GEMM for decode rows 16..=64 followed (`77751c8`): a standalone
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

Host-overhead fix followed (`dbf8551`): cudarc event tracking is
disabled for the backend's context (single-stream, depth-1
synchronous — every `device_ptr` call previously waited on the slice
write event and recorded a read event, ~9.4k driver calls/step under
nsys), and launch argv building moved to a stack array. Decode-only
ITL probe at c32 drops 46.5→16.5 ms (wall 3.03→1.13 s); the mixed
Gate0 c32 bench moves only 24.07→24.54 req/s, ITL p50 86.0→85.2 ms
(quality PASS, artifact `ribn-c32-blas3`) — prefill steps (WMMA GEMM
rows>64) now dominate mixed-load step time, which is the next lever.

cuBLAS for prefill (rows > 64) followed (`57525a4`): a standalone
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

### CUDA FP8 control at aea4bbe

At Gate 0 the RTX 4090 cuBLASLt E4M3 path used per-output-channel
weight scales, per-token activation scales and an FP32 post-scale kernel.
Plain GemmEx returned NOT_SUPPORTED on sm89. In-server vector scaling
took 36.2 vs 7.0 ms/step in the matmul bracket. The mixed c32 run
reached 100.77 requests/s (BF16 43.20), TTFT 38.3 ms (130.9) and ITL
15.3 ms (44.4). At c1 throughput was 6.75 vs 6.88 requests/s. Despite
the c32 gain, the candidate lost eight answers at c1 and five at c32
against vLLM BF16 and eight against Ribn BF16 at c32. See the historical
`ribn-c{1,32}-fp8` and `quality-c{1,32}-fp8{,-vs-bf16}` receipts.
The zero-loss gate failed.

## Before the workspace rewrite

Use the following records for controls, not implementation instructions:

- [CUDA Gemma](../benchmarks/gemma4-cuda-baseline.md) and [Metal Gemma](../benchmarks/gemma4-metal-baseline.md)
  cover model-wide execution, quantization, pressure and endpoint comparisons.
- [Qwen prefill](../benchmarks/qwen-prefill-qualification.md) covers mixed
  widths, shape-sensitive stops, peer gaps and detached executor tests.
  [Post-submit cancellation](../benchmarks/qwen-prefill-qualification.md#disconnect-after-prefill-submission-at-450-w)
  showed a zero active gauge 56 ms before same-slot retry entered the vendor.
  Do not infer retirement from that gauge.
- [Inkling CPU replay](../benchmarks/inkling-reference/README.md#complete-stock-cpu-replay-2026-11-29)
  matched ten argmaxes but missed the RMSE bound on six rows.
- The full retired delivery plan and experiment chronology remain in
  `git show 2a8d4dd6:docs/qualification-history.md`.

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
| 4b page addressing | Host continuation is page-granular and production Qwen decode appends and attends through a device page table (`8e0496c`, `b013f9e`). Tables are identity-bound from a per-sequence run, so a shared arena, non-identity pages and page growth remain. [Addressing evidence](../benchmarks/runtime-contract.md#page-table-continuation-b013f9e) |
| 4b recomputation preemption (host) | `ribn::Engine` implements opt-in completion-safe recomputation preemption (`GenerationExecutor::supports_preemption`) with bounded prompt+generated replay history, separate replay vs committed `Usage` counters, protected output-ready survivor priority (including queue-front/batch priority over non-survivor peers), LIFO victim selection, aged victim readmission ahead of fresh arrivals, consumer-stall survivor preemption, and fault retention on release failure (`crates/runtime/tests/preemption.rs`). `engine-gemma4` wires partial-envelope admission, pre-submit KV page growth/prefill-shrinking/rollback, and preemption opt-in via `PagedModelWideExecutor` (`crates/gemma4/src/paged_executor.rs`, host-qualified over `PagedBlockPool<16>`) backing `Gemma4MetalModelWideExecutor`; the [Metal device gate](../benchmarks/gemma4-metal-baseline.md#partial-envelope-device-requalification-2026-11-24) passed the synthetic pressure/replay test on M3 Max. The [later HTTP gate](../benchmarks/gemma4-metal-baseline.md#pre-quantized-requalification-and-http-kv-pressure-2026-11-28) forced real pool pressure and recovery; quantized numerical invariance remains open. |

Admission notification (`0f40cd1`) and shared batch/AR readiness (`6472596`) are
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

Source audits at `61102ac` and `80c217a` found gaps that passing fixtures do not cover:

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
   At `6ae5531` on the RTX 4090, all 15 BERT CUDA fixture tests (including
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
and affected Qwen/HTTP/BERT device gates [passed at `7d99af9`](../benchmarks/runtime-contract.md#device-re-execution-2026-10-16-7d99af9),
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
all rows succeed. The initial blanket quarantine in `66f6b15` incorrectly treated every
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

## Historical hybrid sizing

Recorded hybrid geometry: 149.6 MiB recurrence per sequence, 16.8 MiB KV at 257-token
reach and 275 MiB KV at 4096. Three private recurrent copies plus one checkpoint exceed
500 MiB before KV. Dense snapshots and blanket short-request concurrency claims are
unjustified.

### 4c. Eviction and preemption

Gemma 4 Metal evicts unreferenced prefix pages before the engine considers live
recomputation. The resident arena remains allocated. The host and Metal pressure
gates under [completed foundations](#completed-foundations) cover survivor progress,
preempted cancellation, replay and recovery. The updated host tests also cover
sampling continuity and a pool blocked by output credits.

For Qwen/CUDA, qualify the physical release, all-active pressure, stalled-consumer
progress, aged readmission and replay contract with each backend's real continuation
layout. Revisit swap or tiered caching only after measuring replay and retention costs.
