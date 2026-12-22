# Gemma 4 Metal: baseline and execution experiments

Measured 2026-10-20 on the 40-core M3 Max, 128 GiB memory, macOS 26.6.2 (25G83).
This initial calibration compares **direct decoder calls**, not HTTP endpoints,
request scheduling or SLO goodput. It identifies a remaining latency gap; it does not
establish equal task quality or complete the roadmap's competitive serving baseline.

## Pinned inputs and implementations

- Ribn `18769e6`, Rust 1.98.0 release build: current qualified Metal kernels, exact
  prepared GELU table, synchronous execution and full host K/V histories.
- Published wheels: `mlx-lm==0.32.2`, `mlx==0.32.4`, `mlx-metal==0.32.4`,
  `numpy==2.5.4`, `transformers==5.20.1`, Python 3.13.11. No upstream source patches.
  MLX-LM's [v0.32.2 source](https://github.com/ml-explore/mlx-lm/tree/93e6d4a6447b3080861985947f0820e76fcb957d)
  includes [Gemma 4 text execution and cache selection](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/models/gemma4_text.py).
  The installed text-model file matches that release's SHA256
  `73ffa75e9069ce7b2f864ccd8f0267bb80c5b5d4e2b73102b8a2a93fe03f936d`.
- The identical, unconverted `google/gemma-4-E4B-it` BF16 snapshot
  `ee0ef6023621cff504d758262d4e04895a5af4a2`, owned by the
  [reference manifest](gemma4-reference/model.toml). Both implementations materialize
  **665 active BF16 parameters, 14,926,026,836 bytes**, with the embedding/head tied.
  No weight or K/V quantization, adapter, speculative decoder or media input is enabled.
- Archived chat token IDs, cycled/truncated to lengths 1/8/18/32/64, followed by the
  same three teacher-forced tokens. Neither tokenizer nor chat-template execution is
  timed. Model loading is excluded; each trial starts with empty continuation state.

MLX uses its native model and cache classes, fused primitives and graph evaluation.
Ribn uses its own native kernels and host orchestration. The arithmetic, retention and
submission strategies are not identical. MLX's model constructs all-row output logits
before the caller selects the last row; backend pruning of that graph was not profiled.
Ribn explicitly projects only the last prompt row. This is an API-level comparison, not
an isolated matmul or equal-dispatch-count experiment.

The MLX clock covers model construction of the forward graph, evaluation of the last
logit row **and cache state**, and a copied host array containing all 262,144 BF16 logits.
The Ribn clock likewise ends after its owned host logit vector returns. Validation,
argmax, reference-file reads and trace printing are outside both clocks. The Ribn probe
uses an enclosing autorelease pool; MLX retains its own runtime's lifetime behavior.
The timed model processes ran serially, without this session's builds or tests
overlapping them. Other host activity was not controlled.

## Numerical calibration is not an equivalence budget

Both backends were separately checked against all **12** archived stock CPU BF16 rows:
the 18-token chat and actual 511/513-token text prefixes, each with three continuations.
Every call used the reference's exact submitted IDs, preserving common histories even
if a prediction could differ. Shape and finiteness were checked before reducing errors.
The reference tensor SHA256 was
`46878e19c907f6cb4d2e88ae6077238465612d3bc1aab8441f57bfb4b83772f3`.

| Against stock CPU BF16 | Ribn Metal | MLX |
| --- | ---: | ---: |
| Finite full-vocabulary rows | 12/12 | 12/12 |
| Matching prediction winners | 12/12 | 12/12 |
| Bit-identical full rows | 0/12 | 0/12 |
| Largest absolute logit error | 0.8125 | 1.033203125 |
| Per-row RMSE range | 0.06838–0.42449 | 0.06936–0.27837 |
| Per-row relative L2 range | 0.00508–0.03507 | 0.00327–0.02614 |
| Largest `KL(reference || backend)` | 0.001195 | 0.003444 |

Metrics use reconstructed BF16 values and FP64 reductions. Relative L2 means
`||observed-reference||₂ / ||reference||₂`; KL uses full-vocabulary softmax distributions
and natural logarithms. These observations define **no new tolerance** and do not prove
distributional or task-quality equivalence. Internal Ribn optimization gates preserve
its previous kernel outputs exactly; that must not be confused with bit identity to
stock CPU arithmetic. MLX is not a replacement numerical oracle.

## Warmed direct-call timing

Three interleaved processes per backend used one warmup plus three measured trials
per prefix, with three common continuation calls per trial. All measured samples,
including large timing swings, were retained. Each reported entry is a pooled median:

| Prompt tokens | Ribn prefill | MLX prefill | Ribn decode | MLX decode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 335.68 ms | 31.48 ms | 260.76 ms | 30.92 ms |
| 8 | 161.70 ms | 32.66 ms | 143.84 ms | 31.18 ms |
| 18 | 229.62 ms | 63.16 ms | 148.07 ms | 30.96 ms |
| 32 | 732.17 ms | 64.28 ms | 364.88 ms | 31.05 ms |
| 64 | 362.31 ms | 71.23 ms | 148.95 ms | 31.12 ms |

Pooled warmed decode was **148.549 ms Ribn versus 31.087 ms MLX**, a 4.78× latency ratio
on these observations, not a quality-qualified serving speedup. Ribn's per-process
medians were 147.10/282.08/146.54 ms; MLX's were 30.81/30.68/32.92 ms. Ribn's 32-token
prefill process medians were 232.55/741.38/737.17 ms. The large swings materially affect
the 1/32-token entries above; their cause was not established and those cohorts must
not be presented as stable speed ratios. Maximum measured decode was 393.54 ms Ribn
versus 44.57 ms MLX. No occupancy, scheduling or thermal cause is inferred.

External maximum RSS was 14.020–14.025 GiB Ribn versus 14.992–15.010 GiB MLX across the
timed processes. Equal encoded parameter bytes do not imply equal resident or peak
memory. These measurements do not establish admission capacity, pressure behavior,
recovery or a hard shared-memory grant.

## Reproduce the MLX call contract

Use the unchanged snapshot and completed reference described in
[reference preparation](gemma4-reference/README.md). Install the pinned wheel versions
above in a separate environment, set `RIBN_GEMMA_PACKAGE` and `RIBN_GEMMA_REFERENCE`,
and disable Hub networking (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). The core timed
loop is below; run three separate processes, retaining trial 0 but excluding it from
warmed statistics. The calibration also saves full rows and checks repeated-trial bit
stability, not merely the printed latency.

```python
import json, os, time
from itertools import cycle, islice
import mlx.core as mx
from mlx_lm import load
import numpy as np

reference = json.load(open(os.environ["RIBN_GEMMA_REFERENCE"]))
chat = next(c for c in reference["cases"] if c["name"] == "chat")
model, _ = load(os.environ["RIBN_GEMMA_PACKAGE"], lazy=False)
forced = [s["chosen"] for s in chat["steps"][:3]]
for length in [1, 8, 18, 32, 64]:
    prompt = list(islice(cycle(chat["prompt_ids"]), length))
    for trial in range(4):
        cache = model.make_cache()
        for step in range(4):
            ids = prompt if step == 0 else [forced[step - 1]]
            start = time.perf_counter_ns()
            row = model(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1]
            assert row.dtype == mx.bfloat16
            mx.eval(row, [c.state for c in cache])
            bits = np.array(row.view(mx.uint16), copy=True).reshape(-1)
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            assert bits.shape == (262144,)
            assert np.isfinite((bits.astype(np.uint32) << 16).view(np.float32)).all()
            print(length, trial, step, elapsed_ms)
```

For Ribn, the matching calls are `Gemma4MetalDecoder::load(&source)`, `reset()` before
each trial, `prefill(&prompt)` for step 0 and `decode(forced[step-1])` afterward. Start
its clock immediately before each decoder call and stop after the host vector returns.
Use the same lengths, partitions and histories; do not substitute the existing cold
`metal_latency` example's one-request timing for this warmed comparison.

## Engineering consequence

The comparison supports measuring **native command consolidation and resident
activations** before another larger row block. During this calibration Ribn performed
429 synchronous submissions per step and many activation readback/uploads; profiling separated
substantial commit/wait time from GPU intervals. Both measurements bypass the HTTP/text
frontend, so this gap cannot be blamed on endpoint overhead. It is not an attribution
of the entire gap to synchronization: kernel arithmetic, graph fusion, cache placement,
host copies and lifetime behavior also differ. A bounded ablation must separate them.
The subsequent [autorelease-cadence experiment](runtime-contract.md#metal-native-handle-lifetime-ablation-2026-10-21-utc)
bounded known native-handle temporaries, but did not consistently eliminate the timing
swings; it does not explain away the observed baseline gap.

Any new Ribn path must retain its independently justified numerical contract, whole-step
validation, private intermediate ownership and completion-before-publication. No quality
budget was widened, implementation changed, competitive milestone declared or desktop
CUDA qualification attempted as part of this calibration.

## Intermediate-prefill output-head elision (2026-10-22)

**Rejected:** removing discarded heads did not meet the predeclared 3% prefill
improvement gate. All candidate code, API additions and candidate-only test changes
were reverted. No new execution variant is enabled.

The default token-runtime policy accepts at most 16 prompt tokens per sequence per
submission. Only the final prompt chunk reserves output, but the Gemma executor
calls the decoder's full `prefill` for every chunk.
An 18/64/129-token prompt therefore computes 1/3/8 discarded heads. A four-request
burst with prompt lengths 18/32/64/129 computes 13. This was confirmed through the
real `Engine::with_defaults` path, not inferred solely from the scheduler source.

The candidate added intermediate-prompt advancement to the model-local decoder
contract. CPU and Metal ran the unchanged layer/cache computation, then skipped
final RMS normalization, the tied vocabulary projection, host logit materialization
and soft cap when no output was requested. CUDA kept its existing compute-and-discard
execution; no CUDA kernel or device experiment was involved. Scheduling, chunk sizes,
row arithmetic, cache retention and sampling were unchanged.

### Method and acceptance

The control was `549be8f`, with a detached baseline worktree and separate release
target directories for control and candidate. Both probes used Rust 1.98.0 and the
unchanged package/reference manifest above on the M3 Max, 128 GiB, macOS 26.6.2.
All nine package files were hash-checked before each model load.

Three fresh processes per variant ran in order B1/C1/C2/B2/B3/C3, one model process
at a time, with no concurrent builds or tests from this session. Other host activity
was not controlled. Each process ran one retained warmup and three measured trials
per workload, with four generated tokens per request. Prompt IDs were the archived
18-token chat cycled to the declared lengths; timing histories were not the actual
511/513-token quality cases. Every trial created a fresh runtime and continuation
state over the process's shared loaded model.

Clocks start before runtime stepping and include admission, scheduling, execution,
argmax and event observation; enqueue/model loading precede them, shutdown follows.
TTFT ends at observation of the first token; the burst's last-terminal clock ends
at the final request's terminal event. Neither is an HTTP/content/EOF measurement.
The probe also retained per-poll submitted prefixes, input counts, output budgets
and completed-call durations. These reconcile to the declared chunk plans and
discard counts.

Before implementing the candidate, the screen required at least 3% lower
64- and 129-token TTFT, no more than 2% decode-interval regression, bit-identical
complete logits on common histories and unchanged generated tokens. Entries below
are medians of three process medians, not pooled individual samples.

| Runtime metric | Control ms | Candidate ms | Change |
| --- | ---: | ---: | ---: |
| c1 TTFT, 18 input tokens | 367.376 | 363.914 | −0.94% |
| c1 TTFT, 64 input tokens | 867.916 | 852.148 | −1.82% |
| c1 TTFT, 129 input tokens | 1897.099 | 1879.224 | −0.94% |
| c4 mixed, median request TTFT | 2383.349 | 2365.962 | −0.73% |
| c4 mixed, last terminal | 5402.905 | 5336.669 | −1.23% |

The 64-token process medians ranged from 851.192–870.093 ms for the control and
850.951–852.189 ms for the candidate; 129-token ranges were 1859.794–1905.051 ms and
1869.054–1896.340 ms. All three c1 decode-interval cohorts stayed within the 2%
regression limit: the largest increase was 0.42%. The failed prefill gate, not a
numerical failure, rejected the candidate. These small changes do not isolate the
head's standalone cost or establish a repeatable benefit under other policies or
backends.

All 12 full-vocabulary BF16 rows from each of the six processes were finite and
bit-identical across variants/processes. Inputs were the stock CPU reference's
18/511/513-token histories plus three teacher-forced continuations, with identical
16-token prefill partitions. All 72 winners matched stock CPU BF16, and all runtime
token sequences matched across the six processes. No numerical tolerance was
widened; token agreement is not task-quality acceptance.

All six model processes exited zero. Raw evidence is retained under
`benchmarks/results/qualification/gemma4-prefill-head/20261022T212720Z/`: input/acceptance
`plan.json`, `candidate.patch`, isolated worktree/builds, probe and analyzer sources,
invocations and exit codes, full rows, runtime traces and `analysis.json`.
This is a local token-runtime diagnostic, not a new MLX comparison, HTTP study,
capacity/recovery gate or CUDA qualification.

## Bounded packed PLE RMS rescreen (2026-10-23)

**Promoted:** the bounded Metal path normalizes independent token/layer PLE groups
in one existing RMS call instead of one call per layer. On E4B this removes 41
synchronous RMS calls per selected decoder step. The kernel, each group's reduction
order, BF16 boundaries and shared normalization scale are unchanged. CPU and CUDA
execution are unchanged.

Selection requires at most 64 input tokens and at most 1,048,576 BF16 projection
elements. Each packed upload, native result and copied host result is therefore
at most 2 MiB of encoded payload; these three temporary payloads can overlap.
Larger chunks or PLE geometries retain layer-at-a-time normalization. This bounds
the added packed scratch, not process RSS, driver allocation overhead or a shared
device-memory grant. The current E4B geometry uses 21 KiB per packed buffer for
decode, 336 KiB for a 16-token runtime chunk and 1,344 KiB at the 64-token boundary.

### Why revisit the earlier rejection?

The [2026-10-20 candidate](runtime-contract.md#metal-command-buffer-profile-and-ple-batching-experiment-2026-10-20)
missed its 3% decode gate on the older 795-command decoder. The subsequent linear/RMS,
FFN-input and rotary chains plus the prepared GELU table changed that execution
baseline. This rescreen uses the later decoder rather than rounding the old 2.995%
result into a pass.

The first fresh-process screen was not eligible for promotion: its candidate omitted
the workspace bound, and the control's pooled c1 process medians
336.019/152.739/235.844 ms versus 145.291/145.060/223.680 ms for the candidate were
confounded by the known timing swings. The apparent 38.4% difference is **not a
speedup claim**. Those six captures remain archived and excluded from the promotion
measurement. Read-only review found no arithmetic/cache defect but identified both
the workspace and measurement problems; the bounded implementation and matched
experiment below resolve them.

### Randomized within-process ablation

Each of three fresh processes loaded the same hash-verified package once. An isolated
diagnostic worktree added a per-model control solely to choose old per-layer or new
bounded packed PLE normalization between completed trials; both modes shared weights,
pipelines, queue and host-buffer handling. No runtime flag, mutable model control or
instrumentation from that worktree is retained in production.

The workload and clocks follow the preceding runtime experiment: default 16-token
prefill chunks, four generated tokens, c1 prompt lengths 18/64/129 and a c4 burst
with lengths 18/32/64/129. Every trial creates a fresh runtime and continuations.
Each process warms both modes once per workload, then runs 12 old/new pairs per c1
length and six c4 pairs. Pair order is balanced within each workload, randomized,
and shuffled across workloads with recorded seeds. This yields **126 measured pairs**
over three processes. Model processes ran serially without this session's builds or
tests overlapping them; other host activity was not controlled.

For each pair, candidate/control ratios use matched TTFT, median decode interval and
last-terminal clocks. The primary estimator pools the 36 c1 decode ratios per process,
takes their median, then takes the median of the three process medians. It is not a
ratio of separately pooled process timings. The predeclared gate requires at least
3% lower decode interval, a hierarchical-bootstrap 95% upper ratio below 1, and at
most 2% regression in each c1 TTFT/decode cohort and c4 last-terminal time.
The bootstrap resamples processes and then pairs within each c1 workload, using
10,000 draws and the recorded seed; it describes these captures, not universal
hardware or workload confidence.

The primary process median ratios were **0.950063/0.946107/0.947691**: a
**5.23% lower decode interval**, with a 95% bootstrap reduction interval of
**4.88–5.40%**. All non-regression gates passed.

| Workload | Paired TTFT change | Paired decode-interval change | Paired last-terminal change |
| --- | ---: | ---: | ---: |
| c1, 18 input tokens | −4.48% | −5.26% | −4.89% |
| c1, 64 input tokens | −3.51% | −5.33% | −3.95% |
| c1, 129 input tokens | −3.71% | −5.12% | −4.07% |
| c4 mixed burst | −3.88% | −4.61% | −4.23% |

Table entries are medians of process median paired ratios. For c4, TTFT and decode
intervals summarize the four requests; last-terminal time ends after every request
finishes. These are token-runtime clocks, not HTTP/content/EOF metrics or SLO goodput.
Absolute timings still vary; no occupancy, thermal or scheduling cause is inferred.

### Numerical, boundary and application checks

All **72** captured 262,144-element BF16 rows—12 common-history rows in each mode
and process—were finite and bit-identical across modes/processes. All winners matched
the independent stock CPU BF16 reference, with unchanged full-distribution diagnostics.
Every measured pair generated identical runtime tokens in both modes. No tolerance
was widened and the CPU oracle was not changed.

The existing RMS host-reference gate now covers packed token/layer group counts
through the 2 MiB payload boundary, retaining its original one-BF16-ULP limit.
The real Metal decoder test compares 16/32/64-token partitions and a whole 65-token
fallback chunk, including exact full rows and continued cache use. The actual Metal
decoder, runtime executor and text-facade release tests pass. Pipeline/kernel errors
remain failures, not missing-device skips. Existing synchronous terminal waits still
precede output publication and native-buffer retirement.

All three paired model processes exited zero. The evidence root is
`benchmarks/results/qualification/gemma4-metal-ple-norm/20261022T235759Z/`.
The initial six-process screen is at that root; authoritative promotion evidence is
under `paired/`: the predeclared `plan.json`, isolated ablation patch/source, probe,
randomized schedules, invocations/exits, full rows, per-poll work traces, analyzer,
absolute clocks, paired ratios and bootstrap output in `analysis.json`.
The shipped source retains only the bounded grouping and its qualified fallback.
This is an internal M3 Max/E4B execution improvement, not a new MLX comparison,
competitive serving acceptance, pressure/recovery qualification or CUDA evidence.

## Attention-input projection chain (2026-10-23)

**Promoted:** one input RMS and the query/key/value preparation chains now share a
serial Metal command. The normalized input stays private on device rather than being
copied to a host vector and uploaded separately for each projection. Shared-KV tail
layers prepare only the query. Every existing kernel, BF16 boundary, accumulation
order, per-head scale and rotary factor is unchanged; CPU and CUDA are unchanged.

E4B has 24 KV owners and 18 shared-tail layers. Owner preparation falls from four
commands to one, and shared-tail preparation from two to one: **90 fewer synchronous
commands per selected step**, from 388 after packed PLE to **298**. GPU dispatch count
is unchanged. Source inspection also counts 90 removed native input uploads and 42
removed host input-norm copies, about 10.3 MiB of copying per 16-token step. These are
source counts, not a profile attributing latency to waits, copies or GPU occupancy.

### Ownership and selection envelope

The complete input-RMS and all Q/K/V geometry, scales and rotary extents validate
before any intermediate allocation or encoding. One serial encoder orders producers
before consumers. All private buffers and borrowed inputs/factors survive the terminal
wait; no query or partial K/V pair publishes unless the whole command succeeds.
Input width comes explicitly from model configuration, not division of a possibly
wrong input length.

Gemma selects the chain only for **1–64 input tokens** and at most **4 MiB total
encoded native chain buffers**. Checked sizing sums the normalized input, three
Q buffers, three K buffers and two V buffers; shared-tail consumers omit K/V.
E4B uses 352/624 KiB for sliding/full layers at 16 tokens, and 2,496 KiB for a
full layer at 64 tokens. Larger chunks or geometries keep the separate qualified
calls. Input uploads, immutable weights/scales/factors, host result copies and
driver overhead are separate; this is not a physical peak or concurrent memory grant.

A shared geometry-only preflight and owned-buffer helper also serve the standalone
normalized projection, avoiding two implementations of the same validation/encoding.
There is no operator list, graph runtime, new shader or production ablation flag.

### Matched runtime result

The control and candidate use the same model, weights, pipelines and queue within
each process, with only the attention-chain choice changed between completed trials.
Both retain the promoted packed PLE path. The control shares the new host preparation
structure and lifetime cleanup; it is not a separately pooled old executable.

The [preceding paired method](#randomized-within-process-ablation) is reused:
three fresh processes, eight warmup trials per process, 12 balanced randomized pairs
per c1 length 18/64/129 and six c4 burst pairs at lengths 18/32/64/129; four output
tokens and default 16-token chunks. This gives **126 measured runtime pairs**.
The same predeclared 3% primary decode, hierarchical-bootstrap upper-bound and
2% cohort non-regression gates all pass. No build, test or other model process from
this session overlapped timing; other host activity was uncontrolled.

Process median pooled c1 paired ratios were **0.925633/0.867114/0.865238**:
reductions of **7.44/13.29/13.48%**. The primary median reduction is **13.29%**,
with a 10,000-draw hierarchical-bootstrap 95% reduction interval of **7.24–13.58%**.
This interval describes the captures, not universal hardware/workload confidence.

| Workload | Paired TTFT change | Paired decode-interval change | Paired last-terminal change |
| --- | ---: | ---: | ---: |
| c1, 18 input tokens | −11.06% | −13.54% | −12.32% |
| c1, 64 input tokens | −9.70% | −13.18% | −10.78% |
| c1, 129 input tokens | −9.99% | −13.06% | −10.51% |
| c4 mixed burst | −9.47% | −11.77% | −9.63% |

These are medians of process median within-pair ratios, not ratios of pooled clocks.
Large absolute swings remain: c1/18 process median decode clocks were
223.068 → 207.134, 144.126 → 124.249 and 143.389 → 123.962 ms. These absolute
medians are descriptive, not the paired estimator. No thermal, occupancy or scheduler
cause is inferred, and the result does not establish a new MLX or HTTP comparison.

### Remaining shapes and numerical gates

After the primary captures, a separate shape screen was declared before observing its
data. It strengthens selection-scope qualification without changing the primary gate.
Three fresh processes each ran eight balanced randomized pairs per whole-prompt length
7/8/32/64. The clock covers a complete direct prefill returning an owned full BF16 row;
decoder construction, validation and hashing are outside it. All **96 additional pairs**
pass the per-shape 2% non-regression gate. Paired prefill reductions were
**10.29/12.30/9.00/6.24%**, respectively. These direct clocks are not pooled with
runtime TTFT/decode clocks. They cover odd/scalar, two-row and four-row kernel classes
and the largest selected chunk; the primary runtime already exercises 1/2/16-row calls.

All **72** primary full-vocabulary rows were finite and bit-identical across both modes,
all three processes and the archived promoted `f5597e1` captures. All 72 winners match
stock CPU; full-distribution diagnostics are unchanged. Every runtime pair generated
identical tokens. All 192 supplemental paired rows also compare exactly and are finite;
24 representative raw rows are retained. No oracle or tolerance changed.

Primitive tests compare every Q/K/V result with independently invoked existing kernels,
including scaled/unscaled input RMS, unequal Q/K head counts, no-K/V consumers, column
tails and 64/65 rows. Invalid late branches reject and subsequent calls recover.
The existing real Metal decoder's 64/65-token partition/fallback and continuation gates,
plus executor and text-facade release tests, pass on the final source.

Read-only review found the new valid-model chain sound, but exposed a pre-existing
backend boundary bug: attention did not check value length against keys. The consumer
now checks both extents, and the new producer rejects unequal K/V columns before
allocation. Regression assertions failed before these fixes using oversized, safely
readable value buffers; final primitive/model gates pass. The timing captures precede
these final host-only extent guards; valid inputs, buffers, kernels and dispatches
are unchanged.

Evidence: `benchmarks/results/qualification/gemma4-metal-attention-chain/20261023T023356Z/`.
`paired/` owns the primary plan, isolated ablation/source diffs, probe, raw rows,
work traces, exits, analyzer and `analysis.json`; `shapes/` owns the independently
declared supplemental plan, captures and analyzer. All six model processes exited zero.
CPU/CUDA, scheduling and cache retention are unchanged. This remains an M3 Max/E4B
execution improvement, not serving/SLO, physical-pressure/recovery, independent
task-quality or other-device performance acceptance.

## Attention-output projection chain (2026-10-23)

**Promoted:** attention's BF16 output now feeds its output projection and grouped RMS
in the same serial command, using the unchanged score/reduce/values, linear and RMS
kernels. The attended value remains a real BF16 intermediate, but no longer needs a
host copy/upload between operations. Gemma's CPU residual add still consumes the
completed normalized output. Input Q/K/V chaining and packed PLE remain enabled.

Each selected layer removes one synchronous boundary: E4B's 42 layers reduce the
selected step from **298 to 256 commands**, with unchanged GPU dispatch counts.
It also removes 42 host attended-vector copies and 42 native attended-input uploads
per selected step. These are source counts, not a measured latency attribution.

### Bound and ownership

Selection requires **1–64 input rows**, **1–576 cached key positions**, and a checked
total of at most **4 MiB** for all simultaneously live native chain buffers:
BF16 scores, two FP32 summaries per query/head row, BF16 attended values and the
projected/normalized BF16 outputs. The exact payload is
`rows × (heads × (2 × keys + 8 + 2 × head_width) + 4 × hidden)`.
Gemma's preflighted output weight has `columns == hidden`, with full-width RMS and
no rotation. At 64 rows/576 keys the E4B full layer uses **1,773,568 bytes**.
Larger chunks, histories or payloads retain the separate calls.

This merges lifetimes that were previously disjoint: attention scratch and Q/K/V
inputs remain live through projection. Input uploads, persistent parameters, host
result copies, allocator rounding and driver storage are outside the payload cap.
It is not an additional-allocation estimate, physical peak or concurrent memory grant.

Standalone attention and this chain share geometry, allocation and encoding in one
cohesive backend module. Both complete attention spans/actual K/V extents and the entire
projection/normalization validate before any scratch or output allocation. All private
buffers survive the terminal wait; only the final normalized result publishes after
success. No shader, arithmetic policy, scheduler, cache retention or CPU/CUDA path changed.

### Matched runtime screen

The predeclared [paired method](#randomized-within-process-ablation) and 3% primary,
bootstrap-upper-bound and 2% cohort gates are unchanged: three fresh model processes,
eight retained warmups per process, 12 balanced randomized pairs per c1 length
18/64/129 and six mixed c4 burst pairs per process. Four generated tokens and default
16-token chunks give **126 measured pairs**. Control/candidate share the same loaded
weights, pipelines, queue and host structure; only this chain changes between fully
completed/shut-down trials. No production ablation flag ships.

Process median pooled c1 paired ratios were **0.955815/0.937168/0.956216**,
or **4.42/6.28/4.38%** lower decode interval. The primary reduction is **4.42%**,
with a 10,000-draw hierarchical-bootstrap 95% interval of **3.40–6.33%**
(seed `2026102303`). All declared gates pass.

| Workload | Paired TTFT change | Paired decode-interval change | Paired last-terminal change |
| --- | ---: | ---: | ---: |
| c1, 18 input tokens | −4.18% | −5.94% | −5.84% |
| c1, 64 input tokens | −3.13% | −4.05% | −3.09% |
| c1, 129 input tokens | −5.65% | −4.38% | −5.14% |
| c4 mixed burst | −2.99% | −1.93% | −2.56% |

These are median process medians of within-pair ratios, not ratios of pooled clocks.
Uncontrolled host variability is substantial: c1/18 absolute process median decode
clocks were 157.308 → 199.327, 108.712 → 103.166 and 126.432 → 143.809 ms.
The within-pair estimator avoids substituting those confounded marginal medians.
Variation remains even within cohorts: process-one c4 TTFT/last-terminal paired ratios
regressed **11.84/4.70%**, while the other processes improved. Promotion follows the
predeclared aggregate diagnostic gates, not a claim that every repetition improves.
No thermal, occupancy or scheduler cause is inferred. Model process wall times were
313.888/254.947/442.089 seconds, all exit zero.

### Shapes, history transition and correctness

The independently declared direct-prefill screen ran another **96 balanced pairs**
across three fresh processes at whole lengths 7/8/32/64. All per-shape aggregate
non-regression gates pass; paired reductions are **4.90/5.86/3.25/2.99%**.
The third process's 32-row median paired ratio regressed **4.04%**; the aggregate
3.25% improvement is not universal per-process performance. These clocks return an
owned full BF16 row and are not pooled with runtime TTFT/decode.

All **72 full 262,144-element primary BF16 rows** are finite and bit-identical across
modes/processes and the archived promoted `d24077e` captures. All stock CPU winners
and full-distribution diagnostics are unchanged; every runtime pair generated identical
tokens. All 192 supplemental paired rows compare exactly and are finite, with 24
representative raw rows retained. A real 512-token prefix followed by a whole 64-token
chunk exercises 576 keys; the next decode crosses to the 577-key fallback. All 12
boundary/continuation rows across modes/processes are finite and bit-identical.

Primitive tests compare the combined path with actual standalone attention plus host
roundtrip and normalized projection, covering positive key offsets, causal/sliding
masks, odd/two-row/four-row classes, 64/65 rows, 576 keys, tails and optional scales/
rotation. Invalid late projection parameters and unequal K/V lengths reject; a
subsequent valid call recovers. Pure selector tests cover exact byte/history/row bounds
and overflow. Actual release decoder/executor/text-facade gates and repository checks
pass. Independent read-only review found no blocking issue and confirmed the exact
allocation formula for the model-owned descriptor.

Evidence: `benchmarks/results/qualification/gemma4-metal-attention-output/20261023T052027Z/`.
The primary `plan.json`, `candidate.patch`, isolated source/control diffs and native
probes, `paired/analysis.json`, `shapes/analysis.json`, full rows, traces, process/GPU
snapshots and actual exits retain the experiment. All six timed model processes
exited zero, without another model/build/test from this session overlapping timing.
This is an M3 Max/E4B execution diagnostic, not a fresh incumbent/HTTP/SLO comparison,
physical-pressure/recovery, independent task-quality or other-device acceptance.

## Execution-cost refresh (2026-10-23)

A temporary instrumented `ac39d5d` refreshes the cost breakdown after command
consolidation. **No production code, profiling switch or execution variant ships.**
The result selects a bounded FFN component investigation, not another optimization
promotion or a new incumbent comparison.

### Capture and accounting

Three fresh processes each loaded the pinned BF16 E4B once, then ran four balanced
randomized profile-on/off pairs for each of five cases: whole 16/64-token prefill,
and one teacher-forced decode after 18/129/513-token prefixes. Prefix preparation uses
16-token partitions outside the measured call. There are **60 pairs/120 measured calls**,
plus retained warmups. Both modes use the same instrumented binary; off mode disables
collection but is not an untouched production executable.

In-memory thread-local spans record native dispatch APIs, shared-buffer allocation,
upload/readback, selected CPU operations and model phases. Every command records host
commit/wait/status duration and reads `GPUStartTime`/`GPUEndTime` only after successful
terminal completion. The installed SDK documents those properties as host seconds,
available since macOS 10.15. No trace formatting or file output occurs during a call;
collection is bounded to 8,192 records and draining/serialization happens afterward.

All **60 traced steps** reconcile **256 commands each**, or **15,360** retained command
intervals. GPU intervals are positive and serial/nonoverlapping; none exceeds its
corresponding host submission duration. A command interval is not individual-kernel
busy time, occupancy or a measurement of the entire GPU's utilization.

The analyzer checks interval containment/disjointness before adding leaf costs.
Native API spans include preparation, allocation, encoding, submission and release;
command and allocation spans are nested within them. Upload spans include their
allocation, and CPU leaf spans cover only the explicitly instrumented operations.
These categories must not all be added together. Model phases are another enclosing
view, not extra cost. The nonoverlapping API/upload/readback/CPU leaves fit within each
measured step, with the remainder retained rather than labeled as CPU computation.

### Current observations

Each column takes the median of four traced calls per process, then the median of
those three process values. Separate column medians need not add.

| Call | Traced wall ms | Commit/wait/status ms | GPU-command intervals ms | Selected CPU leaves ms | Host upload/readback ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole prefill, 16 rows | 306.964 | 276.945 | 214.309 | 8.381 | 5.507 / 3.516 |
| Whole prefill, 64 rows | 541.566 | 480.714 | 417.169 | 28.478 | 12.825 / 12.028 |
| Decode after 18 tokens | 156.196 | 145.309 | 97.344 | 2.306 | 2.604 / 0.427 |
| Decode after 129 tokens | 215.672 | 202.840 | 151.084 | 2.453 | 3.889 / 0.507 |
| Decode after 513 tokens | 200.018 | 186.074 | 137.817 | 3.088 | 6.039 / 0.407 |

The compound FFN gate/up and down commands account for **70.86/76.09%** of summed
GPU-command intervals at 16/64-row prefill; process-median ranges are
**70.14–72.17% / 75.82–76.63%**. Their shares for decode after 18/129/513 tokens are
**54.44/50.67/42.86%**, with process ranges **53.17–54.85 / 49.51–51.54 /
42.69–44.16%**. Shares are computed within each call before process aggregation,
not from ratios of independently summarized table columns. These commands include
RMS; the data does not isolate GEMM from normalization or internal GPU gaps.

Prepared GELU-table lookup totals **3.134/12.657 ms** at 16/64-row prefill and
**0.247–0.312 ms** in the three decode cohorts. Host multiply totals **1.531/6.182 ms**
at prefill. Soft cap accounts for **1.566–2.518 ms** across the five cohorts.
Uploads/readbacks move **29.07/41.52 MiB** at 16 rows and **116.26/164.57 MiB** at 64;
decode upload volume grows from **3.55 to 50.92 MiB** over the measured histories.
These are copied payloads, not resident-memory or physical peak measurements.

### Interpretation and limits

Profile-on/off median paired wall ratios are **0.8942/1.0618/0.9996/1.0110/0.9896**
in table order. Individual process ratios range from **0.8020 to 1.2625**. Collection
perturbs execution and uncontrolled host/device state remains substantial; these
differences are neither pure profiler overhead nor a speedup. Absolute traced clocks
must not replace the earlier untraced paired performance gates.

The next experiment should isolate the actual FFN projection components and compare
complete costs before choosing a backend-native lane. Small GELU/multiply host times
do not rule out broader residency gains from removing transfers and synchronization.
This evidence prioritizes the FFN region; it does not prove a particular kernel cause,
select a new algorithm/row width, or justify abandoning command/transfer optimization.

All **72 full common-history quality rows** are finite and bit-identical across on/off
and processes and to the archived promoted `ac39d5d` rows. All 120 measured-call rows
also pass shape/finiteness and paired equality, with hashes agreeing across processes;
30 representative timing rows are retained. These timing rows are not all independent
prior-reference comparisons. No numerical tolerance or CPU oracle changed.

Evidence: `benchmarks/results/qualification/gemma4-metal-cost-profile/20261023T075312Z/`.
It retains the predeclared plan, isolated instrumented worktree/patch, pinned probe,
SDK header, source/binary hashes, raw rows/traces, GPU/process snapshots, invocation/
exit records and `analysis.json`. All three model processes exited zero
(216.156/251.776/213.114 seconds); this session ran no overlapping model/build/test.
Independent read-only review reproduced the accounting and summary values. Production
CPU/CUDA/Metal code remains unchanged. This is a bounded direct-call diagnosis, not
HTTP/SLO, physical-pressure/recovery, task-quality or other-device acceptance.

## FFN projection component pre-screen (2026-10-23)

**Projection work, rather than RMS, warrants the next bounded backend comparison.**
An FP32 MPS pre-screen reduces measured prefill projection-call cost, but is **not
promoted**: it adds prepared weight storage, regresses decode gate/up calls and changes
some BF16 results. No production source, dependency, profiler or automatic selector changes.

### Native decomposition

A temporary `f3d6e51` worktree captures real FFN operands at layers **0/20/41** for
whole 16/64-token prefill and one decode after the 18-token chat prefix. The three full
262,144-element final logit rows match the previous cost-profile captures bit-for-bit.
Standalone input RMS, gate/up projections, down projection and output RMS reproduce the
captured model gate/up/normalized-down outputs. Combined commands reproduce the
standalone outputs too. All checks include shapes and finiteness.

Three fresh Rust component processes run two warmup and eight randomized measured
rounds per layer/case: **1,512 measured commands**, plus 378 warmups. The table gives
median GPU-command intervals across three layers/eight rounds within each process,
then the median across processes. These are separate commands, not timestamps inserted
inside the actual chains: this M3 Max reports dispatch-boundary counter sampling
unsupported. They do not measure kernel busy time or preserve the full model's cache state.

| Rows | Input RMS ms | Gate ms | Up ms | Down ms | Output RMS ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, decode after 18 | 0.0116 | 0.1563 | 0.1552 | 0.3453 | 0.0117 |
| 16, whole prefill | 0.0112 | 0.5901 | 0.5909 | 0.4016 | 0.0112 |
| 64, whole prefill | 0.0114 | 1.3558 | 1.3763 | 0.9617 | 0.0115 |

### Native vendor candidate and measured scope

The candidate uses Apple
[`MPSMatrixMultiplication`](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)
with FP32 operands/results, `MPSKernelOptionsNone`, unit alpha, zero beta and logical
weight transpose. BF16 weights expand exactly into prepared FP32 buffers; each call
expands BF16 activations on the GPU, performs GEMM and packs with Ribn's unchanged
BF16-RNE helper. The requested MPS pitches equal tight row-major pitches for these shapes.
Direct BF16 vendor GEMM with an FP32-accumulation contract remains unverified; an SDK
BF16 enum or Graph dtype support alone does not establish that contract.

A standalone Objective-C harness compares this path with the exact production MSL and
qualified 1/2/4-row dispatch geometry. Its native outputs must match the archived Rust
components. Both modes start with resident BF16 input and prepared weights; the host
clock includes per-call output/scratch allocation, MPS matrix wrapping, encoding,
conversion, terminal wait/status, owned BF16 CPU copy and per-call GPU-resource release/
autorelease-pool drain. Only the owned CPU result escapes. One command buffer completes
each call; MPS is checked not to commit it while encoding. This is not Rust integration,
a full FFN-chain comparison, or a model/runtime/HTTP speedup.

Three fresh processes run **648 measured pairs/1,296 calls**, plus 54 warmup pairs
and 27 separately retained initial pairs per process. Each measured cohort has four native-first and four MPS-first pairs per process/layer. The table uses
within-pair MPS/native wall ratios, median over eight rounds/three layers per process,
then median over processes; the range is the three process medians.

| Call | Gate ratio (range) | Up ratio (range) | Down ratio (range) |
| --- | ---: | ---: | ---: |
| Decode after 18 | 1.0866 (1.0763–1.1195) | 1.1626 (1.0946–1.3272) | 0.6191 (0.5867–0.8020) |
| Whole prefill 16 | 0.5844 (0.5670–0.6114) | 0.6065 (0.5764–0.6742) | 0.6972 (0.6876–0.7258) |
| Whole prefill 64 | 0.5640 (0.5613–0.5642) | 0.5692 (0.5657–0.5892) | 0.7372 (0.6668–0.7560) |

Ratios below one favor MPS. These conditional paired estimates are not ratios of
marginal medians, which can disagree or reverse under the observed state swings.
Hot component loops, the Objective-C host path, MPS cache effects and per-call
conversions differ from the production model's 15 GB parameter walk. The host was not
isolated: pre-run GPU-utilization snapshots were nonzero and unrelated desktop/browser
GPU clients existed. Only owned model processes were serialized; fixed clocks or an
otherwise idle GPU are not established. Do not extrapolate the table into precise
end-to-end latency or SLO goodput.

An earlier retained screen stopped its clock before GPU-resource reclamation.
The table above uses a separately frozen cleanup-inclusive follow-up, not that screen.
The original source/binary/numeric captures remain available. The first screen observed
a 130.128 ms first-use MPS call and 55.961 ms library compile; later fresh processes
reuse system compiler caches. Other initial calls reuse already-executed MPS shapes,
so the retained initial-call range is not a cold-start distribution. Follow-up weight expansion costs **5.403–5.706 ms host /
2.198–2.203 ms GPU** per matrix (ranges of process medians), separate from steady calls.

### Numerical and memory limits

Every measured result is finite; native results match Rust component captures, and MPS
results are stable within/across processes. The candidate changes **86 of 5,598,720**
BF16 elements across **9 of 27** distinct case/layer/projection tuples, with maximum
absolute change **0.125**. All nine 64-row tuples are bit-identical in this sample;
that does not qualify other layers, prompts, rows or automatic selection. Differences
are not evidence of worse accuracy; prior bit-preserving-chain qualification simply
cannot establish acceptance for this reordered path.

Independent NumPy FP64 dots use the exact captured BF16 operands. Error reporting
compares complete outputs to those dots and directly rounds FP64 to BF16 for an extra
mismatch diagnostic, avoiding FP32 double-rounding. Both paths have relative L2 error
roughly **0.00134–0.00179** against the FP64 dots. These are post-BF16-rounding
output errors, not raw FP32 accumulator errors. These observations grant **no extra
error budget** and do not establish full-model/task quality; no new numerical tolerance
is selected.

Each prepared matrix expands **50 MiB BF16 → 100 MiB FP32**. Keeping all three FP32
copies alongside their BF16 fallback adds **300 MiB per tested layer**; doing so for
all 42 layers would add **12.30 GiB**, an unmeasured extrapolation, not a memory grant.
Per-projection FP32 activation/result scratch reaches **3.125 MiB** at 64 rows,
excluding BF16 buffers, CPU copies and opaque library storage. The cleanup processes'
peak RSS is about **600 MiB**, not a full-model or whole-device physical peak.

**Decision:** investigate a prefill-oriented projection lane, not blanket FP32
replacement. Independent full-model numerical acceptance and a bounded materialization/
memory envelope remain prerequisites. Compare BF16-storage vendor/native alternatives
before committing to full-model FP32 weight shadows; retain the qualified BF16 path.
The [BF16-storage follow-up](#bf16-storage-vendor-pre-screen-2026-10-23) below now
establishes an MPSGraph component candidate without caller-created FP32 shadows.

Evidence: `benchmarks/results/qualification/gemma4-metal-ffn-components/20261023T083429Z/`.
It retains predeclared plans/schedules, isolated source worktrees, pinned capture and
component binaries, raw operands/results, FP64 dots, both vendor probes/analyses and
actual exit records. One cleanup launcher aborted before spawning; its correction record
identifies a replaced first-screen GPU idle snapshot. Numerical captures were unaffected.
All capture, native component and both vendor-screen GPU processes exited zero.

## BF16-storage vendor pre-screen (2026-10-23)

**MPSGraph is a viable BF16-storage component candidate on this host; direct
MPSMatrix BF16 input is not.** This resolves a preparation choice, not numerical,
full-model, memory-envelope or production Rust acceptance. Production code remains unchanged.

### Actual datatype capability

Two isolated `MPSMatrixMultiplication` probes use real 16-row layer-zero gate operands,
BF16 A/W, `MPSKernelOptionsNone` and either BF16 or FP32 output. BF16 descriptors and
recommended pitches construct successfully, but both calls abort at encoding with
**SIGABRT (-6)** before the caller commits. The runtime assertion allows FP32, FP16,
Int8 or Int16 inputs, not BF16. The failures are retained; they are not missing-device
skips. This is scoped to M3 Max/macOS 26.6.2, not a claim about future Apple runtimes.

A separate MPSGraph probe compiles **BF16 A/W/output placeholders**, weight transpose
and matmul for the same 1/16/64-row gate/up/down shapes. Compilation targets the explicit
Metal device with optimization level 0 and `reducedPrecisionFastMath=None`; no caller
FP32 weight buffer or activation-conversion kernel is created. Buffer-backed tensor
data keeps the prepared BF16 inventory, rather than baking weights into graph constants.
BF16 dtype and this precision setting still do not establish an accumulator/reduction-order
contract over untested inputs.

### Matched component result

The previous real E4B operands, native Rust component captures and independent FP64
dots are reused unchanged. Three fresh processes execute **648 measured pairs/1,296 calls**,
plus 54 warmup and 27 initial pairs per process, across layers 0/20/41 and the three
row counts. Eight measured rounds per instance balance native-first/Graph-first order.
All native results match the qualified MSL/Rust captures.

The host clock starts with resident BF16 inputs/weights and includes BF16 output
allocation, tensor wrapping, blocking executable execution, completion-callback
acknowledgment, owned BF16 CPU copy and per-call ARC/autorelease-pool cleanup. Graph's
internal command count and execution intervals are opaque here. Its API may commit
internally, so this does not preserve or qualify the existing single-command chain.

| Call | Gate Graph/native wall ratio | Up ratio | Down ratio |
| --- | ---: | ---: | ---: |
| Decode after 18 | 0.8370 (0.8122–0.8440) | 0.8362 (0.8245–0.8386) | 0.4374 (0.4302–0.4473) |
| Whole prefill 16 | 0.5096 (0.4821–0.5448) | 0.5453 (0.5063–0.6154) | 0.5976 (0.5847–0.6656) |
| Whole prefill 64 | 0.4653 (0.4578–0.4678) | 0.4688 (0.4537–0.4752) | 0.5139 (0.5121–0.5341) |

Values are median paired ratios over eight rounds/three layers per process, then the
median across processes; parentheses span the three process medians, not a confidence
interval. This screen uses a new matched native control, not the earlier FP32 screen's
clocks. Background GPU clients/state remain uncontrolled. Hot Objective-C component
loops do not establish Rust, whole-model or serving speedups.

All complete Graph outputs are finite, stable across calls/processes and **bit-identical
to the previous FP32 MPS outputs** in all 27 sampled case/layer/projection instances.
Thus the same **86 of 5,598,720** elements differ from native BF16 across nine instances;
full-array FP64 error comparisons are retained. This neither proves FP32 accumulation
generally nor grants a new numerical error budget.

### Preparation, memory and next gate

The nine compiled shape/role graphs take **17.154–22.844 ms total** across the three
processes. The first process observes a **149.768 ms** initial execution; later processes
reuse system caches. Initial calls for later instances can also reuse shapes and are
not a cold-start distribution.

The caller retains **150 MiB BF16 weights per tested layer** and allocates **zero
FP32 weight shadows**, avoiding the explicit extra 300 MiB from the earlier candidate.
Process peak RSS is **301–348 MiB**; Metal allocated size after scoped weights/results
retire is about **2.45 MiB**. Neither snapshots nor source inspection prove the absence
of internal FP32 conversion/repacking/workspace or qualify full-model physical peaks.

### Native Rust full-model pilot

A private worktree at `293a616` now integrates three prepared BF16 executables with the
real Rust E4B decoder: a **Gate/Up pair at exactly 16 or 64 rows**, and a **Down projection
at exactly 64 rows**. The existing native RMS runs before the pair and after Down, with
terminal completion at each handoff. Graph borrows the existing immutable BF16 weight
buffers; it does not build a second weight inventory. Per-context mutexes serialize
execution. Other shapes keep native execution. These are concrete FFN graphs, not an
operator registry or universal Graph ABI.

The native control and candidate share one release binary, weight inventory and all
three prepared graphs; only the private selection switch changes. Three fresh processes
pass **117 paired full-logit/cache states**: **234 saved 262,144-element BF16 rows**
are finite and bit-exact, and complete cached K/V hashes match after every step.
The histories include 511/513-token prefixes in 64-token chunks, continued teacher-forced
decode, whole 16/64-row prefills and 7/32-row fallbacks. **72 rows also match the previously
qualified cost-profile captures exactly.** No tolerance was widened. Successful Graph
execution counts confirm 42 pair calls per 16-row step, 84 pair/Down calls per 64-row step,
and zero calls for fallback steps.

After that numerical gate, **48 matched prefill pairs** measure eight balanced
native-first/Graph-first rounds per row count/process, with warmup outside the clock.
Mode order alternates deterministically; only row-count order is seeded-shuffled:

| Direct decoder prefill | Median paired Graph/native ratio | Three process medians | Observed reduction |
| --- | ---: | --- | ---: |
| 16 rows | 0.8539 | 0.8581 / 0.7914 / 0.8539 | 14.61% |
| 64 rows | 0.7189 | 0.7189 / 0.7038 / 0.7217 | 28.11% |

Each headline is the median of the three within-process paired medians. All 96 timed
rows are finite and paired bit-exact. The clock covers `decoder.prefill` through its
owned CPU logits, excluding decoder construction/drop, load/compilation and output/cache
validation. Process two has large within-process timing swings: 64-row native calls
range about **314–826 ms**, versus **220–505 ms** for Graph. Ratios of marginal medians
can therefore disagree with the paired statistic. No replicate is excluded post hoc;
three fresh processes do not imply three isolated timing samples. Background GPU
clients/state remain uncontrolled; these are conditional direct-prefill observations, not HTTP/SLO, cold-start,
memory-pressure, decode or general-device speedups. Graph's internal repacks, workspace,
command count and physical full-model peak remain unqualified.

**No production promotion.** The diagnostic bridge returns only before launch or after
both blocking execution and its terminal completion callback. An execution exception
with uncertain submission, or an absent callback after the synchronous call, deliberately
fail-stops the private process rather than returning and freeing potentially live buffers.
A stuck synchronous call has a separate 600-second process supervisor. Successful runs
do not qualify recoverable failure/retirement behavior; fault recovery was not injected.
The bridge also uses a private macOS 26 deployment target, not a new supported floor.

### Completion-owned Graph retirement proof

A subsequent **private** worktree at `92b2a40` replaces the fail-stop bridge with
an explicit owner. One mutex serializes native commands and all three FFN Graphs.
Before possible enqueue, the owner retains buffers, tensor wrappers, compiled
execution, device and queue. Graph runs asynchronously inside the synchronous backend
call; only its terminal callback authorizes output publication or physical retirement.

A possible-enqueue failure closes that model owner to both native and Graph work.
Explicit settlement queries completion without reopening it; defensive Drop permanently
quarantines an unresolved envelope. There is at most one unresolved submission per
owner, not a global device poison. This is not a new shared-pool or physical-byte grant.

**Nine actual device/owner cases pass** on the final archived executables:

- Exact sparse-dot success; clean prelaunch rejection followed by successful reuse;
  terminal failed-result rejection without partial output publication.
- Event-gated queued failure and an Objective-C exception after enqueue: all five
  accessible buffers survive caller-handle drops and repeated failed settlement.
  Native work on that owner rejects; an independent executor/queue progresses.
  After signaling the gate, the real callback permits reading correct late GPU
  writes, then explicit retirement releases the buffers without reopening execution.
- Drop before completion preserves the buffers and allows those late GPU writes;
  this defensive quarantine is intentionally permanent until process exit.
- Two real E4B runtime cases fail both owned requests without token publication.
  Failed shutdown retains the model/factory/state envelope; retry after completion
  releases it. Dropping unresolved runtime ownership quarantines the whole model.
- A native event-gated command also has nonblocking failure settlement. Review found
  an unbounded native wait in the first prototype; restoring it in a separate source
  reproduces a two-second supervisor timeout, while the corrected query passes.

The final source also repeats **117 exact logit/cache pairs, 234 finite saved rows**
and **48 paired prefill trials** across three fresh processes. The 72 prior-reference
rows remain exact. Median paired Graph/native ratios are **0.8471 / 0.7268**
at 16/64 rows (observed reductions **15.29% / 27.32%**); process medians are
0.8471/0.8619/0.8430 and 0.7284/0.7268/0.7206. These are new matched controls,
not an overhead comparison against the earlier prototype. Timing remains nonisolated;
no serving, hardware-fault recovery, physical-memory or general-device claim follows.

This private proof led to the [model-local experimental integration](#model-local-graph-integration-2026-10-23)
below. It does not itself qualify that implementation, its availability or its physical
memory envelope. Native BF16 remains the default/control/fallback; opaque Graph
submission is not a single-command chain.

Retirement evidence:
`benchmarks/results/qualification/gemma4-metal-graph-retirement/20261023T102653Z/`.
Only `runs/final-*`, `final-source/`, prearchived `binaries/<sha>/` and
`final-analysis.json` are final qualification evidence. Earlier prototype executables
were overwritten by rebuilds; an aborted launcher also replaced two superseded
prelaunch snapshots before spawning any child. Those cohorts are not primary evidence;
`capture-corrections.json` records the limits without reconstructing provenance.

Rust-pilot evidence:
`benchmarks/results/qualification/gemma4-metal-graph-pilot/20261023T094336Z/` retains the frozen plan,
separate source/bridge worktrees, compiler/static-analysis output, actual three-process
exits, source/binary/lock hashes, full rows/cache hashes, balanced schedules and analyses.
The pilot builds with the prior registry dependency versions and Rust 1.98.0 unchanged.

Evidence: `benchmarks/results/qualification/gemma4-metal-bf16-vendor/20261023T092014Z/`.
It retains plans/schedules, both Matrix abort logs/checkpoints/actual exits, Graph source/
binary/hashes, three successful process invocations, full result matrices and analysis.
No MAX internals, dependencies, compiler pins or production interfaces changed.

## Model-local Graph integration (2026-10-23)

The backend now implements the owned protocol as an **experimental Rust opt-in**.
`Gemma4MetalFfn::Native` remains the default; CLI/HTTP and ordinary decoder loading
choose native execution. Advanced callers prepare `Gemma4MetalModel::load(&source, ffn)`
and share it with decoders, or use the actual text loader:

```rust
use ribn_text::{Gemma4MetalFfn, TextOwner};

let (owner, report) =
    TextOwner::load_gemma(package_path, Gemma4MetalFfn::ExperimentalGraph)?;
```

This option prepares Gate/Up pairs at 16/64 rows and Down at 64 rows, with native RMS
and native fallbacks. The scope is E4B 2560/10240 FFN geometry on the M3 Max. Unsupported
SDK/runtime/device/geometry rejects before weights load; it does not silently select
native while reporting Graph. There is no process-global execution switch or CLI flag.

### Qualification

The same pinned BF16 package, Rust 1.98.0, M3 Max and macOS 26.6.2 were used with SDK
27.0/Clang 21; dependencies and environment pins were unchanged. Each model retains
one existing BF16 inventory, without caller-authored FP32 shadows. Unlike the private
global-switch pilot, the matched comparison prepares **two independent model inventories
and queues**, one native and one Graph. This is not a physical-memory comparison.

- Three fresh processes pass **117 paired full-logit states**: all **234 saved
  262,144-element BF16 rows** are finite and bit-exact. The 511/513-token histories,
  teacher-forced continuation, selected 16/64-row shapes and native 7/32-row fallbacks
  are preserved. **72 saved rows** also match previously qualified cost-profile captures.
  External SDK observation records 4,158 successful quality Graph calls and zero for native.
- A committed full-model unit compares **all retained owner K/V bytes**, not only logits
  or hashes, across **26 paired states**. It adds 65-row fallback and selected shapes
  crossing the sliding-window boundary. These are separate protections; the private
  numerical probe does not export or fabricate cache hashes.
- Native decoder/executor gates and the public text-loader gate pass. The latter now
  lives in `ribn-text`, not a hand-assembled Gemma test facade: both policies reproduce
  the four archived greedy tokens twice, compare a selected 16-row prefix and shut down
  explicitly. A separate public-loader probe observes **42 actual SDK calls per 16-row
  request**, zero for native, and equal four-token responses across two requests each.
- Isolated public-SDK fault injection passes clean prelaunch reuse, terminal-result
  rejection, the real 30-second missing-callback deadline, exception after enqueue,
  late GPU writes after owner Drop, retry and permanent quarantine. No injection or
  observation hook is present in production.
- Two fresh **full E4B runtime** processes fail two owned requests without publishing
  tokens. Failed shutdown retains the same model/factory/state envelope; callback then
  retry releases it, while unresolved runtime Drop permanently quarantines it.

**48 paired prefills**, with eight balanced mode-order rounds per shape/process and
warmup outside the clock, pass the predeclared ≥5% improvement gate at both shapes:

| Direct decoder prefill | Median paired Graph/native ratio | Three process medians | Observed reduction |
| --- | ---: | --- | ---: |
| 16 rows | 0.8576 | 0.8206 / 0.8662 / 0.8576 | 14.24% |
| 64 rows | 0.7256 | 0.7208 / 0.7297 / 0.7256 | 27.44% |

All 96 timed rows remain paired bit-exact. The clock covers prefill through owned host
logits, excluding preparation, decoder construction/drop and validation. It is not GPU
busy time. Timing remains nonisolated: 16-row native calls span 172.5–448.2 ms and Graph
142.2–512.2 ms; no process or trial was excluded.

A separate six-process comparison against pristine `fe24cdd` uses one native inventory
per process and eight trials after warmup at decode/16/64 rows. The median of three
process-paired ratios of trial medians is **0.9932 / 0.9947 / 0.9983**, passing the
predeclared ≤3% regression gate. The first pair has large timing drift; later pairs
are near unity. This is evidence against a material observed native regression, not
a claim that the ownership machinery speeds native execution.

### Availability and failure limits

Warnings-as-errors C compilation and linkage pass at ARM macOS **11.0** and x86 macOS
**10.12**, preserving the Rust target floors. Load commands contain no mandatory
MPS/Graph framework; class lookup and framework loading occur only for explicit Graph
preparation. A forced older-SDK stub and Clang static analysis pass. Actual execution
on an older OS was **not** tested. A fresh release link exposed the Clang availability
helper omitted by Rust's `-nodefaultlibs`; linking the compiler's own support archive
fixes it without raising deployment targets.

Review also found that failure retirement could wait on a concurrently held execution
mutex. A focused test fails on that implementation and passes with `try_lock`: a busy
owner returns unresolved ownership, while existing event-gated native status queries
remain nonblocking. Settlement never reopens the failed owner.

An early fault-test assumption was wrong: holding a GPU event for 30 seconds produced
a real SDK GPU-timeout error before the bridge deadline. Final mode 2 instead withholds
the original SDK callback acknowledgment on a **host** semaphore; it proves the actual
deadline/retention path, not late GPU writes. Mode 4 gates real GPU work and throws
immediately after enqueue, allowing the gate to be released before the OS watchdog;
this separately proves late writes after caller/owner drops. The bridge's 30-second
deadline begins only after the asynchronous SDK CPU method returns and does not bound
that method itself.

Boundaries, fmt, locked workspace tests, default/CUDA clippy and targeted Metal clippy
pass with `CARGO_BUILD_JOBS=2`. Run the Graph gates explicitly: the native
`--test metal_decoder` target does not include the full-KV library unit.

```sh
# M3 Max, capable SDK/runtime; set the pinned package and reference environment.
CARGO_BUILD_JOBS=2 cargo test -p engine-metal --release --locked -- --test-threads=1
CARGO_BUILD_JOBS=2 cargo test -p engine-metal --release --locked \
  --test graph_retirement -- --ignored --test-threads=1
CARGO_BUILD_JOBS=2 cargo test -p engine-gemma4 --features metal --release --locked \
  --lib graph_tests -- --ignored --test-threads=1
CARGO_BUILD_JOBS=2 cargo test -p ribn-text --features metal --release --locked \
  --test gemma_metal -- --ignored --test-threads=1
```

Internal Graph precision, repacking/workspace, full-model physical peaks, hardware-fault
recovery and mixed-arrival serving/SLO acceptance remain unqualified. These results do
not promote automatic Graph selection or establish competitive serving performance.

Evidence: `benchmarks/results/qualification/gemma4-metal-graph-integration/20261023T200555Z/`.
Plans, source manifests/snapshots, prearchived binaries, actual exits, complete rows and
`analysis.json` retain the numerical/timing cohort. `native-overhead/frozen/` and
`runs-1/` retain its separate native control; `availability-final/` retains build/link
checks. The final mutex-retirement fix changes no measured compute path; its focused
red/green proof and renewed ownership gates are retained separately. Failed and superseded
captures remain preserved, including the release-link error, watchdog assumption,
test-fixture compile failure and a runtime test corrected to distinguish still-owned
model weights from private Graph intermediates.

## Model-local Graph memory screen (2026-10-23)

**Native and Graph reach the same sampled Metal allocation maximum in this cohort;
this is not a hard physical-memory bound.** Graph remains an experimental Rust opt-in.
No production source, dependency, environment pin or selection policy changes.

### Method and SDK boundary

Six fresh processes use one frozen private executable linked to unchanged `7e92576`,
with Native/Graph order N/G, G/N, N/G. Each process loads, executes and drops **three models sequentially**;
only one weight inventory is live at a time. This avoids the two-inventory comparison
used for the earlier timing integration. The BF16 package, Rust 1.98.0 and M3 Max remain
unchanged: macOS 26.6.2, Xcode 27.1, **SDK 27.0** and Clang 21.

Cycle one covers 53 common-history states at 7/16/32/64/65 rows, archived chat and
511/513-token histories, including selected 16/64-row continuations through 592 tokens.
Four further alternating 16/64-row rounds reuse the prepared model with fresh histories.
Cycles two and three each execute a fresh 16/64-row prefix. All **390 saved full BF16
rows**, or **195 matched pairs including repetitions**, are finite and bit-exact across
policies and processes. The analyzer derives exact unique call names, positions and
token counts from the frozen plan; equal record counts alone are insufficient.

The reviewed SDK's Graph compilation/execution descriptors, executable and device APIs
expose **no internal allocator/heap hook, worst-case workspace query or aggregate cap**.
Caller-supplied results and compile-completion control do not constrain intermediates.
Related MPS temporary-memory hints and NDArray-kernel allocators are not Graph allocation
authority. This is a finding within the reviewed public SDK surface, not a universal
negative or a claim about private APIs.

### Observed envelope

The private observer samples `MTLDevice.currentAllocatedSize` and revision-checked
`TASK_VM_INFO` fields, including current footprint and its process-lifetime high-water
ledger. A 32 MiB host allocation and 64 MiB shared Metal buffer calibrate the queries;
both default-device handles see the buffer, and its weak reference clears before
model loading. Fresh-load counter growth covers the **14,926,026,836-byte** active BF16
payload. Later reload deltas can include reclamation of earlier resources and are not
weight-inventory measurements.

A fixed **81,600,000-byte** sampler buffer is allocated and touched before baseline.
Across **148,268 samples**, median intervals are 1.256–1.264 ms, p99 intervals
1.267–1.518 ms and the largest gap is **62.744 ms**. Sampling can miss short-lived
allocations; these are maxima of the API counter, not exact whole-device physical peaks
or an inventory of Graph intermediates. Queries are sequential, not atomic
cross-domain snapshots.
Process lifetime peaks include instrumentation and calibration; they are not cycle-local.
CPU/Metal counters overlap on unified memory and are **not added together**.

All sizes below are MiB. Every process has the same sampled Metal maximum:
**14,239.078 MiB (14,930,755,584 bytes)**. Loaded-model snapshots are 14,234.953 MiB.

| Repetition / policy | Process lifetime footprint peak | Footprint 1 s after third model Drop |
| --- | ---: | ---: |
| 1 Native | 14,639.495 | 225.766 |
| 1 Graph | 14,651.620 | 208.813 |
| 2 Native | 14,662.698 | 241.141 |
| 2 Graph | 14,635.417 | 223.720 |
| 3 Native | 14,658.276 | 227.376 |
| 3 Graph | 14,622.214 | 206.141 |

One second after **every** model Drop, the observed Metal total is **475,136 bytes
(0.453 MiB)** in both policies: no growing Metal residual appears over these three
reloads. Process footprint residuals vary and some grow modestly; they are not proof
of a leak or a causal Graph memory saving. Cycle workloads differ. The observer retains
a device reference during these measurements, which can prolong context/cache lifetime;
this is not device teardown. Final task-only queries after observer release also succeed.
Neither equal sampled maxima nor post-Drop residuals prove zero internal Graph workspace.

### Qualification limits and evidence

All six final processes and the corrected analyzer exit zero. Private release build
and clippy pass with `CARGO_BUILD_JOBS=2`; registry pins are an audited subset of the
unchanged workspace lock. Existing production/model ownership evidence remains tied
to unchanged `7e92576`; this docs-only follow-up does not rerun every workspace/device gate.

Independent review exposed analyzer gaps, corrected before accepting these results:
validate the exact state manifest, separate instantaneous maxima from lifetime high-water
readings, exclude boundary-crossing samples from phase attribution, include endpoints
and reject failed final queries.
The final observer-release sleeps are incremental, nominally 0/100/1100 ms. Abrupt exit
or timeout can lose the RAM sampler trace; such runs cannot establish peaks. No final
process timed out, hit the experimental 48 GiB observed stop or reported a query error.

Evidence: `benchmarks/results/qualification/gemma4-metal-graph-memory/20261023T222343Z/` retains
`plan-v3.json`, `frozen-v3/`, `manifest-v3.json`, immutable binary
`2a209abf797141a356b0825d6b9e449111876cb6bcfc497b79bc411b63586b46`,
`runs-v3/`, complete rows/samples, SDK headers, `analysis-v3.json` and `verification.json`.
Earlier captures remain preserved: one stopped on an invalid reload-delta assertion;
another caught an autoreleased calibration buffer. A standalone pool-drain probe and
local factory pool fix validate the measuring fixture, not production behavior.

**Decision:** no weight-scale regression was observed, but sampling does not settle
opaque SDK storage, reservation authority or worst-case full-model bounds. Resolve the
external-pool accounting/envelope policy before widening selection. Memory-pressure,
failed-retirement memory envelopes, full-context capacity and mixed-arrival serving/SLO
qualification remain open; this screen supplies no new latency or competitive claim.

## Public text-driver Graph diagnostic (2026-10-24)

**Graph reduces paired mixed-trace time, but this is not service acceptance.** Most
mixed requests miss the predeclared latency targets, and the burst has fewer
target-meeting requests under Graph. Native remains the default, including CLI/HTTP;
Graph remains an explicit Rust opt-in. Production behavior and environment pins do not
change. A text-test comment is corrected: default scheduling chunks the archived
18-token prompt, rather than executing one 18-row native fallback.

### Entry point and offered work

Three fresh M3 Max processes use one frozen release executable against `849e1df`
(production implementation unchanged from `7e92576`). Each process loads two independent
`TextOwner::load_gemma` owners, Native and ExperimentalGraph, with separate weight
inventories and queues. Only one owner receives requests at a time. The combined
active BF16 parameter payload is **29,852,053,672 bytes**, not a physical-memory bound.
This differs from the preceding one-inventory memory screen. The package, Rust 1.98.0,
macOS 26.6.2 and SDK 27.0 remain pinned.

The actual public streaming facade and default scheduler are used—not a manually
assembled engine. Default prefill chunks are **16 tokens**, with at most four active
Gemma sequences. Members execute separately; four requests are not a physical 64-row
matmul. Consequently this diagnostic exercises **Gate/Up pair16 only**, not pair64 or
Down64. Decode and short tails remain native.

Prompts cycle the archived 18-token chat IDs to these synthetic lengths. Inputs are
pre-encoded token IDs, so request tokenization/chat formatting is not measured.
Generation is greedy, with no text stops and EOS ignored to fix equal output work.

| Trace | Prompt lengths | Outputs per request | Planned arrivals (ms) |
| --- | --- | --- | --- |
| Short c1 | 16 | 4 | 0 |
| Mixed burst | 16, 65, 129, 513 | 4 each | all 0 |
| Staggered, four active slots | 513, 16, 65, 129, 16, 513, 65, 129 | 4, 8, 4, 8, 4, 8, 8, 4 | 0, 25, 100, 175, 400, 650, 900, 1200 |

One consumer thread per request offers work against absolute deadlines and drains
public stream events continuously. Storage and threads are prepared before the clock.
TTFT measures first token-ID receipt, E2E measures terminal receipt, and both start at
**planned** arrival; actual-offer timestamps and public stream-open latency are also
retained. Stream opening is not executor admission. First nonempty text is recorded
separately; it coincides with first-token receipt in this cohort. Observed ITL includes
client scheduling and channel buffering, not just GPU execution. Maximum offer lateness
is **10.047 ms**.

Each process warms every trace once per policy, then runs four paired rounds per
trace, balanced two Native-first and two Graph-first. All **90 trials / 390 offered
requests**, including warmup, complete successfully with exact token IDs, decoded text,
usage and Length outcomes across policies/processes: **2,040 output tokens**. This is
cross-policy agreement, not a new independent quality oracle; the existing full-logit
and complete-KV qualification remains the numerical anchor. The external SDK observer
counts **85,680 actual Graph runs** including warmup. Per Graph trial the counts are
42 / 1,890 / 3,780 respectively; Native counts zero. Both owners explicitly shut down.

### Timing and latency objectives

The predeclared timing screen requires at least 5% lower paired total trace time for
both mixed traces and no more than 5% regression in pooled short-c1 p95 E2E. Ratios
below take the median of four within-process paired Graph/Native ratios, then the
median across three processes. Absolute medians instead pool the 12 measured trials
per policy; these are different statistics. Warmups are excluded, not discarded.
Trace time ends at the last client terminal, not at thread joining/JSON construction.

| Trace | Native / Graph pooled median trace (s) | Three process median ratios | Median ratio / reduction |
| --- | ---: | --- | ---: |
| Short c1 | 0.702 / 0.738 | 0.9095, 1.0525, 0.9678 | 0.9678 / 3.22% |
| Mixed burst | 19.425 / 16.711 | 0.8557, 0.8987, 0.8272 | 0.8557 / 14.43% |
| Staggered | 39.931 / 28.223 | 0.8925, 0.8108, 0.6149 | 0.8108 / 18.92% |

The timing screen passes: short pooled p95 E2E is **1.259 / 1.123 s**, a ratio of
0.8918. That does not establish universal short-request improvement: its pooled median
is **5.25% higher** under Graph, and one process's paired median ratio is 1.0525.

Diagnostic request targets, chosen before clocks, are TTFT ≤2 s, E2E ≤8 s and
per-request empirical p95 observed ITL ≤1 s. A request must meet all three to count.
These are experiment objectives, not product SLOs. The ITL target is evaluated per
request, not against a token-pooled percentile that overweights longer outputs.

| Trace | Native / Graph target-meeting requests | Native / Graph target-meeting requests/s |
| --- | ---: | ---: |
| Short c1 | 12/12 / 12/12 | 1.2277 / 1.2919 |
| Mixed burst | 4/48 / 1/48 | 0.01842 / 0.00560 |
| Staggered | 2/96 / 4/96 | 0.00415 / 0.01115 |

Rates divide qualifying requests by the sum of complete measured trace durations,
including all offered work. There are no failed/rejected requests to omit; any such
failure would invalidate the cohort rather than produce survivor-only acceptance.
Mixed-burst request p95 TTFT/E2E is **23.174/24.085 s Native** versus
**18.241/18.886 s Graph**; staggered values are **48.903/51.596 s** versus
**35.552/37.258 s**. Faster draining therefore does not imply acceptable request latency.
The burst's lower target-meeting count is retained, not hidden by the trace-time win;
these small counts do not establish a causal fairness regression.

### Limits and retained evidence

Owned model/GPU processes are serialized, with no overlapping builds/tests. Other host
clients, clocks and thermal state are not controlled. Measured Native mixed traces span
**9.879–27.017 s** and staggered traces **22.224–65.390 s**; Graph spans
**8.856–22.039 s** and **19.236–46.434 s**. Preserve the process variation rather than
claiming an isolated kernel cause. These short finite traces are neither sustained-load
capacity estimates nor precise tail guarantees. No HTTP, incumbent, cancellation,
recovery, memory-pressure or physical-grant acceptance is added.

Private locked/offline release build and clippy pass with `CARGO_BUILD_JOBS=2`; registry
pins are an audited subset of the unchanged workspace lock. This docs/test-comment-only
delivery reuses the existing production gates; the full workspace/CUDA/device suites
are not rerun. Independent review found no probe blocker and prompted explicit
stream-open terminology, run/package/shim identity checks, unique balanced-pair
validation and separate token-pooled/per-request ITL
reporting. No clocks, workloads or decision thresholds were changed after the cohort.

Evidence: `benchmarks/results/qualification/gemma4-metal-text-arrivals/20261024T003442Z/` retains
`plan.json`, `frozen/`, `manifest.json`, immutable executable
`ff20746485ee48412fa5aec952e7bf9024c9cf34ddcb5785d3d660976b197bb3`,
`runs/`, `analysis.json`, `analysis-reviewed.json` and `verification.json`. All three
processes, both-owner shutdowns, the frozen analyzer and reviewed verification exit zero.
Earlier preliminary build artifacts remain preserved and are not used as timing evidence.

**Decision:** pair16 gains survive this public-driver diagnostic, but most mixed
requests miss the latency objectives and serving qualification remains open. Keep Native
default; resolve opaque-pool accounting before widening Graph selection and measure the actual
serving entry point against a quality-equivalent incumbent before competitive claims.

## Native main-FFN chain (2026-10-27)

On the M3 Max (128 GiB, macOS 26.6.2), native E4B main FFNs now keep
RMS → Gate/Up → exact GELU lookup/product → Down/RMS in one serial command.
All existing projection/RMS kernels and BF16 boundaries remain unchanged; PLE,
residuals and the soft cap retain their prior paths. Automatic selection is limited
to native M3 Max, 2560/10240 geometry and 1–64 rows. Larger chunks, other devices or
geometries and the explicit Graph policy retain their existing paths. This is an
Apple GPU optimization, not Neural Engine or additional-hardware qualification.

A preflight rejected naive reuse of the existing GPU multiply: over all 65,280 finite
GELU inputs and 16 Up factors, some subnormal operands/results became zero. For example,
`0x0001 × 0x7f7f` produces CPU BF16 `0x3cff` but GPU zero. The new pointwise kernel
instead multiplies integer BF16 significands and rounds the encoded result, preserving
the unchanged CPU FP32-product/BF16-RNE policy. It also preserves signed zero, overflow
and canonical NaN handling. Non-finite gate inputs flag a private status and reject after
terminal completion, before publication. No compiler precision flag, matrix arithmetic,
weight encoding, model equation or tolerance changed.

The committed component gate compares 1,566,720 products against scalar CPU arithmetic,
covering every finite input encoding and 24 factors including subnormals, non-power-of-two
mantissas, infinities and NaN. Separate gates check row-kernel boundaries, non-finite gate
rejection, invalid geometry and healthy reuse. Full-model qualification uses baseline
`c9b9651`, the unchanged cached E4B package/reference, Rust 1.98.0 offline with two build
jobs, and one model process at a time. Forty-six complete 262,144-word logit rows and
all KV words/lengths/positions match the baseline, including 1/2/7/8/16/31/32/33/63/64-row
chunks, 65-row fallback and 512/513/576/577-token continuation boundaries. The private
candidate's off path independently matches those same 46 states. All 54 timing pairs
also match complete logits and KV state. Actual production-default decoder, Engine and
ordinary text-owner release gates pass; the text gate also checks unchanged Graph opt-in.

Three fresh candidate processes share prepared weights between paired old/new paths.
Each uses one warmup per case/path and six measured pairs per case; AB/BA order alternates
and case order rotates. The predeclared screen requires each process's median paired
latency reduction to reach 5% for decode after 18 tokens, with no greater than 3% regression
for either prefill. All pass:

| Direct call | Per-process median paired latency reductions |
| --- | --- |
| Decode after 18 tokens | 6.18%, 7.36%, 6.93% |
| 16-row prefill | 9.24%, 10.10%, 9.37% |
| 64-row prefill | 11.19%, 10.84%, 10.98% |

Selected short-history steps issue 214 native commands instead of 256, saving one wait
per layer. The chain owns at most 5 MiB + 4 bytes of native per-call payload including
input upload at 64 rows, plus one prepared 128 KiB device table. These exclude driver
and allocator overhead and do not constitute a global physical-memory grant. Whole
geometry validation precedes even input upload; normal synchronous terminal status and
retained-resource ownership remain authoritative.

The first control harness incorrectly required 256 commands even for 65-row fallback,
where existing other chains produce 429. It stopped with exit 1 after capturing that
state. Those valid control rows were reused; only the unfinished cases were continued,
with the restaged 65-row prefix required to match the original bytes and metadata.
Candidate selection is checked against the control's actual count: exactly 42 fewer
commands within scope and no change outside it. The failed control, original failed
multiply preflight, captured source/binaries, raw quality/timing rows, KV data and receipts
remain in `gemma4-metal-ffn-chain/20261027T215000Z`. The device experiment finished within
the original one-hour budget; no candidate numerical or timing cohort was retried.

These are paired direct-decoder results, not server throughput/SLO or physical-pressure
acceptance. No new matched MLX/vLLM/SGLang/llama.cpp/MAX run was performed. Existing
cross-engine quality disagreements remain open; exact preservation does not resolve them.

## Native FFN HTTP screen (2026-10-28)

**Incomplete: observed gains do not pass the frozen serving screen.** The fixed
cutoff interrupted the fourth server process before the three-pair cohort finished.
No workload was shortened, device cutoff extended or measurement retried.

This compares uninstrumented `c9b9651` with `f0cde98` through the real loopback
`serve-gemma` HTTP/TextOwner/Driver/Engine path on the same M3 Max and cached E4B BF16
package. AIPerf 0.13.0 uses seed 42, positive-normal nominal input mean 64/stddev 48,
32-token caps, greedy EOS-enabled generation, 16 profiling requests and two warmups
per phase. Observed inputs span 1–147 tokens and outputs 28–32. Three fresh server
pairs were declared, with baseline/candidate order AB, BA, AB and rotating c1/c4/c8
phase order. The default four active sequences are not four-row physical decode.

The screen requires median paired output-throughput gains of at least 5% at c4/c8,
at least two positive pairs at each, no pair losing over 5%, no concurrency's median
paired p95 TTFT/DONE regression over 5%, and no lower aggregate joint-SLO pass count.
Every completed response, including warmup, must agree in text, core usage and finish.
The diagnostic joint objective is first nonempty content within 2 s and DONE within
8 s of the actual request start, not a product SLO or planned-arrival guarantee.

Eleven of eighteen phases finish: 176 profiling requests and 22 warmups. The interrupted
phase retains another nine completed profiling requests and two warmups. All **209
retained completed profiling/warmup responses** agree. Its in-flight offered-work
total is unreconciled; that phase has no successful audit and is not silently treated
as zero failures.
There is no whole-cohort goodput or repeatability acceptance.

The following descriptive rows include only fully completed, matched phase pairs;
the extra unpaired candidate-c1 phase and interrupted baseline-c1 phase are excluded.
Throughput divides actual committed output tokens by the integer-nanosecond envelope
from earliest request start to latest DONE. Rates pool complete phase durations;
tails pool request observations and are not tail guarantees.

| Concurrency | Matched pairs | Baseline / candidate output tok/s | p95 TTFT (s) | p95 DONE (s) | Joint-SLO passes, baseline / candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| c1 | 1 | 4.305 / 4.729 | 2.718 / 2.369 | 8.896 / 8.334 | 11/16 / 13/16 |
| c4 | 2 | 4.470 / 5.225 | 9.362 / 7.673 | 34.045 / 30.025 | 0/32 / 0/32 |
| c8 | 2 | 4.992 / 5.558 | 38.404 / 34.880 | 62.911 / 56.885 | 0/32 / 0/32 |

The completed c4/c8 pairs show median throughput gains of 16.91%/11.46%, but do not
supply the missing third pair. Joint-SLO goodput is 0.093/0.121 requests/s for the
matched c1 phases and zero at c4/c8. Faster draining therefore still leaves poor
loaded interactivity under these objectives. AIPerf's separate content-window rates
and raw per-request clocks are retained; SSE chunk gaps are not claimed as token ITL.

The new effort budget began at 02:20:05 UTC, with a 03:17:05 device-work cutoff and
03:20:05 cleanup target. Setup caught a shared-Cargo-cache hit producing identical
executables before any inference; the rejected artifacts remain preserved and the
candidate was rebuilt into an isolated target. Main's cache was subsequently rebuilt
from unchanged main sources, preserving its previous release cache. All four model
processes shut down normally. Seven non-GPU AIPerf workers survived the interrupted
client's SIGTERM and required owned-group SIGKILL; their absence was verified before
the cleanup target. Non-device verification and documentation continued afterward.

Evidence in `gemma4-metal-ffn-serving/20261028T023300Z` retains the frozen protocol,
source worktrees/hashes, distinct executables, build failures, manifests, raw/partial
exports, independent reduction, CPU/RSS/aggregate Metal samples and cleanup receipts.
Unified-memory samples are not added together or called physical peaks. No incumbent
native-client cross-check was available: vLLM was absent and the previously rejected
SGLang client was not retried or shimmed. This is not competitive acceptance, sustained
capacity, pressure/recovery, independent task quality or a new MLX comparison. The
existing direct-decoder qualification and selection scope remain unchanged.

## Matched-history entrypoint cost (2026-10-28)

**Partial campaign; the four-process classification gate remains unmet.** The three
complete matched processes place about 99.7% of request wall time inside synchronous
decoder calls. They do not support a large text/HTTP overhead outside those calls.
This does not attribute the older AIPerf timing gap or separate CPU work from GPU waits.

A private instrumented `2fe8274` harness shares one prepared native M3 Max/E4B model
inventory across sequential raw-decoder, direct-Engine, TextOwner/Driver and real
`Server` HTTP owners. Owner assembly uses the ordinary defaults; load and shutdown
are excluded. The HTTP caller is a finite stdlib client, not AIPerf. Two fixed completion
strings encode to the archived 18-token rendered chat prompt and a 113-token seed-42
synthetic prompt. Greedy EOS-enabled generation commits 32 and 28 tokens respectively,
including the latter's suppressed stop token. Raw prefill uses the same 16-token chunks
as the Engine. Each case/mode warms once and measures twice per process.

The observer records every decoder input position, input token IDs and greedy choice;
all logit rows pass shape and finiteness checks. All **90 retained generations**
(60 measured, 30 warmups) match in visible tokens, text, authoritative usage, finish
and complete decoder token histories. HTTP token history comes from the decoder
observer, not retokenizing text. This is not a new full-logit/KV qualification.

The table includes only the three processes with all four modes. Each cell is the
median of their per-process two-request medians, in seconds:

| Prompt | Raw decoder | Direct Engine | TextOwner | HTTP |
| --- | ---: | ---: | ---: | ---: |
| Chat, 18 tokens | 3.698 | 3.702 | 3.693 | 3.726 |
| Synthetic, 113 tokens | 4.295 | 4.326 | 4.491 | 4.304 |

Across every retained per-process/case/mode median, decoder calls account for at
least 99.67% of end-to-end time. The recorded observer cost is at most 0.19% in
those medians. The largest positive paired text/HTTP outside-call increment over
direct Engine is 0.056% of endpoint time. Timing variation occurs inside decoder calls, which include
host algebra, submission, completion waits and possible thread preemption—not just
GPU execution. Background load and clock/thermal conditions were not controlled.
No causal hardware-counter or thread-priority conclusion follows.

The frozen classification required all four processes, at least 90% decoder-call
share throughout for decoder dominance, or a 10% added frontend outside-call share
in at least three processes for a material frontend gap. The first process completed
18 generations, then the harness incorrectly requested `/readyz` instead of the
implemented and documented `/ready`; no HTTP generation reached that server. Those
18 samples and the failure remain retained. Only the three unstarted processes ran
after correcting that setup call; no valid sample was repeated. The native libraries
remain byte-identical across the correction. The missing six samples were not filled
by shortening or retrying the cohort, so no full-gate classification is accepted.

Evidence in `gemma4-metal-entrypoint-cost/20261028T040100Z` retains the protocol,
source snapshots, both executables, exact per-step histories/times, raw SSE, independent
reduction, process/aggregate Metal samples and cleanup receipts. Device work finished
within its distinct 90-minute effort budget. The first test process exits 101; the
remaining three finish and retire normally. All owned groups are absent, with no
forced cleanup. No production code, kernel, precision policy, dependency or main build
cache changed. This is cost attribution, not a throughput improvement, serving SLO,
physical-pressure, cross-engine or broad task-quality acceptance.

## Native-command cost (2026-10-28)

A separate private profile of `d75402e` completes its three-process, **36-generation**
cohort through ordinary `TextOwner::load_gemma` with default Engine/Driver scheduling
and native FFNs. It does not fill the earlier entrypoint campaign's missing samples.
The pinned BF16 E4B package on M3 Max, the 18/113-token completion strings, 16-token
prefill chunks, EOS policy and 32-token cap remain unchanged. Each process loads one model and
owns one execution loop; case order rotates. Each case runs an alternating off/on
warmup pair and two measured off/on pairs: 24 measured generations and 12 warmups.
A fixed 100 ms pause precedes each request outside its timer.

All 36 outputs match the frozen reference in visible IDs, text, usage, finish and
complete ordered decoder input/choice histories. Every logit row passes shape and
finiteness checks. The 18 collection-on requests retain **612 decoder steps and
130,968 completed native command buffers**. Every traced step has 214 buffers, derived
from the records rather than assumed for other shapes. Equivalent steps have identical
operation counts. This is not a new full-logit/KV numerical qualification.

The recorder preserves native preparation, commit, wait, status and executor-retirement
order. Host timestamps cover command construction/owner acquisition through checked
terminal completion. Preparation ends immediately before commit; commit and completion
wait have separate timestamps. Status/retirement ends the tracked command region.
Their nonoverlapping regions fit inside each decoder step. The remainder includes
host algebra, allocation, upload/readback outside command construction, resource drops,
observer work and possible preemption; it is not pure CPU computation.

Only after successful `Completed` does the recorder read the retained buffer's
`GPUStartTime`/`GPUEndTime`. The installed SDK specifies host seconds. All intervals are
positive, serial/nonoverlapping and no longer than their corresponding host commit/wait
envelope. GPU intervals are **nested** within host regions, not an additive cost, GPU
busy time or an isolation of individual kernels. Collection is bounded to 8,192 records
per step, retains journal capacity and holds no GPU resources. Serialization occurs
after generation termination.

Each cell below is the median of three process values; each process value is the median
of its two measured collection-on requests. Fractions are calculated within requests
before aggregation, so separate column medians need not add. Wall time sums all steps
in that phase: two/eight prefill steps and 31/27 decode steps for the two prompts.

| Prompt / phase | Summed step wall, ms | Preparation, % | Commit, % | Completion wait, % | Nested GPU intervals, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18-token prefill | 533.86 | 0.49 | 0.27 | 93.21 | 72.22 |
| 18-token decode | 5,426.01 | 0.58 | 0.34 | 94.35 | 69.32 |
| 113-token prefill | 2,258.86 | 0.47 | 0.26 | 93.45 | 73.06 |
| 113-token decode | 4,915.45 | 0.62 | 0.36 | 94.22 | 69.46 |

Status/retirement accounts for under 0.011% of step wall in these medians; the
outside-native remainder is 4.72–6.17%. Across process medians, GPU intervals cover
67.92–73.47% of step wall. The `native gated FFN` buffers retain 66.14/68.35% of GPU
intervals in the two prefill cohorts and 51.80/49.73% in decode. These buffers include
the six-dispatch RMS/projection/activation chain, not GEMM alone.

All six process/case median paired collection-on/off request-wall ratios pass the
frozen [0.95, 1.05] gate: observed medians are 0.9816–1.0449. Individual pair ratios
range from 0.9552 to 1.0578. Off mode retains the common history/finiteness observer
and uses the same instrumented binary, not untouched production. Recorded native
collection and step-observer costs are below 0.06% and 0.13% of step wall respectively
in the table's medians. Neither paired timing variation nor those recorded spans
measure pure profiler overhead; host/device load and clocks remain uncontrolled.

Only **113-token prefill** meets the frozen GPU-interval-dominance criterion of at
least 70% in every process median. The other phase cohorts meet none of the declared
priority thresholds: outside-native work is below 20%, preparation below 15%, and
GPU intervals remain above the 60% ceiling for submission/queue/lifecycle dominance.
Completion waits dominate observed wall time, but their difference from GPU intervals
does not isolate driver work, queueing, notification latency or thread scheduling.
This narrows the timing account without establishing a causal synchronization fix,
a speedup, cross-engine quality equivalence or an explanation of the older AIPerf gap.
Do not compare these absolute clocks with older uncontrolled cohorts as a regression.

Evidence in `gemma4-metal-native-cost/20261028T063156Z` retains the frozen protocol,
source worktree, isolated release executable, checkpoint identities, raw per-step
command timestamps, on/off samples, independent reductions and process/aggregate Metal
observations. All three processes exit 0, shut down physically and leave no owned
group behind; no forced cleanup or retry occurs. Device work finishes within the
separate 60-minute budget. No production source, shader, precision policy, dependency
or main build cache changes.

## Single-row FFN fusion screen (2026-10-28)

**Numerical checks pass; the frozen performance gate fails. No variant is promoted.**
A private candidate based on `df511af` fuses the single-row Gate and Up projections,
GELU-table lookup and integer BF16 product. It targets only native E4B FFNs on M3 Max
with hidden/intermediate widths 2,560/10,240. Each projection retains ascending-k FP32
additions and its BF16 rounding boundary before the unchanged lookup/product. The
FFN chain has four dispatches instead of six, still in one checked command buffer.
It omits two 20 KiB Gate/Up intermediates per selected call; that is a logical payload
reduction, not a measured physical-memory bound. Other shapes and Graph keep their
existing paths. Submission, terminal completion and invalid-Gate handling are unchanged.

The frozen numerical cohort compares 46 complete states per mode, including
1/2/7/8/16/31/32/33/63/64/65-row chunks and the 512/513/576/577-token window cases
with continuation. All 262,144 logits, all KV words, cache lengths and positions
match exactly. Across these state pairs, the comparison includes 12,058,624 logit
words, 175,644,672 KV words and 11,612,160 selected per-layer post-product words per
mode. All are finite. The 92 control logit/KV files also match the independently
archived control from the earlier native-chain qualification. Focused checks in both
modes preserve invalid-Gate rejection, nonfinite-Up results and executor reuse.

Three fresh processes each load one model and run one off/on warmup pair plus six
measured pairs for each case below: **90 measured pairs and 30 warmup calls** in total.
Case order rotates and pair order alternates. Decode histories are prepared through
16-token control chunks outside the timer; a 100 ms pause also stays outside it.
Every measured pair retains identical full logits, KV words and cache lengths.
Product capture is disabled during timing, and serialization follows each timed call.
The direct decoder probe does not add an HTTP or ordinary-TextOwner acceptance claim.

The predeclared gate requires at least 5% median paired reduction in **every process
for every decode history**, and no more than 3% median prefill regression per process.
Cells show the median of six `1 - candidate_ns / control_ns` reductions, not a ratio
of separately pooled medians; positive values mean faster:

| Process | Decode after 18, % | Decode after 129, % | Decode after 513, % | Prefill 16, % | Prefill 64, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.95 | -3.12 | -7.06 | 11.90 | -7.83 |
| 1 | -0.45 | 2.41 | -6.55 | -11.60 | 10.41 |
| 2 | -11.62 | -13.35 | -10.62 | -16.97 | -2.41 |

All nine decode cells fail the gain requirement; three prefill cells fail the
regression limit. Prefill does not select the fused kernel, yet its process medians
swing from -16.97% to +11.90%. Load and clocks remain uncontrolled. This rejects
promotion under the declared screen, not a causal claim that fusion always slows
decode or changes prefill work. Do not repeat the unchanged candidate without new
implementation or measurement evidence.

Evidence in `gemma4-metal-fused-gateup/20261028T070634Z` retains the protocol,
private source, isolated release executable, checkpoint identities, raw full-state
files, timing pairs and process/aggregate Metal observations. All three processes
exit 0 with natural model retirement and no surviving owned group; no retry or
forced cleanup occurs. Device work finishes at 07:23:15 UTC, before the separate
07:57:06 cutoff. Production source, shaders, selection, precision policy, dependencies
and the main build cache remain unchanged. Production workspace/CUDA-feature/Metal
suites are not rerun for this documentation-only result; the unchanged implementation
retains its `f0cde98` qualification. The experiment's isolated release build and all
three device tests pass.

## Current Metal HTTP serial versus burst smoke (2026-11-22)

Release Metal CLI at `3e5dfd3` on the 40-core M3 Max, macOS 26.7.3, with the
pinned BF16 E4B snapshot `ee0ef6023621cff504d758262d4e04895a5af4a2`. The ignored
Metal decoder gate separately matched all four archived greedy tokens and its
common-history row checks. For HTTP, one fresh loopback `serve-gemma` process
served a warmup followed by serial, four-way burst, burst, serial on the same
four prompts. Each streaming raw completion uses greedy EOS-aware decoding and
an eight-token cap; usage and `[DONE]` were required, and the client read to EOF.

| Prompt tokens | Consumed output | Serial first content | Burst first content | Serial start to EOF | Burst start to EOF |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 8 | 307–308 ms | 310–1,934 ms | 1.91–1.97 s | 8.07–10.46 s |
| 8 | 8 | 290 ms | 279–842 ms | 1.96–1.97 s | 8.56–8.96 s |
| 113 | 2 | 3.02 s | 9.51–10.46 s | 3.27 s | 10.08–11.11 s |
| 337 | 2 | 8.34–8.93 s | 14.88–15.86 s | 8.56–9.20 s | 15.11–16.12 s |

Times are from client start, including queueing and transport. All four cohort
repetitions match the baseline text, usage and finish reasons per prompt.
Server counters report 17/17 including warmup, no rejection, failure, abandonment
or deadline, and clean SIGTERM exit. The first startup-only attempt used a bad
parsed port (trailing semicolon); it sent no traffic and is not counted.

This is a one-process smoke, not a comparative SLO or memory qualification. The
short requests' completion tails grow substantially in bursts containing long
prefills. Profile the physical work and publication timing before choosing a
Metal change; the client clocks alone do not isolate the mechanism. Raw SSE,
metrics, exact prompts and binary identity are local in
`benchmarks/results/qualification/gemma-metal-current-http-20261122T171231Z`.

### Offer settlement trace (2026-11-22)

A separate release build at `9e653f5` with private host timestamps repeated two
four-way bursts of the same prompts after one warmup. Text, usage and terminal
reasons match both corresponding uninstrumented bursts; all nine requests
finish and the server exits cleanly. Instrumentation records entry/exit of each
serial model row, whole-offer execution return, and the driver's delivery scan
following the completed `Engine::step`. It does not timestamp internal GPU
operations, engine commit, or socket publication. This is a diagnostic of where
rows wait, not a paired timing comparison: absolute HTTP latencies differ
substantially from the smoke and no observer-overhead result is claimed.

The 58 offers contain 39 decode rows, 56 16-token state-only prefill rows and
nine final prefill rows. Median 16-token prefill row time is 161 ms. In mixed
phase offers, 26 decode rows wait another **161–1,102 ms (median 421 ms)** after
the physical row returns before the offer's execution returns. In the worst
case an early decode row waits for another 249 ms decode and two 418–434 ms
prefills. The driver's post-step delivery scan takes **4 µs median / 30 µs max**;
those times are scan duration, not total settlement-to-wire latency.

This isolates a material serial mixed-offer wait before publication. Compare
bounded decode-only and prefill-only offers against the same arrivals, preserving
full-offer commitment and checking that prefill still progresses under ongoing
decode. Do not publish rows early just to bypass the measured wait. The larger
physical cost still requires faster prefill/model batching. Patch, script, raw
rows and response samples are local under
`benchmarks/results/qualification/gemma-metal-offer-trace-20261122T172510Z`.

### Phase-separated offer A/B (2026-11-22)

Four fresh Metal HTTP processes at `93de94c` plus a private scheduler-only patch,
in control/split/split/control order, each served a warmup and two copies of the
same four-way burst. Both roles used the same binary and physical decoder path.
The split candidate offers runnable decode alone; when none is eligible it offers
prefill. After the existing eight-step decode-only limit it first attempts one
aged prefill row alone, falling back to decode if no prefill is eligible. It does
not change offer commitment, per-row prefill width, cache ownership or the frontend.
All 36 streams including warmups completed, matched the original smoke's text,
usage and finish reasons for their prompts, and all servers exited zero.

| Prompt tokens | Median first content, control → split | Median EOF, control → split | Median per-request max content gap, control → split |
| ---: | ---: | ---: | ---: |
| 5 | 273 → 273 ms | 7,442 → 1,722 ms | 1,234 → 219 ms |
| 8 | 1,652 → 2,718 ms | 9,229 → 4,177 ms | 1,216 → 236 ms |
| 113 | 9,229 → 9,410 ms | 9,869 → 9,655 ms | — |
| 337 | 14,774 → 14,334 ms | 15,032 → 14,583 ms | — |

Times are from each client's own start; max gaps are between nonempty SSE
content frames, not individual GPU token intervals. The long prompts emitted
only one nonempty frame per stream. The shorter prompts complete much sooner,
but the eight-token prompt starts later; batch completion remains dominated by
the long prompt. Long prompts did progress in this finite cohort, but eight-token
output caps cannot establish fairness under sustained decode arrivals. No
production policy adopted. If pursuing the scheduler lever, compare a bounded
short/final-prefill opportunity with this control under sustained inputs and
explicit joint latency objectives; improve physical prefill cost independently.
Raw client records, counters, executable identity and private patch are local in
`benchmarks/results/qualification/gemma-metal-phase-ab-20261122T181410Z`.

### Short final prefill allowance (2026-11-22)

A second private A/B at `cb169ab` used the same four-process/two-burst protocol,
with pure phase separation as the control. The candidate permits at most one
final prefill of up to eight tokens beside runnable decode, subject to the
existing offer budget and output credits. It still isolates aged prefill and
never adds a nonfinal prefill beside decode. All 36 requests completed, and each
measured response matched the original smoke's text, usage and finish reason.
All servers exited zero.

| Prompt tokens | Median first content, split → allowance | Median EOF, split → allowance | Median max content gap, split → allowance |
| ---: | ---: | ---: | ---: |
| 5 | 177 → 179 ms | 1,284 → 1,602 ms | 161 → 217 ms |
| 8 | 1,296 → 342 ms | 2,036 → 1,706 ms | 161 → 212 ms |
| 113 | 4,236 → 4,226 ms | 4,347 → 4,335 ms | — |
| 337 | 6,638 → 6,622 ms | 6,755 → 6,738 ms | — |

This recovers first-content latency for the second short prompt in this sample
at the expense of larger decode gaps and slower completion of the first.
Absolute timings are not comparable to the earlier A/B; even this control has
one materially slower burst, retained in the results. The finite cohort does
not justify the eight-token cutoff or policy promotion. The strongest next
question is how to reduce the cost of long physical prefill, rather than
continuing to trade short-request latency on this fixture. No production code
retained. Raw results, runner and patch:
`benchmarks/results/qualification/gemma-metal-short-final-ab-20261122T182200Z`.

### Wider physical prefill screen (2026-11-22)

One release Metal decoder process on the same Mac and pinned E4B package used
prefixes made by cycling the archived chat token IDs. The temporary extension
of `metal_decoder_reproduces_the_archived_greedy_tokens` ran 16-, 32- and 64-row
partitions after resetting continuation, then compared full finite logits and
three teacher-forced continuation rows per partition. All compared rows were
bit-identical; the existing archived four-token gate also passed. The 513-token
case crosses the preset local attention window. These are synthetic common
histories, not a task-quality evaluation.

| Prompt tokens | 16-row prefill | 32-row prefill | 64-row prefill |
| ---: | ---: | ---: | ---: |
| 113 | 3,013 ms | 2,214 ms | 1,420 ms |
| 337 | 8,879 ms | 6,211 ms | 3,765 ms |
| 513 | 11,798 ms | 5,331 ms | 4,408 ms |

Clocks cover direct decoder prefill including its output head/readback per chunk;
continuation, load and reset are outside the timing. One sample per cell, fixed
order, no interference or memory-peak proof: the magnitude warrants a controlled
A/B, not a speedup claim for HTTP. A 64-row isolated prefill path is worth testing
before building a new kernel. Keep wide prefill out of decode offers until the
latency trade-off is measured; compare measured time, first content, max content
gaps, completion and live memory under mixed arrivals. Do not globally raise
`SchedulePolicy`'s default from these direct timings. No production code changed.
Private patch and log: `benchmarks/results/qualification/gemma-metal-wide-prefill-20261122T200808Z`.

### Wider idle prefill through HTTP (2026-11-23)

Four fresh release Metal HTTP processes at `9d3d1ed` plus a private patch ran
in 16/64/64/16 order, with a warmup and two identical four-request bursts each.
Both roles use phase separation and the same 16-token aged-prefill cap. Only
when no decode row is runnable can the candidate offer up to 64 prefill tokens
per row; the aggregate offer budget is unchanged. All 36 requests including
warmups finished, all measured outputs matched the original text/usage/finish
per prompt, and all servers exited cleanly.

| Prompt tokens | Median first content, 16 → 64 | Median EOF, 16 → 64 | Median max content gap, 16 → 64 |
| ---: | ---: | ---: | ---: |
| 5 | 288 → 449 ms | 1,804 → 2,966 ms | 220 → 369 ms |
| 8 | 2,570 → 1,795 ms | 3,818 → 4,289 ms | 225 → 367 ms |
| 113 | 9,151 → 5,902 ms | 9,380 → 6,038 ms | — |
| 337 | 14,647 → 8,180 ms | 14,829 → 8,376 ms | — |

The long-prefill gain survives the HTTP path, but merely excluding *currently
runnable* decode does not protect a short prompt whose first token becomes ready
inside a wide prefill offer. Nor does it preempt a wide offer when new work arrives.
These are client timings, not an attribution of each gap; admission order varied
and no sustained-arrival, memory-pressure or fairness gate ran. Do not promote this
policy. A useful next comparison bounds the lifetime of a wide offer (e.g. one
wide row and isolation from prompt-final work), then tests arrivals during it.
The source patch was removed. Evidence is in
`benchmarks/results/qualification/gemma-metal-idle-wide-ab-20261123T011606Z`.

### One wide row with arrivals during prefill (2026-11-23)

Four fresh release Metal HTTP processes at `bba8bc1` plus a private patch ran in
16/64/64/16 order, with one warmup and two staggered four-request trials each.
The 337-token prompt starts at the planned origin; the 5-, 8- and 113-token
prompts follow at 90, 550 and 850 ms. The largest observed client start lag was
5.04 ms. Both variants isolate decode and aged prefill, and when decode is not
runnable they first offer prompt-final rows that fit the ordinary 16-token cap.
Only when no such row is eligible do they offer **one** prefill row with the
candidate cap. Unlike the earlier wide A/B, this keeps a final short prompt out
of a wide offer with a long prompt. All 36 requests completed, measured text,
usage and finish reasons matched the original smoke, and all servers exited zero.

| Prompt tokens | Median first content, 16 → 64 | Median EOF, 16 → 64 | Median max content gap, 16 → 64 |
| ---: | ---: | ---: | ---: |
| 5 | 911 → 983 ms | 2,333 → 2,416 ms | 225 → 227 ms |
| 8 | 2,159 → 2,214 ms | 3,698 → 3,693 ms | 232 → 236 ms |
| 113 | 8,605 → 5,905 ms | 8,824 → 6,050 ms | — |
| 337 | 14,138 → 7,647 ms | 14,382 → 7,781 ms | — |

The long-prompt gain survives the one-row bound, with similar short-request
median streaming gaps. First content for short requests still moves later.
These two pairs do not isolate each arrival's device overlap, bound memory, or
prove progress when new final-prefill rows continually arrive. The prototype's
final-row priority in particular needs a fairness bound independent of the
existing decode-only step counter before general use. Keep production unchanged;
qualify sustained arrivals, backpressure and memory before selecting a default.
Raw evidence and removed source patch are local in
`benchmarks/results/qualification/gemma-metal-one-wide-arrivals-20261123T012126Z`.

### FIFO single-row wide prefill under recurring arrivals (2026-11-23)

Four fresh release Metal HTTP processes at `7ed10a3` plus a private patch ran
in 16/64/64/16 order. The control and candidate both remove final-prefill
priority: when decode is not runnable they take one eligible prefill at the
head of the existing ready queue and return unfinished rows to its tail.
Decode runs in a separate offer; after eight decode-only submissions one aged
prefill can run at the ordinary 16-token cap. Only the idle prefill width differs.
The two policies use the same executor, physical operations, and transport.

After a 337-token warmup, a fresh 337-token request starts at time zero;
thirteen alternating 5-/8-token requests arrive every 330 ms starting at 125 ms.
All request output caps are two, with greedy EOS-aware streaming. Largest
client-side start lag was 5.06 ms. All 60 requests across the four processes
completed without rejection, failure or abandonment; all 56 measured texts,
usage and finish reasons matched across repetitions and policies. Every server
exited zero. Ranges below are over the two processes per role; the short-request
column takes the median of the thirteen short requests within each process.

| Idle prefill cap | Long first content | Long EOF | Short median EOF | Worst short EOF |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 11.49–13.06 s | 11.63–13.32 s | 2.40–2.55 s | 3.46–3.85 s |
| 64 | 4.94–5.46 s | 5.08–5.60 s | 2.50–3.00 s | 3.42–3.73 s |

The wide-row gain survives removing final-row priority. One wider nonpreemptive
row can still delay short work: the first short request completed in 1.56–1.63 s
versus 1.01–1.05 s at width 16. This finite arrival train shows continued service,
not a wall-clock fairness guarantee under persistent load. It does not exercise
stalled clients, cancellation during a wide offer, or measure live memory.
There is no reason to retain the earlier unbounded short-final priority on
this evidence. The private patch was removed; raw data and runner are in
`benchmarks/results/qualification/gemma-metal-fifo-sustained-20261123T014229Z`.

**Midpoint check.** Six fresh processes used the identical executable, runner
and arrival trace in 16/32/64/64/32/16 order. All 90 requests including warmup
completed; all 84 measured responses retained the same text, usage and finish
reasons, with no rejection, failures or abandonment. Every server exited zero.
Largest client start lag was 10.06 ms. The 32-row control did not recover most
of the 64-row gain and did not consistently improve short-request latency:

| Idle prefill cap | Long EOF | Short median EOF | Worst short EOF |
| ---: | ---: | ---: | ---: |
| 16 | 13.84–16.31 s | 2.53–3.58 s | 4.25–5.66 s |
| 32 | 9.20–12.01 s | 2.62–3.66 s | 3.52–5.75 s |
| 64 | 5.92–6.08 s | 3.03–3.32 s | 4.22–4.59 s |

Cross-process variation prevents ranking the short path; it does not erase
the long-path ordering in this cohort. Advance 64 rather than 32 to cancellation,
stalled output and memory tests. Keep defaults unchanged pending those checks
and broader latency evidence. Raw records:
`benchmarks/results/qualification/gemma-metal-fifo-midpoint-20261123T014650Z`.

**HTTP cancellation and overload.** The same private release executable ran
separately at widths 16 and 64 with only two HTTP generation slots. Each of
three iterations opened two 337-token streams, verified both slots were
occupied, and sent a third request, which returned 503 with `Retry-After: 1`.
The client closed one long stream 1.7–33.5 ms after launch; the healthy peer
and a subsequent short request both delivered successful terminal SSE.
Each iteration adds exactly one rejection, one abandonment and two
completions. Both servers exited zero after SIGTERM. This measures recovery
at the HTTP boundary, not the exact cancellation point relative to command
submission or reclamation. The test did not prove socket backpressure.

Sampled process RSS at roughly 100 ms intervals reached 15,031,728 KiB at
width 16 and 15,060,864 KiB at width 64 (about 28 MiB more in this run).
Process RSS does not bound Metal allocations or transient unified-memory
peaks. Raw counters and samples:
`benchmarks/results/qualification/gemma-metal-fifo-lifecycle-20261123T015347Z`.

**Typed policy gate.** The Rust runtime now exposes opt-in
`PrefillScheduling::Separate { idle_chunk_tokens }` on `SchedulePolicy`. The
release Metal decoder test additionally runs an owned driver with width 64 and
a one-event delivery channel. A 129-token peer finishes while a 32-token
stream is left unread; the stalled stream observes cancellation and the driver
shuts down cleanly. The archived four-token and common-history Metal decoder
checks still pass. Runtime contract tests check the exact phase/aging behavior
and credit isolation. This tests bounded driver backpressure, not a stalled
TCP socket or a Metal memory upper bound. Ordinary assembly still selects mixed
offers. Local device log:
`benchmarks/results/qualification/gemma-metal-typed-policy-20261123T032720Z`.

**Allocation sampling through typed HTTP assembly (2026-11-23).** Two fresh
processes at `8d5cfc9` plus a private loader override replayed the recurring
arrival cohort, width 16 then 64, with the same typed phase-separated policy.
Both completed 15/15 including warmup, with matching measured text, usage and
finish reasons, zero rejections/abandonments/failures, and clean SIGTERM exit.
An in-process observer sampled `MTLDevice.currentAllocatedSize` and this
process's `TASK_VM_INFO` footprint and lifetime ledger. The observer did not
retain model buffers; no production observer or override was committed.

| Idle cap | Device counter sampled max | Process footprint ledger peak | Final sampled device counter |
| ---: | ---: | ---: | ---: |
| 16 | 14,928,461,824 B | 15,378,132,248 B | 606,208 B |
| 64 | 14,931,804,160 B | 15,397,383,472 B | 606,208 B |

The wider run adds 3.19 MiB to the sampled device counter and 18.36 MiB to the
process footprint ledger peak in this pair. There were 9,151/5,582 samples at
median 2.52 ms intervals, with maximum gaps of 24.25/69.50 ms. These counters
overlap on unified memory and must not be added. Sampling can miss transient
device allocations; one ordered pair and sampling do not establish a hard
physical bound or a timing comparison. This is evidence against a large
persistent allocation increase for this workload, not a substitute for a
resource grant or broader serving qualification. Raw records, observer source
and removed override are local in
`benchmarks/results/qualification/gemma-metal-wide-alloc-20261123T045925Z`.

### Typed wide prefill versus ordinary mixed scheduling (2026-11-24)

Eight fresh M3 Max HTTP processes used the same release executable as the
allocation pair, without the sampler. The control left the loader override
unset (ordinary mixed scheduling); the candidate selected typed separate
scheduling at idle width 64. This comparison changes both offer composition
and idle width. Each process warmed up once, then served two longer prompts
(337/114 tokens, output cap four) and ten short prompts (5/8 tokens, cap eight).
In the sparse cohort the second long prompt arrived at 600 ms and short
requests started at 150 ms, 470 ms apart. In the burst cohort those values were
140, 170 and 50 ms. Run order (cohort/policy): sparse/mixed, burst/64,
burst/mixed, sparse/64, sparse/64, burst/mixed, burst/64, sparse/mixed.
The pinned Gemma 4 E4B BF16 snapshot was `ee0ef6023621cff504d758262d4e04895a5af4a2`.

All 104 requests completed, including warmups; all 96 measured responses matched
text, usage and finish reason by case within each cohort. No request was rejected,
failed or abandoned. Maximum client start lag was 10.11 ms. The table gives
ranges over the two fresh processes per policy and cohort, in seconds. The
streaming gap is the longest interval between nonempty SSE content events;
it is not token-level ITL.

| Cohort / policy | 337-token first content | Short median EOF | Worst content gap | Origin to last EOF |
| --- | ---: | ---: | ---: | ---: |
| Sparse / mixed | 10.25–20.31 | 8.64–18.84 | 0.555–1.137 | 14.01–26.70 |
| Sparse / separate 64 | 9.55–11.62 | 5.69–10.16 | 0.194–0.272 | 12.33–19.31 |
| Burst / mixed | 12.13–20.20 | 12.88–19.90 | 1.201–1.213 | 19.95–26.13 |
| Burst / separate 64 | 9.43–15.80 | 7.44–12.55 | 0.108–0.239 | 12.14–21.08 |

The clearest separation was in worst streaming gaps. Wall-clock outcomes varied
substantially between repetitions, including warmups; overlapping ranges do not
support a stable TTFT or throughput multiplier. These short, loopback cohorts
neither establish a serving SLO nor test memory pressure. Keep the policy opt-in;
a promotion comparison needs more repetitions under controlled host conditions
and a prespecified latency objective and pressure cohort. Raw streams, analyzer
and private loader override: `benchmarks/results/qualification/gemma-metal-mixed-vs-separate/`.

## Native HTTP versus stock MLX diagnostic (2026-10-24)

**Actual HTTP protocol and accounting pass; the predeclared matched-result gate
fails. No quality-equivalent serving speed ratio is accepted.** Identical synthetic
prompts produce different greedy continuations on three distinct inputs. This does
not establish which decoder, if either, is wrong.

### Serving contract and offered work

The same 40-core M3 Max, 128 GiB host runs macOS 26.6.2, Xcode 27.1 with SDK 27.0,
and Rust 1.98.0. The archived Ribn release CLI is built from `2e31d75` (production
implementation unchanged from `7e92576`); its SHA256 is
`10925f0f91adf665ca7942c0e8c7ab71f95e74c06912e20411fc9944dec2ac84`.
The stock MLX-LM/MLX wheels and unconverted BF16 snapshot remain those in
[Pinned inputs and implementations](#pinned-inputs-and-implementations).
AIPerf **0.13.0**, Python 3.13.11, Transformers 5.20.1 and tokenizers 0.23.3 drive
both endpoints through the unchanged `benchmarks/endpoint.py` runner. Installed
sources, native libraries, executable and all nine package assets are byte-pinned
and verified after the run; no environment, dependency or model pin changes.

Run these servers separately, never concurrently, using the pinned MLX environment
and archived native Metal executable:

```sh
"$RIBN_NATIVE_BINARY" serve-gemma "$RIBN_GEMMA_PACKAGE" \
  --bind 127.0.0.1:9000 --model-name default_model \
  --max-connections 16 --max-requests 8 --max-output-tokens 8 \
  --connection-deadline-secs 120

"$MLX_PYTHON" -m mlx_lm.server --model "$RIBN_GEMMA_PACKAGE" \
  --host 127.0.0.1 --port 9001 --prompt-cache-size 0 --temp 0
```

Both use raw streaming `/v1/completions`, model alias `default_model`, temperature
zero and EOS enabled. No request seed is sent: a seed would disable stock MLX
batching even for greedy generation. AIPerf's dataset seed is 42. There is no adapter,
speculative decoder or weight/KV quantization. Each server owns one model inventory;
Native remains Ribn's CLI/HTTP policy. Ribn keeps its four-active-sequence/16-token
prefill defaults; MLX keeps its 32-decode/8-prompt batch and 2,048-token prefill defaults.
These are different execution policies, not equal physical work. Native has no retained
prefix reuse; MLX's cache entry limit is zero and every reported cached-token count is
zero. This disables retained prompt reuse, not active-KV memory allocation.

Before load testing, each server passes **13 HTTP checks**: twelve separate one-token
continuations at the archived common histories, including the 511/513 sliding-window
cases, plus the four-token greedy chat response. Raw prompt strings round-trip to the
exact submitted IDs in both tokenizers. Window continuations preserve teacher-forced
histories; they are not incorrectly treated as a four-token greedy rollout. Expected
visible text, usage and terminal behavior agree with the CPU archive. HTTP does not
expose generated token IDs or full logits, so these checks add neither full-row
numerical acceptance nor a distribution/task-quality equivalence budget.

The plan calls for three fresh paired server processes, with reversed engine order
in the second pair. Each server runs three repetitions of each workload below, with
balanced workload ordering, **eight profiling requests plus one retained warmup** per
trial. All requests have a four-token cap, not an assumed output count.

| Workload | Nominal input mean / stddev | Concurrency | Nominal requests/s |
| --- | ---: | ---: | ---: |
| Short c1 | 18 / 0 | 1 | unlimited |
| Short c4 | 18 / 0 | 4 | unlimited |
| Variable input | 64 / 32 | 4 | 1, constant |

### Observed gate failure

The first pair completes **18 valid trials: 144 profiling requests and 18 warmups**.
All nine paired trial groups have identical issued prompt multisets, caps, temperatures
and input-token counts, including warmups. Profiling usage totals **5,268 input and
576 output tokens** across both engines. All 144 profiling requests actually generate
four tokens and finish with Length. There are no failed or invalid benchmark streams.

Nevertheless, **12 of 72 paired profiling outcomes differ in visible text**, across
three distinct prompts; warmup outcomes match. One 18-token prompt yields
` horum MIST` from Native, versus ` horum harum hor` from MLX at c1 and
` quickly quickly` at c4, each reporting four tokens. Count agreement is not output
agreement. These HTTP observations alone do not distinguish numerical sensitivity,
batching behavior or a decoder defect. MLX is not substituted for an independent oracle.

The runner stops before the remaining two server pairs, as declared before clocks.
Both servers exit zero after SIGINT, with their owned process groups retired; all
18 client groups also retire successfully. The cohort wrapper exits **1** at the
matching assertion, not because of a client/protocol failure. No paired latency,
throughput or target-meeting goodput ratios are published from this incomplete cohort.
Exact visible-output agreement was a conservative eligibility screen, not a claim
that independently reordered BF16 implementations must be bit-identical. Resolve
independent common-history numerical/margin and task-quality acceptance on the divergent
inputs, including batching scope, before accepting an incumbent serving comparison.
Do not choose a new tolerance or remove these prompts merely to pass this screen.

### Common-history numerical follow-up

A separate diagnostic retains all three divergent prompts and adds two nondiffering
controls from the same HTTP cohort. Native's public decoder API, with default 16-token
prefill chunks, reproduces all five archived four-token HTTP responses exactly. Its
actual greedy IDs then define **20 shared prediction histories**, rather than comparing
free-running outputs after divergence. No prompt, BOS policy or output cap is changed.

The independent CPU reference uses its existing pinned Torch 2.14.0 / Transformers
5.20.0 environment, eager attention and two threads, in separate BF16 and FP32 model
processes. Both consume the exact Native histories. FP32 changes arithmetic, including
embedding-scale rounding; it is a higher-precision diagnostic, not ground truth.
Stock MLX-LM uses its unchanged pinned environment and `BatchGenerator`, with scalar
or four identical prompt/history rows. Native chunks its initial prompt, CPU forwards
the whole prompt, and MLX separates the last prompt token from prefill. These are
common logical histories, not identical physical reductions or cache construction.

A private observer records MLX's post-softcap raw logits, original BF16 normalized
logprobs and stock sampled IDs. Ten fixed-batch observer-off/on pairs match delivered
IDs and normalized-row hashes exactly. A separate teacher-forced mode records the stock
prediction **before** replacing the next input with Native's predetermined ID; its
forced delivery is not reported as stock greedy output. All **60 Native/CPU logit rows**
and **500 MLX raw/normalized rows** have 262,144 finite elements. The MLX count includes
identical four-row replicas and the stock generator's one-token lookahead, not 500
independent prediction points.

MLX's raw and normalized argmax agree at **all 250 captured sampling rows**. Thus the
normalization/sampling stage does not explain these captured winner differences.
Batch width does change raw model logits: scalar/four-identical-row greedy runs
reproduce the 18-token prompt's ` horum harum hor` / ` quickly quickly` split without
HTTP. This does not reconstruct the original server's heterogeneous batch membership.
Across the five implementations/policies, winners differ at four shared prediction
points; the two controls' eight points agree. The independent CPU BF16 and FP32 winners
also differ at three points, so neither stock MLX nor precision voting identifies a
defective decoder.

The following are **descriptive maxima over the 20 shared histories**, computed after
shape/finiteness checks with FP64 reductions and unit-temperature softmax of post-softcap
logits, not the greedy requests' degenerate sampling distributions. KL is
`KL(CPU FP32 || candidate)` in nats; each column's maximum is taken independently.

| Candidate | Maximum KL | Maximum total variation |
| --- | ---: | ---: |
| Native Metal BF16 | 0.3844 | 0.3526 |
| Stock CPU BF16 | 0.8505 | 0.5319 |
| Stock MLX BF16, scalar | 0.1669 | 0.2325 |
| Stock MLX BF16, four identical rows | 0.2599 | 0.3506 |

These are not merely harmless argmax ties: CPU FP32 top-two gaps at the four differing
points range from 0.0874 to 0.7113 logits, and distribution differences can be substantial.
This selected diagnostic set establishes neither model accuracy nor an acceptable
numerical/task-quality budget. The matched-result gate remains failed. Further
localization and independent task-quality acceptance are still needed before accepting
a quality-equivalent serving comparison; no tolerance is fitted to these errors,
production arithmetic is unchanged, and no additional performance cohort is run.

A further **layer-boundary trace of the unchanged 18-token prompt** matches Native and
independent CPU prefill chunks at 16 tokens, followed by the same forced continuation.
Private host-buffer snapshots add no GPU operations. Native trace-off/on reproduces
all five call-level logit rows exactly, including the first 16-token prefix, and both
modes reproduce the four archived Native prediction rows. CPU BF16 and FP32 each pass
the same five-row observer-neutrality check. All **1,395 stage tensors** across Native,
CPU BF16 and CPU FP32 are finite and shape-checked; off/call/prediction copies add 28
verified tensors. These include every token row at all 42 layer outputs, not just scalars.

Native and CPU BF16 embedding and PLE lookup tensors are bit-identical at all five
calls. The first unequal boundary is the raw PLE projection: **41 of 172,032 values**
in the first 16-token block differ, and 59 coordinates differ across all five calls.
An independent replay uses the actual identical BF16 inputs and pinned weight rows.
Exact integer dyadic summation, rounded directly to BF16 ties-even, agrees with Native
at 8 of those already-disagreeing coordinates, CPU at 48, and neither at 3; 70
predeclared matching controls agree with both. These selected counts are not an
accuracy rate over the matrix or model.

A separate explicit ascending-`k` FP32 sum, with each selected BF16 product checked
exactly representable in FP32, reproduces **all 129 selected Native outputs**. The
first differences are therefore consistent with the documented Native accumulation
order, rather than establishing an operand/layout or rounding defect. Correctly rounded
real dot products are not a promise of sequential FP32 accumulation. At the final
prompt chunk, last-token layer-output relative L2 against CPU BF16 grows from about
0.000481 at layer 0 to 0.02739 at layer 41; this does **not** prove the first PLE
perturbations alone cause the final divergence or rule out a later defect.

Matching CPU chunk sizes does not remove this counterexample: all four CPU BF16
prediction rows are bit-identical to its prior whole-18-token prefill results. CPU FP32
rows change by at most 0.00006104 logits without changing winners.

A **causal boundary substitution** then replaces only the raw PLE projection, before
scaling/RMS, in Native and stock CPU BF16. Each engine's identity substitution reproduces
all five archived full logit rows exactly. Every call also checks the actual embedding
and computed projection against its original bits before replacement. Continuation IDs
remain fixed to Native's original history regardless of the counterfactual prediction;
these are joint interventions across all five calls, with prior changes propagated through
KV, not isolated-coordinate effects or free-running greedy responses.

Swapping the engines' projection matrices changes 59 values but leaves all four
predictions unchanged in each engine: Native still starts with ID 3872 and CPU with
3823. Correcting only those previously disagreeing coordinates to the exact-real-dot
BF16 reference changes 51 Native values and 11 CPU values, producing identical raw
projection matrices for both engines. This is **not** an exact reference for the entire
projection or model. All five Native logit rows then match its CPU-matrix substitution
bit-for-bit; all five CPU rows match its original identity control bit-for-bit.

The first projection is therefore not the sole explanation for the cross-engine gap.
At the 18-token prompt's prediction, equalizing Native's projection to CPU's still leaves
`KL(CPU BF16 || Native)` at 0.2584 and total variation at 0.3386, versus 0.2056 / 0.2921
without substitution. These are descriptive unit-temperature distributions on that one
history, not a quality threshold. The differences can affect logits without changing
these winners; neither this result nor shared first-projection bits establishes later
correctness. A precision rewrite of that first operation is not justified as a quality
fix by this counterexample. Independent task-quality acceptance remains unresolved;
no production arithmetic, input policy or error budget changes.

A **head-only replay** next feeds each engine the same captured final-normalized BF16
hidden vectors, without loading either full decoder. Only the tied vocabulary weight
is loaded. Metal uses the existing native projection and model softcap; CPU uses its
original-rank BF16 linear and divide/tanh/multiply sequence. Each backend first
reproduces all five of its own archived raw and post-softcap rows bit-for-bit before
running the other engine's hidden vectors. No normalization is repeated.

Both head implementations agree on the raw and post-softcap winner for **all ten
shared hidden inputs**. At the disputed 18-token prediction, the winner follows the
hidden input, not the head backend:

| Captured normalized hidden | Native Metal head | Stock CPU BF16 head |
| --- | ---: | ---: |
| Native | 3872 | 3872 |
| CPU BF16 | 3823 | 3823 |

The heads are not bit-identical: 9–29 raw coordinates and 8–25 post-softcap coordinates
per row differ, out of 262,144, with maximum absolute difference 0.125. Across these ten
shared inputs, post-softcap unit-temperature `KL(CPU head || Metal head)` is at most
7.436e-10 and total variation at most 1.593e-8; these maxima occur at different inputs.
The FP64 KL/TV calculations use stable relative normalization and agree to nine significant
digits with an independent 80-digit full-vocabulary calculation, including the original
different-hidden baselines. These are descriptive comparisons, not an accepted error budget.

Thus the normalized hidden state carries this counterexample; vocabulary-head arithmetic
alone does not explain it. That replay alone does not distinguish final RMS from earlier
decoder operations, establish either engine's accuracy, or qualify any other head geometry.
The inputs retain the same forced Native histories, not counterfactual greedy rollouts.
No same-input winner differs, so the conditional selected-dot replay is unnecessary.
Production behavior and the failed serving-quality gate remain unchanged.

A **final-RMS replay** then starts from the captured last decoder-layer outputs. Their
last rows match the independently captured pre-RMS inputs exactly. Native retains its
last-row-only RMS call; CPU retains its original full chunk and rank before selecting
the last normalized row. Only the learned final-norm scale and tied vocabulary weight
are loaded. Each backend first reproduces all five of its own archived normalized
vectors and raw/post-softcap head rows bit-for-bit before crossing inputs. A third
Metal process checks five original head controls before completing the crossed heads.

Both RMS implementations return **bit-identical BF16 normalized vectors on all ten
shared pre-RMS inputs**. Crossing both RMS and both head implementations gives 40 head
cells across the five call positions, including the prefix diagnostic. Every cell retains
its input source's original raw and post-softcap winners. At the disputed prediction,
all four paths choose 3872 from Native's pre-RMS state and 3823 from CPU's. Changing only
the RMS implementation leaves every full raw/post row bit-identical for a fixed input
and head. The head-backend differences remain those of the preceding shared-hidden replay.

This counterexample is therefore already carried by the different decoder states before
final RMS, rather than explained by choosing between these RMS or head implementations.
Equal BF16 normalized outputs do not establish identical internal FP32 statistics, general
RMS correctness, or either decoder's accuracy. Earlier decoder operations and independent
task-quality acceptance remain unresolved. Histories, production arithmetic and the failed
serving-quality gate are unchanged; no conditional exact-dot replay is needed.

Earlier **shared-KV replays** check provider 23/layer 41, then providers 22/23 and the
entire sharing suffix, **layers 24–41**, through RMS/head. The latter takes captured
`layer21.output`, `layer22.output`, `layer23.output` and all 18 suffix PLE inputs as a
joint boundary; provider projections run on the suffix backend. Every own-source layer
output and tail row is reproduced exactly before crosses. All ten shared joint-input
winners agree, following the captured source stream. But post-softcap unit-temperature
`KL(CPU unit || Native unit)` reaches 0.027954 and total variation 0.117059. This result
is conditional on those joint inputs, not proof that the prefix alone determines choice.

A **decoder-body factorial** then recomputes layers 0–23 from identical captured
embeddings and crosses three independent axes: prefix backend, suffix backend and the
source of all 42 captured PLE inputs. The prefix's actual complete owner-22/23 KV states
travel with it into either suffix backend; they are not recomputed by the consumer.
Only 408 prefix or 254 suffix-plus-tail weight tensors are loaded per process. Actual
operators and original chunk ranks are retained. CPU masks size against real prior
owner-22/23 state before importing each new prefix increment; both backends require the
entire imported span to match the producer's bits. No dummy cache owners are populated.

Each backend first passes its original-input controls before its own crosses: all 24
prefix outputs and four KV tensors, then all 18 suffix outputs and normalized/raw/post
rows, across all five calls. There are **490 exact archive controls and 160 exact KV
import comparisons**. All 40 body predictions complete. At the disputed position, raw
and post-softcap choices are:

| Prefix backend | Suffix backend, including RMS/head | Native PLE inputs | CPU PLE inputs |
| --- | --- | ---: | ---: |
| Native | Native | 3872 | 3872 |
| Native | CPU | 3872 | **3823** |
| CPU | Native | 3823 | 3823 |
| CPU | CPU | 3823 | 3823 |

The other four sampled positions agree across all eight cells; position zero remains a
prefix diagnostic. Winner effects depend on the other axes. In particular, the same
Native-prefix hidden/KV stream with CPU PLE selects differently between suffix units.
A conditional RMS/head replay checks both resulting complete pre-RMS streams. All ten
shared inputs produce bit-identical BF16 normalized vectors across RMS implementations,
and both heads agree on their winners. Each tail also reproduces its parent mixed
normalized/raw/post rows exactly. The new disputed choice therefore follows the suffix
**decoder output state**, not RMS/head selection. This does not identify a faulty layer,
attention/FFN operation or PLE calculation, or make either backend ground truth.

Holding the other two axes fixed gives 20 contrasts per axis. Independent descriptive
post-softcap maxima at unit temperature are below; KL runs from the CPU-valued axis to
the Native-valued axis. The maxima need not occur on the same contrast.

| Changed axis | Winner disagreements / 20 | Maximum KL | Maximum total variation |
| --- | ---: | ---: | ---: |
| Prefix backend, including its KV | 3 | 0.517570 | 0.475084 |
| Suffix backend, including RMS/head | 1 | 0.0184105 | 0.0950499 |
| Captured PLE input source | 1 | 0.0331448 | 0.114966 |

These are not error budgets, task accuracy or sampling-equivalence evidence. Histories
remain forced Native histories, not greedy rollouts. All contexts reach only 21 tokens,
below the 512-token sliding window: eviction and longer contexts remain unqualified.
Production arithmetic, independent task-quality acceptance and the failed serving-quality
gate are unchanged.

### Independent labeled multiple-choice diagnostic

A separate **57-question, subject-balanced diagnostic** adds task labels rather than
another causal substitution. It uses the original [MMLU test archive](https://people.eecs.berkeley.edu/~hendrycks/data.tar)
linked by the [pinned upstream repository](https://github.com/hendrycks/test/tree/4450500f923c49f1fb1dd3d99108a0bd9717b660).
The archive SHA256 is
`bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b`.
Before any model runs, one row per subject is selected by the minimum SHA256 of
`seed + NUL + subject + NUL + decimal zero-based row index`, with seed
`ribn-gemma4-labeled-diagnostic-v1`. Selection does not inspect labels, prompt lengths
or model results; all 57 selected questions are retained.

The raw zero-shot prompt contains the subject header, question, four labeled options
and `Answer:`, with no examples, chat template, BOS or special-token insertion.
For every question, appending each of ` A`, ` B`, ` C` and ` D` preserves the entire
prompt encoding and adds exactly one token: IDs 562, 603, 565 and 622 respectively.
The frozen prompts total 6,336 tokens; the longest has 471. Each backend uses identical
16-token chunks and fresh continuation state per question. Each process first
reproduces all five archived full post-softcap rows of the original 18-token
counterexample exactly, in its own precision, before evaluating any labeled question.

Scores restrict the actual final post-softcap prediction row to those four candidate
tokens. Ties choose the first letter in A/B/C/D order and are recorded separately.
Four-choice NLL normalizes only those candidates at unit temperature; it is not
full-vocabulary perplexity. These are **restricted-choice predictions, not generated
answers or instruction-following measurements**.

| Backend | Correct / 57 | Accuracy | Tied option maxima | Mean four-choice correct-label NLL |
| --- | ---: | ---: | ---: | ---: |
| Native Metal BF16 | 30 | 52.6% | 1 | 1.63259249 |
| Eager CPU BF16 | 28 | 49.1% | 3 | 1.65945911 |
| Eager CPU FP32, diagnostic | 30 | 52.6% | 0 | 1.67363764 |

Native and CPU FP32 choose the same option on all 57 questions. CPU BF16 differs on
three: `human_aging` and `logical_fallacies` are correct only for Native/FP32, while
`public_relations` is wrong for all three. The CPU BF16 `human_aging` choice ties B/C;
its `public_relations` choice ties A/B. All backends are wrong on the selected
`global_facts` item; both BF16 paths tie B/C there.

This sample shows no Native task-score deficit relative to either CPU reference,
but it is **not a full MMLU result, an accuracy ranking, or quality acceptance**.
The original labels are independent of the engines, not infallible; training
contamination is unknown. FP32 remains diagnostic, not ground truth or a precision
vote. The unresolved fixed-history divergence and failed matched-result serving gate
remain intact. Broader generation/task-quality acceptance needs its own justified
scope; neither these scores nor the causal replays supply an equivalence budget.

### Generated extractive-QA diagnostic

A separate **32-question SQuAD v1.1 development diagnostic** measures free-form
answers through both real HTTP servers, not restricted-choice logits. The
[publisher dataset](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)
is byte-identical to its copy at publisher commit
`e0c66cfec263165fb3c15cb76a22175e371b71d7`; its SHA256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
Before model execution, select the 32 smallest SHA256 values of
`seed + NUL + question_id` across all 10,570 questions, breaking ties by ID, with
seed `ribn-gemma4-generated-qa-v1`. Selection ignores labels, content, lengths and
model results; all 32 questions and every original answer alias remain included.

Each user message asks for only the exact answer span from its supplied context,
without explanation. The publisher chat template renders that single message with
`add_generation_prompt=true` and `enable_thinking=false`. Both installed tokenizers
produce identical strings and IDs: 7,001 prompt tokens in total, at most 479 per
question. The frozen strings go through nonstreaming `/v1/completions`, with no
second template. Each question owns a fresh continuation; greedy temperature zero,
EOS enabled, 64 new tokens maximum, and disabled prefix reuse apply to both servers.
This distinct chat-formatted task does not replace or repair the raw counterexample.

Score the **complete returned text**, maximizing over all human aliases, using
standard SQuAD v1.1 lowercase/ASCII-punctuation/article/whitespace normalization,
exact match and token F1. There is no answer extraction or explanation stripping.
The unchanged [Python evaluator mirror](https://github.com/allenai/bi-att-flow/blob/49004549e9a88b78c359b31481afa7792dbb3f4a/squad/evaluate-v1.1.py)
is pinned before selection and models. The author-hosted Python URL is unavailable;
this is an AllenAI mirror, not a successful author-hosted download. The retained
publisher JavaScript has different empty-answer/whitespace behavior and is not
claimed equivalent. A separate normalizer and exact rational token-overlap calculation
cross-check every alias score and aggregate against the pinned Python evaluator.

| Real server | Whole-answer EM / 32 | EM | Mean token F1, 0–100 |
| --- | ---: | ---: | ---: |
| Default Native Metal BF16 | 17 | 53.125% | 79.1127429 |
| Stock MLX BF16 | 17 | 53.125% | 79.1127429 |

Literal answers agree on 30/32 questions; normalized answers and per-question EM/F1
agree on all 32. The two differences are `12–4 record` versus `a 12–4 record`, and
`Surveyor 3 unmanned lunar probe` versus `the Surveyor 3 unmanned lunar probe`
(Native first). Both pairs fail exact match; their token F1 scores are respectively
0 and 4/7. The same 15 questions fail EM in each engine. Longer-than-labeled answers
and explanations remain scored whole, not cleaned into correct answers. All 64
responses report `stop`; none is empty or reaches the 64-token cap.

Each fresh server first passes the same 12 archived one-token reference checks and
one four-token greedy chat check. Both processes then complete all questions and
exit zero, non-forced, with positive process-group absence. This adds **small-sample
lexical generation evidence**, not a full SQuAD result, general instruction-following
or broad quality acceptance. Labels can be imperfect and contamination is unknown.
It does not newly qualify full-row finiteness, distributional equivalence, sliding-window
eviction, SSE, pressure, performance or SLOs. The earlier 12/72 serving text mismatches
and original fidelity counterexample remain open; equal sample scores do not supply
an equivalence budget or authorize a precision change.

### Metrology, compatibility and evidence

A separate analyzer cross-checks selected AIPerf per-request clocks against raw SSE
receipts for all 18 trials, including warmup: actual start to first/last nonempty
content, finish, usage and `[DONE]`, plus content-chunk gaps. These checks pass. The
first-to-last content interval divided by `completion_tokens - 1` is a TPOT proxy,
not individual-token ITL; bundled or suppressed text matters. `[DONE]` receipt is not
HTTP EOF. Aggregate rate denominators include draining, not just the client's
content-only benchmark duration. The general runner still marks performance metrics
unaudited; these study-specific checks do not change that contract. AIPerf's positive
rate is concurrency-gated and can skip nominal ticks, so it supplies no independent
planned-arrival ledger or exogenous open-loop SLO proof. The predeclared 2 s TTFT,
8 s last-content/DONE and 1 s proxy/chunk-gap objectives are diagnostic, not product SLOs.

Stock MLX labels its empty-choice terminal usage frame `chat.completion`, even on
this completion endpoint. The benchmark auditor now accepts only that narrow variant,
not chat content, while retaining finish/usage/DONE ordering and coherent integer
counts. A regression fails the original auditor; focused unit and actual pinned-client
CPU fixture tests pass the correction. Neither server nor AIPerf is patched.

An earlier attempt passes Native's 13 reference checks but fails AIPerf tokenizer
setup before benchmark requests. In offline mode this pinned client's loader expects
a cached repository ID and revision, not an absolute snapshot path. Using
`google/gemma-4-E4B-it` at the same exact revision resolves the identical byte-pinned
assets. A transient denied process-group probe during that attempt is not treated as
retirement proof; later ESRCH and process inspection establish absence. The corrected
runner retains uncertainty until an absence probe succeeds. The failed attempt remains
preserved separately.

Owned model processes are serialized, with no overlapping builds or tests. Other host
GPU clients, clocks and thermals are uncontrolled. Five-second CPU/RSS/GPU/VM samples
are neither physical peaks nor memory grants. No cancellation, overload, pressure,
recovery, sustained capacity, competitive SLO or Graph promotion is qualified here.

The preceding benchmark-code verification passes boundary checks, formatting, locked
workspace tests, default/CUDA/Metal-feature clippy, 40 Python unit tests and the five-test
real-AIPerf CPU integration suite. This numerical follow-up changes only private probes
and the evidence documentation; those code gates remain applicable. Every Cargo
invocation uses `CARGO_BUILD_JOBS=2`; dependencies and toolchain remain pinned. Existing
Graph and retirement qualification is reused; ignored Metal decoder/executor suites and
CUDA device tests are not rerun for this follow-up.

Evidence: `benchmarks/results/qualification/gemma4-metal-http/20261024T015229Z/` retains the plans,
`frozen/` and `frozen-v1/` source/environment snapshots, manifests, immutable executable,
all raw client/server captures, `matching-diagnostic.json`, `outcome-summary.json`,
`analysis-v1.json` and `verification.json`. The analyzer and post-run verification exit
zero while explicitly recording the stopped, unqualified comparative cohort. Earlier
failed captures and verifier revisions remain intact; no accepted capture is replaced.

Common-history evidence: `benchmarks/results/qualification/gemma4-metal-http-quality/20261024T031051Z/`
retains the predeclared plan, exact inputs, frozen `df79355` source and installed-file
manifests, original-dtype tensors, observers, `analysis-v1.json` and
`verification-v1.json`. The Cargo-artifact-discovered Native probe SHA256 is
`3a6d0cf08b8a7b251bd601483b65f7a92f67bc9cae649963be07eed3deb7bf41`;
its registry versions and checksums are an exact subset of the workspace lockfile.
All nine package assets and the byte-pinned installed files in both reference
environments remain unchanged after the runs. Four successful model-policy processes
exit zero with their groups retired. One earlier CPU collector stops after four rows because loader diagnostics
contain non-JSON sets; its failed process retires, and its partial rows/source/logs
remain excluded and preserved. The corrected collector uses the reference generator's
existing sorted-list metadata serialization without changing model arithmetic.
Unused preliminary build artifacts and failed build captures are also retained, not
substituted for the qualified executable. Analysis and post-run provenance verification
exit zero; these checks do not turn the failed serving-quality gate into acceptance.

Layer-localization evidence: `benchmarks/results/qualification/gemma4-metal-layer-trace/20261024T041113Z/`
retains the frozen `3d04c66` source plus private trace-only patch, source/installed-file
manifests, `layer-analysis-v1.json`, exact/ascending replay sources and reports, and
`verification-v1.json`. All four model processes exit zero, serially within the original
30-minute model-phase deadline, with owned groups retired. The qualified Native probe
SHA256 is `aef3237fa72888ac99cd1a1059ea8097c58ae7bdee3ef0c03773b110d643dbc4`.
Post-run source, artifact, environment, finite-tensor and neutrality verification exits
zero. An independent mathematical review finds no material replay defect in this scope;
the exact rounder rejects overflow and is not an unrestricted BF16 implementation.
The earlier unused build and all prior captures remain preserved.

Causal-substitution evidence: `benchmarks/results/qualification/gemma4-metal-ple-causality/20261024T045515Z/`
retains the plan, frozen `6311e91` source plus private boundary-only patch, replay/input
and installed-file manifests, `analysis-v1.json` and `verification-v1.json`. The qualified
Native probe SHA256 is `42bbeca49a1240c355b42f9d7c33625049ba8d6365822d4331a2fcdbd18f6875`.
Three Native processes and one CPU process with three fresh-cache policies exit zero,
serially within the original model-phase deadline, with their groups retired. Post-run
verification checks 42 finite full-head files, 20 finite replay matrices, all 30 call-level
intervention guards, unchanged pins and both five-row identity controls. An independent
collector review finds no material defect within this fixed-history scope. Build,
analysis and post-run verification exit zero; no production hook or kernel is added.

Head-replay evidence: `benchmarks/results/qualification/gemma4-metal-head-causality/20261024T080854Z/`
retains the plan, pristine frozen `78200a6` source, private component probes, exact input
provenance, installed-file manifests, `analysis-v3.json`, `decimal-check-v3.json` and
`verification-v3.json`. The Cargo-artifact-discovered executable SHA256 is
`69b7b4196934fd40f4fbc7faa741ca7532c8215b98f8f263b26b7f49397ec33b`.
Both serialized head-only processes exit zero within their fresh component-phase budget,
with their groups positively retired. Verification checks all 70 finite tensor files,
20 exact self-control rows, 1,224 frozen/live study files, 5,669 installed files and
unchanged asset/toolchain/dependency pins. Earlier cancellation-prone analyzers and the
failed high-precision check remain preserved; no component capture is replaced or rerun.
The corrected analyzer passes all 30 independent full-vocabulary distribution checks.
Build, accepted analysis and post-run verification exit zero. This is neither serving
performance nor physical-memory qualification.

Final-RMS evidence: `benchmarks/results/qualification/gemma4-metal-final-rms/20261024T181052Z/`
retains the plan, pristine frozen `8c7f436` source, private probes, exact full-chunk/tail
provenance, installed-file manifests, `analysis-v1.json`, `decimal-check-v1.json` and
`verification-v2.json`. The Cargo-artifact-discovered executable SHA256 is
`994dc8876d758123db2855c93dbad7ea03f054abef7f051db28f3c2dbdd650f0`.
All three component processes exit zero, serially within their fresh 30-minute budget,
with positive group retirement. Verification checks 150 finite tensor files, 40 exact
self-control tensor comparisons, 1,241 frozen/live study files, 5,669 installed files and
unchanged asset/toolchain/dependency pins. All 90 full-vocabulary distribution comparisons
agree to nine significant digits with the independent 80-digit check; identical distributions
are handled as exact zero. The first verifier incorrectly compares JSON epsilon decimals
rather than their identical effective FP32 bits; that failed inspector and its correction
are preserved, without rerunning components or changing arithmetic. An initial toolchain
guard also stops before Cargo; the actual build explicitly pins installed Rust 1.98.0.
Build, analysis, independent distribution checks and corrected post-run verification exit
zero. This is neither a serving-performance nor a general decoder-quality qualification.

Last-layer evidence: `benchmarks/results/qualification/gemma4-metal-last-layer/20261024T201341Z/`
retains the frozen `2c175d8` base and private replay changes, subset-weight inventory,
70 copied input/expected tensors, `analysis-v1.json`, `decimal-check-v1.json` and
`verification-v1.json`. The Cargo-artifact-discovered executable SHA256 is
`b677c98341e5e9c4ac4fbba8b84ee19407d0e1b0efec28b605586eb09d7859b6`.
Both serialized processes exit zero, non-forced, within fresh 15-minute process and
30-minute aggregate bounds, with positive group retirement. Verification checks 210
finite tensor files, 40 exact self-control tensor comparisons, 1,390 frozen/live study
files, 3,918 registry source files and 20,530 installed environment files, plus assets,
interpreter, executable and Rust pins. All 30 full-vocabulary distribution comparisons
agree to nine significant digits with the independent 80-digit calculation.

The deleted CPU cache environment is restored separately at
`benchmarks/results/qualification/gemma4-reference-environment/20261024T195933Z/`, not recreated as
historical provenance. Python, the five pinned package versions and all seven reference
source hashes match; 5,666 of 5,669 archived package-file hashes match exactly. Only three
new installation `RECORD` files differ, and all 20,496 hash-bearing entries across the
34 installed distributions validate. Their actual new hashes are pinned for this replay.
The offline Rust build uses 102 checksum-verified archives copied from preserved caches,
without downloads or dependency changes. Earlier formatting, offline-cache, type-inference
and preflight-inspector failures remain preserved; the accepted build, preflight, analysis,
independent distribution check and post-run verification exit zero. No component is rerun
or production hook merged.

Shared-suffix evidence: `benchmarks/results/qualification/gemma4-metal-shared-suffix/20261024T210356Z/`
retains the frozen `94dec19` base and private replay changes, exact subset-weight inventory,
420 copied input/expected tensors, `analysis-v1.json`, `decimal-check-v1.json` and
`verification-v1.json`. The Cargo-artifact-discovered executable SHA256 is
`eb3eea5a741fff3e12e5613b924cd6cd62fc563fe639f338bd33a7e96d972065`.
Both serialized processes exit zero, non-forced, within fresh 15-minute process and
30-minute aggregate bounds, with positive group retirement. Verification checks 1,280
finite tensor files, 210 exact self-control tensor comparisons, 1,728 frozen/live study
files, 3,918 registry source files, 20,530 installed environment files and unchanged
asset/toolchain/dependency pins. All 30 full-vocabulary distribution comparisons agree
to nine significant digits with the independent 80-digit calculation. An independent
read-only collector review finds no material defect within this fixed-history scope.
The offline build, preflight, analysis, independent check and post-run verification all
exit zero; no component rerun or production change is needed. This study runs locally
on the M3 Max, without desktop/CUDA access.

Body-factorial evidence: `benchmarks/results/qualification/gemma4-metal-body-factorial/20261024T214059Z/`
retains the frozen `882e11f` base, private actual-layer replay, 920 copied input/expected
files, `analysis-v1.json`, `decimal-check-v1.json` and `verification-v1.json`. The actual
Cargo-discovered executable SHA256 is
`275bd6078e48bb744386548050551aa4c3a808c01ef1640acd617ceb0341477b`.
The prefix outputs are frozen before the suffix phase. Verification covers 2,320 finite
tensor files, 490 archive controls, 160 KV imports, 2,233 frozen/live source files, 569
second-phase files, 3,918 registry files and 20,530 installed environment files. All 120
full-vocabulary contrasts agree to nine significant digits with independent 80-digit
calculations. Read-only review finds no material prefix/import/suffix collector defect.

Its `tail-check/` supplement reuses the archived `994dc887…650f0` RMS/head executable,
with unchanged production source, rather than rebuilding it or rerunning a full decoder.
Two fresh Metal processes each check five original Native triplets before one mixed
stream; one CPU process checks five original CPU triplets before both mixed streams and
Metal-RMS inputs. `analysis-v2.json`, `decimal-check-v2.json` and `verification-v2.json`
check 175 additional finite files, 45 original-reference and 30 mixed-parent tensor
controls, ten equal RMS vectors and 20 independently checked distributions. The Native
head is not separately rerun on CPU-RMS outputs: those inputs are bit-identical to its
measured Metal-RMS inputs. The combined closure covers **2,495 finite tensor files**.
All seven actual components exit zero, non-forced, with positive process-group retirement
within fresh bounded phases. No desktop/CUDA access or production change is involved.

The first launch guard exits one **before any component or budget starts**, after
matching unrelated Cargo tests. That failure and both actual launcher versions remain
frozen. The corrected guard records unrelated project build directories while retaining
model-process checks; accepted build, preflights, components, analyses and verification
exit zero. Exploratory tail-analysis V1 is retained; accepted V2 freezes the same analysis
method before its calculations, without model reruns or tolerance changes.

Labeled-quality evidence:
`benchmarks/results/qualification/gemma4-metal-labeled-quality/20261024T231839Z/` retains the
predeclared protocol, original archive and 57 CSVs, deterministic sample, pristine
`18e5ce0` source, public Native-decoder probe and actual pinned CPU collectors.
The Cargo-discovered executable SHA256 is
`19a9c0301189c86810cf54e693d008ff1407462e74992b6bab185f5dfad32a5d`.
`analysis-v1.json`, `decimal-check-v1.json` and `verification-v1.json` pass:
201 finite tensor files, 15 exact original-reference controls, all 171 task predictions,
1,389 frozen/live source files, 3,918 registry files, 20,530 installed CPU files and
nine pinned assets. All 171 four-choice probability/log-probability/NLL rows agree
to nine significant digits with independent 80-digit Decimal calculations.
Read-only review finds no material sampling, token-boundary or collector defect;
numerical/provenance checks remain separately verified. All three serialized model
processes exit zero, non-forced, with positive group retirement under fresh 5,400-second
global and 1,800-second per-process bounds. Build, preflight, analysis and verification
exit zero. No production source, precision policy, environment or dependency is changed,
and no desktop/CUDA access is used. The unchanged-code gates above are reused; the
ignored device suites are not rerun.

Generated-QA evidence:
`benchmarks/results/qualification/gemma4-metal-generated-qa/20261025T000551Z/` retains the
predeclared protocol, actual dataset/evaluator bytes and source-resolution record,
deterministic sample, both rendered input sets, pristine `1f2cbd5` source and raw
requests/responses. It reuses the actual Cargo-discovered `10925f0f…2ac84` CLI above,
without a new Rust build: all 343 tracked files outside `docs/` and `benchmarks/`
are byte-identical to the original build's frozen source. `analysis.json`,
`verification.json` and an independent primary-label/raw-body cross-check pass:
1,311 frozen/live source files, 20,530 CPU preparation/scoring files, 5,824 MLX
installed files, nine assets, 26 exact controls and all 64 answers. Both real servers
retire serially within fresh 3,600-second global and 1,800-second per-server bounds,
including shutdown. Requests have absolute 120-second deadlines and bounded bodies;
real-socket fixtures reject an oversized response and a trickling peer.

Read-only review identifies shutdown-bound, failure-reporting and score-qualification
gaps in the new private harness; all three are corrected before models. Shutdown
gets a reserved budget with the watchdog active, failures retain retirement status,
and scoring rejects an unqualified cohort. Source-lookup failures and the first
renderer’s incorrect list-versus-`BatchEncoding` assertion remain preserved; the
corrected renderer checks exact IDs and attention masks, without changing prompts,
selection or metrics. Accepted preparation, preflight, supervisor, analysis and
post-run verification exit zero. No production arithmetic, dependency, environment
or default changes; no desktop access, new CPU model run or performance cohort.
The unchanged-code gates above are reused; ignored device suites are not rerun.

## Single-command-buffer model-wide Metal engine (2026-11-24)

**Promoted as default `Gemma4MetalFfn::Native` path (`TextOwner::load_gemma`):**
replaces the host-orchestrated, per-layer synchronous `Gemma4MetalDecoder` for
models with `head_dim <= 512` (retaining `Gemma4MetalDecoder` for explicit
`ExperimentalGraph` opt-in and wider heads).

- **`engine-metal` (`bf16_fast.metal` + `bf16/fast.rs`):** Metal 3.1 kernels
  encoded into one `MTLCommandBuffer` per forward step over pre-allocated
  persistent `MetalDeviceBf16`/`MetalDeviceU32`/`MetalDeviceF32` storage:
  coalesced `bfloat4` SIMD-group GEMV (`M = 1` with 2× K-unroll, and 2D
  L2-sharing batched GEMV `M = 2..=32`), branch-hoisted `simdgroup_float8x8`
  tiled GEMM (`BM=32, BN=32, BK=32`, `M > 32`), GPU embedding/PLE gather,
  fused PLE scale+RMS+combine+transpose, SIMD RMSNorm, fused residual-add+RMS,
  in-place Q norm+split-half RoPE, fused K/V norm+RoPE+direct device KV write,
  4-SIMD-group batched online-softmax FlashAttention (`head_dim <= 512`, sliding
  + full, shared-tail KV owners), exact 128 KiB table GeGLU with atomic
  non-finite flagging, output-row gather+final RMS, and in-place Gemma 4
  softcap + deterministic argmax.
- **`engine-gemma4` (`metal/modelwide.rs`, `metal/modelwide_executor.rs`,
  `metal/sampling.rs`):** `Gemma4MetalModelWide` owns weights, persistent
  device KV caches (`[max_sequences, kv_heads, max_positions, head_dim]`),
  pre-uploaded FP32 RoPE inverse frequencies, and pre-allocated batch scratch
  (zero per-step Metal buffer allocations, zero CPU KV copies, zero per-layer
  waits). `Gemma4MetalModelWideExecutor` packs all offered prefill and decode
  rows into one command buffer, skips LM head on intermediate prefill chunks,
  and supports both GPU argmax (`temperature == 0`) and deterministic FP32
  host sampling (`temperature`, `top_p`, `top_k`, `seed`).
- **Loader defaults (`crates/text/src/gemma_load.rs`):** selects
  `max_sequences = 16`, `max_positions = 4096`, `max_batch_tokens = 256`,
  `prefill_chunk_tokens = 128`, `max_active_requests = 16`,
  `max_buffered_events = 2048`.

### Numerical qualification (12 archived stock CPU BF16 rows, M3 Max)

Verified with `cargo test --release -p engine-gemma4 --features metal --test metal_modelwide e4b_modelwide_matches_12_row_bf16_oracle_and_benchmarks -- --ignored --nocapture`
against the unchanged `google/gemma-4-E4B-it` BF16 snapshot (`ee0ef602…`) and
archived stock CPU BF16 reference (`2026-10-18/bf16`):

| Metric against stock CPU BF16 | `Gemma4MetalModelWide` | Prior Ribn Metal | MLX (`0.32.4`) |
| --- | ---: | ---: | ---: |
| Finite full-vocabulary rows | 12/12 | 12/12 | 12/12 |
| Matching prediction winners | 12/12 | 12/12 | 12/12 |
| Largest absolute logit error | 0.750 | 0.8125 | 1.0332 |
| Per-row RMSE range | 0.0639–0.3088 | 0.0684–0.4245 | 0.0694–0.2784 |
| Per-row relative L2 range | 0.00631–0.03108 | 0.00508–0.03507 | 0.00327–0.02614 |
| Largest `KL(reference || backend)` | 0.006894 (`window_511[1]`) | 0.001195 | 0.003444 |

Whole 16-token prefill matches token-by-token prefill bit-for-bit across all
262,144 logits (`RMSE = 0.00000`, `max_abs = 0.0000`). The `ribn-text`
`gemma_metal` facade gate also passes on both `Native` (model-wide) and
`ExperimentalGraph`.

### Direct latency and live HTTP SSE serving (M3 Max, 128 GiB, BF16 E4B)

Single-process warmed direct calls (minimum of 3 prefill runs / 5 decode steps):

| Direct workload | Prior Ribn Metal | MLX (`0.32.4`) | `Gemma4MetalModelWide` |
| --- | ---: | ---: | ---: |
| Prefill 8 tokens | 161.70 ms | 32.66 ms | **34.61 ms** (231 tok/s) |
| Prefill 18 tokens | 229.62 ms | 63.16 ms | **54.41 ms** (331 tok/s) |
| Prefill 32 tokens | 732.17 ms | 64.28 ms | **67.32 ms** (475 tok/s) |
| Prefill 64 tokens | 362.31 ms | 71.23 ms | **78.90 ms** (811 tok/s) |
| Prefill 128 tokens | — | — | **132.13 ms** (969 tok/s) |
| Decode `M = 1` | 148.55 ms (6.7 tok/s) | 31.09 ms (32.2 tok/s) | **31.65 ms** (31.5 tok/s) |
| Decode `M = 2` | — | — | **33.01 ms** (60.4 tok/s) |
| Decode `M = 4` | — | — | **33.30 ms** (119.8 tok/s) |
| Decode `M = 8` | — | — | **35.67 ms** (222.9 tok/s) |
| Decode `M = 16` | — | — | **44.22 ms** (356.3 tok/s) |

Live loopback `ribn serve-gemma` (`/v1/chat/completions`, `stream=true`,
`max_tokens=64`, `temperature=0`, server ready in 2.81s, RSS 18.26 GiB stable,
clean SIGTERM exit 0):

| Concurrency (`64 tok/req`) | Burst wall | Aggregate output | Median / p95 TTFT | Median / p95 ITL |
| ---: | ---: | ---: | ---: | ---: |
| `c = 1` | 2.064 s | **31.0 tok/s** | 54.0 / 54.0 ms | 31.9 / 32.2 ms |
| `c = 4` | 2.322 s | **110.2 tok/s** | 219.0 / 219.0 ms | 33.4 / 33.7 ms |
| `c = 8` | 2.544 s | **201.3 tok/s** | 150.2 / 279.7 ms | 35.9 / 36.8 ms |
| `c = 16` | 3.294 s | **310.9 tok/s** | 205.3 / 430.7 ms | 45.7 / 46.1 ms |

### Paged KV, radix prefix caching, and HTTP stochastic sampling (2026-11-24)

Upgraded `Gemma4MetalModelWide` and `engine-metal` (`fast_bf16_kv_norm_rope_write`,
`fast_bf16_flash_attn`) from flat `[max_sequences, kv_heads, max_positions, head_dim]`
storage to a shared **16-token paged KV block pool** (`KV_PAGE_TOKENS = 16`,
`DEFAULT_METAL_KV_BLOCKS = 2048` = 32,768 pooled tokens across all 24 KV-owner layers,
~1.84 GiB for E4B) with per-sequence GPU block tables, **16,384-token maximum context**
(up from 4,096), and **exact content-addressed radix prefix caching** (`metal/kv_pool.rs`)
with ref-counted zero-copy block sharing and leaf-first LRU eviction. Added
`GenerationExecutor::admitted_prefix` (skipping cached prompt tokens in `ribn::Engine`)
and capability-gated HTTP stochastic sampling (`GenerationExecutor::supports_sampling`,
`temperature`, `top_p`, `top_k`, `seed` through `ribn-server`).

Re-verified on the unchanged M3 Max / `google/gemma-4-E4B-it` BF16 snapshot:
- **Numerical & facade gates:** 12/12 stock CPU BF16 oracle winners exact
  (`worst_rel_l2 = 0.03108`, `worst_kl = 0.006894`), `gemma_text_facade_reproduces_the_archived_greedy_tokens`
  passed, and `window_513` cached-prefix prefill (`512/513` tokens hit) matched cold prefill
  **bit-for-bit** across all 262,144 logits while reducing prefill latency from **526.88 ms to 35.19 ms (15.0×)**.
- **Direct paged-KV latency (zero regression):** `decode M = 1` **30.55 ms min / 31.27 ms mean (32.0 tok/s)**,
  `M = 2` **60.3 tok/s**, `M = 4` **120.2 tok/s**, `M = 8` **222.5 tok/s**, `M = 16` **350.1 tok/s**;
  `prefill 18` **54.69 ms**, `prefill 64` **79.66 ms**, `prefill 128` **132.81 ms**.
- **Live loopback `ribn serve-gemma` HTTP SSE (`stream=true`, ready in 2.71s, RSS 16.10–16.11 GiB — 2.16 GiB lower than flat 4K KV, clean SIGTERM exit 0):**
  - ~995-token shared system prompt: cold TTFT **1,117.5 ms** → warm cached TTFT **59.5 ms** (**18.8× speedup**, 35.0 ms median ITL).
  - Shared-prefix concurrent bursts (~999-token prompt, `max_tokens=64`):
    `c = 4` **2.566 s wall / 99.8 tok/s** (136.6 ms median TTFT, 37.0 ms median ITL);
    `c = 8` **2.732 s wall / 187.4 tok/s** (241.4 ms median TTFT, 39.5 ms median ITL).
  - HTTP stochastic sampling (`temperature=0.9, top_p=0.9, top_k=40`): identical output on
    repeated `seed=42`, distinct coherent output on `seed=999`, HTTP 400 on invalid
    `temperature=-0.1` and `top_p=0.0`.

### Mixed-precision BF16 MMA prefill GEMM and head-to-head HTTP serving vs `mlx-lm==0.32.2` (2026-11-24)

Upgraded `fast_bf16_gemm_m32` (`crates/metal/src/bf16_fast.metal`) from FP32 shared-memory
tiles + `simdgroup_float8x8` MMA to **5 KiB BF16 shared-memory tiles + hardware
`simdgroup_bfloat8x8 → simdgroup_float8x8` MMA** with clamped in-bounds row pointers so
edge tiles (`M = 18`, `M = 511`, etc.) stay on the branch-free vectorized `bfloat4` loop,
switched `fast_bf16_flash_attn` (`head_dim = 256/512`) to native `bfloat4` loads, and raised
`DEFAULT_METAL_MAX_BATCH_TOKENS` / `prefill_chunk_tokens` from `128` to `512` (adding ~0.01 GiB
scratch RSS).

Re-verified on the unchanged M3 Max / `google/gemma-4-E4B-it` BF16 snapshot:
- **Numerical gates:** 12/12 stock CPU BF16 oracle winners exact (`worst_rel_l2 = 0.03108`,
  `worst_kl = 0.006894`), 16-token vs 1-token prefill bit-identical, and `window_513` cached-prefix
  prefill bit-identical (`444.90 ms → 35.02 ms`, 12.7×).
- **Direct warm latency:** `prefill 18` **54.47 ms**, `prefill 32` **55.06 ms** (17% faster than
  MLX 64.28 ms), `prefill 64` **71.55 ms** (matching MLX 71.23 ms), `prefill 128` **115.40 ms**
  (1,109 tok/s), `prefill 256` **212.30 ms** (1,206 tok/s), `prefill 512` **414.18 ms**
  (1,236 tok/s); `decode M = 1/4/8/16` **31.8 / 120.8 / 222.2 / 349.1 tok/s**.

Same-day serialized loopback HTTP SSE comparison on the identical unconverted BF16
`google/gemma-4-E4B-it` snapshot (`ee0ef602…`, `temperature = 0`, `top_p = 1`, `stream = true`,
`--chat-template-args '{"enable_thinking":false}'` on `mlx-lm==0.32.2` / `mlx==0.32.4` with
`--decode-concurrency 16 --prompt-concurrency 8`; verified identical `19/657/996` prompt token
counts on both servers):

| HTTP SSE workload (`max_tokens = 64` unless noted) | `ribn serve-gemma` | `mlx-lm 0.32.2` (`c=16`) |
| --- | ---: | ---: |
| Short `c = 1` (`in=19, out=49`) | **31.6 tok/s** · TTFT **54.8 ms** · ITL **31.1 ms** | 31.0 tok/s · TTFT 84.8 ms · ITL 31.2 ms |
| Short `c = 4` (`in=19, out=222/225`) | **99.2 tok/s** · TTFT **158.8 ms** · ITL 32.9 ms | 82.4 tok/s · TTFT 717.6 ms · ITL 31.8 ms |
| Short `c = 8` (`in=19, out=478/477`) | 198.6 tok/s · TTFT **178.7/179.1 ms** · ITL 35.2 ms | **203.7 tok/s** · TTFT 184.8/202.8 ms · ITL 33.8 ms |
| Short `c = 16` (`in=19, out=990/991`) | **322.9 tok/s** · TTFT **256.1/257.1 ms** · ITL **44.5 ms** | 251.4 tok/s · TTFT 317.4/341.0 ms · ITL 60.7 ms |
| Mixed `c = 8` (4 short + 4×657-tok, `out=445`) | **111.9 tok/s** (`3.976s`) · TTFT **701.7 / 1,740.8 ms** | 100.4 tok/s (`4.431s`) · TTFT 2,273.4 / 2,273.9 ms |
| Prefix `c = 1` warm TTFT (`in=994`, 32 out) | **59.1 ms** (14.5× hit) | 87.7 ms (5.6× hit) |
| Prefix burst `c = 4` (`out=85/81`) | 68.6 tok/s (`1.239s`) · med TTFT **106.0 ms** | **74.0 tok/s** (`1.095s`) · med TTFT 142.2 ms |
| Prefix burst `c = 8` (`out=208/204`) | 135.6 tok/s (`1.534s`) · p95 TTFT **240.5 ms** | **141.2 tok/s** (`1.444s`) · p95 TTFT 251.0 ms |
| Long `c = 1` cold prefill (`in=657 / 996`) | 567.7 ms / 855.4 ms | **358.0 ms / 495.4 ms** |
| Steady-state RSS / SIGTERM exit | 16.12–16.13 GiB / **exit 0** | **14.95–14.96 GiB** / exit 143 |

### Exact shared-KV tail pruning and refreshed head-to-head vs `mlx-lm==0.32.2` (2026-11-24)

Added exact shared-KV tail pruning in `Gemma4MetalModelWide::encode_and_submit`
(`crates/gemma4/src/metal/modelwide.rs`, backed by `fast_bf16_gather_rows` in
`crates/metal/src/bf16_fast.metal` and `bf16/fast.rs`): once the final KV-owner layer
(`last_kv_owner`, layer 23 in E4B) writes its KV cache, intermediate prefill chunks
(`out_rows == 0`) terminate immediately, and batches with `0 < out_rows < total_tokens`
gather only the logit-producing rows before executing `last_kv_owner`'s query/attention/FFN/PLE
and all 18 subsequent KV-shared layers (`layers 24..=41`). Because those layers never
write KV cache and no future token ever reads non-output hidden states from them, the
pruning is mathematically exact (~45% of E4B prefill FLOPs eliminated with zero
approximation).

Re-verified on the unchanged M3 Max / `google/gemma-4-E4B-it` BF16 snapshot:
- **Numerical gates:** 12/12 stock CPU BF16 oracle winners exact (`worst_rel_l2 = 0.03108`,
  `worst_kl = 0.006894`; `chat[0]` KL improved from `0.000961` to `0.000009`), 16-token
  vs 1-token prefill bit-identical, and `window_513` cached-prefix prefill bit-identical
  (`262.79 ms → 33.62 ms`).
- **Direct warm latency:** `prefill 8` **33.01 ms**, `prefill 18` **44.54 ms** (1.42× faster
  than MLX 63.16 ms), `prefill 32` **45.17 ms** (1.42× faster than MLX 64.28 ms), `prefill 64`
  **55.19 ms** (1,160 tok/s, 1.29× faster than MLX 71.23 ms), `prefill 128` **79.07 ms**
  (1,619 tok/s), `prefill 256` **133.29 ms** (1,921 tok/s), `prefill 512` **245.57 ms**
  (**2,085 tok/s**, 1.12× faster than `mlx_lm.generate.generate_step` 276.03 ms);
  `decode M = 1/2/4/8/16` **32.5 / 62.0 / 122.9 / 225.9 / 349.0 tok/s** (`M = 1` min 30.57 ms).

Same-day serialized loopback HTTP SSE comparison on the identical unconverted BF16
`google/gemma-4-E4B-it` snapshot (`ee0ef602…`, `temperature = 0`, `top_p = 1`, `stream = true`,
`--chat-template-args '{"enable_thinking":false}'` on `mlx-lm==0.32.2` / `mlx==0.32.4` with
`--decode-concurrency 16 --prompt-concurrency 8`):

| HTTP SSE workload (`max_tokens = 64` unless noted) | `ribn serve-gemma` (tail-pruned) | `mlx-lm 0.32.2` (`c=16`) |
| --- | ---: | ---: |
| Short `c = 1` (`in=19, out=49`) | **32.2 tok/s** · TTFT **45.2 ms** · ITL 30.4 ms | 32.0 tok/s · TTFT 83.5 ms · ITL **30.0 ms** |
| Short `c = 4` (`in=19, out=222`) | **100.2 tok/s** · TTFT **131.3 ms** · ITL 33.0 ms | 99.7 tok/s · TTFT 181.4 ms · ITL **32.3 ms** |
| Short `c = 8` (`in=19, out=478/476`) | 199.7 tok/s · TTFT **144.1 / 148.4 ms** | **201.9 tok/s** · TTFT 193.1 / 211.3 ms |
| Short `c = 16` (`in=19, out=990/989`) | **323.4 tok/s** · TTFT **189.8 / 193.9 ms** · ITL **45.5 ms** | 238.1 tok/s · TTFT 326.1 / 404.1 ms · ITL 64.2 ms |
| Long `c = 1` cold prefill (`in=657, out=40`) | **TTFT 333.6 ms** · total **1,663.7 ms** | TTFT 387.2 ms · total 1,673.2 ms |
| Prefix `c = 1` cold / warm TTFT (`in=996/994`, 32 out) | **494.6 ms / 50.8 ms** (9.7× hit) | 524.8 ms / 94.2 ms (5.6× hit) |
| Prefix burst `c = 4` (`out=85/81`) | **74.2 tok/s** · TTFT **126.1 / 126.4 ms** | 72.3 tok/s · TTFT 154.3 / 154.5 ms |
| Prefix burst `c = 8` (`out=208/204`) | 140.6 tok/s · TTFT **187.9 / 192.1 ms** | **142.3 tok/s** · TTFT 225.1 / 245.4 ms |
| Mixed `c = 8` (4 short + 4×657-tok, `out=445`) | **136.0 tok/s** (`3.272s`) · TTFT **313.5 / 1,054.8 ms** | 103.1 tok/s (`4.317s`) · TTFT 2,113.9 / 2,114.2 ms |
| Steady-state RSS / SIGTERM exit | 16.14–16.15 GiB / **exit 0** | **14.95–14.96 GiB** / exit 143 |

Scope limits: single-process-per-server M3 Max BF16 observation; does not replace multi-process
randomized matched-quality external serving cohorts, CUDA/4090 qualification, or
memory-pressure/recovery qualification under constrained RAM.

### Affine group-64 Metal quantization (`Q8` & `Q4`), fused norms, and parallel softcap (2026-11-24)

Implemented end-to-end affine group-64 Metal weight quantization (`Q8` and `Q4`, matching MLX's
`w = q * scale + bias`, `group_size = 64` layout with interleaved `bfloat2` `scales_biases`)
alongside two precision-agnostic model-wide speedups:
- **`engine-metal` (`quant_fast.metal`, `bf16/quant.rs`):** Streaming multi-threaded
  `MetalBf16Executor::read_quantized_bf16` (~8 MiB bounded staging scratch, zero full-BF16 copy),
  coalesced 4-lane/group GEMV (`uint2`/`uint4` loads, zero-shift `ushort` nibble unpack) for
  `M = 1..4`, `BK = 64` hardware `simdgroup_bfloat8x8 → float8x8` MMA GEMMs (`gemm_m8`,
  `gemm_m16`, `gemm_m32`) for `M >= 5`, and quantized embedding gather.
- **`engine-metal` (`bf16_fast.metal`, `bf16/fast.rs`) & `engine-gemma4` (`metal/modelwide.rs`):**
  Bit-exact fused `post_norm_add_pre_norm` and `rms_norm_residual_add_scale` (eliminating 126
  serial GPU pipeline barriers per step across BF16/Q8/Q4), and 2-stage 64-TG/row parallel
  `softcap_argmax`.
- **CLI & text facade (`ribn-text`, `ribn-cli`):** `--quantize bf16|q8|q4` on `serve-gemma` and
  `run-gemma` (default `bf16`; non-`bf16` rejects explicitly outside the Metal model-wide path).

Verified on the unchanged M3 Max / `google/gemma-4-E4B-it` snapshot (`ee0ef602…`):

| Direct M3 Max E4B metric | **BF16** (13.90 GiB) | **Q8** (7.39 GiB, 1.88×) | **Q4** (3.91 GiB, 3.56×) |
| --- | ---: | ---: | ---: |
| Load (+ streaming quant) | `1.67 s` | `2.81 s` | `2.74 s` |
| 12-row CPU BF16 oracle winners | **12/12** (`rel_l2=0.03108`, `kl=0.006894`) | **12/12** (`rel_l2=0.05534`, `kl=0.013638`) | **12/12** (`rel_l2=0.43213`, `kl=0.605768`) |
| 512-tok prefix cache (bit-exact) | `260.70 → 34.36 ms` (`7.6×`) | `273.02 → 22.96 ms` (`11.9×`) | `262.95 → 15.52 ms` (`16.9×`) |
| `prefill_18` (warm min) | `43.73 ms` (`411.6 tok/s`) | `37.77 ms` (`476.6 tok/s`) | `32.79 ms` (`549.0 tok/s`) |
| `prefill_64` (warm min) | `53.35 ms` (`1,199.5 tok/s`) | `48.99 ms` (`1,306.3 tok/s`) | `44.32 ms` (`1,444.1 tok/s`) |
| `prefill_128` (warm min) | `77.42 ms` (`1,653.4 tok/s`) | `77.21 ms` (`1,657.8 tok/s`) | `72.60 ms` (`1,763.2 tok/s`) |
| `prefill_512` (warm min) | `242.19 ms` (`2,114.0 tok/s`) | `258.60 ms` (`1,979.9 tok/s`) | `254.16 ms` (`2,014.4 tok/s`) |
| `decode M = 1` (min / mean) | `29.85 / 30.02 ms` (`33.3 tok/s`) | `18.78 / 19.27 ms` (`51.9 tok/s`) | `12.45 / 12.75 ms` (`78.5 tok/s`) |
| `decode M = 2` (min / mean) | `31.40 / 31.88 ms` (`62.7 tok/s`) | `18.99 / 19.39 ms` (`103.1 tok/s`) | `12.60 / 12.64 ms` (`158.2 tok/s`) |
| `decode M = 4` (min / mean) | `31.20 / 31.95 ms` (`125.2 tok/s`) | `19.82 / 20.51 ms` (`195.1 tok/s`) | `17.77 / 17.85 ms` (`224.0 tok/s`) |
| `decode M = 8` (min / mean) | `33.86 / 34.23 ms` (`233.7 tok/s`) | `26.90 / 27.42 ms` (`291.7 tok/s`) | `22.74 / 22.82 ms` (`350.6 tok/s`) |
| `decode M = 16` (min / mean) | `43.52 / 43.93 ms` (`364.3 tok/s`) | `34.10 / 34.32 ms` (`466.2 tok/s`) | `32.18 / 32.48 ms` (`492.5 tok/s`) |

Live loopback `ribn serve-gemma` HTTP SSE (`stream=true`, `temperature=0`, `max_tokens=64`, clean
`SIGTERM` exit `0`, zero RSS growth across cohorts):

| HTTP SSE workload | `--quantize q8` (`9.58 GiB` RSS, `3.48 s` ready) | `--quantize q4` (`6.11 GiB` RSS, `3.31 s` ready) |
| --- | ---: | ---: |
| Short `c = 1` (`in=26, out=64`) | `51.3 tok/s` · TTFT `29.5 ms` · ITL `19.3 ms` | `72.2 tok/s` · TTFT `24.7 ms` · ITL `13.6 ms` |
| Short `c = 4` (`in=26, out=256`) | `188.0 tok/s` · TTFT `88.3 ms` · ITL `20.2 ms` | `202.4 tok/s` · TTFT `38.0 ms` · ITL `19.0 ms` |
| Short `c = 8` (`in=26, out=512`) | `279.5 tok/s` · TTFT `109.0/109.4 ms` · ITL `27.3 ms` | `318.9 tok/s` · TTFT `64.9/126.3 ms` · ITL `24.0 ms` |
| Short `c = 16` (`in=26, out=1024`) | `431.9 tok/s` · TTFT `144.4/146.0 ms` · ITL `35.3 ms` | `459.1 tok/s` · TTFT `134.0/135.3 ms` · ITL `33.2 ms` |
| Long `c = 1` (`in=663`) | TTFT `356.9 ms` · ITL `21.6 ms` | TTFT `346.1 ms` · ITL `16.2 ms` |
| Prefix `c = 1` cold / warm (`in=1127/1128`) | `599.0 → 43.1 ms` (`13.9×`) | `593.4 → 39.5 ms` (`15.0×`) |
| Mixed `c = 8` (4 short + 2 long + 2 prefix warm) | `212.6 tok/s` · TTFT `104.6/104.9 ms` · ITL `30.4 ms` | `251.8 tok/s` · TTFT `91.3/92.1 ms` · ITL `26.3 ms` |

Reference direct MLX Q4 calibration (`mlx-lm==0.32.2`, `nn.quantize(model, group_size=64, bits=4)`,
identical `4,198,750,292` weight bytes): `prefill_18/64/128/512` = `41.17 / 54.94 / 83.95 / 248.32 ms`,
`decode M = 1` = `10.47 ms` (`95.5 tok/s`). Ribn Q4 beats MLX Q4 on `prefill_18/64/128` by 16–26%,
comes within 2.3% on `prefill_512`, and scales batched HTTP SSE decode to `459.1 tok/s` at `c = 16`
(`492.5 tok/s` direct) while leaving `decode M = 1` (`12.45 ms` vs `10.47 ms`) as a clear remaining
optimization target (concurrent encoder / async step pipelining).

Scope limits: `Q8` and `Q4` are opt-in (`--quantize q8|q4`); `bf16` remains the default and the
exact BF16 numerical oracle is unchanged. Quantized task-quality benchmarks (beyond the 12-row BF16
winner/KL audit), quantized pre-packed checkpoint serialization, and CUDA/4090 quantization remain open.

### KV-pool admission backpressure, fused `M=1` decode kernels, and Q4 head-to-head vs `mlx-lm==0.32.2` (2026-11-24)

Added two serving and kernel upgrades on top of `8e3f623`:
1. **Exact KV-pool & slot admission backpressure (`crates/gemma4/src/metal/{kv_pool,modelwide,modelwide_executor}.rs`):**
   `PagedKvPool` now tracks exact distinct `pinned_blocks` (`ref_count > 0`) and provides non-mutating
   `peek_prefix_match`. `Gemma4MetalModelWideExecutor::admit` rejects permanently infeasible requests
   (`total_pages > pool_blocks`) immediately, registers a `ribn::Readiness` wait before checking transient
   capacity, and returns `Admission::Deferred(wait)` whenever `max_sequences` or worst-case
   `pinned_blocks + newly_pinned + reserved_future_blocks + future_for_new > pool_blocks` would be
   exceeded — waking waiters via `Readiness::publish()` on slot release, block deduplication, or
   shutdown. Verified by adversarial test
   `kv_pool_and_slot_pressure_defer_wake_and_reject_impossibly_large_requests`.
2. **Bit-exact fused `M=1` decode kernels (`crates/metal/src/{quant_fast,bf16_fast}.metal`, `bf16/{quant,fast}.rs`, `modelwide.rs`):**
   Fused `Gate + Up + GeGLU` (`gate_up_geglu_m1`), `PleGate + GeGLU` (`linear_geglu_m1`), and
   `K + V` (`dual_gemv_m1`) across `Q4`, `Q8`, and `BF16`, eliminating 150 serial GPU pipeline barriers
   per `M=1` step while matching unfused execution bit-for-bit (`Q8` `M=1` mean `19.27 → 18.66 ms` /
   `53.6 tok/s`, prefix hit `12.8×`; `Q4` `M=1` mean `12.75 → 12.52 ms` / `79.9 tok/s`, `M=16`
   `495.6 tok/s`; `BF16` 12/12 oracle bit-identical `worst_rel_l2 = 0.03108`, `worst_kl = 0.006894`).

Same-day serialized loopback HTTP SSE comparison between `ribn serve-gemma --quantize q4 --max-requests 32`
and `mlx-lm==0.32.2` (`mlx==0.32.4`) serving an identical 4-bit group-64 converted `google/gemma-4-E4B-it`
snapshot (`--decode-concurrency 16 --prompt-concurrency 8 --temp 0.0 --chat-template-args '{"enable_thinking":false}'`,
verified identical `21 / 663 / 1127` prompt token counts on both servers):

| Live HTTP SSE Q4 workload (`max_tokens = 64`) | `ribn serve-gemma --quantize q4` | `mlx-lm 0.32.2` Q4 (`c=16/p=8`) |
| --- | ---: | ---: |
| Short `c = 1` (`in=21, out=45/47`) | `79.6 tok/s` · TTFT **`19.7 ms`** · ITL `12.3 ms` | **`80.7 tok/s`** · TTFT `27.6 ms` · ITL **`12.0 ms`** |
| Short `c = 4` (`in=21, out=177/200`) | `199.8 tok/s` · TTFT **`27.5 ms`** · ITL `18.3 ms` | **`258.9 tok/s`** · TTFT `34.9 ms` · ITL **`15.0 ms`** |
| Short `c = 8` (`in=21, out=346/400`) | **`329.5 tok/s`** · TTFT `80.2/80.6 ms` · ITL **`23.1 ms`** | `312.3 tok/s` · TTFT **`55.0/55.3 ms`** · ITL `25.0 ms` |
| Short `c = 16` (`in=21, out=690/776`) | **`474.5 tok/s`** · TTFT **`98.5/99.9 ms`** · ITL **`32.2 ms`** | `375.2 tok/s` · TTFT `105.9/126.9 ms` · ITL `40.0 ms` |
| Short `c = 32` burst (`in=21`, `32/32 ok`) | **`478.8 tok/s`** · TTFT **`808 / 1,519 ms`** · ITL **`32.3 ms`** | `346.6 tok/s` · TTFT `1,047 / 2,757 ms` · ITL `39.4 ms` |
| Long `c = 1` cold (`in=663, out=28/9`) | TTFT `346.1 ms` · ITL `16.5 ms` | TTFT **`331.2 ms`** · ITL **`12.9 ms`** |
| Prefix `c = 1` cold / warm (`in=1127/1128`) | `591.1 →` **`38.4 ms`** (`15.4×` hit) | **`532.5`** → `556.2 ms` (no cross-suffix hit) |
| Prefix burst `c = 8` (`in=1126, out=512`) | **`281.2 tok/s`** · TTFT **`157.8 / 158.0 ms`** | `87.5 tok/s` · TTFT `3,909 / 3,910 ms` |
| Mixed `c = 8` (4 short + 4×663-tok, `out=282/232`) | **`271.1 tok/s`** · TTFT **`81.8 / 82.2 ms`** | `71.6 tok/s` · TTFT `2,338 / 2,339 ms` |
| Steady-state RSS / SIGTERM exit | `6.14 → 6.14 GiB` / **exit `0`** | **`4.97 → 5.00 GiB`** / exit `143` |

Note: on `Prefix c = 1 warm`, `Prefix burst c = 8`, and `Mixed c = 8` (which reused the earlier `Long c = 1`
prompt), Ribn's radix prefix cache shared immutable prefix blocks across distinct suffixes while
`mlx_lm.server` re-prefilled. On uncached short-prompt bursts (`c = 16`, `c = 32`), Ribn leads by
+26.5% and +38.1% aggregate throughput with lower p95 TTFT and ITL; `mlx_lm.server` leads on `Short c = 4`
throughput (`258.9` vs `199.8 tok/s`) and lower RSS (`5.00` vs `6.14 GiB`, since Ribn retains a 16K
shared KV pool of ~1.84 GiB). Scope limits remain single-process M3 Max observation without formal
multi-process randomized quality-matched external cohorts or CUDA/4090 parity.

### Unpack-once `M=2..4` GEMV and native pre-quantized MLX safetensors loading (2026-11-24)

Two follow-up improvements closed the remaining `M=2..4` decode gap and eliminated the 15 GiB BF16
checkpoint / load-time quantization requirement:
1. **Unpack-once `M=2..4` `Q4`/`Q8` GEMV (`crates/metal/src/quant_fast.metal`, `bf16/quant.rs`):**
   Replaced the 2-SG re-unpacking `q4_gemv_batch_impl` / `q8_gemv_batch_impl` with 4-SG (128-thread,
   1 col/SG) kernels that dequantize each 16-weight chunk once into registers before the `m = 0..BM_MAX`
   row loop. On M3 Max E4B direct `--release` sweep: `Q4 decode M=2` improved `13.01 → 12.30 ms`
   (`161.8 tok/s`), `Q4 decode M=4` improved `17.86 → 15.84 ms` (**`251.8 tok/s`, +13%**), and
   `Q8 decode M=4` improved `19.96 → 18.98 ms`, with all 12/12 BF16 oracle winners unchanged.
2. **Native pre-quantized MLX affine group-64 safetensors loading (`engine-metal`, `engine-gemma4`,
   `ribn-text`, `ribn-cli`):**
   Added `MetalBf16Executor::read_prequantized`, `Gemma4SourceEncoding::{Bf16, AffineQ8G64, AffineQ4G64}`,
   `ParameterPayload::AffineGroup64`, `language_model.model.*` namespace validation, and
   `Gemma4MetalQuant::resolve_for_source`. `ribn serve-gemma <mlx-dir>` / `ribn run-gemma <mlx-dir>`
   automatically loads pre-quantized MLX group-64 4-bit/8-bit packages (`mlx_lm convert -q --q-bits 4|8
   --q-group-size 64`) at native precision without requiring `--quantize`, while keeping `bf16` default
   for BF16 packages and explicitly rejecting mismatched `--quantize` overrides, unsupported quantization
   formats, or BF16-only backends (CPU / legacy Metal / CUDA).

Real-artifact qualification on `google/gemma-4-E4B-it` converted via `mlx_lm convert -q --q-group-size 64`
(`e4b_prequantized_mlx_oracle_and_prefix_gate`):
- **Pre-quantized Q4 (`3.94 GiB` on disk, `3.91 GiB` GPU weights):** `open = 28.9 ms`, `load = 566.8 ms`
  (**`595.7 ms` total** vs `2.74 s` online quant), **12/12 BF16 oracle winners** (`worst_rel_l2 = 0.45932`,
  `worst_kl = 0.391364`), bit-identical 512-token prefix cache (`262.88 → 15.60 ms`, `16.9×`).
- **Pre-quantized Q8 (`7.42 GiB` on disk, `7.39 GiB` GPU weights):** `open = 14.0 ms`, `load = 888.0 ms`
  (**`902.0 ms` total** vs `2.81 s` online quant), **12/12 BF16 oracle winners** (`worst_rel_l2 = 0.05542`,
  `worst_kl = 0.005627`), bit-identical 512-token prefix cache (`270.07 → 22.07 ms`, `12.2×`).

Same-day serialized live HTTP SSE head-to-head on the **identical 3.94 GiB pre-quantized MLX Q4 checkpoint**
(`ribn serve-gemma <mlx-q4-dir> --max-requests 64` with zero `--quantize` flag vs `mlx_lm.server`
`--decode-concurrency 16 --prompt-concurrency 8 --temp 0.0 --chat-template-args '{"enable_thinking":false}'`,
`max_tokens = 64`, `stream = true`, identical `1,203`-token long prompts and identical warmup text):

| Live HTTP SSE Q4 workload (same 3.94 GiB MLX Q4 dir) | `ribn serve-gemma <mlx-q4>` | `mlx-lm 0.32.2` Q4 (`c=16/p=8`) |
| --- | ---: | ---: |
| Full HTTP server startup to ready | `1.86 s` (vs `4.08 s` online quant) | `1.32 s` |
| Short `c = 1` (`out=64`) | **`71.6 tok/s`** · p95 TTFT **`35.7 ms`** · ITL **`13.6 ms`** | `43.4 tok/s` · p95 TTFT `351.7 ms` · ITL `17.8 ms` |
| Short `c = 4` (`out=256`) | **`217.9 tok/s`** · p95 TTFT **`100.0 ms`** · ITL **`17.6 ms`** | `171.2 tok/s` · p95 TTFT `214.8 ms` · ITL `20.3 ms` |
| Short `c = 8` (`out=512`) | **`307.2 tok/s`** · p95 TTFT **`116.6 ms`** · ITL **`24.6 ms`** | `189.3 tok/s` · p95 TTFT `729.3 ms` · ITL `31.3 ms` |
| Short `c = 16` (`out=1024`) | **`444.3 tok/s`** · p95 TTFT **`184.8 ms`** · ITL **`33.6 ms`** | `285.2 tok/s` · p95 TTFT `980.6 ms` · ITL `42.1 ms` |
| Short `c = 32` burst (`32/32 ok`) | **`449.9 tok/s`** · p95 TTFT **`2,433 ms`** · ITL **`33.7 ms`** | `223.1 tok/s` · p95 TTFT `6,260 ms` · ITL `56.0 ms` |
| Long `c = 1` (`in=1203`) | `36.9 tok/s` · TTFT **`643.2 ms`** · ITL `17.3 ms` | **`37.0 tok/s`** · TTFT `672.4 ms` · ITL **`16.7 ms`** |
| Prefix `c = 1` cold → warm (`in=1203`) | `656.2 →` **`40.7 ms`** (**`16.1×`**) · **`56.9 tok/s`** | `700.1 → 103.7 ms` (`6.8×`) · `47.9 tok/s` |
| Prefix burst `c = 8` (`in=1203`) | **`258.5 tok/s`** · p95 TTFT **`197.9 ms`** · ITL **`28.3 ms`** | `157.5 tok/s` · p95 TTFT `777.2 ms` · ITL `39.1 ms` |
| Mixed `c = 8` (4 warm-prefix + 4 short) | **`263.0 tok/s`** · p95 TTFT **`173.1 ms`** · ITL **`28.1 ms`** | `179.8 tok/s` · p95 TTFT `796.5 ms` · ITL `34.1 ms` |
| Steady-state RSS | `6.14 GiB` | `~5.0 GiB` (worker child; `uv` wrapper `0.04 GiB`) |

Scope limits: single-process-per-server M3 Max observation on identical 4-bit MLX checkpoints; does not
replace formal multi-process randomized quality-matched external serving cohorts, quantized task QA, or
CUDA/4090 packed-batch parity.

### Partial-envelope device requalification (2026-11-24)

On the M3 Max at `018224f`, the non-ignored suites below passed, including
`kv_pool_partial_envelope_batches_preempts_and_replays_bit_identically`. That
fixture exercises pressure and replay on a small Metal pool through the AR engine.

```sh
cargo test -p engine-metal --locked -- --test-threads=1
cargo test -p engine-gemma4 -p ribn-text -p ribn-cli --features metal --locked -- --test-threads=1
```

A release `serve-gemma` process on loopback loaded the pinned BF16 E4B snapshot
(`ee0ef6023621cff504d758262d4e04895a5af4a2`). After `/ready`, both model discovery
routes returned the configured model ID. Two identical greedy streaming chat
requests using a text-part array and `max_completion_tokens: 8` each returned
content and `[DONE]`. `/metrics` reported two TTFT observations and 208 prefix
hit tokens after the repeat, with 13 cached and zero pinned KV blocks at idle.
The server exited cleanly on SIGTERM. This HTTP smoke did not force pool pressure.

The ignored release BF16 gate on the same code and artifact
(`metal_modelwide::e4b_modelwide_matches_12_row_bf16_oracle_and_benchmarks`)
matched all 12 archived BF16 CPU oracle winners, with worst relative L2 0.03108
and worst KL 0.006894. The 513-token prefix replay hit 512 tokens and remained
bit-identical. The ignored `gemma_metal` real-artifact text facade test also
passed. The online Q8 and Q4 real-artifact gate also matched all 12 winners
and preserved bit-identical prefix replay at each precision. Worst relative L2
and KL were 0.06316 and 0.013561 for Q8, and 0.43213 and 0.605768 for Q4;
argmax agreement on these histories does not establish task-quality parity.
The real pre-quantized package gate was not rerun in that pass.

### Pre-quantized requalification and HTTP KV pressure (2026-11-28)

On the M3 Max, rebuilt native affine group-64 Q8 and Q4 packages from the pinned
`ee0ef6023621cff504d758262d4e04895a5af4a2` E4B BF16 snapshot with
`mlx-lm==0.32.2`, `mlx==0.32.4`, and `mlx-metal==0.32.4`:

```sh
mlx_lm.convert --hf-path "$RIBN_GEMMA_PACKAGE" --mlx-path "$quantized" \
  -q --q-group-size 64 --q-bits "$bits"
RIBN_GEMMA_PREQUANT_PACKAGE="$quantized" \
  cargo test -p engine-gemma4 --release --features metal --locked --test metal_modelwide \
    -- e4b_prequantized_mlx_oracle_and_prefix_gate --ignored --nocapture --test-threads=1
```

With the archived BF16 tensors, both packages matched all 12 winners and replayed
a 512-token cached prefix bit-identically. Worst relative L2/KL were
0.05542/0.005627 for Q8 and 0.45932/0.391364 for Q4. These are measurements, not
an expanded tolerance or a task-quality grant.

For HTTP, a disposable release build put a six-block limit on the unchanged
`serve-gemma` load path and logged the existing KV deferral, preemption and token
commit points. It did not change kernels, scheduling policy or the default
2,048-block pool. Each precision used separate fresh processes for serial control,
a four-request concurrent control at 2,048 blocks and a four-request burst at
six blocks. All requests used the real chat template, greedy sampling, EOS
ignored, and a 32-token limit. Their prompts occupied 30/30/29/31 tokens, so
every request fit individually but the four initial prompts required eight
blocks before decode. No pre-quantized server invocation set `--quantize`.

The lifecycle screen passed for BF16 and Q8 (one run each) and Q4 (three runs).
Each constrained burst reached six pinned blocks with four live HTTP requests;
logs recorded two capacity deferrals and three completion-safe preemptions.
Every request delivered 32 committed tokens, a single length finish and
`[DONE]`. Pinned and live counts returned to zero. An impossible 160-token
budget returned HTTP 400 with `invalid_request`, not the pre-fix HTTP 500.
Closing a 48-token stream after its first content delta incremented abandonment
and released all pinned blocks. Fresh and repeated recovery requests matched their
serial controls in these five runs. Both roomy and constrained servers shut down
cleanly. This is a real-model lifecycle check with a small pool, not a production
capacity or performance measurement.

Exact emitted token sequences versus the same package's serial control:

| Precision | Roomy burst, no preemption | Six-block burst |
| --- | ---: | ---: |
| BF16 | 4/4 | 4/4 |
| Q8 | 3/4 | 3/4 |
| Q4, three runs | 9/12 | 9/12 |

The Q4 telescope prompt first differed at output token 7 in all roomy cold
bursts, and at 7 or 25 in constrained bursts. An earlier constrained trace
differed at token 7 before that request's first preemption (after token 20).
The Q8 river-cleanup prompt first differed at token 29 in both cold burst arms.
These mismatches do not require preemption, but the comparison does not re-create
identical packed schedules or isolate the contribution of replay. The quantized
concurrent token-equality gate remains open. No kernel or cache changes follow
from this screen. Earlier runs, including a matching Q4 burst and a Q8 repeated
recovery text mismatch, are retained with the script, patch, raw token traces
and manifests under the ignored `benchmarks/results/qualification/gemma4-metal-pressure/`.

#### Public CLI BF16 pressure recheck (2026-11-30)

The ordinary release `serve MODEL --kv-blocks 6` path now runs the BF16
lifecycle check without a private loader patch. A separate default-pool
server supplies the serial control. Four concurrent 32-token streams match
the serial text, usage and finish; the small pool reaches six pinned pages
with four HTTP requests active. A permanent oversized request returns
HTTP 400. Abandoning a stream after its first delta is counted as
abandonment and drains pinned pages; fresh and repeated recovery streams
match serial. Both servers exit zero on SIGTERM.

The first run exposed an adapter bug: the HTTP 400 was counted as generation
failure. The receipt-free repeat after the fix ends with eight attempts
(six completions, one rejection, one abandonment and no generation
failures), no active requests and no pinned pages. The host fixture also
checks the same outcome classification for an SSE error after HTTP 200.
These counters show real KV pressure and recovery, not individual
preemption events or a production capacity limit. Separately,
`metal_decoder_reproduces_the_archived_greedy_tokens` passed on M3 Max
(26.51 s) against the pinned BF16 oracle with seven package assets checked
against their SHA-256 pins.

Local evidence:
`benchmarks/results/qualification/metal-cli-daily/20261130T070320Z/` (before)
and `benchmarks/results/qualification/metal-cli-daily/20261130T070543Z-metrics-fixed/`
(after).

#### Fixed-history packing and replay isolation

A release probe at `fb4b193` on the same M3 Max reproduced each selected HTTP
serial trace for all 32 output steps. The regenerated Q4/Q8 model shards and JSON
files matched the preceding run's SHA-256 manifests. The probe called `step_packed`
directly, using the same four rendered prompts and forcing the archived serial
tokens for every row. Each arm loaded a fresh model with a roomy pool and distinct
first pages. The Q4/BF16 target was the 29-token telescope prompt; the Q8 target
was the 31-token river-cleanup prompt. Repeating the serial arm was bit-exact.

Full BF16 logit rows bit-identical to serial on each common history:

| Only the named change | Q4 | Q8 | BF16 |
| --- | ---: | ---: | ---: |
| Pack all four prefills, then decode solo | 31/32 | 31/32 | 32/32 |
| Prefill solo, then pack decode (each of widths 2, 3 and 4) | 1/32 | 1/32 | 32/32 |
| Cold replay after emitting token 4 / 20, then decode solo | 0/28 · 0/12 | 0/28 · 0/12 | 0/28 · 0/12 |
| Same replay with 32 / 48 prefix tokens reused | 28/28 · 12/12 | 0/28 · 0/12 | 28/28 · 12/12 |

Packing decode alone reproduced the first roomy HTTP token flip at step 7 for
Q4 (`47277 → 49757`) and step 29 for Q8 (`28764 → 822`). Q4 also flipped at
step 15 on the forced history. At width 4, the full-row relative L2 at the first
flip was 0.00899 for Q4 and 0.00774 for Q8. The Q4 step-7 pair was tied in
serial and favored the packed choice by 0.125 after packing; the Q8 step-29
margin moved from +0.125 to −0.125 for the serial choice. Prefill-only packing
changed the first logit row for Q4/Q8 but did not change any winner. Cold replay
alone flipped the Q8 step-29 winner at both cuts; cached replay kept that winner
but was still not exact. Thus neither pressure nor replay is needed for the
packed decode failure, and cold recomputation can independently change results.

- **Q4:** Repeating the existing single-row quantized projection per packed row
  recovered 32/32 bit-identical rows at all three widths when applied to the body
  and LM head. Body-only recovered all winners but just 2/32 exact rows per
  width; head-only retained both flips. A single-dispatch candidate using the
  single-row grouped scale/bias expression in the packed loop still flipped step
  7 and had only 1/32 exact rows per width. Source-level algebra alone was not
  enough to recover the original evaluation.
- **Q8:** Repeating the single-row projections alone did not recover the serial
  winner. Suppressing only single-row FFN fusion changed the serial winner at
  step 29 to the packed choice; suppressing only K/V or PLE fusion did not.
  With all three fusions disabled and repeated projections the paths matched
  32/32, but this matched a **changed** serial control. A side-by-side tap at
  position 58 kept the archived serial outputs and compared identical FFN
  activation rows: fused FFN exactly matched dual projection plus separate GeGLU
  in all 42 layers. Separate single projections instead differed in 59 gate/up
  channels across 35 layers, changing the GeGLU output in 34 layers. The wider
  synthetic `10240×2560` test had matched, so shape alone was insufficient to
  expose this. Against an FP64 dot product over the original affine values,
  neither projection consistently won (dual closer 31/59, separate closer 28/59;
  52/59 discrepancies were adjacent BF16 values). At layer 0 up channel 2274,
  the FP64 value `0.00284573498` lay within `0.00192` BF16 steps of the rounding
  midpoint between the observed outputs `0.00283813477` and `0.00285339355`.

These are disposable diagnostics. None changes the serving path or numerical
gate. A replacement must preserve the selected projection contract across
widths and fused forms, then pass fixed-history replay, independent quality and
representative serving checks. The probe, patches, token tapes, selected logits
and FP64 replay are retained under the ignored `gemma4-metal-pressure/` evidence
as `matched-shapes/`.

#### Q4 shared row-grid GEMV screen (2026-11-29)

**Not promoted.** A single compiled Q4 GEMV pipeline used the stock singleton
reduction for widths 1–4. Grid Y selected the input and output row; each row
had its own threadgroups. This was one dispatch per projection, not one dispatch
per row. Unlike the earlier packed-loop candidate, width 1 and packed widths
used the same executable reduction. Fused singleton operations and widths above
4 were unchanged.

At `2ad72a0` on M3 Max, the same rebuilt, hash-verified Q4 package and four
HTTP token tapes exercised all four prompts as targets in the direct fixed-history
probe. The candidate preserved all 128 stock serial rows bit-for-bit. It matched
serial on 128/128 rows at each decode width (2, 3 and 4), and 128/128 for the
four-way packed-prefill arm, with or without packed decode. Stock matched only
4/128 at each packed decode width. With aligned prefix hits of 32 or 48 tokens,
candidate replay matched 112/112 and 48/48 rows after the two cuts; stock matched
28/112 and 12/48. Without prefix hits, neither variant was exact at any of the
160 cold replay rows. This establishes a narrow numerical control, not a fix for
arbitrary recomputation or concurrent serving.

Warmed timings used three fresh release processes per variant in interleaved
order `B1/C1/C2/B2/B3/C3`. Every process used the same teacher-forced inputs,
one discarded warmup plus three timed trials, and 14 measured decode calls per
trial and width. Prefill and model load were outside the clock. The 512-token
inputs were cycled from the short prompts for timing only. Entries are medians
of process medians, in milliseconds per full decoder step:

| Width | Short stock | Short row grid | 512 stock | 512 row grid |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 14.10 | 13.68 | 16.05 | 15.63 |
| 2 | 17.82 | 16.40 | 19.12 | 19.27 |
| 3 | 22.28 | 21.35 | 27.25 | 26.48 |
| 4 | 22.12 | 26.63 | 28.31 | 32.04 |

The short width-4 regression (+20.4% latency) exceeded the predeclared stop
rule: candidate process medians were 25.52–31.48 ms versus 19.41–23.21 ms for
stock. Long width-4 medians overlapped. The other cohorts do not establish a
speedup. The row grid has no explicit unpacked-weight reuse across rows;
these measurements do not attribute the regression to a particular device
counter. Keep stock execution. Use the exact row-grid results as a control if
screening a weight-reusing projection, not as grounds for a fallback that changes
numerical behavior again at width 4. No HTTP timing or task-quality gate was run;
Q8 was not changed or rerun. The patch, fixed-history metrics and six raw timing
runs are in `shared-row-grid/` alongside the ignored pressure evidence.

#### Q4 weight reuse and grid-order screen (2026-11-29)

Two disposable kernels at `5c51d79` tried to keep the singleton projection's
arithmetic while sharing weight loads across widths 1–4. The register variant
loaded each packed chunk and its affine metadata outside the row loop, with one
output column per SIMD group. The threadgroup variant staged four columns of
packed weights and metadata once and assigned a separate pair of SIMD groups to
each input row. Width 1 read global weights through the same shader without
staging. Singleton fusions and the wider GEMM paths were unchanged.

The hash-verified native Q4 package and all 32 forced steps of the telescope
history were the first screen. Packed positions were tested with the target in
both the first and last rows, against the fixed stock serial rows:

| Candidate | Serial rows bit-identical to stock | Packed rows bit-identical to its own serial, per width and position |
| --- | ---: | ---: |
| Register reuse | 0/32 | 1/32 |
| Threadgroup staging | 0/32 | 32/32 |
| Row grid, input row in X | 32/32 | 32/32 |

The register variant already selected `31099` instead of `12002` at serial
step 15. Threadgroup staging selected `49757` instead of `47277` at serial
step 7, even with staging off. Its intra-variant equality therefore does not
preserve the stock numerical contract. Both explicitly shared-load variants
stopped before timing. The observed changes do not establish a particular
compiler transformation.

The third arm only swapped the axes of the prior exact row grid: adjacent X
coordinates now compute different input rows for the same weight tile. It
passed the first numerical screen, but did not explicitly reduce the shader's
weight loads. A fresh six-process timing comparison used the same interleaved
method as the prior grid screen. Short width-2 medians moved from 13.67 to
16.33 ms; short width-4 medians moved from 18.95 to 24.44 ms (+29.0%), with
nonoverlapping process ranges at both widths. At width 4 the ranges were
16.21–21.60 ms stock and 22.95–30.33 ms with the axes swapped. The 512-token
width-4 medians were 23.79 and 29.83 ms, with overlapping ranges. Axis order
alone did not recover performance; the test did not measure launch order or
cache behavior. Broader numerics and serving gates were not run for this arm.

**Keep stock.** The next arithmetic candidate needs an explicit reduction
contract and an operator-level check on captured real activations before more
full-model timing. In particular, an internally exact packed kernel is not
sufficient if its new width-1 path has already changed. Patches, numerical
comparisons and raw timings are retained under `shared-weight/` alongside the
ignored pressure evidence.

#### Explicit Q4/Q8 reduction on captured FFN inputs (2026-11-29)

**Not promoted.** On M3 Max at `a4afb12`, a disposable tap captured layer 0's
actual BF16 FFN inputs, packed gate and up weights, affine metadata, and stock
fused output. The native group-64 packages rebuilt from the same E4B snapshot
matched the archived SHA-256 manifests. The four Q4 rows came from the forced
telescope history (positions 29, 34, 42 and 58); the four Q8 rows came from
river cleanup (31, 36, 44 and 58). Both matrices were `10240 × 2560`. The tap
left all 32 serial logit rows bit-identical to a fresh no-tap run in each
encoding. It matched all 32 archived Q4 rows and all six saved Q8 rows. The
standalone Metal replay also reproduced all eight captured stock fused rows
exactly.

The candidate unpacks each code once across up to four rows. It uses FP32
`fma(q, scale, bias)` for each weight and FP32 `fma(w, x, acc)` in ascending
inner-index order within each lane. Each lane visits 16 contiguous weights
per 512-weight tile. A fixed shuffle-down tree at offsets 16, 8, 4, 2 and 1
reduces the lanes before one BF16 round-to-nearest-even. With Metal fast math
off, every singleton FP32 output matched an independent CPU implementation
of that tree bit-for-bit. Rotating the four inputs through every position at
widths 2–4 made no changes to the candidate's FP32 projection sums, BF16 gate
and up words, or fused GeGLU outputs. Fused GeGLU matched separate projections
followed by the same table and BF16 product. The previously exact Q4 row grid
again matched stock singleton, but the candidate did not match either one.

| Singleton comparison (differing BF16 words) | Q4 | Q8 |
| --- | ---: | ---: |
| Explicit projection vs. stock projection | 7 / 81,920 | 15 / 81,920 |
| Explicit fused GeGLU vs. stock fused GeGLU | 6 / 40,960 | 13 / 40,960 |
| Stock split GeGLU vs. stock fused GeGLU | 0 / 40,960 | 7 / 40,960 |
| Same split/fused control with fast math off | 0 / 40,960 | 0 / 40,960 |

The unchanged stock kernels in the fast-math-off diagnostic library also
changed singleton projections (7 Q4 and 5 Q8 words) and fused outputs (7 Q4
and 8 Q8 words) relative to default. The two libraries append different probe
kernels, so this does not isolate a particular compiler transformation. Against
independently computed FP64 affine dots rounded to BF16, the candidate differed
in 5 Q4 and 8 Q8 words, compared with 6 and 12 for stock singleton. Those
counts do not qualify replacement logits or task quality. With default fast
math, the tested Q8 split and fused outputs disagree on identical inputs. A
unified contract must name which serial control it preserves or qualify a new
numerical baseline.

No candidate full-model rollout, cold/cache replay, timing, or HTTP gate was
run. Keep stock under the current serial-equivalence rule. Before considering
a changed arithmetic baseline, require fixed-history full-model checks
(including cold and cached replay) and independent quality acceptance. The
capture patch, runner, operands, and log are under `explicit-reduction/`
alongside the ignored pressure evidence.

### Indexed KV eviction under cache churn (2026-11-29)

The host pool now indexes only unpinned cached leaves in LRU order. Pinning
removes a leaf from the index; evicting a last child can expose its parent
at the parent's original age. This changes victim selection from a full scan
to an ordered lookup without changing the policy or resident KV storage.

On M3 Max, a single-threaded release probe compared seven interleaved runs of
20,000 two-page prompt cycles per configuration against `51f0fc5`. Each run
started with a full pool. Block-ID digests, hit-token totals and eviction
counts matched the scan. Median host times, in ns per cycle:

| Pool | Workload | Scan | Index |
| --- | --- | ---: | ---: |
| 2,048 blocks | Cold churn | 3,185 | 464 |
| 2,048 blocks | Repeated prompt with prefix hit | 109 | 159 |
| 64 blocks | Cold churn | 491 | 481 |
| 64 blocks | Repeated prompt with prefix hit | 109 | 144 |

The large full pool benefits under churn; a warmed hit pays a small index
update cost. This is an allocator probe, not a throughput or TTFT result.
The synthetic `metal_modelwide` tests passed bit-exact cache reuse and LRU
eviction, plus pressure deferral, wakeup and rejection of impossible requests.
No full-model Metal serving or CUDA device benchmark ran for this change.

### Resident KV backing grants (2026-11-29)

The native model-wide loader checks the fixed resident K/V buffer lengths
and reserves them before device preparation. In the mixed-width synthetic
fixture, the two owners held 3,072 bytes. An undersized or closed authority
rejected the load. A failure injected while allocating the second owner's V
buffer returned the partial backing's grant. With real Metal buffers, a
second loader sharing the same authority was refused while the first model
was live. Prefix eviction did not refund its backing; model drop returned the
grant and a second load succeeded.

The synthetic bit-exact prefix and pressure gates passed on M3 Max. The
standalone gated native command still required terminal proof for retirement;
uncertain retirement of a full model was not injected. The release
`ribn-text` Metal facade (Native and Graph) and `engine-gemma4` decoder
reproduced the pinned E4B BF16 archive. That gate charged only resident KV
buffer lengths.

### Combined KV and scratch grant (2026-11-29)

The same four-page fixture now needs one grant of 19,004 bytes: 3,072 for
KV, 15,096 for BF16 scratch, and 836 for u32 scratch. A budget one byte short
rejects before device preparation even though KV alone fits. Host regressions
reject overflow in element counts and buffer lengths. Injected failures partway
through KV and again after all 18 BF16 scratch buffers return the entire grant.

On M3 Max, all five synthetic model-wide integration tests passed, including
bit-exact prefix reuse, shared-budget refusal, eviction without refund, and
reuse of the grant after drop. The pinned E4B BF16 text facade and decoder
archive checks passed again. This gate did not charge weights or auxiliary tables.

### Full native resident buffer grant (2026-11-29)

The same grant now includes weights and the RoPE and GeLU tables. The weight
plan binds retained readers to BF16, online conversion, or native affine
upload before device preparation. The affine byte calculation is shared with
both backend upload paths. A budget one byte below the complete layout rejects
even though KV and scratch fit. Truncating a disposable fixture after opening
its source failed during weight upload and returned the entire grant.

On M3 Max, the synthetic online and native MLX Q4/Q8 paths used the same exact
grant and matched prefill and decode logits bit-for-bit. The pinned BF16 E4B
facade and decoder archive passed. On the same pinned BF16 source, real online
Q4 and Q8 each matched 12/12 archived winners and reproduced the 512-token
cached prefix bit-for-bit; worst KL was 0.605768 for Q4 and 0.013561 for Q8.
The full native pre-quantized E4B gate was not rerun. These are requested
buffer lengths, not a peak bound on host staging, drivers or the device.

### CLI and text facade resident cap (2026-11-29)

On the pinned E4B BF16 package, the default native prepared layout reported
16,886,559,576 requested resident buffer bytes. At that exact cap,
`benchmarks/local_cli_smoke.py --max-resident-bytes` exercised both `run` and
`serve`: four output tokens matched byte-for-byte over stdout and chat SSE,
and SIGTERM exited zero. One byte below the layout, `run` rejected the load;
`serve` logged the refusal before reporting faulted `/ready` (503) and
exited with an error on SIGTERM. This records the old startup behavior;
see [serving](../docs/serving.md) for the current exit contract.

The real text-facade archive also passed with a caller-supplied authority:
its grant matched the native report while the model served and returned to
zero after shutdown. The Graph control passed without a resident byte report.
CPU-only CLI tests rejected this option for GGUF and non-Metal packages.

### Packed batch preflight (2026-11-30)

A direct two-slot offer of 33 tokens against 32 prepared rows now rejects
without growing host staging or reserving pages. A separate two-slot offer
needing two new pages with only one available leaves the pool's residency,
cache statistics, and committed positions unchanged. Single-slot growth also
checks feasibility before evicting. This does not change eviction policy for
fitting offers or roll back cache evictions after an unrelated staging error.

The Metal synthetic pressure, preemption/replay and prefix parity tests passed.
Pinned E4B matched the text archive and passed the four-token CLI/SSE smoke
at the same resident cap. No new throughput measurement ran.

### Packed completion validation (2026-11-30)

A three-row host fixture interleaves incomplete prefill with two output rows.
Short argmax and logit buffers, a wrong vocabulary width and an out-of-range
token all fault the paged executor before it samples or commits any logical
row. The fixture withholds retirement, verifies slot pins are retained, then
admits cleanup on retry. These faults are injected at the host backend seam,
not in a full device command.

The five synthetic Metal model-wide tests and the pinned E4B BF16 text and
decoder archive checks passed. Submission is still synchronous and depth one.

### Explicit KV page count through the CLI (2026-11-30)

On the pinned E4B BF16 package, `--kv-blocks 8` reduced the requested resident
layout from 16,886,559,576 to 15,014,851,416 bytes, with 7,340,032 bytes of KV.
The default layout refused the lower cap, and the eight-page layout refused
one byte below its exact cap. At the exact cap, `run` and `serve` matched four
output tokens, including SSE usage and clean SIGTERM. An HTTP request whose
reachable continuation exceeded the 128-token pool returned 400; the healthy
request immediately after it still passed. The default 2,048-page text facade
and the Graph archive control also passed. This is not a peak memory test.

```sh
python3 benchmarks/local_cli_smoke.py target/release/ribn "$package" "$new_results_dir" \
  --kv-blocks 8 --max-resident-bytes 15014851416
```

### Host-only resident layout inspection (2026-11-30)

`ribn inspect` uses the native loader's layout checks without transferring
weights or obtaining a device. With the same pinned package, it calculated
15,014,851,416 requested bytes at eight KV pages and rejected a cap one byte
lower. Online Q4 and Q8 plans at eight pages reported 4,287,574,872 and
8,018,801,496 requested bytes; these were metadata calculations, not device
loads. A synthetic source remained plannable after its open weight file was
truncated. The pinned BF16 text gate matched the inspection report to the actual
grant, and eight-page exact-cap CLI/HTTP parity passed again.

```sh
target/release/ribn inspect "$package" --kv-blocks 8 --max-resident-bytes 15014851416
```

### Frozen endpoint QA at concurrency one (2026-11-30)

The current model-wide Metal BF16 path passes the
[frozen 128-question endpoint screen](README.md#frozen-gemma-endpoint-qa)
against stock MLX-LM at client concurrency one. Both complete all 128 streams.
Only one whole answer differs; Ribn gains on it and loses on none.

| Engine | Verified terminals | Stop / length | Completion tokens | Exact matches | Mean token F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX-LM | 128/128 | 127 / 1 | 1,226 | 68/128 | 77.942765% |
| Ribn | 128/128 | 127 / 1 | 1,224 | 69/128 | 78.333390% |

On `5730005db2c2fd1400568704`, MLX-LM returns `the profession of journalism`
(EM false, F1 1/2) and Ribn returns `journalism` (EM true, F1 1). Keep the whole
answers and frozen scoring policy. This is not a rerun of the
[CUDA comparison](gemma4-cuda-baseline.md#frozen-corpus-http-qa-2026-11-11).

Both used the same pinned Gemma 4 E4B BF16 snapshot on one M3 Max (macOS 26.7.3).
All seven runtime files matched the [package manifest](gemma4-reference/model.toml).
The pinned tokenizer JSON in raw mode and MLX-LM's default raw encoder both
reproduced all frozen prompt IDs offline; the HTTP usage audit separately verifies
the per-request counts, totaling 26,421 prompt tokens per engine. The client was
AIPerf 0.13.0 with Python 3.13.11, Transformers 5.24.1 and tokenizers 0.23.3.
Ribn was built from `c177003` with `--release --locked --features metal`; the
incumbent was MLX-LM 0.32.2 with MLX 0.32.4.

Run the servers serially using the prepared fixed schedule (greedy, EOS enabled,
cap 64, no warmup, client c1, 120-second client timeout):

```sh
ribn serve "$package" --bind 127.0.0.1:8000 --model-name ribn \
  --max-requests 1 --max-connections 8 --max-output-tokens 64 \
  --connection-deadline-secs 120
# In a separate model process, after Ribn exits:
python -m mlx_lm.server --model "$package" --host 127.0.0.1 --port 8000 \
  --prompt-cache-size 0 --temp 0
```

Use API model ID `ribn` or `default_model`, respectively. Ribn used its default KV
pool and prefix cache; MLX-LM's retained prompt cache was disabled. Both processes
exited zero on shutdown and their process groups were absent before reuse of the
GPU. The [offered-workload gate](README.md#timestamped-text-replay) passed on the
native exports. The pair matches declared inputs and client caps, not server
admission, cache behavior or physical work. There are no c4, pressure, cancellation,
SLO, performance ranking or broader quality claims from this single pair.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T033059Z/`.
The first preparation selected a different archived corpus and was rejected before
server startup. The completed pair uses the sealed corpus with no replaced runs.

### Frozen endpoint QA at concurrency four (2026-11-30)

The same BF16 executable and incumbent server source, with the same package
and Python dependencies, complete all 128 frozen requests per engine at c4.
Set `max_concurrency = 4` in both manifests and `--max-requests 4` for Ribn;
leave the other settings above unchanged. The engines ran serially in the
reverse order of c1, MLX-LM first. Both exited zero and their groups retired
cleanly. The offer check passed on the c4 pair. The client clocks show four
overlapping request lifetimes at 108 starts for Ribn and 117 for MLX-LM;
this does not establish concurrent GPU work or physical batch width.

| Engine | Verified terminals | Stop / length | Completion tokens | Exact matches | Mean token F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX-LM | 128/128 | 127 / 1 | 1,244 | 69/128 | 78.035771% |
| Ribn | 128/128 | 127 / 1 | 1,224 | 69/128 | 78.333390% |

Ribn's text, usage and finish reason match its c1 control on all 128
questions. MLX-LM changes two answers at c4: it now returns `journalism`
on `5730005db2c2fd1400568704`, but adds an explanation to
`56f8575aaef2371900625ffe`. On the latter, the two full answers both
miss exact match; Ribn's F1 is 2/3 and MLX-LM's is 2/7. The c4 comparison
therefore passes with one gain and no losses. This is observed concurrency
sensitivity, not an isolated diagnosis of the incumbent's batching path.

Use BF16 c4 for the next matched mixed-arrival SLO comparison. Keep the same
quality policy, qualify server admission under offered load, and distinguish
client dispatch latency from planned-arrival latency. This finite quality
screen does not qualify c8, lower precision, pressure, or a speed ranking.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T034056Z/`
retains the raw runs, scoring receipt, asset and executable identities, and
the c1/c4 control in `decision.json`.

### Matched Gemma E4B BF16 versus llama.cpp on Metal (2026-12-01)

Ribn `6198704` and llama.cpp `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`
completed the same frozen 128-question SQuAD workload on one Apple M3 Max.
Across c1 and both c4 orders, every visible answer, finish reason and core
token count matched. Each run used 26,421 input and 1,224 output tokens,
with 69/128 exact matches, 78.33% token F1, and one length finish. No request
was rejected, timed out or dropped.

| Client cap and process order | First-content median, Ribn / llama.cpp | First-content p95, Ribn / llama.cpp | Time to finish all 128, Ribn / llama.cpp |
| --- | ---: | ---: | ---: |
| c1, Ribn first | 162 / 321 ms | 284 / 532 ms | 61.01 / 91.77 s |
| c4, llama.cpp first | 389 / 578 ms | 714 / 1,171 ms | 35.78 / 55.67 s |
| c4, Ribn first | 342 / 611 ms | 580 / 1,138 ms | 31.79 / 53.94 s |

A separate c4 llama.cpp run left KV precision and flash selection at their
CLI defaults (F16 and automatic). It matched all 128 response signatures
again, with 552 ms median to first content and a 49.79 s drain. This is one
sensitivity check, not another opposite-order pair.

Both loaded the pinned [Gemma E4B BF16 checkpoint](gemma4-reference/model.toml).
Ribn used the SafeTensors package. llama.cpp used a separate GGUF produced by
its pinned `convert_hf_to_gguf.py --outtype bf16` with Transformers 5.20.0 and
tokenizers 0.23.3. The converted GGUF SHA-256 is
`cbca1d0d6d9bcc44e4f8109673d2fa7a961fb803819955e2e9d53aa817053490`.
These are the same source checkpoint, not identical files or identical
internal precision. Build `llama-server` with `GGML_METAL=ON` and
`LLAMA_USE_PREBUILT_UI=OFF` in a fresh build directory; build Ribn with
`cargo build --release --locked -p ribn-cli --features metal`.

Run one server at a time, with `parallel` equal to the client cap:

```sh
ribn serve "$package" --bind 127.0.0.1:8000 --model-name matched-gemma \
  --max-requests "$((2 * parallel))" --max-connections 16 \
  --max-output-tokens 64 --connection-deadline-secs 120
# After the first server exits:
llama-server -m "$gguf" --host 127.0.0.1 --port 8000 --alias matched-gemma \
  --parallel "$parallel" -ngl all --no-ui --ctx-size 32768 \
  --kv-unified --kv-unified-per-slot 16384 --cache-type-k bf16 \
  --cache-type-v bf16 -fa on
```

Replay the [frozen rendered prompts](README.md#frozen-gemma-endpoint-qa) with
streamed `/v1/completions`, greedy sampling, EOS enabled and a 64-token cap.
Ribn takes the rendered string as is. For llama.cpp, remove only the
leading `<bos>` from the string: its Gemma loader forces automatic BOS
and otherwise adds a second one. The actual Ribn processor and llama.cpp's
`/tokenize` each matched every frozen input token ID after that adjustment.
Both kept prompt caching enabled. This compares user-visible work, not the
number of physically recomputed prefix tokens. The untimed verbose check
confirmed llama.cpp offloaded all 43 layers to Metal.

An untimed OpenAI Python SDK 2.37.0 check sent the same eight chat messages
to both servers, changing only the client's base URL. With default thinking
on, llama.cpp hit the 64-token cap on the first case and failed the terminal
chat check. With llama.cpp `--reasoning off` to match
Ribn's non-thinking mode, all eight text, finish and usage signatures matched
each other and their raw controls. The SDK found the same model alias in
both `/v1/models` responses. This covers streamed single-turn text chat, not
tools, reasoning, or all OpenAI API features.

One disjoint warmup per process was excluded. Timed requests used fresh
loopback connections and were issued as client credit returned. This is a
finite drain, not a planned-arrival or saturation benchmark. The result is
limited to this artifact, hardware, and text workload; it does not measure
memory peaks, overload, public deployment, other models, or any CUDA or
vLLM/SGLang comparison. Commands, conversion and build pins, raw SSE and
re-audited comparisons are retained under
`benchmarks/results/qualification/gemma4-llama-metal/20261201T005555Z/`.

### Planned-arrival Gemma E4B BF16 versus llama.cpp (2026-12-01)

The same M3 Max, model pair, executable revisions and frozen 128 requests
as above were tested with timed offers instead of waiting for client credit.
The converted GGUF reproduced the previous SHA-256. A loopback client offered
from a monotonic clock independent of the four HTTP workers. Up to eight more
arrivals could wait in the client queue. First- and last-content clocks start
at the **planned** offer, including client delay. A pass requires first content
within 500 ms, last content within 2 s, and a complete stream. These are
benchmark thresholds, not product SLOs. Unlike the earlier MLX-LM diagnostic,
this one does not classify inter-token latency.

With a group of four offers every 2 s, even groups burst together and odd
groups are spaced at 0/200/400/700 ms. Every server completed all 128 requests
in both process orders. All outputs, finish reasons and token counts matched
the earlier c1 control. No arrival was refused and no HTTP attempt failed.
Early collection overlapped host checks. The third pair ran without other
Ribn checks, and the spread persisted; this does not isolate its cause.

| Process order | Passes, Ribn / llama.cpp | Goodput, Ribn / llama.cpp | Planned first-content p95, Ribn / llama.cpp |
| --- | ---: | ---: | ---: |
| Ribn then llama.cpp | 125 / 56 | 1.98 / 0.89 req/s | 455 / 854 ms |
| llama.cpp then Ribn | 92 / 51 | 1.45 / 0.80 req/s | 807 / 972 ms |
| llama.cpp then Ribn, no parallel Ribn checks | 82 / 21 | 1.29 / 0.33 req/s | 809 / 1,511 ms |

The largest controller offer lag was 31 ms. In the third pair llama.cpp's
p95 delay between planned arrival and HTTP attempt start was 869 ms, versus
36 ms for Ribn. That includes time waiting on the client workers; it is not
an isolated server queue measurement.

At the faster schedule (groups every 750 ms and odd offsets 0/60/120/200 ms),
the client queue fills and refuses new offers; those are **not server
rejections**. The engines do not complete the same set of requests in this
arm. Ribn completes 85–86 offers and llama.cpp 61–67; their client queues
refuse the rest. All completed rows match the c1 reference signatures, and
all issued HTTP requests complete. **Neither server meets the joint latency
limits on any offer in either fast run.** On all but four to five completions
per run, the 500 ms first-content budget had already expired at HTTP start.
This exposes backlog under the chosen client envelope, not an independent
serving capacity bound.

Run and replay scripts, raw clocks and SSE, schedule hashes, and independent
checks are retained under
`benchmarks/results/qualification/gemma4-llama-metal/20261201T025319Z-arrivals/`.

### Server-side Gemma Metal overload and recovery (2026-12-01)

Two fresh process orders on the same M3 Max and pinned E4B BF16 artifacts
as above, with Ribn's native Metal `--max-sequences 4` and llama.cpp's
`--parallel 4`. Both use BF16 KV, 32,768 aggregate KV tokens, and a 16,384
per-sequence context limit. Transport settings (24 Ribn connections and 24
llama.cpp HTTP threads) do not bind in this test. After a disjoint warmup,
each process receives two sets of 12 distinct frozen prompts. All 12 clients
send within 1.9–4.4 ms of each offer epoch, before any completion content;
there is no client waiting room or refusal. The joint diagnostic is still
500 ms to first and 2 s to last content, from the planned offer.

Ribn with 12 HTTP slots and llama.cpp with its stock deferred queue complete
all 12 offers in each of the four full paired bursts, with exact text, finish
and core usage per offer. Per order the two bursts use 4,980 input and 210
output tokens per engine. llama.cpp reports four processing and eight
waiting; Ribn observes twelve outstanding HTTP requests. Ribn's server-side
median enqueue-to-admission time is 587–683 ms, versus 30–34 ms with four
HTTP slots; this is neither client dispatch delay nor GPU time.

| Order and burst | Queued Ribn / llama.cpp drain (s) | Planned first-content median (ms) | Joint passes / 12 |
| --- | ---: | ---: | ---: |
| Ribn queue after llama.cpp, 1 | 2.148 / 3.291 | 1,029 / 1,346 | 1 / 0 |
| Ribn queue after llama.cpp, 2 | 2.069 / 3.016 | 851 / 1,271 | 4 / 0 |
| Ribn queue before llama.cpp, 1 | 2.124 / 3.042 | 870 / 1,188 | 5 / 0 |
| Ribn queue before llama.cpp, 2 | 2.132 / 2.852 | 864 / 1,230 | 5 / 0 |

The matched bursts drain 1.34–1.53× as fast on Ribn, but most offers still
miss the joint limits. The initial reverse attempt was not equivalent:
llama.cpp returned `the profession of journalism` instead of `journalism`
on one question and used five rather than three completion tokens. The
strict equality check stopped that run after collecting the burst. The fresh
reverse repeat captured wire success and quality separately and matched the
reference. The initial mismatch is retained; equivalence is not guaranteed
under arbitrary packing.

With **four** HTTP slots Ribn completes four and returns eight HTTP 503s in
each burst, with refusal-header p95 2.2–4.5 ms from planned offer. Its joint
pass counts are 2, 4, 1 and 4 out of 12. There are no transport refusals or
deadlines. This is load shedding, not a throughput comparison against the
queueing runs: requests receiving 503s do no generation work.

After each burst a separate four-request wave disconnects one designated
stream on first content. In the six full processes every other peer finishes
with its exact reference signature, and every immediate next request
completes. Ribn's counters reconcile 96 successes, 32 refusals and eight
abandonments across its four processes, with zero failures. Its active
requests and pinned blocks return to zero; cached and free blocks sum to the
original pool. llama.cpp returns to zero processing and deferred requests.
Idle is checked after the recovery request, not inferred from TCP shutdown.
This finite loopback result does not cover physical-memory peaks, KV
exhaustion, queued or stalled-reader cancellation, sustained overload,
CUDA or vLLM/SGLang.

Local evidence: `benchmarks/results/qualification/gemma4-llama-metal/20261201T033449Z-server-overload/`
retains exact commands, raw SSE and clocks, counter series, independent
comparison, the initial non-equivalent burst and process retirement.

### BF16 c4 mixed-arrival dispatch SLO diagnostic (2026-11-30)

Ribn meets the joint dispatch objective on **123/128** attempts and stock
MLX-LM on **73/128** in one matched-offer pair. Both verify all 128 terminals.
Ribn has no per-question quality loss on this schedule. This is a bounded
diagnostic, not a measured capacity or competitive ranking.

Use the same servers, builds, pinned package, frozen prompts and c4 envelope
as the [c4 quality screen](#frozen-endpoint-qa-at-concurrency-four-2026-11-30).
Run Ribn then MLX-LM, with a fresh process each. Change only the trace offsets
and add the SLOs. Divide the original ordered trace into four-request groups.
Group `g` starts at `2,000 × g` ms. Even groups offer all four at that offset;
odd groups add `0, 200, 400, 700` ms, respectively. Preserve order, session IDs,
prompts, and cap 64. The 32 groups cover 62.7 s of declared arrivals. There is
no warmup. Both use a 120 s client timeout.

```toml
[slo]
ttft_ms = 500
last_content_ms = 2000
itl_ms = 125
```

These diagnostic objectives were set before collection, using the prior c4
controls as context. They start at **actual client dispatch**. AIPerf's ITL is
the average decoded-content window per completion token after the first, not
individual token gaps. The last-content objective excludes terminal delivery.
Goodput divides joint passes by the whole profiling phase, including idle
and drain.

| Engine | Verified terminals | Burst passes / 64 | Spaced passes / 64 | Joint passes / 128 | Audited goodput (req/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX-LM | 128/128 | 27 | 46 | 73 | 1.152 |
| Ribn | 128/128 | 59 | 64 | 123 | 1.950 |

Every trace row was issued once. Both runs reached four overlapping
client-start-through-`[DONE]` lifetimes without exceeding the cap. There were
no observed rejections or cancellations and no undefined SLO outcomes.
This checks the admission envelope below rejection; it does not equate
server-side queues, scheduler policies, or physical batch widths. TTFT
accounts for 53 of MLX-LM's 55 joint misses and four of Ribn's five. All
five Ribn misses occur on burst groups.

The report retains declared offsets, monotonic request clocks, and the
epoch-based send-offset diagnostic separately. The diagnostic's upper
extrema are about 12 ms for Ribn and 937 ms for MLX-LM, not qualified
planned-arrival lateness. The validator does not align the worker and
controller monotonic clocks. Do not add these offsets to TTFT or reuse
dispatch attainment as intended-arrival attainment.

Ribn matches its zero-offset c4 text, usage and finish reason on every
question (69/128 exact matches, 78.333390% mean token F1). MLX-LM scores 68/128
and 77.942765%. The only mixed-schedule answer difference is `journalism`
against `the profession of journalism` (Ribn first), using the same whole-answer
scorer. Both runs report 26,421 prompt tokens; Ribn and MLX-LM report 1,224
and 1,226 completion tokens respectively. The two server groups retired
cleanly. This first pair alone does not establish repeatability, overload
admission, pressure or recovery. The reverse-order repeat follows.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T034836Z/`
contains the predeclared plan, exact schedule, native exports, offer check,
SLO partition and frozen scores.

### Reverse-order BF16 c4 mixed-arrival repeat (2026-11-30)

The same schedule, server settings, executable bytes and client dependencies
were retained. This time MLX-LM ran first. All four runs across the two
pairs verify 128 terminals each, peak at four overlapping client request
lifetimes, and have no observed rejection or cancellation. Each engine
returns exactly the same text, finish and usage per question in both runs;
Ribn has one per-question gain and no loss to MLX-LM in each pair.

| Model process order | Ribn burst / spaced passes | MLX-LM burst / spaced passes | Ribn joint / 128 | MLX-LM joint / 128 | Audited goodput (req/s), Ribn / MLX-LM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ribn, then MLX-LM | 59 / 64 | 27 / 46 | 123 | 73 | 1.950 / 1.152 |
| MLX-LM, then Ribn | 36 / 64 | 29 / 43 | 100 | 72 | 1.580 / 1.135 |

Ribn's dispatch attainment is higher in both observed pairs, but its burst
result drops from 59/64 to 36/64. All 28 Ribn misses in the repeat are burst
requests, and 26 miss TTFT. Spaced attainment stays 64/64. The benchmark
does not isolate process order as the cause. The epoch send-offset upper
extrema in the repeat are 44 ms for Ribn and 1,112 ms for MLX-LM; they remain
diagnostic, not aligned planned-arrival latency.

Use both pairs as the dispatch baseline for this exact schedule. Investigate
burst TTFT variation before setting a target or changing execution policy.
The measurements do not rank other workloads or qualify intended-arrival SLOs,
overload, pressure or recovery.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T035725Z/`
includes the native exports, clean retirement, and `repeats.json` with the
verified same-engine comparisons.

#### Offline attribution of the Ribn burst TTFT change

Re-auditing the two frozen pairs places the change after the client finishes
sending the request, not in later launches within a burst. The 64 Ribn burst
requests have 4 then 26 TTFT misses. Matched by trace session, 23 newly miss
and one recovers. Among the 23 new misses, median TTFT rises by 209.8 ms;
median time from the client send-body callback to its first received body
chunk rises by 210.8 ms. That interval rises by 41.7–458.9 ms per request,
while the rest of TTFT changes by at most 3.2 ms in magnitude.

The widest observed launch spread in any Ribn burst is 4.0 ms in the first
pair and 3.4 ms in the repeat. For each new miss its start relative to the
first peer's start changes by at most 3.2 ms. No Ribn burst starts with a
different group's client stream still outstanding through `[DONE]`. This
rules out large staggered client launches or cross-group client carry-in as
the measured explanation, not an effect of launch order on the server.

The HTTP trace timestamps are projected from one monotonic origin per
request in pinned AIPerf. Differencing marks **within** that trace cancels
the projection offset. No controller epoch is joined to a worker clock.
Across the new misses, send-end→headers grows on 14 requests and
headers→first body on 22; both grow on 13. Neither interval is an internal
server clock. The traces cannot assign the increase to ingress/tokenization,
runtime admission, device prefill, SSE emission or client receive scheduling.

The next gate is request-correlated server timing: separate body handling and
text preparation/enqueue, runtime admission and first committed output, and
first nonempty SSE emission. Enqueue is not admission. Qualify the receipt's
boundaries on the host before using it on a device. Do not infer a kernel or
scheduler change from the client intervals alone.

Local offline evidence:
`benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T040653Z-offline-ttft/`
contains the analyzer, input digests and paired per-request intervals. No new
device run was used.

#### Instrumented Ribn mixed-c4 server timing (2026-11-30)

One fresh Ribn E4B BF16 server at `f45b857` served the identical 128-request
mixed schedule with `capture_server_timing = true`. The two uninstrumented
pairs were kept unchanged; no incumbent was run. AIPerf 0.13.0 revalidation
verifies 128 terminals and 128 first-content receipts. Text, usage and finish
match both frozen Ribn runs on every question. The client again reaches four
overlapping request lifetimes, with at most 4.31 ms between the first and
last launch in a burst.

| Server stage (median ms) | Burst (64) | Spaced (64) |
| --- | ---: | ---: |
| HTTP slot to body ready | 0.017 | 0.020 |
| Body ready to runtime enqueue | 1.81 | 10.67 |
| Enqueue to first admission | 29.55 | 30.34 |
| Admission to first committed token | 235.63 | 104.55 |
| First token to first nonempty SSE | 0.052 | 0.041 |

Admission-to-first-token is the largest stage on 58/64 burst requests and
both observed TTFT misses. The two misses record 454 and 471 ms in that
stage; one also spends 231 ms before runtime enqueue. The median does not
show that enqueue tail: its burst p95 is 231 ms, including more than
tokenization alone. The first-token-to-SSE stage never exceeds 0.26 ms in a
burst. All stage differences use the receipt's server clock, not a join with
client timestamps.

The large historical miss count did not recur: the capture has two burst
TTFT misses, versus four and 26 in the uninstrumented pairs. The receipt
localizes the largest interval in this run, not the cause of the historical
variation or the effect of enabling instrumentation. This five-mark receipt
does not split the interval at first prefill submit, measure kernel time, or
attest physical batch width.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T043608Z-server-timing/`
contains the frozen input hash, native exports, revalidation, stage analysis
and clean server retirement. This run used the five-mark receipt; revalidate
it with `f45b857` rather than inferring a submit mark.

#### First prefill submit in the mixed-c4 tail (2026-11-30)

One fresh Ribn server at `a075cca` replayed the same frozen E4B BF16 trace
with the six-mark receipt. All 128 terminals and receipts revalidate, and
text, usage and finish match both uninstrumented Ribn runs. Client lifetimes
peak at four; burst launches span at most 7.75 ms, with no other group's
request still live at burst start. The frozen runs were not rerun or changed.

| Cohort | Admission to first submit (ms) | First submit to first token (ms) |
| --- | ---: | ---: |
| All burst requests (64) | 0.004 / 0.011 / 236.90 | 209.32 / 335.78 / 455.48 |
| Longest admission-to-token quarter of bursts (16) | 0.007 / 236.90 / 236.90 | 265.15 / 455.48 / 455.48 |
| All spaced requests (64) | 0.003 / 0.007 / 0.039 | 104.96 / 273.59 / 295.04 |

Each cell is median / nearest-rank p95 / max. The 16 long bursts took
239–455 ms from admission to first token. In 14, first submit followed
admission by no more than 15 µs; the other two waited 230 and 237 ms before
submit, longer than their respective 113 and 159 ms after it. These were
the only pre-submit waits above 1 ms in the 64 burst requests. The long
interval usually lies after the first submit, but the pre-submit tail is
real and the median alone hides it.

The executor submit mark is a runtime boundary, not a device launch. The
later interval includes executor polling, work on shared batches, gaps
between prefill chunks, and token commit. This diagnostic does not assign
the delay to a kernel, explain the historical miss count, or change the
ranking evidence. To narrow the later interval, distinguish time with the
request in a submitted batch from time between its batches before choosing
a tuning target.

Local evidence: `benchmarks/results/qualification/gemma4-metal-frozen-endpoint-qa/20261130T051517Z-prefill-submit/`
contains the pinned client dependencies, source and artifact digests,
raw export, exact revalidation, per-request split and clean server retirement.
