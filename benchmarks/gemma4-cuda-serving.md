# Gemma 4 E4B BF16: single-GPU serving

## Avoiding prompt work and overlapping projections (2026-12-29)

At `3b92cde4` on the same RTX 4090, compare the cost of independent
projection calls with the effect of avoiding prompt rows entirely.
Neither experiment qualified a change to default execution.

### Gate and up concurrency

Use all 468 and 517 measured mixed widths from the [48/s](#mixed-projection-attribution-2026-12-29)
and [72/s](#wide-mixed-replay-and-batch-sensitivity-2026-12-29) replays.
Run the two 2,560 → 10,240 projections on a shared BF16 input with
FP32 accumulation and output. Compare:

- Two consecutive default `cublasGemmEx` calls.
- The same calls on separate nonblocking streams with private handles
  and 32 MiB workspaces. Record readiness on the first stream, wait on
  the second and join back before reusing any buffer.
- One pointer-array `cublasGemmBatchedEx` call with two weight matrices
  and separate outputs. Prepare the pointers outside the timer.

Rotate eight synthetic banks. Check every output bit for both
projections on all eight banks at each of 471 distinct widths.
Time 24 pairs per variant with CUDA events including the join, repeat
in reverse order and rotate the starting variant across the shuffled
985 observations. Weight by actual frequency. Mean µs per pair:

| Mixed plans | Serial | Fork/join | Batched |
| --- | ---: | ---: | ---: |
| 48/s, all | 214.34 | 205.98 | 267.11 |
| 48/s, 9–16 existing streams | 216.65 | 208.37 | 268.57 |
| 72/s, all | 327.87 | 317.34 | 380.55 |
| 72/s, 17+ existing streams | 335.70 | 325.14 | 386.06 |

Batched output differed at 392 widths. Fork/join matched throughout
but saved only 8–11 µs per pair. Multiplying by 24 owners projects
0.094 and 0.131 seconds across all mixed calls, under 1% of the
respective 9.70 and 14.14 runner seconds. This is not an end-to-end
measurement. Stop before adding stream lifetimes or failure recovery
to the backend. No full-model variant was built.

### KV budget at 72 offers per second

Repeat the [sustained workload](#sustained-interference-after-projection-staging-2026-12-29)
with 128 clients, c32 and context 1,024. In a disposable build change
only the Gemma KV arena from 28,672 to 49,152 64 KiB pages. This
matches the nominal 3 GiB vLLM cache allocation, not necessarily its
usable capacity. Keep admission and the block size unchanged. Use fresh
servers in table order. All 3,072 measured offers completed in every
run, with all 1,536 short requests passing.

| KV GiB | Evaluated prompt tokens | Reused | Passes | Good/s | p95 first / mean ITL ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.75 A | 592,862 | 149,504 | 3025 | 70.18 | 68.6 / 31.1 |
| 3 A | 526,190 | 216,176 | 3035 | 70.43 | 60.1 / 27.3 |
| 3 B | 526,894 | 215,472 | 3036 | 70.45 | 60.0 / 27.2 |
| 1.75 B | 592,638 | 149,728 | 3024 | 70.18 | 69.2 / 31.0 |

Subtract already-emitting rows from total input rows in the complete
call traces after smoke and warmup. Check those continuation counts
against completion usage minus one decision per request. Subtract
evaluated prompt rows from 742,366 logical prompt tokens to obtain
reuse. This calculation assumes one-token continuation and complete
delivery; occupancy alone cannot recover it.

The extra 1.25 GiB cut evaluated prompt rows by 11.1–11.2%. On equal
text/count pairs, ten and twelve long deadlines recovered with no
reverse flips. Median spans fell 108 and 107 ms on 58 matched 33–64
token outputs per pair. **The quality gate failed**: five and three
individual losses in A and B, two and six when crossed. Each budget
also lost one score on its own repeat. These runs do not distinguish
reusing differently rounded KV from changing subsequent batch shapes.
Do not increase the default allocation.

In a separate run at the default budget, sample the new [engine
counters](../docs/serving.md) before and after each drained phase.
The measured deltas matched the independent trace and usage totals:
592,318 evaluated prompt tokens, 150,048 reused and 27,906 decode
inputs over 1,580 runner calls. All 3,072 requests completed. This
checks the accounting, not a latency improvement.

### Repeatable first-output losses

Intersect the four cross-budget loss sets. Two SQuAD IDs lost score in
**every** comparison. Both changed at the first nonempty SSE text, so
later decode history cannot explain the initial divergence. The ordered
prompts matched across all four runs. Tokenize warmup and measured prompts
with the checkpoint tokenizer, then compare each target with every earlier
prompt in offer order. Indices below are zero-based within measured traffic.

| SQuAD ID | Index | Prompt tokens | Longest earlier match | First text, 1.75 → 3 GiB |
| --- | ---: | ---: | ---: | --- |
| `56f88690a6d7ea1400e17723` | 632 | 185 | 28 | `Luther` → `"` |
| `56f895339e9bad19000a017a` | 1769 | 397 | 382 | `reason` → `For` |

All 3,200 QA prompts share the first 16-token block. The first loss
therefore cannot require reuse of additional context blocks: no second
complete block matched any prior QA prompt. For the second loss, offers
307 and 1027 matched 382 and 381 tokens, respectively, enough for 23
complete blocks.

These are possible matches, not observed cache hits. The archived sequence
traces ended before either request; aggregate calls cannot identify their
peers. The four runs needed 32,111–32,152 sequence entries each including
smoke and warmup.

### Prefix construction versus suffix width (2026-12-31)

Recapture at `37d0d511` with the [extended step trace](README.md#mixed-planned-arrival-scoring).
Join SSE IDs to the first step for each request. **Both targets started at
position 16 in all three runs**, including the question eligible for 368
reused tokens. Each suffix fit in one call. The larger cache changed the
work scheduled alongside these requests, not their reuse depth.

| Offer | 1.75 GiB A, B: input rows / emitters | 3 GiB: rows / emitters | First text at 1.75 → 3 GiB | CPU first token |
| --- | --- | --- | --- | --- |
| 632 | 557/18, 496/19 | 184/16 | `Luther` → `"` | `"` |
| 1769 | 807/24, 808/25 | 542/22 | `reason` → `For` | `reason` |

Use these captures for shapes only. A concurrent CPU reference attempt
ran out of memory during control A. Repeat control B without it. Run the
CPU reference separately on each full prompt, parallelizing independent
linear rows without changing dot-product order.

On the RTX 4090, run the first 179-token warmup prompt alone, then reuse
only its first 16 tokens. Keep those KV pages fixed across suffix trials.
Replace peers with disjoint sequences of token ID 2, preserving total
input rows, emitter count, target start row and emitter index. The target
was last except at 496/19, where it started at row 17 and emitted at
index 17 (zero-based). All six shapes reproduced the live first tokens.
Repeated shapes gave bit-identical target logits. These are synthetic
peer controls, not a reconstruction of live KV bytes.

**Suffix width alone was sufficient.** Put the target first as the sole
emitter. Append a non-emitting peer to reach each width. All six winners
held. At the four original A and 3 GiB widths, moving the non-emitting
peer before the target preserved all 262,144 logits exactly. With the
same prefix, sweep multiples of 32 from the first fitting width to 1,024.
Only 3/27 widths for offer 632 and 8/21 for 1769 had raw KL(CPU ‖ CUDA)
below 0.001. These are correlated shapes of two questions, not QA rates.

**Prefix construction also mattered.** Keep the A and 3 GiB suffix plans
fixed but build the same 16 tokens alone instead of in the warmup prompt.
Offer 632 now chose `"` at 557/18 and `Luther` at 184/16, reversing both
winners. Offer 1769 chose `reason` at both widths. Rebuilding the prefix
in the 179-row warmup restored the original logits exactly.

For the clean B and 3 GiB synthetic shapes, respectively, raw first-step
KL was 0.04201 and 0.00116 on 632, 0.00180 and 0.01800 on 1769. The CPU
agreed with the lower-scoring first token on 632. Do not equate paired
QA losses with numerical regressions or use greedy agreement alone to
qualify a new execution path.

## Wide mixed replay and batch sensitivity (2026-12-29)

At `b30c5011`, freeze a second [chronological replay](#mixed-projection-attribution-2026-12-29)
on the same RTX 4090. Keep the original 48/s control. Use c32, 128
clients, the same smoke and 128 mixed warmup offers, then the first
512 pairs of the 72/s schedule. All 1,024 measured offers completed.
This shorter instrumented capture is not the full sustained run.

The first 152 calls emitted 1,153 decisions before measurement. Replay
all 712 plans from cold KV, preserving prompt slices, physical pages,
positions and emission flags. Use each sampled decision for that
request's next input. Check the ordered decision digest at each step
and hash all 11,123 full FP32 logit rows outside the runner timer. Two
ordinary passes and both event-timed passes agreed exactly.

| Measured calls | Count | Runner seconds, pass A / B |
| --- | ---: | ---: |
| Mixed | 517 | 14.139 / 14.161 |
| Mixed with ≥17 already emitting | 294 | 8.124 / 8.143 |

The wider subset had 17–26 existing streams, 18–28 emitters and
32–952 total input rows per call (median 431). Existing streams
contributed 5,592 of 121,412 input rows. Keep this subset separate
from the [48/s target](#mixed-projection-attribution-2026-12-29);
it exercises a different projection path even for emitter-only work.

### Wide call attribution

In a separate direct pass, tag both staged and ordinary cuBLAS launches
by row count and input/output width before aggregating CUDA event pairs.
All projections in the target subset used cuBLAS. Distinguish owner
work by total rows and sharing work by emitter count; those counts
were distinct on every target call. Include staging inside a launch
in that interval, but count separately queued producers separately.

| Group | Mean event ms per wide call |
| --- | ---: |
| All-row FFN gate + up / down | 7.924 / 3.838 |
| Other all-row projections | 3.668 |
| Emitter FFN gate + up / down | 2.413 / 1.151 |
| Vocabulary / other emitter projections | 1.539 / 1.015 |
| Paged attention + reduction | 3.808 |
| All events | 28.542 |

Projections took 21.548 ms (75.5%). The all-row FFN alone accounted
for 41.2% of event time. Mean wall time rose from 27.63–27.70 ms to
29.93 ms under instrumentation. These intervals include dispatch
effects and do not predict attainable speedup.

### Same history, different peers

Before executing each of the 294 wide calls, run alternate plans
against its existing KV. Check that no other sequence references any
block written by the call. Each alternative overwrites the same new
positions, never earlier history. Execute the original plan last and
feed back only its decisions. Both probe passes reproduced the original
full-row digest. Compare raw FP32 bits by request, not by row ordinal.

| Intervention | Different / compared rows | Greedy changes |
| --- | ---: | ---: |
| Reverse the whole plan | 17 / 6,190 | 0 |
| Remove incoming prompt work, retain all ongoing streams | 5,590 / 5,592 | 0 |
| First 14 vs first 15 ongoing streams | 28 / 4,116 | 0 |
| First 16 vs first 17 | 4,704 / 4,704 | 0 |
| First 17 vs first 18, where available | 1,931 / 3,706 | 0 |

For each adjacent pair compare its common leading rows. These are
different populations, not a controlled comparison across pairs. At 14/15,
all 28 differences came from two calls where the longest context
changed the attention split count from three to four. At 16/17 and
17/18 the split count stayed at three. The former crosses the FP32
activation GEMV to BF16 cuBLAS boundary, but even the latter changed
rows in all 218 eligible calls. Fixing one dispatch threshold would
not establish batch invariance. No CPU or QA verdict follows from
bitwise differences alone.

### Carrying changes through KV

Split each of the 517 measured mixed plans into two calls: existing
streams first, then incoming prompt slices. Leave the other calls
unchanged. Replay from the smoke request, forcing the original inputs
even after disagreement. Keep physical pages and prefix reuse, but let
the split execution write its own KV. Repeating the original schedule
afterward reproduced the full digest.

**Five of 1,024 requests changed a decision** over 9,970 measured
decisions. Three changed at first emission, one on a wide continuation
and one on a narrower mixed continuation. A change observed on a wide
call need not have originated there: earlier narrow calls and reused
prefix pages can affect later decisions. The two calls together cost
21.54 runner seconds versus 14.15 for the original mixed calls in the
restore pass. This fixed-order diagnostic excludes hashing and logit
downloads but the restore pass did extra readback between calls. It
does not measure live scheduling or goodput.

To separate current work from earlier writes, repeat the split just
before **each** original mixed call, leaving original KV for the next
call. Verify the original decision and full-row digests again. Then
repeat the history-carrying intervention in that process. Four of the
five changes occurred at the same request and step in both tests:
three first emissions and the narrower continuation. The wide
continuation changed **only with split history**. No extra decisions
changed in the current-call test.

Keep joint execution. For any change to physical batching, test both
current-call and history-carrying variants. A single-step check would
miss one changed decision here. Neither teacher forcing nor a fixed
schedule measures free-running QA, establishes which winner is more
accurate, or explains a specific loss in the sustained comparison.

## Sustained interference after projection staging (2026-12-29)

At `53f86e11` repeat the [fixed cohort](#fixed-cohort-mixed-load-2026-12-29)
on the same RTX 4090 with c32, identical warmup, smoke and model settings.
Use the [sustained audit](README.md#fixed-cohort-sustained-qa). One fresh
Ribn server per rate. At 48 and 64/s use 64 clients and re-audit the
historical Ribn and vLLM ledgers. At 72 and 80/s use 128 clients and
fresh vLLM 0.34.0 controls in reverse rate order. The measurements
below are Ribn : vLLM, per 3,072 offers. Losses count any lower EM or
F1 on a completed pair. Rates reuse questions.

| Offers/s | Passes | Good/s | p95 first content ms | p95 mean ITL ms | QA losses / gains |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 3053 : 3058 | 47.47 : 47.56 | 43 : 69 | 20.9 : 19.5 | 13 / 24 |
| 64 | 3033 : 3030 | 62.66 : 62.63 | 59 : 107 | 26.8 : 31.0 | 13 / 22 |
| 72 | 3024 : 2894 | 70.18 : 67.04 | 68 : 216 | 30.7 : 39.9 | 12 / 13 |
| 80 | 3001 : 203 | 77.14 : 5.05 | 117 : 1462 | 36.9 : 41.1 | 8 / 21 |

**72/s was the highest tested rate with full delivery on both sides.**
Ribn passed all 1,536 short offers and 1,488 long ones, vLLM 1,459
and 1,435. Among 3,028 matched text/count pairs, 109 missed last
content only on vLLM and none only on Ribn. The 12 individual losses
rule out a quality-qualified win.

At 80/s Ribn completed all offers, missing last content on one short
and 70 long answers. vLLM's client hit 128 in flight and refused 148
offers; 2,681 of the 2,924 completed missed first content. The table
counts refusals against goodput but latency and QA exclude them.
**This is not equal delivered load.** Ribn peaked at 34/43 in flight at
72/80 versus 50/128 for vLLM. Attempted p95 dispatch lag stayed below
0.5 ms in all four fresh high-rate runs. Neither a single run per point
nor the client ceiling establishes server capacity.

Compared with the earlier Ribn runs, passes rose 3047 → 3053 and
3021 → 3033 at 48 and 64/s. On the 3,065 and 3,062 pairs with the same
text and completion count, **six and eleven** last-content misses
became passes with no reverse flips. Median streaming span fell 113 and
153 ms for matched 33–64-token responses. But seven and ten texts
changed overall, including **one and two individual QA losses**. The
strict comparison fails despite three and four gains. This is a
historical comparison of two changes together, not evidence that either
kernel caused the losses. The burst results did not establish sustained
quality or batch invariance.

### Removing short traffic

Use [class isolation](README.md#isolating-class-interference) on fresh
servers. Keep the same 128 mixed warmup offers, then keep every long
prompt at its original planned time and output cap. Compare normal
mixed traffic, all short prompts capped at one token, then long only.
These columns describe the intervention, not execution order. Run the
mixed arm at 48 then 64/s; long only and one-token arms each at 64 then
48/s. All intended offers completed. Both controls retained the same
1,536 long questions. The isolated long rate is half the parent rate.

| Parent offers/s | Long last-content misses: mixed → one-token peers → long only | Long p95 mean ITL ms | Long p95 span ms |
| ---: | --- | --- | --- |
| 48 | 19 → 16 → 10 | 20.5 → 19.1 → 16.4 | 549 → 515 → 442 |
| 64 | 39 → 33 → 15 | 26.3 → 25.2 → 18.9 | 684 → 652 → 496 |

At 48/s, 1,528 long responses matched in text and token count across
all three arms; at 64/s, 1,526 matched. **Every miss was in these
matched sets.** No deadline flipped the other way. The same 58 matched
responses with 33–64 completion tokens within each rate had median
spans of 842 → 800 → 690 ms and 1,072 → 994 → 780 ms respectively.
All ten remaining isolated 48/s misses generated 64 tokens; at 64/s
11 of 15 did. Quality was not invariant outside the matched sets:
relative to mixed traffic the one-token arm lost 4/1 long scores at
48/64 and isolation lost 2/3.

Removing short continuations recovered 3/6 deadlines, removing the
remaining short prompts and first decisions another 6/18. The larger
effect accompanied prompt traffic, but it includes changes in cache
reuse, admission and the shapes of subsequent batches. It does not
measure a standalone prefill kernel or imply that a lower prefill cap
will help. Even without short requests, long prefills still competed
with ongoing streams.

### Execution mix at higher rates

Remove smoke and warmup by emission count as in the [runner profile](#runner-profile-at-48s).
All four call traces were complete; the per-sequence traces truncated.
At 48/s mixed calls used 59.59 of 64.25 runner seconds. At 64/s they
used 47.93 of 48.34 seconds, including 36.45 seconds with 9–16 existing
streams. At 72/s **970 mixed calls with 17+ existing streams** consumed
26.86 of 43.02 seconds. At 80/s 1,109 such calls took 36.20 of 38.83
seconds, median 489 input rows. Target that wider region separately:
the [earlier exact replay](#mixed-projection-attribution-2026-12-29)
did not test it as the dominant load.

## Shared projection staging (2026-12-29)

At `ea04bd68`, test eliminating repeated FP32 stores, reads and casts
before BF16 projections. Keep every matrix dimension, projection count,
weight and cuBLAS accumulation policy fixed. Unlike [joint gate and
up](#joint-gate-and-up-projection-2026-12-13), each consumer gets its
own GEMM. The producer writes one round-to-nearest-even BF16 tile for
the whole group:

- Input normalization → Q and any K/V projections.
- Attention residual and next normalization → FFN gate and up.
- Split GeGLU → down projection or per-layer projection.
- FFN residual → per-layer gate. Both residual updates still publish
  the full FP32 stream.

The producer and all consumers are encoded together, not inferred
from pointer equality. Reuse the existing 16 MiB staging buffer on
one stream. Keep the original path through 16 rows, for FP8 policy,
unsupported layouts and multi-tile inputs (e.g. over 819 rows at
width 10,240). Decline before enqueue if the group cannot run. A
vendor rejection after staging fails the step: the FP32 activation
needed by the ordinary fallback was never produced.

On the [same 657 calls](#mixed-projection-attribution-2026-12-29),
all 6,138 FP32 rows and sampled decisions matched. Fresh processes,
control A, candidate A, candidate B, control B; uninstrumented sums:

| Calls | Control A / B (s) | Candidate A / B (s) | Saving |
| --- | ---: | ---: | ---: |
| 468 mixed | 10.012 / 10.003 | 9.699 / 9.703 | 3.06% |
| 282 with 9–15 existing streams | 6.177 / 6.171 | 5.986 / 5.989 | 3.02% |
| 186 with 1–8 existing streams | 3.836 / 3.832 | 3.713 / 3.715 | 3.13% |

The target result barely clears the 3% screen. An earlier disposable
probe also staged attention outputs; mixed totals were 9.689 / 9.679 s
versus 9.695 / 9.690 s without it. Leave attention unchanged.

### Live grouped projections

Use the [same live ABBA gate](#live-residual-merge-gate) with 64
clients and 32 server slots. Each cell compares the two controls to
the two candidates. ITL is p95 request-mean inter-token latency.

| Offers/s | Passes / 128 on every run | Good/s | ITL (ms) |
| ---: | ---: | --- | --- |
| 16 | 128 | 15.64,15.62 → 15.63,15.63 | 14.34,14.39 → 14.25,14.23 |
| 32 | 127 | 30.32,30.37 → 30.44,30.48 | 17.71,17.67 → 17.18,17.16 |
| 48 | 127 | 36.61,36.52 → 36.67,36.68 | 23.64,23.69 → 22.03,21.95 |
| 64 | 126 | 57.26,57.30 → 57.22,57.20 | 27.95,27.79 → 26.01,26.03 |

All 544 offers per run completed, including warmup. Every short offer
passed. All misses were long last-content deadlines. No EM or F1
differences in either paired or crossed comparisons. One text differed
between builds at 32/s; another varied between controls at 64/s.
At 48/s all texts and token counts agreed. There, p95 streaming span
fell from 634–637 to 597–600 ms and p95 first content from 57–58 to
50–51 ms. At 64/s p95 span fell from 491 to 468 ms but both paired
goodput estimates decreased slightly. Keep grouped staging for lower
streaming latency, not as evidence of higher capacity.

The full-model CPU greedy and KL < 0.001 check, graph and direct cold
checks, nine synthetic tests and the [same 24-disconnect recovery
gate](#live-residual-merge-gate) passed. Check consecutive groups and
pre-enqueue declines separately:

```sh
cargo test --release -p ribn-cuda --features cuda --lib projection_groups -- --ignored
```

### Per-shape vendor screen

Before changing staging, test `cublasLtMatmul` at the 244 distinct
mixed row counts (22–808), both directions of the 2,560 ↔ 10,240 FFN.
Use BF16 inputs, FP32 accumulation and output, transposed weights,
32 MiB workspace and a nonblocking stream. Of up to 16 requested
heuristics per shape, eight returned. Compare all FP32 output bits
against `cublasGemmEx` default for two synthetic input/weight pairs.
Only 602 of 3,904 results matched both. These inputs use shifted
sequences of the same deterministic generator; they are a filter,
not independent accuracy tests.

Time eight calls per eligible algorithm with CUDA events, rotating
four weight/input banks. Keep default unless faster. Remeasure in
default, selected, selected, default order, 16 calls each. Weight by
actual width frequencies and 48 gate/up plus 24 down calls per step.
The estimated projection total changed from 3.4735 to 3.4717 seconds
(0.05%). This excludes casts and is not a runner measurement. No
algorithm table, startup tuning or runtime search warranted.

## Residual merge across mixed batches (2026-12-29)

Against `532896a4`, keep the projection shapes, FP32 activation storage,
KV layout and dispatch thresholds unchanged. Instead of materializing
each normalized branch and reading it back for addition, compute
`(skip * skip_scale + RMS(x * x_scale)) * scale` in one CUDA block per
row. Read matching column windows directly for packed per-layer inputs.
For the attention residual, also normalize the sum for the FFN before
discarding the block's values. Fold the checkpoint scalar into the last
residual store, after the per-layer branch when present.

This removes nine launches per complete E4B layer: three for packed
inputs, two before FFN, one after FFN, one after the per-layer projection
and two for scaling. The sum-of-squares tree and intermediate FP32
rounding match separate launches. Unlike the [earlier chain](#residual-stream-traffic-2026-12-19),
the caller specifies both results and their lifetimes. No lookback over
pending launches or assumption that identical addresses imply reuse.
The CUDA path covers aligned widths 256 and 2,560 with BF16 or FP32
gains. A compact destination cannot overwrite a wider input: different
blocks could otherwise race. Other shapes retain the portable sequence.

Replay the [same histories](#mixed-projection-attribution-2026-12-29)
in fresh control A, candidate A, candidate B, control B processes.
Sum uninstrumented runner seconds through greedy readback:

| Calls | Control A / B | Candidate A / B | Saving |
| --- | ---: | ---: | ---: |
| All 468 mixed | 10.413 / 10.406 | 10.008 / 10.005 | 3.87% |
| 282 with 9–15 existing streams | 6.418 / 6.414 | 6.174 / 6.172 | 3.79% |
| 186 with 1–8 existing streams | 3.995 / 3.991 | 3.834 / 3.833 | 4.00% |

All 6,138 full FP32 rows and decisions matched. Check the fused path
against separate CUDA operations, including offset windows, both allowed
in-place updates, nonunit scales and rejection of unsafe overlap:

```sh
cargo test --release -p ribn-cuda --features cuda --lib rms_merge_matches -- --ignored
```

The operation test passed with and without graphs, as did the real
checkpoint cold checks. All nine synthetic CUDA tests and the separate
full-model CPU greedy and KL < 0.001 check passed.

### Live residual merge gate

Use the [mixed sweep and smoke request](#live-mixed-qa-64-clients) with
32 server slots and 64 clients in the same ABBA order. Each server sees
32 warmup offers followed by four disjoint 128-offer phases. Values
below are control A,B → candidate A,B. ITL is the p95 of request means.

| Offers/s | Passes / 128 on every run | Good/s | ITL (ms) |
| ---: | ---: | --- | --- |
| 16 | 128 | 15.62,15.62 → 15.64,15.64 | 15.28,15.36 → 14.40,14.35 |
| 32 | 127 | 29.97,29.94 → 30.28,30.34 | 19.34,19.55 → 18.34,17.69 |
| 48 | 127 | 36.15,36.18 → 36.59,36.61 | 26.19,26.29 → 23.73,23.24 |
| 64 | 126 | 57.05,57.03 → 57.26,57.22 | 30.78,30.33 → 27.74,28.00 |

All offers completed. Compare each candidate to **both** controls:
no individual EM or F1 differences at any rate, including warmup. At
64/s one text varied between candidate runs; the controls agreed with
one candidate. Fixed-plan equivalence does not establish deterministic
answers under arrivals. All short requests passed. All misses were long
last-content deadlines. At 48/s p95 streaming span fell from 694–695 to
634–638 ms. Among same-text, same-count responses with 9–16 completion
tokens, median paired span fell by 22.4 and 26.1 ms.

After candidate B's sweep, disconnect eight of 16 concurrent requests
at first content in each of three rounds. All peers and a follow-up
request completed. Cancellation deltas reached 8, 16 and 24. Admission,
waiting, active and pending-free gauges returned to zero each round;
free plus prefix-cache pages accounted for all 28,672 pages.

Keep the eligible path for lower streaming latency. No extra requests
met deadlines in these bursts. This is neither a sustained-capacity
comparison nor a resolution of the external QA losses.

## Mixed projection attribution (2026-12-29)

At `53aa7418` use the [fixed-cohort setup](#fixed-cohort-mixed-load-2026-12-29)
on the RTX 4090 with the same smoke and 128 warmup offers but only the
first 256 measured pairs at 48/s. This is a **diagnostic capture**, not
another capacity result. Save each ordered plan's initial input slices,
absolute positions, actual page mappings, emission flags and a digest of
the sampled decisions. For continuation rows feed the preceding replay
decision back, checking the digest at every step. Start from cold KV
including smoke and warmup. Their 1,153 decisions occupy the first 137
calls. Compare a separate digest over the full emitting FP32 rows across
all 657 calls (6,138 rows). Exclude logit downloads and hashing from
runner wall time.

Of 468 measured mixed calls, 282 had 9–16 already emitting streams
(observed 9–15) alongside new inputs. They processed 63,993 input rows,
of which 2,962 were advances of existing streams. Total width ranged
from 25 to 758, median 181.5. Only 10–16 rows emitted per call. The
KV owners processed all rows; the sharing layers and vocabulary used
only emitters. These are costs of **joint** execution, not independent
prefill and decode timings.

In a separate direct-dispatch pass bracket each queued operation with
CUDA events and group the linears by backend and shape. Include staging
and any fallback in the originating interval. Mean ms per target call:

| Group | Event ms |
| --- | ---: |
| Owner FFN gate + up / down | 5.317 / 2.695 |
| Other owner and packed input projections | 3.018 |
| Sharing FFN gate + up / remaining sharing projections | 2.549 / 2.359 |
| Vocabulary projection | 1.668 |
| Paged attention + split reduction | 2.757 |
| RMS norm / residual / narrow copy | 1.677 / 0.660 / 0.607 |
| All events | 24.265 |

Projections accounted for 17.606 ms (73%); 11.030 ms covered all-row
work and 6.576 ms covered only emitters. Mean wall time rose from 22.79
to 25.98 ms with instrumentation. Absolute event durations are not
uninstrumented cost or achievable savings.

For attribution only, label `linear_cublas` by input/output width
(2,560 → 10,240 for gate/up, reverse for down), and GEMV by output
width (10,240 for gate/up and 262,144 for vocabulary). Sum all other
linears in their respective groups. These labels rely on the observed
dispatch shapes; they are not general layer classifiers. Use
`RIBN_STEP_TIMING=1` for aggregate launch totals, not the shape split.
Timing bypasses graphs. The pool now retains one pair of events per
launch through synchronization and readback, growing to the largest
drain seen instead of wrapping after 2,048 launches. A CUDA regression
test exercises 2,049 launches followed by a shorter drain:

```sh
cargo test --release -p ribn-cuda --features cuda --lib timing_events_are_unique -- --ignored
```

After the timing fix and removal of eager error-message formatting from
successful direct launches, replay matched the same decisions and rows
with and without events. The uninstrumented target calls took 6.425 s:
no measurable wall-time gain over the group A controls below.

### Arithmetic-preserving screens

Fresh processes, table order then reverse **within each group**. Sum
uninstrumented target-call seconds. All decision and full-row digests
matched. No candidate saved 3% on either the target subset or all mixed
calls. Keep production kernels; no live QA, recovery or independent CPU
qualification for these variants.

| Group | Variant | Forward / reverse seconds |
| --- | --- | ---: |
| A | Production | 6.426 / 6.426 |
| A | Warp-final paired softmax | 6.441 / 6.441 |
| B | Variable block, one warp | 6.696 / 6.684 |
| B | Four warps | 6.680 / 6.685 |
| B | Eight warps | 6.675 / 6.680 |
| C | Production | 6.415 / 6.423 |
| C | Exact active-row specialization | 6.637 / 6.634 |

A: let warp zero fold the 128 scores in the same 64, 32, 16, 8, 4, 2, 1
tree for max and sum, then broadcast through separate shared scalars.
B: give each warp one output column in batched GEMV through 16 rows.
Use compact grids and warp-local fallback reductions. Multiple warps
barely improved on the modified one-warp kernel, itself slower than
production in the other groups. C: compile one specialization per
active width 2–16, preserving the original power-of-two reduction
bucket and zero padding. This did not improve on runtime row guards.

## Fixed-cohort mixed load (2026-12-29)

At `958c74c9` on one RTX 4090 use the [sustained QA protocol](README.md#fixed-cohort-sustained-qa)
and the [c32 servers](#reproduce-the-c32-screen), 64 client slots without
a queue, fresh processes and the same eight-token Paris smoke request.
Build Ribn in release mode with `cuda,step-trace`. Run Ribn then vLLM
0.34.0 at 48/s, reverse at 64/s and Ribn first at 80/s. Drain the 128
warmup offers separately. Each rate uses the **same** 3,072 question IDs
(1,536 per class), 3,070 distinct prompts and 1,215 context strings,
109 also present in warmup. Leave prefix reuse enabled. The short and
long prompts average 156 and 327 tokens. This changes both cohort and
prefix locality from the [earlier bursts](#live-mixed-qa-64-clients).

| Offers/s | Passes Ribn : vLLM | Good/s | p95 first content ms | p95 mean ITL ms | QA losses / gains |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 3047 : 3058 | 47.36 : 47.56 | 55 : 69 | 23.9 : 19.5 | 12 / 21 |
| 64 | 3021 : 3030 | 62.38 : 62.63 | 69 : 107 | 31.5 : 31.0 | 13 / 20 |
| 80 | 2041 : 950 | 51.95 : 24.15 | 475 : 542 | 40.9 : 41.2 | 12 / 18 (partial) |

At 48 and 64/s both engines completed every offer and passed every short
request. All misses were long last-content deadlines. Peak client concurrency
was 21 : 18 and 32 : 34. Ribn started earlier at p95 but took longer
to finish streaming. Neither rate passes the strict paired EM/F1 gate:
gains do not offset losses.

At 80/s **both clients saturated**. The client refused 9 Ribn and 203
vLLM offers; all other requests completed, with 2,863 shared completions.
Neither server returned an HTTP refusal. Short passes fell to 719 : 34
and long passes to 1,322 : 916. Ribn missed 823 first-content deadlines,
787 on short offers. In consecutive quarters of 768 planned offers,
median Ribn first content among completions was 118, 94, 379 and 386 ms,
versus 415, 481, 477 and 461 ms on vLLM. No completed stream on either
engine missed the mean ITL or visible-gap limit at any rate. This overload
result measures two bounded client/server systems, not equal delivered
load or an engine capacity win. Use a higher independently audited client
limit before drawing a saturation curve. One run per engine and rate.

### What costs deadlines at 48/s?

On the earlier 128-offer screen the same long request determined final
retirement for both Ribn runs and vLLM. All returned the same text in
64 tokens. From planned arrival, Ribn started 21.8 ms earlier on average
but spent 121.7 ms longer streaming. Terminal cleanup differed by less
than 1 ms. That request passed its deadline. A single slow drain can
move short-run goodput without changing the pass count.

On the longer run 3,019 pairs matched in text and completion-token count.
Within those pairs the median Ribn minus vLLM first-to-last content span
grew with output length: +10, +41, +86 and +204 ms at 1–8, 9–16, 17–32
and 33–64 tokens. Both missed the same 14 long deadlines; Ribn alone
missed another 11. All 11 had matching text and counts. Eight started
earlier on Ribn. Holding first content fixed, the 11 needed a median
11.4% shorter stream (maximum 17.7%) to meet 1 s. This is a per-request
budget, not a predicted system speedup. The comparison controls output
length, not the batches seen during each stream.

The earlier 32/s short-answer loss (F1 0 vs 0.857) is one of the [seven
historical cases](#cpu-decisions-on-the-seven-shared-losses-2026-12-12).
At the first differing decision the historical CPU margin favored Ribn
by 0.097. That does not make the answer correct or establish the current
server's token history. Keep numerical parity and scored quality separate.

### Runner profile at 48/s

Repeat Ribn separately with the [per-call trace](README.md#fixed-cohort-sustained-qa)
at `9cf0fef5`. The sequence trace truncated; the invocation trace did
not. Remove the smoke and warmup by counting their 8 + 1,145 emissions
forward, including all calls through the last warmup emission. Verify
129 distinct earlier requests, no overlap across the boundary in the
sequence prefix and 30,982 remaining emissions matching measured usage.
The boundary gap was 24 ms, the largest after smoke. Group by whether
each sequence had dispatched its first token at runner entry.

| Call type | Calls | Runner seconds | Median input rows | Median ms |
| --- | ---: | ---: | ---: | ---: |
| Both pending and already emitting | 2821 | 62.767 | 177 | 20.10 |
| Already emitting only | 91 | 1.501 | 8 | 17.26 |
| Pending only | 1 | 0.016 | 113 | 16.33 |

Mixed calls with 9–16 already emitting sequences alone took 43.733 s.
Single-sequence decode took 0.194 s. Prioritize the cost of advancing
existing streams **alongside prefill**, not isolated drain speed.
Summed inter-call time was 68 ms, including idle and trace work. These
are synchronous host intervals, not measured device utilization or an
estimate of instrumentation overhead.

This diagnostic passed 3,042 offers (47.27 good/s). Against the first
Ribn run, six answers changed, four lost quality and one gained. This
is not a reproduction of strict live quality or a controlled attribution
to tracing. Keep the expanded trace benchmark-only.

### Single-row projection control

Do not extend the batched reduction change to `linear_gemv` on this
evidence. In a disposable build, for aligned BF16 weights and FP32
inputs with K divisible by eight, load two activation `float4`s per
eight weights. Keep the four pairwise FP32 additions and replace only
the shared reduction with warp shuffle-down at 16, 8, 4, 2 and 1.
Retain the 32-thread launch and scalar fallback.

Use the CUDA cold-start fixture's prompt repeated 12 times and stream
the full E4B checkpoint. In four fresh processes (control, candidate,
candidate, control), execute one prefill and 160 greedy decode steps
without early EOS termination. Time each decode runner call through
sampling, excluding the subsequent logit readback and hashing. The
joint SHA-256 over winners and full FP32 rows matched across all four
runs including prefill. Mean decode ms/step in order: 12.770, 12.779,
12.789, 12.753. No speedup. No live or independent CPU qualification
of this candidate.

## Shared-head attention and warp reduce-scatter (2026-12-29)

At `75039bfc`, use the [fixed 48/s plans](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
on the RTX 4090. Run the following variants in order, then reverse.
Each run starts a fresh process. Sum wall time through greedy readback
on the 359 mixed steps, excluding full-logit downloads and hashing.

| Path | Forward / reverse seconds | Saving vs control |
| --- | ---: | ---: |
| Production | 9.868 / 9.878 | — |
| Full block, one head | 8.942 / 8.918 | 9.55% |
| Two heads | 8.831 / 8.812 | 10.65% |
| Four heads | 8.972 / 8.967 | 9.15% |
| Warp reduce-scatter only | 9.496 / 9.489 | 3.85% |
| Two heads + reduce-scatter | 8.454 / 8.436 | 14.46% |

For aligned BF16 paged attention of width 256 or 512, share each K/V
load across neighboring query heads of **one token** in the same KV
group when the query/KV ratio is even. Keep the original grid,
returning early on redundant blocks.
Use all 128 threads for V, two or four adjacent channels per thread,
and process only the valid chunk length. Keep the original FP32 dot
product order, softmax trees, split boundaries and position order.
The one-head control uses the same new loop structure; most of the
saving does not require sharing reads across heads.

For aligned BF16 GEMV with vectorizable FP32 activations and row buckets
through 16, exchange half the remaining accumulators at each warp split.
The two partners own disjoint output rows but still add the lower lane
to the upper lane in the same tree. Finish within each lane group.
Do not change the vendor projection crossover.

Every run matched all 5,089 measured decisions plus the prime, and the
SHA-256 of emitting FP32 rows per plan (5,090 rows in 418 plans). That
establishes agreement on identical histories, not batch invariance.
The combined path passed graph and direct cold starts and the separate
eight-step full E4B CPU greedy and KL < 0.001 gate. The first shared
window timed out during the CPU check; the isolated check took 121 s.
The synthetic ragged test uses 131- and 67-token prompts, then adds
one token from a third request: this leaves an empty global split for
the new peer and one padded row in the four-row projection bucket.

### Live mixed QA, 64 clients

Use the [mixed sweep](README.md#gemma-qa-mixed-sweep) and [same server
settings and smoke request](#mixed-qa-and-physical-execution-2026-12-29).
Set `--max-inflight 64` for capture and audit, **not** server concurrency:
keep c32. Run fresh processes in control A, combined A, combined B,
control B order. Reaudit combined A with `--baseline control-a --repeat
control-b combined-b`. The two runs per variant reuse the same questions.

| Offers/s | Passes / 128 control → combined (A,B) | Good/s control → combined (A,B) |
| ---: | ---: | ---: |
| 16 | 128,128 → 128,128 | 15.58,15.58 → 15.62,15.62 |
| 32 | 127,127 → 127,127 | 28.75,28.75 → 29.89,29.90 |
| 48 | 121,121 → 127,127 | 32.94,33.06 → 36.10,36.15 |
| 64 | 120,122 → 126,126 | 52.67,53.46 → 56.81,56.95 |

All four runs completed every offer with identical answer text, EM and
F1 across runs. No client refusals. Peak in flight reached 35 in the
control. At 48/s p95 first content fell from 79–80 to 63 ms, p95
request-mean ITL from 36.6 to 26.1–26.3 ms. At 64/s p95 first content
fell from 93–94 to 60–61 ms and p95 request-mean ITL from 43–44 to
30–31 ms. Both combined runs passed every short offer; long misses
were last-content deadlines. No visible-gap or mean-ITL failures.
Different rates use different questions. These finite bursts do not
establish sustained capacity or resolve historical batch-dependent drift.

Keep the combined path for these eligible CUDA layouts. The final rebuild
produced an identical CUDA module. All nine synthetic CUDA tests passed,
including ragged BF16 (also checked directly without graphs). In a fresh
c32 server, repeat the same 16 concurrent prompts three times, dropping
eight connections on first content per round. All 24 peers finished;
cancellations reached 8, 16 and 24. After each round admission, active,
waiting and pending-free gauges returned to zero, with 26,530 free plus
2,142 prefix-cache pages accounting for all 28,672 pages. A fresh request
then completed. This checks recovery, not a cancellation latency bound.

### External comparison, 64 clients

One fresh vLLM 0.34.0 sweep at the same client cap and c32 settings
completed all offers (peak 36 in flight). Compare with combined A;
combined B had the same pass counts and answers. Exclude warmup.

| Offers/s | Passes / 128 Ribn : vLLM | Good/s | p95 first content ms | p95 mean ITL ms | Paired QA |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 128 : 128 | 15.62 : 15.62 | 37.0 : 56.4 | 15.5 : 14.0 | pass |
| 32 | 127 : 127 | 29.89 : 30.50 | 41.6 : 55.2 | 19.7 : 17.2 | fail, one loss and one gain |
| 48 | 127 : 127 | 36.10 : 37.18 | 63.1 : 81.5 | 26.1 : 23.4 | pass |
| 64 | 126 : 122 | 56.81 : 54.00 | 61.2 : 140.0 | 30.3 : 40.8 | pass, two gains |

At 48/s each engine missed one long deadline. The goodput difference
comes from the time to retire the cohort. At 64/s vLLM missed two short
and four long last-content deadlines; Ribn missed two long. The 32/s
short-answer loss against vLLM also occurs in the unchanged controls.
It blocks an across-rate quality claim, not the internal no-regression
gate. Do not pool these results with the 32-client screen below.

## Mixed QA and physical execution (2026-12-29)

At `f1b98a43`, compare the [mixed QA sweep](README.md#gemma-qa-mixed-sweep)
against vLLM 0.34.0 on one RTX 4090. Use the [c32 server settings](#reproduce-the-c32-screen)
with the same pinned E4B BF16 snapshot, Python 3.12, one fresh server
at a time and a greedy eight-token Paris smoke request before each run.
Build Ribn with `cargo build --locked --release -p ribn-cli --features cuda,step-trace`.
Use 32 client slots, no client queue. Exclude warmup. Each rate uses
**different** questions; compare engines within a row, not rates across
rows. The denominator runs through final retirement. This is one paired
diagnostic, not sustained capacity or a statistical ranking.

| Offers/s | Passes / 128 Ribn : vLLM | Good/s | p95 first content ms | p95 mean ITL ms | Paired QA |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 128 : 128 | 15.56 : 15.63 | 44.6 : 53.0 | 18.1 : 13.8 | pass |
| 32 | 127 : 127 | 28.74 : 30.46 | 50.3 : 60.1 | 25.0 : 16.9 | fail, one loss |
| 48 | 121 : 127 | 33.07 : 37.21 | 81.9 : 90.8 | 36.7 : 24.7 | pass |
| 64 | 121 : 121 | 52.70 : 54.26 | 90.7 : 129.4 | 41.0 : 37.5 | incomplete, 121 pairs |

At 48/s both engines passed all 64 short offers. Ribn missed seven long
last-content deadlines and vLLM missed one. Neither missed a first-content,
mean-ITL or visible-gap limit. Isolating the same Ribn populations at
their original relative offsets gave 64/64 short and 63/64 long passes
(release build before a debug-only assertion). At 32/s one short QA loss
fails the gate despite a gain elsewhere. At 64/s the client refused three
Ribn and four vLLM offers. Do not infer server rejection or a quality win.

Two `540237c5` controls achieved 33.08 and 33.10 good/s at 48/s with
the same seven misses. Sharing per-group batch metadata, inlining kernel
arguments and recycling host launch storage before synchronization remove
allocations but show **no material endpoint speedup**. They do not change
the number of outstanding steps. Direct and graph-enabled cold-start
checks and synthetic CUDA parity passed.

The bounded Ribn trace truncated at 4,096 sequence entries. Drop the last
possibly partial step, group by step ID and count runner time once. For
adjacent steps sharing a request, subtract its earlier entry age and runner
duration from its later entry age. The 830 such gaps had median 8 µs and
p95 69 µs, including settlement and planning. In this prefix, 336 calls
contained both a first-token-pending request and a previously emitting
request (median 263 input rows, 25.65 ms through sampling). Decode-only
calls had median 14.40 ms. These are host intervals, not device idle
measurements. Prioritize the physical cost **inside** the runner over
overlapping the small observed inter-step gaps.

Do not default to `--prefill-cap-when-decoding 256`. At 48/s it reduced
p95 mean ITL to 29.5 ms but pushed p95 first content to 575.6 ms, with
59 first-content misses and seven client refusals. Only 58/128 passed
(14.03 good/s). At 64/s only 51 passed and the client refused 23.

## Clean-cache replay (2026-12-12)

The [original sweep](#planned-arrivals-2026-12-12) exposed 15 questions
where Ribn lost exact match or token F1 against vLLM. On those prompts,
**the old CUDA kernel could change the very first logits even with a cold
prefix cache and no concurrent requests**. For SQuAD question
`5726b879708984140094cf01` (215 input tokens), the first two runs swapped
the greedy winner. Raw logits for IDs 61943 and 48308 changed from
47.747 / 46.165 to 46.385 / 46.707.

Paged attention reduced the maximum and sum into the same shared array.
The last barrier in the max reduction made the result visible but did not
ensure every warp had read it before thread zero began the sum. CUDA and
Metal now use the not-yet-live attention weight array for the max. The sum
uses separate storage and its barriers finish before the weight writes.
This preserves reduction order without adding shared memory. The old and
new tiny CUDA parity probes both reported zero Compute Sanitizer racecheck
hazards; the evidence for the fix comes from the code and real-model A/B,
not a sanitizer finding. The original variability was observed on CUDA,
not established on Metal.

On the RTX 4090, run three serial passes per kernel in a fresh server per
variant. Use the original loss IDs in rate order, sorted within each rate.
In a diagnostic build, set each request's prefix namespace salt to its
unique request ID. Record the runner's token IDs, absolute starting offset,
sampled ID and raw FP32 logits for each emitting step. Verify full prefill
from position zero and matching input IDs. Compare each repeat with pass
one through the first changed token, never comparing unrelated histories.
The runner executable was identical; the loaded `sm_89` cubin differed.

| Kernel | Repeat | Different logit rows / comparable rows | Changed answers / 15 |
| --- | ---: | ---: | ---: |
| Original | 2 | 199 / 199 | 4 |
| Original | 3 | 238 / 238 | 2 |
| Separate scratch | 2 | 0 / 211 | 0 |
| Separate scratch | 3 | 0 / 211 | 0 |

All 422 repeat comparisons at `22e4dd8` matched bit for bit. Of the 15
selected prompts, four now returned the same text as the archived vLLM
answers; the other 11 still had an exact-match or token-F1 loss on all
three passes. This is not a fresh comparison of both engines at concurrency
one: the vLLM answers came from the earlier arrival sweep.

The [cold-start gate](../crates/ribn-cuda/tests/cold_start_parity.rs) also
reproduced the old defect with a synthetic 192-token input on real weights:
the short fixture passed, but the first logit of the longer prefill changed
from −5.27587 to −5.25341. This smaller regression does not depend on the
original QA answers. Stable repeats alone do not establish CPU parity or
agreement with another engine.

### Production recheck

The uninstrumented release server at `22e4dd8` reran the same schedules
against the archived vLLM ledger. Goodput was 15.94, 31.00, 42.50 and
52.88/s at 16, 32, 48 and 64 offers/s. At 64/s the client refused 11
arrivals. This is a correctness fix, not evidence of a speedup. The strict
quality check still failed: 3, 3, 6 and 3 losses on 480, 480, 480 and 466
paired responses. Eleven of the 15 losses also appeared before the fix.

After the sweep, three serial passes through the 15 original prompts with
normal prefix reuse changed two answers between passes one and two. Passes
two and three agreed. Cold-cache repeatability is not cache equivalence.

In a separate fresh process with the runner trace enabled and ordinary
prefix reuse, the first pass reused 16 tokens on 14 prompts. For question
`572915e43f37b31900478005`, the 159-token prompt started at offset 16 on
pass one and 144 on passes two and three. The remaining prefill shrank from
143 to 15 rows, crossing the cuBLAS/GEMV dispatch boundary. The first
generated ID changed from 34717 to 166759. All 238 raw logit rows matched
between the two warm passes, but three answers differed from fully cold
execution. The fixed-prefix control below separates those effects.

### Fixed-prefix projection control (2026-12-12)

**Changing the cuBLAS row count alone could flip the first token.** Neither
rounding the 15-row GEMV inputs to BF16 nor forcing those rows through
cuBLAS recovered the 143-row result. A single precision switch at 16 rows
would not make this prompt independent of batch shape.

To reproduce the diagnostic at `56a1805`, use direct CUDA launches, BF16 KV,
16-token blocks and one greedy output token. Prime the scheduler with SQuAD
`56f85e71a6d7ea1400e175c3`, then submit `572915e43f37b31900478005` twice.
Check the offsets (0, 16, 144) and the 159-token target length. Both target
logit rows matched the earlier serving trace bit for bit. Before completing
the final step, rerun it on the same pages. Compare all 126 prefix pages
(8,257,536 bytes) before and after each run; none changed. The original
15-row path also reproduced its logits exactly after the overrides.

| Projection for the 15 remaining tokens | Logit 34717 | Logit 166759 | Winner |
| --- | ---: | ---: | ---: |
| Default FP32-input GEMV | 49.265 | 49.512 | 166759 |
| Same GEMV, round inputs to BF16 first | 49.264 | 49.485 | 166759 |
| BF16 cuBLAS, 15 rows | 49.241 | 49.781 | 166759 |
| BF16 cuBLAS, 143 rows | 49.290 | 49.145 | 34717 |

For the last row, append a non-emitting 128-token sequence with disjoint
pages. The target occupies the first 15 rows. This recovered **all 262,144
logits** of the original offset-16 run, without recomputing the target's
cached prefix.

To separate projection shape from other batch effects, keep that same
143-row plan. At each of the 217 owner-stage projections, run the original
`cublasGemmEx`, then overwrite just the first `n` output rows by calling it
again with the same pointers, already cast inputs and leading dimensions.
Change only the GEMM `n` argument. At 15, 17, 64, 65 and 128 rows the winner
was 166759; at 31, 32 and 143 it was 34717. The 143-row repeat was bit-exact.
This shows sensitivity within cuBLAS, not which internal algorithm it used.
It does not explain every QA loss.

The FP32 CPU reference on the full 159-token prompt chose **166759**
(49.303 vs 49.420 in table order). Compare the raw first-step distributions
over the entire vocabulary using KL(CPU ‖ CUDA), accumulated in FP64.
Both production shapes exceeded the eight-step fixture's 0.001 threshold
on this additional prompt: **0.00857** at offset 16 and **0.00207** at
offset 144, despite the latter matching the greedy token. Forcing BF16
cuBLAS on the 15-row suffix worsened KL to 0.02176. In a separate control
at offset 16, running all 143 rows through FP32-input batched GEMV in
chunks of at most 32 matched the CPU token with KL 0.000011. This is a
numerical control, not a throughput-qualified replacement for prefill.

### Two-part BF16 prefill (2026-12-12)

Neither candidate cleared the 0.001 KL gate across batch shapes. Both
matched the CPU token in all ten cases **when they built their own prefix**.
The cases are different executions of one prompt, not ten independent
questions.

In a diagnostic build of `df0f9fc`, split each FP32 activation into
`hi = bf16(x)` and `lo = bf16(x - fp32(hi))`, rounding to nearest even.
Use the existing BF16 weights and FP32 output. For the two-call variant,
run `W × hi` then add `W × lo` with GEMM beta one. For the stacked variant,
concatenate the two row sets, call GEMM once and sum the paired FP32 rows
in a kernel. Use two calls if the stacked output exceeds 16 MiB. Leave
single-row and small-batch dispatch unchanged. The GEMV control instead
uses FP32 inputs in batches of at most 32 for all larger projections.

| Path | Median step, ms | CPU token matches | KL < 0.001 | Worst KL |
| --- | ---: | ---: | ---: | ---: |
| Production | 18.19 | 5/10 | 2/10 | 0.02839 |
| Two calls | 24.90 | 10/10 | 8/10 | 0.001118 |
| Stacked | 22.63 | 10/10 | 4/10 | 0.001723 |
| FP32-input GEMV | 106.96 | 10/10 | 10/10 | 0.000304 |

For accuracy, rebuild the preceding control's prefix per path. Test the
159-token prompt at offsets 0, 16 and 144, then append a non-emitting
sequence to the 15-token suffix for totals of 17, 31, 32, 64, 65, 128 and
143 rows. The two-call misses were at 65 and 128 rows. For timing only,
keep the same production-built 16-token prefix and interleave 12 runs per
path after one warmup each, rotating the starting path. Time the 143-row
direct CUDA step through greedy token readback, excluding diagnostic logit
and KV reads. Prefix bytes and per-path repeat logits matched exactly.
With that production prefix the two-call path still chose 34717 (KL
0.00209), while the stacked path chose 166759 (KL 0.000027). Changing
only the suffix is not equivalent to rebuilding the cache.

The more accurate two-call variant also lost serving goodput. Run the
[planned-arrival sweep](#reproduce-the-sweep) once per setting in fresh
servers, two calls first, then production dispatch, with the same diagnostic
binary and cubin. Exclude warmup. Each rate offers 480 questions.

| Offers/s | Production good/s | Two calls good/s | Client refusals, production / two calls |
| ---: | ---: | ---: | ---: |
| 16 | 15.93 | 15.93 | 0 / 0 |
| 32 | 30.99 | 29.87 | 0 / 0 |
| 48 | 42.57 | 18.69 | 0 / 52 |
| 64 | 52.91 | 16.07 | 11 / 151 |

At 48/s, p95 mean ITL rose from 28.52 to 64.62 ms. Only 199 offers met
all objectives versus 462 with production dispatch. Of 1,709 questions
completed by both settings and the archived vLLM run, two calls lost EM
or token F1 on 12 versus 14 for production relative to vLLM. Directly
against production, two calls lost one and gained two across 1,712 shared
completions. These small differences on a subset do not establish a quality
win. Neither variant is enabled; the stacked variant stopped at the
numerical screen without an endpoint run.

### Served IDs and first disagreements (2026-12-12)

**Prompt tokenization matched.** With prefix caching disabled on vLLM
0.34.0, the worker processed all 424,318 expected input IDs across the 128
warmup and 1,920 measured prompts. Ten prefills crossed worker steps.
This witnesses a fresh run, not the inputs of the archived sweep.

For this check use the same BF16 server settings below, adding
`--no-enable-prefix-caching`. Send the frozen text completions with 16
clients, not a timed arrival schedule. In the GPU runner's sampling step,
record `input_ids`, positions, request IDs and `query_start_loc` before
sampling. Remove padding, join each request's slices by absolute position
and match the complete prompt against `tokenizer.json` with added specials
disabled. Require a one-to-one match to all expected prompts. Do not infer
ID equality from the API's usage counts.

Separately, submit the 15 original loss cases serially without prefix reuse
on either engine. Ribn at `5d02ed2` reproduced all 211 raw logit rows from
the fixed attention replay. Capture vLLM's BF16 vocabulary rows before and
after its `30 × tanh(logit / 30)` softcap and the actual sampler output.
Check identical input IDs and positions through the first changed token;
stop at that token or the end of the completion, excluding work after EOS.
The engines agreed on **141 of 146** comparisons. Ten answers matched in
full. The five differences all lost EM or token F1 for Ribn.

| SQuAD ID prefix | Output step (zero-based) | Ribn | vLLM | vLLM maximum |
| --- | ---: | ---: | ---: | --- |
| `56f85e71` | 0 | 65831 | 7650 | Tie after softcap only |
| `572fdc34` | 14 | 236764 | 106 | Unique |
| `5725dc16` | 11 | 236764 | 106 | Tied before and after softcap |
| `571cc881` | 0 | 15370 | 495 | Tie after softcap only |
| `572915e4` | 0 | 34717 | 166759 | Unique |

Only the first case changed the raw argmax under vLLM's softcap. Its BF16
scores for 65831 and 7650 were 47.5 and 47.0, both rounded to 27.5 after
softcapping. In the last case, vLLM agreed with the CPU token but its raw
KL(CPU ‖ vLLM) was 0.01782, versus 0.01145 for Ribn. Neither passed 0.001.
A matching token is not a numerical oracle.

Of the 11 serial Ribn losses against the archived vLLM answers, six were
also losses for serial vLLM itself. On those six the two fresh engines
returned identical text. This comparison changed scheduling and prefix
reuse together; it does not isolate either effect.

To check reference variability, reinstall the unmodified vLLM wheel,
restore normal prefix reuse and repeat the original planned arrivals.
Excluding warmup, vLLM changed text on 25 of 1,911 shared completions,
with 15 losses and seven gains against its earlier run. At 48/s it again
met all objectives on 477/480 (44.76 good/s). On the 1,902 questions
completed by both vLLM runs and the post-fix Ribn production recheck,
Ribn lost on 15 against the earlier reference and 11 against the repeat.
Seven losses were common to both comparisons. Use those seven to pick
common-history controls, not to replace the full quality gate. Neither
reference comparison passes.

### CPU decisions on the seven shared losses (2026-12-12)

At the first differing token, the CPU reference favored the archived Ribn
answer on five questions and the two archived vLLM answers on two. On both
of those, CPU chose end-of-turn (106) where the loaded Ribn server kept
generating. **Cold serial Ribn chose the CPU token on all seven.** This is
a first-decision check, not a CPU score for the full answers.

| SQuAD ID prefix | Shared output tokens | Archived Ribn / vLLM ID | CPU margin, Ribn minus vLLM |
| --- | ---: | ---: | ---: |
| `56bebbbf` | 10 | 236764 / 106 | −0.091 |
| `56e763e8` | 3 | 528 / 106 | +0.240 |
| `56f88690` | 0 | 236775 / 221656 | +0.097 |
| `571cc881` | 0 | 15370 / 495 | +0.676 |
| `5725dc16` | 11 | 236764 / 106 | +0.094 |
| `57273c19` | 7 | 236764 / 106 | −0.281 |
| `5729789b` | 12 | 1183 / 106 | +0.169 |

Reconstruct the archived completions with the pinned tokenizer, without
added special tokens. Require identical vLLM answers, exact text round trips,
stop finishes and matching usage counts including 106. These are reconstructed
IDs, not traces of the historical batches. Append only the common output
prefix to each prompt and verify the combined IDs again. Compare full
262,144-element raw logit rows before softcapping.

The CPU diagnostic at `5611b22` parallelized independent columns and rows
while retaining sequential FP32 accumulation within each dot product. Its
159-token control matched the earlier scalar CPU logits bit for bit. For
all five nonempty output prefixes, processing the last input token
separately after a non-emitting prefill produced the same CPU logits as
one combined prefill, also bit for bit.

Repeat the worker traces with fresh prefix namespaces on Ribn and prefix
caching disabled on vLLM. Both engines generated the reconstructed shared
tokens in every case. At the decision point, serial Ribn matched CPU on
7/7 tokens and met raw KL(CPU ‖ GPU) < 0.001 on 5/7 rows; serial vLLM
matched 3/7 tokens and met that threshold on 1/7. The four fresh answer
differences all had tied vLLM maxima after softcapping. Two were already
tied before the cap. None of those four changed the lowest-ID argmax
relative to the raw vLLM row, so copying the softcap alone would not
explain the differences.

A second replay submitted the prompt plus common output as one prefill.
It gave the same greedy decisions, but only 3/7 Ribn and 0/7 vLLM rows
passed the raw KL check. Preserve the distinction between token agreement,
distribution agreement and QA score. In particular, isolate the loaded
stop decisions on `56bebbbf` and `57273c19` before changing sampling:
neither reproduced as a Ribn loss in isolation.

### Missed stops under load (2026-12-12)

**Changing only the prefill projection row count restored both stops.**
An instrumented [arrival sweep](#reproduce-the-sweep) at `c581aa8`
reproduced both archived Ribn answers exactly. The two requests reused
the first 16 tokens of the same 187-token warmup prompt. After 10 and
seven generated tokens respectively, Ribn chose a comma (236764) instead
of end-of-turn (106). The trace is a correctness control, not a timing run.

| SQuAD ID prefix | Offers/s | Prefill rows, target / batch | Decision rows / emitters | Comma minus stop, loaded → target width | Raw KL vs CPU, loaded → target width |
| --- | ---: | ---: | ---: | ---: | ---: |
| `56bebbbf` | 32 | 192 / 200 | 218 / 9 | +0.06087 → −0.02979 | 0.002863 → 0.000460 |
| `57273c19` | 64 | 222 / 468 | 318 / 18 | +0.18564 → −0.23946 | 0.026989 → 0.000208 |

For each step record the ordered token slices, absolute positions, emission
flags, KV block locations and sampled IDs. Save the target's full raw row
after sampling. With direct launches, rebuild the warmup prefix, then
replay the target prompt suffix and common output history. Preserve the
other sequences' positions and lengths during decode. Substituting token
107 on disjoint pages for their inputs reproduced all 262,144 target logits
in each case. Resetting their positions to zero preserved the two choices
but **not** the logits.

For the prefill control, place the target first and replace the rest of
that batch with one non-emitting sequence of 8 or 246 tokens on disjoint
pages. This still matched both served rows bit for bit. Apply the
[fixed-prefix GEMM control](#fixed-prefix-projection-control-2026-12-12)
only to the 217 owner-stage projections of this prefill. Repeat each
`cublasGemmEx` with the same pointers, cast inputs and leading dimensions,
changing only `n`. Repeating the loaded width preserved both rows exactly;
overwriting the first 192 or 222 rows matched running the target prefill
alone, also bit for bit. Subsequent decode plans were unchanged.

Isolating decode while keeping the loaded prefill still produced commas.
The narrower prefill restored both stops even with solo decode, but
`57273c19` then had KL 0.006697. Nor was the effect monotonic: with
loaded decode, widths 224, 225 and 256 chose stop, comma and stop for
that question. These controls identify a prefill shape effect, not a
general padding rule or a reason to change EOS sampling. Keep the full
quality and goodput gates.

### Fixed cuBLASLt algorithms (2026-12-12)

**Fixing the algorithm eliminated prefill-width drift on these controls,
but did not establish CPU accuracy.** No dispatch change qualified.

At `3ec669f` on the same 4090 (cuBLASLt 13.8.0.4), keep the production
FP32-to-BF16 activation cast, FP32 accumulation and output, and small-row
GEMV path. In a disposable build, replace mixed-input `cublasGemmEx` calls
with `cublasLtMatmul`. For each output/input feature pair, request up to
32 heuristic results at one reference row count. Cache the first successful
zero-workspace configuration without split-K. Reuse it at the **actual**
row count after `cublasLtMatmulAlgoCheck`; fail rather than fall back.
The reference width selects an algorithm, not a padded batch. All 12
feature pairs reported split count 1 for each policy.

Repeat the two [stop controls](#missed-stops-under-load-2026-12-12) with
mixed versus isolated prefill, holding decode fixed, then repeat with solo
decode. These are four groups. Also run both loaded cases without prefix
reuse. For a fifth group, prime `572915e4` as in the [fixed-prefix
control](#fixed-prefix-projection-control-2026-12-12) and vary the total
prefill rows across 143, 144, 192, 271 and 468. Compare entire FP32 rows
bit for bit within each group. Score all 15 configurations against the
three CPU rows, including repeated histories; these are not independent QA
samples.

| Selection | Bit-identical groups / 5 | CPU winner / 15 | Raw KL < 0.001 / 15 |
| --- | ---: | ---: | ---: |
| Production | 0 | 7 | 6 |
| Fixed 64 | 5 | 7 | 2 |
| Fixed 128 | 5 | 15 | 13 |
| Fixed 192 | 5 | 10 | 8 |
| Fixed 256 | 5 | 10 | 5 |
| Fixed 512 | 5 | 12 | 10 |

Fixed 128 missed KL on both solo-decode replays of `57273c19` (0.004484).
Fixed 256 restored both stops but consistently chose 34717 instead of
166759 on `572915e4` (KL 0.017437). Prefill invariance does not imply
invariance across the GEMV/GEMM boundary during decode.

For the [arrival sweep](#reproduce-the-sweep), choose 256 before examining
these results. Run it first, then the default dispatch in the same binary
with a fresh server. Verify the endpoint selected the same 12 algorithm
IDs, tiles and split counts as the direct probe. Excluding warmup:

| Offers/s | Default passes / 480 | Fixed 256 passes / 480 | Default → fixed good/s |
| ---: | ---: | ---: | ---: |
| 16 | 479 | 479 | 15.93 → 15.93 |
| 32 | 477 | 475 | 31.00 → 30.85 |
| 48 | 461 | 460 | 42.47 → 42.37 |
| 64 | 449 | 419 | 53.18 → 49.37 |

At 64/s the client refused 30 offers with fixed selection versus nine
with default dispatch. Across 1,885 shared completions, fixed selection
lost EM or token F1 on three questions and gained on two. Against the
original vLLM run it lost on 16 of 1,888 pairs; against the repeat, 11 of
1,885. This single pair of sweeps failed the quality gate and showed no
goodput gain. It does not measure endpoint performance for fixed 128.

### Decode history and the 16-row boundary (2026-12-13)

**Both prior KV and the final projection dispatch matter.** At `4250161`,
repeat the fixed-128 direct CUDA probe for `57273c19` with the same cached
prefix and 468-row mixed prefill. Supply the seven common generated IDs.
For each of the six decode steps before the stop decision, independently
select the captured batch or the target alone. These 64 combinations are
counterfactual histories, not 64 observed schedules.

For each resulting KV history, repeat the decision at position 244,
overwriting that position without advancing the target. The middle case
below keeps all 318 input rows but emits only for the target. Each column
compares against the same CPU decision, end-of-turn (106).

| Final step: total rows / emitters | CPU token / 64 | Raw KL < 0.001 / 64 |
| --- | ---: | ---: |
| 1 / 1 | 64 | 0 |
| 318 / 1 | 64 | 11 |
| 318 / 18 | 63 | 32 |

With all earlier steps solo, changing only the final step from 1/1 to
318/18 reduced KL from 0.004484 to 0.000072. But with only the third and
fourth earlier decode steps mixed, 318/18 chose a comma (KL 0.010181).
The all-solo and all-mixed endpoints alone missed that failure.

To isolate dispatch, put the target first and use disjoint token-107
fillers. At exactly 16 rows, switch only mixed-input projections from
FP32-input GEMV to BF16-cast fixed-128 GEMM. Test 217 owner projections
at 16/1 and 127 emitter projections at 18/16 and 318/16. For each of the
three histories above (none, all, or just steps three and four mixed),
the forced result matched all 262,144 logits at the corresponding normal
17-row width (17/1, 18/17 or 318/17). At 318/16 with just steps three
and four mixed, the switch alone moved comma minus stop from −0.022762
to +0.006142. This implicates the projection path, not activation rounding
in isolation. A different cutoff does not fix every history.

**Additional histories.** Use the five remaining [CPU-adjudicated
questions](#cpu-decisions-on-the-seven-shared-losses-2026-12-12), outside
the three-prompt algorithm screen. Start cold and append either zero or
17 disjoint one-token emitters at every step. Both paths generated every
token of the supplied common histories. All seven production solo controls
also reproduced the archived raw rows bit for bit.

| Five additional questions | CPU token / 5 | Raw KL < 0.001 / 5 |
| --- | ---: | ---: |
| Production, solo | 5 | 4 |
| Fixed 128, solo | 5 | 2 |
| Production, 18 emitters | 4 | 0 |
| Fixed 128, 18 emitters | 4 | 1 |

At 18 emitters fixed 128 corrected `56f88690` but changed `5729789b`
from the CPU choice 1183 to 106. Reject fixed 128 without an endpoint
trial. These are numerical controls, not serving or throughput results.

### Isolating projection and attention drift (2026-12-19)

At `bf7eb5e`, replay the [seven CPU-adjudicated decisions](#cpu-decisions-on-the-seven-shared-losses-2026-12-12)
on the RTX 4090 with graphs disabled. Start each target cold, teacher-force
its common answer prefix and compare its last 262,144 raw logits. Place the
target first. Append 0, 15 or 17 independent one-token emitters (ID 107,
position zero, disjoint pages) at every step. Cross two interventions:
use FP32-input batched GEMV in chunks of at most 32 for **all** projections,
including solo, and force one KV partition for every attention launch.
The GEMV path is a [slow numerical control](#two-part-bf16-prefill-2026-12-12),
not a serving candidate. Count a question as stable only if all three rows
match byte for byte.

| Projections / attention | Stable / 7 | CPU winners at 1 / 16 / 18 emitters | KL < 0.001 at 1 / 16 / 18 |
| --- | ---: | --- | --- |
| Production / adaptive | 0 | 7 / 6 / 6 | 5 / 4 / 2 |
| Production / one partition | 0 | 7 / 6 / 5 | 5 / 4 / 3 |
| FP32 GEMV / adaptive | 7 | 7 / 7 / 7 | 6 / 6 / 6 |
| FP32 GEMV / one partition | 7 | 7 / 7 / 7 | 6 / 6 / 6 |

Disabling split-K alone did not stabilize any question. At 18 emitters
it changed `5729789b` from the CPU choice 1183 to end-of-turn 106 with
production projections. Conversely, the FP32 GEMV control missed KL on
`571cc881` (0.001605) even when fully stable. All supplied intermediate
answer tokens matched in these replays.

**Peer length exposes a second source of drift.** Hold FP32 GEMV and two
emitters fixed. At each step supply a fresh independent peer prefill of
1, 257 or 385 copies of ID 107. This changes both total rows and the
longest context. For the sharing layers, eight heads and two queries leave
the adaptive split count limited by the longest context: two, three or four
partitions respectively. The target's own history never changes.

With adaptive splitting, all seven targets produced three distinct rows;
the one-token peer matched solo. With splitting disabled, all seven matched
their respective unsplit solo rows at every peer length. Both modes still
matched all seven CPU winners and passed KL on six. The peer-length probe
shows logit drift, not a token flip. A batch-invariant implementation needs
to preserve both projection arithmetic and each query's reduction order
when peers change. Disabling splitting globally is not an accuracy fix.

### Query-local attention partitions (2026-12-19)

At `2a22c95`, test whether splitting can retain parallelism without making
one query's arithmetic depend on its peers. In a disposable E4B build,
use one partition through 128 visible keys and two equal-size partitions
(round up the first) thereafter. Launch a second grid plane and merge only
when needed by some row. Short rows write normalized output directly;
their second block and merge return without touching partials. The E4B
windows exceed 128. Assert that split launches fit the 32 MiB partials
buffer including max/sum pairs. At eight heads and width 512, two splits
fit at most 1,020 queries; this is not a general capacity solution.

Repeat the seven peer-length controls above, with either local splitting
in all layers or unsplit KV owners and local splitting in the sharing
layers only. The latter probe recognized owners by the preceding KV
scatter, not a proposed backend contract. Each cell below lists results
for 1 / 257 / 385 peer tokens. Stability requires identical target logits
at all three lengths.

| Projections / local splitting | Stable / 7 | CPU wins / 7 | KL < 0.001 / 7 | Worst KL |
| --- | ---: | --- | --- | ---: |
| Production / all | 0 | 6 / 6 / 5 | 2 / 5 / 0 | 0.041018 |
| Production / sharing only | 0 | 7 / 6 / 6 | 5 / 4 / 0 | 0.031909 |
| FP32 GEMV / all | 7 | 7 / 7 / 7 | 6 / 6 / 6 | 0.018874 |
| FP32 GEMV / sharing only | 7 | 7 / 7 / 7 | 6 / 6 / 6 | 0.001605 |

For performance, restore production projections. Run production, unsplit,
local-all and reverse in fresh processes on the RTX 4090, then bracket two
sharing-only runs with fresh controls. Sum wall time through greedy readback
on the 359 mixed steps. Hash all emitted logits outside timing and continue
feeding the recorded plan even after a disagreement.

| Attention | Mixed seconds, two passes | Changed IDs / 5,089 | Plans with changed logits / 418 |
| --- | --- | ---: | ---: |
| Production | 9.925 / 9.901 | 0 | 0 |
| Unsplit | 10.480 / 10.473 | 1 | 418 |
| Local, all | 9.854 / 9.847 | 1 | 418 |
| Production recheck | 9.910 / 9.909 | 0 | 0 |
| Local, sharing only | 10.051 / 10.062 | 0 | 409 |

Local-all saved 0.63% but changed stop 106 to 13581 at step 3047. Unsplit
changed 1437 to 818 at step 2798. Sharing-only preserved decisions but cost
1.48% and did not stabilize any question with production projections.
Neither local rule advances to live testing. The remaining dependency on
projection arithmetic cannot be fixed by changing attention dispatch alone.

### Checking the KL scorer (2026-12-19)

The real-model device tests previously summed probabilities and KL in
FP32. The shared `ribn_core::kl_divergence` now normalizes and accumulates
in FP64 and rejects non-finite logits. Keep the same strict 0.001 limit.
On a synthetic 262,144-way row, put the winning logit first at zero and
all other logits at −1000 for the reference and −19 for the candidate.
Each candidate tail contribution disappears when added to 1 in FP32,
yet together they give KL ≈ 0.001468, above the limit.

Rescore the 210 saved rows from the two drift studies above against their
seven CPU references. The previous device-test formula and shared FP64
scorer both passed 147 rows with no decision changes (largest absolute
KL difference 1.49 × 10⁻⁷ or less). This is a host arithmetic check, not
a device rerun. It does not explain the batch-dependent disagreements.

### FP16 staging feasibility, host only (2026-12-19)

At `2a79421`, test whether FP16's three extra fraction bits could reduce
activation error without a second projection. Scan all 344 matrices used
by the E4B text projections, counting the tied vocabulary head once and
excluding unused sharing-layer K/V weights and the PLE lookup table.
Direct BF16 → FP16 conversion changed 942,263 of 4,643,880,960 values,
including 5,587 rounded to zero. Every matrix changed.

For each matrix with maximum absolute value M, multiply by the largest
power of two no greater than `65504 / M`, round to FP16 and compare after
undoing the scale. This preserves 333 matrices exactly, including 210 of
217 owner projections (93.0% of owner weight elements). The remaining 11
matrices each lose one value. Even per-output-row scaling leaves four
exceptions. The exact matrices rely on preserving FP16 subnormals.

Reuse the 434 [captured projection inputs](#projection-rounding-versus-accumulation-2026-12-13)
from `56f88690` and `571cc881`. Recompute FP64 products with the original
weights and check against the archived unrounded-input reference (relative
L2 below 1e-7). With weights unchanged, rounding activations to FP16 rather
than BF16 reduced local error on every row, by about 8× at the median.
Absolute inputs peaked at 657.56; 129 nonzero inputs rounded to zero.
This sample does not establish safe range on unseen requests.

For an end-to-end sensitivity check, run the seven teacher-forced histories
as individual cold prefills through the Rust CPU model with BF16 KV and
Apple Accelerate SGEMM replacing scalar projections. Round only the 217
owner inputs, not the one-row tail. Keep the original weights expanded to
FP32 in every run: this models activation rounding, **not** scaled hardware
GEMM. Score against the archived scalar CPU rows, not against SGEMM.

| Owner input rounding | CPU winners / 7 | KL < 0.001 / 7 | Worst KL |
| --- | ---: | ---: | ---: |
| None | 7 | 5 | 0.005357 |
| BF16 | 6 | 4 | 0.026341 |
| FP16 where weights scale exactly, otherwise BF16 | 6 | 4 | 0.005954 |
| FP16 everywhere, ideal unchanged weights | 7 | 6 | 0.001051 |

The mixed policy changed `5729789b` from 1183 to stop. Even the idealized
FP16 path missed KL there. The unrounded control itself missed twice, so
do not rank precision by these seven winners alone. Do not promote the
mixed policy or infer batch invariance from lower local error. A device
study would still need a weight representation, activation range checks,
width comparisons and a measured cost. No CUDA execution in this study.

### FP16 staging across CUDA batch widths (2026-12-19)

On the RTX 4090 at `cecd0cf`, repeat the seven teacher-forced histories
with 1, 16 and 18 emitters, graphs disabled. All 21 production logit rows
matched the earlier drift capture byte for byte. In a disposable build,
round FP32 activations and BF16 weights to FP16 in scratch before each
cuBLAS GemmEx, with FP32 accumulation and output. Multiply weights by
2¹⁵ and use alpha 2⁻¹⁵, a single scale covering the measured maximum
1.1796875, **not** the per-matrix scales above. No input exceeded FP16
range. This allows rounding of small weights; original embeddings and
GEMV weights stay unchanged. Repacking per call is diagnostic only.

| Projection dispatch | CPU winners / 21 | KL < 0.001 / 21 | Bit-identical across widths / 7 |
| --- | ---: | ---: | ---: |
| Production | 19 | 11 | 0 |
| FP16 above 16 rows, existing GEMV otherwise | 18 | 15 | 0 |
| FP16 GEMM at all widths | 18 | 15 | 0 |
| Same, single attention partition | 18 | 15 | 0 |

All three FP16 variants made the same greedy decisions across widths,
but consistently chose 221656 instead of CPU token 236775 on `56f88690`.
Production got that case right solo. Both `56f88690` and `5729789b`
missed KL at every width under FP16. A common input format and single
attention partition do not fix the reduction order across GEMM shapes.
Reject this path before timing or live trials: it trades a width-dependent
wrong answer for a consistent wrong answer on this sample.

### Fixed tensor-core reduction order (2026-12-19)

At `eb9a498` on the RTX 4090, replay the same seven histories at 1, 16
and 18 emitters. All 21 production rows again matched the archived
control byte for byte. In disposable builds, use one attention partition
and the same 64 × 64 output tile for every projection, including solo
decode and the vocabulary head. Adapt `linear_gemm` to load the original
BF16 weights, advancing K by 32 and issuing 16-wide WMMA operations in
ascending order. Zero-pad edges and disable graphs. Compare three ways
of accumulating into FP32:

1. Round each FP32 activation to BF16 (`hi`).
2. Also round `x − hi` to BF16 (`lo`). For each 16-wide slice, accumulate
   `hi × W` then `lo × W` into the same fragment, loading W once.
3. As in 2, but start a fresh fragment every 32 terms and add its result
   to the running sum with ordinary FP32 addition.

| Fixed tile | Identical full rows across widths / 7 | CPU winners / 7 | KL < 0.001 / 7 | Worst KL |
| --- | ---: | ---: | ---: | ---: |
| High only | 7 | 6 | 1 | 0.016297 |
| High + residual | 7 | 7 | 6 | 0.004026 |
| High + residual, 32-term partials | 7 | 7 | 4 | 0.002617 |

Production had zero identical rows across widths. Each fixed variant
produced one distinct row per history, so count it only once. High only
continued `56bebbbf` with a comma instead of stopping. The residual
restored that stop, but `56f88690` still exceeded the KL limit. Shorter
partials reduced the worst KL but introduced two more failures. These
results separate width stability from agreement with the scalar CPU;
they do not establish invariance to arbitrary histories or peer layouts.
No variant passed the numerical screen. Do not optimize or time these
tiles for serving on this evidence.

### Sensitivity of the fixed-tile miss to KV rounding (2026-12-19)

The high + residual tile missed the scalar CPU KL limit only on
`56f88690`. At `670d270`, rerun that 185-token cold prefill and the
171-token control `571cc881` on CPU. Neither needs a decode step.
Use Apple Accelerate DGEMM for all 344 projections, then also widen RMS
normalization, then attention (QK dot, softmax and weighted V sum) to
FP64. Round each operator output to FP32. Keep BF16 KV, FP32 residuals,
RoPE and nonlinearities. This is a reduction sensitivity test, not a
full FP64 oracle. Compare with the saved [fixed-tile rows](#fixed-tensor-core-reduction-order-2026-12-19)
without rerunning CUDA. All variants below kept both CPU winners.

| CPU reference R | KL(R ‖ high + residual), `56f88690` | `571cc881` |
| --- | ---: | ---: |
| Scalar production reference | 0.004026 | 0.000853 |
| FP64 projections | 0.001144 | 0.000037 |
| Also FP64 RMS | 0.003767 | 0.000018 |
| Also FP64 attention | 0.000141 | 0.000961 |

To isolate the effect of KV storage, repeat the last two CPU runs with
only the BF16 rounding at KV writes removed. Compare the two attention
implementations **within** each cache format, FP64 attention first:

| KV storage | KL(FP64 attention ‖ FP32 attention), `56f88690` | `571cc881` |
| --- | ---: | ---: |
| BF16 | 0.005332 | 0.000715 |
| FP32 | 4.02 × 10⁻⁹ | 5.34 × 10⁻¹⁰ |

On these prompts, rounding K/V at each layer amplifies small differences
in attention arithmetic. The scalar CPU and widened CPU can disagree by
more than the acceptance limit even with the same cache format. This
does not establish which result is correct, or qualify a cache change.
Keep the scalar gate failed. For further attribution, hold the actual
cached values fixed before comparing attention reductions; using the
same cache dtype alone does not do that.

### Replaying identical BF16 cache contents (2026-12-19)

At `1f920e6`, repeat the two CPU attention precisions above with FP64
projections and RMS. Capture K and V after BF16 rounding at all 24 owner
writes. Both native runs for each prompt reproduced the prior logits
byte for byte. Then cross the caches: at each write substitute the other
run's captured K and V for that slot. Recompute queries, residuals and
all subsequent layers normally. This is a diagnostic intervention, not
an alternative serving path.

| KL(FP64 attention ‖ FP32 attention) | `56f88690` | `571cc881` |
| --- | ---: | ---: |
| Each writes its own cache | 0.005332 | 0.000715 |
| Both read the FP32 attention run's cache | 7.26 × 10⁻¹² | 6.01 × 10⁻¹⁰ |
| Both read the FP64 attention run's cache | 4.00 × 10⁻¹⁰ | 5.26 × 10⁻¹⁰ |

Conversely, with attention fixed at FP64, switching only the cache source
produced KL 0.005333 and 0.000716 respectively (FP64 source first). On
`56f88690`, owner 0 wrote identical values. Owner 1 differed in just 25
keys and 45 values out of 94,720 scalar elements each; by owner 23 the
counts reached 58,473 and 62,051 out of 189,440 each. All eight runs kept
their prompt's greedy winner. On these two CPU histories, the large KL
change follows the cache contents, not the precision used to read the
same cache. This does not identify a single causal layer, establish CUDA
cache equivalence or change the scalar acceptance gate.

### Native FP32 and FP16 KV controls (2026-12-19)

At `f38c354`, repeat the [fixed-tile experiment](#fixed-tensor-core-reduction-order-2026-12-19)
on the RTX 4090 with two other cache formats. Use native FP32 pages
(28 × 64 KiB per 16-token block), then in a disposable build use FP16
pages (14, the same as BF16). For FP16, round K/V at scatter and decode
half pairs in paged attention, not in the projections. Reject non-finite
or out-of-range writes; none occurred. This does not bound other inputs.
Keep BF16 checkpoint weights. Disable graphs. For each cache format,
compute seven scalar-order CPU references with that format, then score
all 84 CUDA rows against both those references and the original BF16 KV
CPU rows. CPU uses the complete teacher-forced prefix; CUDA replays the
prompt and forced decode steps with 1, 16 and 18 emitters.

Both residual variants gave byte-identical full logits across the three
widths for all seven histories. All seven winners and all seven strict
KL checks passed against **both** references for each combination.

| KV | Fixed BF16 projection | Worst KL, matching KV CPU | Worst KL, original BF16 KV CPU |
| --- | --- | ---: | ---: |
| FP32 | High + residual | 6.09 × 10⁻⁷ | 0.000466 |
| FP32 | Same, 32-term partials | 5.11 × 10⁻⁸ | 0.000444 |
| FP16 | High + residual | 0.000113 | 0.000627 |
| FP16 | Same, 32-term partials | 0.000085 | 0.000803 |

Changing KV alone did not stabilize any of the seven rows with normal
projection dispatch. The fixed high-only tile was stable but matched only
six winners with either cache format. FP16 KV with residual projections
therefore merits a cost check without increasing page count. This is
not a BF16 KV pass, an independent holdout or a speed result. The fixed
tile still computes a padded 64-row block even for one token. Check
mixed replay cost and longer or different histories before integrating
any new format; serving and the public cache contract are unchanged.

### Fixed residual projection cost on mixed plans (2026-12-19)

Apply the [mixed-step roofline](#mixed-step-roofline-screen-2026-12-19)
to the high + residual tile, counting both BF16 products. On 359 mixed
steps the owners process 94,749 useful rows and the sharing layers and
head process 4,941. Rounding each step up to 64 rows gives 106,048 and
22,976 respectively. Weighting by projection size, the two products
and padding together require 2.59× the multiply-adds of one unpadded
product. This is an operation count, not a latency prediction.

For W weights and N rows, average `max(2W / bandwidth, 4W × ceil(N/64)
× 64 / BF16 rate)` over plans. At the nominal rates above, owners cost
16.55 ms and sharing plus vocabulary 4.62 ms per mixed step in this
idealized model. Even eliminating all padding only lowers those estimates
to 14.79 and 4.62 ms: the narrow group remains bandwidth-limited in the
model. Do not attribute measured stalls to padding from this count alone.

At `2d60c4c` on the RTX 4090, run fresh processes in A B C C B A order
against the same prefix prime and 417 recorded plans. Time runner execution
only; read back, check finiteness and hash full logits outside timing. Each
pair repeated its hashes exactly. A also matched the archived control.

| Variant | Mixed seconds, first / second | Relative to A | Changed phase IDs / 5,089 |
| --- | ---: | ---: | ---: |
| A: production BF16 KV | 9.936 / 9.914 | 1.000× | 0 |
| B: FP16 KV only | 9.973 / 9.958 | 1.004× | 1 |
| C: FP16 KV, fixed high + residual, unsplit attention | 34.621 / 34.578 | 3.486× | 1 |

C includes the single-partition attention control, so the B-to-C difference
is not a projection-only timing. C took 3.70× A on the 208 mixed plans
with at most 256 owner rows and 3.27× on the other 151. Reject this
implementation before live testing; neither B nor C met the 3% saving
screen. The 32-term partial variant was not timed.

**Keep step 3047 as a separate stop check.** Both B and C changed the
same decision on request 1552, from end-of-turn (106) to 13581. Rebuild
the exact 211-token history from the prime's shared first 16 tokens,
189 prompt tokens at step 3041 and six forced tokens through 3047. In a
single CPU prefill with scalar-order projections, the logit margin
`106 − 13581` was +0.04512 with BF16 KV, −0.03777 with FP16 KV and
−0.03731 with FP32 KV. Those two IDs were the top two in each case.
KL from BF16 KV CPU to FP16 and FP32 KV CPU was only 0.000859 and
0.000849. Cache format alone can therefore flip this stop while meeting
the KL bound. The seven-history screen did not cover it. Keep the winner
check independent of KL; this forced replay does not score free generation.

### Fixed FP16 products with FP16 KV (2026-12-20)

At `b26cb8b` on the RTX 4090, test whether a single FP16 product can
replace the two BF16 products in the [fixed tile](#fixed-tensor-core-reduction-order-2026-12-19).
Keep the 64 × 64 tile, ascending K, FP32 accumulation, unsplit attention
and [FP16 KV probe](#native-fp32-and-fp16-kv-controls-2026-12-19).
Convert BF16 weights times 2¹⁵ and FP32 activations to FP16 during each
cooperative load. Scale output by 2⁻¹⁵. Reject out-of-range inputs before
use. This scale covers the tested weights, not arbitrary checkpoints.

With graphs disabled, teacher-force the seven histories at 1, 16 and 18
emitters. Normal dispatch with FP16 KV reproduced all 21 archived control
rows and stabilized none across widths. Each fixed variant produced seven
byte-identical triples of 262,144 logits. Count each triple once:

| FP16 projection | Winners and KL < 0.001 vs both CPUs | Worst KL, FP16 KV CPU | Worst KL, BF16 KV CPU |
| --- | ---: | ---: | ---: |
| One product | 7/7 | 0.000228 | 0.000285 |
| Also accumulate FP16 activation residual | 7/7 | 0.000086 | 0.000741 |
| One product, sum 32-term partials | 6/7 | 0.004827 | 0.004667 |

Replay the [same mixed plans](#fixed-residual-projection-cost-on-mixed-plans-2026-12-19)
in fresh production / one product / one product / production processes.
The 359 mixed steps took 9.911 / 42.733 / 42.720 / 9.903 seconds.
All hashes repeated within each pair and production matched the archive.
One of 5,089 decisions changed: request 1552 at step 3047 continued with
13581 instead of stopping at 106, as in the FP16 KV-only control.

Reject this implementation before live trials. Removing the second product
did not make this probe competitive. The 4.31× cost includes conversion,
range checks, padding and attention changes; it does not isolate FP16 MMA.
Require the separate stop history alongside the seven width checks before
timing another candidate. Matching the FP16 KV CPU alone would still allow
this divergence from BF16 serving.

### Fixed projections with BF16 KV (2026-12-20)

Keep production BF16 KV and add request 1552 at step 3047 to the seven
teacher-forced histories. At 1, 16 and 18 emitters, production returned
three distinct FP32 rows per history. It chose 13581, 13581 and stop 106
on the added history. On history 3 it chose 236775, 221656 and 221656.
Only six histories matched the CPU winner at every width.

With the fixed 64×64 tile and unsplit attention, each variant returned
byte-identical rows across widths for all eight histories. Compare each
262,144-logit row with the BF16-cache CPU reference:

| Projection operands | CPU winners | Worst KL (CPU ‖ CUDA) | History | Stop margin (106 − 13581) |
|---|---:|---:|---:|---:|
| Scaled FP16, high only | 7/8 | 0.002421 | 3 | +0.00248 |
| Scaled FP16, high + residual | 8/8 | 0.001240 | 4 | +0.06009 |
| BF16, high + residual | 8/8 | 0.004026 | 3 | +0.02883 |

Each variant exceeded KL 0.001 on exactly one history. The single product
also chose 221656 instead of 236775. All three preserved the stop, but
none passed the full numerical screen. No timing or live trials.

### Projection rounding versus accumulation (2026-12-13)

**BF16 input rounding dominated local projection error. Removing it did
not recover end-to-end CPU parity.** At `14c8d41`, run the two cold,
prefill-only [CPU decisions](#cpu-decisions-on-the-seven-shared-losses-2026-12-12)
on the 4090 with direct launches: `56f88690` (185 tokens) and `571cc881`
(171). Both CPU and unmodified CUDA controls reproduced their respective
archived raw rows bit for bit, including a second CUDA pass after the
interventions.

At each of the 217 mixed-input projections per prompt, capture the emitting
row's FP32 input, the staged BF16 input and the cuBLAS output. Verify every
staged element against round-to-nearest-even. With the same weights, compute
two FP64 dot products per channel, one per input, and convert both results
to FP32. Measure the relative L2 change between them (cast), then compare
cuBLAS with the rounded-input reference (vendor). These comparisons use
the same incoming CUDA state, not independently evolved CPU activations.

| Prompt | Median cast error | Median vendor error | Rows with larger cast error |
| --- | ---: | ---: | ---: |
| `56f88690` | 0.001137 | 0.00000128 | 217/217 |
| `571cc881` | 0.001130 | 0.00000124 | 217/217 |

The first per-layer embedding projection had identical CPU and CUDA
inputs. Sequential FP32 multiply and add on the original input reproduced
the CPU output exactly; production differed by 0.000462 relative L2.
The first attention output projection already received inputs differing
from CPU by 0.001593 and 0.001399 respectively. Local errors cannot be
added to predict final KL.

For the end-to-end intervention, overwrite **all token rows** of the
specified projections after the normal GEMM, before their consumers.
Use separate round-to-nearest FP32 multiplies and adds in increasing
channel order. Keep attention, KV storage and single-row tail dispatch
unchanged. CPU controls instead round inputs before the usual CPU dot
products. Values below are raw KL(CPU ‖ candidate).

| Intervention | `56f88690` | `571cc881` |
| --- | ---: | ---: |
| Production CUDA | 0.000117 | 0.003747 |
| CUDA sequential, original inputs, all 217 | 0.007948 | 0.001223 |
| CUDA sequential, BF16 inputs, all 217 | 0.027467 | 0.013728 |
| CUDA sequential, original inputs, first only | 0.071063 | 0.028344 |
| CUDA sequential, original inputs, remaining 216 only | 0.003153 | 0.000240 |
| CPU round first only | 0.000059 | 0.000014 |
| CPU round remaining 216 only | 0.035573 | 0.000589 |
| CPU round all 217 | 0.026338 | 0.000183 |

On `56f88690`, sequential CUDA with all inputs rounded or with only
the remaining 216 projections recomputed from FP32 chose 221656 instead
of 236775. All other rows retained the CPU winner. Even changing only
accumulation on the rounded path can therefore flip a decision. Neither
a local error ranking nor matching CPU projection arithmetic justifies
a precision policy. These diagnostic overwrites are not timing results.

### First-layer KV rounding and attention (2026-12-13)

**Replacing just the first layer's K and V restored both CPU decisions
below the KL limit.** This was a diagnostic substitution, not a cache
fix. At `a67c746`, retain the [sequential FP32 CUDA projection
control](#projection-rounding-versus-accumulation-2026-12-13) for all 217
projections. Use cold direct launches and compare every prompt position,
not just the emitting row. CPU and CUDA both store BF16 KV.

Capture K and V before scatter, Q at attention entry and the attention
result before the output projection. Read the actual cache back by position and check it
against independent round-to-nearest-even conversion of the supplied
inputs. All 24 owner layers matched on both prompts. The first layer's
pre-scatter K and V differed from CPU by less than 0.000001 relative L2,
but some values fell on opposite sides of BF16 rounding boundaries.

| First layer | `56f88690` | `571cc881` |
| --- | ---: | ---: |
| Different stored K elements | 58 / 94,720 | 52 / 87,552 |
| Different stored V elements | 39 / 94,720 | 40 / 87,552 |
| CPU-order attention difference before KV rounding | 0.00000120 | 0.00000121 |
| CPU-order attention difference after KV rounding | 0.00005518 | 0.00005182 |
| CUDA vs CPU attention, identical CPU Q/K/V | 0.00000103 | 0.00000105 |

For the middle two comparisons, run the same scalar CPU attention on
each backend's captured inputs. Compare the two outputs by relative L2,
first without rounding either backend's KV, then rounding both. The CPU
replay with rounding reproduced the original CPU attention output exactly.
With identical CPU inputs at every layer, the largest CUDA attention
error across the 84 layer comparisons was 0.00000351 or less. Read split
attention after the final reduction.

For the full-model intervention, copy CPU tensors on the execution stream,
synchronize and verify each replacement before use. Change only the named
first-layer inputs; let every later layer compute its own state. Both
unmodified controls reproduced the previous sequential CUDA logits exactly
before and after the swaps.

| First-layer substitution | Raw KL, `56f88690` | Raw KL, `571cc881` |
| --- | ---: | ---: |
| None | 0.007948 | 0.001223 |
| Q only | 0.004301 | 0.000186 |
| K only | 0.001268 | 0.000513 |
| V only | 0.016198 | 0.000102 |
| K and V | 0.000086 | 0.00000070 |
| Q, K and V | 0.000253 | 0.000177 |

K alone and V alone each changed the first prompt's winner from 236775
to 221656. Substituting both retained 236775. The test shows sensitivity
to differences **before** cache storage, not incorrect BF16 conversion
or a general benefit from higher-precision KV. It does not qualify
production projections, graph execution or endpoint performance.

### First-layer normalization and RoPE (2026-12-13)

**Matching CPU normalization explains most first-layer KV differences in
one diagnostic path, but makes production token agreement worse.** At
`65e9400`, repeat the [first-layer controls](#first-layer-kv-rounding-and-attention-2026-12-13)
with direct launches. Capture all rows before and after the input RMS
norm, Q/K/V head norms and rotary embedding. Compare K after RoPE and V
after normalization, rounded to BF16. For the CPU-order RMS intervention,
sum squares sequentially in FP32, divide by width, add epsilon, take the
square root and reciprocal separately, and multiply by the gain last.
Leave the per-layer embedding norm unchanged.

| Projection path and first-layer RMS change | `56f88690` K / V differences | `571cc881` K / V differences |
| --- | ---: | ---: |
| Sequential FP32, none | 58 / 39 | 52 / 40 |
| Sequential FP32, input only | 2 / 1 | 5 / 0 |
| Sequential FP32, heads only | 57 / 39 | 53 / 39 |
| Sequential FP32, input and heads | 0 / 0 | 3 / 0 |
| Production GEMM, none | 26,456 / 34,790 | 24,745 / 31,903 |
| Production GEMM, input and heads | 26,431 / 34,831 | 24,773 / 31,893 |

With sequential projections and CPU-order input RMS, all three projection
outputs matched CPU exactly. Feeding the CPU projection outputs directly
to CUDA head norms gave the same BF16 mismatch counts. Matching the head
norms too left bit-identical K before RoPE; CUDA RoPE alone moved three K
elements across BF16 boundaries on `571cc881`.

For each norm independently, evaluate the same FP32 inputs, gains and
epsilon in FP64. CUDA had lower relative L2 error on all eight comparisons.
For input RMS, CUDA error was 5.05–5.20 × 10⁻⁸ versus 1.72–1.76 × 10⁻⁶
for CPU. Agreement with sequential FP32 is not a local accuracy ranking.

For the [seven CPU decisions](#cpu-decisions-on-the-seven-shared-losses-2026-12-12),
prefill each prompt and its common history together from cold. CPU and
both production CUDA passes reproduced their respective archived logits
bit for bit. Only the first layer's input and Q/K/V head norms change
between columns. The sequential control replaces all 217 mixed-input
projections, not single-row tail operations.

| Projection path | Default RMS: CPU token / KL passes | CPU-order RMS: CPU token / KL passes |
| --- | ---: | ---: |
| Production | 7 / 3 | 5 / 1 |
| Sequential FP32 for first Q/K/V only | 5 / 3 | 6 / 3 |
| Sequential FP32 for all 217 | 7 / 5 | 7 / 6 |

Each count is out of seven. The last row restored both prefill-only KL
passes but lost `56e763e8` (0.001600). Reject the normalization change.

As a sensitivity check, recompute the CPU's first input norm in FP64,
rounding only its output to FP32. That alone changed `56f88690` from
236775 to 221656 and left only four of seven rows below 0.001 KL against
the original CPU. Applying the same intervention to **every standalone
RMS norm** instead preserved all seven winners and passed all seven KL
checks (worst 0.000346). Neither run is a full FP64 model. Keep the
original CPU gate: these results show why correcting one local difference
does not necessarily improve the final decision.

## Planned arrivals (2026-12-12)

Ribn `38e9295` reached 42.52 good requests/s at 48 offers/s, versus
44.75 for vLLM and 15.90 for SGLang. Ribn and vLLM completed all 480
requests at that rate. All 19 Ribn misses crossed the last-content deadline;
none missed TTFT or mean ITL. The p95 TTFTs were close (62.9 vs 61.7 ms),
but Ribn's p95 ITL was 28.4 vs 17.9 ms. At 64/s every engine hit the client
cap. No measured phase had a transport or server failure.

| Offers/s | Ribn good/s | vLLM 0.34.0 good/s | SGLang 1.0.0 good/s | Passed / 480 (R / V / S) | Client refusals (R / V / S) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 15.94 | 15.97 | 15.93 | 479 / 480 / 479 | 0 / 0 / 0 |
| 32 | 31.00 | 31.28 | 30.40 | 477 / 478 / 467 | 0 / 0 / 0 |
| 48 | 42.52 | 44.75 | 15.90 | 461 / 477 / 171 | 0 / 0 / 58 |
| 64 | 53.24 | 56.50 | 17.93 | 449 / 465 / 148 | 10 / 4 / 132 |

**Neither challenger passed the per-question quality gate at any rate.**
Compared with vLLM, Ribn lost on 5, 2, 6 and 2 questions respectively and
gained on 2, 4, 5 and 6. The last cohort had only 467 paired answers. SGLang
lost on 3, 1, 5 and 1 out of 480, 480, 422 and 344 pairs. These comparisons
exclude warmup. Gains do not offset losses. The smaller backlog sample's
zero losses did not generalize. Treat the rates as timing diagnostics, not
quality-qualified wins.

Replaying just the 15 losses one request at a time on a separate Ribn
process after a decode test reproduced Ribn's original text for 10 and
vLLM's text for five. A second run of the **same binary** with the same
sequence of probes returned different text on seven of the 15 compared
with the first serial replay. The preceding concurrent waves need not have
produced identical step layouts or cache state. The [clean-cache control](#clean-cache-replay-2026-12-12)
above removes both confounders. These selected cases are not a population
estimate.

[The open-loop client](gemma4_arrivals.py) offers a new question on a fixed
clock, even when all 32 client slots are busy. It records a refusal instead
of delaying the arrival or substituting another question. Goodput counts
requests meeting **all** three objectives: first content within 500 ms and
last content within 1,000 ms of the planned arrival, and mean ITL ≤50 ms.
ITL divides the first-to-last content interval by server-reported output
count minus one. A one-token reply has no ITL and cannot pass. The window
runs from the first planned arrival through final retirement, including
failed requests and drain. This differs from the backlog clocks below.

### BF16 baseline refresh (2026-12-18)

At `dbad459` the full E4B CUDA/CPU greedy parity test passed on the RTX
4090 (driver 620.85.02). With a fresh BF16 server at concurrency 32 and
context 1024, replay the [same sweep](#reproduce-the-sweep) after a
four-token Paris smoke request. This run recovered the exact payloads
and planned offsets from the archived ledgers, using the other engines'
requests for IDs refused by the vLLM client. Keep all 480 offers per
phase in the denominator. The vLLM 0.34.0 results are **historical**,
not a fresh head-to-head comparison.

| Offers/s | Completed | Passed | Good/s | Median TTFT (ms) | Median per-request mean gap (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 480 | 479 | 15.93 | 29.25 | 13.42 |
| 32 | 480 | 477 | 30.98 | 33.09 | 17.80 |
| 48 | 480 | 462 | 42.57 | 43.41 | 22.94 |
| 64 | 471 | 449 | 53.22 | 53.79 | 28.44 |

At 48/s all 18 misses met the first-content deadline, missed the
last-content deadline and matched the archived vLLM answer text. The
median gap for multi-token replies was 22.94 ms versus 14.53 ms in
that archive. This confirms the mixed decode problem persists. Only
471/480 texts matched overall; this is not a labeled quality rerun,
a sustained-capacity test or evidence that the one-pass difference
from 461 to 462 is an improvement.

### Paired deadline budget at 48 offers per second (2026-12-14)

Audit the archived 48/s Ribn and vLLM ledgers from the [planned arrivals](#planned-arrivals-2026-12-12)
independently with `classify` and `verify`, then pair every complete
request by question ID. Both ledgers have 480 completed requests, no
refusals or failures, and identical planned schedules. Their complete answer
texts match on 468/480 pairs; all 12 differing-text pairs passed both SLO
objectives. All **19/19 Ribn misses had the same answer text as vLLM**, and
every miss was solely on last-content time (no TTFT or mean-ITL miss).
vLLM passed 16 of those 19; the remaining three were 62–64-token capped
answers that also missed for vLLM (Ribn last content 1627–1926 ms vs vLLM
1125–1176 ms). Do not tune those three requests individually.

For the 16 same-text pairs where vLLM passed:

| Median on 16 recoverable pairs | Ribn | vLLM |
| --- | ---: | ---: |
| Last content, ms | 1161.1 | 756.3 |
| First-to-last content span, ms | 1121.2 | 704.5 |
| Mean ITL, ms | 28.14 | 17.06 |

All figures are computed from the planned-arrival clock; offer and dispatch
lags were under 0.6 ms on these 16 pairs. Keeping each request's first-content time and
output count fixed, bringing Ribn under 1000 ms requires reducing its
decode span by a median of **161 ms (14.2%)**; mean 14.6%, range 0.1–35.5%.
The corresponding required median mean ITL is 23.3 ms vs the observed
28.1 ms. The distribution of required span cuts is 3 pairs ≤5%, 5 pairs
5–15%, 5 pairs 15–25% and 3 pairs >25%. A hypothetical uniform decode cut
would recover 7/16 at 10%, 8/16 at 15%, 10/16 at 20%, 13/16 at 25%,
15/16 at 30% and all 16 at 40%. Matching vLLM's decode interval instead
requires a median 39% shorter span (vLLM/Ribn span ratio 0.606).

This is a latency budget, not a causal model: queueing and batching change
with step time. The [mixed-step replay](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
measured a 27.69 ms mean mixed step with 98.2% of decode decisions in
mixed steps. A 14% cut corresponds to roughly 4 ms per mixed step, and
the 35% tail to roughly 10 ms. The rejected mixed-step candidates saved at
most 3.1% of mixed time, and the 3.1% shuffle failed the live quality gate.
That scale argues against more isolated Gemma kernel screens unless a
candidate credibly targets a double-digit mixed-step reduction.

### Decode attribution

A separate `RIBN_STEP_TIMING=1` run on `38e9295` measured 19.05 ms/step
in cumulative CUDA events after 128 steps. cuBLAS linears accounted for
12.94 ms, paged attention 2.10 ms, RMS normalization 1.40 ms, residual
adds 0.51 ms and greedy selection 0.038 ms. Event timing forces direct
launches. This includes ramp-up and prefill; it is not an uninstrumented
serving rate or a profile of the open-loop mix.

The probe issued 32 simultaneous greedy completions, each capped at 128
tokens. Use the normal single-turn template with `List every integer from
N through 1000 in order, one per line. Do not skip any.` for N = 1…32.
All generated 128 tokens. For the uninstrumented comparison, run five
waves at concurrency 8 (N = 1…8), then five at 32, in a fresh process per
build. Exclude the first wave at each width and take the median of the
four remaining per-wave median ITLs. These are repeated prompts.

| Launch order | c8 ITL ms | c32 ITL ms |
| --- | ---: | ---: |
| Original | 16.275 | 17.573 |
| Fused residual + pre-FFN RMS norm | 16.250 | 17.446 |
| Original again | 16.283 | 17.518 |

The trial replaced the attention residual add and following normalization
with `pre_ffn_norm.apply_residual`. All timed counting answers matched,
but the serial QA control varied even without the change. The speedup was
under 1% here, with no demonstrated mixed-load goodput win. The fusion
was not promoted or put through device qualification.

### Mixed-step replay at 48 offers per second (2026-12-13)

At `f05990a`, replay the [instrumented arrival trace](#missed-stops-under-load-2026-12-12)
through the streaming CUDA runner. Prime the shared prefix with the
187-token warmup plan. Replay all 417 plans of the 48/s phase in order,
including the producers of four 32-token prefix hits. Preserve sequence
order, positions, page assignments and tokens. Time `execute_step_with_logits`
through greedy ID readback, without downloading logits. Use normal dispatch
(graph eligible where supported, direct for cuBLAS). This excludes HTTP,
arrival pacing and scheduling. All six full replays matched all 5,089
recorded sampled IDs.

For wall time take the median of three uninstrumented observations per
step, then summarize those medians. The spread of the three full-pass
totals divided by their median was 0.80% overall and 0.32% on mixed steps.
Decode-only totals varied by 6.62%, above the 5% noise screen. Do not use
that small drain-heavy subset as a stable decode baseline.

| Mixed step | Steps | Decode decisions | Median total rows | Median / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| One prefill | 239 | 2,927 | 191 | 24.19 / 30.94 |
| Two prefills | 120 | 1,535 | 372.5 | 32.50 / 39.97 |

Mixed steps accounted for 4,462 of 4,609 decode decisions and 92.2% of
runner time. In two further passes, run the prefill and decode subsets
separately in opposite orders before rerunning the original mixed plan to
restore state. The subsets used disjoint destination blocks. Their mean
combined time was 43.66 ms versus 27.69 ms together. Each order changed
the same two decisions: one prefill token and one decode stop. This is
not a simulation of an alternative scheduler.

A separate direct-only CUDA event pass recorded 29.05 ms of events per
mixed step, including 11.67 ms for the 217 KV-owner cuBLAS projections
(including activation casts), 5.38 ms for paged attention, 5.82 ms for
126 tail projections and 2.05 ms for the vocabulary projection. Event
timing adds overhead. At 16 emitters, tail and vocabulary GEMV together
averaged 9.96 ms across 50 mixed steps. Do not infer the benefit of
switching to GEMM from different batches at 17 emitters.

### Mixed-step roofline screen (2026-12-19)

Use the 359 mixed plans above, not a synthetic mean batch. Owners process
67–631 rows (mean 263.92); sharing layers and vocabulary process 2–20
emitters (mean 13.76). Model a stock RTX 4090 at nominal boost: 1,008 GB/s
(384 bits × 21 Gb/s), 165.2 dense BF16 tensor TFLOP/s and 82.6 FP32
TFLOP/s. These are ideal rates, not measured clocks or sustained throughput.
For each plan and projection group with W weight elements and N rows,
take `max(2W / bandwidth, 2WN / FLOP rate)` then average across plans.
Use FP32 for GEMV through 16 rows and BF16 tensor throughput for GEMM.
Assume one cold BF16 weight read, perfect reuse across rows, free casts,
activations, output stores and launches. Cache residency can reduce traffic;
reloading weights can increase it. Do not interpret the gap as achievable.

| Projection group | W | Event ms | Ideal ms | Gap ms |
| --- | ---: | ---: | ---: | ---: |
| 24 KV owners plus packed embedding projection | 2,313,420,800 | 11.67 | 7.53 | 4.14 |
| ↳ Owner FFN only (separate cast study, not additive) | 1,887,436,800 | 8.49 | 6.15 | 2.34 |
| 18 sharing layers | 1,659,371,520 | 5.82 | 3.29 | 2.53 |
| Vocabulary | 671,088,640 | 2.05 | 1.33 | 0.72 |

To reproduce W, count three 2,560 × 10,240 FFN matrices and two
2,560 × 256 embedding matrices per layer. Count Q and output at width
2,048 (4,096 every sixth layer), K and V at a quarter of Q width only
on owners, all with hidden width 2,560. Add 2,560 × 10,752 once to owners.
The vocabulary has 262,144 rows. The nominal crossover is 164 rows for
BF16 GEMM; the sharing and vocabulary groups stay below it throughout.
Only the combined owner projection gap exceeds 10% of 29.05 ms. Even
eliminating the entire modeled FFN gap would save only 8% of event time.

Attention needs a different traffic model. Sum visible keys per query
(position + 1, capped at 512 on sliding layers) times Q width. Count all
owner queries and only emitting queries on sharing layers. The mean is
2.046 billion channel-key pairs per mixed step. QK and weighted V alone
cost four FLOPs per pair (0.10 ms at FP32 peak). Fetching both BF16 K
and V independently from DRAM per pair would cost 8.12 ms, **more** than
the measured 5.38 ms. That no-reuse model cannot describe actual DRAM
traffic. Neither figure prices softmax, reductions or paging. No counters
establish the limiting resource.

**Selected screen:** test reuse across adjacent prefill queries of one KV
head in the owner attention kernel, keeping the mixed launch and each
query's reduction and mask order. Unlike the earlier block remap this
would explicitly share loads. It targets the 4.30 ms owner region with
observed headroom without changing projection arithmetic. Require at least
0.83 ms per mixed step (3% of 27.69 ms) in uninstrumented replay before
live testing. A double-digit runner gain would require about 2.77 ms;
there is no evidence yet that one change can deliver it.

### Adjacent prefill query reuse (2026-12-19)

At `40a7582`, keep the launch grid and let the even token block handle
both queries when its odd neighbor belongs to the same sequence, follows
immediately and ends in the same 128-key chunk. The odd block returns.
Require aligned BF16, head width 256 or 512, one split and no sliding
window truncation. Otherwise keep the original path. Of 90,287 mixed
prefill rows, 44,177 pairs met the sequence, position and chunk conditions
after moving emitters to the front as in `StepDescriptors`, before dispatch checks. This is not a measured kernel invocation count.

Share each K and V load across the two queries, maintaining separate FP32
dot products, causal masks, reductions and online accumulators. Keep the
original single-query kernel for decode. Compare eight adjacent value
channels per active thread with two or four channels across all 128
threads **only for pairs**. Use fresh processes in table order and reverse,
without event instrumentation, on the same RTX 4090 plans.

| Path | Forward / reverse mixed seconds | Mean reduction |
| --- | ---: | ---: |
| Production | 9.888 / 9.907 | — |
| Paired, eight channels | 9.760 / 9.745 | 1.47% |
| Paired, full block | 9.741 / 9.741 | 1.59% |

All six passes matched all 5,089 sampled IDs and the 125 checked FP32
logit rows across 11 plans. The best saving was 0.44 ms per mixed step,
below the 0.83 ms screen. Reject both. No live, CPU parity or recovery
tests for these variants. This screen did not change the single-query
value path that contributed to the earlier full-block result.

### CUDA graph reuse under mixed load (2026-12-19)

At `c4bca42`, test whether submission overhead justifies capturing mixed
steps containing cuBLAS. Production bypasses graph capture for these steps.
In a disposable build on the RTX 4090, repeat each mixed plan in order:
direct, capture and execute, two verified cache hits, direct. Destroy the
previous graph outside timing before each capture. Repeat the same KV writes
to the same logical positions. Time the entire runner through greedy ID
readback; download the logits outside timing. Run non-mixed plans once.
Both experiments matched the 5,089 recorded phase decisions and all 4,941
mixed output rows bit for bit against the first direct execution of each
plan. This does not test reuse across different histories or addresses.

| Captured region | Direct before / after (s) | Capture + run (s) | Hit 1 / 2 (s) | Warm saving |
| --- | ---: | ---: | ---: | ---: |
| All queued launches | 9.947 / 9.936 | 10.360 | 9.619 / 9.619 | 3.25% |
| From first sharing-layer projection through sampling | 9.919 / 9.910 | 9.812 | 9.798 / 9.801 | 1.16% |

Whole-step hits saved 0.90 ms on average but first use cost 1.16 ms
extra. All 359 plans were faster on the mean of two hits than the mean
of the bracketing direct runs. Yet 326 of 341 distinct (total rows,
emitters) shapes occurred once, 12 twice and only three three times.
Charging the measured first-use time per shape and mean hit time for
repeats gives 10.325 s versus 9.942 s direct. This optimistic cache model
ignores eviction, destruction and further key distinctions. It is not a
measurement of a live cache. Do not round up rows to force reuse: that
can change the output of vendor projections.

For the second experiment, submit the prefix directly on the same stream,
then capture or replay from projection 218 of 344 onward. Prefix work can
overlap host capture. The 18 distinct emitter counts still produced 356
distinct suffix launch signatures (including arguments and addresses).
Even perfect warm reuse missed the 3% screen. Neither variant warrants
production cache changes or endpoint testing. Capture succeeded for these
plans only; no general cuBLAS capture or resource-lifetime qualification.

### Dynamic replay budget

The [Grok 5 inference report](https://spacexsi.com/news/grok-5#inference)
describes patching dynamic state instead of capturing a graph for each
shape. To estimate the budget for a similar approach, reuse the 359
whole-step timings above in execution order. Let D be the sum of each
plan's two bracketing direct times averaged together (9.941852 s), H the
corresponding sum of warm hit means (9.619054 s). With every graph already
warm, the 3% screen leaves (0.97 D − H) / 359 = **68.4 µs per plan** for
additional work. This includes metadata changes, any extra kernels and
lost overlap, not just the host patch call.

For each hypothetical grouping, charge capture plus first execution on
the first occurrence of a key and that plan's own warm hit mean on every
repeat. Assume zero patch cost and no eviction.

| Hypothetical key | First uses | Modeled seconds | Saving vs direct |
| --- | ---: | ---: | ---: |
| Rows and emitters | 341 | 10.325 | −3.85% |
| Rows | 229 | 10.097 | −1.56% |
| Emitters | 18 | 9.662 | 2.82% |
| One universal graph | 1 | 9.626 | 3.18% |

Even the single-graph case leaves only 49.1 µs per subsequent hit.
These are sensitivity estimates from the earlier same-address experiment,
**not** evidence that any grouping is executable. In particular, vendor
dispatch and node topology can change with shape. Before implementing
patches, count compatible topologies and changing bindings on current
traces. Preserve exact row counts and physical lifetimes; never treat a
coarser grouping as permission to replay stale arguments.

### Can a mixed graph follow the next batch?

At `d8f8ea9a` on the RTX 4090, replay the [72/s frozen plans](#wide-mixed-replay-and-batch-sensitivity-2026-12-29)
including all 152 warmup calls. Select only the 517 subsequent calls
with both existing streams and new prompt work. Keep exact widths,
addresses from the actual runner, sampling and FP32 output checks.
This tests the CUDA driver update path, not the custom runtime described
in the [Grok 5 report](https://spacexsi.com/news/grok-5#inference).

**One executable, no shape cache.** In a disposable build at
[`CudaGpuOps::drain_pending`](../crates/ribn-cuda/src/ops.rs), capture
`launch_all` including vendor calls on the runner stream. Instantiate the
first graph. On each later mixed call, offer the new graph to
`cuGraphExecUpdate_v2` against the last mixed executable. On an explicit
incompatibility destroy the old executable before instantiating the new
one. Never launch a rejected update. Destroy the source graph, launch
once and synchronize. Leave intervening non-mixed steps direct. Fail on
other errors. Retain at most one executable. Its driver allocation
size is not known.

Time from runner entry through decision readback; exclude the full
logit download and digest. Run direct, graph inspection, update,
binding inspection, update, direct. Exclude both inspection passes
from the comparison. All six passes matched the ordered decisions and
full FP32 digest over 11,123 rows in 712 calls.

| Mixed runner seconds | First | Second |
| --- | ---: | ---: |
| Direct | 14.155 | 14.153 |
| Recapture and update or instantiate | 14.800 | 14.804 |

The driver accepted **83 of 516** updates. It rejected 429 for topology
and four for node type, identically in both passes. Median capture took
923 / 934 µs; successful update alone took 281 / 280 µs. Rejected
update timing includes destruction of the old executable. Fresh
instantiation took another 598 / 596 µs median including first use.
Comparing each plan's two-pass means, even the 83 successful updates
were all slower than direct (median +0.98 ms). Overall runner time
increased 4.58%.

**Where the differences arise.** Inspect the source graph in a separate
pass before destruction. Walk from the single root through the driver
edges, requiring one chain containing every node. Compare ordered node
types and kernel function identities within the same process; separately
compare grid, block and dynamic shared memory. Fingerprints here group
diagnostic observations only. They do not authorize replay.

- Ten ordered host dispatch patterns became 68 driver type/function
  sequences, with 1,010–1,218 nodes per graph and 495 distinct launch
  geometry sequences. Of 87 adjacent mixed calls with equal node count,
  52 kept their type/function sequence, 31 updated despite changing it
  and four failed. No adjacent pair kept the same geometry sequence.
- At the host queue, group by ordered kernel name and arity, staged
  projection or ordinary BLAS path, prefill flag and cast tile count.
  Compare each repeat with its group's last occurrence (507 pairs).
  Scalar metadata travels through device pointers, not by-value kernel
  arguments. Classify pointers inside the metadata allocation separately
  from other addresses. Do not infer which scalar values changed.
- In the dominant 344-vendor-call family (423 comparisons), median
  changes among 541 custom launches were 541 grid/block tuples, 530
  metadata pointer lists and 499 other pointer lists. Among the 344
  vendor calls the median was 344 dimension changes and 344 operand
  binding changes. Across both families only 15 of 285,171 custom
  launches kept geometry and all arguments. Fixing metadata addresses
  alone would still leave 282,303 with changed geometry or other pointers.

**Same-plan control.** In a seventh pass, submit each mixed plan four
times: direct, capture and execute, warm hit, direct. Keep every input
and physical mapping fixed and overwrite the same new KV positions.
Before a hit, require identical pending names, geometry and complete
launch arguments. Destroy the executable after the hit, outside timing.
Check decisions and the FP32 digest of every repeat against the first
execution. The whole pass matched the original replay.

| Region | Mean of bracketing direct totals | Capture + execute | Warm hit | Warm saving |
| --- | ---: | ---: | ---: | ---: |
| 517 mixed calls | 14.170 s | 14.725 s | 13.828 s | 2.41% |
| 294 with ≥17 already emitting | 8.145 s | 8.474 s | 7.942 s | 2.49% |

Every hit beat its bracketing mean, but even removing all 5.07 ms of
hit validation leaves only 2.45% overall. Free device memory sampled
with `cuMemGetInfo_v2` fell 8 MiB across the first capture and execution
and then stayed flat. This process-level observation does not isolate
graph storage or prove immediate driver reclamation.

Keep mixed vendor calls direct. Even this same-address control misses
the 3% screen before charging for changing batches. Reconsider only if
a different lowering removes additional work. This does not apply to
[slot-bound solo replay](qwen4-execution.md#solo-graph-lifetime-under-interruption)
or qualify any change to live serving.

### Residual stream traffic (2026-12-19)

At `1174bcf`, screen two disposable E4B execution changes against the
same mixed plans. Unlike the earlier pre-FFN-only experiment, fuse each
2,560-wide post-attention, post-FFN and post-PLE RMS normalization with
its residual addition. Cache each thread's input values across the block
reduction, explicitly round the normalized product before addition and
apply the checkpoint scalar at the PLE residual store. This removes 126
separate adds and 84 scalar/copy launches per step. Keep the original
FP32 reduction order and write the updated hidden state.

The second variant also normalizes that updated state for the next
consumer in the same block. Move the independent PLE input combination
after layer input normalization to expose the cross-layer pairs. Require
equal row counts: an initial assertion caught the 187-to-1 contraction
at the owner/sharing boundary on the prefix prime. Keep separate launches
there. These probes depend on E4B's known scratch lifetimes, not a generic
rewrite rule for adjacent operations.

| Variant | Control seconds | Candidate seconds | Mixed saving |
| --- | --- | --- | ---: |
| Post-norm, add and scale | 9.9463 / 9.9349 | 9.7295 / 9.7243 | 2.15% |
| Also chain the next norm | 9.9517 / 9.9425 | 9.6525 / 9.6504 | 2.97% |

Each row is a separate control/candidate/candidate/control run on the
RTX 4090. Sum 359 mixed steps through greedy readback. Download every
logit row outside timing. All eight completed passes matched the 5,089
recorded phase IDs and had identical FP32 output hashes on all 418 plans
including the prime. The chain saved 0.824 ms per mixed step, just below
the 3% screen. The difference from the cutoff is smaller than the control
spread; this is not evidence of a meaningful separation from 3%. Neither
advances to CPU parity, live quality or recovery testing.

### Producer-side BF16 staging (2026-12-19)

At `e52e48f`, extend the residual chain above in a disposable E4B build.
When the next projection already casts GeGLU output for a single BF16
cuBLAS tile, write the activation directly to the existing staging buffer
with the same round-to-nearest-even conversion. This covers both 10,240-wide
FFN and 256-wide PLE gates. Keep FP32 output for small-batch GEMV. The
probe relies on single-consumer activations and ordered scratch reuse;
adjacency alone is not a sufficient contract for a general rewrite.

Across 359 mixed steps, production took 9.951 and 9.923 s versus 9.563
and 9.542 s for the combined path in ABBA order. The **3.87%** saving is
for the entire change, not staging alone. All four runs matched all 5,089
phase IDs and full FP32 output hashes on all 418 plans including the prime.

Repeat the ascending arrival sweep on four fresh servers in the same ABBA
order, with 128 warmup offers each. Each cell lists the two runs per build.
Gap is the median request mean decode gap in ms. Passes use all 480 offers.

| Offers/s | Control passes | Combined passes | Control gap | Combined gap |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 479 / 479 | 479 / 479 | 13.35 / 13.42 | 12.97 / 12.98 |
| 32 | 477 / 476 | 477 / 477 | 17.74 / 17.84 | 16.65 / 16.71 |
| 48 | 462 / 462 | 465 / 465 | 23.16 / 22.96 | 21.50 / 21.61 |
| 64 | 446 / 449 | 454 / 453 | 28.46 / 28.47 | 26.15 / 26.20 |

All offers completed through 48/s. The only EM or F1 disagreement across
these rates also occurred **between production controls**. At 48/s on
`56e1011ecd28a01900c6740b`, the final control stopped at “On 7 January
1900” (EM 1, F1 1). The first control, both candidates, the earlier
production refresh and archived vLLM continued “, Tesla left Colorado
Springs.” (EM 0, F1 2/3). This fails the scheduled comparison against the
final control but does not isolate a candidate-specific arithmetic change.
At 64/s completions rose from 469 / 471 to 474 / 473; the two adjacent
control/candidate comparisons agreed on all 466 / 467 paired scores but
neither had full coverage. Do not promote under the current serving rule.
CPU parity, longer arrivals, cancellation and recovery remain untested for
this combination.

### Full-block attention with fused staging (2026-12-19)

At `29bc1a8`, combine [full-block attention](#full-block-bf16-value-accumulation-2026-12-18)
with the [residual chain and producer-side staging](#producer-side-bf16-staging-2026-12-19)
in one disposable CUDA build. On the RTX 4090 the 359 mixed steps took
9.922 and 9.907 s for production versus 8.886 and 8.903 s combined (ABBA).
That saves **10.29%**, or 2.84 ms per step. All 5,089 phase IDs matched;
full FP32 logit hashes agreed across all 418 plans including the prime.

Cross-check both builds on two additional endpoint histories captured
for the earlier stop investigation, one from each server variant. Replay
from startup in order with original page assignments, positions, tokens
and emission flags. Both builds reproduced all recorded greedy decisions
(11,345 across 2,238 plans and 11,418 across 2,435 plans). SHA-256 hashes
of all emitted FP32 rows matched between builds within each history.
These were not the schedules of the live comparison below.

Repeat the ascending sweep with fresh processes in ABBA order and 128
warmups each. Each cell gives the two runs per build, control → combined.
Pass counts include all 480 offers per rate. Gap is the median per-request
mean decode gap, not a kernel time.

| Offers/s | Passes | Median TTFT (ms) | Median gap (ms) |
| ---: | --- | --- | --- |
| 16 | 479 / 479 → 480 / 480 | 29.09 / 29.23 → 26.02 / 26.11 | 13.40 / 13.42 → 11.87 / 11.88 |
| 32 | 477 / 477 → 478 / 478 | 33.07 / 33.52 → 28.89 / 29.00 | 17.68 / 17.75 → 14.58 / 14.72 |
| 48 | 461 / 462 → 471 / 471 | 43.23 / 43.34 → 37.05 / 36.47 | 22.97 / 22.96 → 18.57 / 18.73 |
| 64 | 449 / 448 → 463 / 463 | 53.85 / 53.88 → 43.87 / 43.63 | 28.38 / 28.26 → 23.47 / 23.33 |

All four servers completed all questions through 48/s. At 16/s the first
candidate lost Edinburgh F1; the second matched both controls. At 32/s
all scores agreed. At 48/s both candidates answered “a problem instance”
exactly on `56e181d9e3433e1400422fa0`; one control continued (F1 1/2).
No other paired scores changed through 48/s.

At 64/s completions rose from 471 / 470 to 478 / 478. Only 468 questions
completed across all four runs. Doctor Who varied between controls again.
On `57273c195951b619008f8721`, both controls stopped at “In August 1999”
(F1 4/5); both candidates continued with ABC's premiere announcement
(F1 4/15). This loss is distinct from control variability observed in this
sweep. **Do not promote.** Matching fixed plans does not guarantee live
quality. CPU parity, sustained load, cancellation and recovery were not
run for the combination.

### Does the CPU winner favor the higher-scoring live answer? (2026-12-19)

Only on two of four questions. At `33c8b30`, take **all** questions with
score differences across the four combined-path runs above, including
the improvement at 48/s. On each, the shorter response was a strict token
prefix of the longer one and scored higher F1. Re-encode the prompt and
answer separately without added special tokens. Check prompt usage, one
nonempty streamed text fragment per decoded answer token, and completion
usage equal to that count plus one stop. These are reconstructions from
text, not sampled-ID traces.

Teacher-force the prompt and shorter answer as one CPU prefill. Keep
scalar FP32 dot order and change only KV storage. The entries are raw
logit margins `stop (106) − first continuation ID`; positive favors the
shorter answer. Those two IDs ranked first and second in every run.

| Question | Prompt + answer tokens | Continuation | BF16 KV | FP16 KV | FP32 KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edinburgh `572fdc34` | 145 + 14 | 236764 | −0.05977 | −0.01001 | −0.01798 |
| Problem instance `56e181d9` | 145 + 3 | 563 | +0.08041 | +0.12826 | +0.14333 |
| Doctor Who `57283673` | 196 + 7 | 614 | −1.05044 | −0.99660 | −0.96860 |
| Millionaire `57273c19` | 238 + 7 | 236764 | +0.28063 | +0.21218 | +0.22144 |

Millionaire reproduced the archived BF16 CPU history and logits byte for
byte. All three formats favor stopping there, contrary to both live
candidate runs. But all three favor continuing on Edinburgh and Doctor
Who, where stopping scored better. Matching the CPU at the branch would
therefore not resolve every observed F1 loss. This tests one decision,
not the rest of a free-running response. Keep CPU parity and paired live
quality separate; do not change stopping policy to fit these questions.

Re-auditing exact answer text found two additional changes with identical
EM and F1. At 48/s both controls said “Ogedei's grandson” and both
candidates added “Kaidu” (`572867d7`). The re-encoded prompt and shorter
answer match all 211 IDs of [request 1552](#fixed-residual-projection-cost-on-mixed-plans-2026-12-19);
the next token in the longer answer is 13581. This connects a live text
change to a known sensitive history, not to a particular kernel. At 64/s
only the second control added a final period on `57273d8b`.

### Batched GEMV shuffle screen (2026-12-13)

In a disposable build, replace the shared-memory reduction in
`linear_gemv_b_impl` with full-warp shuffle-down additions at offsets
16, 8, 4, 2 and 1. Keep lane zero's addition order, activation precision
and dispatch unchanged. Require at least 3% less mixed-step time, identical
sampled IDs and identical checked logits before an endpoint comparison.

Run the same executable in fresh processes with the original, candidate,
candidate and original cubins, verifying the loaded path's hash each time.
Compare summed mixed-step durations averaged over each pair. All 5,089 IDs
and 125 full logit rows across 11 steps matched bit for bit. Read those
rows outside the timed interval. Mixed time fell 3.12% (9.898 → 9.590 s),
including 4.00% at up to 16 emitters and no measurable change above 16.
Across all 417 steps the reduction was 2.995%.

Run the [arrival sweep](#reproduce-the-sweep) once per cubin, original
first, with fresh servers. Exclude warmup. These finite runs on a shared
desktop are a screen, not sustained capacity or a repeatable latency win.

| Offers/s | Original → shuffle good/s | Passes / 480 | p95 mean ITL, ms |
| --- | ---: | ---: | ---: |
| 16 | 15.93 → 15.94 | 479 → 479 | 16.51 → 16.04 |
| 32 | 31.00 → 31.02 | 477 → 477 | 22.47 → 21.49 |
| 48 | 42.47 → 42.78 | 461 → 463 | 28.60 → 26.99 |
| 64 | 53.03 → 53.36 | 448 → 449 | 36.90 → 37.29 |

The client refused ten versus nine at 64/s; no measured requests failed
at the server or transport. Across 1,910 paired completions the candidate
lost one question and gained none. At 48/s, `56e1011e` continued after
“On 7 January 1900” instead of stopping. Both answers also occurred in
earlier unmodified Ribn and vLLM runs. This does not establish an arithmetic
regression, but the live comparison failed the per-question gate. Neither
path passed against the original vLLM sweep (14 losses each on 1,908
pairs per run). Do not promote the shuffle. Separate device parity and
recovery qualification were not run for the rejected candidate.

### Reusing activations across output columns (2026-12-18)

At `ea58933`, repeat the [mixed replay](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
on the RTX 4090 with three disposable `linear_gemv_b_impl` variants.
For aligned BF16 weights and vectorizable FP32 inputs in buckets up to
16, load each pair of activation `float4`s once per lane and apply it to
one, two or four adjacent weight rows. Keep separate FP32 accumulators,
the eight-product order and the warp shuffle reduction. Keep the original
grid; blocks past the grouped output extent return immediately. The
one-column specialization controls for the changed loop and reduction.

Run fresh processes in table order, then reverse order. All 5,089 sampled
IDs after priming and 125 full logit rows across the same 11 steps as the
shuffle screen matched. Sum runner wall time for the 359 mixed steps only.

| Columns per warp | Forward / reverse (s) | Mean reduction vs production |
| --- | ---: | ---: |
| Production | 9.906 / 9.894 | — |
| 1 | 9.775 / 9.780 | 1.23% |
| 2 | 9.652 / 9.664 | 2.44% |
| 4 | 9.862 / 9.856 | 0.41% |

Two columns saved only 1.22% relative to the one-column control. No
variant cleared the 3% mixed-step screen. Retain production dispatch;
no endpoint, CPU parity or recovery runs for these candidates. This
screen does not measure a compact launch grid or explain the hardware
cost of the wider variants.

### Mixed paged attention (2026-12-13)

Replay the [same 417 plans](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
at `b3b3825` with direct CUDA events on the RTX 4090. Average over the 359
mixed steps. First time the unmodified attention launches. Then partition
only the query grid, once decode first and once prefill first. Finish with
another unpartitioned pass. All 5,089 sampled IDs matched the trace and
all 5,089 full FP32 logit rows matched the first pass byte for byte.

The 4,462 decode rows came first in these mixed plans. Verify that order
against the staged sequence indices. Offset Q, sequence, position, output
and split-K scratch pointers for each contiguous range. Keep KV, the
page tables, split count and final merge unchanged. The 24 owner layers
saw 90,287 prefill rows; the 18 sharing layers saw only the last row of
each mixed-step prefill. No other part of the forward pass was split.

| Mean `sdpa_paged` ms per mixed step | Together | Decode alone | Prefill alone |
| --- | ---: | ---: | ---: |
| KV owners | 4.295 | 3.522 | 2.852 |
| KV sharing | 1.080 | 1.050 | 0.618 |
| Total | 5.375 | 4.571 | 3.470 |

The two joint means differed by 0.04%. `sdpa_reduce` added about 0.075 ms
on sharing layers only. Separate launches cost 49.6% more event time
before the merge. The isolated columns are not shares of joint time:
removing prefill from the owner grid reduced its mean by 0.773 ms, not
2.852 ms. Joint owner time rose from 3.872 ms with one prefill to 5.137 ms
with two. These are different batches, not a controlled prefill-count test.

Two disposable kernel changes missed the 3% mixed-step screen. One
remapped the linear block index so adjacent blocks handled heads of the
same query rather than queries of the same head. The other bounded the
vectorized BF16 value loop by the valid positions in its final 128-token
chunk. Run original, remap, bound, bound, remap, original in fresh
processes without event timing. Sum mixed-step runner times through greedy
readback and average each pair. Download and compare every logit outside
the timer on every step. All rows matched the event control exactly.

| Variant | Mixed time, s | Reduction |
| --- | ---: | ---: |
| Original | 9.958 | — |
| Head remap | 9.939 | 0.19% |
| Bounded value loop | 9.915 | 0.44% |

Neither change advanced to endpoint, CPU parity or recovery qualification.
Keep the joint grid and original dispatch.

### Full-block BF16 value accumulation (2026-12-18)

At `30a8525` on the RTX 4090, distribute each value row over all 128
threads rather than assigning eight channels each to 32 or 64 threads.
For aligned BF16 KV, specialize the head dimension to 256 or 512 and
accumulate two or four adjacent channels per thread in FP32. Unroll the
position loop by eight, skipping zero weights. Preserve position order,
128-position chunks, QK arithmetic, rescaling, split count and merge.
Keep the original kernel body as the fallback for other inputs.

Repeat the [mixed replay](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
in fresh processes. Each pair below averages summed time over 359 mixed
steps. All 5,089 sampled IDs and 125 full logit rows from 11 checked
steps matched. In the first series run production, specialization alone,
full block, then reverse; use ABBA for each subsequent comparison.

| Variant | Production / trial (s) | Reduction |
| --- | ---: | ---: |
| Fixed head dimensions alone, no fallback | 9.906 / 10.055 | −1.5% |
| Full block, fixed dimensions, no fallback | 9.906 / 9.477 | 4.3% |
| Dynamic dimensions, second pair offset by 128 threads | 9.885 / 10.067 | −1.8% |
| Full block, fixed dimensions with fallback | 9.899 / 9.254 | 6.5% |

These are different compiled kernels, not evidence that executing a
fallback saves time. Only the last variant advanced. Repeat the saved
arrivals with fresh servers, concurrency 32, context 1,024, 128 warmups
and 480 offers at 48/s in ABBA order. Deadline passes were 462, 469,
468, 461; median per-request mean gaps were 22.95, 20.23, 20.26, 23.08 ms.
All four runs had identical per-question EM and token F1, including the
same six losses and two gains against archived vLLM.

Then run the full ascending sweep once per server (production → trial).
Score only paired completions against the pinned SQuAD labels.

| Offers/s | Deadline passes / 480 | Median TTFT (ms) | Median mean gap (ms) | Paired | F1 losses / gains |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 479 → 479 | 28.54 → 27.16 | 13.43 → 12.28 | 480 | 1 / 0 |
| 32 | 476 → 478 | 33.33 → 30.56 | 17.68 → 15.61 | 480 | 0 / 0 |
| 48 | 462 → 469 | 43.16 → 39.85 | 23.00 → 20.32 | 480 | 0 / 0 |
| 64 | 449 → 458 | 53.25 → 48.25 | 28.34 → 25.19 | 469 | 1 / 0 |

At 16/s `572fdc34a23a5019007fca93` continued after “Edinburgh Pentlands”
(F1 1/5 → 2/19); at 64/s `572836732ca10214002da0dc` continued after
“beginning in 1991” (1/2 → 2/11). Neither changed EM. At 64/s 471 → 476
completed, so coverage was also incomplete. The live histories do not
isolate attention arithmetic from scheduling-dependent projection shapes.
Do not promote: replay those two stop decisions at fixed histories and
batch shapes before revisiting the speedup. No separate CPU parity,
longer arrivals or cancellation/recovery qualification for this trial.

### Deciding a serving change (2026-12-19)

Use three distinct checks before promoting a kernel:

1. **Numerics.** Freeze plans, KV histories and sampled inputs. For a
   change intended to preserve arithmetic, compare IDs and full checked
   rows exactly. Retain the separate CPU winner and KL < 0.001 checks;
   agreement with production alone cannot establish accuracy.
2. **Live quality.** Freeze the labeled offers, offsets, warmup and rates
   before testing. Interleave fresh control and candidate runs, including
   control repeats. At each rate require complete pairing and no question
   losing EM or F1 in any scheduled comparison. Report failures and gains
   separately; never retry until a run passes. Rejection under this rule
   is not proof of population-level harm. Keep external comparisons separate.
3. **Repeatability.** Repeat identical plans separately from arrival
   replays. Greedy sampling does not guarantee the same batch shapes or
   identical text across live runs. A fixed-plan match does not establish
   that stronger guarantee.

`gemma4_arrivals.py --baseline` reports candidate minus baseline on paired
answers and bounds on the entire offered cohort. For each score, subtract
observed baseline total from observed candidate total. Subtract the number
of missing baseline answers for the lower bound or add the number of
missing candidate answers for the upper bound, then divide by offers.
These are worst-case missing-score bounds in [−1, 1], not confidence
intervals. They make no random-refusal assumption. Repeated runs of one
cohort measure scheduling variation, not additional independent questions.
A population non-inferiority claim would need an independently justified
loss budget and fresh cohorts with enough independent runs to estimate
run-to-run variation. Neither is available here.

Reaudit the refreshed baseline and the full-block sweep against the same
labels, scheduled IDs, offsets and prompts. The two production sweeps
agreed on EM and F1 for all 480 pairs per rate through 48/s and 470 pairs
at 64/s. The separate 48/s interleaved runs also agreed with their
respective sweeps. Against **either** production sweep, full-block attention
lost F1 on the same Edinburgh and Doctor Who questions. Against the sweep
control, mean F1 changed by −0.020 percentage points at 16/s and zero at
32 and 48/s. At 64/s the paired change was −0.068 points, but 2 control-only,
7 candidate-only and 2 jointly missing answers leave the offered change
between −1.561 and +1.148 points. Even control versus control spans −1.722
to +2.028 points there. Do not promote: the complete 16/s loss alone fails
the screen. No additional pressure or recovery run can repair that failure.

### Separating run variability from a candidate effect (2026-12-19)

For fresh servers run in A1, B1, B2, A2 order, compare A1 with B1 and
A2 with B2. Supply complete sweep directories, not individual rate files:

```sh
python benchmarks/gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" \
  "$OUT/B1" --baseline "$OUT/A1" --repeat "$OUT/A2" "$OUT/B2"
```

Add another `--repeat CONTROL CANDIDATE` for each additional scheduled
pair. Timing fields describe the first pair. `pairs` retains each pair's
losses, gains and coverage bounds, even if another run missed that question.
`score_differences` lists EM and F1 separately for questions completed in
all runs. `below_all_controls` means the best candidate score was below
the worst control score, **not** statistical significance. Overlap does not
establish equivalence. `quality_sample_pass` still requires every scheduled
pair to pass; the diagnostic does not remove unstable questions.

Recheck [producer-side staging](#producer-side-bf16-staging-2026-12-19)
against two additional production sweeps: the baseline refresh and the
control from the full-block attention sweep. These are historical checks,
not randomized contemporaneous comparisons.

- At 16 and 32/s, all six runs agreed on all 480 scores per rate. The
  earlier full-block candidate lost Edinburgh F1 against **all four**
  production sweeps at 16/s. Only one full-block sweep covered this rate.
- At 48/s, three of four production runs and both staging runs returned
  the longer Tesla answer. The staging comparison fails against the fourth
  control but passes against both historical controls. Do not pick controls
  after seeing the scores.
- At 64/s, 460 questions completed across all four staging experiment runs;
  none differed in score. Comparing the two historical controls with the
  two newer **production** runs instead gives 463 common completions and
  a Doctor Who F1 drop from 1/2 to 2/11 in both pairs. This reproduces the
  earlier full-block loss without the full-block kernel. Even disjoint score
  ranges across two runs per group can reflect a change between sweeps.

`text_changes` lists paired question IDs whose decoded response text
changed, before answer normalization. Across repeats, `text_differences`
covers only questions completed in every run. It reports variation within
each group and whether the two sets of answers are `disjoint`. This can
catch changes even when every paired score agrees. It is not a token-ID
comparison and does not change `quality_sample_pass`.

Use contemporaneous controls for decisions. Historical disagreement is a
reason to investigate, not a reason to waive coverage or infer a kernel bug.

### Stop decisions at fixed widths (2026-12-18)

At `a4bd564`, both production and the full-block trial reproduced both
outcomes of each loss above on the RTX 4090. **Changing only the number
of non-emitting filler rows was sufficient.** At each matched shape the
two kernels produced byte-identical target logits (262,144 FP32 values)
across 398 comparisons, including repeated controls. These are synthetic
counterfactuals, not reconstructed schedules from the timed runs.

Encode the saved prompt without adding special tokens, prime its first
16 tokens separately, then run the remainder first in the batch. Teacher
force the shorter answer one token per step. Give each peer private KV
pages, position zero and token ID 107. Use one non-emitting filler sequence
and, where needed, single-token emitting peers. Measure the raw continuation
logit minus end-of-turn (106) at the decision after the last answer token.

| Prompt / forced tokens | Changed step | Total rows | Emitters | Margin | Winner |
| --- | --- | ---: | ---: | ---: | --- |
| Edinburgh / 14 | Prefill | 136 → 137 | 1 | −0.06359 → +0.07584 | Stop → comma (236764) |
| Doctor Who / 7 | Final decode | 220 → 224 | 16 | −0.09357 → +0.04782 | Stop → ` an` (614) |

For Edinburgh use 129 remaining prompt tokens and decode alone. For
Doctor Who use 180 remaining prompt tokens padded to 336 rows with one
emitter. The first six decode steps use (rows, emitters) of (364, 17),
(324, 18), (318, 19), (192, 18), (248, 17), (212, 17), taken from a fresh
instrumented production run. Replaying the final step alone after an
unpadded prefill and solo prior decodes did not elicit the Doctor Who stop
in 72 tested shapes. The earlier KV history matters.

Neither pair crosses the 16-emitter threshold. A fix limited to that
threshold would miss both examples. Investigate shape-dependent owner
projections before changing stop policy. The live quality gate remains
failed; matching fixed shapes does not guarantee matching served answers.

### Which projections flip the stops? (2026-12-18)

At `a829dbc`, the KV-owner **feed-forward projections alone** reproduced
both [narrow-width logit rows](#stop-decisions-at-fixed-widths-2026-12-18)
inside the wider plans. Keep the wider plan and run its usual GEMMs. For
selected calls on the changed step, immediately repeat `cublasGemmEx`
with 136 instead of 137 rows or 220 instead of 224, overwriting only the
leading output rows. The target is first; the excluded rows belong to
independent peers. Keep the staged BF16 inputs, weights, output address,
stream and subsequent operations unchanged. Verify the 217 projection
shapes and compare all 262,144 target logits after teacher forcing.

| Calls repeated at narrow width across 24 owners | Edinburgh margin | Doctor Who margin |
| --- | ---: | ---: |
| None (wide control) | +0.07584 | +0.04782 |
| Attention Q/K/V and output | +0.07584 | +0.04782 |
| Packed and per-layer embedding projections | +0.07584 | +0.04782 |
| Gate only | −0.00150 | +0.04782 |
| Up only | +0.06955 | +0.04782 |
| Down only | +0.07584 | −0.09357 |
| Gate, up and down | −0.06359 | −0.09357 |
| All (also matches narrow control) | −0.06359 | −0.09357 |

Every margin matching a control here also matched its full row byte for
byte. Edinburgh's gate alone changed the winner but did not recover the
narrow row. Doctor Who required no change beyond down. These interventions
measure final outputs, not whether intermediate tensors were identical.

Separately apply the [fixed cuBLASLt selector](#fixed-cublaslt-algorithms-2026-12-12)
only to the two FFN shapes (2,560 ↔ 10,240) on the changed step. Use the
actual row count, not padding or a second GEMM. All nine reference widths
(64, 128, 136, 137, 192, 220, 224, 256, 512) made each narrow/wide pair
byte-identical. But 128 consistently continued both answers, while 64
consistently stopped both. The two cases were selected for observed losses;
do not choose a production algorithm by these answers. No CPU KL, live
quality, recovery or performance qualification for this selective policy.

### Selective FFN policy on independent histories (2026-12-18)

At `5088084` on the RTX 4090, combine full-block attention with the
[fixed selector](#fixed-cublaslt-algorithms-2026-12-12) for every mixed
BF16 GEMM of shape 2,560 ↔ 10,240, not just the step that flipped a stop.
Keep other projections on production dispatch. Use the five distinct
algorithm/tile pairs from the nine reference widths above. Repeat the
older selector's 15 configurations against its three archived FP32 CPU
rows. These histories differ from Edinburgh and Doctor Who; the 15 rows
are not independent questions. Compute raw KL(CPU ‖ CUDA) in FP64.

| FFN selection | CPU winner / 15 | KL < 0.001 / 15 | Worst KL |
| --- | ---: | ---: | ---: |
| Default | 7 | 6 | 0.034402 |
| 64 | 13 | 7 | 0.019272 |
| 128 | 9 | 5 | 0.020747 |
| 136 | 12 | 5 | 0.020104 |
| 192 | 7 | 5 | 0.046310 |
| 256 | 13 | 7 | 0.019272 |

**Zero of five width groups were bit-identical under any selective
policy.** Each of the four stop comparisons produced two distinct rows;
the five-width prefix control produced four. Fixing the FFN shapes alone
was insufficient even though it resolved the two targeted flips.

Time the two policies with the most CPU wins on the recorded mixed plans.
Run fresh processes in table order and then reverse. Keep feeding recorded
tokens after disagreements; times are diagnostics, not equivalent serving
results. Sum 359 mixed steps per pass through greedy readback.

| Attention / FFN | Forward / reverse (s) | Changed IDs / 5,089 |
| --- | ---: | ---: |
| Production / default | 9.901 / 9.910 | 0 |
| Full block / default | 9.255 / 9.246 | 0 |
| Full block / 64 | 10.127 / 10.120 | 2 |
| Full block / 256 | 9.602 / 9.595 | 2 |

Both fixed policies changed step 2810 request 1245 (236788 → 236746)
and step 2865 request 1311 (236764 → 106). They matched each other on
all 125 checked logit rows, but not production. Full-block attention alone
matched production on those rows and saved 6.6% of mixed time. Neither
combined policy advances to live quality or recovery testing. The earlier
live losses still block promotion of attention alone.

### Owner projection casts and cuBLAS (2026-12-13)

At `6c29969`, replay the [same 417 plans](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
with direct CUDA event timing. On all 359 mixed steps, verify the first
217 projections against the model's ordered shapes: one packed per-layer
embedding projection, then nine projections per KV owner. Each used one
FP32-to-BF16 activation tile and one successful `cublasGemmEx` call. Run
two passes with a midpoint event immediately after each cast, bracketed by
two control passes timing each cast and GEMM together. Check every sampled
ID and all 5,089 full logit rows against the preceding attention replay.
All matched exactly.

| Input → output features | Calls/step | Control ms | Cast ms | GEMM ms |
| --- | ---: | ---: | ---: | ---: |
| 2,560 → 10,240 (gate and up) | 48 | 5.595 | 0.216 | 5.432 |
| 10,240 → 2,560 (down) | 24 | 2.896 | 0.190 | 2.734 |
| 2,560 → 2,048 | 20 | 0.640 | 0.084 | 0.581 |
| 2,560 → 512 | 40 | 0.615 | 0.167 | 0.499 |
| 2,048 → 2,560 | 20 | 0.611 | 0.079 | 0.554 |
| Remaining six shapes | 65 | 1.260 | 0.242 | 1.096 |
| All owner projections | 217 | 11.617 | 0.977 | 10.896 |

Times are means per mixed step, not per call. The midpoint increased the
measured total by 0.256 ms (11.617 → 11.873 ms), so the cast and GEMM
columns do not sum to the control. Without the midpoint, feed-forward
projections accounted for 73% of owner projection time: 7.014 of 9.763 ms
with one prefill and 11.431 of 15.311 ms with two.

For a separate wall-time screen, reuse the staged Q input for K and V
and the gate input for up, eliminating 72 casts per mixed step without
changing GEMM shapes. The disposable probe relied on this model's fixed
projection order and checked matching input addresses and dimensions.
Address equality alone would not prove that a scratch buffer was unchanged
in a general backend.

Run original, reuse, reuse, original in fresh processes with normal dispatch
and no timing events. Compare every sampled ID and FP32 logit row outside
the runner timer. All matched. Mean summed mixed time fell from 9.940 to
9.859 s (0.225 ms per step, 0.81%). The cast intervals for those 72 calls
had averaged 0.316 ms with midpoint events. Reuse missed the 3% screen;
no endpoint, CPU parity or recovery qualification followed.

### Joint gate and up projection (2026-12-13)

At `b023a90`, replay the [same 417 plans](#mixed-step-replay-at-48-offers-per-second-2026-12-13)
on the RTX 4090. In each of the 24 KV-owner layers, replace the two
2,560 → 10,240 projections with one 2,560 → 20,480 cuBLAS call. Stack
the BF16 weights gate first, cast the shared input once and feed the
packed FP32 rows to the existing GeGLU kernel. Write its result into the
original gate buffer. Keep the down projection, sharing layers and
decode-only dispatch unchanged. The disposable probe retained the original
weights, adding 2,400 MiB of packed weights and a 50 MiB output buffer.
Packing occurred on the excluded warmup plan.

Run separate, joint, joint, separate in fresh processes with normal
dispatch. Sum runner times through greedy readback over the 359 mixed
steps and average each pair. Download all logits outside the timer.
Repeat that order separately with direct CUDA events for attribution.

| Path | Mixed runner total, s | Gate/up incl. cast, ms/step | GeGLU, ms/step |
| --- | ---: | ---: | ---: |
| Separate | 9.951 | 5.593 | 0.372 |
| Joint | 9.946 | 5.492 | 0.409 |

The measured 0.05% runner reduction was smaller than the repeat spreads
(0.14% and 0.17%) and missed the 3% screen. The extra GeGLU time offset
part of the projection saving. Event deltas are not wall-time savings.

Both original runs matched the archived full rows. The joint runs matched
each other but changed 4,896 of 5,089 rows versus the original. One greedy
decision changed: at step 3047, request 1552 chose 13581 instead of
end-of-turn (106). The replay kept the recorded history, so this measures
neither free-running answer quality nor the effect of the final step alone.
Do not promote. No live endpoint, CPU parity or recovery gates were run
for this candidate.

### Reproduce the sweep

Use the [server commands below](#reproduce-the-c32-screen), including the
SGLang tokenizer override. Start each engine fresh, issue the same unrelated
Paris smoke request, then run the client once per process with a new output
directory. Use Python 3.12 with `tokenizers==0.23.3` and the original pinned
checkpoint's `tokenizer.json` for every engine.

```sh
# Run from benchmarks/; set ENGINE to ribn, vllm or sglang for collection.
python gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" "$OUT/$ENGINE" \
  --capture-port 18000
# Reaudit both raw ledgers offline, including every planned question.
python gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" "$OUT/ribn" \
  --baseline "$OUT/vllm"
```

The client verifies the SQuAD v1.1 dev and tokenizer hashes, takes the first
question per paragraph, orders by SHA-256 of the question ID and skips
prompts over 960 tokens. It offers 128 warmup questions at 48/s, then four
separate cohorts of 480 at 16, 32, 48 and 64/s in that order, draining each
before the next. No paragraph is selected twice. Engines may still reuse a
common instruction prefix. Greedy completions stop at EOS or 64 tokens.

Compare engines **within** each cohort. Prompt and answer lengths vary
between rates; these 7.5–30 second schedules do not establish sustainable
capacity. The client verifies returned prompt counts, not the token IDs the
server ran. It scores whole answers against human aliases. A quality pass
requires complete paired coverage and no individual exact-match or token-F1
loss. A comparison over just the common completions cannot pass if either
engine missed a request.

## Backlog results (2026-12-12)

On the first pass through 128 frozen questions, moving the KV-sharing tail
from all prompt rows to just emitters raised Ribn throughput from 42.70 to
54.47 requests/s and cut median inter-token latency from 45.25 to 33.48 ms.
The immediate repeat improved less (92.12 to 94.57 requests/s). Those runs
used `7c2d068` and `47492c6`, respectively. Each completed all requests with
no per-question exact-match or token-F1 losses against its corresponding
vLLM pass. This is a sample check, not general quality equivalence.

The second round measured joint latency objectives. Goodput counts only
requests with TTFT ≤500 ms, ITL ≤50 ms and last content ≤1,000 ms, divided
by the measured profiling interval. TTFT and ITL below are client medians.

| Engine | Pass | Requests/s | Good/s | Met / 128 | TTFT ms | ITL ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ribn `7c2d068` | First | 43.25 | 25.34 | 75 | 135.31 | 44.31 |
| Ribn `47492c6` | First | 55.15 | 50.41 | 117 | 92.33 | 33.29 |
| vLLM 0.34.0 | First | 60.54 | 58.18 | 123 | 116.58 | 29.59 |
| SGLang 1.0.0 | First | 50.21 | 41.58 | 106 | 114.61 | 34.04 |
| Ribn `7c2d068` | Repeat | 91.11 | 90.39 | 127 | 47.49 | 19.05 |
| Ribn `47492c6` | Repeat | 94.70 | 93.96 | 127 | 44.18 | 18.33 |
| vLLM 0.34.0 | Repeat | 104.87 | 104.05 | 127 | 62.04 | 14.61 |
| SGLang 1.0.0 | Repeat | 55.21 | 44.00 | 102 | 90.58 | 33.28 |

Both Ribn builds generated 1,224 tokens per pass in this round. The tail
change raised first-pass throughput 28% but nearly doubled goodput because
42 more requests met all three objectives. Repeat goodput rose 4%.
Optimized Ribn reached 87% of vLLM goodput on first exposure and 90% on repeat,
with lower median first-token latency but slower subsequent tokens.
First-pass p95 TTFT was 374 vs 370 ms and p95 ITL 48.2 vs 42.6 ms.
All three engines completed 128/128 with 26,421 prompt tokens per pass.
Against vLLM, Ribn had no per-question losses on either pass. SGLang had
one loss (`56f82454…`) and one gain on first exposure, no losses on repeat.
The first-pass SGLang timing therefore lacks a matching quality pass.

The comparison is sensitive to startup and JIT activity: in the earlier round, vLLM recorded 46.77
requests/s on first exposure and 106.29 on repeat. SGLang logged a 1.42 s
Triton compile during the first workload and measured 30.99 then 54.75
requests/s. Do not treat either first-pass ordering as a steady-state ranking.

## What changed

The 16-token cold-start fixture still expected a continuation from before the
Gemma correctness fixes. Both CUDA launch modes and the live CPU reference
now start with `507, 236743, 478`. The [live parity test](../crates/ribn-cuda/tests/real_model_parity.rs)
checks the shared fixture so the [cold test](../crates/ribn-cuda/tests/cold_start_parity.rs)
can run immediately after construction without a CPU pass masking timing bugs.

There was also a real numerical regression at `3c18397`: both modes agreed
on greedy tokens but failed the second step's raw-logit KL gate (0.001166
against 0.001). At `7c2d068` the small batched GEMV path keeps FP32 inputs
through 16 rows instead of rounding them to BF16 for cuBLAS. Step-two KL
fell to 0.000347. This control doesn't qualify every larger cuBLAS shape.

Gemma E4B has 24 KV-writing layers followed by 18 layers that read earlier
layers' KV. The optimized path moves emitting rows to the front before
embedding, retaining sequence IDs and absolute positions. It runs the last
18 layers only for those rows. No device gather is needed. Changing row
counts can change the selected linear kernel, so compare logits and served
answers rather than assuming bit identity.

At `47492c6`, CUDA passed seven synthetic tests and the cold-start and
eight-step live parity gates with graphs enabled and disabled. Metal passed
four synthetic tests and eight steps against the CPU reference. After the
second CUDA serving round, three clients disconnected after first content.
All three cancellations registered; active, queued and pending-free counts
returned to zero. Free plus prefix-cached pages accounted for all 28,672
pages after each disconnect. A follow-up request answered correctly.

## Reproduce the c32 screen

Use the [pinned checkpoint](gemma4-reference/model.toml) and a separate
[AIPerf 0.13.0 environment](README.md). The 2026-12-12 runs used one RTX
4090 (24,564 MiB), driver 620.85.02, NVCC 13.4.92, release Ribn with CUDA,
and separate Python 3.12 environments. Start one server at a time:

```sh
ribn serve "$MODEL" --bind 127.0.0.1:18000 --model-name gemma \
  --max-concurrency 32 --max-model-len 1024

VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$MODEL" --host 127.0.0.1 --port 18000 \
  --served-model-name gemma --max-model-len 1024 --max-num-seqs 32 \
  --dtype bfloat16 --language-model-only --kv-cache-memory-bytes 3221225472 \
  --max-num-batched-tokens 1024

sglang serve --model-path "$MODEL" --tokenizer-path "$TOKENIZER" \
  --host 127.0.0.1 --port 18000 --served-model-name gemma --context-length 1024 \
  --max-running-requests 32 --dtype bfloat16 --language-model-only
```

vLLM 0.34.0's automatic KV sizing returned zero blocks after warmup here;
the explicit 3 GiB budget worked. For SGLang 1.0.0, copy the snapshot's
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
and `processor_config.json` into a separate tokenizer directory. Set
`add_bos_token` to `false` in the copied `tokenizer_config.json`. The frozen
prompts already contain BOS. SGLang's `get_tokenizer` matched 0/128 frozen
ID lists before this change (two initial `2` IDs), 128/128 afterward.
This checks the tokenizer, not an attestation of the server's internal IDs.

Use `gemma4_endpoint_quality.py prepare` with SQuAD v1.1 dev and the frozen
128 cases. Verify `schedule.jsonl` SHA-256
`db10bf4c58c8c7c339b6d3109d11404c8ff9398c1f428a8c12a3c5764a7da591`.
Use [the manifest template](manifest.example.toml) with model ID `gemma`,
`dtype = "bf16"`, `quantization = "none"`, streaming completions, seed 42,
greedy sampling and EOS enabled. Replace the workload and set the objectives:

```toml
[workload]
kind = "fixed_schedule"
trace_file = "schedule.jsonl"
output_tokens_mean = 64
output_tokens_stddev = 0
request_count = 128
warmup_requests = 0
max_concurrency = 32
request_timeout_seconds = 120

[slo]
ttft_ms = 500.0
itl_ms = 50.0
last_content_ms = 1000.0
```

After `/v1/models` responds, issue one unrelated greedy completion (capital
of France, cap 16). Run `endpoint.py run` twice against that process with
separate output directories. Compare first pass to first pass and repeat
to repeat with `gemma4_endpoint_quality.py compare`. Never pool them:
the second pass reuses the same prompts. All trace timestamps are zero;
this measures a finite backlog under a concurrency cap, not sustained
open-loop capacity. ITL is the client content interval divided by the
remaining output token count, not the worst token gap. Last content excludes
terminal stream delivery.
