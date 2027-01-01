# Packed Qwen4: where the reference engines differ

This audit compares Ribn `67084f7` with the paths available to the
[plain chat comparison](qwen4-qualification.md#seppia-chat-comparison)
on the RTX 4090. The [original Ribn runs](qwen4-qualification.md#grouped-expert-prefill)
and [updated measurements](#shared-expert-prefill-at-32-rows) used the same client,
not a simultaneous rerun of the other engines.
Use the 225-token prompt for prefill and the 42-token counting prompt
for decode. The short matching answers are latency controls, not proof
of identical prompt IDs or equivalent model quality.

| Warm process medians | First text, 225 tokens | Time per subsequent token |
| --- | ---: | ---: |
| Ribn `67084f7`, 32-row chunks | 250.81–250.87 ms | 10.31–10.33 ms |
| Ribn after shared expert changes, 32-row chunks | 226.25–226.45 ms | 6.97–6.99 ms |
| Seppia, 32-row chunks, graphs off | 137.00–137.23 ms | 4.48–4.52 ms |
| Seppia, default chunks, graphs off | 31.58–31.77 ms | 4.51–4.54 ms |
| Seppia, default chunks, graphs on | 31.59–31.74 ms | 3.88 ms |

Time per token is 1,000 divided by the reported tokens/s, not the mean
spacing of SSE events. Against the historical fixed-width, graphs-off
control, the updated gaps are about **89 ms before first text** and
**2.5 ms per decode token**.
Separately, changing Seppia's chunk cap saved about 105 ms; enabling
graphs saved about 0.64 ms/token. Neither saving transfers directly to
Ribn. In particular, graphs alone do not explain the decode difference.

## Trace the actual workload

Seppia's `v0.7.0` tag resolves to `ea2a4aa69062453cefc7d5fa1efde0d4d4524f96`.
The measured executable reported that version. This is not a reproducible
build attestation or the older numerical oracle. Its [BUSL source](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/LICENSE)
is a behavioral reference, not code to translate. The process reported
63 graph replays on the counting request and a pinned 10.73 GiB host PLE
table. By contrast, [`moe_mma` and `prefill_gemm_pin`](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/qwen4.cpp#L264-L276)
can be set from layout and policy at initialization. They are not traces
of the kernels used for a particular layer or width.

### Before the first layer

- **Prepare weights once.** The loader can [retile dense weights](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/load.cpp#L1202-L1253)
  and [repack expert banks](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/load.cpp#L2569-L2604).
  These have different storage costs. [Dense tiles](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/kernels/dense/dense.h#L213-L236)
  hold 16 × 32 weights. For aligned Q5_K that costs 192 rather than 176
  bytes per 256 weights; Q6_K costs 224 rather than 210. For Ribn's
  [248,320 × 2,048 vocabulary](../crates/ribn-cuda/src/qwen4/block/decoder.rs)
  that would add 26.52 MiB **if replacing** the original, not if keeping
  both. [Expert tiles](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/kernels/common/s8tc_moe_layout.h#L30-L76)
  instead span 16 × 256. Ribn already [prepares PLE and index projections](../crates/ribn-cuda/src/qwen4/block/projection.rs),
  but its [Q5_K input](../crates/ribn-cuda/kernels/qwen4_block.cuh)
  extracts codes and scales from GGUF blocks during each forward pass.
- **Separate embedding placement from PLE access.** Both use host tables.
  [Ribn](../crates/ribn-cuda/src/qwen4/block/prefix.rs) gathers suffix rows
  on the CPU into pinned staging; the measured reference gathered from
  mapped host memory on the GPU. Its [decode preparation](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L1952-L1981)
  still stages host embeddings and history outside replay. Measure CPU
  gather and transfer separately before committing to pinning the table.

### Through the layers

- **Width selects arithmetic.** After earlier vector paths, [eligible packed
  projections](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L58-L80)
  at 64 or more rows can [convert weights and activations to FP8, run
  GEMM and fall back](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L278-L381).
  This is transient computation, not a resident FP8 checkpoint. Multiple
  [eligible consumers](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L184-L217)
  can share activation quantization, including the [shared expert pair](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L1590-L1609).
  At 32 rows that FP8 path cannot explain the remaining gap. Conversely,
  [widening Ribn's packed path](qwen4-qualification.md#wider-packed-prefill)
  did not test this strategy. Conversion, padding, fewer layer traversals
  and greater expert reuse change together; the 105 ms is not an FP8 estimate.
- **GDN and attention.** The reference can overlap [beta/alpha with QKVZ](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L868-L906)
  and [fuse decode recurrence, gating and output quantization](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L969-L1085).
  Compare against [Ribn's recurrent launches](../crates/ribn-cuda/src/qwen4/block.rs)
  including intermediate writes, not just the input dot. The short cases
  do not exercise [indexed long history](../crates/ribn-cuda/src/qwen4/block/attention.rs);
  optimizing sparse selection cannot close this particular gap.
- **Routing.** The reference's [fused S8TC expert predicate](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/kernels/moe/s8tc.cu#L1022-L1035)
  rejects width one. Do not attribute plain decode performance to it.
  [Ribn groups routes](../crates/ribn-cuda/src/qwen4/routed.rs) only at 32
  rows and keeps direct tails. [vLLM's Apache-2.0 implementation](https://github.com/vllm-project/vllm/blob/2bb0055ea8eb580baa5d77daab5cf565b9c191c7/vllm/model_executor/layers/fused_moe/fused_moe.py#L1918-L1957)
  also considers skipping alignment for sparse assignments, but uses a
  batch-wide heuristic with placement and format exclusions. It is not
  evidence for a particular GGUF tile threshold.

### Returning a token

[Seppia's prompt head](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L2739-L2746)
selects the last row. Subsequent [plain greedy steps](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/spec.cpp#L320-L409)
can return one device-selected ID and still synchronize. Constraints,
modifiers and logprobs matter. A [Q6_K top-1 path](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L1897-L1936)
is distinct from vocabulary pruning. The logs do not identify which head ran.
[llama.cpp (MIT)](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/src/llama-context.cpp#L2665-L2678)
also conditions raw score transfer on sampler needs. Its [packed matrix path](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/ggml/src/ggml-cuda/mmq.cu#L406-L461)
is a useful alternative to FP8, not proof of dispatch in the raw HTTP run.

The [packed runner](../crates/ribn-cuda/src/qwen4/runner.rs) originally
copied 993,280 bytes per emitting row, synchronized, rejected nonfinite
values and sampled on the host. [Device greedy selection](#device-greedy-selection)
now transfers only four bytes for eligible rows. A desktop release probe at `67084f7` timed just the finite check
and `SeqStep::sample_host` with default greedy settings and no mask.
Reuse one 248,320-element FP32 vector generated from seed 1 by wrapping
`u32` multiply-add `(1664525, 1013904223)` per element, cast each state
to FP32. Pass row and sequence through `black_box`, check the winner
against an independent first-maximum scan, time eight groups of 256 calls
and discard the first. Median **0.214 ms** per call (0.214–0.216 ms).
This hot-buffer probe excludes allocation, transfer, waiting and head
execution. It does not bound those costs or estimate the gain from fusion.

## Decode attribution

At `67084f7`, use the release `replay` example with `cuda,step-trace`,
one lane, five alternating long/short pairs spaced 1,500 ms apart from
[matched replay](qwen4-qualification.md#matched-rust-and-http-arrivals).
Discard the first pair. Audit completions, no overlap and complete traces;
select the 36 remaining single-row decode steps per process. Run clean,
probe, probe, clean, then two separate drain controls. All times below
are per-process medians in milliseconds on the RTX 4090.

| Interval | Probe | Drain before copy |
| --- | ---: | ---: |
| Runner wall | 10.638 / 10.643 | 10.626 / 10.672 |
| Host submission through head | 2.377 / 2.210 | 2.160 / 2.203 |
| Extra stream wait before copy | — | 8.109 / 8.123 |
| Host score download call and trailing event | 7.995 / 8.188 | 0.102 / 0.097 |
| Final stream wait | 0.004 / 0.004 | 0.003 / 0.003 |
| Host validation and selection | 0.265 / 0.246 | 0.243 / 0.231 |
| Stream start → head entry | 8.97 / 8.98 | 8.97 / 9.04 |
| Stream head entry → head exit | 1.29 / 1.29 | 1.29 / 1.29 |
| Stream head exit → download end | 0.10 / 0.10 | 0.10 / 0.10 |

Clean runner medians were 10.590 and 10.644 ms. Record timing-enabled
CUDA events on the runner stream before dispatch, at `Blocks::head`
entry, after decoder enqueue and after `clone_dtoh`. Read them after
completion. Use host `Instant` boundaries around those calls and the
existing synchronization and sampling. The drain control synchronizes
immediately before `clone_dtoh`. Do not use these head labels for
non-emitting chunks, which skip the head.

The apparent 8 ms download moved into the extra wait. It was outstanding
work, not 8 ms of transfer. Host submission overlaps device work; stream
intervals can contain launch gaps. Neither interval isolates graph savings.
Even removing the entire head, copy and host selection would leave about
9 ms before the head versus 4.5 ms for the reference's **whole** eager
step. Prioritize the body over a sampling-only change.

For new implementation work, [Seppia v0.8.0's greedy entry](https://github.com/sfumato-ai/seppia/blob/348968139be8211ce9c1a151b4c6069526f70e2e/src/models/qwen4/spec.cpp#L130-L161)
selects the graph by head and history mode, gates replay on PLE placement
and retains device argmax for the dense fallback. Its [fused expert check](https://github.com/sfumato-ai/seppia/blob/348968139be8211ce9c1a151b4c6069526f70e2e/src/kernels/moe/s8tc_down.cu#L462-L477)
still excludes width one. These are source observations, not v0.8.0 timings.

## Decode after Q5 preparation

At `293d410` repeat the RTX 4090 one-lane count chat four times per
release process in clean, instrumented, instrumented, clean order. Drop
the first request. Place timing events around `launch!` calls and direct
routed and shared expert launches, sum elapsed times by label per step,
then take medians over 378 single-row decode steps. The largest labeled
intervals were the shared GDN/attention output projection (1.294 ms),
branch and head down projection (1.291 ms) and vocabulary (1.241 ms).
Unattributed intervals totaled a median 1.732 ms. Instrumentation reduced
105 tokens/s to 76–77, so these are screening measurements, not additive
estimates of uninstrumented savings. Confirm with clean endpoint runs.

### Parallel branch reduction

For the short Q8 branch down projection, keep 16 splits per output and
four ordered FMA chains per split. Assign one block per output instead
of one half-warp. Test one, two and four lanes per integer dot, preserving
both FP32 reduction trees. The head has 256 outputs; each block mixer
has 260. In forward then reverse order, clean count decode rose from
105 tokens/s to 113–114, 114–115 and about 115 respectively. Use four
lanes to share the unsplit path's integer dot; the two fastest results
are too close to rank confidently.

Repeat all four [chat controls](qwen4_chat_compare.py) six times per fresh
server, baseline, final, final, baseline. Drop the first round and report
process medians. Count decode rose from 104.92 / 105.46 to 113.92 / 114.80
tokens/s. Delivery TTFT was 239.57 / 239.33 vs 239.08 / 238.53 ms. The
18-prompt full-logit hash, greedy, dense continuation including paired
decode, sparse prefill and wide decoder checks passed. No new persistent
buffers or change to serving policy.

### Warp per short output projection

At `9a98fd2` the output projection shared by attention and GDN still
assigned four threads to each output. Use one warp instead, one half-warp
per 64-group half. Each quartet computes the same integer dot as the
branch reduction, preserving each chain's 16 ordered FMAs and the pairwise
sum before BF16 rounding. The MMA prefill path is unchanged.

Repeat the preceding release checks and chat order. Count decode rose
from 114.63 / 114.28 to 124.79 / 125.60 tokens/s, with 225-token TTFT
238.44 / 238.72 vs 237.96 / 237.48 ms. The full-logit hash and all four
decoder checks passed. These are endpoint measurements, not isolated
kernel timings or a fresh external comparison.

### Warp per vocabulary score

At `9e0b8fa` each vocabulary score used four threads. Keep the four
interleaved accumulation chains and final lane order, but test two, four
and eight threads per chain. In the same forward/reverse count screen,
decode rose from about 125 to 128, 133 and 136 tokens/s respectively.
With eight, each lane handles four Q6_K codes. Reduce two independent
16-element integer dots before applying their binary16-rounded scales.
No change to the full FP32 score download or host selection.

In the four-chat repeat, count decode rose from 124.99 / 124.67 to
136.44 / 137.89 tokens/s. Delivery TTFT was 237.95 / 238.10 vs 237.42 /
236.91 ms. The 18-prompt logit hash, four decoder checks, CUDA contract
and seven synthetic parity tests passed. Repeat the [pressure protocol](qwen4-qualification.md#wide-http-pressure-recovery)
at 32 rows in lane order 1, 2, 2, 1. All 12 waves passed overlap, disconnect,
replacement and drain checks. At 100 and 80 ms every train completed all
24 offers. At 60 ms one lane completed 21 twice, two lanes 23 then 24.
Every train completed all five long offers and every completion met both
deadlines. Peer gaps remained larger with two lanes (38.8–41.4 vs 7.1–7.5
ms). Keep the one-lane default.

### Combined decode result

At `bbade9c` the Q4_K expert down projection launched a 16-thread block
per output. Group eight independent outputs in one 128-thread block, with
a full participation mask and shuffle width 16. Keep scalar BF16 products
and sums. In the forward/reverse count screen, medians rose from 137–138
to 142 tokens/s. Explicit BF16 pairs reached 129–131 at 16 threads and
138 at 128 threads. Increasing gate/up block size too gave no clear
additional benefit. Compare layer tags and all eight rank outputs before
reduction for 63 count decode steps × 40 layers: all 82,577,880 bytes
matched the 16-thread control.

Repeat the four-chat protocol against `293d410` **before all four changes**.
Decode rose from 105.40 / 104.86 to 141.69 / 140.82 tokens/s (about 34%).
Delivery TTFT moved from 239.50 / 239.76 to 237.15 / 237.49 ms. The
18-prompt hash, greedy, dense continuation, sparse prefill, wide decoder,
CUDA contract and seven parity checks passed. All four `qwen4_engine`
tests passed. Five [direct pressure cycles](qwen4-qualification.md#pressure-recovery)
sampled 19,466 MiB each and returned all 2,700 pages, with peer p95 gaps
41.78–41.81 ms versus 9.80 ms alone.

All 12 HTTP waves again passed overlap, cancellation and drain checks.
At 100 and 80 ms all 24 train offers completed. At 60 ms two lanes
completed 24 twice; one lane completed 21 twice but only three then four
of the five long offers. Every completion met both deadlines. The two-lane
peer still paused for 38.5–41.0 ms versus 6.9–7.1 ms with one lane. These
periodic arrivals do not establish a general capacity or fairness ranking.

## Shared expert prefill at 32 rows

At `df7a046` profile the 225-token delivery chat with the same launch
events as the decode screen, labeling grouped gate and down kernels
separately. Run six requests per process and discard the first. Across
70 non-emitting 32-row steps, median stream time was 35.60 ms. Grouped
gate tiles took 4.19 ms, unsplit branch down 3.38, GDN input 3.07,
output 2.86, shared gate/up 2.84 and single-route gate/up 2.82.
Instrumentation raised TTFT from 237 to 269 ms; use clean comparisons
to select changes.

Reusing the attention Q8 integer MMA tile for unsplit shared expert
gate/up and down gave 234.20 / 233.34 ms. Instead reuse the branch
projection's four-lane integer dot per ordered FP32 chain. In forward
then reverse order the control took 236.79 / 236.80 ms, changing only
unsplit gate/up gave 227.44 / 227.87, down alone 236.15 / 235.79 and
both 226.30 / 226.82. Keep both. Short split gate/up remains unchanged;
shared down also uses the new schedule on decode.

Repeat the four-chat baseline, candidate, candidate, baseline protocol.
Process medians after one warmup round and five measured rounds:

| Metric | Baseline | Shared integer dots |
| --- | ---: | ---: |
| Count 42 TTFT, ms | 52.92 / 53.03 | 50.61 / 50.70 |
| Equipment 92 TTFT, ms | 101.10 / 101.28 | 96.74 / 96.80 |
| Workshop 141 TTFT, ms | 153.44 / 153.47 | 146.64 / 146.76 |
| Delivery 225 TTFT, ms | 236.84 / 236.83 | 226.45 / 226.25 |
| Count decode, tokens/s | 142.39 / 142.29 | 143.14 / 143.57 |

The 18-prompt full-logit hash, four decoder checks, CUDA contract and
seven parity tests passed. All 12 HTTP pressure waves passed overlap,
cancellation and drain checks. At 100 and 80 ms all 24 train offers
completed. At 60 ms two lanes completed all 24 twice; one lane completed
21 twice, including only two of five long offers each time. All completions
met both deadlines. The one-lane total hides a different admitted mix
from the preceding runs; this is not evidence of improved fairness.

## Full-span dense FP8 and expert grouping

At `43bf542` compare disposable one-lane RTX 4090 builds on the same
packed checkpoint. Set `CHUNK` to 32, 64 or 224. For 224, extend the
routed and MoE allocation limits and specialize the existing 64-row
transient FP8 path at 224 instead: change the prepared Lt row count,
activation and scale storage, projection views and row grids together.
Keep the 32-row recurrent tiles. The 225-token delivery prompt now takes
one full pass and a single-token tail, like the 32-row control. This
is not a native FP8 checkpoint or a general variable-width dispatch.

Run `qwen4_chat_compare.trial` with a 32-token limit and check the
complete stopped answer instead of enforcing a one-token length stop.
Use six serial requests per fresh process, discard the first and report
median time to first nonempty content, including whitespace. Reverse
process order on the second pass. All 36 responses were exactly `Friday`.

| Rows | Expert plan | TTFT, ms |
| ---: | --- | ---: |
| 32 | baseline | 227.24 / 227.04 |
| 64 | two groups in one CTA | 165.36 / 165.58 |
| 224 | seven independent 32-row CTAs | 130.71 / 130.70 |

For the split plan, give each CTA a separate plan in output scratch.
Store absolute slots; map each consumer's grid Y to a group and local
job (256 singles or 85 tiles per group). Then compare against one
histogram over all 1,792 routes. Each of 256 threads atomically ranks
seven slots by expert in shared memory. Prefix the 256 counts, scatter
original slots by rank and issue tiles of eight, leaving tails of one
or two to direct kernels. Reserve 1,792 singles and 597 tiles. Keep
rank-indexed output and the original ordered reduction. Partial chunks
use direct experts in this histogram build.

In split, histogram, histogram, split order, **117.24 / 116.91 ms**
for the histogram beat 130.04 / 130.31 ms split. A trailing baseline
control took 226.39 ms. Unlike the earlier 64-row grouping comparison,
this changes the planner as well as group size. Do not attribute the
win to job count alone.

- After each timed series replace Friday with each other weekday once.
  All 30 substitutions stayed at 225 tokens and answered correctly after
  trimming whitespace. Leading spaces differed across widths.
- Separately generate 12 two-field retrieval questions with Python
  `Random(918)`. Each round shuffle a fresh list `Ada Ben Cam Dan Eve Fay
  Gus Hal Ivy Jay Kim Leo May Ned Oli Pam`, assigning each name an old and
  new locker via two `randrange(100,1000)` draws. Ask for positions `i`
  and `15-i` in that order, old on even zero-based rounds and new on odd
  rounds. Both builds returned 12/12 ordered comma-separated pairs after
  removing spaces. Median TTFT across all 12 requests (341 tokens each,
  one process per build, control first) was 373.65 versus 226.06 ms.

This is a latency and extraction screen, not a serving promotion. Check
fixed-history scores, broader answers, expert scatter against direct
execution, workspace bounds and two-lane pauses and cancellation before
selecting a wider schedule. In particular a single 224-row pass removes
six scheduling opportunities relative to seven 32-row passes.

### Exact active widths through 256

The decoder now prepares exact active FP8 shapes from 64 rows through
capacity, without padding. At capacity 256 the dense decoder requests
218,447,364 device (including the later replay position) and 2,105,344 pinned bytes, excluding model weights
and request state. These are payload bounds, not measured VRAM peaks.
On the RTX 4090 run the native `wide_decoder` and
`wide_capacity_independence` tests with the same shards and captures as
the [64-row control](qwen4-qualification.md#native-64-row-dense-fp8).
Both 64- and 256-capacity bindings matched the independent 64-row capture
and three continuation steps. At 256, 65, 225, 141 and 63 active rows,
all finite logits on a reused 256-capacity workspace matched a fresh
exact-capacity binding at the same active width. This checks reuse, not
quality against a different arithmetic schedule.

In a disposable build change only `CHUNK` to 256. Cycle equipment,
workshop and delivery six times in one fresh process with a 32-token
limit. All complete texts were `Green`, `garden` and `Friday`; after
one warmup cycle median TTFT was 58.18, 79.32 and 114.13 ms respectively.

Repeat the [pressure waves](qwen4-qualification.md#wide-http-pressure-recovery)
with the raw 192-token delivery IDs instead of the synthetic long offer.
Require ` Friday` including the initial space in both the client and
replay audit. Run 32 then 256 at one lane, then at two lanes, then
reverse the process and interval orders. All 24 waves passed overlap,
disconnect ordering, survivor, replacement and logical page recovery.
Both widths completed all 24 train offers at 100 and 80 ms. At 60 ms:

| Lanes | Completed at either width | Long completed, 32 / 256 |
| ---: | ---: | ---: |
| 1 | 20 | 2 / 3 |
| 2 | 22 | 5 / 5 |

Both repetitions agreed and all completions met both deadlines. The
largest two-lane peer gaps ranged from 99.9–100.7 ms at 32 and
99.8–100.6 ms at 256 (rounded). Matching this pause is not a low-latency
guarantee. The [current serving schedule](qwen4-qualification.md#current-serving-schedule)
uses 256; broader fixed-history quality and longer mixed-load checks
remain open.

## Decode replay on the RTX 4090

At `3af60cf` separate host submission from completed work before changing
execution ownership. These are disposable release builds, not enabled paths.

### Fixed-position control

Prepare two dense histories from IDs `100 + (197*i + i/19) % 30000`
(integer division), using 256-row chunks. Stage token 760 once. Capture
from the embedding fan-out after upload through the vocabulary head.
Before each repeat restore the GDN matrices and convolution histories,
PLE history and suffix, and position from the untouched history. The KV
prefix stays immutable and the next append overwrites the same slot.
Clear logits and synchronize before starting the host clock. Record
submission, then synchronize for completion. Outside timing, compare
every FP32 score bitwise with a normal eager step at that position.

Capturing the entire call failed with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`.
Starting after host staging with cudarc event tracking still on failed
with `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`. In the single-stream probe
only, disable tracking before allocation. Instantiate and upload once
per position, then run eager, replay, replay, eager 11 times. Discard the
first quartet. Run tracked eager separately for 44 calls, dropping four.
All compared rows matched. Median submission / completion in ms:

| Prior tokens | Tracked eager | Untracked eager | Untracked replay |
| ---: | ---: | ---: | ---: |
| 42 | 2.044 / 6.499 | 0.913 / 6.343 | 0.003 / 5.616 |
| 225 | 2.043 / 7.162 | 0.917 / 6.983 | 0.003 / 6.267 |
| 512 | 2.030 / 6.776 | 0.918 / 6.610 | 0.003 / 5.884 |
| 1,536 | 2.029 / 7.530 | 0.939 / 7.364 | 0.004 / 6.638 |

Capture through synchronized upload cost 1.23–2.85 ms. Replay saved
0.72–0.73 ms over untracked eager, not the full host submission time.
Fixed positions do not establish correct execution across steps.

### Changing positions over HTTP

For a single dense lane leave the first four layers eager. In the first
attention preparation write the current KV position to one device scalar.
Later rotary and short attention kernels read that position and its
inclusive key count. Capture the remaining 36 layers and head on the
first emitting single-token step through 256 visible keys. Keep the
graph with that request's history; launch it on the same stream with
fixed branch and logit addresses. Run longer attention eagerly. Keep
full score download, finite checks, host sampling and synchronization.

Run the count case in `qwen4_chat_compare.py` six times per fresh server,
discard the first and check the complete 64-token text. Include graph setup in request
time. Run untracked, replay, unchanged, then reverse. Process medians:

| Single lane | TTFT, ms | Decode, tokens/s | Completion, ms |
| --- | ---: | ---: | ---: |
| Unchanged | 47.23 / 47.22 | 142.81 / 143.59 | 488.39 / 485.90 |
| Untracked eager | 47.00 / 46.92 | 146.45 / 147.16 | 477.19 / 475.00 |
| Untracked replay | 47.39 / 47.59 | 164.26 / 164.35 | 430.94 / 430.79 |

A separate instrumented comparison used the same synthetic ID formula
with (prompt, output cap) pairs (1,10), (42,64), (225,48), (255,8),
(256,9), (257,7), (512,12), (1536,10), (42,64). A scratch baseline
process crashed before emitting scores after restoring an archive over
a prior kernel build. Rebuild both the CUDA module and host bindings
before comparing; do not reuse artifacts across kernel ABI changes.
The rebuilt runs matched all 232 emitted vocabulary rows byte for byte
(SHA-256 `98d716781f2bd6ac8b5b8dd3b140ee248f2c239cd05747375b290e53f1e1f3f1`).

This justifies a replay implementation, not a global change to event
tracking. Bind replay to an exclusive stream and stable buffers. Account
for graph memory, handle failed capture and retirement, and test cancellation,
slot replacement and independent histories before enabling it. This probe
neither replays paired or indexed decode nor reaches 200 tokens/s.

### Integrated single-lane replay

At `360caaf` the [runner](../crates/ribn-cuda/src/qwen4/runner.rs) used one
request-local graph for single-lane dense decode through 256 visible
keys. Only this binding disables cudarc dependency tracking, before
allocation on its private stream. Position zero retires the old graph
before resetting history, even when the new prompt is a single token.
The first ineligible step drops the graph. Paired and indexed bindings
stay eager. Driver storage is separate from the four-byte position
charged to the decoder workspace.

Repeat the count protocol above against `86d26cc` in eager, replay,
replay, eager order. Six requests per process, discard one. Medians:

| Metric | Eager | Replay |
| --- | ---: | ---: |
| Decode, tokens/s | 142.67 / 143.60 | 164.10 / 164.59 |
| TTFT, ms | 47.48 / 47.19 | 47.79 / 47.39 |
| Completion, ms | 489.02 / 485.90 | 431.79 / 430.23 |

Sample process GPU memory with `nvidia-smi` at readiness, after the six
count requests and after another 16 one-token prompts (IDs 760–775,
eight outputs each). Both builds started at 19,306 MiB. Eager reported
19,402 MiB at both later samples, replay 19,410 MiB. The 8 MiB difference
is a process observation, not a graph allocation limit or peak.

The instrumented build matched the 232-row hash above. The native
`replay_matches_eager_at_attention_boundary` test compares every score
bit for five decode steps after 253 prompt tokens, including the switch
to split attention. The independent wide capture, four engine tests,
CUDA contract and seven parity checks passed. The single-lane engine
test drops a stream after four tokens and checks a fresh one-token
prompt against a subsequent restart. It drained all 1,330 pages. The
one-lane mixed HTTP wave passed overlap and cancellation ordering and
all 24 train offers at 300 ms met both deadlines.

### Replay across growing histories

On `360caaf`, bracket decoder enqueue with CUDA events and time the
runner through synchronization, finite checking and greedy sampling
with the host clock. Use the HTTP protocol below. Across two instrumented
processes, median stream intervals were 5.73–5.74 ms at prior positions
43–104, 6.76–6.77 ms at 512–574 and 7.55–7.56 ms at 1536–1598.
Submission rose from 0.18–0.19 ms to 1.01–1.02 ms after the switch to
eager split attention. It overlaps the stream interval; don't add them.
Synchronization completed about 0.10 ms beyond the stream interval;
finite checking and greedy selection together cost about 0.24 ms.
Even eliminating all three would not reach 5 ms per short token.

Split attention already derives its work from the visible key count
within a fixed grid. Read the same device position as short attention
and replace the graph once at key 257 rather than reverting to eager
submission. Compare uninstrumented builds in old/new/new/old order.
Stream greedy raw completions of 64 tokens, with prompt ID at zero-based
index `i` equal to `100 + (197*i + i//19) % 30000`. Warm at 42, then
run lengths 42, 225, 512, 1536 and the reverse. Each cell is the range
of four request means in ms (first text to final event, 63 intervals).

| Prompt | Short-only replay | Both reductions |
| ---: | ---: | ---: |
| 42 | 6.066–6.117 | 6.067–6.094 |
| 225 | 6.607–6.779 | 6.315–6.347 |
| 512 | 7.043–7.095 | 6.478–6.492 |
| 1536 | 7.841–8.028 | 7.336–7.355 |

All texts matched. All four processes reported 19,306 MiB at readiness
and 19,410 MiB after the sequence, not a peak measurement. The separate
232-row score hash still matched. The boundary test now checks six steps
against eager execution, including split capture and two split replays.
The wide capture and all four engine tests passed.

### Parallel dense attention splits

At `885a2e0`, instrument the first thread of block zero in Qwen4 kernels
with CUDA `%globaltimer`. Accumulate start-to-next-start intervals by
kernel within each step, exclude the vocabulary-to-next-step gap and
print every eighth sample. Repeat the raw protocol above without 225.
Instrumentation raised the warm 42-token mean gap from about 6.09 to
6.48 ms. Use these intervals to rank candidates, **not** as exact kernel
durations or occupancy measurements. They include dispatch gaps, and
block zero need not start first. The terminal vocabulary isn't ranked.

At 42, median per-step totals included 654 µs for GDN input, 617 µs
for routed gate/up, 550 µs for GDN/attention output and 544 µs across
quantization calls. These changed little with length. Attention rose
from 167 µs (short) to 587 µs at 512 and 1,400 µs at 1,536 (split).

The old dense split CTA assigned up to four splits to each warp.
Instead issue eight four-warp CTAs per head, then merge on the same
stream in the original order. Reuse idle GEMM scratch. Sparse attention
still uses shared memory and a single CTA per head. Repeat the full
[unmodified HTTP protocol](#replay-across-growing-histories) without
instrumentation. Range of four request means, ms per token:

| Prompt | One CTA per head | Parallel splits |
| ---: | ---: | ---: |
| 42 | 6.085–6.235 | 6.075–6.132 |
| 225 | 6.368–6.550 | 6.248–6.289 |
| 512 | 6.498–6.738 | 6.145–6.179 |
| 1536 | 7.360–7.602 | 6.337–6.350 |

All texts and the separate 232-row score hash matched. All processes
reported 19,306 MiB at readiness and 19,410 MiB after the sequence.
Native dense continuation (including unequal paired histories), greedy,
sparse prefill, replay boundary, wide decoder and four engine tests
passed. This closes most of the measured length penalty, not the
short-context gap.

### Branch preparation and single-row mixing

At `cb97d08`, each of 80 layer mixers and the final head launched
normalization followed by Q8 quantization. Keep the BF16 write for the
later gate, but let each quartet quantize its 32 rounded values directly.
The PLE calls still need only BF16 and keep a separate kernel entry.
For a single row, give one warp to each channel, eight lanes per Q6_K
branch. Reuse the vocabulary integer dot helper and retain the ordered
FP32 accumulation and pairwise branch sum. Multiple rows still use MMA.
Neither change needs additional storage.

Using the [count protocol](#integrated-single-lane-replay), run baseline,
fused normalization, single-row mixer and both, then reverse. Warm process
medians in tokens/s were 164.17 / 163.40, 166.91 / 166.32, 167.99 / 167.94
and 171.01 / 170.55 respectively. An initial scratch build changed the
normalization ABI without updating PLE and crashed. Discard that run and
a failed rebuild that reused binaries; the four builds above had distinct
executable hashes.

Repeat baseline and integrated builds in forward/reverse order. Decode
rose from 164.83 / 164.22 to 170.21 / 170.65 tokens/s; completion fell
from 429.56 / 431.20 to 417.17 / 416.42 ms. First text was 47.28 / 47.51
versus 47.05 / 46.97 ms. The separate 232-row score hash, five decoder
checks from the parallel split gate and all four engine tests passed.

### Single-token weight budget

At `ce623a3`, count each **active projection matrix** once per dense
single-token step. Use the resident layout, eight distinct routed experts
per layer and the full vocabulary. This is a logical payload, not measured
DRAM traffic. It omits embedding/PLE, elementwise weights, convolution,
state and activations. Caching, repeated loads and transaction granularity
can all change physical traffic.

| Projection | Bytes per token, by resident shape | MB |
| --- | --- | ---: |
| [GDN input and rates](../crates/ribn-cuda/src/qwen4/block.rs) | 30 × (12288 × 8 × 192 + 64 × 64 × 34) | 570.41 |
| [Attention QKV](../crates/ribn-cuda/src/qwen4/block/attention.rs) | 10 × 9216 × 64 × 34 | 200.54 |
| GDN and attention output | 40 × 2048 × 128 × 34 | 356.52 |
| Branch down and up | 80 × (260 × 256 × 34 + 8192 × 210) | 318.67 |
| [Routed gate/up](../crates/ribn-cuda/src/qwen4/routed.rs) | 40 × 8 × 2 × 512 × 1088 | 356.52 |
| Routed down | 40 × 8 × 2048 × 288 | 188.74 |
| [Shared expert and BF16 router](../crates/ribn-cuda/src/qwen4/routed/moe.rs) | 40 × (3 × 512 × 64 × 34 + 257 × 2048 × 2) | 175.80 |
| [Head mixer and vocabulary](../crates/ribn-cuda/src/qwen4/block/decoder.rs) | 256 × 256 × 34 + 8192 × 8 × 34 + 248320 × 8 × 210 | 421.63 |

Total: 2,588,827,648 bytes, or 441 GB/s of logical weights at 170.4
outputs/s. The FP32 recurrent matrices alone add another 125,829,120
bytes of logical reads and writes (30 × 4096 × 128 × 4 × 2).

The [instrumented intervals](#parallel-dense-attention-splits) for GDN
input and routed gate/up were close despite 566 versus 357 MB of weights.
Test the expert path first. Expanding the GDN codes to bytes would add
283 MB per step even retaining the current coefficient pairs. For experts,
[joint scheduling](#joint-expert-decode) keeps the two numerical paths
distinct. In a BF16 group with maximum 152, input 76 quantizes to
63 with direct division but 64 with the rounded reciprocal. A single Q8
buffer cannot stand in for both; see the [regression](../crates/ribn-models/src/arch/qwen4/packed.rs).

The newer Seppia [ordinary S8TC predicate](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/src/kernels/common/format_predicates.h#L47-L55)
still excludes one row, but its [combined shared-expert path](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/src/kernels/moe/s8tc_down.cu#L730-L756)
can accept one with tiled routed weights and split Q8 shared banks.
[Dispatch](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/src/models/qwen4/forward.cpp#L2419-L2425)
also requires the piggyback gate and inactive expert cache. This is source
evidence, not confirmation of the path taken in any timed run.

### Joint expert decode

On the RTX 4090 with the pinned UD-IQ4_XS pair, compare `b7f03c9` and
[one-row joint decode](../crates/ribn-cuda/src/qwen4/routed/moe.rs) in
baseline, joint, joint, baseline order. Use the [count protocol](#integrated-single-lane-replay):
six requests per fresh process, discard the first. All 24 returned the
same pieces and usage (42 prompt, 64 completion). Warm process medians:

| Schedule | Decode tokens/s | First text ms | Completion ms |
| --- | ---: | ---: | ---: |
| Serial | 170.66 / 169.88 | 46.96 / 47.14 | 416.11 / 417.98 |
| Joint | 177.54 / 178.00 | 46.92 / 46.98 | 402.01 / 400.93 |

Keep joint decode. It removes three launches per layer without increasing
scratch or ready process memory (19,306 MiB in all four runs). A single
launch writes both Q8 encodings. Gate/up and down each use a ninth grid
plane for shared work. The shared gate writes into its own output buffer;
after quantization that buffer is free for down. Routed down still consumes
BF16. Multi-row decode and prefill retain separate launches.

`joint_ranks` compared every routed slot before reduction and the shared
output against serial execution on a deterministic input per layer across
all 40 layers. The 232-row full-logit hash matched, and five decoder and
four engine tests passed. These results qualify this packed path only.

### Aligned IQ4_XS loads and paired Q4_K down

At `9ca8324`, repeat the [device timing probe](#parallel-dense-attention-splits)
with the joint kernels included. Across 16 sampled decode steps from the
second and last 42-token requests in one process, median start-to-next-start
totals were 697 µs for joint gate/up, 655 for GDN input, 551 for GDN and
attention output, and 512 for joint down. These instrumented intervals
rank candidates; they are not isolated kernel durations.

[Packed expert projections](../crates/ribn-cuda/kernels/qwen4.cuh) can load
four bytes at a time. Check tensor start alignment at upload. IQ4_XS code
and Q8 activation slices preserve word alignment. On the [count protocol](#integrated-single-lane-replay),
explicit alignment alone moved warm process medians from 178.05 / 177.10
to 179.94 / 179.34 tokens/s and first text from 47.11 / 47.18 to
44.52 / 44.54 ms. Interleaving the activation bytes or using a separate
permutation for the sign mask gave 179.50 / 179.34 and 179.90 / 179.90
respectively. Keep the original unpacking.

For Q4_K down, pair the two independent BF16 chains. Form each code by
inserting the nibble into the mantissa of BF16 128 and subtracting 128
exactly. Keep the original BF16 additions and fused multiply-adds in each
lane before the FP32 reduction. Compare both changes together against
`9ca8324` on the same RTX 4090 and UD-IQ4_XS pair, baseline first and last:

| Schedule | Decode tokens/s | First text ms | Completion ms |
| --- | ---: | ---: | ---: |
| Joint baseline | 177.31 / 177.05 | 46.93 / 47.14 | 402.50 / 402.68 |
| Aligned and paired | 185.23 / 184.72 | 44.49 / 44.45 | 384.58 / 385.62 |

All 24 responses matched in pieces and usage. Ready memory stayed at
19,306 MiB. In separate test builds, dump `joint_ranks` slots before
reduction in layer order: all 1,310,720 bytes matched across builds.
The 232-row full-logit hash, five decoder tests and four engine tests
also passed. Keep both changes.

### Single-row launch fusion

Compare with `77a131d` on the RTX 4090 and pinned UD-IQ4_XS pair. In the
[count protocol](#integrated-single-lane-replay) screen, run each cumulative
variant, then reverse. Warm process medians in tokens/s:

| Variant | Forward | Reverse |
| --- | ---: | ---: |
| Baseline | 185.41 | 185.32 |
| Quantize both expert inputs alongside rank selection | 187.46 | 186.69 |
| Also reduce routed slots during residual injection | 187.67 | 187.77 |
| Also quantize rounded GDN heads in the gate | 189.14 | 189.03 |

Keep the selection and gate changes. Leave reduction separate: the small
increment did not justify coupling injection to the routed slot layout.
The final build also combines single-row rate projection, convolution and
Q/K normalization. Each convolution warp owns one head and normalizes its
rounded Q/K values without rereading them from global memory. The gate
emits Q8 for fewer than 64 rows; wider projections still consume BF16.
These changes remove 130 launches per single-token step: one per MoE
layer and three per recurrent layer.

Rebuild and repeat with the baseline first and last:

| Schedule | Decode tokens/s | First text ms | Completion ms |
| --- | ---: | ---: | ---: |
| Baseline | 185.68 / 184.53 | 44.34 / 44.49 | 383.64 / 385.79 |
| Fused | 191.25 / 190.56 | 44.13 / 44.17 | 373.63 / 374.83 |

All 24 responses matched in pieces and usage. Ready memory stayed at
19,306 MiB. All 1,310,720 routed slot bytes and the 232-row full-logit
hash matched. Five decoder and four engine tests passed. The final run
measures the combination, not an isolated gain from rate projection.

### Device greedy selection

At `e7a8fd7`, instrument one [count run](#integrated-single-lane-replay).
Record CUDA `%globaltimer` in block zero of the vocabulary kernel and a
one-block marker immediately after it on the same stream. Record stream
events around the decoder and host timestamps after synchronization,
finite validation and `sample_host`. Discard the first request and all
prefills. Across 315 decode steps, the median vocabulary interval was
525 µs. The host reached synchronization completion 106 µs beyond the
stream interval, then spent 80 µs checking the row and 207 µs sampling.
The first interval includes marker overhead and the second includes more
than the copy. Neither is a standalone bandwidth measurement.

Keep the full vocabulary projection. Outside replay, one block scans the
row for plain greedy requests, returns the lowest ID on a tie and rejects
any nonfinite score. Masked, stochastic and logprob rows still use host
sampling. Compare the device result against host selection on the same
logits in a separate build, not in the timed processes. All 232 IDs matched
host selection, and the full-logit hash matched. `greedy_readback` covered
lowest-ID ties, signed zero, the last token and nonfinite scores. Five
decoder and four engine tests passed, including paired greedy and logprob
rows against serial host selection.

Repeat the count protocol with `e7a8fd7` first and last on the RTX 4090,
pinned UD-IQ4_XS pair and one lane. Warm process medians:

| Selection | Decode tokens/s | First text ms | Completion ms |
| --- | ---: | ---: | ---: |
| Host | 191.45 / 191.34 | 44.08 / 44.14 | 373.24 / 373.52 |
| Device | 201.04 / 201.20 | 44.06 / 44.03 | 357.40 / 357.00 |

All ten warm device requests exceeded 200 tokens/s (200.69–201.30)
without speculation. All 24 responses matched in pieces and usage
(42 prompt, 64 completion). Ready memory remained 19,306 MiB at the
reported resolution; the plan reserves four more device bytes per lane.
This result does not measure masked or stochastic sampling, longer prompts
or goodput under load.

### Matched chat and long overlap

Run [chat comparison](qwen4_chat_compare.py) on the RTX 4090 with the
pinned UD-IQ4_XS pair, no speculation, in fresh process order Ribn
`5510d5e` (one lane), Seppia v0.7.0 twice (default chunks, graphs on,
FP8 KV, no prompt cache), Ribn. Discard round one of six per process.
All 96 responses agreed on joined text, prompt and completion counts and
finish reason. Count streamed in 64 pieces on Ribn and 46 on Seppia;
compare token usage, not event counts.

| Warm medians | Delivery 225 first text, ms | Count 42 decode, tokens/s |
| --- | ---: | ---: |
| Ribn | 111.64 / 111.52 | 200.7 / 201.0 |
| Seppia | 31.54 / 31.60 | 257.7 / 257.8 |

Separately warm both requests on Ribn, then start count and submit
1,536 raw IDs (`100 + (197*i + i//19) % 30000`, zero-based) 100 ms later
for ten greedy tokens. Repeat six times per lane setting with three request
slots, waiting for [idle](qwen4_mixed.py) after each pair. All submissions
fell between first and last count text. Outputs matched across settings
and every pair returned all pages. Medians from each request's own start:

| Lanes | Worst count gap, ms | Count completion, ms | Long completion, ms |
| --- | ---: | ---: | ---: |
| 1 | 5.13 | 357.1 | 1005.5 |
| 2 | 123.47 | 1105.3 | 799.3 |

Keep one lane by default. Two lanes saved the long request 206 ms but
delayed count by 748 ms. This paired probe does not measure sustained
goodput, cancellation recovery or answer quality.

### Delivery prefill attribution

At `01b535a` on the same 4090, run only delivery nine times per fresh
server, stock / instrumented / stock. All 27 returned `Friday` (225 in,
one out). Discard request one. Median first text was 111.00 / 117.05 /
111.28 ms. Use the probe to rank work, not as a stock latency breakdown.

Read `%globaltimer` in thread zero of block zero at entry to each named
`q4_*` kernel. Charge until the next marker, ending at vocabulary entry.
Print the previous bins on the next request, so warm requests 2–8 have
complete intervals. Their median span was 113.33 ms. Intervals include
launch gaps and any intervening unmarked work, notably vendor GEMMs after
`q4_fp8_input`. They do not isolate kernel execution or explain stalls.

| Marker | Calls/request | Median accumulated ms |
| --- | ---: | ---: |
| Expert gate tiles / singles | 40 / 40 | 23.11 / 5.04 |
| Expert down tiles / singles | 40 / 40 | 9.70 / 4.46 |
| Scan prepare / apply | 240 / 240 | 19.28 / 12.41 |
| HC down / mix | 80 / 80 | 19.57 / 5.08 |
| FP8 input through projection | 230 | 3.90 |

The largest group is routed expert work. HC down is a separate candidate:
its 225 rows read the same Q8 bank independently.

### Four-row HC down screen

[Seppia's HC dispatch](https://github.com/sfumato-ai/seppia/blob/ea2a4aa69062453cefc7d5fa1efde0d4d4524f96/src/models/qwen4/forward.cpp#L652-L754)
has a prepared linear fallback, and [llama.cpp MMQ](https://github.com/ggml-org/llama.cpp/blob/80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7/ggml/src/ggml-cuda/mmq.cuh#L68-L100)
tiles multiple outputs per warp. Neither establishes which kernel ran
in the matched benchmark. Test a narrower change at `69a3b6b`: accumulate
four prompt rows per half-warp in unsplit HC down, sharing the bank
address while retaining the four ordered FMA chains per row. Unroll the
group loop twice instead of four times and guard partial row tiles.

Repeat delivery nine times per fresh server in stock, candidate, candidate,
stock order. Discard the first request per process. Warm median first text
regressed from 111.41 / 111.25 to 113.24 / 113.05 ms. All 36 returned
`Friday`. Reject this variant before full-logit qualification. This does
not rule out a different packed layout or matrix kernel.

### Routed gate tile loads

At `2e6c3c1` repeat the delivery screen with stock, word alignment,
alignment plus eight-group unrolling, then reverse. Warm medians were
111.75 / 111.67, 109.45 / 109.77 and 107.31 / 107.44 ms respectively.
The gate and up banks start word-aligned. IQ4_XS block and Q8 strides
are 136 and 36 bytes, the payloads start at offsets eight and four,
and each lane selects a four-byte word. Unroll one IQ4_XS block instead
of two groups. Keep the 64 ordered scale FMAs and route plan unchanged.

Rebuild and repeat the four [chat cases](qwen4_chat_compare.py) six times
per fresh process, stock first and last, discarding the first round.
RTX 4090, pinned pair, one lane. Warm process medians:

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 56.66 / 57.06 | 77.38 / 77.59 | 111.21 / 111.71 | 201.76 / 201.12 |
| Aligned, unroll eight | 55.06 / 55.06 | 74.93 / 75.03 | 107.59 / 107.81 | 201.35 / 201.24 |

All 96 responses matched by case in pieces, usage and finish. The 232
full-logit rows matched the reference hash and device greedy IDs matched
host selection. Grouped routes, five decoder tests and four engine tests
passed. This is a prefill gain, not a measured decode improvement.

### Parallel scan preparation

At `7ccd5f6` moving the triangular solve into shared memory left delivery
near 107 ms. Updating later rows after each pivot saved less than 1 ms.
Keep the original solve. Instead prepare all active 32-row tiles of a
layer in one grid. At 225 rows this replaces eight launches with one
per recurrent layer. The eight carry updates remain ordered. Reserve
[separate tile matrices](../docs/resource-protocol.md#current-boundary):
1,892,352 additional device bytes at capacity 256, shared across layers
and lanes. No change to prefill chunking or single-token execution.

Repeat the [routed gate protocol](#routed-gate-tile-loads). Warm medians:

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Serial preparation | 54.95 / 55.12 | 74.71 / 74.64 | 107.32 / 107.62 | 201.69 / 201.85 |
| Parallel preparation | 51.75 / 51.41 | 68.30 / 68.21 | 95.99 / 95.69 | 201.84 / 202.01 |

All 96 responses matched in pieces, usage and finish. The full 232-row
logit hash and host greedy selections matched, and grouped routes, five
decoder tests and four engine tests passed. The earlier scan timing
profile predates this change; remeasure before ranking the remaining work.

### Delivery after parallel scan

Repeat [delivery attribution](#delivery-prefill-attribution) at `97a7608`.
All 27 requests returned `Friday` with 225 prompt tokens and one completion
token. Stock / probe / stock warm first-text medians were 95.91 / 93.99 /
95.83 ms. The probe ran faster than stock this time. Its 90.08 ms median
marked span ranks work; do not subtract probe intervals to predict stock
savings or attribute the difference to a specific hardware effect.

| Marker | Calls/request | Median accumulated ms |
| --- | ---: | ---: |
| HC down / mix | 80 / 80 | 19.62 / 5.09 |
| Expert gate tiles / singles | 40 / 40 | 16.27 / 5.05 |
| Expert down tiles / singles | 40 / 40 | 9.71 / 4.45 |
| Scan prepare / apply | 30 / 240 | 2.83 / 12.36 |
| FP8 input through projection | 230 | 3.92 |

Routed projections remain the largest group (35.47 ms). HC down is the
largest individual interval. Its Q8 blocks are 34 bytes apart, so the
four-byte alignment assumption used for IQ4_XS cannot simply transfer.
Test packed reads against the existing ordered dot, not the rejected
[four-row variant](#four-row-hc-down-screen).

### Packed Q8 quartet loads

At `063ee52` tell the compiler the alignment of the [quartet dot](../crates/ribn-cuda/kernels/qwen4_moe.cuh)
inputs. The packed weight base is word-aligned, but its two-byte scale
and 34-byte stride guarantee only halfword alignment across groups.
Activations retain word alignment (four-byte scale, 36-byte stride).
Load the unsplit scale as a halfword without changing its FP16 bits.
Keep the integer reductions and FP32 accumulation order. The helper
also serves split HC down, recurrent output and shared expert paths.

Repeat the delivery screen with stock, halfword, alternating word loads
with funnel shifts, then reverse. Warm first-text medians were 96.18 /
95.75, 87.23 / 87.00 and 88.24 / 88.61 ms. Keep halfword alignment.
Rebuild and repeat the [four-case protocol](#routed-gate-tile-loads):

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 51.44 / 51.36 | 68.24 / 67.86 | 96.06 / 95.69 | 200.73 / 200.57 |
| Aligned Q8 | 47.90 / 48.17 | 62.68 / 62.62 | 87.16 / 87.25 | 204.71 / 203.67 |

Count first text fell from 42.38 / 42.17 to 39.41 / 39.44 ms.
All 96 responses matched in pieces, usage and finish. The 232-row
full-logit hash and host greedy selections matched. Joint ranks, grouped
routes, five decoder tests and four engine tests passed. The end-to-end
gain cannot be attributed to HC down alone.

### Routed Q4_K down projection

At `d959ebb` align packed and activation reads in direct and tiled
prefill down projections. Tensor starts are word-aligned, as are the
144-byte Q4_K stride, 16-byte payload offset, 36-byte Q8 stride and
all lane offsets. Unroll the eight groups of one Q4_K block in the
tiled kernel without changing the order of scale and minimum FMAs.

Screen delivery in stock, aligned, aligned plus unroll, then reverse
order. Warm first-text medians were 87.12 / 86.94, 86.74 / 86.80 and
81.45 / 81.25 ms. Separately bracket the combined variant (82.16 /
81.54 ms) with unrolling alone (82.42 / 83.13 ms). Keep both changes.
Repeat the [four-case protocol](#routed-gate-tile-loads) after rebuilding:

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 48.03 / 48.11 | 62.75 / 62.74 | 87.25 / 87.48 | 204.66 / 204.06 |
| Aligned, unroll eight | 46.15 / 46.11 | 59.26 / 59.43 | 81.74 / 81.69 | 204.65 / 204.04 |

Count first text fell from 39.51 / 39.39 to 36.60 / 36.58 ms.
All 96 responses matched by case in pieces, usage and finish. The
232-row full-logit hash and host greedy IDs matched. Joint ranks,
grouped routes, five decoder tests and four engine tests passed.

### Long overlap after routed down

At `93e95bf` repeat the [paired overlap protocol](#matched-chat-and-long-overlap)
in fresh server order one, two, two, one lanes. Use the same 100 ms
offset, 1,536-token prompt, 256-row chunks and six warm pairs per server.
All 24 long submissions landed during count streaming. Count pieces and
long output text matched the earlier run. Every pair returned the arena
to idle. Medians per process, measured from each request's own start:

| Lanes | Worst count gap, ms | Count completion, ms | Long completion, ms |
| --- | ---: | ---: | ---: |
| 1 | 5.24 / 5.14 | 345.51 / 345.69 | 768.67 / 769.55 |
| 2 | 85.99 / 85.92 | 869.79 / 869.19 | 573.12 / 572.75 |

The two-lane median worst gap fell from 123.47 ms in the earlier run
to about 86 ms. Two lanes still delay count by 524 ms to save the long
request 196 ms. Keep one lane as default. This comparison spans several
optimizations and does not isolate any one kernel or establish sustained
goodput.

### Sustained mixed arrivals

At `b27d79a` keep the [long overlap](#long-overlap-after-routed-down)
server settings and process order (one, two, two, one lanes). Adapt
[HTTP replay](matched_replay.py) to warm each kind once, then offer
60 streaming completions per wave. At zero-based indices 2, 7, …, 57
use the same 1,536 IDs as the overlap probe; otherwise use the five
[short IDs](qwen4_http.py). Request ten greedy tokens in both cases.
Check usage, length finish, short pieces and long joined text against
the isolated control. Run 200, 140 and 100 ms spacing in the first
process per lane setting and reverse in the second. Dispatch lag stayed
below 1 ms. Count only request-slot exhaustion (503) as rejection.

Each repeat gave the same counts. Useful means completed within 1 s of
planned arrival with no inter-piece gap above 250 ms. Divide by elapsed
time from first planned arrival through last response, including drain.
Gap p95 is nearest-rank across completed short requests' worst gaps,
reported as the range across repeats.

| Spacing | Lanes | Short / 48 | Long / 12 | Rejected | Useful req/s | Short p95 gap, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 ms | 1 | 48 | 12 | 0 | 4.98 | 5.2–5.4 |
| 200 ms | 2 | 48 | 12 | 0 | 4.98 | 17.8 |
| 140 ms | 1 | 37 | 12 | 11 | 5.69 | 5.1 |
| 140 ms | 2 | 26 | 12 | 22 | 4.41 | 17.7 |
| 100 ms | 1 | 36 | 6 | 18 | 7.05 | 6.1 |
| 100 ms | 2 | 36 | 6 | 18 | 7.05 | 17.7–17.8 |

All 582 completions met both thresholds. At 100 ms the higher useful
rate came with half the long prompts rejected. Keep one lane. These
periodic arrivals do not establish capacity under irregular traffic.

After each wave drain to idle. Submit a 128-token short request, disconnect
after five pieces and offer two ten-token shorts at 15 and 60 ms from
the same origin. In all 12 probes the disconnect fell between the offers,
the second offer preceded survivor completion, and both shorts completed.
Check accepted and cancelled counters, no active or waiting requests,
no pending frees and all 1,330 or 2,660 pages returned. A final short
request succeeded after each probe. This tests recovery after drain,
not cancellation during overload.

### Irregular arrivals and overload cancellation

Repeat [sustained arrivals](#sustained-mixed-arrivals) at `3f971a6`.
For each first lane-count run use Python `Random(17)`, then seed 29
for the reverse pass. Draw 59 exponential gaps of rate one per seed.
Scale cumulative times from zero to 59 times the target mean spacing,
round to 0.001 ms and reuse across lane counts. Keep prompt order fixed.
Dispatch lag stayed below 1 ms. Cells show completed requests out of
60 (long completions out of 12 in parentheses).

| Mean spacing | One lane, seed 17 / 29 | Two lanes, seed 17 / 29 |
| --- | --- | --- |
| 200 ms | 51 (11) / 51 (11) | 48 (11) / 51 (11) |
| 140 ms | 43 (9) / 44 (10) | 40 (10) / 44 (9) |
| 100 ms | 40 (8) / 39 (7) | 37 (8) / 37 (7) |

All 525 completions met the same thresholds; 195 offers hit slot
exhaustion. Even 200 ms average spacing no longer admitted every request.
Short-request p95 worst gaps ranged from 5.3 to 6.6 ms with one lane
and 17.8 to 86.0 ms with two. Keep one lane. Two traces do not
establish a capacity limit.

Separately after each wave, start the same disconnect probe, offer two
short survivors at 5 and 10 ms and a short replacement every 10 ms from
15 through 215 ms. All 12 bursts saw a rejection before disconnect and
a successful replacement submitted after disconnect but before either
survivor finished. Both survivors completed, counters reconciled, every
page returned and a fresh short request succeeded after drain.

### Q6 branch mixing and vocabulary reads

At `cbed2f3` use halfword alignment for both Q6_K code planes and word
alignment for Q8 activations. Q6_K blocks start 210 bytes apart, so
word offsets cannot guarantee word alignment across blocks. Keep the
two rounded scales per group and all dot and accumulation orders.

Run the [four-case protocol](#routed-gate-tile-loads) with stock, aligned
loads, aligned loads plus full eight-group unrolling in the multi-row
mixer, then reverse. Delivery medians were 81.58 / 81.78, 80.57 / 80.63
and 79.39 / 79.43 ms. Both candidates reached 207–209 count tokens/s.
Keep the combined variant. Repeat with stock first and last:

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 46.17 / 46.23 | 59.41 / 59.37 | 81.45 / 81.61 | 203.71 / 203.67 |
| Aligned, unroll eight | 45.33 / 45.45 | 58.15 / 58.06 | 79.38 / 79.35 | 207.98 / 208.00 |

All 96 qualification responses matched by case in pieces, finish and
usage. The full 232-row logit hash and host greedy selections matched.
Joint ranks, grouped routes, five decoder tests and four engine tests
passed. The shared helper affects both mixing and vocabulary scoring;
these timings do not isolate either one.

### Integer MMA for wide HC down

At `391b7f0` replace only the unsplit HC down integer dots. Give each
warp one of the original four FP32 chains: warp c processes Q8 groups
c, c+4, …, c+252 in order. Start each integer MMA from zero. Share the
four partials per output in 4 KiB of block-local memory, add left to right
and round to BF16 before the existing mixer. Clamp loads and predicate
stores for partial rows and the four injection channels after channel 255.

Screen 16 rows by eight or 16 channels against the half-warp kernel.
Delivery warm first text was 79.42 / 79.61 ms stock, 75.04 / 74.96
for eight channels and 72.53 / 72.58 for 16. But the 16-channel variant
raised 42-token first text from 36.09 / 36.06 to 37.38 / 37.40 ms.
Dispatch 16×16 only at 64 or more active rows. Repeat the
[four-case protocol](#routed-gate-tile-loads) after rebuilding:

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 45.26 / 45.22 | 58.03 / 58.07 | 79.25 / 79.37 | 208.09 / 208.36 |
| Wide MMA | 44.16 / 44.44 | 55.18 / 55.34 | 72.82 / 72.58 | 208.48 / 207.87 |

Count first text was 36.10 / 35.99 versus 36.02 / 36.11 ms. Compare
both kernels directly on identical synthetic packed weights and Q8 rows
at 9, 15, 16, 17, 31, 32, 33, 64, 141, 224, 225, 255 and 256 rows.
BF16 outputs and FP32 injection values matched bitwise and unused rows
kept their sentinel bytes. All 96 qualification responses matched by case
in pieces, usage and finish. The full 232-row logit hash and host greedy
selections matched. Joint ranks, grouped routes, six decoder tests
including wide capacity independence, and four engine tests passed.

### Fused recurrent scan application

Repeat [delivery attribution](#delivery-prefill-attribution) at `f483148`.
All 27 responses matched. First text was 72.93 / 71.46 / 72.38 ms in
stock / probe / stock order. In the 67.12 ms median marked span, gate
tiles took 16.28 ms, scan application 12.36 ms, wide HC down 4.12 ms and
scan preparation 2.83 ms. These are instrumented intervals, not isolated
kernel timings.

Keep parallel preparation. For delivery, replace 240 application launches
with 30, one per recurrent layer. Each warp advances its 16 carry rows
through the prepared tiles in order. Screen stock, fused with global
carry, fused with 8 KiB of block-local carry, then reverse. Delivery
medians were 72.51 / 72.66, 71.88 / 72.17 and 70.31 / 69.94 ms.
A rewrite passing a per-head reference and looping over tile indices
gave only 71.68 / 71.74 ms. Keep the row-offset loop and pass the tile
base. Rebuild and repeat the [four-case protocol](#routed-gate-tile-loads):

| Build | Equipment ms | Workshop ms | Delivery ms | Count decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Stock | 44.48 / 44.28 | 55.13 / 55.14 | 72.54 / 72.32 | 207.63 / 208.55 |
| Fused, local carry | 43.40 / 43.42 | 53.80 / 53.63 | 70.06 / 70.03 | 207.58 / 207.65 |

All 96 qualification responses matched by case in pieces, usage and
finish. The 232-row full-logit hash and host greedy selections matched.
Joint ranks, grouped routes, six decoder tests including wide capacity
independence and four engine tests passed.

### Routed gate reuse and packed lookup screen

At `412f8f1` repeat the [four-case protocol](#routed-gate-tile-loads)
in stock, paired, lookup order and reverse. Change only tiled gate/up.
The paired variant walks both banks in one loop, sharing Q8 fragments
and scale shuffles but keeping independent ordered accumulators. The
lookup variant keeps separate projections and uses the sign-extension
mode of PTX `prmt` on four adjacent nibbles. Select either a negative
level plus zero or −1 plus a positive level incremented by one. Add
per byte and permute back to the two MMA fragments. Compare both
fragments against the original unpacker for all 65,536 low halfwords
with complementary high halfwords before running HTTP. No mismatches.

| Screen | Equipment ms | Workshop ms | Delivery ms |
| --- | ---: | ---: | ---: |
| Stock | 43.57 / 43.39 | 53.83 / 53.64 | 70.16 / 70.03 |
| Paired | 44.61 / 44.78 | 55.53 / 55.56 | 70.60 / 70.82 |
| Lookup | 43.31 / 43.33 | 53.63 / 53.67 | 70.00 / 70.20 |

All 144 responses matched by case in pieces, finish and usage. Reject
both before full-logit qualification. Pairing regressed delivery in both
orders and lookup did not consistently improve it. Neither experiment
changed the routed tile fill or packed bank layout.

### Expert tile fill and tails

At `021b677` count live slots by tile size in block zero of the tiled
gate kernel. Sum over all 40 layers; each distribution repeated across
six rounds. Fill excludes direct slots and unused launch blocks. Stock
sends 42 rows entirely through the direct path, so that row measures
a candidate extending histogram grouping to 33–63 rows.

| Prompt | Live slots / tiled capacity | Direct share of all routes | Full tiles / all tiles |
| --- | ---: | ---: | ---: |
| 42 (candidate) | 72.41% | 20.61% | 723 / 1,842 |
| 92 | 77.07% | 11.66% | 1,979 / 4,218 |
| 141 | 82.01% | 7.91% | 3,635 / 6,333 |
| 225 | 87.30% | 4.99% | 6,785 / 9,795 |

Exclude the instrumented process from timing. On the four-case protocol,
extending grouping alone moved count first text from 35.61 / 35.39 to
34.65 / 34.67 ms. This does not establish a crossover for 33–63 rows.

Separately, keep the extension and screen minimum tile lengths of two
and one instead of three. Bound tile launches by the lesser of route
count and 256 plus one per eight routes. The one-route build omits both
direct launches. Run stock, two, one, then reverse. Warm medians:

| Minimum | Count first text, ms | Delivery first text, ms |
| --- | ---: | ---: |
| Stock dispatch | 35.61 / 35.60 | 70.18 / 70.41 |
| Two | 36.72 / 36.62 | 72.67 / 72.67 |
| One | 40.37 / 40.17 | 72.69 / 72.70 |

Both variants also regressed equipment and workshop. All 144 tail-screen
responses matched by case in pieces, finish and usage. Keep one- and
two-route tails direct. No full-logit qualification or dispatch change.

### Matched refresh and GPU activity

At `29640de` (production `412f8f1`), repeat the four-case chat comparison
on the RTX 4090, driver 620.85.02, same UD-IQ4_XS shards, one lane,
greedy, no drafter. Run Ribn, Seppia v0.7.0, Seppia, Ribn in fresh
processes. Discard round one of six. Separately run Seppia default,
`SEPPIA_PRUNED_UNEMBED=0`, disabled again, default. Warm process medians:

| Engine | 42 first text ms | 92 ms | 141 ms | 225 ms | Count tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ribn | 35.47 / 35.49 | 43.42 / 43.47 | 53.70 / 53.79 | 70.06 / 70.20 | 207.5 / 208.0 |
| Seppia | 20.35 / 20.34 | 25.61 / 25.64 | 28.95 / 29.02 | 31.52 / 31.60 | 257.6 / 257.6 |

The separate control gave 257.6 / 257.6 default and 238.2 / 238.2
disabled. That setting accounts for about 0.32 ms of the 0.93 ms
inter-token gap on count. Delivery stayed within 31.50–31.69 ms.
All 192 responses matched by case in joined text, prompt and completion
counts and finish, not event boundaries. This does not establish logit
equivalence. Ribn projects the full vocabulary even for greedy selection.

**Attribution only.** In separate fresh processes enable CUPTI 13.5.76
concurrent kernel activity via CUDA injection. Flush after readiness
and between serialized requests. Alternate count and delivery four times
per engine, discard the first pair. Check no dropped records, positive
durations and matching responses (16 total). Group by kernel symbol;
union timestamp intervals across streams before comparing to elapsed
time. These traces include profiler overhead and exclude host work and
copy activity. Do not substitute them for endpoint timings.

| Warm delivery, median ms | Ribn | Seppia |
| --- | ---: | ---: |
| First kernel start to last end | 67.62 | 31.50 |
| Kernel interval union | 65.89 | 28.40 |
| Routed gate/up projections | 24.48 | 9.02 |
| Routed down projections | 9.41 | 4.12 |
| Kernel count | 2,075 | 2,720 |

Sum Ribn singles and tiles for each projection. Seppia's two
`wgemm_q8_kernel` specializations (expert formats 13 and 9) each run
40 times. Their boundaries and arithmetic need not match Ribn's.
The roughly 21 ms difference makes expert projection layout and reuse
the first prefill target, ahead of reducing launch count. Compare an
upload-time, MMA-ordered packed layout with the current native GGUF
reads. Budget resident and peak memory, retain ordered scale FMAs and
original scatter slots, and check all logits before promotion.

Across the **whole count request**, including prefill, Ribn recorded
55,091 kernels and Seppia 43,125. Summed durations minus interval union
were about 0.001 ms and 60.8–61.1 ms respectively. Seppia overlaps
expert up with dense GEMV, two dense GEMVs with each other, and routing
with SwiGLU. This difference is not recoverable time: concurrent work
can lengthen individual kernels, and Ribn already combines some shared
and routed work within joint kernels. Test independent dense branches
against the current graph before adding streams or synchronization.
Do not infer hardware utilization or stalls from these records.

### In-place routed IQ4 layout

Compare with `7128716` on the same 4090 and UD-IQ4_XS pair. During
[upload](../crates/ribn-cuda/src/qwen4.rs), stage eight output channels
of each routed gate/up bank in one block, write the 64 eight-byte
headers first in file order, then interleave code groups across the
eight channels. Keep the expert stride and use the same layout for
direct prefill, tiled MMA and decode. No change to scale bits, nibble
order, accumulation chains, scatter or Q4_K down.

Screen stock, 16-byte groups, 32-byte pairs, then reverse. Delivery
medians were 70.21 / 70.20, 57.46 / 57.83 and 57.70 / 57.65 ms.
Count first text favored pairs (35.31 / 35.10 vs 35.50 / 35.57 ms for
single groups). Rebuild the paired layout and repeat the
[four-case protocol](#routed-gate-tile-loads):

| Build | 42 first text ms | 92 ms | 141 ms | 225 ms | Count tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 35.45 / 35.27 | 43.40 / 43.21 | 53.59 / 53.39 | 70.08 / 69.76 | 208.45 / 208.58 |
| Paired | 35.27 / 35.16 | 35.99 / 35.80 | 44.02 / 43.92 | 57.72 / 57.64 | 207.11 / 207.96 |

Keep the layout for the 17–18% reduction in first-text latency on
92–225 tokens. Count decode fell about 0.5% on average. Ready process
memory stayed at 19,306 MiB. The [upload payload bound](../docs/resource-protocol.md#current-boundary)
is unchanged. The resident test loaded in 4.23 s on one run, rejected
a one-byte-short allowance and compared every prepared header and code
pair to the shard in file order. All 96 qualification responses matched
in pieces, usage and finish. The 232-row FP32 logit hash and greedy
selections matched. Grouped routes, joint ranks, six decoder and four
engine tests passed.

### Register-fed scan products

Repeat the [kernel activity protocol](#matched-refresh-and-gpu-activity)
on Ribn at `cf1215d` and with register-fed products. The new IQ4 layout
had reduced tiled gate/up to 7.73 ms, leaving scan application the
largest single kernel family. Warm 225-token delivery medians, ms:

| Activity | Stock | Register inputs |
| --- | ---: | ---: |
| Scan preparation | 1.92 | 0.99 |
| Scan application | 9.89 | 5.45 |
| Routed gate/up, singles and tiles | 12.00 | 11.97 |
| Routed down, singles and tiles | 9.39 | 9.38 |
| Kernel interval union | 53.38 | 47.93 |

Both traces had 2,075 kernels per delivery. All eight traced requests
matched across builds. Use separate untraced processes for performance.

In the [scan](../crates/ribn-cuda/kernels/qwen4_scan.cuh), construct
FP16 pairs and residuals directly in the operand registers for two
16×8×16 MMAs instead of staging four 16×16 half matrices for WMMA.
Keep the shared FP32 output and the same residual-high, high-residual,
high-high accumulation order for each K slice. For K = 32, 64 and 128,
compare 256 independent 16×16 products per width against the previous
WMMA implementation on device. All 196,608 FP32 results matched bitwise.

Repeat the [four-case protocol](#routed-gate-tile-loads) on the rebuilt
candidate. Warm first text in ms and count decode tokens/s:

| Build | 42 | 92 | 141 | 225 | Count decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 35.10 / 35.30 | 35.62 / 35.79 | 43.65 / 44.01 | 57.43 / 57.71 | 208.19 / 208.18 |
| Register inputs | 33.63 / 33.47 | 33.42 / 33.60 | 40.64 / 40.63 | 52.58 / 52.34 | 208.14 / 207.65 |

Ready process memory stayed at 19,306 MiB. All 96 responses matched
in pieces, usage and finish. The 232-row full-logit hash and greedy
selections matched. Joint ranks, grouped routes, six decoder and four
engine tests passed.

### Shared context, generation and peer latency

At `8f7ccaf` run `python3 benchmarks/qwen4_workload.py --port PORT`
once per fresh server using the [matched refresh](#matched-refresh-and-gpu-activity)
settings. Use Ribn / Seppia / Seppia / Ribn, then Ribn with
`--max-concurrency` 1 / 2 / 2 / 1 and three request slots. Discard
round zero of four for timing. These are per-process medians of three
samples, not tail estimates. All 224 streams including warmups passed
joined text, prompt and completion counts and finish checks.

Each round changes a revision near the start of a generated Python
dictionary. Ask for one value, repeat exactly, change the question at
the end, then edit the requested entry in the source. Expect East, East,
North, South. These are single-turn prompts, not chat-history support.
Fresh means a new file revision on a warm server, not a cold model.

| 1,115-token lookup, first text ms | Ribn one lane | Seppia v0.7.0 | Seppia cached tokens |
| --- | ---: | ---: | ---: |
| Fresh | 264.81 / 264.94 | 71.50 / 71.66 | 0 |
| Repeat | 254.37 / 254.05 | 9.00 / 8.93 | 1,110 |
| Different question | 254.01 / 253.71 | 71.47 / 71.44 | 0 |
| Source edit | 254.55 / 254.10 | 71.66 / 71.62 | 0 |

Seppia reported checkpoint reuse and five prefilled tokens on every
exact repeat. No other case reported a hit. Ribn omits cached-token
usage; its Qwen4 continuation is non-cacheable across requests. A
missing field is not a measured miss, and a faster repeat alone is
not evidence of reuse. This designed sequence estimates no traffic
hit rate. The fixed order also confounds fresh vs repeat timing.

Run a 42-token count prompt for 256 generated tokens both alone and
with a different 1,115-token lookup submitted after the first visible
text. Check it was sent before the last text. Decode uses 255 tokens
from first text through stream completion. Gaps are between visible
events, not individual tokens. Use the lane sweep for both Ribn rows.

| Server | Alone tokens/s | Active tokens/s | Active completion ms | Median worst active gap ms | Peer first text ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ribn one | 202.64 / 202.07 | 202.70 / 202.03 | 1292 / 1296 | 5.41 / 5.29 | 1520 / 1516 |
| Ribn two | 182.33 / 182.14 | 155.02 / 154.85 | 1679 / 1681 | 58.91 / 58.94 | 278 / 278 |
| Seppia | 257.43 / 257.43 | 257.40 / 257.41 | 1011 / 1011 | 7.90 / 7.88 | 1061 / 1061 |

Two lanes help the waiting lookup but slow the active response and
even isolated generation. The [runner](../crates/ribn-cuda/src/qwen4/runner.rs)
restricts graph replay to a one-lane configuration. Isolate that cost
before attributing the difference to scheduling. Keep one lane by
default; neither setting wins on all objectives.

### Solo replay with two-lane capacity

At `04e035d`, repeat the [shared-context workload](#shared-context-generation-and-peer-latency)
with two lanes. Both lanes use one private CUDA stream. Enabling capture
while retaining cudarc cross-stream dependency tracking failed with
`CUDA_ERROR_STREAM_CAPTURE_ISOLATION` on the first request. Discard the
failed process. Compare stock, eager without dependency events, solo
replay without events, then reverse. Isolated generation reached
182.87 / 181.70, 185.25 / 185.97 and 202.15 / 202.09 tokens/s respectively.

Retain at most one graph, keyed by validated history slot rather than
step row. See [retirement rules](../docs/resource-protocol.md#current-boundary).
Rebuild and run stock, candidate, candidate, stock. Medians over three
warm rounds per process, 42 prompt and 256 generated tokens, with a
1,115-token lookup arriving after first text in the overlap case:

| Two lanes | Alone tokens/s | Active tokens/s | Active completion ms | Median worst gap ms | Lookup first text ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 182.66 / 182.99 | 154.48 / 155.51 | 1685 / 1674 | 67.00 / 58.87 | 286.88 / 277.64 |
| Solo replay | 202.67 / 202.70 | 169.31 / 169.38 | 1540 / 1539 | 58.52 / 58.43 | 276.14 / 275.78 |

All 112 workload streams passed. The one-lane four-case control matched
all 96 responses and stayed near 208 tokens/s on the shorter count case.
At **each** capacity all 232 full-logit rows matched the reference hash
and device greedy IDs agreed with host selection. Joint ranks, grouped
routes, six decoder and four engine tests passed. The two-lane test
also compares top-logprob reports for consecutive solo steps against
alternating two live slots on the same output row. Keep one lane as
default: graph replay does not overlap the serialized prefill chunks.

### Solo graph lifetime under interruption

At `d8f8ea9a`, run the [lane turnover gate](README.md#lane-turnover-during-continuation)
on the RTX 4090 in `qwen2` and `768` modes. Instrument a separate release
build: log step ID, physical slot, request ID and position before solo
dispatch; record graph presence **after** the short-key threshold check in
`enqueue_replay`. Record the binding removed by `retire_request`.
Join to the drained step trace. Require each hit to follow a solo call
for the same slot and request. The 38-token prompt and 64-token completion
stay below the split threshold. Include the warmup for execution counts.

| Mode | Runner calls | Mixed calls | First captures | Rebuilds | Hits | Terminal graph drops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense single lane, checkpoint 768 | 678 | 0 | 9 | 0 | 558 | 9 |
| Dense two lanes, no checkpoint | 656 | 56 | 9 | 16 | 486 | 9 |

In paired execution each interrupted prefill and each replacement
displaced the solo graph once. Median runner time was 4.845 ms on hits
and 6.416 ms on rebuild calls. The latter **include decode**: even
eliminating all 16 calls would save only 103 ms of 9.986 runner seconds.
Both modes matched cold answers and every surviving stream, with 66
completions, 16 cancellations and two full drains combined. These are
instrumented observations, not a direct-versus-replay timing comparison.
Keep one slot-bound executable. Do not retain stale bindings through
turnover or generalize this reuse to [variable mixed graphs](gemma4-cuda-serving.md#can-a-mixed-graph-follow-the-next-batch).

### Dense prefix checkpoint cost

This is a storage estimate, not an enabled cache or a measured hit.
From [decoder state](../crates/ribn-cuda/src/qwen4/block/decoder.rs),
30 FP32 recurrent matrices and convolution histories plus the nine
PLE rows cost `4 × (30 × (32 × 128 × 128 + 3 × 8192) + 9 × 8192)`
= 66,158,592 bytes. Ten pairs of 512-byte E4M3 KV rows add 10,240
bytes per valid token. A compact snapshot after 1,024 tokens therefore
needs 76,644,352 device bytes (73.09 MiB); cloning full dense capacity
needs 87,130,112 (83.09 MiB). Neither includes the live destination,
host token suffix, position, prefix identity, metadata or allocator costs.

For a 1,115-token prompt, restoring the first four complete 256-token
chunks would leave the original 91-token tail. Require identical input
IDs through the boundary, compatible execution and tenant namespace,
and all hybrid state at the same position. A changed question can still
match; an earlier edit must miss. Never reuse a partial final chunk by
changing the numerical schedule. Measure capture, restoration, cold
miss overhead and eviction under pressure before reserving a pool.

### Dense checkpoint experiment

At `dbbc389`, compare one preallocated device checkpoint at 1,024
tokens with one at 768 in separate decoder processes. This is an
isolated experiment, **not** an HTTP cache. Use the pinned pair on the
4090, dense 2,048 context, one private stream, fixed 256-token chunks,
and the [workload](qwen4_workload.py) source prompts. Prepare with
`Vocabulary::prepare`, one user message, effort off. Relative to
`source(200, 74)`, the first different token is at offset 1,094 for
target 76, 872 for target 76 with the edit, and 21 for revision 201
with target 74. All four prompts have 1,115 tokens.

Use one model and one namespace. Keep a host key of all IDs through
the boundary. Preallocate 66,158,592 bytes for FP32 history and
10,240 bytes per saved token for KV. Copy the nine PLE rows, all 30
convolution histories and matrices, and each of ten key and value
arrays up to the boundary, plus the two host PLE tokens and position.
On a miss, enqueue non-emitting chunks through the boundary, synchronize
the device-to-device copies before replacing the key, then continue.
On a hit restore into a fresh full-capacity state, leaving the saved
copy immutable. Always emit from the final 91 tokens.

Time from key check and decoder reset through synchronized last-row
logits, including capture or restoration. Synchronize each chunk.
Exclude model and pool setup, tokenization, host readback, sampling,
queueing and delivery. Alternate four uncached controls before or after
the following seven requests each round. Discard round zero of seven.
Warm medians in ms; parentheses indicate actual reused tokens.

| Request in order | 1,024 checkpoint | 768 checkpoint |
| --- | ---: | ---: |
| Original | 254.01 (0) | 254.09 (0) |
| Repeat | 36.81 (1,024) | 91.93 (768) |
| Question only | 36.81 (1,024) | 91.95 (768) |
| Earlier edit | 254.42 (0) | 92.19 (768) |
| Repeat edit | 36.80 (1,024) | 92.20 (768) |
| Original again | 254.05 (0) | 91.82 (768) |
| New revision | 253.42 (0) | 253.52 (0) |
| Median total per seven requests | 1,126.67 | 967.75 |

The original uncached control was 253.71 / 253.74 ms respectively.
Capture and restore each took about 0.29 / 0.28 ms including the
copy fence. Device payload was 73.09 / 70.59 MiB **in addition** to
live state. These are payloads, not allocator peak measurements.
Check East, North, South and East respectively and compare all finite
FP32 logit bits at the prompt end and after each of four greedy steps
against uncached controls. All 730 non-reference rows matched across
the two runs, including after replacement and return to the original.

The shorter boundary won on this sequence because it survived the edit
and avoided eviction. Neither hit rate estimates production traffic.
Compare policy choices on independently varied edit locations and
repetition distances. Serving still needs an explicit reserved budget,
namespace isolation, coverage accounting and safe publication and
retirement on failure or cancellation.

### Bounded checkpoint serving

Compare `66a0bd0`, then the candidate with `--prefix-checkpoint` set to
768, 1024, 1024, 768, then the candidate with reuse off. Use the pinned
4090 pair, one dense lane, three request slots, port 18080, fresh
processes and the [shared-context workload](#shared-context-generation-and-peer-latency).
Run [checkpoint checks](qwen4_checkpoint.py) with the selected width
before each enabled workload. Use four rounds per process and discard
the first for timing. All 168 workload streams matched expected answers,
token counts and finish reasons. Warm first text in ms and isolated
256-token generation in tokens/s:

| Setting | Fresh | Repeat | New question | Edit | Generation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 265.18 | 254.36 | 253.96 | 254.15 | 202.59 |
| 768 | 255.30 / 256.25 | 92.50 / 92.23 | 92.30 / 91.99 | 92.69 / 92.36 | 202.58 / 202.52 |
| 1024 | 254.89 / 254.70 | 37.02 / 37.03 | 36.94 / 36.91 | 254.57 / 254.42 | 202.52 / 202.49 |
| Off | 254.60 | 253.95 | 253.43 | 253.93 | 202.23 |

Both widths reported full checkpoint coverage on repeats and question
changes. Only 768 hit the edit at offset 872. Fresh and unrelated peer
requests reported zero. Peer first text still exceeded 1.5 seconds
during generation. No claim of improved cold latency: controls ran
in different process order and without the checkpoint checks.

Device payload increases by 70.59 or 73.09 MiB; measured ready process
memory rose from 19,306 to 19,402 MiB for either. In a separate
[pressure check](qwen4_checkpoint.py) for each width, hold one restored
stream with two hits waiting. Require a fourth request to receive 503,
disconnect the stream, verify both queued answers and another streaming
hit, and check the exact-boundary miss and full page return. Both passed;
process memory sampled afterward was 19,472 MiB, not a peak bound.

Verify the existing 232-row logit reference with 1,024 enabled. Also
compare off, 768 and 1,024 using full vocabulary readback on each
emission. For lengths 769, 1,025 and 1,536 use the deterministic IDs in
the pressure check. Request eight tokens each on original, repeat,
last ID changed to 99, original with ID at offset 54 changed to 800,
and original again. Append the seven [checkpoint experiment](#dense-checkpoint-experiment)
chat requests with a five-token cap. All three 134-row FP32 streams
matched byte-for-byte and greedy IDs matched host selection. The
unmodified four-case control with reuse off matched all 96 responses;
grouped routes, joint ranks, six decoder and four engine tests passed.

### Interleaved files and queued hits

Run [the locality client](qwen4_locality.py) on the pinned 4090 pair
at `02ab823`, three request slots, port 18080. Start a fresh process for
each configuration in table order, then reverse order. Pass the checkpoint
width to the client (0 when disabled). All 928 streams including warmups
passed answer, length, finish and coverage checks. Each process runs four
rounds; discard the first for timing. Ranges span the two process medians,
not confidence intervals. These access patterns test behavior, not the
frequency of reuse in production.

Each file is the same 1,115-token lookup fixture with a different revision
near the start. Ask a new question on the second pass in the same order.
With one file, first text took 92 ms at 768 or 37 ms at 1,024. With two
or four files, every revisit missed at both widths (254 ms): one other
eligible prefix replaced the entry. In separate edit/undo pairs, query
the changed value itself (North → South → North). Neither width survived
an edit at worker 32, only 768 survived worker 76, and both survived
worker 92. Hits took 92–93 or 37 ms respectively. Misses took 254–255 ms.

Prime one file, start the 42-token count prompt and release a lookup on
first visible text. The short prompt does not replace the checkpoint.
Time the peer from its own send and the pair from the count send through
both streams finishing. Same-file results in ms except decode:

| Lanes / checkpoint | Peer first text | Active tokens/s | Active max text gap | Active finish | Pair finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / off | 1,513–1,514 | 202–203 | 5–6 | 1,293–1,294 | 1,547–1,548 |
| 1 / 768 | 1,350 | 203 | 5 | 1,292 | 1,384 |
| 1 / 1,024 | 1,298–1,300 | 202 | 5 | 1,295–1,297 | 1,332–1,334 |
| 2 / off | 275–276 | 169 | 58 | 1,542–1,544 | 1,542–1,544 |

Peer completion followed first text by less than 0.1 ms in the medians
(one output token). A different file waited 1,511–1,523 ms on one lane
versus 275–276 ms on two. Ready process memory was 19,306 MiB for one
lane off, 19,402 with either checkpoint and 19,338 for two lanes off.
Two lanes improve peer latency but barely change uncached pair completion.
A hit on one lane finishes the pair sooner without addressing the queue.
More entries could help interleaved files, but cannot remove that wait.

### In-place routed Q4_K layout

Compare against `5a6223a` on the pinned 4090 pair. At upload, stage
eight 288-byte down rows in shared memory. Put the sixteen intact
headers first, then interleave rows by 32-byte code pair. Expert offsets,
device allocation, direct and tiled arithmetic and BF16 decode order
stay fixed. This changes the resident representation, not the GGUF.

Screen stock, 16-byte interleaving, 32-byte interleaving and reverse.
Append raw completions to each four-case round: one token from the
[checkpoint check](qwen4_checkpoint.py) ID formula at each length.
Time send through JSON read, discard the first of six rounds per fresh
process. All 252 responses agreed by case. Warm medians in ms:

| Input tokens | Stock | 16 bytes | 32 bytes |
| --- | ---: | ---: | ---: |
| 91 | 30.79 / 30.82 | 29.43 / 29.61 | 29.44 / 29.40 |
| 256 | 54.62 / 54.61 | 51.86 / 52.00 | 51.82 / 51.82 |
| 1,115 | 244.06 / 243.97 | 231.94 / 232.57 | 232.49 / 232.55 |

Keep whole pairs: splitting them had no consistent benefit. Rebuild and
repeat the four-case control in stock / candidate / candidate / stock
order. Delivery first text fell from 52.17 / 52.44 to 49.81 / 49.73 ms;
count decode was 207.21 / 207.19 versus 207.62 / 207.12 tokens/s.
All 96 responses matched. The real-shard residency check verified every
header and code pair. Grouped routes, joint ranks, six decoder and four
engine tests passed. Full FP32 rows matched both the 232-row reference
and the [134-row sequence](#bounded-checkpoint-serving) off and at both widths.

Run [shared context](qwen4_workload.py) on stock then candidate with
one lane and 1,024 checkpoint, candidate then stock with two uncached
lanes, then reverse all four. All 224 streams passed including coverage.
Discard round zero. Medians in ms except generation:

| Case | Stock | Prepared |
| --- | ---: | ---: |
| One lane, repeat hit | 36.90 / 37.25 | 35.78 / 35.58 |
| One lane, edit miss | 255.11 / 255.05 | 242.76 / 242.78 |
| One lane, unrelated queued peer | 1,525 / 1,516 | 1,503 / 1,503 |
| Two lanes, fresh lookup | 254.36 / 254.42 | 242.49 / 242.47 |
| Two lanes, peer first text | 275.34 / 275.75 | 263.30 / 263.62 |
| Two lanes, active max gap | 58.32 / 58.43 | 55.77 / 55.78 |
| Two lanes, pair finish | 1,538 / 1,539 | 1,529 / 1,534 |
| Two lanes, solo tokens/s | 202.81 / 202.75 | 202.36 / 201.84 |
| Two lanes, active tokens/s | 169.47 / 169.39 | 170.51 / 169.90 |

Ready memory stayed at 19,402 and 19,338 MiB respectively. The prefill
gain does not remove single-lane queueing or establish faster solo decode.

## Experiments in order

1. **Test layout at fixed arithmetic.** [Prepared Q5_K inputs](qwen4-qualification.md#prepared-gdn-inputs)
   improved both endpoints without duplicating the original bank.
   Require identical output bits and include preparation time and peak bytes.
2. **Keep selection and replay separable.** [Device greedy selection](#device-greedy-selection)
   runs outside graph replay. Keep the step completion boundary. For replay, follow
   [vLLM's address checks](https://github.com/vllm-project/vllm/blob/2bb0055ea8eb580baa5d77daab5cf565b9c191c7/vllm/compilation/cuda_graph.py#L350-L370):
   stable lane buffers, updated device positions, separate history and
   output modes. Replay across cancellation and slot reuse must not read
   the prior occupant's history. Proceed only if submission is exposed.
3. **Test wide execution separately.** The [64-row experiment](qwen4-qualification.md#native-64-row-dense-fp8)
   includes conversion and scratch, independent continuation checks and
   the complete 225-token request. It changes numerics. Keep default width,
   peer-independent boundaries and the quality and recovery gates.
