# Glimmer: single-lane chat baseline

[Grouped prefill](#integrated-grouped-prefill) reduced the 1,064+1 median
from 1.35 s with split FP16 to 0.67 s. In the [mixed chat test](#mixed-chat-arrivals),
a short answer took 1.41 s alone and 7.93 s behind a longer generation.
The original measurements below are the packed-dot baseline.

On one RTX 4090, a warm one-token
request with a 1,064-token prompt took 22.14 s in Ribn versus 150 ms in
ordinary NInfer. For scale, generating 128 more tokens after the short
prompt took Ribn about 5.34 s.

This is a workload diagnostic, **not an equal-artifact or quality-matched
comparison**. The engines use different quantizations, and generated
histories can diverge. DFlash is a separate speculative configuration. The
counting task is particularly predictable; do not extrapolate acceptance
to coding, tool calls or conversational requests.

## Conditions

- 2026-12-25, Linux RTX 4090, driver 620.85.02, CUDA toolkit 13.4.92.
  One server at a time on an otherwise idle GPU. One lane, context 2,048,
  greedy, low reasoning effort, no prefix reuse. No startup time in the rows.
- Ribn `fb6adcc2`, release CUDA, [Unsloth UD-Q4_K_XL](glimmer-reference.md),
  resident decoder. NInfer `tensorninja/ninfer-4090` `63bc03bfd7f4`,
  `ninfer-serve` SHA-256 `1376109e384db173ca54ae474bb08fe71de2aebb977ab3bd865196960283548f`,
  `tensorninja2/Muse-Glimmer-1.5-30B-NInfer` `427814c31b713e5ddbc7104c0f5a6a9d2f2d8ac3`,
  `muse_glimmer_1_5_30b.ninfer` INT4. Run order: ordinary NInfer, NInfer
  with DFlash (15 draft tokens), Ribn.
- Ready process memory from `nvidia-smi`: 13,688, 15,508 and 14,850 MiB
  respectively. These are not peaks. Raw receipts and server logs:
  `benchmarks/results/qualification/glimmer-4090-fb6adcc2/` (ignored).

## Protocol and checks

[Client](glimmer_serving.py): serial non-streaming `/v1/chat/completions`
over fresh loopback connections, timed from connection creation through
JSON decoding. NInfer inserts its local date. Ribn receives that same
paragraph as a system message. During untimed warmup, NInfer returned the
prompt IDs. SHA-256 over little-endian u32 IDs matched both NInfer modes,
the [GGUF Jinja reference](glimmer_chat.py) and the [Rust processor](../crates/ribn-models/src/arch/glimmer/chat.rs)
for all three shapes. The regression fixes the date at 2026-12-25. On
other dates, recheck the digests before claiming identical inputs.

All three returned exactly `7` and stopped on the 160-token answer check;
Ribn generated 53 tokens and the NInfer variants 26. The timed task asks
for numbers 1 through 200 separated by commas, with `context ` repeated
0, 384 or 896 times before the instruction. It measures capped generation,
not answer quality. One warmup per shape, then three rounds of 168+1,
168+129, 552+1 and 1,064+1. All 36 timed requests reached their caps.
NInfer logged zero cached tokens and a full reset on all 17 requests per
configuration. Ribn does not share this lane's KV between requests.

## Results

Median end-to-end milliseconds [min–max], three repeats. **One-token
latency includes prefill and the first sample, not time to a visible answer.**
Headers and reasoning count as generated tokens. The endpoints differ in
how they expose reasoning; response serialization is included.

| Prompt + output | Ribn | NInfer | NInfer DFlash |
| --- | ---: | ---: | ---: |
| 168 + 1 | 3472.9 [3458.8–3474.6] | 38.2 [37.7–38.9] | 39.9 [39.3–40.0] |
| 552 + 1 | 11428.1 [11411.0–11436.4] | 91.0 [90.6–91.2] | 95.3 [95.1–95.3] |
| 1064 + 1 | 22135.7 [22114.3–22149.5] | 150.1 [149.8–150.2] | 155.9 [155.5–156.0] |
| 168 + 129 | 8811.9 [8805.1–8816.7] | 2150.0 [2149.5–2150.2] | 433.5 [433.3–433.5] |

Paired differences within each round, median tokens/s [min–max]:

| Estimate | Ribn | NInfer | NInfer DFlash |
| --- | ---: | ---: | ---: |
| Marginal prefill: 896 / (1064+1 minus 168+1 seconds) | 48.01 [47.98–48.03] | 8028 [7968–8048] | 7722 [7685–7762] |
| Incremental decode: 128 / (168+129 minus 168+1 seconds) | 23.96 [23.94–23.97] | 60.61 [60.61–60.63] | 325.25 [324.87–325.32] |

These are estimates from separate requests, not kernel timings or a
steady-state load test. As a cross-check, NInfer's median `predicted_ms`
for the 128 decode intervals was 2111.85 ms ordinary and 393.70 ms with
DFlash (60.61 and 325.12 tokens/s). DFlash accepted 109 of 270 proposed
tokens per timed continuation. No contention, queueing or SLO claims.

## Resident SGEMM

On the same RTX 4090 and date, repeat the Ribn client above with cuBLAS
available. For resident prompts of at least 32 rows the decoder expands
one packed matrix at a time to F32 and reuses it across tokens with SGEMM.
The largest expansion is 19,968 × 6,656 floats (507 MiB), not a second
resident model. Ready process memory was 14,862 MiB, not a peak measurement.
Streamed placement, small prompts and the last-row vocabulary projection
retain packed dots. The 32-row threshold is conservative, not a measured
optimum: raw one-output requests with the long fixture's token sequence at
31/32/33 rows took median 632/272/276 ms after one warmup each (three repeats).

| Prompt + output | Median ms [min–max] |
| --- | ---: |
| 168 + 1 | 420.2 [418.7–420.4] |
| 552 + 1 | 922.5 [921.8–924.8] |
| 1064 + 1 | 1734.9 [1732.7–1736.7] |
| 168 + 129 | 5740.2 [5736.9–5740.8] |

The single-digit check still stopped at 53 tokens with answer `7`.
All timed requests hit their caps. Paired marginal prefill was 681.5
[680.7–681.9] tokens/s and incremental decode 24.06 [24.06–24.07].
This is a 12.8× reduction in 1,064+1 latency versus the packed baseline;
decode is effectively unchanged. Ordinary NInfer remains substantially faster.

Separate CUPTI 13.5.76 activity captures of the [resident long gate](glimmer-reference.md#resident-execution)
span first RMS norm start through vocabulary projection end on the 2,048-row
prefill. Sum nonoverlapping concurrent-kernel and memcpy records; subtract
their total from elapsed time for uncovered intervals. Driver calls overlap
device work and must not be added to those intervals. Excludes weight load,
embedding upload, final readback and the two teacher-forced steps.

| GPU timeline, ms | Packed dots | Resident SGEMM |
| --- | ---: | ---: |
| Decoder projections + vocabulary head | 42079.8 | 2380.2 |
| Attention | 711.5 | 774.5 |
| Other kernels and copies | 77.7 | 78.7 |
| Uncovered intervals | 41.4 | 95.6 |
| Elapsed | 42910.5 | 3329.0 |

The original 417 projections took 98.1% of elapsed time. Afterward 416
expansions took 130.9 ms, 416 SGEMMs 2247.7 ms and the packed head 1.6 ms.
These are single instrumented traces, not hardware counter measurements;
uncovered time is not necessarily launch overhead. Raw traces, collector
and endpoint receipts: `benchmarks/results/qualification/glimmer-trace-d465a205/`.

## Four-head attention

On 2026-12-26, reran the same Ribn sweep on the RTX 4090 before
(`0f3a7c6b`) and after grouping four query heads per block within each
16-head KV group. Each warp reads a key or value once for all four heads.
The softmax and weighted-value sum also use parallel reductions. Both
runs used the same new date; the previous day's NInfer digests do not
qualify this pair against NInfer.

| Metric (three-round median) | One head | Four heads |
| --- | ---: | ---: |
| 168 + 1, ms | 420.7 | 418.6 |
| 552 + 1, ms | 923.5 | 895.3 |
| 1064 + 1, ms | 1735.1 | 1612.5 |
| 168 + 129, ms | 5753.0 | 5672.2 |
| Marginal prefill, tokens/s | 681.7 | 750.6 |
| Incremental decode, tokens/s | 24.00 | 24.37 |

The 1,064+1 ranges were 1731.0–1739.3 and 1612.1–1612.7 ms. Both answer
checks returned `7` in 53 tokens and all measured requests reached their
caps. Treat the small short-prompt and decode differences as controls.

Using the same CUPTI long gate as above, four-head attention took 277.5 ms
of 2828.7 ms, down from 774.5 ms. SGEMM now takes 2268.9 ms. Parallel
reductions alone (771.4 ms) and adding vectorized key loads and unrolling
(661.7 ms) did less for prefill. Those single-head variants were faster
on the two long continuation steps (mean attention 6.3 and 7.8 ms vs
9.1 ms grouped and 14.2 ms original), but that narrow result does not
justify a second decode kernel. Raw captures and endpoint receipts:
`benchmarks/results/qualification/glimmer-attention-0f3a7c6b/`.

## Split FP16 prefill

On 2026-12-26 compare `c80c2c09` (four-head attention, F32 SGEMM)
against split projections on the same resident RTX 4090. Below 512 rows
keep SGEMM from 32 rows and packed dots below that. Streamed weights and
the vocabulary head stay packed. This is a numerical approximation, not
a new checkpoint or an FP16 KV cache.

Each expanded weight and activation has a high FP16 component and a
rounded FP16 residual scaled by 2048. Scale activations by 1/32 before
splitting for range. One doubled-width dot computes both cross terms;
another adds the high × high term. The F32 epilogues undo the scales
with factors 1/64 and 32 respectively. This omits the residual × residual
term. Expanded weight storage stays at most 507 MiB; the new input
scratch is at most 156 MiB (2048 × 19968 × 4 bytes). These are individual
buffer bounds, not peak memory. See the [logit gates](glimmer-reference.md#resident-execution).

| Chat median, three repeats | F32 | Split from 512 |
| --- | ---: | ---: |
| 168 + 1, ms | 418.0 | 416.7 |
| 552 + 1, ms | 894.1 | 801.0 |
| 1064 + 1, ms | 1611.0 | 1383.0 |
| 168 + 129, ms | 5666.1 | 5667.2 |
| Marginal prefill, tokens/s | 751.0 | 927.5 |
| Incremental decode, tokens/s | 24.39 | 24.38 |

The 1064+1 ranges were 1610.7–1611.2 and 1382.8–1386.8 ms. Both
single-digit checks stopped with `7`; all timed requests hit their caps.
Marginal prefill now crosses a dispatch boundary. It is not the throughput
of a single GEMM. The separate 2048-row CUPTI span was 2524.7 ms, with
1892.1 ms in GEMMs, 129.7 ms in weight conversion, 57.6 ms in input
conversion and 249.5 ms in attention.

An exploratory split path at 32 rows took 324 ms versus the earlier
272 ms SGEMM control. To check the conservative 512-row cutoff, send the
long fixture's explicit ID prefixes to raw completions with one greedy
output, cycling through these lengths once to warm and three times to
measure. Median milliseconds:

| Prompt | 511 | 512 | 513 | 1024 | 1536 | 2047 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 834.7 | 833.9 | 880.7 | 1439.6 | 2177.6 | 2862.9 |
| Split from 512 | 836.8 | 692.1 | 789.9 | 1271.9 | 1886.7 | 2516.3 |

These are single-lane results, not a claim about other GPUs, quality
parity or the optimal crossover. Raw receipts and capture:
`benchmarks/results/qualification/glimmer-split-c80c2c09/`.

## Packed decode

On 2026-12-26 compare `7446be1b` with an eight-warp Q4_K dot on the same
RTX 4090. A warp reads 128 packed bytes per block, four adjacent bytes
per lane. Each lane consumes two groups of four F32 activations. The
eight partial sums change the reduction order; see the
[common-history and oracle gates](glimmer-reference.md#common-history-decode-replay).
This affects all single-token projections, the vocabulary head, short
prompts below 32 rows and streamed execution. It does not change the
resident SGEMM or split GEMM dispatch thresholds.

| Chat median, three repeats | One warp | Eight warps |
| --- | ---: | ---: |
| 168 + 1, ms | 417.3 | 416.8 |
| 552 + 1, ms | 801.4 | 803.3 |
| 1064 + 1, ms | 1383.9 | 1383.9 |
| 168 + 129, ms | 5667.0 | 3275.9 |
| Incremental decode, tokens/s | 24.38 [24.37–24.38] | 44.75 [44.72–44.77] |

All timed requests hit their caps. Both checks returned `7` after 53
generated tokens. For raw one-token completions using the long fixture
prefixes, cycle through 1/6/16/31/32 prompt tokens once to warm and three
times to measure. Median milliseconds went from 40.7/135.6/334.4/648.7/270.6
to 22.3/80.9/203.1/384.2/270.1. The jump at 32 still favors SGEMM.

CUPTI, mean of the two teacher-forced continuations after the 2048-row
prefill: first RMS norm through vocabulary head fell from 48.70 to
30.17 ms. The 417 packed projections fell from 35.42 to 16.83 ms,
including FFN gate/up/down from 26.00 to 12.76 ms. The test also reads
back KV between steps to check overwrites; those copies are outside
these spans. These long-context device spans are not HTTP throughput.
Raw receipts: `benchmarks/results/qualification/glimmer-dot-7446be1b/`.

## Decode launch and attention costs

On 2026-12-26 run the Ribn client with `--long-decode` against `6d2841fd`
and the optimized build on the same RTX 4090. The flag adds 1,632 copies
of the padding token to the original counting prompt, for 1,800 prompt
tokens on this date. Warm both caps, then append a 1/129-token pair to
each of the three measurement rounds. Use the same incremental decode
formula as at 168 prompt tokens.

| Median, three repeats | Before | After |
| --- | ---: | ---: |
| 168 + 1, ms | 415.9 | 412.9 |
| 168 + 129, ms | 3275.1 | 2954.3 |
| 1064 + 1, ms | 1384.4 | 1365.8 |
| 1800 + 1, ms | 2309.5 | 2269.7 |
| 1800 + 129, ms | 6092.4 | 4918.3 |
| Incremental decode at 168, tokens/s | 44.76 [44.75–44.77] | 50.38 [50.32–50.39] |
| Incremental decode at 1800, tokens/s | 33.85 [33.83–33.86] | 48.37 [48.33–48.41] |

Both answer checks returned `7` in 53 tokens. All timed requests reached
their caps. This tests one lane, not queueing or sustained load.

Separate three-repeat short sweeps isolated the changes in sequence:
44.73 tokens/s baseline, 46.14 with scalar launch arguments for RMS norm,
residual add and SiLU, 48.54 after skipping zero fills on fully written
outputs, and 50.32 after splitting attention. The generic backend retains
the metadata-pointer ABI. Glimmer no longer uploads 469 small metadata
buffers per step (468 in the 52 blocks and one for the final norm).

From 128 keys, a single-row append divides each query head into eight
chronological ranges, then merges partial weighted sums and softmax
masses at a common peak before applying the gate. Scratch is 130 KiB
per attention call, independent of context length. Shorter histories
and multi-row prefill still use the four-head path. In separate CUPTI
captures of the two post-window steps, mean attention time including
merge fell from 9.13 ms to 1.12 ms. The first-norm-through-head span
fell from 30.17 ms to 20.04 ms. See [numerical checks](glimmer-reference.md#resident-execution)
and `benchmarks/results/qualification/glimmer-step-6d2841fd/`.

## Reuse split activations

On 2026-12-26 compare `3c9bc807` with one split per distinct activation.
Q, K, V and attention gate reuse the same normalized input; FFN gate and
up share another. Scratch is local to each group, with no reuse across
layers or requests. In separate 2048-row CUPTI captures, input conversion
fell from 416 launches (57.5 ms) to 208 (30.7 ms). The full prefill span
fell from 2450.3 to 2432.6 ms.

Same RTX 4090, `--long-decode`, three warm measured rounds per build,
candidate first. Median one-token latency in ms [min–max]:

| Input | Before | After |
| --- | ---: | ---: |
| 168 | 413.8 [412.8–414.2] | 412.9 [412.6–412.9] |
| 552 | 795.5 [794.9–795.5] | 796.3 [795.5–796.6] |
| 1064 | 1366.4 [1365.9–1369.8] | 1353.5 [1352.0–1357.3] |
| 1800 | 2269.7 [2268.4–2271.0] | 2248.2 [2248.1–2250.4] |

Decode at 168/1800 held at 50.28/48.34 tokens/s versus 50.30/48.32.
An earlier variant also released the normalized F32 allocations sooner.
It slowed short decode from 50.31 to 50.12 across two opposite-order
sweeps, so the adopted version retains the prior F32 lifetimes.

Two alternatives were not promoted:

- Dropping either cross term for the three FFN projections failed the
  independent long logit gate at position 2047. Omitting the weight
  residual gave 3.08e-3 maximum absolute error; omitting the activation
  residual gave 3.33e-3. Both exceed 1e-3 before continuation checks.
- A synthetic CUDA-event sweep of up to 16 cuBLASLt heuristics per
  projection and pass (32 MiB workspace cap, matching TN strides and
  alpha/beta) gave little benefit at 2048 rows. Weighting by the 52
  blocks, default GemmEx took 1802.8 ms, first Lt heuristic 1802.5 ms,
  and retiming each shape's fastest candidate gave 1780.5 ms. The
  corresponding 1064-row totals were 1054.0/1046.5/1004.1 ms. Repeated
  buffers, synthetic operands and per-shape selection do not establish
  model latency or numerical parity. No algorithm cache or runtime search.

Receipts: `benchmarks/results/qualification/glimmer-lt-3c9bc807/`.

## Reproduce

Use the pinned local weights. Run each server separately and wait for
readiness. Use the same local date throughout. From the workspace root:

```sh
cargo build --release --locked -p ribn-cli --features cuda
cargo test --release --locked -p ribn-models --lib glimmer::tokenizer -- --ignored

# NInfer: append --spec dflash --draft-tokens 15 for the second run.
ninfer-serve "$NINFER_GLIMMER" --host 127.0.0.1 --port 18080 --model-id glimmer \
  --max-context 2048 --kv-capacity 2048 --max-concurrency 1 --no-prefix-reuse \
  --continuation-cache off --vision off --greedy --no-repetition-guard

# Ribn: at least 18 GiB free before loading.
target/release/ribn serve "$RIBN_GLIMMER_GGUF" --model-name glimmer --bind 127.0.0.1:18080
```

In a second terminal run `python3 benchmarks/glimmer_serving.py ENGINE --port 18080`
with `ninfer`, `dflash` or `ribn`. Save JSONL separately. The existing
[AIPerf runner](README.md#audited-endpoint-runner) requires raw completions,
which this NInfer server does not expose. Quality and a same-artifact
control remain separate gates.

## Mixed chat arrivals

On 2026-12-26, use the resident RTX 4090 configuration above with the
`dbf1e509` decoder. The [client](glimmer_workload.py) owns a fresh
loopback server. Build with the benchmark-only feature: after successful
drain, `ribn serve` writes the engine's bounded step trace to stdout as
JSON (up to 65,536 sequence entries, no prompt or generated token IDs).
The client joins SSE IDs to that trace and rejects truncation.

```sh
cargo build --release --locked -p ribn-cli --features cuda,step-trace
python3 benchmarks/glimmer_workload.py > mixed.jsonl
```

Use fixed-date greedy chat with low reasoning effort. Warm both prompts,
then run three rounds of serial controls followed by a burst on independent
connections. At 0 ms ask for 1 through 20 after 896 padding tokens. At
500 and 6,300 ms ask for just `7`. The first peer starts during prefill
and the second during visible counting. Reject dispatch skew of 10 ms
or more and missed overlaps. Here all starts were within 0.24 ms.
All 17 requests including warmup returned exact answers, stop, usage and
`[DONE]`. No retries. A failed check invalidates the run. The original
count-to-200 task gave no visible text at 256 generated tokens, so it
cannot serve as this stream control.

Medians in ms, with observed ranges for first visible content. Client
times start just before the POST, not at the scheduled offset. End includes
stream EOF. The first runner call covers the entire prompt and first sample.

| Request (prompt + generated) | Submit to first runner | First call | First visible content | End |
| --- | ---: | ---: | ---: | ---: |
| Serial count (1064 + 278) | 0.5 | 1355 | 5820 [5818–5821] | 7007 |
| Serial digit (160 + 53) | 0.5 | 398 | 1413 [1411–1413] | 1433 |
| Mixed count | 1.0 | 1366 | 5833 [5833–5834] | 7020 |
| Early digit | 6520 | 398 | 7930 [7930–7932] | 7950 |
| Late digit | 2150 | 397 | 3561 [3560–3564] | 3581 |

The early peer spent 6.52 s **before** its first runner call. This
includes preparation, worker backlog and scheduling, not just time in
the scheduler queue. Its own first call took essentially the same time
as the serial digit's. Even alone, the count took another 4.46 s after
the first sample to show text. Improving prefill alone cannot eliminate
either delay.

The count produced 58 nonempty content frames. The largest consecutive
gap across mixed runs was 20.55 ms versus 20.55 ms serial (rounded).
The digit produced one frame, so its gap is undefined. Role, empty deltas,
finish and usage are not answer text; frame counts are not generated
token counts. The active stream stayed smooth because the peers waited
for the single lane. This small burst does not qualify sustained load,
cancellation, a different scheduling policy or comparison with NInfer.

Receipts: `benchmarks/results/qualification/glimmer-mix-dbf1e509/final.jsonl`.
This initial run used the default request limit. The client now sets
three slots for the matched replay below.

## Direct chat replay and cancellation

On the same RTX 4090, replay the burst through Rust
[`submit_chat`](../crates/ribn-engine/examples/glimmer_replay.rs) and
loopback SSE with **three admitted requests and one execution lane**.
Run each separately with the pinned GGUF and enough free memory for
resident placement. The driver supplies both clients the same messages,
limits, greedy settings, answer checks and schedule. The Rust client
uses a current-thread Tokio runtime. Both use the engine's chat filter.

```sh
cargo build --release --locked -p ribn-engine --features cuda,step-trace --example glimmer_replay
cargo build --release --locked -p ribn-cli --features cuda,step-trace
python3 benchmarks/glimmer_workload.py > http.jsonl
python3 benchmarks/glimmer_workload.py --rust > rust.jsonl
```

HTTP then Rust, fresh processes, three measured rounds each on 2026-12-26.
All 17 requests per client including warmup matched the expected answers,
finish and usage. Dispatch skew stayed below 2 ms. Medians in ms:

| Request | Submit to runner, HTTP / Rust | First visible, HTTP / Rust | End, HTTP / Rust |
| --- | ---: | ---: | ---: |
| Serial count | 1.2 / 0.5 | 5828 / 5820 | 7012 / 7008 |
| Serial digit | 0.7 / 0.7 | 1416 / 1416 | 1436 / 1436 |
| Mixed count | 1.0 / 0.9 | 5829 / 5831 | 7015 / 7019 |
| Early digit | 6515 / 6520 | 7925 / 7931 | 7945 / 7951 |
| Late digit | 2144 / 2150 | 3555 / 3561 | 3575 / 3582 |

Early first text ranged from 7915–7926 ms over HTTP and 7927–7938 ms
directly. The largest mixed count gap was under 21 ms in both. The
multi-second delay persists without HTTP: a peer waits for earlier
generation on the one lane. Do not subtract the columns to estimate
adapter cost. These are separate runs; Rust times submission through
`Finished`, HTTP times the POST through EOF.

The Rust run then starts another count. After first text it queues two
digits, observes one running and two waiting, and checks that a fourth
request is refused. Dropping one queued stream restores a slot while the
count runs. Dropping the count restores another while both peers still
hold permits. Each freed slot accepts a replacement. The drained trace
shows **zero** calls for the abandoned queued request and 227 calls for
the count versus 226 samples just before drop. The sample count uses
the engine's inter-token counter delta plus the first token: only the
count can run in that interval. The gate allows one outstanding step;
dropping a stream does not interrupt a synchronous kernel.

All three surviving digit streams returned exactly `7` with 160 + 53
tokens. Drain reported 20 completions, two cancellations and all 3,329
pages free with none pending. This checks Rust stream abandonment, not
HTTP transport disconnects, stalled consumers or a cancellation latency SLO.

Receipts: `benchmarks/results/qualification/glimmer-replay-b817dcd2/`
(`http.jsonl`, `final.jsonl`).

## HTTP disconnects and sampled VRAM

Use the same resident RTX 4090 setup with a separate, instrumented
[pressure run](glimmer_pressure.py). It owns the loopback server, needs
Linux `stdbuf` and `nvidia-smi`, and does not supply comparison latencies.

```sh
cargo build --release --locked -p ribn-cli --features cuda,step-trace
python3 benchmarks/glimmer_pressure.py > pressure.json
```

The default keeps the historical 6,300 ms late arrival. For a
separate check independent of absolute decode speed, use
`--on-visible`. Dispatch the late peer within 10 ms of receiving
the first nonempty count answer frame. Still require it strictly
between first and last visible frames. The early peer, admission,
disconnects, answers, usage, trace and sampling checks are unchanged.
Do not compare fixed-offset and triggered timing as the same workload.

On 2026-12-26 at `a9b9b53b`, all 17 warmup, serial and mixed SSE
requests passed the same answer, usage, timing-window and trace checks.
Three additional rounds each opened a count stream, waited for its first
visible digit and queued two digit requests. With one running and two
waiting, a fourth received HTTP 503 for exhausted request slots.

1. Shut down the queued client's socket after its assistant role frame.
   Require one cancellation and one remaining waiter, then admit a replacement.
2. Shut down the count socket. Require a second cancellation, then admit
   another replacement while the other two requests remain live.
3. Check all three surviving answers through usage, `[DONE]` and EOF.
   Require five admissions, two cancellations, no waiting or running
   requests, no pending frees and all arena pages free in each round.

All nine survivors returned `7` with 160 + 53 tokens. All 3,329 pages
returned each time. In the drained trace no abandoned queued request
reached the runner. Each interrupted count ran 227 of 278 steps. The
last runner call ended at most 18.3, 19.3 and 16.5 ms after shutdown
respectively (100 ms regression limit). This conservative bound subtracts
the client's role-receipt-to-shutdown interval from the final runner end
relative to submission, allowing for trace rounding. The role is received
after submission. This bounds runner work, not the time to release every
resource or the latency of arbitrary network failures.

Sample server PID memory at a requested 10 ms interval from readiness
through post-request idle. Use the sample timestamps, require one GPU,
coverage across the phase boundaries and gaps no larger than 50 ms.
The 98 s run had 9,591 in-phase samples and a maximum gap of 11 ms.

| Phase | Highest sampled process MiB |
| --- | ---: |
| Ready | 14,862 |
| Serial digit | 15,568 |
| Serial count | 16,176 |
| Mixed bursts | 16,176 |
| Disconnect rounds | 16,176 |
| 2,047 prompt + 1 generated | 16,528 |
| Final idle | 14,896 |

All three mixed bursts and all three disconnect rounds ended at 14,864
MiB. The final full-context probe uses the serial counting task with
1,879 padding tokens and the local date; require length finish and one
generated token, not a visible answer. These are sampled process maxima,
not exact allocation peaks. Short spikes may be missed. This run excludes
loading and teardown and does not establish sustained capacity, multi-lane
headroom or a lower automatic placement threshold.

Receipts: `benchmarks/results/qualification/glimmer-pressure-a9b9b53b/final.json`.

## Two serial lanes: not promoted

**Keep one lane.** On the RTX 4090 a second KV lane let the early digit
start sooner, but the count took 2.71 s longer to show text. A peer
arriving during visible counting introduced a 419 ms pause. The time to
finish the whole burst barely changed.

Reproduce the one-lane control with the same release `cuda,step-trace`
build and pinned GGUF:

```sh
python3 benchmarks/glimmer_workload.py --overlap > overlap.jsonl
```

This HTTP diagnostic replaces the serial repeats with two matched cases:

- **Burst:** keep the 0/500/6,300 ms offsets. Report whether the final
  request started during visible text (`during_visible`). Do not discard
  a run just because earlier work shifted the first answer.
- **Visible:** omit the 500 ms peer. Still send the digit at 6,300 ms,
  requiring the send to fall between the first and last visible count
  frames. Otherwise the burst can hide the prefill stall entirely.
  Arrival overlap does not prove shared execution: compare the peer's
  `prefill_calls_with_count` (same trace step ID) with `prefill_calls`.

On 2026-12-26 compare `27b3e60a` with a disposable resident runner. Keep
three admission slots and the 2,048-token step budget. Give the scheduler
two 3,329-page recurrent grants, each addressing independent KV, position
and owner via its ordered page range. Share checkpoint, weights and CUDA
stream. Validate both grants before mutation, then run each sequence in
plan order and return a single synchronous result. No fused projection,
parallel streams or new scheduling policy. The second lane is **not**
a shipping option.

Fresh processes, control then candidate, no memory sampler. All 17
requests per build passed exact visible answer, usage and terminal
checks. Three measured repeats; median ms. First text is relative to
each send. Span is the last EOF relative to the group's scheduled start.

| Case | Lanes | Count first | Early first | Late first | Count end | Max count gap | Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | 1 | 5831 | 7927 | 3558 | 7017 | 20.6 | 9878 |
| Burst | 2 | 8540 | 3336 | 2482 | 9861 | 40.4 | 9861 |
| Visible | 1 | 5832 | — | 2130 | 7019 | 20.6 | 8450 |
| Visible | 2 | 5821 | — | 2115 | 8057 | 419.3 | 8435 |

In the burst the early digit's submission-to-runner delay fell from
6,516 to 868 ms. The late digit arrived **before** the first visible
count frame in all three two-lane bursts. In the visible control, the
largest count gap ranged from 20.57–20.61 ms with one lane versus
418.80–419.36 ms with two. The mixed step containing the 160-row peer
prefill took 418.96–419.35 ms. Its duration belongs to the entire step,
not to each sequence separately. Decode-first scheduling cannot deliver
the active token until the runner returns.

Separate instrumented runs tested the existing mixed-prefill cap.
With 32 prefill rows per mixed step the median worst visible gap fell
to 288 ms, but late first text took 3,045 ms and burst span reached
11,731 ms. At one row the gap fell to 40 ms while late first text took
2,718 ms and burst span reached 13,838 ms. In the visible control,
the peer shared five of five prefill calls with the count at cap 32,
and 34 of 35 at cap one (the tail ran after the count ended). These
are only two cap settings. Neither met both goals. Sampled process maxima for this
workload were 16,176 MiB with one lane and 16,368 MiB with two.

An isolation probe interleaved 2,047- and 160-row inputs, single-token
continuations and lane reuse. All 202,048 finite logits per checked
row equaled their solo runs. This checks state isolation on those
histories, not general two-lane numerical qualification. No two-lane
cancellation or sustained-load claim. Revisit with a way to reduce
mixed-step work or its blocking time, not another concurrency setting
alone.

Local receipts and disposable sources:
`benchmarks/results/qualification/glimmer-lanes-27b3e60a/`.

## Tiled short prefill

On 2026-12-26 compare `845993a7` with two changes to resident CUDA
projections on the same RTX 4090. From 32 through 192 prompt rows,
expand Q4_K weights into at most **52 MiB** of F32 scratch per matrix
instead of up to 507 MiB. Tile the output columns, not the reduction.
Each SGEMM writes into the full output stride; the same stream consumes
a tile before expanding the next. Round down to a multiple of 128
columns: 3,328, 2,048 and 640 columns for input widths 4,096, 6,656
and 19,968 respectively. At **193 rows** switch to the existing corrected
split FP16 path, which still uses up to 507 MiB. Packed dots below 32,
streamed execution and the vocabulary head are unchanged.

To reproduce, run the raw ID prefix procedure in [split FP16 prefill](#split-fp16-prefill)
with the lengths below. Warm each length once, then cycle three times.
Medians in ms for one greedy output, including HTTP:

| Input | 33 | 65 | 97 | 112 | 144 | 160 | 176 | 193 | 224 | 352 | 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 273 | 302 | 316 | 321 | 394 | 397 | 417 | 467 | 480 | 643 | 810 |
| After | 195 | 263 | 323 | 330 | 339 | 346 | 370 | 413 | 422 | 540 | 665 |

The sweep found a small regression at 97 and 112 rows. Avoid a separate
dispatch rule for those two samples. In exploratory runs, split FP16
alone took 389 ms at 160 and 414 ms at 168. Of 32, 39, 52 and 64 MiB
tile bounds, 52 MiB gave the best 160-row median. At 192 rows tiled
SGEMM took 381 ms versus 421 ms split. At 193 rows it took 454 ms
versus 413 ms split. These timings do not measure cache hits or establish
an optimal threshold for other devices.

Repeat `glimmer_serving.py ribn --long-decode` as above, baseline first.
The 168+1 median fell from 413.2 ms (412.9–413.7) to 366.3 ms
(366.3–367.0); 168+129 fell from 2,958 to 2,914 ms. The 1,064+1 median
was 1,355 ms for both. Short/long incremental decode was 50.30/48.37
versus 50.25/48.36 tokens/s. The marginal prefill estimator crosses
dispatch paths: a faster short prompt can lower the reported rate
without slowing the long prompt.

The [numerical gates](glimmer-reference.md#resident-execution) passed.
The [HTTP pressure run](#http-disconnects-and-sampled-vram) recovered
all pages after each disconnect round. Sampled serial digit peak fell
from 15,568 to 15,024 MiB; mixed and full-context maxima stayed at
16,176 and 16,528 MiB.

Repeat `--overlap` on one lane then the same disposable uncapped
[two-lane probe](#two-serial-lanes-not-promoted). The median worst count
gap with a late-only peer fell from the previous 419.3 to **371.6 ms**
(370.9–371.8), versus **20.7 ms** on one lane. Peer first text took
2,074 versus 2,086 ms respectively. In the three-request burst the
second lane still delayed count first text from 5.84 to 8.41 s. Keep
one lane: faster projection work shortens the blocking step but does
not remove it.

Local receipts: `benchmarks/results/qualification/glimmer-short-845993a7/`.

## Paired packed projections (not promoted)

A disposable two-grant runner on `16790bf3` let a decode advance during
peer prefill without changing the synchronous receipt. Concatenate rows in
plan order for projections, split attention at the sequence boundary with
independent positions and KV, then gather each sequence's last hidden row
for the head. At 2, 4 or 8 total rows the existing eight-warp Q4_K loop
loaded one packed block for multiple row accumulators. Other small widths
used the original packed dots. Both heads ran even for non-emitting chunks.

Run the same RTX 4090 `--overlap` schedule with one lane and with mixed
prefill caps of 1, 3 and 7 peer rows per step. Medians of three repeats
in ms. Burst span ends at the last completion relative to scheduled start.
The final two columns use **only the late arrival**: in every paired burst,
the 6,300 ms arrival preceded the count's first visible text.

| Runner | Burst count first | Early peer first | Burst span | Worst count gap | Late peer first |
| --- | ---: | ---: | ---: | ---: | ---: |
| One lane | 5,838 | 7,888 | 9,791 | 20.6 | 2,087 |
| Pair +1 | 6,712 | 6,018 | 9,466 | 24.6 | 2,179 |
| Pair +3 | 7,158 | 3,983 | 9,358 | 35.6 | 2,415 |
| Pair +7 | 8,474 | 3,752 | 9,782 | 96.0 | 2,722 |

The one-lane and +1 rows come from a matched rerun. In the late-only
control, +1 shared 34 of 35 prefill calls, but only **34 of 160 prompt
rows**. The last call processed the remaining 126 after the count finished.
`prefill_rows_with_count` sums peer rows in shared steps through first
emission. `max_shared_prefill_ms` reports the longest such whole runner
step (null if none), not incremental peer cost. Its +1 median was 24.65 ms.
The earlier +3 and +7 runs shared 34/35 and 23/23 calls respectively.

All answers and usage matched. A separate device test compared every
finite vocabulary logit exactly against solo execution for active prefix
lengths 2,046, 126, 160 and 1,064 paired with 1, 3, 7 and 1 new peer rows
respectively, then one continuation each in reversed order. This does not
cover every chunk history or remainder. No two-lane cancellation, pressure,
memory or sustained-load qualification. The configuration combines batching,
kernel specialization and scheduling; timings do not isolate their effects.

Keep one lane. +3 shortened the burst by 4.4% but delayed count first
text by 1.32 s. Even +1 delayed both the active count and the late-only
peer. Compare mixed step cost against solo decode and report how much
prompt work actually finished concurrently before revisiting these caps.

Local prototype, numerical receipt and HTTP rows:
`benchmarks/results/qualification/glimmer-pair-16790bf3/`.

## Reuse attention workspace

On 2026-12-27, compared `dc3c6037` with the same four-head kernel
storing rotated queries in the score/partial union. Every warp copies
the queries before a block barrier permits score writes. On RTX 4090
(`nvcc -O3 -arch=sm_89`), ptxas reported 34,896 → 32,848 shared bytes
per block, 41 registers per thread unchanged. Split decode used 4,608 →
4,096 bytes and 38 registers. These are compiler reports, not measured
occupancy or cache behavior.

A standalone sweep used identical F32 inputs, 256 threads, eight warps
and CUDA events, shuffling variant order each round. Median microseconds
per invocation over nine measured rounds after warmup, starting at
position zero:

| Rows | Two heads | Four | Eight | Four, reused workspace |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 368 | 318 | 476 | 252 |
| 1,064 | 1,716 | 1,262 | 1,917 | 1,003 |
| 2,048 | 6,467 | 4,631 | 6,880 | 3,663 |

Eight heads required dynamic shared memory opt-in. Sixteen with full
scores exceeded the 101,376-byte opt-in limit. With a 1,024-key bound,
sixteen, eight and four heads took about 1,543, 1,009 and 874 µs at
1,024 rows. Keep the full range without length-specific dispatch.
Standalone outputs matched bitwise, including separate checks of the
four-head result and split partials at 128, 129, 1,064 and 2,048–2,050
keys for both cache capacities.

Run `glimmer_serving.py ribn --long-decode` against fresh servers,
baseline then candidate and again in reverse order. Three-round median
HTTP latencies in ms, including one sampled token:

| Prompt | Baseline → reuse | Reverse run, baseline → reuse |
| ---: | ---: | ---: |
| 168 | 367.0 → 366.8 | 368.3 → 366.5 |
| 552 | 796.0 → 792.8 | 796.9 → 792.5 |
| 1,064 | 1,354.4 → 1,346.5 | 1,359.3 → 1,347.8 |
| 1,800 | 2,249.0 → 2,226.0 | 2,254.5 → 2,224.9 |

Short and long incremental decode stayed near 50.1 and 48.3 tokens/s.
All nine Glimmer device gates and seven CUDA parity tests passed.
Resident long oracle and common-history replay worst errors remained
1.53e-4 and 3.96e-5. Local receipts:
`benchmarks/results/qualification/glimmer-width-dc3c6037/`.

## Mixed step cost and output selection

On the same RTX 4090 at `0c448a50`, repeat the disposable paired runner
with explicit output selection. Gather the last hidden row only for
sequences emitting a sample. An empty selection still synchronizes the
stream after KV writes. This resembles [llama.cpp's output row gather](https://github.com/ggml-org/llama.cpp/blob/3c13a6e30951f860e91391cc898ed1407daa3c73/src/models/llama.cpp#L158-L168),
but here selection is after the last FFN. Keep packed weights shared
across row accumulators as in [weight-only batched GEMV](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.0.0/cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv/kernel.h#L90-L131),
without changing F32 activation or reduction precision.

Replay a single append at fixed positions with distinct-token prefixes
of 168, 1,064 and 1,800 rows and a peer at 64. Restore the starting
positions before every trial so appends overwrite the same slots. At
1,064, median wall time over eight post-warmup trials, including host
logit processing but not sampling:

| Decoder call | ms |
| --- | ---: |
| Solo | 20.29 |
| One peer row, both outputs | 24.23 |
| One peer row, active output only | 23.38 |
| Three peer rows, both outputs | 34.20 |
| Three peer rows, active output only | 33.90 |

In a separate CUPTI run (three repeats), summed non-head packed
projection activity rose from 16.1 ms solo to 18.6 ms with one peer
row and 28.7 ms with three (both outputs). Append and attention rose
from 0.77 to 1.26 ms with one peer row. Selecting just the active
output reduced the two-row head kernel from 0.90 to 0.80 ms. This
does not explain the entire wall-time saving. Activity totals exclude
host work and gaps; no hardware counters were available.

The endpoint candidate also unrolled the two-row block loop by four
and used four warps for four rows, each warp computing two of the
original eight partitions in sequence. This preserves reduction order.
In a separate rotating-order sweep, 1,064-row active-only medians fell
from 23.49 to 23.23 ms (+1) and 33.57 to 31.96 ms (+3). For the four
[paired cases](#paired-packed-projections-not-promoted), all output masks
and subsequent reversed-order continuations matched solo logits exactly
after first overwriting target KV slots with unrelated tokens.

Repeat `--overlap` with the combined candidate. Three-round medians in
ms; gaps and late peer first text use the late-only control:

| Runner | Burst count first | Early peer first | Burst span | Worst count gap | Late peer first |
| --- | ---: | ---: | ---: | ---: | ---: |
| One lane | 5,827 | 7,878 | 9,780 | 20.6 | 2,080 |
| Pair +1 | 6,534 | 5,846 | 9,235 | 23.5 | 2,123 |
| Pair +3 | 6,857 | 3,829 | 9,185 | 32.6 | 2,313 |

To test arrival and prompt sensitivity, run each shape in a fresh
server so the bounded trace cannot accumulate across shapes:

```sh
for n in 168 552 1064; do
  python3 benchmarks/glimmer_workload.py --pair-prompt "$n"
done
```

Each invocation warms the count then runs two separate count/digit pairs,
with the digit at 100 and 3,000 ms. Padding changes the hidden history:
the count generates 369, 294 and 278 tokens respectively. Compare each
shape to its own control. `calls_with_count` includes shared decode calls;
`prefill_rows_with_count` counts only peer prompt rows in shared steps.
No requirement that the count already be visible here; retain `--overlap`
for that check.

Across the six pairs (one observation each), +1 shared all 160 digit
prompt rows, shortened pair completion by 225–722 ms and delayed count
first text by 383–697 ms. All answers and usage matched. Keep one lane:
the active regression persists outside the original burst. No two-lane
pressure, cancellation, memory or sustained-load qualification. Local
receipts: `benchmarks/results/qualification/glimmer-emit-0c448a50/`.

## Packed row and column tiles

Compare `e814aa78` with two-column packed Q4_K tiles on the RTX 4090.
For two rows, each block computes two rows by two columns; for three or
more packed rows, four by two. Share activation loads across columns and
decoded weights across rows. Read each aligned 16-byte scale/min header
as a uint4. The last tile clamps inactive reads and suppresses their
stores. Keep the eight-warp F32 reduction order, original single-row and
odd-column fallback, and resident cuBLAS thresholds. The tiled path also
applies to streamed multi-row projections.

For raw HTTP, request one greedy token after distinct IDs
`(7919 * i + 17) % 100000` starting at zero. Cycle lengths
1–9, 12, 16, 17, 24, 28 and 30–33 once to warm and three times to
measure. Require exact usage and length finish. Selected medians in ms:

| Prompt rows | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 24 | 31 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 20.4 | 31.8 | 43.6 | 56.1 | 81.0 | 104.9 | 210.8 | 303.3 | 392.4 | 139.6 |
| After | 20.3 | 20.7 | 23.9 | 25.1 | 42.1 | 44.9 | 84.5 | 127.1 | 165.6 | 138.6 |

The step at 32 is the switch to SGEMM. In the reverse-order chat control
(`--long-decode`), 1,064+1 was 1,349 → 1,347 ms and short/long incremental
decode was 50.18/48.34 → 50.15/48.31 tokens/s. Treat these as unchanged.
All nine Glimmer device gates and seven CUDA parity tests passed, including
the [packed output comparisons](glimmer-reference.md#resident-execution).

Re-run the disposable [output-selecting paired runner](#mixed-step-cost-and-output-selection)
with the same tiles. Three-round `--overlap` medians in ms, comparing
against one lane **with** the new kernels. The last two columns use
only the late arrival:

| Runner | Burst count first | Early peer first | Burst span | Worst count gap | Late peer first |
| --- | ---: | ---: | ---: | ---: | ---: |
| One lane | 5,823 | 7,872 | 9,774 | 20.6 | 2,075 |
| Pair +1 | 6,095 | 5,430 | 8,681 | 21.6 | 2,055 |
| Pair +3 | 6,256 | 3,430 | 8,799 | 27.1 | 2,130 |

In the late-only control, +1 shared just 33 of 160 prompt rows at the
median. In the six `--pair-prompt` controls above (one observation each),
+1 shared all 160 rows, shortened pair completion by 0.59–1.15 s and
delayed active first text by 0.14–0.30 s. All answers and usage matched.
Keep one lane: even the smallest mixed tile delayed the active answer.
Two-lane cancellation, memory and sustained load remain unqualified.

Local receipts: `benchmarks/results/qualification/glimmer-packed-e814aa78/`.

## Positive greedy selection

Compare `9eb7b855` with the same projection and readback on RTX 4090.
Validate all 202,048 raw scores before advancing decoder position.
For unmasked pure greedy sampling without logprobs, evaluate the model's
F32 scale and tanh only on positive inputs. A strictly positive result
beats every nonpositive input. Compare **transformed** values in token
order, retaining the first on ties: the raw maximum alone is insufficient
because the softcap can round distinct values to the same score.
If no transformed score is positive, including underflow to zero, run the
full sampler. Stochastic sampling, logprob reports and the public decoder
still use complete transformed rows. The saving depends on the fraction
of positive scores, not just vocabulary size.

Run `glimmer_serving.py ribn --long-decode` against fresh servers,
candidate then baseline, three measured rounds. Median incremental
decode after 168 tokens rose from 50.28 to 51.79 tokens/s; after 1,800,
48.46 to 49.83. The 1,064+1 control was 1,345 ms for both. A preliminary
baseline-first sweep gave 50.14 → 51.77 and 48.30 → 49.78. A separate
four-worker CPU reduction over all scores gave just 50.36 and 48.58;
no worker pool added. All nine Glimmer device gates passed, including
full-logit replay with worst error 3.96e-5. All three HTTP disconnect
rounds recovered the slots and pages.

### Joint attention probe (not promoted)

In the disposable +1 runner, combine the two one-row KV appends and
write attention directly into adjacent rows. Keep independent positions
and cache pointers. Long lanes use eight splits, short lanes one
unsplit block per head. The comparison includes eliminating per-layer
allocation, zeroing and two copies for concatenation. Before changing
selection, toggle joint execution in alternating order on the same
histories, overwriting the same slots. Synchronized two-output calls
at positions 1,064/64 took 22.00 → 21.21 ms and at 2,047/2,047 took
23.14 → 21.85 ms (nine measured pairs). Both rows matched bitwise
across seven position pairs. These are not advancing-sequence timings.

With positive greedy selection on both builds, repeat `--overlap`
(joint +1 then one lane). Three-round median burst span fell from
9.55 to 8.29 s and early peer first text from 7.68 to 5.14 s. Count
first text still slipped from 5.70 to 5.80 s. Late-only worst visible
gap was 20.0 → 20.5 ms, with only 26 of 160 peer prompt rows shared
at the median. This comparison does not isolate the joint kernel.
Keep one lane. The combined probe has not passed varied arrivals,
two-lane cancellation, memory or sustained-load gates.

Local receipts: `benchmarks/results/qualification/glimmer-tail-9eb7b855/`.

## Projection and verifier budgets

Two independent RTX 4090 experiments against `36c86562`. The first changes
arithmetic and **fails** qualification. The second uses shipping arithmetic
with known continuations. Neither changes serving.

### One-pass FP16 prefill (rejected)

For resident projections at 193+ rows only, unpack Q4_K directly to one
contiguous half per weight. Convert X/32 to half once per activation.
Use one cuBLAS GemmEx with both leading dimensions K, depth K, F32
accumulation and output, alpha 32 and beta zero. No residual buffers
or cross terms. This measures both less arithmetic and less traffic.

Run the [raw prefix procedure](#split-fp16-prefill) on fresh release
`cuda,step-trace` servers. Cycle through the five lengths once to warm,
then three times; reverse server order in a second window. Median
loopback milliseconds including one greedy token:

| Prompt | Corrected first | One pass second | One pass first | Corrected second |
| ---: | ---: | ---: | ---: | ---: |
| 168 | 364.4 | 364.7 | 364.0 | 362.2 |
| 552 | 791.9 | 318.3 | 318.2 | 790.9 |
| 1064 | 1347.2 | 546.0 | 545.1 | 1345.3 |
| 1800 | 2232.9 | 941.1 | 939.5 | 2226.2 |
| 2047 | 2419.1 | 1049.0 | 1047.6 | 2416.4 |

The unchanged 168-row SGEMM is a control. Usage and length checks passed;
they say nothing about the answer. At 1,064 rows the gain was 2.47× in
both orders, but `resident_long` failed on the **first** independent
2,048-token output (maximum absolute logit error 7.095e-3, limit 1e-3).
Later rows were not evaluated. The 168-token replay cannot qualify this
path. Do not use the one-pass numbers as shipping performance.

The earlier 2,048-row profile spent 130 ms expanding weights versus
1,892 ms in GEMMs. Fusing only expansion cannot explain a several-fold
gain. [NInfer's Glimmer recipe](https://github.com/tensorninja/ninfer-4090/blob/63bc03bfd7f4131fcb33b52d694e4fd03b1ce675/docs/maintainer/muse-glimmer-1.5-30b-model.md)
uses trained fractional weights and per-token INT8 activations; its 150 ms
chat result is not a same-weight target. A closer layout precedent is
[llama.cpp's quantized matrix product](https://github.com/ggml-org/llama.cpp/blob/3c13a6e30951f860e91391cc898ed1407daa3c73/ggml/src/ggml-cuda/mmq-vec-dot.cuh).
For each 32-value Q4_K group, the integer dot needs both a scale and
a minimum correction proportional to the activation sum. Quantizing
activations is a separate source of error.

### Cached target verification

With the [common-history capture](glimmer-reference.md#common-history-decode-replay)
and its environment variables, run:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::replay_decode_blocks -- --ignored --exact --nocapture
```

Reset and prefill the same 168 tokens per width. Feed 128 baseline
choices in consecutive blocks. Check all 129 full vocabulary rows and
greedy choices per width; worst error 4.34e-5. Median target call times
for widths 1/2/4/8/16 were **19.21/20.45/25.78/46.93/89.91 ms**.
Includes KV writes, every vocabulary projection, synchronized readback
and finite validation. Excludes prefill, softcap, decisions and drafting.
One history, fixed width order, 128 down to eight calls per width.

A four-row call consumes the current token and three perfect proposals.
Its ideal target-only ratio is 4 × 19.21 / 25.78 = 2.98×. To break even,
mean committed tokens must exceed (25.78 + extra ms per round) / 19.21
using these representative costs. At two committed tokens that leaves
12.64 ms for all other work. Measure actual total time and commits;
there is no evidence here for acceptance rates, rejection recovery,
DFlash compatibility or end-to-end speculative speed.

Local receipts: `benchmarks/results/qualification/glimmer-reset-36c86562/`.

## Grouped integer projections (rejected)

These first probes used F32 rotary phases. See the [follow-up with
precise phases](#three-byte-projections-with-precise-rotary-coefficients)
for the independent accuracy and latency comparison.

On RTX 4090, preserve Q4_K nibbles and reconstruct each group of 32
weights as `s*w - minimum`. Quantize the activation group with one scale
`d = max(abs(x)) / peak` and integer vector `q = round(x / d)` (zeros for
an all-zero group). Compute `s*d*dot(w,q) - minimum*d*sum(q)` in F32 from
signed-byte m16n8k32 MMA results. No activation or weight changes to KV
storage, the head, decode or projections below 193 rows.

First isolate layer-zero FFN up/down, query, attention output and key
shapes using the pinned weights and synthetic F32 inputs. Time each stage
with CUDA events (median of five batches of three calls). Weight by
2/1/2/1/2 projections per layer, sharing input conversion across Q/K/V
and gate, and across gate/up in the FFN. With two activation bytes
(peak 16,256, radix 128), four 32×32 warp tiles per CTA and output
columns traversed in 512-column bands (256 for K/V), the 1,064-row
projection estimate fell from 1,216 to 467 ms: 53 ms unpacking weights,
11 ms converting inputs and 403 ms for products including stores.
At 1,800 rows the estimate fell from 1,945 to 751 ms. These are sums
of microbenchmarks, not model timings. Weights were unpacked per call;
no extra resident copy.

For the disposable full decoder, increase two-byte precision to peak
32,512 and radix 255. Separately test three signed bytes with peak
2,080,768 and radix 128. Split by rounding the high digit then encoding
the remainder. Recombine the integer dots before applying group factors.
Repeat the [raw prefix sweep](#one-pass-fp16-prefill-rejected), one warm
cycle and three measured cycles per candidate, fresh servers. Median ms:

| Prompt + 1 | Earlier corrected control | Two bytes | Three bytes |
| ---: | ---: | ---: | ---: |
| 168 | 364.4 | 363.4 | 362.9 |
| 552 | 791.9 | 329.5 | 411.9 |
| 1064 | 1347.2 | 583.0 | 721.8 |
| 1800 | 2232.9 | 1024.8 | 1254.7 |
| 2047 | 2419.1 | 1163.2 | 1437.3 |

Both passed `resident_long`, including KV overwrites, greedy checks and
dispatch boundaries. Worst independent 2,048+2 errors were 7.96e-4 and
1.23e-4. Both **failed** [long chat replay](glimmer-reference.md#long-chat-replay)
against corrected execution: all 30 greedy choices matched, but maximum
absolute logit differences reached 3.29e-2 and 1.58e-3. Two bytes missed
on all six chats, three on the 1,800 and 1,557 cases. Restricting two
bytes to FFN gate/up or down alone still failed. A later [independent F64 check](glimmer-reference.md#independent-long-chat-logits)
found errors above 1e-3 for both candidates **and** the corrected
control. Three bytes missed on the 1,064 and 1,800 cases against F64,
not the same pair as against corrected execution.

Neither candidate earned matched promotion runs,
decode, pressure or memory qualification. Before reusing the probe, handle
nonfinite groups and subnormal scales explicitly; the prototype assumes
normal finite inputs or zero groups. Local code, stage timings and receipts:
`benchmarks/results/qualification/glimmer-int8-38f934ed/`.

### Three-byte projections with precise rotary coefficients

Retest the grouped projection on `1b20bc44` with the [accurate
control's rotary coefficients](glimmer-reference.md#layer-and-reduction-controls)
for both prefill and decode. Keep the packed decode, output head and
short projection paths. For resident dense projections at 193+ rows,
use three signed bytes per activation, radix R and peak 127R². Round
to the nearest integer and decompose into high, middle and low digits.
Recombine the three integer dots **before** converting to F32. Mark
nonfinite groups with a NaN scale; clamp a nonzero group's scale to
at least the smallest normal F32. This bounds conversion for tiny
groups, not a relative accuracy guarantee at extreme magnitudes.

For R=255, center weight nibbles at eight. Replace each weight code
w by w−8 and the subtracted minimum by minimum−8s. This keeps the
largest absolute 32-element integer dot below 2³¹ (32 × 8 × 127 ×
255²). It also changes F32 cancellation, so comparison with R=181
is not a pure precision ablation.

One resident decoder per variant on RTX 4090. Maximum absolute logit
errors rounded up, with the [pinned correction check](glimmer-reference.md#adjudicating-long-prefill-corrections):

| Radix | Padded vs F64 | Observations vs F64 | Padded vs historical | Historical misses |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 8.11e-4 | 8.93e-4 | 1.75e-3 | 1,096 |
| 181 | 4.91e-4 | 1.93e-4 | 1.79e-3 | 314 |
| 255 | 4.67e-4 | 1.65e-4 | 1.53e-3 | 199 |

All passed F64, matched all 45 greedy choices and improved every
historical miss against F64. All **failed strict historical replay**.
R=255 also passed short replay (129 rows, 1.16e-4), physical KV,
dispatch boundaries and 2,048+2 (peak 1.20e-5). The separate strict
30-row CUDA replay reproduced the 1.53e-3 failure. Only R=255 went
through these additional gates.

#### Matched latency and remaining gap

Use the [raw prefix procedure](#split-fp16-prefill) with one greedy
output, release `cuda,step-trace`, fresh loopback servers, one warm
cycle then three measured cycles per server. Run current split, the
[accurate split control](glimmer-reference.md#cost-of-the-accurate-control)
and R=255, then reverse. All 120 requests passed usage and length
checks. Median ms, first order / reverse:

| Prompt + 1 | Current | Accurate split | R=255 |
| ---: | ---: | ---: | ---: |
| 168 | 361.7 / 362.3 | 364.9 / 365.2 | 364.7 / 364.4 |
| 552 | 789.7 / 790.6 | 887.0 / 886.7 | 421.9 / 421.8 |
| 1,064 | 1,342.8 / 1,342.3 | 1,516.0 / 1,515.2 | 739.3 / 738.6 |
| 1,800 | 2,226.2 / 2,225.2 | 2,491.3 / 2,490.4 | 1,280.0 / 1,280.5 |
| 2,047 | 2,409.1 / 2,409.9 | 2,755.0 / 2,751.0 | 1,466.4 / 1,466.3 |

**Not a default.** Speedups over current were 1.82× and 1.74× at
1,064 and 1,800. Even against the slower accurate control, 2.05×
and 1.95× do not meet both targets. Budget against current is about
671 and 1,113 ms, leaving 68 and 168 ms to remove. No matched decode,
pressure or peak memory qualification.

Repeat the five-shape stage estimate above with R=255 and 512-column
bands (256 for K/V). Compare four warp layouts in forward and reverse
order. Each product matched the original bitwise at 1,064, 1,494,
1,800 and 2,048 rows on the synthetic activation fixture. Estimated
product ms across 52 layers (mean of the two median-based estimates):

| Warp tile | CTA tile | Activation loads | 1,064 | 1,800 |
| --- | --- | --- | ---: | ---: |
| 32×32 | 64×64 | Direct | 541 | 909 |
| 16×64 | 64×64 | Direct | 854 | 1,250 |
| 32×32 | 32×128 | Direct | 522 | 867 |
| 32×32 | 32×128 | Double-buffered shared | 583 | 918 |

Unpack and activation conversion added an estimated 52 + 14 ms at
1,064 and 52 + 27 ms at 1,800. Neither eliminating unpack alone nor
the best layout change closes the gap. These are isolated stage
estimates, not a measured decomposition of the HTTP timings.

Local receipts: `benchmarks/results/qualification/glimmer-fast-1b20bc44/`
(`fast.rs`, `fast.cuh`, `screen.log`, per-radix captures and reports,
`gates.log`, `endpoint.log`, `tiles.cu`, `tiles.txt`, `stages.py`).

#### Tiled causal attention and horizontal products

On `64e623c8`, retest the centered radix-255 product before changing
attention. Use the same five-shape CUDA event estimate and compare
variants in both orders. At 1,800 rows, merging the two low-byte loads
and vectorizing factor loads took 1,003 ms versus 886 ms for direct
horizontal products (four 32×32 warps covering 32×128). Reassociating
the arithmetic as two chained FMAs took 892 ms with merged loads.
Even omitting the minimum correction entirely, **not a valid result**,
took 818 ms. In a separate run, keeping the original math and using
`__launch_bounds__(128, 3)` on horizontal products took 875 ms versus
903 ms for the original 64×64 CTA. The bounded horizontal variant was
bitwise identical in the stage check. The launch bound is a compiler
hint, not measured occupancy.

For initial resident prompts of 193–2,048 rows, keep the existing
physical KV append. Rotate and group queries by KV head, then use
two F32 cuBLAS GEMMs per query tile per KV head. With T queries ending
at position E (exclusive), form 16T × E scores against keys 0 through
E−1. Mask each query's future positions before the softmax reduction,
then multiply by values. Restore the original head order and gate.
Reuse a single score buffer (16 MiB at T=128 and 2,048 rows). Cached
steps, short prompts and the simulated repeated prefix still use the
original attention algorithm with precise rotary coefficients.

| Query tile | Max vs F64, 45 rows | Max vs historical, 30 rows | Historical misses closer to F64 |
| ---: | ---: | ---: | ---: |
| 128 | 4.58e-4 | 1.58e-3 | 367 / 367 |
| 256 | 6.10e-4 | 1.65e-3 | 580 / 580 |
| 512 | 7.97e-4 | 1.80e-3 | 1,900 / 1,912 |

All matched greedy choices and passed independent F64, all failed
strict long replay. **Reject T=512:** twelve historical misses did
not improve. On the original product grid, T=128 and T=256 took
728/1,210 and 727/1,207 ms respectively at 1,064/1,800 rows in the
[resident decoder sweep](glimmer-reference.md#cost-of-the-accurate-control)
(one warm cycle and three timed cycles per variant). Keep the smaller
workspace. Combining T=128 with bounded horizontal products gave
693/1,154 ms and reproduced its 45-row capture byte for byte.
The combined probe passed short replay (1.16e-4), 2,048+2 (1.29e-5),
physical KV and dispatch boundaries. The separate strict long replay
confirmed the 1.58e-3 failure.

Repeat the matched loopback sweep in current/combined/combined/current
order. Warm medians in ms for one greedy output, first / reverse order:

| Prompt | Current | Combined |
| ---: | ---: | ---: |
| 168 | 362.2 / 361.8 | 364.9 / 364.4 |
| 552 | 789.0 / 790.1 | 396.3 / 395.9 |
| 1,064 | 1,343.5 / 1,343.4 | 694.1 / 693.3 |
| 1,800 | 2,222.1 / 2,223.7 | 1,156.4 / 1,154.7 |
| 2,047 | 2,409.2 / 2,409.2 | 1,301.5 / 1,299.5 |

All 80 requests passed usage and length checks. This is **1.94×** at
1,064 and **1.92–1.93×** at 1,800, still 22–23 and 43–46 ms short
of 2× respectively. Keep the comparison against current, not the slower
accuracy control. Not a promotion: matched decode, pressure and memory
qualification remain open. In addition to the score buffer, account for
the grouped context buffer (32 MiB at 2,048 rows).

Local receipts: `benchmarks/results/qualification/glimmer-products-64e623c8/`
(`p.cu`, `regs.cu`, per-grid event results, `att.rs`, `att.cuh`, per-tile
captures and reports, `combo.rs`, `combo.cuh`, `combo.log`, `endpoint.log`,
`final.log`). The horizontal launch is for radix 255 only.

#### Expansion overlap and prefill fusion

On `74cb558e`, trace the T=128 probe with CUPTI concurrent-kernel
and memcpy activity. Use one warm cycle then three timed cycles of
the 1,064 and 1,800 padded chats, resetting a resident decoder per
prompt. Count 416 unpacks and 416 products per append. The device
span runs from embedding upload through logit download; it excludes
host embedding work. Report medians in ms, not summed wall time.

| Activity | Serial 1,064 / 1,800 | Two streams 1,064 / 1,800 |
| --- | ---: | ---: |
| Device span | 665 / 1,116 | 664 / 1,117 |
| Grouped products | 509 / 857 | 524 / 875 |
| Weight expansion | 53 / 53 | 59 / 59 |
| Expansion concurrent with products | 0 / 0 | 25 / 23 |
| Expansion concurrent with any other activity | 0 / 0 | 28 / 27 |

The second stream alternates two preallocated expansion slots
(317 MiB together). Each product waits for its unpack; each slot's
next write waits for its prior reader. Measure overlap by intersecting
unions of activity intervals. The products and unpacks both took
longer, offsetting the concurrency. No counter-based cause inferred.

Without tracing, run serial, two streams and two streams with an
extra wait before each unpack, then reverse. The last control keeps
the slots and event tracking but prevents overlap. Warm median
decoder times at 1,800 were 1,150/1,152, 1,150/1,153 and 1,155/1,154 ms
respectively. All six 1,064 medians were 684–688 ms. Reject overlap
on cost alone; this timing screen did not compare logits.

Instead remove repeated work on the original stream. At 1,800,
query rotation took 39 ms, SiLU times up 24 ms and residual adds
16 ms. For the tiled path compute a table of 64 sine/cosine pairs
per position once per layer, retaining the same F64 calculation and
F32 rounding, then reuse across 32 heads. Feed SiLU times up directly
into the down projection's activation quantizer. Combine each
post-projection RMS norm and residual add, explicitly rounding the
weighted term before addition. The device span fell to 640/1,071 ms.
For a separate host change, read and normalize disjoint embedding
rows in four bounded chunks with positional reads for prompts of
193 or more tokens. Preserve the reduction order within every row.

The fused probe with and without parallel embedding reads matched
the T=128 capture byte for byte across 45 rows. Both passed short
replay, 2,048+2, physical KV and dispatch boundaries. Strict long
replay still failed (1.58e-3); all 367 misses moved closer to F64.

#### Matched fused probe

Compare current against the single-stream fused probe **including**
parallel host embedding reads on RTX 4090. Build both release binaries
with `cuda,step-trace`, point `RIBN_GLIMMER_GGUF` at the pinned file
and use an idle device. [Comparison client](glimmer_compare.py) for
repeating the two separate loopback sweeps:

```sh
python3 benchmarks/glimmer_compare.py prefill ./current ./candidate
python3 benchmarks/glimmer_compare.py decode ./current ./candidate --system-date 2026-12-28
```

Each sweep starts fresh servers in current/candidate/candidate/current
order. Discard one warm cycle per server and compare the next three
cycles by median, pairing adjacent runs without pooling orders.
For prefill send the [raw prefix](#split-fp16-prefill) at each length
with one greedy output. All 80 requests reached their caps with the
expected usage. First / reverse medians in ms:

| Prompt | Current | Fused + parallel reads |
| ---: | ---: | ---: |
| 168 | 363.33 / 363.14 | 364.54 / 364.87 |
| 552 | 790.72 / 790.29 | 380.35 / 380.61 |
| 1,064 | 1,344.59 / 1,344.62 | 667.31 / 667.71 |
| 1,800 | 2,225.42 / 2,227.62 | 1,101.47 / 1,101.35 |
| 2,047 | 2,412.15 / 2,412.52 | 1,233.18 / 1,235.73 |

The probe cleared both targets: **2.015× / 2.014×** at 1,064 and
**2.020× / 2.023×** at 1,800. The smaller margin at 1,064 is only
4.6 ms. This does not establish 2× for arbitrary lengths: 2,047
reached 1.95–1.96× and 168 was slightly slower.

For incremental decode use the low-effort counting chat at 168 and
1,800, not raw IDs. An initial raw 168+65 control failed the length
check and was discarded. Pair 1 and 129 outputs for the same chat;
divide 128 by the latency difference in seconds before taking medians.
All 64 requests passed the paired checks. Throughput in tokens/s:

| Prompt | Current | Fused + parallel reads |
| ---: | ---: | ---: |
| 168 | 51.73 / 51.68 | 50.96 / 50.88 |
| 1,800 | 49.85 / 49.85 | 49.08 / 49.03 |

Decode lost 1.50–1.65%, within the 2% budget. The client reports
timing gates only; check short controls and numerical and resource
gates separately.

The [pressure run](#http-disconnects-and-sampled-vram) with the
historical 6,300 ms offset failed `peer missed visible stream` before
the disconnect rounds. In a separate `--on-visible` run, late peers
arrived at 5,066–5,069 ms, all inside visible output. All 17 workload
requests and three disconnect rounds passed. Abandoned count streams
ran 227 steps each; the largest runner tail bound was 20.2 ms. Sampled
process memory peaked at 15,566 MiB in mixed and disconnect phases and
15,950 MiB at 2,047+1, returning to 14,894 MiB at idle. Maximum sample
gap was 11 ms. These are not allocation peaks or a test at exactly
18 GiB free.

Local receipts: `benchmarks/results/qualification/glimmer-overlap-74cb558e/`
(`serial.events`, `pipe.events`, `post.events`, `analyze.py`, `times.log`,
`reverse.log`, `post.rs`, `post.cuh`, `host.rs`, `full.judge`, `fullgates.log`,
`endpoint.log`, `decode.log`, `pressure.log`, `visible.log`, `visible.json`, `hashes`).
These are probe results only. The integration below repeats the gates
with portable embedding reads and no run-time tuning flags.

## Integrated grouped prefill

Compare the release build at `15951c2d` with the integrated
[resident path](../crates/ribn-cuda/src/glimmer/prefill.rs) using
the [matched protocol](#matched-fused-probe). The baseline is the
shipping split FP16 path, not the slower accurate control. Use
`cuda,step-trace` for both. Each server ran one warm and three measured
cycles using the comparison client's `sweep` on an idle RTX 4090.
First / reverse median loopback latency in ms, raw greedy +1:

| Prompt | Split FP16 | Grouped | Speedup |
| ---: | ---: | ---: | ---: |
| 168 | 363.82 / 363.91 | 364.54 / 365.58 | 0.998× / 0.995× |
| 552 | 790.94 / 790.96 | 378.76 / 379.74 | 2.088× / 2.083× |
| 1,064 | 1,345.79 / 1,347.60 | 667.50 / 667.44 | 2.016× / 2.019× |
| 1,800 | 2,229.63 / 2,227.78 | 1,109.60 / 1,108.52 | 2.009× / 2.010× |
| 2,047 | 2,414.45 / 2,414.19 | 1,244.63 / 1,241.82 | 1.940× / 1.944× |

All 80 responses passed usage and length checks. The 2× gate
passed at both specified lengths in both orders, by as little as
5.2 ms. Do not extrapolate to all prompts. At 168 the difference
was under 2 ms in favor of the baseline.

The fixed-date counting chat passed all 64 requests (32 pairs). Incremental
throughput in tokens/s (split → grouped) was 51.73 → 50.99 and
51.70 → 50.96 at 168, 49.83 → 49.16 and 49.79 → 49.13 at 1,800.
Decode lost 1.33–1.44%, within the 2% limit.

The fixed 6,300 ms pressure run again failed `peer missed visible
stream` before disconnect testing. In the separate `--on-visible`
run all 17 workload requests passed and the late peers arrived inside
visible output at 5,065–5,068 ms. All three disconnect rounds passed
with 227 active steps each and runner tail bounds below 18.6 ms.
Sampled process memory reached 15,502 MiB in mixed and disconnect
phases, 15,918 MiB at 2,047+1 and 14,894 MiB on return to idle.
The maximum sample gap was 13 ms. These are not allocation peaks.
The [admission test](glimmer-reference.md#resident-execution) checked
capacity separately.

Local receipts: `benchmarks/results/qualification/glimmer-fused-15951c2d/`
(`hashes`, `qualify.log`, `prefill.jsonl`, `decode.jsonl`, `pressure.log`,
`visible.json`). The earlier one-order `screen.jsonl` used a different
build and is not part of the comparison.

The decoder uses [centered three-byte products](#three-byte-projections-with-precise-rotary-coefficients)
from 193 rows on the resident cuBLAS path. Initial prompts use
[128-row causal attention tiles](#tiled-causal-attention-and-horizontal-products);
cached chunks keep offset-aware attention. The post-projection
normalization and residual addition share a kernel. FFN-down
quantization consumes the gate and up projection directly. Scratch
stays on one stream. Accurate rotary coefficients also apply to
decode and streamed weights. Short F32 tiles, packed small projections
and the packed output head keep their previous dispatch.

Unix embedding lookup uses at most four scoped workers from 193
tokens. Each reads disjoint output rows by file offset; the caller
handles unstarted chunks if thread creation fails. Other platforms
keep serial reads. Each row retains the same F64 normalization sum.
See the [independent checks and separate strict replay result](glimmer-reference.md#integrated-long-prefill-correction).

## DFlash width and rejection

The pinned Unsloth revision also contains
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1,883,987,232 bytes, SHA-256
`06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`).
Its 81 tensors describe a separate five-layer noncausal assistant, not
a target MTP head. Read the five 6,656-wide residuals **entering** layers
2, 14, 26, 38 and 50 in metadata order; the
[converter](https://github.com/ggml-org/llama.cpp/blob/6a72ead/conversion/muse_glimmer.py)
already added one to the output indices. The Q4_K FC projects 33,280
to 6,656. Assistant attention has 32 query and eight KV heads of width
128, with a 2,048 sliding window throughout. The sidecar includes
two-tap convolutions (groups of 16) and a rank-256 top-16 selector.
The trained block has 16 rows, anchor plus masks (ID 201818). A shorter
noncausal block can change every proposal; measure it directly.

### Same-artifact external control

On RTX 4090 use llama.cpp `6a72ead`, a fresh process per K, the same
UD-Q4_K_XL target, and no vision projector. For K=0 omit the last line
of the server command. Stop each server before starting the next.

```sh
llama-server -m "$RIBN_GLIMMER_GGUF" --host 127.0.0.1 --port 8091 \
  -ngl 999 -fa on -np 1 -c 2048 --alias glimmer --jinja --no-warmup --log-disable \
  --model-draft "$DRAFT" --spec-type draft-dflash2 --spec-draft-n-max "$K" -ngld 999
python3 benchmarks/glimmer_dflash.py --port 8091 --proposals "$K"
```

One count warmup, then one greedy request per task capped at 129,
no prompt reuse, K=0/1/2/3/7/15 in order. Prompt lengths 168/174/180/651.
Each cell is incremental tokens/s (128 divided by server predicted
seconds), then accepted drafts / attempted drafts. All hit the cap.
This measures generation including hidden tokens, not visible answers,
task accuracy, identical continuations or Ribn throughput.

| K | Count | Code | Chat | Invoice lookup |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 55.4 | 55.4 | 55.4 | 55.1 |
| 1 | 87.7 · 62/65 | 76.6 · 52/75 | 75.2 · 51/76 | 83.5 · 59/68 |
| 2 | 122.1 · 82/91 | 98.0 · 70/115 | 98.0 · 70/115 | 120.0 · 81/93 |
| 3 | 148.9 · 92/107 | 102.7 · 75/159 | 98.6 · 73/160 | 140.4 · 90/113 |
| 7 | 241.6 · 107/146 | 115.5 · 82/312 | 108.3 · 79/332 | 206.2 · 103/174 |
| 15 | 327.4 · 114/209 | 117.2 · 87/577 | 96.5 · 78/717 | 202.1 · 105/328 |

An earlier reverse sweep at K=15/7/3/0 reproduced the acceptance counts.
These are four diagnostic prompts, not a held-out distribution.

### Ribn target control

Cached blocks up to 16 rows starting with at least 127 prior tokens now
use the same eight-way attention reduction as singleton decode for each
query. The merge flattens row and head. At width 16 the partial buffer
is 2,129,920 bytes. Repeating [cached verification](#cached-target-verification)
gave 19.19/19.72/25.17/46.60/89.97 ms at widths 1/2/4/8/16, including
all-row readback but not token decisions.

Run `glimmer::tests::verify_rejected_suffixes` with the same CUDA test
command and pinned target; no replay file needed. Force the first wrong
proposal at every depth and full acceptance at widths 4/8/16, starting
at positions 127/168/1896. Keep the anchor and matched inputs, leaving
the correction or bonus unprocessed. The test resets the logical position
only after successful verification. Causal reads exclude stale suffixes
and subsequent writes replace them before use. Reject the last proposal
again and recover with a singleton, including at slot 2047. All retained
vocabulary logits matched separate sequential execution bit for bit.
This excludes wrapping, crossing the split threshold, assistant state,
scheduler settlement, cancellation and output delivery. Rewind is test-only.

**Start at K=3.** As a budget estimate only, assume one target token per
round plus accepted drafts. Chat gives roughly 128/(128−73) = 2.33 tokens
per round. To reach 1.5× at 19.19 ms/token, the four-row target leaves
about 4.6 ms per round for everything else. Code leaves 5.7 ms. At K=7,
the eight-row target alone exceeds both budgets. This combines different
engines, ignores tail effects and assumes acceptance transfers. Measure
actual commits and complete round times before changing the engine.

Local receipts: `benchmarks/results/qualification/glimmer-verify-bd0289a1/`.

## Ribn greedy rounds

This is a resident RTX 4090 **decoder test**, not a serving mode. Use
the pinned target and sidecar from the [proposal gate](glimmer-reference.md#dflash-noncausal-proposals).
No oracle files are needed for the paired replay:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::draft::rounds::greedy_rounds -- --ignored --exact --nocapture
```

[Replay source](../crates/ribn-cuda/src/glimmer/tests/draft/rounds.rs).
Keep both models resident in both arms. Warm short and long prefill,
singleton decode and cached verification. Reset before each fixed-date
low-effort chat. Run ordinary then speculative for each task, reverse
both task and arm order, and retain the validated target rows in host
memory for comparison outside timing. The four controls informed K=3;
the last six prompts were held out from that choice and implementation.
Treat them as regression fixtures after this comparison.

- Prefill includes the first greedy decision and, for K=3, capture and
  injection in chunks of at most four rows. Generation times the remaining
  tokens through stream synchronization, including hidden tokens, assistant
  embedding reads, the shared head, full vocabulary readback, finite checks,
  selector, rejected work, target decisions and committed tap injection.
  Total includes both phases, not model loading, prompt formatting, content
  filtering, scheduling or client delivery.
- At each round use the previous target winner as anchor, generate three
  candidates and verify at most four inputs (clip to remaining budget).
  Stop at the first mismatch. Keep the anchor and matched draft inputs;
  the correction or bonus becomes the next anchor, not a cached input.
  Overwrite assistant scratch with **target** features for the committed
  prefix only. There is no wrap, split crossover or public rollback API.
- Require identical length and every retained transformed vocabulary row
  bit for bit, including the greedy winner. Neither generated text nor
  token IDs are logged. This does not judge answer quality or visible latency.

All ten prompts hit the cap of 129 (128 incremental). All 2,580 paired
rows matched exactly. Prompt length, round count and committed/attempted
draft inputs repeated in reverse order. Attempted counts proposals
submitted to the target, including later rejected inputs but excluding
unused tail masks. Speedups are ordinary time divided by K=3 time,
ordinary-first / speculative-first.

| Prompt | Input | Rounds | Committed / attempted | Generation × | With prefill × |
| --- | ---: | ---: | ---: | ---: | ---: |
| count | 168 | 47 | 81 / 141 | 1.684 / 1.706 | 1.536 / 1.555 |
| code | 174 | 50 | 78 / 147 | 1.594 / 1.614 | 1.464 / 1.483 |
| chat | 180 | 51 | 77 / 151 | 1.566 / 1.579 | 1.440 / 1.454 |
| retrieve | 651 | 48 | 80 / 143 | 1.616 / 1.624 | 1.354 / 1.368 |
| chat-plan | 184 | 61 | 67 / 182 | 1.303 / 1.319 | 1.240 / 1.256 |
| chat-explain | 183 | 56 | 72 / 167 | 1.418 / 1.436 | 1.330 / 1.348 |
| code-python | 179 | 52 | 76 / 152 | 1.531 / 1.553 | 1.415 / 1.435 |
| code-sql | 184 | 50 | 78 / 148 | 1.587 / 1.609 | 1.455 / 1.477 |
| retrieve-crates | 760 | 43 | 85 / 129 | 1.789 / 1.807 | 1.420 / 1.439 |
| retrieve-teams | 919 | 42 | 86 / 125 | 1.814 / 1.839 | 1.390 / 1.410 |

**Do not promote K=3.** The control chat cleared 1.5×, but neither
held-out chat did. Both held-out code and retrieval pairs cleared the
incremental gate; none cleared 1.5× including prefill. These are two
orders per prompt, not population estimates. On chat-plan, 2.10 tokens
per round gave 67.5–67.9 tokens/s. At that acceptance and ordinary
throughput, reaching 1.5× requires 27.0–27.2 ms per round instead of
30.9–31.1 ms. The earlier 25.17 ms target-only result and the 4.65 ms
short assistant result are separate measurements, not a profile of
these rounds.

In a separate ordinary-first chat-plan replay with CUPTI concurrent
kernel and memcpy activity, the same 67 draft inputs committed over
61 rounds. For each of the last 61 selector hidden projections
(`linear_gemv_b4`, grid X=256), count target kernels until the next
vocabulary head. Check the eight packed launches per layer in order
(grid X=2048/128/128/2048/3328/9984/9984/3328, repeated 52 times).
Mean target activity per round: 16.98 ms FFN projections, 4.39 ms
attention projections, 1.06 ms vocabulary projection and 1.84 ms
other kernels. This excludes the assistant, copies and host gaps.
No hardware stall or occupancy counters. A 4 ms saving from FFN alone
would require about 24% less FFN time. Measure whole rounds again
without tracing before crediting any kernel improvement.

Local receipts: `benchmarks/results/qualification/glimmer-draft-f74477e0/`
(`full.log`, `regress.log`, `trace.log`, `events.txt`, `activity.py`).

## Four-column resident rounds

Use the [same pinned pair](glimmer-reference.md#four-column-resident-verification)
on an idle RTX 4090. No oracle files needed for timing:

```sh
for test in packed_rounds packed_holdouts; do
  cargo test --release --locked -p ribn-cuda --features cuda --lib \
    "glimmer::tests::draft::rounds::$test" -- --ignored --exact --nocapture
done
```

Compare ordinary target-only decoding in the original layout with the
converted target and assistant, K=3 and a device shortlist. Each arm
loads fresh weights and warms 168- and 224-token prompts. Run all six
tasks on one arm before loading the next. Repeat in reverse task and
arm order. Include the actual prefill for each layout, with tap capture
and injection on the speculative arm. Exclude loading and one-time
packing. Generation includes all draft and target work through stream
synchronization as [above](#ribn-greedy-rounds), except the host now
receives 198 block shortlists per assistant row instead of 202,048
scores. The target still returns full rows.

The first six tasks informed development. The last six were chosen
after freezing the layout and selection policy, before measuring them.
All reached the cap of 129 tokens. All 3,096 paired rows matched
bit for bit, including greedy choices. Ratios are ordinary time divided
by speculative time, ordinary-first / speculative-first. These are
two measurements per task, not confidence intervals.

| Prompt | Input | Rounds | Committed / attempted | Generation × | With prefill × |
| --- | ---: | ---: | ---: | ---: | ---: |
| chat-plan | 184 | 61 | 67 / 182 | 1.570 / 1.558 | 1.450 / 1.441 |
| chat-explain | 183 | 56 | 72 / 167 | 1.709 / 1.695 | 1.556 / 1.541 |
| chat-move | 184 | 49 | 79 / 147 | 1.954 / 1.939 | 1.725 / 1.711 |
| chat-science | 177 | 56 | 72 / 166 | 1.711 / 1.699 | 1.554 / 1.542 |
| code-js | 181 | 52 | 76 / 155 | 1.840 / 1.827 | 1.648 / 1.636 |
| inventory | 749 | 38 | 90 / 111 | 2.415 / 2.403 | 1.611 / 1.603 |
| chat-friend | 170 | 51 | 77 / 153 | 1.880 / 1.867 | 1.672 / 1.663 |
| chat-bread | 163 | 69 | 59 / 204 | 1.392 / 1.380 | 1.321 / 1.311 |
| code-go | 172 | 59 | 69 / 173 | 1.622 / 1.611 | 1.492 / 1.480 |
| code-context | 169 | 55 | 73 / 163 | 1.744 / 1.729 | 1.579 / 1.565 |
| classes | 195 | 44 | 84 / 128 | 2.164 / 2.151 | 1.717 / 1.706 |
| orders | 204 | 49 | 79 / 146 | 1.949 / 1.947 | 1.597 / 1.594 |

**Keep the combined path test-only.** Chat-plan fell from
30.9–31.1 to 26.0 ms/round at the same acceptance. Five of six fresh
tasks cleared 1.5× generation in both orders. Four cleared it
including prefill.
Chat-bread committed just 59 drafts in 69 rounds for 128 incremental
tokens. At the observed 26.0 ms/round it would need at most 63 rounds
to pass both orders, or 23.9–24.1 ms/round at the same acceptance.
These are capped decoder runs, not natural completions, quality scores
or HTTP latency measurements.

The timings above measure the combination, not individual kernels.
A separate chat-plan diagnostic kept both models loaded and converted
weights between prefill and generation, **excluding** conversion and
restoration. Relative to ordinary generation, native K=3 gave
1.305 / 1.322×, conversion only 1.478 / 1.502×, shortlist only
1.330 / 1.343× and both 1.522 / 1.530×. All took 61 rounds. This
isolates the larger contribution from layout in that diagnostic; it
does not estimate request cost for a layout that changes mid-request.

### Three proposal slots: chain or fork?

A separate offline diagnostic used the same 12 prompts.
At **every** ordinary target position, inject its real prefix, run the
four-row assistant and retain the top three corrected choices per depth
along the greedy path in memory. Count how far each of four shapes would
advance on the known target continuation, including one correction or
bonus. Compare the chain, the first two greedy nodes plus a sibling at
depth one or two, and three siblings at depth one. Take the next step
from the resulting frontier. The chain reproduced every measured round
count.

For a causal choice among shapes, apply softmax over the 16 corrected
scores at each depth. Score a shape by summing the products of these
probabilities along each path from the anchor to a node, counting each
node once. Choosing the highest score reduced rounds on ten prompts,
tied one and regressed one. On chat-bread the chain, early fork, late
fork and three siblings needed 69, 65, 70 and 74 rounds. The score-based
choice needed 66. Even at zero added cost that misses the budget.
Minimizing rounds backwards with the **future target answers** gives
59 for those shapes, not an achievable policy. No tree attention, KV
compaction or tree throughput was tested.

Local receipts: `benchmarks/results/qualification/glimmer-quad-708b482c/`
(`final.log`, `fresh.log`, `gates.log`, `regression.log`, `ablate.log`,
`trees.log` and disposable sources).

### Longer assistant blocks, same three proposals

**Keep the four-row block.** A disposable RTX 4090 probe on
`f625d6a2` widened the assistant, not the verifier. Each input was one
anchor and 3, 7 or 15 masks. Run all rows through all five noncausal
layers, including convolution across four-row tile boundaries. Use
`linear_gemv_b4/b8/b16` for the respective coefficient projections.
Only then slice to four rows for the head and chained selector.

Replay the 12 tasks above. At each of 128 ordinary greedy positions,
time each width from embedding lookup through selection and stream
synchronization. Rotate their order by position, then repeat in reverse
outside timing and require identical raw and corrected proposals.
Append just the ordinary anchor and inject its target taps. For each
policy separately, walk this fixed history: keep the matching prefix
and one correction or bonus, clipped to the cap. Four rows reproduced
all previous round and attempt counts. No generated IDs are logged.

| Assistant rows | Rounds | Without correction | Chat-bread rounds | Median draft ms | Draft sum at visited positions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 639 | 663 | 69 | 3.62 | 2.74 s |
| 8 | 641 | 669 | 69 | 5.13 | 3.59 s |
| 16 | 629 | 654 | 71 | 8.26 | 5.53 s |

Round counts total 1,536 incremental tokens each. Times use corrected
choices; the median is over per-task medians. The sum includes only the
positions a given policy would visit. It excludes target verification
and tap injection. Sixteen rows saved ten rounds but added 2.79 seconds
of drafting. Even crediting a full 26 ms per saved round covers only
0.26 seconds. This is a feasibility check, not a throughput measurement.

The wider variants also **failed** the [proposal gate](glimmer-reference.md#dflash-noncausal-proposals).
The NumPy oracle ran the entire noisy block and projected only its
first four rows. Five residual elements at width eight and 52 at width
16 exceeded the layer-five mixed bound, by factors up to 1.93 and 2.28.
Both failures included retained rows. Continuing the diagnostic showed
first-four assistant logits within 1.15e-5, matching selector choices
and successful forced-rejection recovery. That does not waive the
residual gate. No wider path was retained.

Local receipts: `benchmarks/results/qualification/glimmer-masks-f625d6a2/`
(`oracle.py`, `ops.rs`, `proposal.rs`, `rounds.rs`, `history.log`).
