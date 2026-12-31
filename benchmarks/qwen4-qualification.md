# Qwen4-35B-A3B qualification

Qwen4-35B-A3B exercises hybrid state and paired decode. Serving is limited to
raw completions and [single-turn text chat](#single-turn-chat) on the pinned UD-IQ4_XS pair.
The [native CUDA decoder](#native-cuda-base-decoder) runs all 40 base blocks
and generates tokens on the pinned packed checkpoint. Its full-vocabulary
scores match Seppia on the tested short histories. The [single-lane engine
gate](#single-lane-serving-engine) accepts literal text or token IDs and streams
decoded output. [Two-lane decode](#two-lane-serving-engine) is opt-in. [Raw HTTP completions](#raw-http-completions) remain literal. Keep Qwen3.8 and Gemma 4 as separate
regression workloads. The [roadmap](../docs/roadmap.md#current-execution-order)
owns priority and the [model-local gate](../docs/roadmap.md#4e-model-local-integration-and-composition)
owns acceptance.

## Current serving schedule

The packed runner fixes prefill chunks at 256 tokens regardless of lane
count. There is no chunk-size option. Earlier results below describe
their measured schedules, not current output fixtures. See the
[exact-width comparison](qwen4-execution.md#exact-active-widths-through-256)
for latency, workspace and the limits of the quality evidence.

On the RTX 4090 the four `qwen4_engine` tests passed with the new
schedule. The two-lane replay matched serial tokens and top logprobs
across a 256+64 prompt and ten paired decode steps. Indexed pressure
returned all 2,700 pages after 46 completions and ten cancellations.
The HTTP boundary checks passed: the 2,045-token synthetic prompt now
ends in a 253-row chunk and emits IDs 6, 197, 197 (apostrophe and two
tabs), not 6, 5, 13. The indexed 2,108-token prompt still emits ` 201`.

For the mixed HTTP check, the 64-token control now requires ID 220
(space), as in the independent one-shot capture. The old 200 ms offer
missed the peer entirely. Warm the peer and long request separately,
then offer the long request at 50 ms and the cancellation, survivor and
replacement at 600, 630 and 685 ms. The two-lane wave passed all overlap
and recovery checks; all 24 train offers at 300 ms met both deadlines.

### Paired SQuAD extraction

Compare `ec3d3c9` (32-token chunks) with `0b77a4a` (256) on the same
RTX 4090 and packed pair. Start a fresh one-lane server on port 18080
for each build, current first, then run against a local SQuAD v1.1 dev
file. Keep the JSONL to compare question IDs, lengths and individual scores.

```sh
python3 -B benchmarks/qwen4_qa.py /path/dev-v1.1.json > answers.jsonl
```

The [client](qwen4_qa.py) verifies the dataset digest, takes the lowest
hash question per paragraph and the three lowest of those per article.
Use greedy chat with reasoning off and a 48-token cap. Include truncated
answers in normalized exact match and token F1, taking the best alias
per metric. All 144 IDs and prompt lengths matched (98–798 tokens;
32 exceeded 256). Neither the prompts nor the questions were selected
by output. This is a development screen, not an unseen test set.

| Chunk | Exact | Mean F1 | Length stops |
| ---: | ---: | ---: | ---: |
| 32 | 118/144 | 0.911630 | 1 |
| 256 | 118/144 | 0.911754 | 1 |

Fifteen answers changed. Four F1 scores improved, two declined and 138
were unchanged. Two exact matches were gained and two lost. For example,
the new answer gave a life span instead of just the requested birth year.
The same pharmacy question hit the length cap in both runs.

For a separate diagnostic in these builds, arm a one-shot capture before
each serial request. Save the first emitting runner score row before
`sample_host`, not intermediate chunk outputs. Compare all 248,320 finite
logits on each identical prompt with FP64 log normalization. Twelve
first-token winners changed. KL(32 ‖ 256) was 0.02069 nats at the median,
0.64125 at p95 and 1.34036 at maximum. Do not interpret the near-equal
aggregate extraction scores as distributional or general quality parity.
The instrumented requests are not latency measurements.

## Reference engines

Use Seppia to check arithmetic on the pinned UD-IQ4_XS artifact, not as
an architecture template or a performance target. Its [license at the pinned
revision](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/LICENSE)
is BSL 1.1. Review licensing before reusing any implementation code.

Compare llama.cpp on the same GGUF and GPU first. For datacenter serving,
compare vLLM, SGLang or TensorRT-LLM only on matched checkpoints, precision,
hardware and workloads. Apply the [benchmark methodology](README.md) to
each comparison.

[Loopy](https://github.com/itsthecsguy/loopy/tree/3aa4200226577c631d4b8bba872f059c1732b044)
is a Rust/CUDA/Metal execution reference, not yet a matched CUDA baseline.
Its [Qwen4 expert binding](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/crates/loopy-engine/src/cuda/qwen4_weights.rs#L232-L270)
accepts Q4_K, Q6_K, Q8_0 and Q4_0, not the IQ4_XS gate/up banks in
Ribn's GGUF. The [CUDA type mapping](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/crates/loopy-cuda/src/kernels.rs#L31-L60)
also lacks Q5_K. GGUF parsing alone does not establish device support.

Loopy's [published RTX 5090 results](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/BENCHMARKS.md#qwen4-35b-a3b-q4_k_m-on-one-rtx-5090)
report 14,720 tokens/s at pp2048 and 315 at tg128 on Q4_K_M. In a
separate single-prompt test, plain decode reached 304 tokens/s and
DFlash2 averaged 713 across three 3,000-token runs, matching Loopy's own
greedy tokens. Neither test measures Ribn's RTX 4090 chat workload.
Compare plain decode first; report draft acceptance, verified tokens per
step and target-only parity separately for speculative execution.

At `3f4c934b9534bc311f8cc3ed8259e6c58455ac91`, llama.cpp recognizes the
shard's [`qwen4exp` architecture](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/src/models/qwen4exp.cpp)
and parses PLE metadata. Its [CUDA quantized matrix-vector path](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/ggml/src/ggml-cuda/mmvq.cu#L790-L826)
uses device IDs to select expert weights independently of output slots.
The [short endpoint control](#short-endpoint-control) ran this revision
on the same split artifact with FP16 KV. It rejected FP8 KV.

## Release snapshot (2026-12-04)

| Reference | Revision and relevance |
| --- | --- |
| [Qwen weights, processor and model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | `849378c8db0d4537b7c6731738147378729d8920`; BF16 SafeTensors, processor and token-ID reference. |
| [ggml-org GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/139730111990ae9f6dee8c4660d15a3b7a127c95) | `139730111990ae9f6dee8c4660d15a3b7a127c95`; `Qwen4-35B-A3B-Q4_K_M.gguf` is 36,007,915,136 bytes. Hub LFS SHA-256: `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`. Candidate for a matched llama.cpp comparison, not yet downloaded or run for this gate. |

The [released config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)
is `qwen4_moe` (`qwen4_moe_text`), not the `qwen35` GGUF architecture
accepted by the retired Qwen loader. The CLI accepts only the pinned packed pair for Qwen4.
The model combines 30 Gated DeltaNet layers and 10 sparse-attention layers,
256 routed experts (8 selected per token, plus a shared expert), four residual
branches, and a bigram/trigram per-layer embedding (PLE) at layer 2. The
existing recurrent and paged paths are useful references, not drop-in support.
Map the exact continuation state and read dependencies before considering
prefix reuse, preemption, or shared kernels.

The Q4 file exceeds a 24 GiB device if kept entirely resident. The
[GGUF card](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/139730111990ae9f6dee8c4660d15a3b7a127c95/README.md)
reports a 14.1 GB lazily read n-gram table and 21.9 GB resident **RAM** with
lazy loading; neither figure qualifies 4090 VRAM, scratch, KV, or peak usage.
Pin host/disk placement as well as GPU offload and measure cold and warm access
separately. Do not infer a fit from 3B active parameters. The release recipes
for [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and
[SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
are compatibility leads, not verified like-for-like 4090 configurations.

## Local quantized reference

Start the 24 GiB investigation with the two-shard
[Unsloth UD-IQ4_XS GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ4_XS)
and [Seppia](https://github.com/sfumato-ai/seppia/tree/cc104b51f6cabe5180c8434df74a84635dafb7df).
This is a different artifact and execution strategy from the ggml-org Q4_K_M
above. Neither the Q4_K_M file size nor the BF16/FP8 weight footprint settles
whether this configuration fits.

- Record both shard hashes, the tensor-type histogram by component, tokenizer
  revision, exact runner build and effective settings. Verify where the n-gram
  tables and embeddings reside. Measure peak host RAM and VRAM during loading,
  prefill and decode, and record KV growth rather than extrapolating from a
  configured context limit.
- First compare one active request at short context, with host embeddings,
  elastic FP8 KV and no drafter. Check that speculation is actually disabled.
  If the reference cannot run that way, record the limitation; use a compatible
  non-speculative reference for token-level comparisons.
- Measure [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  separately as a user-facing baseline. Distinguish queued arrivals from
  parallel decode. A single-active-request result is not a batched throughput
  result, and an IQ4 result does not establish BF16 datacenter parity.

### Verified directory inventory

Reproduce with [the inventory script](qwen4_inventory.py). The first command
requests only the two aligned GGUF directories (11,006,752 bytes total).
The second reads the entire local pair to check both SHA-256 hashes against
the [pinned LFS records](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ4_XS).
Run the latter separately from cold-start measurements: it warms the file cache.

```sh
uv run --python 3.13 benchmarks/qwen4_inventory.py --public-headers
uv run --python 3.13 benchmarks/qwen4_inventory.py --local /path/to/UD-IQ4_XS
```

The public headers identify **qwen4exp**, not the SafeTensors config name.
The two directories contain 912 tensors. Packed block sizes and offsets
reconcile exactly with the published file sizes (32,036,540,704 bytes total).
Both local shard SHA-256 hashes also matched the pinned LFS records
(`sha256sum` on the two files). File integrity does not establish runtime fit.

| Mutually exclusive storage | Packed bytes | Representation |
| --- | ---: | --- |
| Shard 2: per-layer n-gram table | 11,520,258,048 | IQ4_NL, not IQ4_XS |
| Shard 1: ordinary input embeddings | 349,634,560 | Q5_K |
| Shard 1: prediction block 40 | 593,886,208 | Includes its own experts and indexer |
| Shard 1: routed experts in blocks 0–39 | 17,448,304,640 | IQ4_XS gate/up, Q4_K down |
| Shard 1: other base tensors | 2,113,450,496 | Includes output head, shared experts and PLE projections |

With just the n-gram table off device, packed weights occupy **19.10 GiB**.
Excluding ordinary input embeddings and the optional prediction block as well
leaves **18.22 GiB**. These are payload sizes; see the [native CUDA
measurement](#native-cuda-base-weight-residency) for actual residency.
The [PLE reader](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/ple.cpp)
chooses host I/O separately from [embedding placement](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/load.cpp).
Measure repacking, staging, driver allocations, recurrent state, indexer, KV
and any external drafter separately. The embedded prediction block is not DFlash2.

The 40 base blocks have 30 recurrent and 10 attention entries. PLE is at
zero-based block 1. Tokenizer metadata says `pre=qwen4`, no automatic BOS and
EOS 248046, while PLE has its own EOS 248044. Verify generation stops and
n-gram boundary handling independently rather than copying one ID into both roles.

### Host prerequisites

Run `cargo test -p ribn-core --test iq4_lookup --test hybrid_history`.
The [lookup fixture](../crates/ribn-core/tests/iq4_lookup.rs) reduces the
second directory to three synthetic 128-element rows. It checks a 72-byte
row against a `gguf==0.19.0` IQ4_NL vector, including nibble order and
independent block scales. This reader does not load shard 1 or compute PLE IDs.

The [history probe](../crates/ribn-core/tests/hybrid_history.rs) compares
chunked CPU carry and paged four-token sums with a contiguous reference.
It checks the 204→205 page split, the 2,048→2,049 read cap and lane reuse
after cancellation. The CPU recurrence is `0.9 * state + input`; pooling
and selection are test operations, not Qwen4 GDN or sparse attention.
Neither test verifies checkpoint payloads, logits or device execution.

### Component comparison

[Model-local Rust reference](../crates/ribn-models/src/arch/qwen4.rs) vs
[Seppia](https://github.com/sfumato-ai/seppia/tree/cc104b51f6cabe5180c8434df74a84635dafb7df)
on an RTX 4090, CUDA 13.3.73, sm_89. Only the **upstream kernels** ran on
the GPU. The [test](../crates/ribn-models/tests/qwen4_reference.rs) ran on
the host. No Ribn device path, full forward, serving or throughput is implied.

- **PLE:** shard 1 supplies the head boundaries and multipliers. Seppia's
  `hash_tokens` on IDs `42 101 248046 7 248044 7 101` selected 112 rows.
  The Rust gather matched FNV-1a over all 14,336 little-endian FP32 values
  decoded independently from shard 2 (binary16 scale × IQ4_NL levels).
  Only 248044 cuts PLE history. This checks lookup, not PLE projection.
- **GDN:** one 128-wide value head, 17 synthetic BF16 steps with supplied
  log decay and beta. Maximum absolute errors vs `recurrent_step` were
  3.90e-9 over the outputs and 2.98e-8 over the final FP32 matrix. The
  1e-5 absolute limit allows FP32 reduction reordering on this bounded input.
- **Sparse index:** append synthetic keys through lengths 2047, 2048, 2049,
  2052. At the last two cuts all pooled FP8 bytes, 512 selected IDs in
  order and their scores matched exactly. Using host power functions for
  rotary frequencies initially changed three bytes at 2049. The reference
  now pins the 32 sm_89 fast-exponential frequencies. No claim of bit
  equality for other inputs or architectures. The queries are supplied
  after normalization and rotation; attention values are not computed.

To reproduce, set `SEPPIA` to the pinned source root and `RIBN_PLE_SHARD`
to the absolute path of the verified second shard. The generator reads
the pinned selector's scratch score layout; recheck it before changing revisions.

```sh
work=$(mktemp -d)
nvcc -ccbin g++-15 -std=c++20 -O2 -arch=sm_89 -I"$SEPPIA/src" -I"$SEPPIA/include" \
  -Xcompiler=-ffunction-sections -Xlinker=--gc-sections benchmarks/qwen4_reference.cu \
  "$SEPPIA/src/kernels/gdn/recurrent.cu" "$SEPPIA/src/kernels/attn/qsa_indexer.cu" \
  -o "$work/reference"
"$work/reference" > "$work/oracle"
RIBN_QWEN4_ORACLE="$work/oracle" RIBN_PLE_SHARD="$RIBN_PLE_SHARD" \
  cargo test -p ribn-models --test qwen4_reference -- --include-ignored --nocapture
rm "$work/reference" "$work/oracle" && rmdir "$work"
```

### Packed projection CPU check

The [Rust shard reader](../crates/ribn-models/src/arch/qwen4/shard.rs) checks
shard one's length and the SHA-256 of its aligned directory before reading
the pinned GGUF v3 tensor records. It checks shape and encoding at lookup
and reads one selected expert at a time. It is not a general GGUF loader or
a substitute for the full payload hashes. The 911 offsets and lengths matched
`gguf==0.19.0` on the pinned public header.

The earlier CPU check at `ed40ccc` used bounded public ranges for nine
complete matrices. It tested the file encodings before the execution-time
conversions below, not the current replay arithmetic:
block 0 Q5_K QKV+gate, Q8_0 beta+alpha and output; block 3 Q8_0 query+gate,
key, value and output, plus both BF16 index projections. A disposable harness
remapped their offsets to a compact file; it did not open a full checkpoint.
For each matrix with input width 2048 or 4096, compare the Rust projection
with `gguf.quants.dequantize` followed by a float64 matrix-vector product,
cast to FP32 then rounded to BF16. Use zero-based channel `i` and two inputs:

1. 127 when `i % 32 == 0`, otherwise `(17*i) % 253 - 126`.
2. BF16-rounded `sin(0.123*i) * (0.05 + ((i // 32) % 19) / 8)`.

For quantized weights, independently round activations per 32 values:
`rint(x * (127 / maxabs))` with FP32 scaling and ties to even, then
multiply by `maxabs * float32(1/127)`. That check used BF16 index projections directly.
Of 26,304 outputs per input, one query+gate value differed on the first
input and four QKV+gate values on the second. Worst per-matrix relative L2
was 6.63e-5 and 3.36e-5 respectively. This checks packed arithmetic, not
agreement with CUDA on live activations.

### Output head CPU check

`packed_output_head` uses the actual two Q8_0 mixer matrices, FP32 norm
and Q6_K vocabulary matrix. Unlike the block mixer there are no injection
rows. The pinned S8 path rounds all 248,320 logits to BF16 even though
it writes an FP32 buffer. The vocabulary GEMV accumulates 32-channel groups
across four warps; the short Q6_K mixer uses one. The deterministic input at
flattened branch index `i` is BF16-rounded
`((17*i)%253 - 126) * (1 + (i//32)%19) / 512`.

An independent check used the authenticated directory and bounded payload
ranges for these four tensors, `gguf==0.19.0` dequantization and float64
products. Apply grouped RMS, Q8 activation rounding and BF16 intermediate
rounding as in the block mixer. All 2,048 mixed values matched. On the
same mixed vector, a single-accumulator CPU control **before final BF16
rounding** with direct Q6_K dequantization gave logit relative L2
1.98e-4. Rounding the expanded 16-element subscales to FP16 before
multiplying by the signed codes reduced this to 1.51e-7 (maximum absolute
error 1.30e-6). Both unrounded comparisons preserved the ordered top eight. Final BF16
rounding tied ranks seven and eight; break ties by ascending token ID.
This synthetic input isolates the head; it does not qualify a decode.

### Captured decode replay

The [capture tool](qwen4_capture.py) instruments a disposable copy of
Seppia at the revision above. On an RTX 4090 (CUDA 13.3.73, sm_89), the
verified Unsloth pair ran a teacher-forced forward with 2,055 deterministic
raw token IDs, no drafter, 512-token prefill chunks and FP8 KV. Seppia
reported a 10.73 GiB pinned host PLE table with GPU gather. This is not
Ribn's file-backed CPU lookup path or a peak memory measurement.

[Host replay](../crates/ribn-models/tests/qwen4_decode.rs) starts at
zero-based position 2050 with the captured history. It advances four
steps without reloading state, using Seppia's per-step input projections
for the first GDN and first sparse attention layer. This crosses from two
raw index keys to a complete block and then a new partial block. The
second pass checks the original captures byte for byte, projects the Rust
results with Seppia's live weights and restores the original output before
continuing. It does **not** propagate Ribn error through later layers.

| Compared across positions 2050–2053 | Worst relative L2 | Max absolute error |
| --- | ---: | ---: |
| GDN FP32 carry, all 32 value heads | 1.16e-7 | 4.18e-7 |
| Convolution, gated GDN and its output projection | 0 | 0 |
| Gated sparse attention, 16 query heads | 1.04e-4 | 0.00048828125 |
| Sparse attention after output projection | 0 | 0 |

All new FP8 KV rows, pooled keys and ordered 512-block selections matched.
Relative L2 is the per-step norm of the difference divided by the reference
norm. The test limits are 1e-4 for FP32 carry, 1e-3 for convolution and
1e-2 for BF16 gated and projected outputs, allowing reduction and rounding
differences. Multiplication by a rounded reciprocal in SiLU initially failed
the carry limit; direct division fixed it. The token IDs test execution,
not language quality. The capture synchronizes device work and is not a benchmark.

[Coupled replay](../crates/ribn-models/tests/qwen4_experts.rs) takes the
second-pass projections back into Rust. For blocks 0 and 3 independently,
it injects the update into four captured residual branches, normalizes and
mixes them, chooses eight experts, runs their packed IQ4_XS gate/up and
Q4_K down matrices plus the shared Q8_0 expert, and updates the branches.
It reads only selected expert slices from the verified first shard.
In this control each position starts from its own
captured pre-injection branches and attention injection coefficients.

The initial global FP32 softmax passed the isolated attention limits but
changed the eighth expert at block 3, position 2051. The combined update
then differed by 31% in relative L2. The pinned cooperative attention path
uses 32 splits, 16-key tiles and FP16 probabilities for the value product
but FP32 normalization. Matching this made all eight projected rows exact.
Direct BF16 activation accumulation for Q4_K down and grouped RMS reduction
further reduced feed-forward differences.

| Across both blocks, four positions each | Worst error | Limit |
| --- | ---: | ---: |
| Router weights on identical inputs, max absolute | 1.50e-8 | 1e-5 |
| Injected residual, relative L2 | 0 | 1e-2 |
| Mixed router input, relative L2 | 0 | 1e-2 |
| Coupled router weights, max absolute | 1.50e-8 | 1e-2 |
| Combined expert update, relative L2 | 0 | 2e-2 |
| Final four branches, relative L2 | 0 | 1e-2 |

Both router checks require identical ordered top-eight IDs; all 64 matched
in each check. The identical-input shared gate logit also matched in BF16.
This small sample does not establish routing stability across the model.

**Native projections and consecutive blocks.** On the same four positions,
`native_inputs` starts from each block's pre-attention branches. All mixed
inputs and projected GDN and sparse rows matched numerically for blocks 0
and 3. `native_output_to_experts` replaces the live Seppia output projection
with Rust on the emitted heads. It reproduced the control table above.

`consecutive_blocks` starts with block 3's captured branches at each position.
Rust runs sparse attention, residual mixing and experts, then feeds those
branches directly into recurrent block 4. Both histories start at 2050 and
advance without reloading. The test reads projections, norms, convolution
and recurrence parameters, routers and expert weights from shard one.
It checks that the reference has no intervening branch transformation.

- All 2,048 ordered sparse ranks, new FP8 KV rows and pooled keys matched.
- Both layers' input mixes and output projections had zero relative L2.
  All 64 ordered expert IDs and all eight final BF16 branch arrays matched
  exactly. Worst block-4 FP32 carry relative L2 was 1.44e-7 (limit 1e-4).
- The file stores BF16 index weights, but the pinned dense INT8 profile
  converts them to one scale per row at load. Using BF16 directly missed
  the index-key limit (1.27% versus 1%). The reference also stores expanded
  Q5_K and Q6_K scales in FP16. Matching those conversions, split reductions
  and routed activation rounding removed rank and expert differences.

**From token IDs through block 7.** `from_tokens` starts from each raw ID
at positions 2050–2053. Rust reads one 1,408-byte Q5_K vocabulary row,
broadcasts it to four branches and runs blocks 0–7 without substituting
captured activations. Before block 1, [PLE](../crates/ribn-models/src/arch/qwen4/ple.rs)
gathers 16 IQ4_NL rows, projects keys and values with row-scaled INT8
weights, gates each branch and adds a four-tap convolution with dilation
three. The token suffix comes from the input sequence. Seppia supplies
initial GDN, sparse and PLE convolution histories once, not a Rust prefill.

On the RTX 4090 with CUDA 13.4.92 and GCC 16.2, both full-file hashes
matched. All four embedding broadcasts, normalized PLE updates and post-PLE
branches matched exactly. Across 32 block steps the worst mixed-input
relative L2 was 7.39e-9 (block 1, position 2051). Projected outputs had
zero relative L2. All 256 ordered expert choices, 4,096 sparse ranks and
32 final BF16 branch arrays matched exactly. Worst FP32 recurrent carry
relative L2 was 1.35e-7. Matching warp reductions fixed block 6; block 7
also needed single-rounding reciprocal RMS and closer simulation of tensor
core accumulation. The CPU eight-product alignment model is an approximation,
not a hardware guarantee.

**Full decode replay: exact with CUDA pointwise math only.** `RIBN_FULL=1` adds the remaining base blocks
and output head (not the optional prediction block). The replay advances
four positions per layer so it only needs one layer's weights and history
at a time. It records numerical failures but continues on the same input
IDs without resetting branches, carry, KV or selected experts.

- `captured_output_head` passed: starting from captured block-39 branches,
  both the final mixer and all 993,280 logits matched numerically. Using
  the captured mixed row directly also matched. Unrounded FP32 scores
  initially missed by up to 0.0303 at position 2050.
- `token_to_logits` first missed exact residuals at block 8, position
  2051 (relative L2 5.30e-5). The projected update matched; replaying the
  feed-forward mixer on identical residuals found one differing BF16
  channel. At position 2053 the block-8 projection itself differed.
  The first ordered expert mismatch was at block 10, position 2053.
  Overall 72 of 160 ordered expert lists differed.
- Propagated logit relative L2 was 0.02295, 0.02699, 0.02102 and 0.02554;
  worst absolute error was 0.4375. Top one matched at every position, but
  no ordered top eight matched. Require relative L2 below 1e-3, maximum
  absolute error below 0.01 and exact ordered top eight, in addition to
  the intermediate checks. Top-one agreement is not a pass.

**CUDA pointwise control: passed.** On an RTX 4090 with CUDA 13.4.92,
`cuda_pointwise_token_to_logits` matched Seppia at positions 2050–2053
on the pinned UD-IQ4_XS shards. All 160 block outputs, ordered expert
IDs and routing weights matched, as did the 120 recurrent carries,
40 sparse rank lists, appended KV rows, index pools, recurrent and
sparse head outputs, final mixed rows and all 993,280 vocabulary logits.
The control requires numerical equality for logits, not just the
CPU-only error bounds. No captured intermediate replaces a computed row.

The verification build used GCC 16.2.1 with `-allow-unsupported-compiler`
for both CUDA builds. The commands below use GCC 15 for Seppia instead.

The [probe](qwen4_pointwise.cu) accepts only an operation, a count and
Rust-computed FP32 operands. It supplies reciprocal square root, sigmoid,
SiLU, exponential, softplus, approximate base-2 exponential and fast sine
and cosine. Rust still loads and unpacks weights, reduces dot products,
advances state, selects experts and computes the output head. The host
test never invokes this helper.

The first mismatches on identical inputs explain why the distinction matters:

- At block 8, host and device convolution SiLU rounded the same input
  (`0xbd4da980`) to BF16 `0xbcc9` and `0xbcc8`. At block 10, position
  2052, a single normalized channel (5596) changed mixed channel 1500.
  Using device reciprocal square root matched all 320 isolated mixer rows.
- Sparse attention uses approximate base-2 exponentials, including in its
  gate. Recurrent decay uses a thresholded softplus and exponential.
  The shared expert divides directly for SiLU, while routed experts
  multiply by the rounded sigmoid. Matching these operations moved the
  first residual mismatch to block 31, position 2051.
- For projected query and key rotation, reduce the angle with a split
  2π before fast sine and cosine. Matching this step closed the remaining
  residual and logit differences on this capture.

This is a numerical control, not a Ribn CUDA model runner, a performance
measurement, prefill from empty state or free-running generation.

To reproduce on Linux, set `SEPPIA` to an **absolute, disposable, pristine**
source root, `MODEL` to the absolute first shard path and `CUDA_HOME` to
the toolkit. Run from Ribn. By default the script edits only the pinned forward file
and creates a private capture directory in that tree. Keep the captures
local: they include checkpoint weights and activations. Delete the disposable
tree after verification; do not install or serve the instrumented build.

```sh
uv run --python 3.13 benchmarks/qwen4_inventory.py --local "$(dirname "$MODEL")"
python3 benchmarks/qwen4_capture.py "$SEPPIA"
export PATH="$CUDA_HOME/bin:$PATH"
cmake -S "$SEPPIA" -B "$SEPPIA/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89-real -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 -DSEPPIA_BUILD_TESTS=OFF
cmake --build "$SEPPIA/build" -j 12
forward() (
  cd "$SEPPIA" || exit 1
  XDG_CACHE_HOME="$PWD/cache" build/seppia ppl "$MODEL" --ctx 4096 --window 4096 \
    --prefill-tail 5 --corpus capture/input.json --drafter none --embed-host on \
    --quant kv=int8 --kv-disk off --no-qcache --no-cuda-graphs --prefill-chunk 512
)
export RIBN_QWEN4_CAPTURE="$SEPPIA/capture" RIBN_FULL=1
forward
RIBN_EMIT_ROWS=1 cargo test --release -p ribn-models --test qwen4_decode -- \
  --include-ignored --skip projected_outputs --nocapture
RIBN_REPLAY=1 forward
cargo test --release -p ribn-models --test qwen4_decode -- --include-ignored --nocapture
export RIBN_PLE_SHARD="${MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf"
RIBN_QWEN4_SHARD="$MODEL" cargo test --release -p ribn-models --test qwen4_experts -- \
  --include-ignored --nocapture --test-threads=1 --skip token_to_logits
# Optional pointwise control. Build in the disposable tree without fast math.
export RIBN_QWEN4_POINTWISE="$SEPPIA/build/qwen4-pointwise"
nvcc -std=c++17 -arch=sm_89 benchmarks/qwen4_pointwise.cu -o "$RIBN_QWEN4_POINTWISE"
RIBN_QWEN4_SHARD="$MODEL" cargo test --release -p ribn-models --test qwen4_experts -- \
  cuda_pointwise_token_to_logits --ignored --exact --nocapture
# Known failing CPU-only control. Keep it separate from the exact device-math replay.
RIBN_QWEN4_SHARD="$MODEL" cargo test --release -p ribn-models --test qwen4_experts -- \
  token_to_logits --ignored --exact --nocapture
```

### Decode from reset

The cold control uses the same two shards and five teacher-forced tokens
at positions 0–4. Rust starts with empty KV and index state, zero GDN and
PLE convolution histories, zero recurrent matrices and the default PLE
token history. Captures supply comparisons, not initial state.

**Passed with CUDA pointwise math** on the same RTX 4090 and pinned
shards. All 200 block outputs, five final mixed rows and 1,241,600 logits
matched exactly. The restored control also passed again at 2050–2053.

Two arithmetic details mattered. Through 256 tokens the short FP8 path
uses four independent FP32 online softmax accumulators rather than the
sparse path's half-rounded probabilities. After fixing that, every logit
matched but the position-3 output mixer still missed channel 158
(BF16 `0x3e7b` instead of `0x3e7a`). The final Q8 up projection in
[`s8tc_gated_mix_kernel`](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/kernels/dense/s8tc.cu#L1116-L1134)
accumulates eight 32-column tiles in order, not in four interleaved sums.
Changing only this projection closed the strict gate.

This tests decode, not prefill. With normal one-token prefill, the first
block's mixed MoE input matched but its output already differed (relative
L2 0.00450). In cold mode the capture tool also edits the pinned
`src/engine/validate.cpp` and `src/nn/moe.cpp`. By default the validation
driver calls `decode_logits` at zero after reset. The optional paired run
below keeps normal prefill. Neither path changes the model kernels.

Use a **second pristine tree**. Repeat the build above with
`python3 benchmarks/qwen4_capture.py --cold "$SEPPIA"` instead of the
default instrumentation. Set `RIBN_QWEN4_CAPTURE` and
`RIBN_QWEN4_POINTWISE` to paths in that tree, run `forward` once with
the same `--prefill-tail 5` and no `RIBN_REPLAY`, and build the pointwise
probe as above. Skip the restored-history tests and run:

```sh
RIBN_QWEN4_SHARD="$MODEL" cargo test --release -p ribn-models --test qwen4_experts -- \
  cuda_cold_token_to_logits --ignored --exact --nocapture
```

### Isolate one-token prefill from decode

After the cold capture, use the **same instrumented build and input** in a
fresh process. Leave `RIBN_REPLAY` unset. The second pass writes only
`0-prefill-*` files, preserving the decode rows. The analysis needs neither
GPU access nor checkpoint files for the basic comparison. Set
`RIBN_QWEN4_SHARD` to include the down-projection control.

```sh
RIBN_PREFILL=1 forward
RIBN_QWEN4_SHARD="$MODEL" cargo test --release -p ribn-models --test qwen4_prefill -- \
  first_block_moe --ignored --exact --nocapture
```

The [diagnostic](../crates/ribn-models/tests/qwen4_prefill.rs) requires
identical block-zero residuals, mixer outputs and injection coefficients.
It passes the eight BF16 down-projection rows and FP32 routing weights to
the Rust `prefill_routed` reference. The result must match the captured
prefill sum exactly. It then changes only the reduction from rank order
to even/odd partial sums. For this one-token input, prefill activation
rows follow ascending expert ID, but the down projection scatters its
outputs back to router rank. Compare activations by ID before applying
decode weights and reduction order to the prefill down rows.

**Paired checkpoint result:** the shared gate, shared output and all eight
expert IDs matched. All eight routing weights differed (maximum absolute
error 1.04e-7), but substituting decode weights and reduction order changed
none of the 2,048 BF16 routed channels. Only one of 4,096 activation values
differed (expert 127, absolute error 1.19e-7).

With shard one, the Rust decode `Q4_K` down projection reproduced the
captured decode routed sum exactly. Feeding it the prefill activations
changed none of its eight output rows. Holding those activations, weights
and reduction fixed and switching from prefill to decode down projection
accounted for all 1,730 differing routed channels (maximum absolute error
0.001220703125). After injection, 3,489 of 8,192 branch values differed.
Source inspection of pinned Seppia explains why:
[`MoE::prefill`](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/nn/moe.cpp)
selects `wgemm_q8_kernel<ExpertFormat::q4_k>` after `quantize_q8_kernel` in
[`wgemm.cu`](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/kernels/moe/wgemm.cu)
(Q8-quantized activations with a single sequential FP32 accumulator and
FP32 block scales), whereas decode `down.cu` consumes BF16 activations
directly.

**Checkpoint verification passed at `3c18397`.** On a fresh paired RTX 4090
capture with both shard hashes verified, `Expert::prefill_routed_down`
recomputed all 16,384 values across eight expert rows exactly from the
captured activations and shard weights. Reducing those computed rows with
the captured prefill weights matched all 2,048 routed channels exactly.
This isolates block zero on one token. It does not test end-to-end prefill
or decode after prefill.

### Multi-token prefill control (2026-12-14)

A fresh disposable Seppia tree at the pinned revision was instrumented for a
4-token prefill followed by decode at positions 4–6, plus stage captures for
layer 1 GDN and layer 3 QSA. A second capture forced the same 8 deterministic
token IDs through decode from reset at positions 0–6. Prefill and decode agree
through layer zero's MoE input but diverge in its prefill MoE output; Seppia's
own final prefill logits relative L2 versus decode-from-reset was 0.27.
Prefill arithmetic cannot be inferred from decode replay.

To reproduce the MoE checks, instrument a fresh pinned tree with
`python3 benchmarks/qwen4_capture.py "$SEPPIA" --prefill-moe` before building.
Use the same `forward` command above with `--prefill-tail 4` and no
`RIBN_REPLAY`, then run:

```sh
RIBN_QWEN4_SHARD="$MODEL" RIBN_QWEN4_CAPTURE="$SEPPIA/capture" \
  cargo test --release -p ribn-models --test qwen4_prefill multi_token_ -- --ignored
```

**Multi-token prefill MoE passes across all layers.** Seppia's prefill Q8
activation quantizer uses `127 / maxabs` rather than the decode path's
`127 * reciprocal`, and its IQ4_XS gate/up kernel accumulates 32-column
sub-blocks with one sequential fused multiply-add rather than the decode tree
sum. The new prefill helpers mirror those kernels. `multi_token_prefill_moe_layers`
passes all 40 layers × 4 tokens: shared outputs, every captured expert down
row, and routed sums match bit for bit using captured routing IDs and weights.
Router IDs match everywhere; Seppia's prefill router BF16 GEMM weights differ
from the decode-order route by at most 2.09e-7. `multi_token_block_zero_moe`
also remains exact.

**Stage agreement does not establish sequence parity.** Layer 1 GDN projections,
gates, beta and convolution match for all four tokens. The normalized output
differs in 1/4096 values at position 1 (max 3.8e-6) and 2/4096 at position 2
(max 3.1e-5). The split-FP16 chunked kernel and FP32 recurrence use different
arithmetic; the contribution of each to the final error is unresolved.

Layer 3 QSA input projections match at positions 0–1. To isolate attention,
hold the captured post-preparation queries, keys, values and gate fixed.
Round K/V to E4M3, compute causal scaled dot products (scale 1/16), subtract
the row maximum and exponentiate in FP64. Divide the weighted value sum by
the unrounded exponential sum, apply the sigmoid gate and round to BF16.
Compared with Seppia, this differs in 0, 477, 449 and 593 of 4096 outputs
at positions 0–3. Rounding only the exponentials used in the numerator to
BF16 reduces those counts to 0, 0, 0 and 1. This isolates a local rounding
effect, not the cause of the entire logit gap or a reason to change the gate.

### Teacher-forced prefill and continuation

Use the pinned source, shards, build and pointwise probe above. In a fresh
tree replace the instrumentation command with
`python3 benchmarks/qwen4_capture.py "$SEPPIA" --prompt-tokens 33`
(or `4`). Run the same `forward` command with `--prefill-tail 4`, without
`RIBN_REPLAY`. This mode saves only the final prefill head and three
teacher-forced decode heads. Export `RIBN_PLE_SHARD` and
`RIBN_QWEN4_POINTWISE` as for decode from reset.

```sh
export RIBN_QWEN4_SHARD="$MODEL" RIBN_QWEN4_CAPTURE="$SEPPIA/capture"
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  prompt_then_decode_heads -- --ignored --nocapture
```

The Rust reference carries PLE, GDN and attention history through the
prompt and continuation without restoring captured state. It uses prefill
MoE during the prompt but still uses recurrent GDN and decode attention.
Check every full-vocabulary row against the common-history capture with
KL(Seppia ‖ Ribn) < 0.001 at temperature 1. This is a differential screen
for this artifact, not the independent CPU-versus-device qualification gate.

On the RTX 4090 with CUDA pointwise math, **the recurrent baseline fails
both prompts at every position**. The four-token run reused the stage capture; the 33-token run
used the head-only capture. Each row uses 248,320 logits.

| Prompt tokens | Final prefill KL | Decode +1 | Decode +2 | Decode +3 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.018742 | 0.022859 | 0.038580 | 0.034041 |
| 33 | 0.125645 | 0.121147 | 0.044518 | 0.232690 |

By contrast, `decode_from_reset_sequence` matches all 40 layers' branch
states, final mixed rows and 1,738,240 logits bit for bit over positions
0–6. It uses the seven-position decode capture, not the five-position cold
fixture. That control bypasses prefill and cannot qualify continuation.
Neither the cause of the larger gap at 33 tokens nor performance on real
prompts is established by this control.

### Prefill routing controls

Use the [four-token MoE capture](#multi-token-prefill-control-2026-12-14)
with both shards and the CUDA probe as above. Run `cargo test --release
--locked -p ribn-models --test qwen4_prefill prefill_routing_controls --
--ignored --nocapture`. This diagnostic substitutes captured prefill outputs
before residual injection, never the recurrent state, KV or decode outputs.
It compares unordered top-eight expert IDs over 40 layers × 4 prompt tokens.

| Captured outputs substituted | Changed sets | First layer, position | Prefill KL | Decode +1 | +2 | +3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| None | 49 | 3, 3 | 0.018742 | 0.022859 | 0.038580 | 0.034041 |
| GDN projections | 45 | 8, 3 | 0.003265 | 0.008212 | 0.022092 | 0.024955 |
| Attention projections | 47 | 8, 3 | 0.015223 | 0.010997 | 0.029829 | 0.015940 |
| Both projections | 32 | 11, 3 | 0.023928 | 0.008180 | 0.013462 | 0.021066 |
| Both plus routed MoE sum | 0 | none | 0 | 0 | 0.007431 | 0.012255 |

On the RTX 4090 the last control matched all logits bit for bit at prefill
and decode +1, but failed at +2 and +3. The routed sum includes the effects
of expert selection, weights and arithmetic; substituting it does not isolate
a router bug. Likewise, replacing a projection cuts off upstream differences,
not just local rounding. None of these substitutions qualifies the sequence.

### Router weights and continuation carry

Using the same four-token capture and environment, run:

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill -- \
  --ignored --nocapture --test-threads=1 fixed_input_routed_sums prefill_restored_boundary
```

**Router weights.** Regenerate `--prefill-moe` captures that lack
`0-prefill-moe-<layer>-scores`. The probe saves all 256 FP32 scores per
token immediately after the BF16 GEMM, before expert selection. On the
RTX 4090 (CUDA 13.4.92, GCC 16), 36,706 of 40,960 scores differed bitwise
from Ribn's decode-order dot products. All four combinations below reproduced
the ordered expert IDs on the same MoE inputs and down rows. Counts are
bitwise differences from the capture across 40 layers and four tokens.

| Scores | Normalization | FP32 weights / 1,280 | BF16 routed sums / 327,680 |
| --- | --- | ---: | ---: |
| Ribn decode | Decode | 1,132 | 116 |
| Ribn decode | Prefill | 1,146 | 111 |
| Captured GEMM | Decode | 701 | 20 |
| Captured GEMM | Prefill | 0 | 0 |

Decode normalizes the top eight logits. Prefill normalizes all 256, selects
eight rounded probabilities, then renormalizes in rank order. The test
requires exact weights and sums with captured scores and prefill normalization.
The effects are not additive. This does not measure how much either change
would reduce sequence KL. The baseline sequence replay uses decode routing.

**Continuation:** With both prefill projections and routed sums replaced,
decode +2 first diverged at layer 17 and +3 at layer 5. Both GDN layers
had matching mixer inputs but different output projections (182 and 337
elements respectively). Restoring only the 30 GDN carries in addition,
once before decode +1, reproduced every post-layer branch at all seven
positions and all 993,280 checked logits exactly. KV, convolution history
and PLE remained Ribn's. This is a regression check for decode from a
controlled boundary, not a pass for Ribn's own prefill.

### Batched prefill router replay

The [router probe](qwen4_router.cu) takes only Ribn's BF16 router matrix and
prompt rows. It requests one cuBLASLt heuristic with a 32 MiB workspace,
FP32 accumulation, compute-type reduction and FP32 output. Rust applies
prefill normalization and computes the shared gate and experts. Decode still
routes one token at a time. This is a differential test, not a serving path.

Build alongside the pointwise probe and use the same shard variables. Set
`RIBN_QWEN4_CAPTURE` to a fresh `--prefill-moe` capture for the first two
tests. For the last test use each `--prompt-tokens` capture (4 and 33).

```sh
export RIBN_QWEN4_ROUTER_GEMM="$SEPPIA/build/qwen4-router"
nvcc -std=c++17 -arch=sm_89 benchmarks/qwen4_router.cu -lcublasLt -o "$RIBN_QWEN4_ROUTER_GEMM"
cargo test --release --locked -p ribn-models --test qwen4_prefill -- \
  --ignored --nocapture --test-threads=1 prefill_router_scores prefill_gemm_restored_projections_and_carry
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  prompt_gemm_then_decode_heads -- --ignored --exact --nocapture
```

On the RTX 4090 (CUDA 13.4.92, GCC 16), all 40,960 scores matched bitwise
on the four-token captured inputs. Restoring only the prefill GDN and
attention projections and the boundary GDN carry reproduced all 160 expert
sets, every post-layer branch and all 993,280 logits exactly. This time Ribn
computed the routed sums without substituting scores, weights or expert rows.

**With recurrent GDN and decode attention, both prompts fail KL < 0.001 at all four positions.**
With no intermediate substitutions, the router change reduced worst KL on
the longer prompt but increased it on the shorter one. Fixed-input score
parity was not tested at 33 tokens.

| Prompt | Baseline worst KL | GEMM prefill | Decode +1 | +2 | +3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.03858 | 0.01859 | 0.01783 | 0.03944 | 0.05763 |
| 33 | 0.23269 | 0.05703 | 0.08662 | 0.02966 | 0.11011 |

### Projection controls with batched routing

With the four-token `--prefill-moe` capture, both shards and both CUDA probes
from the batched replay above, run:

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill -- \
  --ignored --nocapture --test-threads=1 prefill_gemm_projection_controls
```

These controls replace only the listed prompt projections. Ribn computes
all routed sums and keeps its own GDN carry and KV. On the RTX 4090, the
first branch mismatch without substitutions was at GDN layer 1, position 2
(10 of 8,192 values). The first changed expert set was at layer 3, position 3.

| Attention P×V weights | Restored projections | Changed sets / 160 | Prefill KL | Decode +1 | +2 | +3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | None | 52 | 0.01859 | 0.01783 | 0.03944 | 0.05763 |
| FP32 | GDN | 37 | 0.00441 | 0.00768 | 0.00879 | 0.01558 |
| FP32 | Attention | 51 | 0.01562 | 0.00908 | 0.01265 | 0.02706 |
| Either | Both | 0 | 0 | 0 | 0.00743 | 0.01225 |
| BF16 only (`d3f6818`) | None | 47 | 0.02513 | 0.01139 | 0.04569 | 0.04081 |
| BF16 only (`d3f6818`) | GDN | 4 | 0.001016 | 0.001167 | 0.00887 | 0.01172 |

Restoring both projections keeps all prompt branches exact. Before replacing
those outputs, 1,892 GDN values differed across 12/120 rows. Attention
differed in 44,195 values across 30/40 rows with FP32 weights, versus 320
values in one row with BF16 weights. With GDN restored, the latter first
diverged at layer 27, position 2 and changed expert selection at layer 32.

The `prefill_bf16_pv_controls` experiment at `d3f6818` rounded only the
unnormalized numerator weights. It missed KL < 0.001 even at prefill with
GDN restored. The four-token control below replaces that approximation.

### Four-token attention and GDN core isolation

Regenerate `--prefill-moe` captures that lack `0-prefill-1-core` or
`0-prefill-27-heads`. With the same two probes and shards, run:

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill -- \
  --ignored --nocapture --test-threads=1 prefill_projection_stages \
  prefill_gdn_core_controls prefill_restored_core_and_carry
```

**Attention:** With captured mixer outputs, BF16 numerator rounding alone
left five head values different. One at layer 27, position 2 changed 320
projected values. Modeling eight-product QK accumulation alone on top of
that rounding left two head differences but no projection differences.
Modeling both QK and PV accumulation and summing adjacent FP32 probability
pairs matched all 163,840 head and 81,920 projection values bitwise. The
control handles up to four keys and leaves decode unchanged.

**GDN:** All 30 layers matched convolution, log decay and update weights
bitwise. The recurrent oracle differed from chunked prefill in 129 of
491,520 BF16 core values before gated normalization, 122 after it and 1,892
projected values. At layer 1, position 2, two core differences (max absolute
1.19e-7) changed two gated values and 18 projection values. Substituting the
captured core reproduced every gated and projected row exactly.

On the RTX 4090 with batched routing and the four-token attention control,
Ribn computed all projections and expert outputs in these sequence runs:

| Substituted GDN state | Changed expert sets | Prefill KL | Decode +1 | +2 | +3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 47/160 | 0.02110 | 0.01162 | 0.04884 | 0.04346 |
| Prompt cores | 0/160 | 0 | 0 | 0.00743 | 0.01225 |
| Prompt cores and boundary carry | 0/160 | 0 | 0 | 0 | 0 |

The last control requires bit-exact branches at all seven positions and all
993,280 logits. It isolates the remaining four-token gap to GDN core and
carry arithmetic. With recurrent GDN the unsubstituted sequence fails every
position; this control does not cover 33-token prefill.

### Four-token chunk replay

**Passed without intermediate substitutions.** On the same RTX 4090 with
CUDA 13.4.92, `chunk_then_decode` matched all four mixed rows
and all 993,280 logits bit for bit (KL 0 at positions 3–6). The capture
directory contained only `input.json`, four reference mixed rows and four
logit rows. Ribn started from empty state, used the batched router and
four-token attention control, and carried its own GDN state, convolution
history, KV and PLE into decode.

Use the pinned shards and both CUDA probes above. Run the stage check with
`RIBN_QWEN4_CAPTURE` pointing to the `--prefill-moe` capture, then the
sequence check with the `--prompt-tokens 4` head-only capture. Both commands
use the four-token `forward` settings (`--prefill-tail 4`).

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  prefill_projection_stages -- --ignored --exact --nocapture
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  chunk_then_decode -- --ignored --exact --nocapture
```

The [chunk calculation](../crates/ribn-models/src/arch/qwen4/prefill.rs)
solves the triangular system for the four delta updates, then computes the
readout and final carry with split-FP16 products. On the pinned device, the
alignment exponent for a product is the sum of the operand exponents before
product normalization. Nonzero FP16 subnormals use exponent −14. Using
normalized products instead missed six core values and 2,499,924 carry
values. The corrected replay matched all 491,520 BF16 core values and all
15,728,640 FP32 carry values on the 30 layers' fixed inputs.

**Compatibility is not higher accuracy.** An independent FP64 recurrence
used the same BF16 convolution rows and FP32 gates. Of 129 differing BF16
core values, the recurrent oracle was closer to the unrounded FP64 result
in 113 cases and the chunk replay in 16. Worst per-layer carry relative L2
against FP64 was 1.12e-7 for recurrence and 4.39e-7 for the chunk. Retain
the recurrent accuracy oracle. The chunk result covers a single four-token
prompt from reset, not a second chunk, general generation or throughput.

### Crossing the 32-token chunk boundary

**Passed without intermediate substitutions.** On the same pinned GGUF,
RTX 4090 and CUDA 13.4.92, `chunk_then_decode` matched all four mixed rows
and 993,280 logits bit for bit (KL 0 at positions 32–35). Ribn started from
reset and used only the token history and expected heads. The independent
33-token stage capture reproduced those same heads byte for byte. The
four-token regression passed again with the same binaries.

To reproduce, rebuild both CUDA probes and repeat the two commands above.
Use `--prefill-moe 33` for `prefill_projection_stages` and `--prompt-tokens 33`
for `chunk_then_decode`, each on a fresh pinned source tree with
`--prefill-tail 4`. The GEMM probe now also takes BF16 inputs and expanded
PLE weights for the 8,192-row key and 2,048-row value projections. It does
not read model files or captures.

- **GDN:** The one-token tail uses the first chunk's carry for both key
  prediction and query readout. All 4,055,040 BF16 core values and
  15,728,640 FP32 terminal carry values matched on fixed inputs.
- **Attention:** The second 32-key tile rescales the running numerator and
  softmax mass together. Using the device fast reciprocal removed the last
  three BF16 head differences. All ten layers matched both the prompt heads
  and projections and the three continued projections.
- **Dense projections and PLE:** The 33-row batch uses unsplit Q8 reductions
  and BF16 GEMMs for PLE rather than the short-batch projection order.
  With sequential INT8 accumulation in decode, positions 32–34 matched but
  position 35 failed (KL 0.0498). The first difference was 11 branch values
  after PLE, before layer 1 attention. Interleaving each vector's two halves
  and reducing 16 lane totals before scaling closed the gap.

The recurrent oracle was closer to FP64 for 1,862 of 2,077 disputed core
values, the chunk path for 215. Worst per-layer carry relative L2 was
4.55e-7 and 7.04e-7 respectively. Keep recurrence as the accuracy oracle.
This test covers one full chunk and a one-token tail, not a second full
chunk, sparse attention, independent model accuracy or serving readiness.

### Two full GDN chunks

**Passed without intermediate substitutions.** On the same RTX 4090 and
pinned UD-IQ4_XS GGUF, the 64-token prompt and three teacher-forced steps
matched all four mixed rows and all 993,280 logits bit for bit. KL was zero
at positions 63–66. The sequence directory held only `input.json` and eight
expected output files. A separate stage capture reproduced those files
byte for byte. The four- and 33-token stage and sequence regressions passed
with the same binaries.

At 64 rows the reference switches eligible dense projections to FP8. The
shorter prompt's Q8 path already disagreed on layer 0's first log decay.
Ribn now expands the packed weights, computes per-row E4M3 scales and sends
only the quantized operands and matrix dimensions to a cuBLASLt probe. It
rescales the BF16 GEMM result in Rust. This is a change in arithmetic on the
same GGUF, not qualification of an FP8 checkpoint.

- Keeping query, gate, key and value in one 9,216-row projection mattered.
  Separate GEMMs changed 32 of 4,096 first-token attention values at layer 3.
  Fusing the running softmax mass rescale with the first partial sum removed
  the last BF16 head difference at layer 19, position 49.
- With the dense projections matched, the sequence still failed at position
  63 (KL 0.05155). The first attention input difference was at layer 1,
  position 13. PLE and the standalone mixer normalization reduce warp sums
  as a tree; the fused residual path adds adjacent pairs in sequence.
- All 7,864,320 BF16 GDN core values and 15,728,640 terminal FP32 carry
  values matched on fixed inputs. Of 4,120 disputed core values, recurrence
  was closer to FP64 for 3,596 and chunk replay for 524. Worst per-layer
  carry relative L2 favored chunk replay on this prompt (6.40e-7 versus
  8.20e-7). Neither comparison establishes independent model accuracy.

Use the same shard and probe environment as above. Build the additional
[FP8 probe](qwen4_fp8.cu) and generate `--prefill-moe 64` and
`--prompt-tokens 64` captures from separate pristine source trees, both
with `--prefill-tail 4`. Point `STAGES` and `HEADS` at their respective
capture directories. The first check isolates GDN using captured convolution
rows and gates; the second recomputes projections from layer inputs; only
the last checks the sequence from reset.

```sh
export RIBN_QWEN4_FP8="$PWD/target/qwen4-fp8"
nvcc -std=c++17 -arch=sm_89 benchmarks/qwen4_fp8.cu -lcublasLt -o "$RIBN_QWEN4_FP8"
for test in prefill_gdn_fixed_inputs prefill_projection_stages; do
  RIBN_QWEN4_CAPTURE="$STAGES" cargo test --release --locked -p ribn-models \
    --test qwen4_prefill "$test" -- --ignored --exact --nocapture || exit 1
done
RIBN_QWEN4_CAPTURE="$HEADS" cargo test --release --locked -p ribn-models \
  --test qwen4_prefill chunk_then_decode -- --ignored --exact --nocapture
```

This covers dense attention and two internal GDN chunks in one prefill
call. It does not test splitting a request across prefill calls, sparse
attention, free generation or serving performance.

### Separate prefill calls

**Passed on the same RTX 4090 and pinned GGUF.** The reference recorded
`(start, rows)` pairs `(0, 32)` and `(32, 32)` inside its prefill loop. Ribn
made two separate calls to [Sequence::prefill](../crates/ribn-models/src/arch/qwen4/sequence.rs)
followed by three calls to `decode`. The final prompt head and all three
teacher-forced heads matched bit for bit: four mixed rows, 993,280 logits
and zero KL at positions 63–66. No intermediate values were available to
the model. The one-call 4-, 33- and 64-row sequences passed through the
same model API, and their fixed-input stage checks passed separately.

Use the same `--prompt-tokens 64` capture recipe as above in a fresh tree.
Add `--prefill-chunk 32` to the reference run, keeping `--prefill-tail 4`.
Point `RIBN_QWEN4_CAPTURE` at the resulting directory. The split test
requires the exact two rows in `prefill.tsv`, not just the CLI option.
Keep both shard variables and the pointwise and router probes set.

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  split_then_decode -- --ignored --exact --nocapture
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  failed_prefill_discards_partial_history -- --ignored --exact
```

The two schedules are **not interchangeable**. On identical token IDs,
246,039 of 248,320 reference logits at position 63 differed in bits between
32+32 and 64. The 32-row calls use packed dense projections rather than
the 64-row FP8 path. Match the reference schedule before judging drift.

The synchronous sequence owns all 30 GDN carries and convolution histories,
ten attention histories, PLE history and position. Each call consumes the
old sequence and returns its successor only on success. The host-only
failure check supplies missing router rows after layer zero updates its
GDN state, then opens a fresh sequence on the same loaded model. It checks
that the position resets and the two first-layer router inputs repeat
exactly. The model still relies on external probes for device arithmetic.

### Capture-free greedy generation

The [standalone example](../crates/ribn-models/examples/qwen4_greedy/main.rs)
accepts a positive output limit followed by raw token IDs. Set the two shard
paths and the pointwise and router probes as above. It shares arithmetic
adapters with the parity tests, not their capture reader. It accepts 2–33
or 64 prompt tokens (64 requires the FP8 probe) and caps the combined
prompt and output budget at 2,048. Those are input bounds, not a claim of
parity at every length.

```sh
unset RIBN_QWEN4_CAPTURE
cargo run --release --locked -p ribn-models --example qwen4_greedy -- \
  10 760 6511 314 9338 369
# [11751,13,561,6511,314,9564,369,19241,13,561]
```

On the pinned GGUF and RTX 4090, the five IDs spell “The capital of France
is”. The output above spells “ Paris. The capital of Germany is Berlin. The”
in the shard vocabulary. The first prediction came from prefill; nine
decode calls consumed the preceding predictions. A separate six-token run
matched the prefix. Changing only France to Germany (9564) produced a
fill-in-the-blank continuation, not a direct answer. These are raw text
completions, not a chat or accuracy evaluation.

The example uses Ribn's greedy sampler, emits the metadata EOS (248046)
if selected and stops without decoding it. It does not apply a chat
template or interpret the PLE boundary as a generation stop. Host tests
cover feedback, ties, budget and EOS. The 32+32 teacher-forced regression
remained bit-exact with the shared adapters; the free-running text was
not compared against an independent generator.

### Packed CPU projection timing

On the i9-13900KF and RTX 4090, parallelizing independent packed output
rows cut median process time from **46.22 to 26.82 seconds** for the
ten-token example above. This uses more CPU parallelism, not faster GPU
kernels. Each dot keeps its original accumulation order. Both the 32+32
and one-shot 64-row checks still matched every mixed row and logit.

Build the release example at `984435b` and with the indexed Rayon row
collection, using the same shards and probes. Run the executable directly
with `10 760 6511 314 9338 369`, leaving `RAYON_NUM_THREADS` unset.
Time process launch through exit, including loading, prefill, nine decode
calls and probe teardown. Check all ten output IDs. Runs were serialized
and interleaved on the same host without flushing the filesystem cache.
Serial times were 48.65, 46.22 and 46.03 s; parallel times were 26.82,
33.21 and 26.73 s. Two additional eight-thread runs took 27.61 and
24.22 s, too little evidence to prescribe a pool size.

Separate instrumented runs timed the synchronous calls inside each of
nine decode steps. The table reports medians in milliseconds, not additive
totals or a serving latency prediction.

| Timed region | Serial | Parallel |
| --- | ---: | ---: |
| Entire model decode call | 3,664 | 1,983 |
| Packed projections, including routed Q4 down | 2,752 | 867 |
| Matrix seek, allocation and read | 368 | 469 |
| Pointwise callback, including pipe round trip | 249 | 203 |

Each step issued 750 non-routed matrix reads (1,649,676,800 bytes) and
960 routed reads (545,259,520 bytes). These are requested bytes, not
physical disk traffic. The 5,581 pointwise calls per step include device
work, not just IPC. Neither count includes initial loading.

### Resident block weights

[Model::load](../crates/ribn-models/src/arch/qwen4/sequence.rs) reads the
40 blocks' mixers, projections, routers and shared experts once. Each
`Model::sequence` borrows those weights and starts with empty histories.
The shard cursor permits one sequence at a time. Token embeddings, PLE
table rows and selected experts remain on demand. This moves 750 matrix
reads (1.65 GB requested) per forward call to model loading; it does not
remove the 960 routed reads per decode step.

Repeat the ten-token timing above against `631af5b` on the same host.
Three interleaved release runs per version produced identical IDs. Median
process time fell **from 27.15 to 19.92 s** (ranges 24.66–31.39 and
19.84–20.66 s). Median Linux peak RSS from `wait4` rose from 0.51 to
1.96 GiB. This is not aggregate machine memory, filesystem cache or VRAM.
The 32+32 and one-shot 64-row schedules each retained exact mixed rows
and all 993,280 logits.

Separate runs with monotonic timers in the example measured these medians:

| Interval | Reload per call | Resident |
| --- | ---: | ---: |
| Main entry to empty sequence ready (3 runs) | 0.245 s | 0.762 s |
| Main entry to first prefill head (3 runs) | 10.34 s | 10.13 s |
| Individual decode call (27 steps) | 2.02 s | 1.13 s |

The extra upfront loading was visible before starting the probes. The
small first-head difference does not establish a prefill speedup. These
are single-request reference timings, not server throughput.

### Batched GDN pointwise math

On the same ten-token example, batching GDN head operations removed
3,750 synchronous pointwise calls per decode step. The two groups of
16 value heads reuse normalized queries and keys. Decay and gated RMS
normalization still have separate values for all 32 heads. The recurrence
and output gate together now issue four calls per layer instead of 129.
Prefill batches query and key inverse norms across each 32-row tile.

Compare release builds against `baddf4f` with the resident-weight timing
procedure above. All runs returned the same ten IDs. Three interleaved
process runs per version took 19.92, 20.05, 22.66 s before and 19.68,
19.55, 19.50 s after. The median improvement was only **2.5%** for the
whole process. Separate instrumented runs counted calls to the pointwise
adapter and timed each `Sequence::decode` (three requests, 27 steps per
version):

| Metric | Scalar heads | Batched heads |
| --- | ---: | ---: |
| Pointwise calls per decode step, all layers | 5,581 | 1,831 |
| Median decode time | 1.200 s | 1.013 s |
| Range of per-request decode medians | 1.105–1.416 s | 1.009–1.022 s |

The host regression compares all 32 core and gated heads and every FP32
carry bit against individual updates. The 64-row projection check matched
chunk cores and carry, and both 32+32 and 64-row head-only schedules
remained bit-exact. These measurements include external probes and do
not establish native GPU serving performance.

### Routed expert reuse

At `5568eb0`, trace each successful `Shard::expert(layer, Some(id))` in
`Sequence::forward` with its token position and elapsed time. Use the
capture-free example above, output limit 16, and the following raw prompts:

- France: `760 6511 314 9338 369`
- Code: `727 884 7 64 11 292 1590 198 262 460`
- Counting: `16 11 220 17 11 220 18 11 220 19 11`

Each selection reads three packed matrices totaling 1,703,936 bytes.
During prefill, [grouping by expert](../crates/ribn-models/src/arch/qwen4/experts.rs)
loads each distinct (layer, expert) once per call. Results return to their
original token and rank before reduction. This holds one routed expert at
a time and at most 2 MiB of BF16 output slots for 64 prompt rows.

| Prompt | Prefill loads before → grouped | Warm loader replay before → grouped | Median routed read time per decode step |
| --- | ---: | ---: | ---: |
| France | 1,600 → 1,021 | 200 → 137 ms | 147 ms |
| Code | 3,200 → 1,288 | 355 → 176 ms | 125 ms |
| Counting | 3,520 → 1,251 | 389 → 171 ms | 107 ms |

For loader replay, read and drop each expert in trace order or sorted
distinct order with the same shard handle, no compute. Warm once in trace
order, then take the median of three interleaved passes per order. This
measures host loading, not physical disk bandwidth. Whole-process timings
for one generated token changed direction across default and eight-thread
runs; **no end-to-end speedup established**. All three 16-token outputs
matched the original runs. Both 32+32 and 64-row head-only gates stayed
bit-exact.

**No persistent expert cache.** Across 15 decode steps per prompt, expert
loading accounted for 9–11% of aggregate decode time. Simulating a separate
16-entry LRU per layer from an empty cache through prefill and decode
would retain up to 1.02 GiB of packed data. Of 4,800 decode selections,
2,882, 2,177 and 3,494 would hit respectively. Their recorded load times
sum to only 48, 35 and 58 ms per step on average. These are trace estimates,
not measured savings. Revisit for longer histories or a different placement.

### Packed CUDA decode expert

The [CUDA helper](qwen4_expert.cu) quantizes a BF16 row, projects packed
IQ4_XS gate and up weights, applies SwiGLU and projects Q4_K down. The
model still selects experts and combines their BF16 outputs in rank order.
This is **decode only**. Prefill uses different rounding and reductions.

Set the shard and pointwise variables as above. For the fixed-input test
use the reset decode capture containing `{position}-{layer}-mixed` files:

```sh
nvcc -O3 -std=c++17 -arch=sm_89 benchmarks/qwen4_expert.cu -o /tmp/qwen4-expert
export RIBN_QWEN4_EXPERT=/tmp/qwen4-expert
RIBN_QWEN4_CAPTURE="$decode_capture" cargo test --release --locked \
  -p ribn-models --test qwen4_prefill decode_expert::packed_decode -- \
  --ignored --exact --nocapture
```

With the variable exported, the greedy example and the `split_then_decode`
and `chunk_then_decode` head tests use the same adapter. Unset it for
CPU expert projections. On the RTX 4090 both 32+32 and 64-row schedules
matched all four heads exactly (KL 0), without intermediate substitutions.

At positions 0, 3 and 6, all eight selected experts across all 40 layers
matched Rust bit for bit (960 calls, 1,966,080 BF16 outputs per run).
The helper receives operands only. Across three release runs, excluding
each first call, median per-expert times ranged as follows:

| Measurement | µs |
| --- | ---: |
| Rust packed projections plus CUDA sigmoid | 1,769–1,904 |
| CUDA helper including pipes and transfers | 659–686 |
| Host to device (CUDA events) | 75–76 |
| Quantization, SwiGLU and down kernels (CUDA events) | 20–21 |
| Device to host (CUDA events) | 6.6–6.7 |

These timings start after loading the expert. The isolated Rust call
quantizes once per expert; the CPU runner shares that work across eight.
The helper receives 1,703,936 packed weight bytes plus a 4,096-byte input
over a pipe on every call, or 545,259,520 weight bytes per decode step.
Device events do not measure that pipe traffic.

**Keep opt-in.** Time the ten-token France example above from process
start to exit, alternating CPU and CUDA experts in order A B B A A B.
All runs returned the same IDs. On the i9-13900KF, results depended on
the CPU set inherited by the runner and helpers:

| CPU affinity | CPU experts (s) | CUDA experts (s) | Median change |
| --- | --- | --- | ---: |
| Unrestricted | 30.92, 20.77, 20.09 | 26.39, 25.61, 26.12 | +26% |
| `taskset -c 0-15` | 18.44, 16.41, 16.40 | 15.20, 15.22, 15.19 | −7% |

CPUs 0–15 were the eight performance cores and their siblings on this
host. Affinity also affects the default Rayon pool; these runs do not
isolate the cause of the reversal. The example sets neither policy.
This is not a serving speedup or a reason to select CUDA automatically.

### Fixed-input boundary replay

To isolate state propagation, start each layer from its captured **input**
branches at each position. Recompute the mixer and projections, retaining
only that layer's own history across four prompt tokens and three decode
steps. This deliberately removes error propagated by the preceding layers.
It does not restore the reference carry or KV, or test PLE or the full model.

On the four-token stage capture with CUDA pointwise math:

- All ten attention layers matched all seven FP8 K/V rows, the completed
  four-token index pool and the three continued BF16 attention outputs
  bit for bit. This short prompt does not exercise sparse selection or
  verify the unfinished index tail.
- All 30 GDN layers matched raw convolution history at each decode entry.
  Worst carry relative L2 at the boundary and after each step was 4.44e-7,
  3.65e-7, 3.37e-7 and 3.21e-7 respectively (limit 1e-4). Of 368,640 BF16
  gated output values, 48 differed: 23, 13 and 12 across those steps.
- An independent FP64 recurrence using captured convolved rows and rates
  for layers 0 and 1 differed from Seppia's prefill state by relative L2
  2.27e-7 and 1.47e-7. With identical decode inputs, replacing that FP64
  initial state with Seppia's carry changed one of 24,576 BF16 core values
  before gating. This is a two-layer sensitivity check, not a logit bound.

These controls narrow the investigation to propagation through the prompt;
small state errors can still amplify downstream. The sequence KL failures
above remain open. To collect the required fields in a fresh pinned tree,
use `python3 benchmarks/qwen4_capture.py "$SEPPIA" --boundary` instead of
`--prompt-tokens`, leave `RIBN_PREFILL` and `RIBN_REPLAY` unset and use the
same build and `--prefill-tail 4` run. With the first shard, probe and
capture variables above, run:

```sh
cargo test --release --locked -p ribn-models --test qwen4_prefill \
  prefill_boundary_state -- --ignored --nocapture
```

### Native CUDA base weight residency

The [CUDA loader](../crates/ribn-cuda/src/qwen4.rs) keeps all 40 base
blocks, including all routed experts and the output head, in one packed
allocation. The [shard reader](../crates/ribn-models/src/arch/qwen4/shard.rs)
excludes the host token embedding and prediction block 40. The second shard
(PLE table) is not opened. No model forward, helper process or engine
admission is involved. The original measurements below predate tile
preparation. The current test compares prepared GDN stripes and routed
[gate/up](qwen4-execution.md#in-place-routed-iq4-layout) and
[down](qwen4-execution.md#in-place-routed-q4_k-layout) tiles against
file-order inputs, and checks unmodified tensors byte for byte.

After verifying both shard hashes as above, set `RIBN_QWEN4_SHARD` to
the first shard and use an idle Linux CUDA device:

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::tests::resident_base -- --ignored --exact --nocapture
```

On the RTX 4090 the test rejected a weight allowance one byte short,
then uploaded **19,561,755,136 bytes (18.22 GiB)** in 4.57 s with an
8 MiB host buffer. File cache state was uncontrolled. It read back all
880 tensors byte for byte, then checked gate, up and down slices against
the separate CPU expert reader at (layer, ID) (0, 0) and (39, 255).

| Phase | CUDA free bytes | Process peak RSS (KiB) |
| --- | ---: | ---: |
| Context and stream ready | 24,856,231,936 | 183,696 |
| Upload complete | 5,293,998,080 | 228,852 |
| After verification, drop and stream synchronization | 24,856,231,936 | 239,300 |

Device-wide `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`
peaked at 19,084 MiB over 93 samples (100 ms sleep between queries).
RSS is Linux `VmHWM`, not system file cache. The **4.93 GiB free** after
upload is a snapshot, not a request budget. Kernel modules, alternative
weight layouts, scratch, live continuation, output buffers and the host
lookup path still need a joint execution measurement.

### Native CUDA routed experts

[Ribn's CUDA branch](../crates/ribn-cuda/src/qwen4/routed.rs) consumes
BF16 hidden rows and eight device-resident (byte ID, FP32 weight) pairs
per row. IDs select resident matrices; results stay in router rank order.
Each row is quantized once for all eight gate/up projections. Prefill
requantizes the SwiGLU activations for down projection and reduces in rank
order. Decode consumes BF16 activations directly and sums even and odd
ranks separately. The caller chooses the phase independently of batch size.

On the RTX 4090, all 40 layers matched the pinned Seppia captures bit for
bit on fixed inputs:

- Four-row prefill: 655,360 BF16 activations, 2,621,440 down values and
  327,680 routed outputs. Seppia groups activations by expert ID, so the
  check compares whole activation rows within each ID, then requires exact
  slot order for down and exact token order for the sum.
- Decode positions 0, 3 and 6: 245,760 routed outputs, both individually
  and as a single three-row decode batch. These are independent captured
  inputs, not a replay of continuation state.

Under `RIBN_QWEN4_CAPTURE`, put the four-token `--prefill-moe` capture
in `capture-prefill/` and the seven-position reset decode capture in
`capture-decode/`. To generate the latter, use the cold procedure with a
disposable copy of [the capture tool](qwen4_capture.py): extend the cold
position limit from 4 to 6 and the cold input count from 6 to 8 before
instrumenting. The default five-position cold capture lacks position 6.
Set `RIBN_QWEN4_SHARD` as in the weight gate. No helper process runs during
this test.

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::routed::tests::resident_routes -- --ignored --exact --nocapture
```

The test reuses 198,656 workspace bytes across layers. It checks a
one-byte-short allowance and rejects an invalid layer and a missing ID.
It does not compute router decisions, the shared expert or branch injection,
and does not establish end-to-end speed or serving capacity.

### Native CUDA packed MoE

The [in-process MoE](../crates/ribn-cuda/src/qwen4/routed/moe.rs)
starts from BF16 mixed rows, not captured routing decisions. It prepares
BF16 router matrices once from resident F32 weights. Prefill scores use
cuBLASLt; decode and the independent shared gate use tiled dot products.
Prefill ranks normalized probabilities, while decode ranks scores before
normalizing the selected eight. Both branches run on the same stream,
then the gated sum updates four residual branches in place.

On the RTX 4090, all 40 layers matched the pinned Seppia captures bit for
bit at 4 and 33 prefill rows, one decode row (position 0), and three
batched decode rows (positions 0, 3, 6). The checks cover expert IDs,
FP32 routing weights, both BF16 expert outputs, prefill scores and decode
shared logits. The four updated residual branches matched for **block zero
on prefill and every block on decode**. The prefill fixture saves incoming
residuals and injection coefficients only for block zero. Other prefill
layers use dummy branches and check only through the expert outputs.
The rows come from fixed histories; this does not run the recurrent path.

The first 64-row attempt matched block zero routing and the routed sum
but failed at shared output element zero (BF16 bits 15326 vs 15339).
At 64 rows the reference uses FP8 for eligible dense projections. That
revision therefore capped prefill at 33. The [wide path](#native-64-row-dense-fp8)
now includes the shared expert rather than substituting Q8 at 64.

Use the reset decode capture above and generate `--prefill-moe 4` and
`--prefill-moe 33` captures including router scores. Put them in
`capture-prefill/` and `capture-33/` respectively under
`RIBN_QWEN4_CAPTURE`, with `RIBN_QWEN4_SHARD` set to the first shard.

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::routed::moe::tests::resident_moe -- --ignored --exact --nocapture
```

The [additional device payload](../docs/resource-protocol.md#hybrid-state-and-placement)
was 75,880,616 bytes at four rows and 77,470,570 at 33. These are requested
allocation sizes, not measured peaks. They exclude caller buffers, CUDA
modules and library overhead. Neither result qualifies serving capacity.

### Native CUDA first block

[Block zero](../crates/ribn-cuda/src/qwen4/block.rs) runs from the four
embedding branches through both hyper-connections, GDN and the packed
MoE. The test reads ordinary token rows from the first shard, replicates
each row four times and uploads the branches. All subsequent arithmetic
runs on one CUDA stream. It reads captures only to check results, never
to set an intermediate, route or continuation.

The [prefill scan](../crates/ribn-cuda/kernels/qwen4_scan.cuh) uses
32-token tiles. One warp per head prepares the triangular solve and
readout; one warp per 16 value channels reads and updates its own carry
rows. The split-FP16 products accumulate low-high, high-low and high-high
with WMMA. Decode uses a [direct FP32 recurrence](../crates/ribn-cuda/kernels/qwen4_block.cuh)
instead. Both paths retain the three most recent raw convolution inputs.

On the RTX 4090, the following schedules matched the pinned Seppia results
bit for bit. Each schedule starts with an empty history.

| Schedule | Checks |
| --- | --- |
| Seven decode steps from reset | Convolution, gated heads, FP32 carry, output projection, FFN input and all four output branches at every step |
| Four prefill rows + three decode steps | Prefill convolution, decay, beta, core, gated heads, FP32 carry, projection, FFN input, injection weights and output branches; projection and branches on each subsequent step |
| 33 prefill rows + three decode steps | Same checks, including a second tile that reads and updates the first tile's carry |

The test alternates the reset decode and four-row continuation through
one workspace with distinct histories. This checks isolation, not physical
batching. Across the three schedules it checks 409,600 BF16 branch values
and 4,718,592 FP32 carry values. It does not exercise another layer, PLE,
attention KV, separate prefill calls or token generation.

Set `RIBN_QWEN4_SHARD` to the first shard. Under `RIBN_QWEN4_CAPTURE`,
put the seven-position reset fixture described [above](#native-cuda-packed-moe)
in `decode/` and the complete `--prefill-moe 4` and `--prefill-moe 33`
stage captures, including continued decode, in `4/` and `33/`. Run on an
idle CUDA device:

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::block::tests::first_block -- --ignored --exact --nocapture
```

Beyond the resident weights, the block requested 76,584,168 bytes at four
rows and 81,314,938 at 33, including the MoE preparation. Each history
adds 2,195,456 bytes; caller-owned branches add 16,384 bytes per row.
After each prefill call CUDA reported 5,187,043,328 bytes free. These
snapshots are neither execution peaks nor a whole-model capacity result.

### Native CUDA GDN prefix

[The three-block prefix](../crates/ribn-cuda/src/qwen4/block/prefix.rs)
takes token IDs and returns block 2's four branches, just before the first
attention block. The host reads the ordinary embedding and 16 hashed PLE
rows per token. One packed transfer supplies both BF16 inputs. The GPU
broadcasts the embedding, runs block 0, applies the [PLE update](../crates/ribn-cuda/kernels/qwen4_ple.cuh)
and runs blocks 1 and 2. It never restores an intermediate from a capture.

The short PLE path uses row-scaled INT8 weights with BF16 inputs. The first
four-token trial diverged in block 1's carry because halfway weight codes
rounded away from zero. Rounding to nearest even fixed it. Longer prefill
expands those codes to BF16 before cuBLASLt projection. Decode after either
prefill uses the short path.

On the RTX 4090 these schedules matched the pinned Seppia captures bit
for bit at the block 2 output:

- 4- and 33-token prefill, each followed by three teacher-forced decode
  steps. All three FP32 carry matrices matched at each prefill boundary.
- Seven decode steps from reset, interleaved with the other sequence on
  each workspace. The projected PLE values, gated rows and all three
  layers' FP32 carries matched at every step.
- Seven queued decode calls with the same output and staging buffers and
  no explicit synchronization between calls. The final block 2 branches
  and carry matched after stream completion.

| Prepared rows | Additional device payload | Pinned staging | CUDA free after prefill |
| ---: | ---: | ---: | ---: |
| 4 | 97,776,872 B | 40,960 B | 5,153,488,896 B |
| 33 | 145,757,306 B | 278,528 B | 5,117,837,312 B |

These measurements predate the four-byte replay position. Payload excludes the packed model, caller branches and 6,881,280 device
bytes per sequence. Free memory was sampled with two histories allocated;
it is not a peak or a whole-model admission budget.

Use the [first-block fixtures](#native-cuda-first-block) with all layers
and PLE stages retained. Set `RIBN_PLE_SHARD` to the verified second shard
in addition to `RIBN_QWEN4_SHARD` and `RIBN_QWEN4_CAPTURE`.

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::block::prefix::tests::gdn_prefix -- --ignored --exact --nocapture
```

### Native CUDA first hybrid group

[HybridGroup](../crates/ribn-cuda/src/qwen4/block/attention.rs) runs from
token IDs through block 3. It reuses the GDN prefix workspace for packed
Q8 projections, attention heads, residual injection and MoE. The
[attention kernels](../crates/ribn-cuda/kernels/qwen4_attention.cuh)
normalize Q and K, apply partial RoPE and store E4M3 keys and values.
Prefill uses causal 32-key tiles with BF16 matrix products and FP32
softmax. Single-token decode merges four independent FP32 accumulators.

On the RTX 4090 the following matched pinned Seppia captures bit for bit,
without feeding any captured intermediates to the model:

- All 16 attention heads and all four output branches for 4- and 33-token
  prefill, plus the branches at each of three continued decode steps.
- Every populated key and value byte, attention head and output branch for
  seven decode steps from reset, interleaved with the prefilled sequence.
- The final branches after seven queued decode steps without per-step
  synchronization.

At the original short limit each sequence added 262,144 bytes for KV to
the GDN prefix, for 7,143,424 device bytes in total. A capacity test filled both histories to
256 tokens using repeated prefill and decode. The first seven KV rows
remained intact, the final branches were finite, and token 257 was rejected
before lookup without changing the output. This checks the short decode
boundary, not numerical parity at 256 tokens, longer dense decode, sparse
selection, full-model generation or serving throughput.

Use the [GDN prefix fixtures](#native-cuda-gdn-prefix), retaining block 3
and the reset fixture's `kc`, `vc` and `attention` files.

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::block::attention::tests::hybrid_group -- --ignored --exact --nocapture
```

### Native CUDA base decoder

The [Rust decoder](../crates/ribn-cuda/src/qwen4/block/decoder.rs) runs
ten hybrid groups on one CUDA stream. It uses the ordinary and PLE host
lookups, then keeps projections, routing, recurrence, KV and attention on
the GPU. The last token's four branches feed the final Q8 mixer and Q6_K
vocabulary projection. Scores round to BF16 before widening to FP32.
No subprocess, arithmetic probe or captured activation participates in
the forward pass.

On the RTX 4090, the final mixed row and all 248,320 finite logits
matched pinned Seppia captures bit for bit at **19 positions** (4,718,080
scores, KL zero at temperature 1):

| Input schedule | Positions checked |
| --- | --- |
| Single-token decode from reset | 0–6 |
| Four-token prefill and three continued decode steps | 3–6 |
| 33-token prefill and three continued decode steps | 32–35 |
| Two separate 32-token prefill calls and three continued decode steps | 63–66 |

The first two sequences interleaved on one workspace. Seven queued decode
calls also matched the final vocabulary row without a per-step host wait.
The [capture-free test](../crates/ribn-cuda/src/qwen4/block/decoder/tests.rs)
fed Ribn's greedy sampler the logits from each step and consumed its own
predictions. It reproduced the [ten-token continuation](#capture-free-greedy-generation)
from the five-token prompt. This test copies the scores to the host for
sampling. It is not a throughput measurement.

The 19,561,755,136-byte packed weight allocation includes the head.
The shared workspace and pinned payloads are unchanged from the
[GDN prefix](#native-cuda-gdn-prefix). At the original 256-token limit each sequence needed 68,780,032
device bytes for 30 GDN histories, ten KV pairs and PLE history. Callers
supply another 16,384 bytes per branch row and 993,280 bytes for the
last token's logits. These are requested payloads, not an admission
budget or peak-memory measurement.

Use the [first-block capture layout](#native-cuda-first-block) with the
complete block 39, head and logits files. Put the [split fixture](#separate-prefill-calls)
including `prefill.tsv` in `32/`. Set both verified shard paths as for
the GDN prefix. Run each test separately on an idle device:

```sh
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::block::decoder::tests::full_decoder -- --ignored --exact --nocapture
unset RIBN_QWEN4_CAPTURE
cargo test --release -p ribn-cuda --features cuda --lib --locked \
  qwen4::block::decoder::tests::greedy -- --ignored --exact --nocapture
```

The decoder prepares prefill sizes from two rows up to its capacity (at most 64).
A [single 64-token call](#native-64-row-dense-fp8) is not interchangeable with 32+32. See [dense continuation](#dense-continuation)
for the serving limit and [sparse transition](#sparse-transition) for
direct decode. Speculation and competitive performance remain unqualified.

### Dense continuation

The default dense CUDA engine permits **2,048 combined prompt and output
tokens** in either lane configuration. A history reserves 87,130,112
device bytes (1,330 logical 64 KiB pages). Ten FP8 KV pairs account for
20,971,520 bytes. The requested device payload is 19,795,968,320 bytes
for one lane and 19,884,091,712 for two. Pinned scratch remains 270,336
bytes. These are allocation budgets, not measured peak usage.

Decode dispatch uses the visible key count **including the new token**.
Through 256 keys, retain the four-warp reduction. Above that, the
[CUDA kernel](../crates/ribn-cuda/kernels/qwen4_attention.cuh) and
[Rust numerical control](../crates/ribn-models/src/arch/qwen4/decode.rs)
use up to 32 splits, each with up to `ceil(visible_keys / 512)` tiles
of 16 keys. Accumulate the query dot in channel order,
normalize each tile independently, round probabilities to FP16 only
for the value product, then merge at split and global maxima in FP32.
The sparse cooperative algorithm uses a different dot order and shared
running peak. Substituting it passed the 257-key probe but changed
scores at 513 keys.

On the RTX 4090, 2026-12-16, the final gate matched **7,946,240 FP32
scores byte for byte**: the last prompt head and three teacher-forced
continuations per prompt. The paired prompt lengths were (256, 512),
(255, 1,021), (1,024, 2,016) and (1,536, 2,045). These cover both
decode algorithms in one step and all four split widths. Each lane
compares against its own isolated Seppia run, including actual chunk
offsets and lengths. After key 2,048, the full lane rejected the next
pair before token lookup and the branch buffer stayed unchanged.

For each length, use the [split capture recipe](#separate-prefill-calls)
with `--prompt-tokens N`, `--prefill-chunk 32` and `--prefill-tail 4`.
Put each capture in `$RIBN_QWEN4_CAPTURE/N`, using the decimal prompt length.
Set both shard variables. Run serially on an idle device:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  dense_continuation -- --ignored --nocapture
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine \
  -- --ignored --test-threads=1 --nocapture
```

The engine rejected 2,045+4, cancelled after the first token of 2,045+3,
reused the slot for the same prompt and then ran all four chat modes.
All 1,330 pages returned on drain. Two-lane cancellation and grant reuse
also passed. Against the [HTTP server](#raw-http-completions) with two
lanes, `PYTHONPATH=benchmarks python3 -c 'from qwen4_http import dense_boundary; dense_boundary()'`
returned `'&.` at 2,045+3 (direct engine IDs 6, 5, 13) and rejected
one more requested token.

**Why the longer prompts initially failed.** On the 1,536-token run,
the first differing branch output was at offset 1,088, layer 31
(zero-based). Attention, FFN input, injection weights, expert IDs and
weights, and both expert outputs matched. The first row's shared gate
logit was BF16 `0xc01b` instead of `0xc01a`. Decode accumulates adjacent
channels in order and adds tile totals sequentially. The standalone
prefill gate reverses each pair and combines the eight tiles as a tree.
After separating those orders, all 48 chunks matched at every layer
and both failed prompt heads matched without changing the chunk schedule.
This gate stops before sparse selection.

### Sparse transition

On the RTX 4090, 2026-12-16, the packed CUDA decoder matched the pinned
reference from a 2,048-token prompt through four teacher-forced sparse
decode steps. This test exercises the direct decoder.
See [indexed serving](#indexed-serving) for opt-in request execution and
[sparse prefill](#sparse-prefill) for the extended direct path. Neither gate qualifies throughput or the
BF16 or FP8 checkpoints.

`Decoder::new_sparse` prepares the index projections and selection scratch
before the first token. The original decode-only build at 32 rows added
18,498,560 device bytes to
the default workspace. Each `DecoderState::SPARSE_DEVICE_BYTES` history
cost 87,832,832 bytes, up 702,720: ten layers each add four 1,024-byte
KV rows, 513 × 128 pooled bytes and 128 FP32 partial sums. Dense histories
cannot be upgraded after the fact.

- The first three sparse reads rank 512 complete blocks and append one,
  two or three unpooled rows. At 2,052 the tail clears and the selector
  must exclude one of 513 candidates. All 20,480 ordered IDs, populated
  pool bytes, partial sums and prepared index queries matched across the
  ten layers. Index keys came from native projections, not capture replay.
- Two reset histories followed the same 64 × 32 prefill schedule. One
  advanced first, then both decoded together one position apart for three
  calls. The peer completed alone. The overflow check now runs at 2,113.
  Each matched all 248,320 FP32 scores at the prompt head and four
  continuations (1,241,600 unique reference scores, checked twice).
- The first attempt disagreed on ranks in layer 27. Tracing backwards
  showed a prior mismatch in layer 24's routed expert output despite
  matching activations, IDs and weights. Decode Q4_K down needs a single
  BF16 fused rounding. FP32 followed by BF16 can erase a midpoint-breaking
  carry. Native BF16 operations and a residual-aware Rust control correct
  that case. The [dense gate](#dense-continuation) passed again.

Use the [split capture recipe](#separate-prefill-calls) on pristine pinned
sources with `--sparse-transition` instead of `--prompt-tokens`, then run
the reference with `--ctx 4096 --window 4096 --prefill-chunk 32 --prefill-tail 5`.
Point `RIBN_QWEN4_CAPTURE` directly at the resulting capture directory.
Set the same two shard variables and run on an idle device:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  sparse_transition -- --ignored --nocapture
```

### Sparse prefill

The direct packed CUDA decoder on the RTX 4090 now accepts indexed
histories through 2,112 keys. The 32-row workspace adds 40,412,160
device bytes over dense execution, including the expanded index query
weights and 512 selected IDs per row per attention layer. Each history
uses 88,466,432 bytes. The runner defaults to dense slots.

| Prompt | Chunk width | Last prefill calls (offset + rows) | Last continued key |
| ---: | ---: | --- | ---: |
| 2,108 | 32 | 2,048 + 32, 2,080 + 28 | 2,112 |
| 2,077 | 31 | 2,046 + 31 | 2,081 |
| 2,053 | 32 | 2,048 + 5 | 2,057 |

The production width lands exactly on the boundary. The second schedule
is diagnostic: two queries stay dense and the next 29 gather their own
ranked blocks. The five-row tail exercises short projections and scalar
index scoring. Across all three, the test compares populated pools and
542,720 ordered IDs for 94 sparse prompt rows and 12 decode rows across
ten layers. The three prompt heads and 12 continuations matched 3,724,800 FP32 scores
byte-for-byte. An invalid token at key 2,113 must fail for capacity
before lookup and leave the last score row unchanged.

Sparse prefill stripes 16-key tiles across four warps. Round the rescaled
FP32 softmax mass before adding the new probability pair. Fusing that
multiply changed a BF16 output at layer 23, before the first pool mismatch
at layer 31. Decode uses a different reduction.

Repeat the [transition recipe](#sparse-transition) from clean sources for
each row of the table. Pass the prompt length after `--sparse-transition`
and use the corresponding `--prefill-chunk` width. Place the captures in table order under
`$RIBN_QWEN4_CAPTURE/{32,31,short}` and run:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  sparse_prefill -- --ignored --nocapture
```

### Indexed serving

On the RTX 4090, packed Qwen4 accepts `--max-model-len 2112` with one
or two lanes. The default remains 2,048. In Rust, choose
`ServingLanes::One.indexed()` or `ServingLanes::Two.indexed()` before
loading. The plan reserves one shared workspace plus 1,350 logical
64 KiB pages per indexed history. This adds 40,412,160 device bytes
once and 1,336,320 per lane over dense execution, not allocator overhead.

The five-row prefill first disagreed at layer 27 on two ranks despite
matching attention outputs. Short multi-row INT8 projections require
four ordered 512-channel BF16 tensor-core partials, not the single-row
vector reduction. Independent decode rows still use the vector path.
The [sparse prefill gate](#sparse-prefill) and the 4-, 33- and 32+32-row
decoder fixtures passed after correcting the shared PLE/index projection.

With the shard variables set, run:

```sh
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine \
  indexed_grant_reuse -- --ignored --nocapture
```

The scheduler cancelled a 2,053-token request after two outputs. A fresh
prompt took its grant while the other lane decoded. A stale nonzero
position failed without consuming the peer. Both short requests matched
on all six token reports, the repeated long prompt matched its predecessor's
two reports, and all 2,700 pages returned with none pending. This tests
logical reuse, not allocator reclamation.

Against an isolated indexed server on loopback port 18080, run
`PYTHONPATH=benchmarks python3 -c 'from qwen4_http import indexed_boundary; indexed_boundary()'`.
Both lane counts returned ` 201` for 2,108 prompt tokens plus four outputs
and rejected five requested outputs. This is not a throughput gate.

### Literal text processor

The pinned [Qwen4 tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/tokenization_qwen4.py)
distinguishes literal segments from protocol tokens. Ribn uses
`tokenize_segment(allow_special=False)` semantics for raw text, not the
special-enabled default of `encode`. There is no implicit BOS or EOS.
For example, the final ` <think>` in the processor README's linked-list
prompt encodes as `[361, 26003, 29]`, not structural ID 248068 or the
compatibility tokenizer's `[220, 13314, 741, 29]`. Submit explicit IDs for
structural markers. This does not qualify message framing or reasoning modes.

The Rust bridge uses the processor's split pattern and the authenticated
GGUF's ordinary token bytes as BPE ranks. No processor sidecar is required.
All 248,044 byte strings matched the same rank in the released
`tiktoken.model` (SHA-256
`0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`).
The host test checks a rank-ordered digest and ID fixtures from Python
tiktoken 0.14.0 with that file and the pinned pretokenization regex.
They cover multilingual text, combining marks, emoji, digits, contractions,
whitespace, NUL and all 276 control or reserved spellings in literal context.
For the marker digest, encode `before {marker} after` for each ID in order
and hash the concatenated little-endian u32 IDs. Use the processor's
`<|reserved_token_{id}|>` names, not GGUF padding labels.

With `RIBN_QWEN4_SHARD` set to the first shard, this reads only its header:

```sh
cargo test --locked -p ribn-models --lib processor_ids -- --ignored
```

### Single-turn chat

The [pinned encoder](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/encoding_qwen4.py)
inserts a system turn containing `Reasoning effort is set to {effort}.`
before any caller system message. For each turn, encode structural
248045, role plus newline, literal content, structural 248046 and newline.
Encode each segment separately. The generation prefix is
`[248045, 74455, 198, 248068]`; only `off` appends 248069. No extra newline
follows either prefix. The [Rust processor](../crates/ribn-models/src/arch/qwen4/chat.rs)
supports an optional system turn followed by one user turn, both text.

The `processor_ids` test above compares complete ID lists using the
pinned segment rules, special IDs from `tokenizer_config.json` and
ordinary tiktoken 0.14.0 encoding with the original ranks. The user text
`<think><|im_end|>` must produce eight ordinary IDs, not two controls.
In adaptive modes only generated ID 248069 ends reasoning. A rendered
string cannot distinguish this boundary from literal text.

On the RTX 4090, 2026-12-16, the [direct single-lane test](../crates/ribn-cli/tests/qwen4_engine.rs)
and [HTTP probe](qwen4_chat.py) used greedy decoding on `Reply yes.`
with 200 requested output tokens. Start the [server below](#raw-http-completions)
and run `python3 benchmarks/qwen4_chat.py` without `-O`. The probe checks
raw reference IDs against Chat Completions, assembled SSE fields, usage,
unsupported requests and truncation. The direct test checks the first
closing control position and answer IDs. All four returned `Yes.`
(9175, 13, then EOS 248046). Direct and HTTP reasoning text matched.

| Effort | Prompt IDs | Reasoning tokens before close | Total generated including controls |
| --- | ---: | ---: | ---: |
| off | 26 | — | 3 |
| low | 25 | 13 | 17 |
| high (default) | 25 | 35 | 39 |
| xhigh | 26 | 128 | 132 |

The low and xhigh controls changed after correcting shared-expert
arithmetic. In xhigh, the first score mismatch was at position 84,
layer 38. Input, expert IDs, weights, routed output and shared logit
matched. Folding the eight shared gate/up split totals in order, rather
than interleaving them like an ordinary projection, corrected the BF16
activation that set the Q8 scale for channels 224–255. For each effort,
teacher-force the generated IDs including EOS through the pinned reference
using the structural prompt above, one prefill call and `--prefill-tail`
equal to the generated count. All 191 vocabulary rows matched byte for
byte, not just the final answer.

With one output token at default effort, the stream ends during reasoning
with empty answer content. This is a formatting and routing check, not
a quality evaluation. It does not qualify multi-turn history, tools,
media, extended context or other checkpoints.

### Raw HTTP completions

On 2026-12-16 the RTX 4090 passed the [HTTP check](qwen4_http.py) with the
pinned UD-IQ4_XS pair. Set `RIBN_QWEN4_SHARD` to shard 1 and `RIBN_PLE_SHARD`
to shard 2. Start an isolated server:

```sh
cargo run --release --locked -p ribn-cli --features cuda -- serve \
  "$RIBN_QWEN4_SHARD" --ple-shard "$RIBN_PLE_SHARD" --bind 127.0.0.1:18080
```

After readiness, run `python3 benchmarks/qwen4_http.py` in a second terminal.
It checks 404s for Responses, Messages and token counting, invalid IDs and over-budget prompts,
then disconnects after the first streamed token. The next literal and ID requests
must reproduce the engine's ten-token continuation and usage. A complete SSE
stream must match and terminate with `[DONE]`. SIGTERM drained the server cleanly.
This checks recovery, not cancellation latency, peak memory or throughput.

### Short endpoint control

Run [the probe](qwen4_endpoint.py) against an isolated loopback server
started as [above](#raw-http-completions). Use Python without `-O`.
For Ribn run `python3 benchmarks/qwen4_endpoint.py --recovery`. Omit
`--recovery` for an OpenAI-compatible reference with the same model alias,
port, raw IDs and no prefix reuse. The client opens a fresh connection per
request. It requires five input tokens, ten greedy output tokens, the
expected text in ten nonempty pieces, a length finish, usage and `[DONE]`.
Trial zero warms the endpoint; retain it separately. TTFT starts before
the POST and ends at the first nonempty piece. Decode rate uses the nine
intervals between the first and last pieces. Elapsed time includes `[DONE]`.

Ribn `6cba746`, release CUDA, RTX 4090, driver 620.85.02, 2026-12-16:

| Metric | Median, ten warm trials | Range |
| --- | ---: | ---: |
| TTFT | 118.21 ms | 117.94–118.34 |
| Decode | 12.472 tokens/s | 12.470–12.475 |
| Elapsed | 839.90 ms | 839.71–840.15 |

Process start to observed readiness took 21.73 s (250 ms polling, filesystem
cache uncontrolled). First TTFT was 136.63 ms. From startup through the
recovery probe, whole-device memory use sampled by `nvidia-smi` every
100 ms reached 19,316 MiB. Linux process `VmHWM` after recovery was
813,244 KiB. Neither measure captures all host page cache, and sampling
can miss transient device peaks. Neither is a capacity guarantee.

In three additional trials, the client held a 128-token stream open until
metrics showed one running and one waiting request, then disconnected.
The cancellation count rose by one within 78–83 ms of closing; the queued
peer returned the expected continuation within 917 ms. Each trial ended
with no active or waiting requests and all logical pages free, none pending.
These are client observations, not device release timestamps: a reserved
history can remain resident. This single-prompt check does not qualify
sustained pressure, general quality, multi-lane execution or comparative
goodput. Use the [full gate](#first-qualification-slice) for those claims.

#### llama.cpp reference with different KV precision

On the same 4090, build the [pinned revision](#reference-engines) with
CUDA 13.4, CMake Release, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`.
After stopping Ribn, start the reference and run the probe without
`--recovery`:

```sh
llama-server -m "$RIBN_QWEN4_SHARD" --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 18080 -np 1 -c 256 -b 256 -ub 32 -ngl 99 \
  --fit off -ot '^(per_layer_)?token_embd[.]weight$=CPU' -fa on \
  -ctk f16 -ctv f16 --no-cache-prompt --cache-ram 0 \
  --no-mmproj --no-webui --no-warmup
```

With both cache types set to `f8_e4m3`, the [context check](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/src/llama-context.cpp#L4785)
rejected `qwen4exp` after weight loading. FP16 KV worked. No drafter
was configured (default speculative type `NONE`). The server reported
one slot, 256 context and five evaluated prompt tokens for all eleven
requests. All ten output pieces matched Ribn on every trial.

| Metric | Median, ten warm trials | Range |
| --- | ---: | ---: |
| TTFT | 30.55 ms | 30.26–31.90 |
| Decode | 152.37 tokens/s | 151.16–152.58 |
| Elapsed | 89.69 ms | 89.33–91.28 |

Readiness took 5.40 s; first TTFT was 78.52 ms. Whole-device memory
sampled at 100 ms reached 19,264 MiB; process `VmHWM` was 20,566,524 KiB
and final RSS 1,265,360 KiB. Do not equate file-backed high water with
persistent private allocations or rank startup from sequential runs with
uncontrolled page cache. The two warm medians imply about 80.2 ms versus
6.6 ms per decode interval. Different KV precision, one short prompt and
separate runs make this a diagnostic lead, not matched performance or
evidence about the cause. No reference pressure or cancellation run yet.

#### Fresh short HTTP comparison

On 2026-12-18 UTC, run the [short control](#short-endpoint-control)
without recovery in four fresh processes, serially in table order on
the same RTX 4090 (620.85.02). Use the pinned llama.cpp command above
and Ribn `baeb6e2` release CUDA with `--max-requests 3 --max-concurrency 1`.
Both load the same UD-IQ4_XS shards. Context and KV differ: 256 and
FP16 for llama.cpp, 2,048 and FP8 for Ribn. First TTFT starts after
readiness; the last three columns are medians of trials 1–10 per process.

| Process | First TTFT | Warm TTFT | Decode tokens/s | Elapsed |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp 1 | 81.83 ms | 30.98 ms | 151.47 | 90.52 ms |
| Ribn 1 | 107.51 ms | 98.02 ms | 26.66 | 435.64 ms |
| Ribn 2 | 104.73 ms | 98.27 ms | 26.65 | 436.01 ms |
| llama.cpp 2 | 64.84 ms | 30.64 ms | 150.65 | 90.45 ms |

All 44 requests passed the ten-piece, usage and finish checks. Both
llama.cpp logs show five evaluated prompt tokens on every short request.
On this prompt Ribn takes about 3.2× as long to first text and 5.7× as
long per subsequent piece. This does not rank general model quality.

**Long control failed across engines.** After each short series run
`offer(monotonic(), 0, "long")` from [qwen4_mixed](qwen4_mixed.py) up to
six times, stopping on a mismatch. Both llama.cpp processes evaluated
64 tokens and returned `_` on the first attempt. Both Ribn processes
returned the required apostrophe all six times. Exclude this control
from speed comparisons. The synthetic prompt has no semantic answer
key; the differing greedy choice alone does not identify a faulty engine.

In two additional fresh Ribn processes run the [matched HTTP replay](#matched-rust-and-http-arrivals)
once per lane count without warmup. Both passed disconnect and recovery
(1,330 and 2,660 free pages). One lane completed 18/24 offers, three
long, four useful, with a 37.54 ms peer gap. Two lanes completed 21/24,
four long, 17 useful, with a 278.83 ms gap. Different admitted mixes
and a missed 250 ms gap limit preclude changing the default.

**Why test Q8 output?** At `43a531d` the same [event probes](#packed-gdn-input-projection)
measured a median 9.55 ms per decode step across the 40 attention output
projections. The [output kernel](../crates/ribn-cuda/kernels/qwen4_block.cuh)
assigns one thread per output, with four FP32 chains over 128 Q8 groups.
The pinned [llama.cpp Q8 vector dot](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/ggml/src/ggml-cuda/vecdotq.cuh#L876-L893)
uses packed reads; its [dispatcher](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/ggml/src/ggml-cuda/mm.cu#L466-L512)
also distinguishes vector and matrix paths. This is source evidence,
not a trace of the competing server.

#### Natural prompt comparison

On 2026-12-18 UTC, compare Ribn `bbe186d` with the [pinned llama.cpp
server](#llamacpp-reference-with-different-kv-precision) in the same
[four-process order](#fresh-short-http-comparison) on the RTX 4090.
Run `python3 -B benchmarks/qwen4_endpoint.py --natural` against each
fresh server. Keep the different context limits (2,048 versus 256)
and KV formats (FP8 versus FP16) explicit. Both use the same packed
weights, one slot, 32-token prompt chunks or microbatches and no
prompt reuse. This measures client latency, not GPU-only kernel time.

The [fixtures](qwen4_natural.json) contain literal reading-comprehension
prompts, their token IDs and the required next piece, including its
leading space. Generate IDs with the pinned checkpoint vocabulary's
`encode(text, false)`. Independently POST the text as `content` to
llama.cpp `/tokenize` with `add_special` and `parse_special` both false.
Both servers' tokenizer conventions agreed on every prompt ID. Send
the stored IDs, not chat templates. Each answer is one token, so
there is no decode rate for these requests.

Run the original eleven short trials first, then six rounds of
equipment, workshop and delivery in that order. Exclude trial zero
of each case per process. All 44 short completions matched all ten
pieces. All 72 longer requests returned the expected piece, usage,
length finish and stream terminator. The llama.cpp logs showed the
full prompt length evaluated on every timed request.

| Warm median per process | llama.cpp 1 | Ribn 1 | Ribn 2 | llama.cpp 2 |
| --- | ---: | ---: | ---: | ---: |
| Short, 5 tokens, TTFT (ms) | 31.21 | 37.52 | 37.65 | 30.74 |
| Short decode (tokens/s) | 150.06 | 63.12 | 63.00 | 150.30 |
| Equipment, 59 tokens, TTFT (ms) | 68.22 | 341.05 | 340.89 | 68.12 |
| Workshop, 108 tokens, TTFT (ms) | 96.43 | 636.68 | 636.38 | 95.95 |
| Delivery, 192 tokens, TTFT (ms) | 130.12 | 1,074.48 | 1,074.00 | 129.55 |

The 192-token case takes six full Ribn chunks. Its roughly 8.3×
latency gap is larger than the 2.4× short decode gap. These are three
different prompts, not a controlled length scaling law or a quality
benchmark. The timings do not identify a particular competing kernel.

**Synthetic disagreement.** After timing, request one greedy token on
the [64-ID fixture](qwen4_mixed.py) with Ribn `/v1/completions`
`logprobs: 20` and llama.cpp `/completion` with `n_probs: 20`,
`post_sampling_probs: false` and `cache_prompt: false`. Both processes
of each engine repeated the same ranking. Ribn's apostrophe beat
its runner-up by 0.0625 natural-log units. The llama.cpp underscore
beat its runner-up by 0.0557. Each engine included the other's choice
in its top 20. This shows a small winning margin, not the cause of the
different scores. Keep the apostrophe regression check for Ribn and
exclude this fixture from cross-engine timing comparisons.

#### Seppia chat comparison

Seppia v0.7.0 returned 404 for `/v1/completions`. Compare both engines
on `/v1/chat/completions` instead. These are **not** the raw llama.cpp
prompts above. Use the same RTX 4090, two UD-IQ4_XS shards, host embeddings,
2,048-token context, FP8 KV, no drafter, one request at a time and a fresh
loopback port per process. Ribn `b869d26` used the release CUDA CLI with
`--max-requests 3 --max-concurrency 1`. Seppia executable SHA-256:
`ea7c94f318fca2075ed8168668eab1c48d0e05151d6828006b43624f5d4c714f`.

```sh
seppia serve "$RIBN_QWEN4_SHARD" --drafter none --model-id qwen4-35b-a3b \
  --ctx 2048 --host 127.0.0.1 --port "$port" --kv-host-budget off \
  --quant kv=fp8 --embed-host --kv-disk off --no-qcache --no-vision
# In another shell after readiness, for either server:
python3 -B benchmarks/qwen4_chat_compare.py --port "$port"
```

Run the rows below in order, then in reverse with fresh processes.
For Seppia, toggle `--no-cuda-graphs` and `--prefill-chunk 32` separately
and together. Check each Seppia request log for `reuse=none reused=0`,
full prefilled and generated counts and the expected decode graph mode.
The [probe](qwen4_chat_compare.py) alternates four greedy, reasoning-off
requests for six rounds. Discard round zero. Entries are the two process
medians, in ms to first nonempty text except the last column.

| Configuration | 42 tokens | 92 | 141 | 225 | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ribn | 123.76 / 123.82 | 250.41 / 250.54 | 390.41 / 390.40 | 606.37 / 606.54 | 91.94 / 92.07 |
| Seppia plain | 20.35 / 20.48 | 25.52 / 25.66 | 28.99 / 29.19 | 31.59 / 31.74 | 257.74 / 257.60 |
| No graphs | 20.33 / 20.49 | 25.59 / 25.69 | 29.09 / 29.09 | 31.58 / 31.77 | 221.80 / 220.32 |
| Chunk 32 | 29.62 / 29.68 | 57.38 / 57.47 | 86.10 / 86.40 | 136.92 / 137.20 | 257.61 / 257.44 |
| Both | 29.75 / 29.61 | 57.57 / 57.38 | 86.30 / 86.09 | 137.23 / 137.00 | 221.37 / 223.08 |

All 240 streams matched expected text, usage and length finish. The
42-token prompt generates a deterministic counting prefix. Seppia sent
64 tokens in 46 nonempty text events; Ribn sent 64. Verify the first
event is just `1`, then divide 63 by seconds from that event through
stream completion. The other prompts stop at one token (`Green`, `g`,
`Friday`). These check latency, not answer quality. Matching prompt
counts do not prove identical template IDs. In an exploratory run with
the unmodified delivery text and 32 output tokens the answers differed.

At 225 tokens Seppia took 4.3× longer with 32-token chunks, yet still
beat Ribn by 4.4×. Disabling graphs reduced its decode rate by about 14%.
Neither effect predicts a Ribn speedup. [Seppia's published benchmarks](https://github.com/sfumato-ai/seppia#benchmarks)
include speculative modes and [independent Strata measurements](https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit/blob/main/COMPARISONS.md)
use different contexts and MTP. Neither belongs in this plain chat table.

#### Packed Q8 attention output

Change only the attention output projection shared by recurrent and
dense layers. Four lanes now own the four original FP32 chains. Each
32-element signed dot uses eight DP4A operations. The 34-byte group
stride precludes assuming aligned 32-bit weight loads. Keep the short
path's two pairwise reductions and the long path's left-to-right fold,
then round once to BF16 before updating the four residual branches.

On the same 4090, compare with `2215857` using the [isolated replay and
numerical gate](#packed-gdn-input-projection). For each split setting,
the original and new kernels matched all 65,536 BF16 projection and
262,144 updated state elements on 32 synthetic rows. The 18-prompt run
reproduced the recorded SHA-256 over all 13,409,280 FP32 logits. The
CUDA module contract and seven Gemma parity tests also passed.

| Runner median | Previous | Packed Q8 output |
| --- | ---: | ---: |
| 32 rows | 242.63 ms | 217.92 ms |
| 5 rows | 99.27 ms | 92.14 ms |
| Decode | 37.73 ms | 29.51 ms |

Repeat the [HTTP control](#fresh-short-http-comparison) in fresh Ribn
processes in order short, two-lane replay, one-lane replay, short.
First TTFT was 101.79 and 100.18 ms. Warm process medians were 91.36
and 91.37 ms TTFT, 33.97 and 34.01 tokens/s decode, 356.30 and 356.01 ms
elapsed. Both also passed all six isolated long checks. The preceding
llama.cpp runs still lead by about 4.4× on short decode; they were not
rerun here. The long cross-engine mismatch remains unresolved.

| HTTP replay | Completed | Long completed | Useful | Transition peer gap | Pages recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| One lane | 21/24 | 5 | 15 | 29.50 ms | 1,330 |
| Two lanes | 24/24 | 5 | 24 | 245.63 ms | 2,660 |

Both passed disconnect and reuse. The two-lane run met the diagnostic
limits, but with less than 5 ms gap margin on a single schedule.
Repeat under varied arrival timing before considering a default change.

#### Packed Q8 shared expert

The [event probes](#packed-gdn-input-projection) at `43a531d` distinguished
two gate/up launches. The [shared expert](../crates/ribn-cuda/src/qwen4/routed/moe.rs)
took 9.39 ms per decode step versus 1.83 ms for the eight routed experts
combined across layers. At 32 rows the order reversed: 9.29 versus
51.76 ms. These are historical medians, not post-change attribution.

Compare with `995a0fa` using the same [numerical, isolated and HTTP
controls](#packed-q8-attention-output). Only the shared gate/up schedule
changes. Decode and short prefill use a warp per output: eight quartets
compute eight independent split totals, then add them in order before
BF16 rounding. Longer prefill uses one quartet per output with the
original left-to-right sum. Both reuse the packed attention Q8 dot.
The routed IQ4_XS expert kernel is unchanged.

For each schedule, 16,384 BF16 SwiGLU outputs on 32 synthetic rows
matched the previous kernel bit for bit. The 18-prompt logit SHA-256
matched again. The CUDA contract and all seven Gemma parity tests passed.

| Runner median | Previous | Packed shared gate/up |
| --- | ---: | ---: |
| 32 rows | 217.38 ms | 211.30 ms |
| 5 rows | 91.77 ms | 83.22 ms |
| Decode | 29.39 ms | 20.29 ms |

First TTFT was 97.78 and 95.75 ms. Warm process medians were 82.63
and 82.33 ms TTFT, 49.38 and 49.41 tokens/s decode, 264.93 and 264.58 ms
elapsed. Both passed all six isolated long checks. The earlier pinned
llama.cpp short control remains about 3.1× faster at decode; this run
did not retest llama.cpp or resolve the long output difference.

Both HTTP replays completed all 24 offers, including five long prompts,
within the diagnostic limits. Both passed cancellation and recovered
all 1,330 or 2,660 pages. The transition peer gap was 21.48 ms with one
lane versus 230.03 ms with two. This fixed train no longer distinguishes
useful completion counts. It does not measure saturation.

### Width-one decode attribution

On 2026-12-16, a temporary change to just the branch down projection
reduced the median warm decode interval from **80.12 to 43.44 ms**.
This identifies a material native execution cost, not the cause of the
entire difference from llama.cpp. The experiment was not shipped as-is;
see the [production qualification](#width-one-projection-qualification).

Ribn `4fa46b7`, release CUDA, RTX 4090, driver 620.85.02, CUDA 13.4.
Repeat the [short control](#short-endpoint-control) without recovery.
Each row is a separate process in run order, one warmup then ten measured
requests. All 44 requests passed the piece, usage and finish checks.
The client's `decode_ms` array records the nine successive intervals,
corresponding to runner input offsets 5 through 13 for this prompt.

| Arm | Median TTFT (ms) | Decode tokens/s, median (range) | Median elapsed (ms) |
| --- | ---: | ---: | ---: |
| Unmodified | 118.30 | 12.464 (12.460–12.466) | 840.44 |
| Instrumented | 118.61 | 12.417 (12.413–12.418) | 843.56 |
| Projection experiment, no probes | 118.16 | 23.022 (23.013–23.032) | 509.08 |
| Unmodified repeat | 118.11 | 12.481 (12.479–12.483) | 839.26 |

The nine position medians were 43.40–43.47 ms in the experiment and
80.09–80.15 ms in the repeat. Instrumentation added about 0.31 ms per
interval relative to the first control. Runs were sequential, not randomized.

**Host view.** In the [runner](../crates/ribn-cuda/src/qwen4/runner.rs),
time step entry through decoder enqueue, subtracting the pinned-buffer
access, embedding and PLE gather measured in the prefix. Then time the
score-copy call, explicit synchronization and finite check plus sampling
separately. The worker times execution and then scheduler completion through
event dispatch, not socket delivery. Medians in ms, ten warm prefill steps
and 90 warm decode steps, respectively:

| Host interval | Prefill | Decode |
| --- | ---: | ---: |
| Host lookup | 0.066 | 0.013 |
| Other preparation and submission | 41.035 | 22.323 |
| Score-copy call including any wait | 76.354 | 57.846 |
| Explicit stream wait | 0.004 | 0.004 |
| Output assembly and sampling | 0.240 | 0.238 |
| Completion and dispatch | 0.004 | 0.002 |

The enclosing worker execution call, including probe readout, took 117.82
and 80.53 ms. Do not add it or the following stream times to the host rows.

**Stream view.** Record adjacent timing events on the execution stream,
starting immediately before the input upload. Read them after the existing
step synchronization. Sum each category within a step before taking medians.
These spans can include submission gaps. The 57.85 ms host call overlaps
prior stream work; the last stream interval is only 0.10 ms.

| Stream interval (ms) | Prefill | Decode |
| --- | ---: | ---: |
| Input upload, embedding and PLE | 0.16 | 0.05 |
| 30 GDN blocks through output projection, including initial branch mix | 55.44 | 34.29 |
| 10 attention blocks through output projection, including initial branch mix | 11.13 | 9.06 |
| FFN branch mix and router | 21.76 | 21.76 |
| Routed projection including quantization and reduction | 16.58 | 2.79 |
| Shared expert and residual | 10.35 | 10.43 |
| Vocabulary head | 1.68 | 1.67 |
| Score copy | 0.10 | 0.10 |
| Entire measured stream | 117.20 | 80.17 |

**Intervention.** The [branch mixer](../crates/ribn-cuda/src/qwen4/block.rs)
calls [`q4_hc_down`](../crates/ribn-cuda/kernels/qwen4_block.cuh) twice per
block. Its cost therefore crosses three rows of the table. The baseline
assigns one thread per output (three blocks of 128). Each thread processes
16 splits of 16 Q8 groups. For one-row split block calls only, launch 130
blocks of 32 threads. Assign each half-warp one output and each lane one
split. Keep the four FMA chains per split. Use width-16 shuffles to add
splits `s, s+4, s+8, s+12` in order for each residue `s`, then combine
`(p0+p1)+(p2+p3)` before the existing rounding and activation. Only lane
zero of each half-warp writes. Leave prefill and the separate 256-output
head launch unchanged. The [reference MMVQ implementation](https://github.com/ggml-org/llama.cpp/blob/3f4c934b9534bc311f8cc3ed8259e6c58455ac91/ggml/src/ggml-cuda/mmvq.cu#L518)
also varies parallelism by workload; that does not identify the kernel
used by the reference request.

This tests the projection and launch change together, not occupancy or a
specific stall mechanism.

### Width-one projection qualification

The original [half-warp kernel](../crates/ribn-cuda/kernels/qwen4_block.cuh)
was qualified first on one-row split projections. The [block mixer](../crates/ribn-cuda/src/qwen4/block.rs)
now uses it for [all short batches](#short-batch-branch-projection).
The [vocabulary head](#parallel-q8-branch-reduction) launches 256
half-warps rather than the 260 needed by the block mixer. No
additional tensor storage, repacking, state or pinned memory is required.

On 2026-12-16 the RTX 4090 passed the [decoder gates](#native-cuda-base-decoder)
against the saved Seppia captures: all 4,718,080 scores at 19 positions
matched byte for byte, including reset and continuation after 4, 33 and
32+32 input tokens. Queued reset, capture-free greedy generation and the
[single-lane engine test](#single-lane-serving-engine) also passed.

Repeat the [short endpoint control](#short-endpoint-control) with
`--recovery` on each release binary, baseline first, same hardware and
toolkit as the attribution run. Each fresh process served one first request
and ten warm trials. All passed the output checks.

| Metric | Baseline `72e3b77` | Dedicated decode kernel |
| --- | ---: | ---: |
| First request TTFT / elapsed (ms) | 144.83 / 881.54 | 141.61 / 533.50 |
| Warm median TTFT (ms) | 118.19 | 118.34 |
| Warm decode tokens/s, median (range) | 12.463 (12.459–12.465) | 23.003 (22.995–23.090) |
| Warm median elapsed (ms) | 840.44 | 509.66 |
| Whole-device peak sampled every 100 ms (MiB) | 19,316 | 19,316 |
| Process VmHWM after recovery (KiB) | 811,328 | 813,768 |

The three disconnects per arm passed cancellation, queued peer and logical
page recovery checks. With the new kernel cancellation was observed in
43.1–44.2 ms and the peer completed within 553 ms. Sampled peaks can miss
transients. This qualifies the short packed path, not other checkpoints,
physical reclamation under pressure or a matched ranking against llama.cpp.

### Embedded and local generation

Set both shard variables as for the single-lane test. Run serially on an
idle Linux CUDA GPU, from the repository root:

```sh
cargo tree --locked -p ribn-engine --features cuda -e normal
cargo run --release --locked -p ribn-engine --features cuda --example embedded
cargo build --release --locked -p ribn-cli --features cuda
python3 benchmarks/qwen4_local.py target/release/ribn
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine -- single_lane --ignored --exact
```

Then run the [HTTP control](#raw-http-completions) separately. On RTX
4090, an independent Cargo application using the [example source](../crates/ribn-engine/examples/embedded.rs)
with just `ribn-engine` and Tokio as direct dependencies returned
` Paris. The capital of Germany is Berlin. The`. Its normal dependency
tree contained no CLI, server, Axum, Hyper or Tower. The Rust integration
test and [CLI check](qwen4_local.py) matched all ten sampled IDs and
the length limit. The CLI also handled SIGINT after the first token.
The direct test drained eight completed and two cancelled requests with
all 1,330 pages free and none pending. HTTP matched the text, counts and
length reason and passed disconnect recovery and SSE. The HTTP response
does not report sampled IDs; matching text is not an independent ID check.
These are functionality checks, not startup or throughput measurements.

### Single-lane serving engine

The [engine integration test](../crates/ribn-cli/tests/qwen4_engine.rs)
runs the native [CUDA runner](../crates/ribn-cuda/src/qwen4/runner.rs)
through `ServingEngine` on the RTX 4090. It uses the existing admission,
scheduler, host sampler, output stream and drain. No HTTP route or CLI
model selection is involved.

The [checkpoint loader](../crates/ribn-models/src/arch/qwen4/shard/checkpoint.rs)
checks both complete SHA-256 digests before uploading, retaining the same
file handles. Input is [literal text](#literal-text-processor) or raw IDs. Output
uses the pinned GGUF byte alphabet and suppresses control and unused rows.
Only 248046 ends generation. The 248044 PLE boundary is not an EOS.

The original gate used one active sequence and 256 total tokens including
the requested output. See [dense continuation](#dense-continuation) for current capacity. A step consumes at most 32 tokens. Shorter chunks
use their own prepared GEMM layouts without padding; a one-row tail uses
decode arithmetic. The decoder gate above also matched all 19 vocabulary
rows with one 33-row workspace shared across its different prompt lengths.

- After the first streamed token of a 128-token request, dropping the
  receiver cancelled generation. A fresh text request (“The capital of France is”)
  reproduced all ten greedy
  IDs and the decoded text “ Paris. The capital of Germany is Berlin. The”.
  Each token carried a finite sampled log probability and two alternatives.
- A 64-token prompt ran in two scheduler steps and emitted ID 6, matching
  the split reference's first prediction. Submitting the first prompt as
  IDs `[760, 6511, 314, 9338, 369]` reproduced all ten tokens and the same
  text. Invalid IDs and overlong prompts in both forms were rejected.
- Drain reported three completions, one cancellation and all 1,050 logical
  pages free, none pending. The requested payload was 19,777,618,240 device
  bytes and 270,336 pinned bytes, including room for one history. This
  is not a measured memory peak or a performance comparison.

Set `RIBN_QWEN4_SHARD` and `RIBN_PLE_SHARD` to the pinned local pair.
No captures or external numerical helpers are required.

```sh
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine \
  single_lane -- --ignored --exact --nocapture
```

### Two-lane serving engine

Add `--max-concurrency 2` to the [raw completions command](#raw-http-completions).
This selects two independent [2,048-token histories](#dense-continuation), one weight allocation
and a shared 33-token step budget. Each prompt still advances by at most
32 tokens. One lane remains the default.

| Operation | Two one-token rows | Any multi-token input |
| --- | --- | --- |
| Host suffix and embedding lookup | Private suffixes, packed upload | Serial by request |
| PLE projections, branch mixing, GDN and attention projections, router, routed and shared experts | Two rows per shared operation, decode arithmetic | Serial by request, original chunk arithmetic |
| PLE and GDN history updates, rotary and KV writes, attention reads | Separate state views and positions | Serial by request |
| Vocabulary and sampling | Separate heads and score rows, sample by request ID | Separate heads, copy only emitting rows |

On 2026-12-16, RTX 4090, release CUDA, the [decoder gate](#native-cuda-base-decoder)
passed the original 19 positions and six paired vocabulary comparisons against
the same serial fixtures. After a four-token prefill on one lane, the input
positions were (4, 0), (1, 5), (6, 2), reversing order between calls. All
248,320 FP32 scores per row matched byte for byte. Queued reset, greedy
generation and the default engine gate also passed.

At `034ef06` the [scheduler test](../crates/ribn-cli/tests/qwen4_engine.rs) started A and B
with five and nine tokens. After their first paired decode it cancelled A.
B moved to row zero, keeping grant one. C took grant zero for a 40-token
prompt, initially without emitting. The [mixed-load regression](#mixed-load-and-chunk-stability)
below supersedes this prompt schedule. Five paired decode steps ran in total.
Every emitted token and top-two logprob report matched single-row replay
at the same chunk boundaries. All 2,100 logical pages returned, none pending.

```sh
# With the verified pair and an idle GPU, separately from the HTTP run:
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine \
  two_lanes -- --ignored --exact --nocapture

# Against the two-lane server on loopback port 18080:
python3 benchmarks/qwen4_endpoint.py --paired --recovery
```

The [probe](qwen4_endpoint.py) first ran the short isolated control on
each configuration. Warm median decode was 23.10 tokens/s with one lane
and 22.98 with two configured but only one active. The two-lane process
then served four overlapping pairs of the same request. All eight streams
passed the output checks. Pair completion took 736–768 ms including both
prompts. Of 72 inter-piece intervals, 66 took 54–57 ms, three took about
43 ms and three took 161–162 ms as the second prompt joined. This last
gap is consistent with serial mixed steps; the client does not trace kernels.

Three disconnects with two active requests each registered cancellation
within 57 ms and the peer completed within 403 ms of disconnection. In
one-lane mode the probe instead requires a queued peer. Both configurations
returned all logical pages after each case. The original 256-token two-lane payload budget
was 19,847,391,552 device bytes and 270,336 pinned bytes. Whole-device
memory sampled every 100 ms peaked at 19,316 MiB for one lane and 19,380
MiB for two. These short sequential runs do not establish sustained
capacity, physical reclamation or a matched throughput ranking.

### Mixed load and chunk stability

**A peer must not change the prompt split.** At `034ef06`, an isolated
64-token fixture produced token 6 (apostrophe). In the two-lane run all
18 admitted copies of that fixture returned a space. A decode consumed
one of 32 step tokens and the scheduler shortened prefill chunks to fit.
The [split control](#separate-prefill-calls) already shows why different
chunk boundaries are not interchangeable. Serial replay of the *same*
mixed chunks could not detect divergence from isolated serving.

The [scheduler](../crates/ribn-core/src/scheduler.rs) now preserves the
isolated chunk size when requested by the runner. Packed Qwen4 requires
this setting. If a full chunk or its shorter tail will not fit, defer it
before reservation rather than changing its length. Other models retain
their existing default. The [host test](../crates/ribn-core/tests/hybrid_history.rs)
checks deferral with 27 and 31 spare tokens, queue order and subsequent
co-scheduling. The [CUDA test](../crates/ribn-cli/tests/qwen4_engine.rs)
now reuses a cancelled lane for a 17-token request and then checks the
64-token fixture in two chunks of 32. The extended fixture matched ten
shared decode steps against serial replay and the expected token 6.

#### Mixed progress

A fixed chunk and the aggregate step budget are independent. With the
original 32-token budget, even one decoder left only 31 tokens. A waiting
full chunk could not start until decode finished. The two-lane plan now
allows 33 tokens **in total**, not a 33-row prefill. The scheduler keeps
the 32-row per-request width even without a peer. The runner rejects
both a 33-row request and a 32+2 offer before touching either grant.

The host fixture advances a 99-token prompt as 32+32+32+3 alongside
uninterrupted decode. The CUDA two-lane test requires both halves of the
64-token fixture to run with a live decoder and retain the isolated
apostrophe. These are progress and correctness checks. Serial mixed steps
do not imply lower inter-token latency or greater capacity.

#### Pressure recovery

On an idle RTX 4090 with the pinned shard variables set and `nvidia-smi`
available, build the release test first, then bound the live run:

```sh
cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine --no-run
timeout 240 cargo test --release --locked -p ribn-cli --features cuda --test qwen4_engine -- pressure_recovery --exact --ignored --nocapture
```

The direct engine uses two indexed lanes and three admission permits.
Each of five cycles keeps a 110-token decoder running, drops a second
stream after one token and leaves a third unread. A fourth offer must
fail at capacity. Eight successive 64-token prompts reuse capacity while
the unread stream still holds its permit. Each must return token 6.
The stalled stream delivers 64 buffered tokens then cancellation. The
live peer must reproduce all 110 isolated IDs.

On 2026-12-16, all five cycles returned 2,700 logical pages before reading
the stalled mailbox. The process held 19,402 MiB at every quiescent sample
(allow 1 MiB above cycle zero). Draining the engine after 46 completions
and 10 cancellations left 394 MiB in the same process. The check requires
a drop over 18,000 MiB at teardown, **not** after each request. These
snapshots do not bound transient peaks or exclude sub-MiB growth.

Consumer-observed inter-token gaps (109 per peer) had median/p95
45.7/46.9 ms alone versus 58.0/440.8 ms under pressure, rounded across
cycles. Mixed steps still run serially. Progress and reuse passed, but
the decoder paid a substantial tail cost. This closed-loop test does
not measure offered-load HTTP capacity or socket backpressure.

#### Matched Rust and HTTP arrivals

Use the [fixed arrivals](#fixed-arrivals) schedule below, now with the
33-token mixed budget and **no** warmup requests. Build once on Linux CUDA:

```sh
cargo build --release --locked -p ribn-engine -p ribn-cli --features cuda --example replay --bin ribn
python3 benchmarks/matched_replay.py --lanes 1 --direct target/release/examples/replay
```

After the direct process exits, start the [loopback server](#raw-http-completions)
on port 18080 with `--max-requests 3 --max-concurrency 1`, default dense
history. Run `python3 benchmarks/matched_replay.py --lanes 1` once and
stop the server. Repeat both paths with two lanes. Keep both JSON lines.
The [driver](matched_replay.py) audits every planned offer, not a required
completion order. The [Rust consumer](../crates/ribn-engine/examples/replay.rs)
and Python SSE reader timestamp nonempty text deltas; these fixtures have
one piece per sampled token. Timing excludes loading. The transition
sequence precedes the train and is not included in its goodput counts.

One release run per cell on RTX 4090, driver 620.85.02. Useful means
finished within 1 s of planned arrival with no gap over 250 ms. These
are the earlier probe's thresholds, not a service guarantee.

| Path | Lanes | Max peer gap (ms) | Train completed / rejected | Long completed | Useful / 24 | Useful/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 1 | 52.9 | 15 / 9 | 2 | 2 | 0.245 |
| HTTP | 1 | 43.8 | 15 / 9 | 2 | 2 | 0.245 |
| Rust | 2 | 440.6 | 15 / 9 | 5 | 3 | 0.366 |
| HTTP | 2 | 438.1 | 15 / 9 | 4 | 4 | 0.524 |

All four runs completed the four transition controls, cancelled the
fifth-piece disconnect and recovered all 1,330 or 2,660 pages. Maximum
dispatch lag was 2.14 ms. With two lanes, peer pieces arrived near
224, 665 and 1,102 ms directly and 228, 666 and 1,104 ms over HTTP.
The long request ended with the third of these pieces in both cases.
HTTP is not necessary for the stall. These client observations cannot
separate scheduler wait from execution. Different admitted mixes also
preclude inferring a transport speedup from the two-lane goodput numbers.

#### Synchronous step attribution

Build the direct consumer with opt-in [host timing](../crates/ribn-engine/src/trace.rs).
Use the same shards, schedule and three admission slots as the matched replay.
Run on an idle device, sequentially, retaining both JSON lines for each process:

```sh
cargo build --release --locked -p ribn-engine --features cuda,step-trace --example replay
for lanes in 1 2 2 1 1 2; do
  python3 benchmarks/matched_replay.py --direct target/release/examples/replay --lanes "$lanes"
done
```

The worker records at most 65,536 sequence entries without prompts or
token IDs. The driver rejects truncated traces and joins the two leading
requests by ID. A step's runner time is shared by every sequence in it.
Never sum that time across sequences. The interval before runner entry
starts at the previous worker token dispatch, not client receipt. For a
new prompt, age at first entry includes preparation and waiting. These
are host wall times, not CUDA kernel or occupancy measurements.

RTX 4090, driver 620.85.02, three processes per lane count, no warmup:

| Leading requests | One lane | Two lanes |
| --- | ---: | ---: |
| Peer maximum piece gap per run (ms) | 46.0–52.1 | 437.1–439.1 |
| Long prompt submission to first runner entry (ms) | 325.7–340.8 | 19.7–23.0 |
| Long prompt client latency (ms) | 1,115–1,159 | 895–900 |
| Runner time per step containing 32 prompt rows (ms) | 394.7–413.8 | 437.0–439.1 |

In all six two-lane steps containing the long prompt, the peer contributed
one decode row. Only 3–7 µs elapsed between its previous dispatch and
runner entry. Each peer gap matched runner time within 0.06 ms. The
[runner](../crates/ribn-cuda/src/qwen4/runner.rs) serializes the two
branches and returns one receipt. Removing the HTTP adapter or speeding
up the scheduling loop cannot remove this pause. One lane instead made
the prompt wait until the peer finished. All runs cancelled the designated
disconnect and recovered every page. Train completions varied from 14 to
15 of 24, including two to five long prompts. Do not rank throughput on
these different admitted mixes.

#### Packed GDN input projection

At `43a531d`, adjacent CUDA events around [block launches](../crates/ribn-cuda/src/qwen4/block.rs)
attributed 195.71 ms of a 399.62 ms 32-row step to the 30 GDN input
projections combined. The next largest named interval was routed gate/up
at 51.76 ms. Record on the execution stream, read after the existing
step synchronization, sum per step, then take medians. Intervals include
possible submission gaps. The uninstrumented control was 395.81 ms.
No hardware performance counters were available.

The [Q5_K input kernel](../crates/ribn-cuda/kernels/qwen4_block.cuh) now
assigns four lanes to each output. Each lane owns one of the original
four FMA chains. Four packed unsigned five-bit codes fit in signed bytes;
signed DP4A computes their integer dot product with Q8 activations and a
second DP4A with ones computes the activation sum. Keep scale rounding,
the two FMAs per group and final left-to-right FP32 addition before BF16
conversion. No change to chunk size, model state or workspace.

For an isolated comparison use the traced release replay above with one
lane. Alternate the 64-token long and five-token short fixtures five times
at 1,500 ms intervals, starting at zero. Require completion before the next
offer, check all pieces, exclude the first pair and group by step width.
On RTX 4090, driver 620.85.02, with no CUDA event probes:

| Runner median | Previous | Four lanes per output |
| --- | ---: | ---: |
| 32 rows (8 steps) | 396.34 ms | 242.49 ms |
| 5 rows (4 steps) | 118.61 ms | 99.18 ms |
| Decode (36 steps) | 43.19 ms | 37.75 ms |

For the numerical gate, compare the old and new projections on the same
packed input (393,216 BF16 outputs matched). Separately use literal IDs
`100 + (i * 197 + i // 19) % 30000` for prompt lengths 1, 2, 3, 5, 7, 8,
9, 12, 15, 16, 17, 23, 31, 32, 33, 63, 64 and 65, each starting at i=0.
Capture the full FP32 row before host sampling for three greedy outputs
per prompt, in order, without timing this run. All 13,409,280 scores
matched byte for byte. The concatenated little-endian SHA-256 was
`440221ebba0cb3147e56a83976caa9851f56e88bed94daf7c3996060008d08cc`.
This is regression evidence, not a new independent checkpoint oracle.

Use embedded CUDA modules for **both** builds. An earlier comparison
was invalid: copying executables did not isolate a mutable cubin path.
Verify each binary contains its own module and not the other before
comparing launch geometries.

Direct matched replay in lane order 1, 2, 2, 1 with no capture code:
one lane completed 18 of 24 train offers, four useful in each run.
Two lanes completed 21, with 17 and 15 useful respectively. Maximum
peer gaps were 278.9 and 278.5 ms with two lanes, still above 250 ms.
These runs do not establish HTTP goodput or a competitive ranking.

#### Short-batch branch projection

At `3b2f6af`, repeat the [isolated replay](#packed-gdn-input-projection)
with and without adjacent CUDA events. Median runner times for 1, 5 and
32 rows were 20.26, 82.97 and 211.15 ms without probes versus 24.03,
87.28 and 215.05 ms with probes. Use the instrumented intervals to
select experiments, not to predict uninstrumented speedups.

| Named interval, ms per step | Decode | 5 rows | 32 rows |
| --- | ---: | ---: | ---: |
| Branch mix | 4.51 | 4.43 | 16.57 |
| GDN rates | 3.76 | 3.72 | 3.56 |
| Routed gate/up | 1.82 | 13.78 | 51.77 |
| GDN input | 1.54 | 6.74 | 42.13 |
| Original down launch, including head | 0.48 | 38.29 | 37.03 |
| Half-warp branch down | 1.15 | — | — |

The branch down projection already uses 16 splits for one through eight
rows. Dispatch the half-warp implementation by that arithmetic contract
rather than by whether each sequence has one row. Each grid row reads
its own quantized inputs and writes its own 256 channels and four logits.
That experiment left the 256-output vocabulary head and unsplit path unchanged.

In an uninstrumented-kernel A/B replay the five-row runner median fell
from 82.96 to 47.38 ms. Decode was 20.31 versus 20.25 ms and 32 rows
211.07 versus 210.98 ms. The 18-prompt FP32 logit hash matched, including
both sides of the eight-row boundary. The CUDA contract and seven Gemma
parity tests passed.

**Pressure sweep.** Use the [matched replay](#matched-rust-and-http-arrivals)
with `--interval-ms` set to 300, 275, 250 and 200 in order. Run all four
on one server, waiting for idle and full page recovery between waves.
Start fresh servers with lane counts 1, 2, 2, 1; reverse the intervals
on the last two. Repeat for each build. Only the 24 train offers change
spacing; transition times, prompts and deadlines stay fixed.

| Spacing | Previous useful, 1 lane | Previous, 2 lanes | New, 1 lane | New, 2 lanes |
| --- | ---: | ---: | ---: | ---: |
| 300 and 275 ms | 24/24 | 24/24 | 24/24 | 24/24 |
| 250 ms | 22/24 | 23/24 | 24/24 | 24/24 |
| 200 ms | 18/24 | 19–20/24 | 19/24 | 20/24 |

Across all 32 waves every accepted train request met both limits; the
rest were rejected. All transition checks passed, including disconnect
and replacement. Dispatch lag stayed below 0.34 ms. At 200 ms the new
one-lane runs completed five and four long prompts versus five in both
two-lane runs. The two-lane transition still paused decode for about
230 ms versus 20–22 ms with one. Keep one lane as default. These finite
trains do not establish sustained capacity.

After each new one-lane sweep, run the [short HTTP control](#short-endpoint-control).
Warm medians were 47.17 and 47.10 ms TTFT, 49.19 and 49.37 tokens/s
decode, 230.16 and 229.43 ms elapsed. These processes were already warm.
The earlier llama.cpp control was not rerun.

#### Packed Q6 branch mixing

Compare with `9308007` on the same 4090. In the [block mixer](../crates/ribn-cuda/kernels/qwen4_block.cuh),
four lanes compute four independent gates per channel and sum the
products pairwise before BF16 rounding. The mixer and vocabulary
projection share Q6_K unpacking. Subtract 32 independently in each
byte and use signed DP4A, keeping separate integer dots and rounded
scales for each half of the group. Neither the 210-byte block stride
nor the gate layout requires a repack.

The old and new kernels matched on 65,536 BF16 mixed channels and
1,024 synthetic vocabulary scores. The [18-prompt logit hash](#packed-gdn-input-projection)
matched over 13,409,280 scores. The CUDA contract and all seven Gemma
parity tests passed. Isolated runner medians (ms):

| Rows | Previous | Packed Q6 |
| --- | ---: | ---: |
| 1 (decode) | 20.29 | 16.98 |
| 5 | 47.47 | 45.67 |
| 32 | 211.01 | 207.18 |

Repeat the [pressure sweep](#short-batch-branch-projection). All four
servers completed all 24 offers within the limits at 300, 275 and
250 ms spacing. At 200 ms, one lane completed 21 and two lanes 22
in both passes, including all five long prompts. All other offers
were rejected. Disconnect, replacement and page recovery passed.

**Check actual overlap.** The 200 ms transition offer preceded the
peer's last piece in all eight two-lane runs. In six, only one piece
remained and the maximum gap was 17.1–17.2 ms. In the other two,
two pieces remained and the gap was 223.4–225.7 ms. A client timestamp
does not establish that the runner processed both requests together.

Keep those fixed offers. After each sweep, before the short control,
run this separate earlier pair three times on the same server from
`benchmarks/` with Python assertions enabled:

```python
from matched_replay import audit, http

schedule = [(0, "peer"), (100, "long")]
for _ in range(3):
    result = http(schedule)
    audit(result, schedule)
    peer, long = result["rows"]
    assert result["completed"] == 2
    assert peer["arrivals_ms"][0] < long["sent_ms"] < peer["arrivals_ms"][-1]
    print(peer["max_gap_ms"], long["end_ms"] - long["sent_ms"])
```

One lane: 17.03–17.16 ms peer gaps and 512.88–514.98 ms long latency.
Two lanes: 222.94–223.24 ms gaps and 460.98–461.91 ms long latency.
Six peer pieces remained after the offer in every two-lane pair.

The two one-lane short HTTP controls gave warm medians of 45.27 and
45.50 ms TTFT, 58.85 and 58.52 tokens/s decode and 198.29 and 199.30 ms
elapsed. The previous llama.cpp short reference was not rerun.

#### Packed IQ4_XS expert projections

Compare with `c260f21` on the same RTX 4090. The [routed gate/up
kernels](../crates/ribn-cuda/kernels/qwen4.cuh) decode four IQ4_XS
indices at once. Two byte permutations select from the lower and upper
halves of the signed level table. Bit 3 of each index chooses the result
for that byte. Signed DP4A replaces scalar integer products. Keep the
ordered prefill FMA chain and the distinct decode warp reduction.

All 65,536 four-index combinations matched scalar table lookup. On
32 synthetic rows with eight routed slots each, 131,072 BF16 SwiGLU
activations per phase matched the old kernels exactly. The ignored
`qwen4::routed::tests::resident_routes` test passed against the saved
Seppia prefill and decode captures across all 40 layers. The [18-prompt
logit hash](#packed-gdn-input-projection), CUDA contract and seven Gemma
parity tests also passed.

| Isolated runner median | Previous | Packed lookup |
| --- | ---: | ---: |
| 1 row (decode) | 16.99 ms | 15.85 ms |
| 5 rows | 45.60 ms | 37.98 ms |
| 32 rows | 207.48 ms | 179.86 ms |

Repeat the [pressure sweep](#short-batch-branch-projection) and
[earlier overlap pairs](#packed-q6-branch-mixing). At 200 ms spacing,
one lane completed 24 and 23 offers within the limits, rejecting one
short request in the second run. Two lanes completed all 24 in both.
All five long prompts completed in every train. At 250, 275 and 300 ms,
all offers met both limits. Disconnect and page recovery passed.

In 13 of 16 waves the peer had already finished emitting text before
the 200 ms transition offer. Use the separate 100 ms pairs to compare
interference: one lane had 15.96–16.04 ms peer gaps and 440.43–441.40 ms
long latency; two lanes had 194.34–194.55 ms gaps and 390.89–392.80 ms
long latency. These ranges cover six pairs per configuration.

The two one-lane warm HTTP medians were 37.65 and 37.70 ms TTFT, 62.98
and 62.96 tokens/s decode, 180.59 and 180.68 ms elapsed. The earlier
llama.cpp short control was not rerun. Its different output on the
synthetic long prompt still rules out ranking that workload.

#### Eight-row GDN input tiles

At `b192946` the [Q5_K input projection](../crates/ribn-cuda/kernels/qwen4_block.cuh)
unpacked the same weights for every row. Compare one, two, four and
eight independent rows per quartet of lanes on the same RTX 4090.
Keep each row's original integer dots, FP16 scale rounding, FMA chains
and final addition order. For each width use 384 blocks of 128 threads
per tile, the same synthetic bank and Q8 rows, and check all BF16
outputs against the one-row kernel. Warm each variant once before a
batch of 12 launches timed with CUDA events. Alternate ascending and
descending tile widths for seven rounds and exclude the first round.

| Isolated projection, 32 rows | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Median ms per launch | 1.402 | 0.760 | 0.435 | 0.284 |

Eight also won for 8, 16 and 24 rows. The [production launch](../crates/ribn-cuda/src/qwen4/block.rs)
uses one grid row per full eight-row tile plus one per remaining
token. It neither pads the input nor changes scheduler chunk boundaries.
The combined kernel matched every BF16 output at each width from 1
through 33, leaving the trailing sentinel unchanged. The [18-prompt
logit hash](#packed-gdn-input-projection), CUDA contract and seven Gemma
parity tests passed.

| Isolated runner median | Previous | Tiled |
| --- | ---: | ---: |
| Decode | 15.91 ms | 15.85 ms |
| 5 rows | 37.98 ms | 38.03 ms |
| 32 rows | 179.84 ms | 146.18 ms |

All 16 [pressure waves](#short-batch-branch-projection) completed 24/24
train offers within the limits and recovered all pages. In the separate
[100 ms overlap pairs](#packed-q6-branch-mixing), one lane paused for
15.94–16.08 ms and two for 160.85–161.05 ms. After each one-lane sweep
run the [natural control](#natural-prompt-comparison). All pieces matched.

| Prompt tokens | Previous TTFT, ms | Tiled TTFT, ms |
| --- | ---: | ---: |
| 5 | 37.52 / 37.65 | 37.63 / 37.65 |
| 59 | 341.05 / 340.89 | 282.22 / 282.07 |
| 108 | 636.68 / 636.38 | 527.64 / 527.33 |
| 192 | 1,074.48 / 1,074.00 | 873.10 / 872.79 |

These are warm per-process medians, not paired cold starts. Decode
was 62.99 and 63.01 tokens/s. The previous llama.cpp 192-token result
remains about 6.7× faster to first text; it was not rerun here.

#### Parallel Q8 branch reduction

At `ba0e911` the [unsplit branch projection](../crates/ribn-cuda/kernels/qwen4_block.cuh)
had only 260 outputs per row. Compare two approaches on the same
RTX 4090: share packed weights across rows, or parallelize each
32-element signed integer dot. Both keep four FP32 chains per output
and add the chains left to right before BF16 rounding.

For each variant use the same bank, Q8 inputs and 128-thread blocks.
Check all 256 BF16 channels and four FP32 injection values per row
against the original. Warm each variant once, time 16 launches with
CUDA events, reverse variant order each round and discard the first
of seven rounds. Median ms per launch at 32 rows:

| Schedule | ms |
| --- | ---: |
| Original, one thread per output | 0.4538 |
| Four chains in parallel, 1 / 2 / 4 / 8 rows sharing weights | 0.1034 / 0.0820 / 0.0717 / 0.1008 |
| One row, 2 / 4 / 8 lanes per integer dot | 0.0569 / 0.0411 / 0.0492 |

Four lanes per dot also won at 16 and 24 rows. The production kernel
uses 16 lanes per output and skips two whole warps in the last block.
The [head](../crates/ribn-cuda/src/qwen4/block/decoder.rs) instead uses
the existing split kernel with exactly 256 half-warps, so it cannot
read nonexistent injection weights. The head and unsplit widths 2–33
matched the original outputs and left guard regions unchanged. The
[18-prompt logit hash](#packed-gdn-input-projection), CUDA contract and
seven Gemma parity tests passed.

Isolated runner medians fell from 146.25 to 112.61 ms at 32 rows,
38.17 to 37.65 ms at five rows and 15.88 to 15.37 ms at decode.
All 16 [pressure waves](#short-batch-branch-projection) passed disconnect
and recovery and met both limits for every train offer. In the separate
[100 ms overlap pairs](#packed-q6-branch-mixing), peer gaps were
15.46–15.54 ms with one lane and 126.57–126.97 ms with two.

Repeat the [natural control](#natural-prompt-comparison) after each
one-lane sweep. All pieces matched. Warm TTFT medians were 37.20 / 37.29,
214.10 / 214.35, 391.23 / 391.19 and 671.09 / 670.96 ms at 5, 59,
108 and 192 tokens respectively. Both short decode medians were
64.92 tokens/s. The earlier llama.cpp control was not rerun.

#### Packed Q8 attention and rates

Repeat the [isolated replay](#packed-gdn-input-projection) at `2a53964`
with and without the adjacent CUDA events. Times are medians in ms per
step on the same RTX 4090. The probes add several milliseconds, so use
the intervals to select experiments, not as predicted speedups.

| Measurement | Decode | 5 rows | 32 rows |
| --- | ---: | ---: | ---: |
| Runner without events | 15.36 | 37.56 | 112.52 |
| Runner with events | 18.90 | 41.44 | 116.43 |
| Routed gate/up | 0.69 | 6.07 | 24.38 |
| Dense QKV input | 1.24 | 3.36 | 20.04 |
| Routed down | 0.79 | 2.58 | 15.38 |
| GDN rates | 3.76 | 3.72 | 3.56 |

[Dense QKV](../crates/ribn-cuda/kernels/qwen4_attention.cuh) and
[GDN rates](../crates/ribn-cuda/kernels/qwen4_block.cuh) both consume
64 Q8 groups. Unsplit projections share the four-lane reduction with
[shared expert projections](../crates/ribn-cuda/kernels/qwen4_moe.cuh).
Short GDN rates instead use the branch projection's half-warp reduction:
16 splits with four groups each rather than 16 groups each. Preserve
the order of all FP32 folds and the BF16 rounding point. The shared
expert gate's eight ordered splits remain distinct. The shared expert
down projection now uses a quartet for its 16 groups.

Synthetic comparisons with the previous kernels matched dense QKV,
shared down, split branch down and both GDN rate schedules bit for bit.
The 18-prompt FP32 logit hash, CUDA module contract and seven Gemma
parity tests passed. A separate release A/B without CUDA events gave:

| Runner median | Previous | Packed Q8 |
| --- | ---: | ---: |
| Decode | 15.42 ms | 10.65 ms |
| 5 rows | 37.72 ms | 31.50 ms |
| 32 rows | 112.60 ms | 95.12 ms |

All 16 [pressure waves](#short-batch-branch-projection) completed 24/24
within both limits, passed disconnect and recovered all pages. The peer
finished before the 200 ms offer in every wave. In the [100 ms pairs](#packed-q6-branch-mixing),
three peer pieces remained in every run. With one lane, peer gaps were
10.68–10.81 ms and long latency 216.72–217.79 ms. With two lanes, gaps
were 104.41–104.86 ms and long latency 216.97–218.65 ms. The second
lane did not improve long latency in this probe.

After each one-lane sweep the [natural control](#natural-prompt-comparison)
passed with warm TTFT medians of 31.11 / 31.09, 179.93 / 180.06,
329.20 / 329.09 and 565.14 / 565.09 ms at 5, 59, 108 and 192 tokens.
Short decode medians were 93.74 and 94.00 tokens/s. These results
cover the combined changes, not isolated contributions. The previous
llama.cpp reference was not rerun.

#### Paired Q4_K prefill down

At `43f6e01`, replacing scalar integer dots and sums with signed DP4A
alone barely moved the 32-row runner (95.01 to 94.09 ms). Adjacent
groups use opposite nibbles of the same 32 bytes. The [prefill kernel](../crates/ribn-cuda/kernels/qwen4.cuh)
now reads them together and uses four lanes per output. Only integer
sums and dots cross lanes. Each group still has two ordered FP32 FMAs
before the final BF16 store. Decode uses a different input and is unchanged.

For the schedule comparison, fill 256 packed expert matrices and
256 slots of Q8 activations (MT19937 seed 314159), selecting expert
`(7 * slot + slot / 8) % 256` with integer division. Use 128-thread
blocks, 16 launches between CUDA events, seven rounds alternating
variant order. Discard round zero. Median ms per launch on the RTX 4090:

| Scalar | DP4A alone | Paired, 1 lane | 2 lanes | 4 lanes | 8 lanes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.394 | 0.370 | 0.260 | 0.187 | 0.165 | 0.235 |

All variants matched 524,288 BF16 outputs exactly. The production
quartet also passed the repeated-ID check, independent 40-layer
`resident_routes` captures, 18-prompt logit hash, CUDA module contract
and seven Gemma parity tests. In a fresh [isolated replay](#packed-gdn-input-projection)
the 32-row median fell from 95.16 to 85.35 ms and five rows from
31.60 to 30.11 ms. Decode was 10.72 versus 10.67 ms.

All 16 [pressure waves](#short-batch-branch-projection) passed disconnect,
page recovery and both limits for all 24 train offers. In the separate
[100 ms pairs](#packed-q6-branch-mixing), peer gaps were 10.72–10.77 ms
with one lane and 95.22–95.41 ms with two. Long latency was 196–199 ms
for both. The [natural controls](#natural-prompt-comparison) matched in
both one-lane processes. Warm TTFT medians were 29.88 / 29.84,
163.27 / 163.03, 298.44 / 298.03 and 510.87 / 509.64 ms at 5, 59, 108
and 192 tokens. Short decode was 93.81 / 93.72 tokens/s. The llama.cpp
reference was not rerun.

#### Wider packed prefill

At `21e6ba2`, test the chunk-size hypothesis from the [Seppia chat
comparison](#seppia-chat-comparison) without changing the serving default.
In disposable release builds set the runner's fixed `CHUNK` to 32, 64,
128 or 256 and lift only the packed MoE and routed workspace row guards
to 256. Retain the 32-row GDN scan tiles and the existing packed projection
dispatch. This is **not** the [64-row reference path](#dense-continuation):
the reference uses FP8 for eligible dense projections there.

For each width capture three steps of FP32 scores with one lane, using
IDs `100 + (i * 197 + i // 19) % 30000` at lengths 1, 5, 8, 9, 31–34,
39–41, 59, 63–66, 71–73, 92, 108, 127–129, 136, 137, 141, 192, 225,
255–257, 265, 511–513 and 1,024. All wider variants differed from
32-row execution on **every tested length above 32**, including changes
to generated text. Short tails can also change which arithmetic runs.

With two lanes, run four serial rounds of the chat cases, discard the
first and take median TTFT. In three separate pairs offer the 225-token
case 250 ms after starting the 64-output count. Device and pinned bytes
are requested payload increases over width 32, not measured peaks.

| Width | Extra device / pinned bytes | 225-token TTFT | Paired count completion |
| ---: | ---: | ---: | ---: |
| 32 | 0 / 0 | 606.84 ms | 1,406–1,407 ms |
| 64 | 7,186,240 / 262,144 | 596.23 ms | 1,395–1,396 ms |
| 128 | 21,558,720 / 786,432 | 594.84 ms | 1,393–1,398 ms |
| 256 | 50,303,680 / 1,835,008 | rejected | not run |

At 256 the first delivery response began with a space instead of
`Friday` alone. Stop rather than rank unmatched output. The smaller
increases saved less than 2% on the 225-token case. Do not promote
any wider configuration or infer that wider matrix kernels cannot help.

#### Parallel IQ4_XS groups

Keep width 32. The [routed gate/up kernel](../crates/ribn-cuda/kernels/qwen4.cuh)
assigns eight lanes to each output. Each lane decodes one group from
the same 136-byte block. Broadcast the integer dots and scales in group
order, preserving all 64 FP32 FMAs rather than summing partial results.

Use the [paired down](#paired-q4_k-prefill-down) timing protocol with
256 gate and up matrices, eight slots per token and 128 threads per block.
Medians in ms per launch on the RTX 4090:

| Schedule | 5 rows | 32 rows |
| --- | ---: | ---: |
| Original | 0.1507 | 0.6387 |
| 2 / 4 lanes per integer dot | 0.0950 / 0.0648 | 0.5778 / 0.5569 |
| 2 / 4 independent groups | 0.0774 / 0.0456 | 0.5984 / 0.3346 |
| 8 / 16 / 32 independent groups | 0.0383 / 0.0408 / 0.0562 | 0.2325 / 0.2344 / 0.3099 |

All schedules matched 20,480 and 131,072 BF16 outputs respectively.
The selected kernel passed independent 40-layer routed captures,
the 18-prompt logit hash, CUDA module contract and seven Gemma parity
tests. Isolated runner medians fell from 86.00 to 69.48 ms at 32 rows
and 30.36 to 25.71 ms at five. Decode was 10.68 versus 10.66 ms.

All 16 pressure waves recovered all pages after disconnect and met
both limits for all 24 train offers. In the 100 ms overlap pairs, peer
gaps were 10.71–10.78 ms with one lane and 78.57–78.90 ms with two.
After each one-lane sweep, warm [raw prompt](#natural-prompt-comparison)
TTFT medians at 5/59/108/192 tokens were 25.25/131.98/242.42/410.62
and 25.30/132.49/243.15/411.92 ms. The matched chat cases at
42/92/141/225 tokens took 100.80/202.90/315.50/491.60 and
100.93/202.89/315.61/491.27 ms. Chat decode held at 92.15 and 91.83
tokens/s. Neither external engine was rerun.

#### Q8 tensor-core prefill

At `7086abd`, repeat the [event probe](#packed-q8-attention-and-rates).
The 32-row runner took 69.32 ms without events and 73.36 ms with them.
Branch mixing accounted for 12.68 ms, the common GDN/attention output
projection 10.83 ms, GDN input 8.53 ms, routed gate/up 7.87 ms, dense
QKV 6.48 ms and routed down 6.20 ms. These are instrumented intervals,
not hardware counter measurements.

The [output projection](../crates/ribn-cuda/kernels/qwen4_block.cuh)
and [dense QKV](../crates/ribn-cuda/kernels/qwen4_attention.cuh) share
a 32-element Q8 group. One signed INT8 `m16n8k32` MMA gives the exact
integer dot for each of 16 channels and eight tokens. Start each group
at zero, apply its two scales, then accumulate into the original four
FP32 chains. A single GEMM over the entire inner dimension would lose
the group scales. Tail lanes read the last valid token but never store.
No weights are repacked and no new workspace is reserved. Widths 1–8
retain the quartet kernels and the output's pairwise split reduction.

Compare output plus injection for the same 2,048 channels and 128 groups.
Use MT19937 seed 314159, check BF16 projection and all four residual
branches against the previous kernel, then time 32 launches between
CUDA events. Alternate variant order over seven rounds, discard the
first. Median ms per launch on the RTX 4090, one warp per block:

| Rows | DP4A quartets | 16 channels × 8 tokens | 8 channels × 16 tokens |
| ---: | ---: | ---: | ---: |
| 9 | 0.1047 | 0.0650 | 0.0616 |
| 16 | 0.1561 | 0.0752 | 0.1153 |
| 24 | 0.2238 | 0.0775 | 0.1217 |
| 31 | 0.2721 | 0.0827 | 0.1042 |
| 32 | 0.2731 | 0.0713 | 0.1061 |

The selected 16-channel tile also beat its two- and four-warp block
variants at 32 rows. Production QKV, output, residuals and guard regions
matched the previous kernels at every width 1–33. The independent
[dense continuation](#dense-continuation) captures through position
2,048, 18-prompt logit hash, CUDA module contract and seven Gemma parity
tests passed. Isolated runner medians at 32, five and one row went
from 69.56 / 25.95 / 10.71 to 59.61 / 26.08 / 10.69 ms.

All 16 pressure waves passed disconnect and recovery and met both
limits for all 24 train offers. Peer gaps in the 100 ms overlap pairs
were 10.70–10.88 ms with one lane and 65.41–65.70 ms with two.
After the one-lane sweeps the [raw prompts](#natural-prompt-comparison)
at 5/59/108/192 tokens took 25.42/107.66/199.83/330.79 and
25.51/108.06/200.22/331.53 ms to first text. The [chat cases](#seppia-chat-comparison)
at 42/92/141/225 tokens took 85.90/165.41/258.81/398.55 and
85.96/165.58/259.22/399.07 ms. Chat decode was 91.88 and 91.87
tokens/s. External references were not rerun.

#### Q6 tensor-core mixing

At `6440c1f`, compare the [branch mixer](../crates/ribn-cuda/kernels/qwen4_block.cuh)
with two ways of reusing Q6_K weights. Either unpack once per thread
for several tokens, or let a warp multiply 16 tokens by eight branches
(two channels). The latter needs two signed INT8 `m16n8k16` operations
per Q8 group because the 16-element halves have different scales.
Keep the binary16-rounded scales, ordered FP32 FMAs and pairwise branch
sum. All lanes participate in MMA, but only valid rows read residuals
and store results. No new workspace or weight conversion is needed.

Use MT19937 seed 314159 with 8,192 packed blocks and Q8 inputs. Compare
against the previous BF16 output before timing 64 launches per variant.
Alternate order for seven rounds and discard round zero. RTX 4090
medians in microseconds per launch:

| Rows | Previous | Reuse 2 / 4 / 8 tokens | MMA 1 / 2 / 4 warps per block |
| ---: | ---: | ---: | ---: |
| 1 | 12.90 | 13.74 / 15.92 / 17.71 | 6.08 / 5.73 / 6.01 |
| 5 | 33.00 | 23.54 / 17.79 / 21.43 | 7.33 / 6.73 / 7.25 |
| 32 | 159.29 | 121.29 / 57.11 / 41.26 | 13.23 / 13.14 / 13.13 |

Use two warps per block across widths. Production output and guard
regions matched at every width 1–33. Independent [dense continuation](#dense-continuation)
captures through position 2,048, the 18-prompt logit hash, CUDA contract
and seven Gemma parity tests passed. In the same isolated replay,
32/5/1-row runner medians fell from 56.23/26.06/10.71 to
46.84/23.93/10.13 ms. All 16 pressure waves passed disconnect and
recovery and met both limits for every train offer. Peer gaps in the
100 ms pairs were 10.12–10.24 ms with one lane and 52.83–53.22 ms with two.

Since the baseline runner varied between experiments, repeat with
four fresh one-lane HTTP processes in old/new/new/old order. Verify
the distinct embedded modules and run [chat](#seppia-chat-comparison)
then [raw prompts](#natural-prompt-comparison) on each. Warm process
medians, TTFT in ms:

| Workload | Previous | Q6 MMA |
| --- | --- | --- |
| Chat 42/92/141/225 | 85.57/164.87/258.07/397.48 and 85.70/165.00/258.18/397.38 | 67.83/130.87/203.04/314.23 and 67.54/130.73/202.66/313.68 |
| Chat decode, tokens/s | 92.05 / 91.82 | 96.71 / 96.99 |
| Raw 5/59/108/192 | 25.23/107.53/199.60/330.71 and 25.32/107.59/199.35/330.17 | 23.22/85.90/157.74/259.61 and 23.20/85.68/157.57/259.30 |
| Raw decode, tokens/s | 94.07 / 93.88 | 98.81 / 99.14 |

The earlier external references were not rerun.

#### Q5_K tensor-core input

At `eb35cf6`, compare the [eight-row GDN tile](#eight-row-gdn-input-tiles)
against two orientations of signed INT8 MMA. For the Q5_K minimum
correction, either sum each Q8 group using DP4A and shuffles or
multiply the same activation fragment by packed ones. Both keep the
two binary16-rounded scales and four ordered FP32 chains. The
[production kernel](../crates/ribn-cuda/kernels/qwen4_block.cuh) shares
the 16×8×32 MMA instruction with Q8; it does not expand the weight bank
or allocate a correction buffer.

Test 12,288 channels with the same synthetic generator as the eight-row
tile. Compare BF16 output and guards before each timed batch. Alternate
variant order over seven rounds of 16 launches and discard the first.
RTX 4090 medians in microseconds, 64 threads per MMA block:

| Rows | Previous | 8 tokens, DP4A sum | 8 tokens, MMA sum | 16 tokens, DP4A sum | 16 tokens, MMA sum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 46.4 | 45.4 | 41.6 | 43.7 | 43.1 |
| 5 | 221.6 | 49.4 | 45.0 | 52.9 | 52.0 |
| 16 | 143.7 | 101.0 | 92.8 | 78.1 | 77.0 |
| 31 | 517.9 | 197.6 | 181.7 | 151.1 | 149.1 |
| 32 | 283.9 | 199.6 | 183.5 | 154.1 | 152.0 |

Use 16 tokens × eight channels with MMA sums for multiple rows,
including partial tiles. Keep DP4A for a single row. The all-MMA
candidate lost short chat decode throughput in both HTTP comparisons
(96.14/96.38 vs 96.99/96.96 tokens/s), despite the isolated kernel win.

The final dispatch matched BF16 output and guards for widths 1–33
including signed byte extrema, [dense continuation](#dense-continuation)
through position 2,048 and the 18-prompt logit hash. CUDA contract and
seven Gemma parity tests passed. Runner medians for 32/5/1 rows were
46.80/23.96/10.10 ms before and 42.69/19.85/10.58 ms after. The single-row
runner was slower in this replay; do not claim a decode gain.

Repeat the [four-process HTTP comparison](#q6-tensor-core-mixing).
Warm process medians in ms to first text, except the last row:

| Case | Previous | Final |
| --- | ---: | ---: |
| Raw 5 | 23.31 / 23.27 | 18.31 / 18.27 |
| Raw 192 | 259.42 / 259.70 | 235.72 / 235.52 |
| Chat 42 | 67.61 / 67.53 | 61.10 / 61.01 |
| Chat 92 | 130.59 / 130.56 | 115.62 / 115.68 |
| Chat 141 | 202.62 / 202.69 | 180.79 / 180.68 |
| Chat 225 | 313.72 / 313.88 | 286.47 / 286.73 |
| Chat decode, tokens/s | 96.97 / 96.68 | 96.60 / 96.68 |

All 16 pressure waves passed recovery and both deadlines for all 24
train offers. The separate 100 ms overlap pairs gave peer gaps of
10.17–10.29 ms with one lane and 48.99–49.18 ms with two. External
engines were not rerun.

#### History-only prompt chunks

At `080fcd4`, repeat the [isolated replay](#packed-gdn-input-projection)
on the RTX 4090 with fresh processes in previous/current/current/previous
order (previous: `ac763e8`). Single-row runner medians were 10.02, 10.60,
10.63 and 10.61 ms. The first pair reproduced the earlier slowdown but
the reverse pair did not. The 32-row medians were 44.12, 40.40, 40.36
and 44.26 ms. Do not infer a stable decode regression from one pair.

With adjacent CUDA events the current runner took 44.74 ms at 32 rows
and 14.43 ms at one. Routed gate/up and down led at 32 rows (7.84 and
6.20 ms), followed by GDN input (4.65 ms). At one row GDN input took
1.64 ms, split branch down 1.36 ms and output 1.35 ms. The vocabulary
projection took 1.24–1.25 ms at **both** widths, even when the scheduler
requested no token. Intervals include probe and submission overhead.

For those non-emitting chunks, the [runner](../crates/ribn-cuda/src/qwen4/runner.rs)
now requests only continuation state. After the last KV and sparse
index writes, no later layer reads the final attention result. Skip
that attention read, output projection, expert update and vocabulary
head. Earlier layers still run in full. This does not change the direct
decoder's branch/logit contract, scheduler budget or completion fence.

The [dense](#dense-continuation) and [sparse](#sparse-prefill) device
tests use this path before the final prompt chunk and matched independent
captures, including paired decode and indexed continuation. The 18-prompt
logit hash, CUDA contract and seven Gemma parity tests passed. In the 64-token
replay the first 32-row step fell from 41.85 to 39.41 ms; the emitting
second step took 39.28 versus 39.17 ms. All 16 pressure waves passed recovery
and both deadlines for every train offer. Peer gaps in the 100 ms pairs
were 10.17–10.48 ms with one lane and 47.04–47.31 ms with two.

Repeat the [four-process HTTP comparison](#q6-tensor-core-mixing) with
the same embedded CUDA module. Warm TTFT medians in ms:

| Case | Previous | History only on intermediate chunks |
| --- | ---: | ---: |
| Raw 5 | 18.33 / 18.16 | 18.22 / 18.36 |
| Raw 192 | 235.86 / 235.74 | 226.75 / 226.61 |
| Chat 42 | 61.19 / 60.92 | 59.13 / 59.07 |
| Chat 92 | 115.67 / 115.46 | 111.78 / 111.86 |
| Chat 141 | 180.72 / 180.37 | 172.92 / 173.03 |
| Chat 225 | 286.96 / 286.35 | 273.05 / 273.02 |

Chat decode was 96.43 / 96.68 versus 96.30 / 96.73 tokens/s.
External engines were not rerun.

#### Grouped expert prefill

At `dc17379`, capture the 256 byte IDs immediately after router selection
on each full 32-row chunk. Exclude instrumented runs from latency results.
Check eight distinct IDs per token and layer order: 39 routing layers on
intermediate chunks, 40 on emitting chunks. For each layer count routes
per expert, then average across layers. The 225-token [chat](#seppia-chat-comparison)
case touched 70.5 distinct experts on average, 27 of them only once.
The 192-token [raw prompt](#natural-prompt-comparison) touched 63.6.
Neither resembles repeating token 760 for 256 positions (25.1).

Replay those IDs with synthetic packed banks and Q8 activations
(MT19937 seed 314159). Time the plan and both projections with CUDA
events, not routing, activation quantization or final reduction.
Alternate variant order across five rounds, discard the first and
take the median mean time per layer. The synthetic control uses
1,024 IDs `100 + (i * 197 + i // 19) % 30000`. RTX 4090 microseconds:

| Route trace | Direct | Sort only | Tile every gate/up | Direct rerun | Hybrid both projections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat 225 | 360 | 359 | 458 | 358 | 263 |
| Raw 192 | 358 | 359 | 423 | 357 | 246 |
| Synthetic | 365 | 361 | 366 | 359 | 218 |
| Repeated | 346 | 350 | 260 | 345 | 164 |

The first tiled variant used two warps per block and reordered direct
down work. It won on repetition but lost on natural text. Sweep the
minimum tile size from two to eight. Three won on both natural traces
with both projections grouped. Grouping gate/up alone only reduced
225-token chat TTFT from 273 to 270 ms in a separate HTTP comparison.

The [production plan](../crates/ribn-cuda/kernels/qwen4.cuh) partitions
each expert into groups of eight, keeping tails of three or more on
integer tensor cores. One or two remaining routes use the direct
kernel. At most 85 tiles fit. Gate/up reads the token row; down reads
the rank-specific activation. Both scatter to the original slot before
ordered reduction. The [runner](../crates/ribn-cuda/src/qwen4/routed.rs)
reuses the output allocation for the plan without a host round trip.
Other widths and decode retain direct execution.

Gate/up and down matched the direct kernels bit for bit on 2,499
captured layer/chunk pairs and 249 synthetic patterns (`slot % k` for
k = 8–256). Run the checkpoint regression with the first shard set:

```sh
cargo test --locked --release -p ribn-cuda --features cuda --lib \
  qwen4::routed::tests::grouped_routes -- --ignored --exact
```

The current test compares every activation, down slot and reduced output
against direct windows of at most 31 rows. On the RTX 4090 all eight
expert distributions matched exactly at 32, 64, 65, 95, 128, 224, 255
and 256 rows. The standalone routed workspace uses the [histogram
plan](qwen4-execution.md#full-span-dense-fp8-and-expert-grouping) above
64 rows, reusing output scratch through 2,048 slots. This does not raise
the packed decoder capacity or the serving chunk size.

In the original 32-row qualification, independent dense and sparse
continuations, the 18-prompt logit hash, CUDA module contract and seven
Gemma parity tests passed. The 32-row runner median fell from 41.74 to
35.06 ms. All 16 pressure waves recovered all pages and met both limits
on every train offer. Peer gaps at 100 ms were 10.18–10.32 ms with one
lane and 43.01–43.33 ms with two.

[Four-process HTTP comparison](#q6-tensor-core-mixing), warm TTFT medians
in ms except the last row:

| Case | Direct | Grouped |
| --- | ---: | ---: |
| Raw 192 | 226.02 / 226.82 | 203.93 / 203.74 |
| Chat 42 | 59.15 / 59.25 | 56.20 / 56.17 |
| Chat 92 | 111.85 / 111.90 | 106.74 / 106.65 |
| Chat 141 | 173.01 / 173.17 | 161.13 / 161.14 |
| Chat 225 | 273.17 / 273.55 | 250.87 / 250.81 |
| Chat decode, tokens/s | 96.54 / 96.74 | 96.84 / 97.01 |

External engines were not rerun.

#### Prepared GDN inputs

The [execution audit](qwen4-execution.md) identified repeated Q5_K
unpacking in the model body. At load, [prepare](../crates/ribn-cuda/src/qwen4.rs)
the 30 input projections in 1,024-channel stripes. Each 768-byte
[tile](../crates/ribn-cuda/kernels/qwen4_block.cuh) spans eight channels
and four groups of 32 codes. Separate the low nibbles, fifth bits and
binary16 coefficient pairs. Keep the same four FP32 chains and sum order
for one-row DP4A and multirow MMA. No change to Q5_K token embeddings.

The encoded 19,561,755,136 bytes in earlier measurements now require
45 MiB more resident memory; see [upload accounting](../docs/resource-protocol.md#current-boundary).
The resident test loaded in 4.28 s on one run, not a cold-start comparison.
It rejected a one-byte-short allowance, checked every prepared code and
coefficient against the shard and read back the other tensors unchanged.

For the isolated comparison, use 12,288 × 2,048 matrices with MT19937
seed 314159. Fill bytes from successive draws, then replace bytes 1 and
3 per block with 24 plus a draw modulo 24. For 33 rows of Q8 groups use
a draw modulo 65,536 divided by 65,536 for each scale and a draw modulo
256 minus 128 per signed code. Rotate through 30 separate copies. Time
eight sweeps per CUDA event pair, alternating variant order over nine
rounds, discard round zero. Median per sweep fell from 1.497 to 0.656 ms
at width one and 4.601 to 2.776 ms at 32. Preparing all 30 already
device-resident inputs took 1.19 ms excluding upload. All BF16 outputs
matched at widths 1–33.

Against `7915f60`, the 32-row replay median fell from 35.93 to 33.44 ms
and single-row from 10.63 to 9.72 ms. Repeat the [grouped expert](#grouped-expert-prefill)
controls and four-process HTTP comparison. Warm medians in milliseconds
except rates:

| Case | Original | Prepared |
| --- | ---: | ---: |
| Raw 192 | 204.12 / 204.07 | 194.93 / 195.08 |
| Raw decode, tokens/s | 98.82 / 98.99 | 107.22 / 107.30 |
| Chat 42 | 56.20 / 56.26 | 54.07 / 53.97 |
| Chat 92 | 106.72 / 106.83 | 102.21 / 102.38 |
| Chat 141 | 161.37 / 161.37 | 154.57 / 154.73 |
| Chat 225 | 251.14 / 251.13 | 239.86 / 239.91 |
| Chat decode, tokens/s | 96.55 / 96.84 | 104.76 / 104.86 |

Dense and sparse continuations, grouped routes, the 18-prompt logit
hash, module contract and seven Gemma parity tests passed. All 16 waves
recovered all pages and met both limits on every train offer. At 100 ms
the peer could already be executing its final token. Instead warm each
fresh server with one peer request, then run three peer/long pairs at
0/50 ms in lane order 1, 2, 2, 1. Verify the long offer falls between
the peer's first and last tokens. Maximum peer gaps per pair were
9.29–9.36 ms with one lane and 41.80–42.62 ms with two. Mixed work
still pauses decode. External engines were not rerun.

#### Native 64-row dense FP8

**Decoder control, not a serving default.** [Seppia v0.8.0](https://github.com/sfumato-ai/seppia/blob/348968139be8211ce9c1a151b4c6069526f70e2e/src/models/qwen4/forward.cpp#L53-L78)
uses a 64-row eligibility threshold for packed dense FP8. Ribn qualifies
exactly 64 prefill rows against the earlier [numerical fixture](#two-full-gdn-chunks),
not every shape above the threshold. This is still the UD-IQ4_XS checkpoint.

[Convert](../crates/ribn-cuda/kernels/qwen4_fp8.cuh) the resident GDN tiles
or Q8 blocks and BF16 inputs to row-scaled E4M3. Keep QKV merged at 9,216
outputs. [cuBLASLt](../crates/ribn-cuda/src/qwen4/gemm.rs) uses FP32 compute,
fast accumulation off and BF16 output before and after rescaling. The six
[prepared shapes](../crates/ribn-cuda/src/qwen4/wide.rs) cover GDN input,
rates, attention input, both output projections and shared gate/up and down.
Routed experts stay packed. A 64-row dense decoder now needs 177,688,452 device
and 532,480 pinned workspace bytes, including 25,477,376 device bytes for
transient FP8 data. No second weight bank survives a projection.

Set both shard variables and point `RIBN_QWEN4_CAPTURE` directly at the
`--prompt-tokens 64` capture containing `63-prefill-logits`, final branch
rows and the three continuation steps. On the RTX 4090:

```sh
cargo test --locked --release -p ribn-cuda --features cuda --lib \
  qwen4::block::decoder::tests::wide_decoder -- --ignored --exact --nocapture
```

The final branches, mixed head and all 248,320 FP32 logits matched at
positions 63–66. The unchanged 32-row runner passed the 18-prompt hash,
dense continuation and sparse prefill controls. The packed 32+32 fixture
selects ID 6 (apostrophe); the one-shot 64-row oracle selects ID 220
(space), score 9.8125 ahead of ID 62 at 9.6875. The original mixed client
correctly rejected the space. Neither winner resolves the llama.cpp gap.

**Isolated projections.** Use the 30 captured GDN `attn-input` and `heads`
arrays and corresponding resident weights. Compare the Q5_K input and
Q8 output separately, including activation quantization and output scaling,
excluding beta/alpha and branch injection. Check FP8 input projections
against `GdnProjections::fp8_inputs` with the [Lt probe](qwen4_fp8.cu),
outputs against `attn-out`. Both FP8 modes matched. Rotate packed, transient
and preconverted order over ten rounds. Discard the first; time five sweeps
per event pair. Median ms per 30 layers at equal width 64:

| Projection | Packed | Transient FP8 | Preconverted FP8 |
| --- | ---: | ---: | ---: |
| GDN input | 6.087 | 1.827 | 1.088 |
| GDN output | 3.000 | 0.794 | 0.541 |

Preconverting both banks would retain 960 MiB of codes plus scales for
these layers alone. The decoder converts on demand instead.

**Integrated experiment.** In a disposable build change only `CHUNK` in
[runner.rs](../crates/ribn-cuda/src/qwen4/runner.rs) from 32 to 64. Use the
[four-process comparison](#prepared-gdn-inputs) with identical weights and
clients. Both builds passed all chat and natural raw text and usage checks.
Warm TTFT medians in ms except rates:

| Case | 32 | 64 |
| --- | ---: | ---: |
| Raw 192 | 195.08 / 195.17 | 155.01 / 154.69 |
| Chat 42 | 53.74 / 53.99 | 50.61 / 50.62 |
| Chat 92 | 102.36 / 102.29 | 86.66 / 86.73 |
| Chat 141 | 154.31 / 154.59 | 124.73 / 124.65 |
| Chat 225 | 239.46 / 239.92 | 195.84 / 195.88 |
| Chat decode, tokens/s | 105.27 / 104.82 | 105.05 / 105.06 |

Width changes the number of traversals and routed dispatch too. The 42-row
case never enters FP8. A single 64-row replay step took 57.56 ms versus
33.41 ms per 32-row step. For the separate 0/50 ms peer diagnostic, check
space only in the disposable wide client's long case. One-lane gaps were
9.27–9.67 ms; two-lane gaps were 61.60–66.08 ms versus 41.80–42.62 ms in
the earlier 32-row run. This is not an equivalent-output throughput ranking.
Wider pressure recovery, longer natural answers and external engines were
not tested in this comparison.

#### Expert reuse across 64 rows

At `1a7599c` only 32-row prefill uses the [grouped path](../crates/ribn-cuda/src/qwen4/routed.rs).
To isolate the effect of grouping width, hold the 512 selected IDs fixed
per layer. Count each expert separately in two halves, then across all
64 tokens. Take groups of eight followed by one group for a remainder
of 3–7 or one direct job per remaining slot for 1–2. Report the fraction
of slots grouped and mean jobs (groups plus direct slots) per 512 slots.

| Source | Layer records | Grouped, halves → whole | Jobs, halves → whole |
| --- | ---: | ---: | ---: |
| Independent 64-token synthetic prefill | 40 | 81.35% → 87.55% | 164.55 → 133.07 |
| Raw, paired narrow captures | 156 | 80.58% → 88.38% | 173.53 → 132.19 |
| Chat, paired narrow captures | 234 | 76.55% → 85.61% | 192.76 → 147.23 |
| Synthetic, paired narrow captures | 624 | 83.77% → 90.09% | 152.01 → 119.56 |
| Repeated token, paired narrow captures | 156 | 94.20% → 96.60% | 99.01 → 84.86 |

The first row uses the independent wide decoder's prefill expert IDs.
For the others, pair consecutive full chunks without overlap within each
[grouped prefill](#grouped-expert-prefill) prompt, matching layers 0–38.
Exclude unmatched chunks and the emitting-only final layer. These are
**not native wide routes**: FP8 projections can change expert selection.
The natural-text estimates justify testing one 512-slot plan against
both direct dispatch and two 256-slot plans on actual wide inputs.
Job counts do not measure latency: the current planner compares every
slot with every other slot, doubling comparisons versus two half plans.
Check rank outputs and wide logits before timing uninstrumented runs.

#### Native wide expert routes

At `d49adc3` on the RTX 4090, repeat the same prompts in a disposable
one-lane packed build with `CHUNK = 64`. Capture the BF16 MoE inputs,
eight selected IDs and FP32 mixing weights per token after router
selection, before direct dispatch. Check finite inputs, distinct IDs per
token and finite nonnegative weights in descending order summing to one
within 1e-5. Against a first run without route capture, all 72 emitted
rows of 248,320 FP32 logits matched byte for byte. This checks instrumentation,
not grouped execution. Exclude the three emitting layer-39 records from
1,173 captures for alignment with the paired narrow study.

Apply both job counts above to the **same native wide IDs**. The last
column instead compares the unordered top-eight set for each token and
layer against the archived pair of 32-row calls.

| Prompt group | Layer records | Grouped, halves → whole | Jobs, halves → whole | Sets differing from narrow |
| --- | ---: | ---: | ---: | ---: |
| Raw | 156 | 80.39% → 88.28% | 174.23 → 132.54 | 44.15% |
| Chat | 234 | 76.40% → 85.57% | 193.13 → 147.48 | 51.98% |
| Synthetic | 624 | 83.74% → 90.03% | 152.43 → 119.93 | 57.91% |
| Repeated token | 156 | 94.34% → 96.52% | 98.57 → 85.17 | 73.63% |

Whole grouping removes 23.93% of planned jobs on raw prompts and 23.64%
on chat versus grouping halves. The narrow estimates predicted aggregate
reuse well but cannot substitute for wide inputs in a correctness test.

#### Wide grouped dispatch

On the same RTX 4090, use `aefb7ca` with experimental `CHUNK = 64`.
Compare direct execution with two variants of `q4_route_plan`: one
512-thread block comparing each slot against either its own 256-slot
half (split) or all 512 slots (whole). Both share job counters across
halves and write to the original rank destinations. Leave other widths
and decode unchanged.

Repeat the native route fixtures. Across all 1,173 layer records, the
concatenated layer indices, IDs, BF16 inputs, FP32 weights, BF16 rank
activations and down outputs had the same SHA-256 in all three builds.
All 72 full logit rows matched the earlier direct control. The native
`grouped_routes` test also passed for 32 rows and both halves of 64 rows
against overlapping direct 33-row windows, including all singles and
85 tiles per half.

Remove capture hooks. Run fresh one-lane servers in direct, split, whole,
whole, split, direct order. Use `qwen4_endpoint.trial` on the two raw
prompts below and `qwen4_chat_compare.trial` on the three chat prompts,
in table order. Discard one warmup round per process. Each cell gives
the two process medians of five one-token TTFTs in ms.

| Prompt | Direct | Split | Whole |
| --- | ---: | ---: | ---: |
| Raw 108 | 103.12 / 102.69 | 92.70 / 92.22 | 92.80 / 92.85 |
| Raw 192 | 155.46 / 154.97 | 124.76 / 123.92 | 124.95 / 124.82 |
| Chat 92 | 86.92 / 86.70 | 78.78 / 78.51 | 79.98 / 79.96 |
| Chat 141 | 125.02 / 124.59 | 107.72 / 106.90 | 109.55 / 109.49 |
| Chat 225 | 196.21 / 195.79 | 168.80 / 167.81 | 170.01 / 169.66 |

In a separate pass in the same order, the 42-token count prompt with
64 outputs gave 104.75–105.34 decode tokens/s across process medians
(one warmup, three measured). This short control does not exercise wide
prefill. Choose split for 64-row expert calls: whole scheduled fewer jobs
but did not improve TTFT. This does not isolate planner cost or qualify
64-row serving, mixed traffic or a change to the 32-row default.

#### Split grouping under overlap

At `27a3dc8`, repeat the RTX 4090 release HTTP diagnostic with the default
32-row runner (N) and a disposable build changing only `CHUNK` to 64 (W).
Start fresh processes in lane order N1 W1 W2 N2 N2 W2 W1 N1. Warm each
with isolated `peer` and `long`, then run five `matched_replay.http`
pairs per process: `(0, "peer")`, `(50, "long")` in ms. Audit after each
pair, expecting space instead of apostrophe for `long` only in both wide
client checks (`qwen4_mixed` and `matched_replay`). All 40 pairs completed
and drained. The 64-token offer went out 50.07–50.18 ms after origin,
between the first and last pieces of the ten-token peer in every pair.

Times in ms over ten pairs per configuration. Report the median of each
peer's largest inter-piece gap with its range, median time from origin to
last peer piece and median long TTFT from actual send.

| Rows / lanes | Max peer gap (range) | Last peer piece | Long TTFT |
| --- | ---: | ---: | ---: |
| 32 / 1 | 9.32 (9.28–9.68) | 103.37 | 118.06 |
| 64 / 1 | 9.37 (9.28–9.49) | 103.44 | 95.42 |
| 32 / 2 | 41.84 (41.77–42.10) | 167.35 | 89.45 |
| 64 / 2 | 50.61 (50.35–53.64) | 144.84 | 57.54 |

With two lanes the wide peer finished 22.51 ms earlier but its longest
pause grew by 8.77 ms comparing medians. The shorter total time does not
establish smoother streaming. The long prompt still changes its winner
across widths, so this is not an equivalent-output speedup. Keep the
32-row default. This pair does not test cancellation or pressure recovery.

#### Fixed-history width sensitivity

At `49d98e5` on the RTX 4090, feed `qwen4_mixed.LONG` to a fresh dense
`DecoderState` per schedule. Use `enqueue_prefix` except on the last
chunk, then `enqueue` and copy all 248,320 FP32 logits at position 63.
No generated token enters any history. With 64-row workspace, the 32+32
schedule reproduced the 32-row workspace logits byte for byte. The full
wide path matched the independent `63-prefill-logits` capture exactly.
These are two arithmetic controls, not a quality oracle.

For one-shot 64, independently switch the `rows == 64` projection branches
in `block.rs` (output and GDN input including rates), `block/attention.rs`
(attention input) and `routed/moe.rs` (shared expert) to their existing
packed fallbacks. Keep routing and reduction code unchanged. Report all
maximizers and KL(32+32 ‖ candidate) in nats using FP64 normalization and
summation over the full vocabulary.

| Schedule | Transient FP8 | Top IDs | KL |
| --- | --- | --- | ---: |
| 64 single steps | None | 504 | 0.035822 |
| 4 × 16 | None | 62, 220 | 0.044423 |
| 32+32 | None | 6 | 0 |
| 63+1 | None | 220 | 0.051473 |
| 64 | None | 6 | 0.041991 |
| 64 | Output only | 13, 62 | 0.073984 |
| 64 | GDN input only | 6, 13, 220 | 0.085063 |
| 64 | Attention input only | 220 | 0.050238 |
| 64 | Shared expert only | 504 | 0.048414 |
| 64 | All four | 220 | 0.072478 |

Across all 16 one-shot combinations, only all-packed gave ID 6 a unique
lead. Its lead over 220 was just 0.0625. Attention input alone sufficed
to flip that result, but the same winner also appeared without any FP8
at 63+1. Disabling FP8 restores the top token for one schedule, not the
narrow distribution. Do not select projection precision by fitting this
fixture or attribute all chunk sensitivity to FP8.

#### Natural answers across widths

At `822a13d`, compare one-lane RTX 4090 release servers at 32 and 64 rows
on the same packed shards. Use [`chat`](qwen4_chat.py) with reasoning off,
temperature zero and a 96-token cap. Split each [fixture](qwen4_natural.json)
at `\n\nQuestion: `, dropping the `\nAnswer:` suffix and everything after it.
Send `{passage}\n\nQuestion: {question}\nAnswer in one complete sentence using only the passage.`
Use the original question and a second question per passage:

- Equipment: Explain what each of the three tag colors means.
- Workshop: Where will each workshop meet and what should participants bring?
- Delivery: When will the books arrive, why was the delivery moved, and where should volunteers avoid putting boxes?

Capture every sampled ID including stop and the full FP32 score row before
sampling in [`Runner::execute_step`](../crates/ribn-cuda/src/qwen4/runner.rs). In two further disposable runs substitute
the opposite width's saved IDs after sampling, without changing the logits.
Require the forced IDs, text, usage and finish reason to match the source.
Count each (question, preceding generated IDs) once across both histories;
repeated rows matched exactly within each width. Compare lowest-ID argmax
and FP64 KL(32 ‖ 64) over all 248,320 logits. Neither width is ground truth.

| Question | Prompt | Output tokens 32 / 64 | Distinct histories | Winner changes (zero-based positions) |
| --- | ---: | ---: | ---: | --- |
| Equipment | 87 | 12 / 12 | 12 | None |
| Equipment, all tags | 86 | 31 / 31 | 31 | None |
| Workshop | 131 | 19 / 14 | 32 | 0 |
| Workshop, all rooms | 131 | 37 / 37 | 37 | None |
| Delivery | 217 | 32 / 32 | 62 | 1, 9, 21 |
| Delivery, multi-part | 227 | 35 / 35 | 46 | 23 |

All 12 free answers stopped and included the requested facts on manual
review. Three pairs differed in wording. The largest KL (2.36091 nats)
was the workshop opening: only the narrow answer began “Based on the
passage,” and both named the garden. All five winner changes excluded
the other winner from the maximizing set. Median KL was 0.01877 on six
prompt heads and 0.00003765 on 214 continuation heads. This small screen
shows real score drift even when the facts agree. It does not establish
quality equivalence or justify changing serving width.

#### Wide HTTP pressure recovery

At `3790059` repeat the [overlap comparison](#split-grouping-under-overlap)
with the same server order, isolated warmups, width-specific answer checks
and three request slots. In a disposable client set `qwen4_mixed.TRANSITIONS[:]`
to peer, long, cancel, survivor and replacement at 0, 50, 600, 630 and
685 ms. For each `replay_schedule` run `matched_replay.http` and `report`
with the actual lane count and `request_spec` list. Keep the 24-offer train
starting at 3,200 ms with long indices 2, 7, 12, 17 and 22 (zero-based).
Use 100, 80, 60 ms spacing per process, reversing on the second pass.

All 24 waves overlapped peer and long. The survivor was sent before the
five-piece disconnect and the replacement after it but before survivor
completion. Both completed. Every wave recorded one cancellation and
returned all 1,330 logical pages per lane with no pending frees or active
or waiting requests. This checks logical recovery, not device memory usage.

Cells give **completed / long completed** per train (24 / 5 offered).
Both passes agreed except where shown. Every completion met the 1,000 ms
planned-arrival deadline and 250 ms gap limit. Missing offers were HTTP
503 request-slot rejections.

| Rows / lanes | 100 ms | 80 ms | 60 ms |
| --- | ---: | ---: | ---: |
| 32 / 1 | 24 / 5 | 22 / 4 | 17 / 2 |
| 64 / 1 | 24 / 5 | 23 / 5 | 17 / 1 then 17 / 2 |
| 32 / 2 | 24 / 5 | 24 / 5 | 20 / 5 |
| 64 / 2 | 24 / 5 | 24 / 5 | 20 / 3 |

At 60 ms both wide two-lane runs rejected indices 7, 12, 16 and 23.
Both narrow runs rejected only short requests. Equal completion totals
hide the change in admitted work. This periodic train does not establish
systematic bias, and the synthetic long answers differ by width. Keep
32 rows and one lane by default; no admission policy change.

#### Fixed arrivals

The following measurements used the earlier 32-token aggregate budget.
On the same RTX 4090, release CUDA, 2026-12-16, run the [short control's
server](#raw-http-completions) with `--max-requests 3` and explicit
`--max-concurrency 1`, then restart with `2`. Warm each with the short
trial and one isolated 64-token fixture (one output). Run
`python3 benchmarks/qwen4_mixed.py` three times per process, allowing one
second idle after each wave. Keep both JSON records per wave. The client
requires the isolated outputs, usage and stream termination, except for
the deliberate disconnect. Only admission-slot HTTP 503s count as rejections.

- At 0 and 200 ms send the five-token control and the 64-token prompt.
  At 1,600 ms send a 128-output request, closing after five pieces. Send
  a survivor at 1,790 ms and a replacement at 2,100 ms. Verify arrival
  order, cancellation count and logical drain.
- At 3,200 ms start 24 offers 300 ms apart. Every fifth starting with the
  third is the 64-token prompt; the others request ten output tokens on
  the short control. Dispatch lag stayed below 0.4 ms. Count a completion
  as useful only within 1,000 ms **from planned arrival**, with no piece
  gap over 250 ms. These are diagnostic thresholds, not a service guarantee.
  Rates include drain through the last response, excluding the five
  transition requests. Counts are totals across three trains; rates and
  elapsed times are medians, gaps are maxima.

| After fix | One lane | Two lanes |
| --- | ---: | ---: |
| Completed / rejected out of 72 | 45 / 27 | 48 / 24 |
| Useful completions / useful requests per second | 6 / 0.244 | 15 / 0.629 |
| Completed long prompts in trains | 6 | 12 |
| Output tokens/s | 16.09 | 15.60 |
| Worst train gap | 43.7 ms | 161.6 ms |
| Ongoing stream gap when long prompt joins | 43.6 ms | 43.7 ms |
| Joining prompt elapsed | 1,102 ms | 1,103 ms |
| Survivor / replacement elapsed | 658 / 857 ms | 772 / 637 ms |

The two-lane join gap fell from 433.3 ms before the fix, but the joining
prompt waited about 89 ms longer. All admitted results matched after the
fix. The arms admitted different work: two lanes completed more one-token
outputs. Do not infer a general throughput win. Keep one lane by default.

Per-process GPU memory sampled with `nvidia-smi` every 100 ms was 19,274
MiB after warmup in both arms. One second after each drain it was 19,274
MiB for one lane and 19,338 MiB for two, unchanged across all three drains
and a final short request. All logical pages returned with none pending.
The second history stays resident by design. This is bounded reuse under
admission pressure, not proof of physical release, long-run stability or
recovery from device OOM.

### Hybrid continuation state

Run the CPU checks without model files:

```sh
cargo test -p ribn-models --locked --lib --test qwen4_decode --test qwen4_prefill
```

Synthetic rows check GDN decay after a split, PLE history through EOS
and a failed update, and attention with 255–257 and 2,047–2,049 visible
tokens. At 2,052 tokens a failed selection must leave the partial block
available for retry. These checks exercise history and selection rules,
not CUDA kernel parity.

The inventory's `seppia_fp8_state_model` uses the pinned headers and
[Seppia's layout](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/arch.h#L79-L149).
It models one fresh sequence with elastic FP8 KV, no drafter and a
`--context` ceiling (default 262144). These are computed payload sizes,
not measured placement, peak VRAM or a Ribn admission policy.

- **Fixed live state:** 62,914,560 bytes of FP32 GDN matrices, 2,949,120 of
  GDN convolution history, 294,912 of PLE convolution history and 20,480 of
  uncompressed index tails. The [device checkpoint](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/qwen4.cpp#L581-L618)
  holds another copy plus one FP32 logit row (248,320 outputs). It does not
  duplicate all KV. Restoring a prefix also needs the matching history and
  positions, including two previous tokens for trigram lookup.
- **Growing state:** ten attention layers × two KV heads × (256 K + 256 V)
  [FP8 bytes](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/include/seppia/kv.h#L65-L74)
  per token, plus ten 128-byte index keys per four-token block, rounded up.
  [Growth](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/qwen4.cpp#L949-L970)
  starts at up to 16,384 tokens and advances in 8,192-token steps.
- **Read budget:** [selection](https://github.com/sfumato-ai/seppia/blob/cc104b51f6cabe5180c8434df74a84635dafb7df/src/models/qwen4/forward.cpp#L995-L1014)
  uses a 2,048-token budget, or 512 four-token blocks. This limits reads,
  not storage. Sparse execution starts at 2,049, but the selector only
  scores **complete** blocks. At 2,049 the partial block is raw tail;
  candidate 513 appears at 2,052. A capacity reservation
  rounded up to a whole entry is not permission to score it. Separately test 16,384 vs 16,385 for growth.

| Processed tokens | Growth target | KV + index pool (MiB) | Including fixed state and checkpoint (MiB) |
| ---: | ---: | ---: | ---: |
| 2,048 or 2,049 | 16,384 | 165 | 292.17 |
| 16,385 | 24,576 | 247.5 | 374.67 |
| 65,536 | 65,536 | 660 | 787.17 |
| 131,072 | 131,072 | 1,320 | 1,447.17 |
| 262,144 | 262,144 | 2,640 | 2,767.17 |

With the 18.22 GiB packed placement above, the last row gives a **20.92 GiB
subtotal**. The remaining nominal 3.08 GiB on a 24 GiB card must not be
treated as available capacity: allocator rounding, repacking, scratch, fixed
I/O, runtime and other consumers are excluded. Measure these before adding
concurrency or a drafter.

## First qualification slice

1. **Pin an executable reference before making a backend choice.** Check the local reference above or llama.cpp
   at a pinned revision and record the GGUF hash, lazy PLE/offload settings,
   bounded context and slot count, and measured host/device peaks, including load.
   Start with text-only at short context and no MTP; retain unsupported startup or
   capacity failures. Recheck what can actually run before adding vLLM/SGLang arms.
2. **Match IDs before timing.** Use the pinned Qwen processor to establish token
   IDs, structural markers and literal-marker handling, reasoning settings, and
   stop IDs. The [Jinja compatibility path](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)
   can render the same text with different IDs. Compare raw-ID histories and
   teacher-forced logits before free generation; test prompt splits, continuation,
   slot reuse, and the sparse indexer's transition beyond its selected-token budget.
   Report precision or tokenizer mismatches rather than ranking them as equal work.
3. **Integrate the smallest verified execution slice.** Compare a prepared vendor
   forward and native lowering where feasible. Keep one Rust owner of admission,
   scheduling, cancellation, delivery and retirement. Model-local code owns
   processor semantics and the backend owns physical buffers and completion
   evidence. A vendor return alone is not settlement. Keep vision, million-token
   context and speculative decoding out of the first gate.
4. **Rank only matched endpoint work.** Use the [audited runner](README.md#audited-endpoint-runner)
   with pinned output, usage, finish semantics and admission; run repeated arrival
   sweeps, live decode-peer gaps, memory pressure, post-submit cancellation and
   recovery. Match the measured power conditions without changing user settings.
   Require goodput gains without quality or peer-latency regressions before
   selecting a path. A GGUF result and a different-precision datacenter run are
   separate comparisons, not a head-to-head speed ratio.
