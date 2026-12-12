# Qwen4-35B-A3B qualification

Qwen4-35B-A3B is Ribn's lead integration workload, not a supported model yet.
This records artifact and component checks, not a full inference run. The first target is bounded,
text-only inference without speculation. Keep Qwen3.8 and Gemma 4 as separate
regression workloads. The [roadmap](../docs/roadmap.md#current-execution-order)
owns priority and the [model-local gate](../docs/roadmap.md#4e-model-local-integration-and-composition)
owns acceptance.

## Release snapshot (2026-12-04)

| Reference | Revision and relevance |
| --- | --- |
| [Qwen weights, processor and model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | `849378c8db0d4537b7c6731738147378729d8920`; BF16 SafeTensors, processor and token-ID reference. |
| [ggml-org GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/139730111990ae9f6dee8c4660d15a3b7a127c95) | `139730111990ae9f6dee8c4660d15a3b7a127c95`; `Qwen4-35B-A3B-Q4_K_M.gguf` is 36,007,915,136 bytes. Hub LFS SHA-256: `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`. Candidate for a matched llama.cpp comparison, not yet downloaded or run for this gate. |

The [released config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)
is `qwen4_moe` (`qwen4_moe_text`), not the `qwen35` GGUF architecture
accepted by the retired Qwen loader. The current server has no Qwen loader.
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
leaves **18.22 GiB**. These are placement scenarios, not allocation totals.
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

### Hybrid continuation state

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
