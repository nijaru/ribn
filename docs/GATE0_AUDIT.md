# Gate 0 Audit: Pre-Rewrite Baseline, Metal Trace & Salvage Inventory

> Historical evidence only. Commands and feature names refer to the recorded
> revisions. Use the [verification guide](README.md#verification) for current gates.

**Audited commit:** `6ec66052a12ec98275366438c3bf3951724acbf2` (`main`)  
**Date:** 2026-12-08  
**Hardware:** Apple M3 Max (40-core GPU, Metal 4, 128 GiB unified memory), macOS 26.7.3 (`25G342`)  
**Model:** `google/gemma-4-E4B-it` BF16 SafeTensors (`snapshots/ee0ef6023621cff504d758262d4e04895a5af4a2`)  
**Dataset:** Frozen 128-prompt SQuAD v1.1 QA suite (`dev-v1.1.json` + `cases.json`), greedy (`temperature=0`, `seed=42`), `max_tokens=64`, EOS enabled.

---

## 1. M3 Max Gemma 4 E4B Hard Performance Baselines (`ribn-metal` v2 Must Match or Beat)

### 1.1 128-Prompt Serving Benchmark (Measured on `6ec66052`, `ribn serve --features metal`)

Workload totals across all 128 prompts (identical to the 2026-12-01 `llama.cpp` comparison in `AUDIT.md`):
- **Prompt tokens:** 26,421 total (`min=75`, `median=181`, `max=581`)
- **Generated tokens:** 1,224 total (`min=2`, `median=7`, `max=64`)
- **ITL samples (multi-token completions):** 969 intervals

| Metric | `c1` (batch size 1) | `c4` (concurrency 4) | Reference `llama.cpp` (`6050b46`, 2026-12-01) |
|---|---:|---:|---:|
| Cold start to `/v1/models` ready | 4.191 s (cold page cache) | 2.628 s (warm page cache) | — |
| Total 128-prompt drain window | **48.113 s** | **23.520 s** | `c1`: 91.773 s / `c4`: 53.938–55.668 s |
| Output throughput (tok/s) | **25.44 tok/s** | **52.04 tok/s** | `c1`: 13.34 tok/s / `c4`: 21.99–22.69 tok/s |
| Total throughput (prompt+gen tok/s) | **574.58 tok/s** | **1,175.41 tok/s** | `c1`: 301.2 tok/s / `c4`: 496.6–512.5 tok/s |
| TTFT p50 / p95 / p99 | **104.04 / 158.66 / 277.57 ms** | **235.04 / 401.58 / 551.39 ms** | — |
| ITL p50 / p95 / p99 | **31.02 / 31.92 / 32.74 ms** | **33.68 / 149.34 / 228.56 ms** | — |
| Peak RSS (`ps` / `rusage`) | **16,518.4 / 16,518.5 MiB** | **16,533.6 / 16,533.7 MiB** | — |

Notes:
- `6ec66052` is faster than the earlier `0321de6` measurement (`48.113 s` vs `61.013 s` at `c1`; `23.520 s` vs `31.795–35.780 s` at `c4`) due to fused dual-GEMV/GeGLU kernels and `last_kv_owner` prefill tail pruning landed between those revisions.
- Under `c4`, p95/p99 ITL degrades from `33.68 ms` to `149.34 / 228.56 ms` because unchunked/coarse prefill rows share the synchronous single-command forward with active decode rows. `ribn-core` v2's strict chunked-prefill token budget (`max_tokens_per_step`) must preserve or beat `c4` throughput while flattening `c4` p99 ITL.

### 1.2 Xcode Metal System Trace (`xctrace`) — 1 Decode Step Attribution

Captured via `xctrace record --template 'Metal System Trace' --launch -- target/release/ribn serve ...` on `google/gemma-4-E4B-it` BF16 (2 warmup steps + 1 traced 24-token greedy generation = 26 forward steps: 2 prefills + 24 decode steps).

- **`MTLCommandBuffer`s committed per decode step:** **1** (`26` command buffers across `26` forward steps; `metal-application-command-buffer-submissions` = 26).
- **`MTLComputeCommandEncoder`s created per decode step:** **1** (`26` compute encoders across `26` forward steps; `metal-application-encoders-list` = 26, all on thread `ribn-execution`).
- **Observed step timing breakdown (steady-state `M=1` decode, steps 3–25):**
  - Host CPU encoding (`CommandBufferSubmission` / `Compute Command 0`): median **~385 µs** (`281 µs` – `1.06 ms`)
  - Driver submit-to-GPU-start latency: median **~300 µs** (`245 µs` – `555 µs`)
  - GPU active Compute duration (`metal-gpu-intervals`): median **29.52 ms** (`min 28.83 ms`, `max 30.10 ms`) — ~33.9 tok/s raw GPU decode rate
  - Inter-step GPU idle gap (synchronous `wait_until_completed` + scheduler + next encode + submit): median **0.868 ms** (`0.706 ms` – `1.797 ms`), yielding **~97.1% GPU active utilization** on `M=1` decode.

### 1.3 Kernel Fusion, Dispatch Count & Prefill Pruning (`crates/gemma4/src/metal/modelwide.rs`, `crates/metal/src/bf16_fast.metal`)

For Gemma 4 E4B (`42` layers: `35` sliding window `w=512, head_dim=256`, `7` full attention `head_dim=512`, `18` KV-shared tail layers -> `24` KV-owner layers; `hidden=2560`, `intermediate=10240`, `ple_dim=256`, `vocab=262144`):

- **Total compute dispatches inside the single encoder (`M=1` decode):** **560** (`4` prologue + `24 × 14` KV-owner layers + `18 × 12` KV-shared layers + `4` epilogue).
- **Fused kernels responsible for the M3 Max win:**
  1. **Single-encoder whole-model execution:** Zero inter-layer command buffer splits and zero host waits between layers.
  2. **Fused PLE combine + norm + transpose:** `fast_bf16_ple_combine_transpose` computes per-layer inputs once for all 42 layers.
  3. **Fused dual K+V GEMV (`M=1`):** `fast_bf16_dual_gemv_m1` reads normalized hidden state once to produce both K and V.
  4. **Fused K/V RMSNorm + RoPE + paged KV scatter write:** `fast_bf16_kv_norm_rope_write` normalizes K and V, applies split-half/proportional RoPE to K, and writes directly into the paged KV pool (`PAGE_TOKENS=16`).
  5. **Fused Q RMSNorm + RoPE:** `fast_bf16_q_norm_rope`.
  6. **Batched online-softmax paged FlashAttention:** `fast_bf16_flash_attn` (4 SIMD groups / 128 threads per `(row, head)`, supports both sliding window and full attention).
  7. **Fused post-attention RMSNorm + residual add + pre-FFN RMSNorm:** `fast_bf16_post_norm_add_pre_norm`.
  8. **Fused Gate+Up dual GEMV + GeGLU LUT (`M=1`):** `fast_bf16_gate_up_geglu_m1` (falls back to 2× linear + `fast_bf16_geglu_table` for `M > 1`).
  9. **Fused PLE Gate GEMV + GeGLU multiply (`M=1`):** `fast_bf16_linear_geglu_m1`.
  10. **Fused post-FFN / post-PLE RMSNorm + residual add (+ optional layer scalar):** `fast_bf16_rms_norm_residual_add_scale`.
  11. **Fused row gather + final RMSNorm:** `fast_bf16_gather_rows_rms`.
  12. **Fused 2-stage on-device softcap + argmax:** `fast_bf16_softcap_argmax_stage1` + `stage2` (eliminates 512 KiB full-vocab logit D2H readback for greedy rows).
  13. **Exact `last_kv_owner` prefill tail pruning:** After layer 23 (`last_kv_owner`) writes its KV cache, intermediate prefill chunks (`out_rows == 0`) stop early and final prefill chunks prune hidden states to only `out_rows` logit-producing rows across the 18 KV-shared tail layers (~43% of layers skipped for prompt tokens). This is a primary driver of the ~69% pre-first-content time reduction vs `llama.cpp` observed in `AUDIT.md`.
  14. **Adaptive GEMV/GEMM dispatch:** Coalesced SIMD-group GEMV (`m1`/`m2`/`m4`/`m8`) for decode batches (`M <= 8`) and tiled `simdgroup_matrix` GEMM (`m32`) for prefill (`M > 8`).

### 1.4 Exact Weight & KV Cache Memory Layouts

- **Weight layout (`crates/gemma4/src/metal/modelwide/weight_plan.rs`, `crates/metal/src/bf16/loading.rs`):**
  - BF16 (benchmarked baseline): row-major `[out_features, in_features]` contiguous `u16` (`bfloat16`) in `MTLResourceStorageModeShared` buffers, one Metal buffer per parameter, matching SafeTensors byte layout directly (no weight repack/transpose at startup).
  - Optional Q4/Q8 affine group-64 (`METAL_QUANT_GROUP_SIZE = 64`): packed `u32` weights (`[rows, cols/8]` Q4, `[rows, cols/4]` Q8) + per-group BF16 scales and biases (`[rows, cols/64]`).
- **KV cache layout (`crates/gemma4/src/metal/modelwide/kv_backing.rs`, `crates/metal/src/bf16_fast.metal`):**
  - Allocated only for KV-owner layers (`24` owners on Gemma 4 E4B; `18` shared-tail layers allocate zero KV memory).
  - Separate `keys` and `values` `MTLResourceStorageModeShared` BF16 buffers per owner layer, layout `[phys_block, kv_head, 16, head_dim]`.
  - Flat `u32` block table `[slot, max_pages] -> phys_block` (`page_idx = pos >> 4`, `page_off = pos & 15`).
  - Limitation to fix in v2: `OwnerKv` always allocates both `keys` and `values` (no `unified_k_as_v` optimization for Gemma 4 26B/31B global layers) and allocates per-layer Metal buffers rather than slicing a single contiguous `PageArena`.

---

## 2. Salvage vs. Discard Inventory (Current 16-Crate Workspace)

### 2.1 Port as Pure Utilities (Clean & Decoupled)
- **Incremental UTF-8 & stop-string streaming (`crates/text/src/stream.rs`, `crates/gemma4/src/text_decode.rs`):** `StopMatcher` (bounded max 4 stop sequences / 256 bytes, withholding ambiguous suffixes and flushing at terminal boundaries) and incremental UTF-8 / byte-fallback flushing logic -> port cleanly into `ribn-core::text`.
- **HF hub / cache path confinement (`crates/hf/src/lib.rs`, `shared_blobs.rs`):** Safe local package/snapshot/blob path confinement (`models--*/snapshots/*`, `blobs/`, Xet shared blobs) -> port cleanly into `ribn-core::weights` (or a dedicated module) without pulling model semantics.
- **SafeTensors header validation & descriptor-backed readers (`crates/safetensors/src/{lib,index,reader}.rs`):** Bounded header validation (`<= 100 MB`), zero-copy/descriptor-backed reads -> port behind `TensorProvider` in `ribn-core::weights`.

### 2.2 Preserve as Behavioral Invariants
- Single-worker scheduling loop with deterministic state transitions and zero cross-request channel contention in the hot step loop.
- Bounded owned output streams with explicit drop/cancellation cleanup (cancelling a client immediately releases scheduler/KV resources once in-flight step fences retire).
- Strict separation between autoregressive (AR) token serving and future non-AR (`embeddings`/`rerank`) batching via upfront `DeviceBudget` reservation (`AtomicUsize`).
- Validation-before-commit and discard-before-reuse semantics (upgraded in v2 to fence-gated deferred reclamation in `PageArena`).

### 2.3 Discard Completely on `v2-clean-slate`
- Old 16-crate workspace topology (`crates/{batch,bert,cli,core,foundation,gemma4,gguf,hf,inkling2,metal,nvidia,qwen,runtime,safetensors,server,text}`), including transitional `engine-core` row/state shims.
- `engine-gemma4` serial BF16 fallback, experimental MPSGraph FFN path, greedy-only device argmax coupling, and per-layer KV buffer allocations.
- Experimental CUDA GGUF path (`engine-gguf` / `engine-qwen` GGUF loader) — v2 is SafeTensors-native with per-tensor `WeightFormat`.
- Any scheduler or KV-pool abstraction assuming `layer_id == kv_slot_id`, 1-token-per-step decode, unsalted global prefix sharing, or synchronous immediate page reuse without fence retirement.
- Historical v1 workspace remains preserved in git history on `main`.
