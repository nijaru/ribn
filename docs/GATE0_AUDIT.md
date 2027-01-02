# Historical Metal baseline and execution audit

These measurements predate the workspace rewrite. Commands, paths and
feature names refer to the recorded revisions. See the [verification
guide](README.md#verification) for current gates.

**Audited commit:** `ba7f275b220cc5eeb1ac2ce605a25dbfee037509` (`main`)\
**Date:** 2026-12-08
**Hardware:** Apple M3 Max (40-core GPU, Metal 4, 128 GiB unified memory), macOS 26.7.3 (`25G342`)
**Model:** `google/gemma-4-E4B-it` BF16 SafeTensors (`snapshots/ee0ef6023621cff504d758262d4e04895a5af4a2`)
**Dataset:** Frozen 128-prompt SQuAD v1.1 QA suite (`dev-v1.1.json` + `cases.json`), greedy (`temperature=0`, `seed=42`), `max_tokens=64`, EOS enabled.

---

## M3 Max Gemma 4 E4B at ba7f275b

### 128-Prompt Serving Benchmark (Measured on `ba7f275b`, `ribn serve --features metal`)

Workload totals across all 128 prompts (identical to the 2026-12-01 `llama.cpp` comparison below):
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
- `ba7f275b` is faster than the earlier `6198704` measurement (`48.113 s` vs `61.013 s` at `c1`; `23.520 s` vs `31.795–35.780 s` at `c4`) due to fused dual-GEMV/GeGLU kernels and `last_kv_owner` prefill tail pruning landed between those revisions.
- Under `c4`, p95/p99 ITL degrades from `33.68 ms` to `149.34 / 228.56 ms` because unchunked/coarse prefill rows share the synchronous single-command forward with active decode rows. `ribn-core` v2's strict chunked-prefill token budget (`max_tokens_per_step`) must preserve or beat `c4` throughput while flattening `c4` p99 ITL.

### Xcode Metal System Trace (`xctrace`) — 1 Decode Step Attribution

Captured via `xctrace record --template 'Metal System Trace' --launch -- target/release/ribn serve ...` on `google/gemma-4-E4B-it` BF16 (2 warmup steps + 1 traced 24-token greedy generation = 26 forward steps: 2 prefills + 24 decode steps).

- **`MTLCommandBuffer`s committed per decode step:** **1** (`26` command buffers across `26` forward steps; `metal-application-command-buffer-submissions` = 26).
- **`MTLComputeCommandEncoder`s created per decode step:** **1** (`26` compute encoders across `26` forward steps; `metal-application-encoders-list` = 26, all on thread `ribn-execution`).
- **Observed step timing breakdown (steady-state `M=1` decode, steps 3–25):**
  - Host CPU encoding (`CommandBufferSubmission` / `Compute Command 0`): median **~385 µs** (`281 µs` – `1.06 ms`)
  - Driver submit-to-GPU-start latency: median **~300 µs** (`245 µs` – `555 µs`)
  - GPU active Compute duration (`metal-gpu-intervals`): median **29.52 ms** (`min 28.83 ms`, `max 30.10 ms`) — ~33.9 tok/s raw GPU decode rate
  - Inter-step GPU idle gap (synchronous `wait_until_completed` + scheduler + next encode + submit): median **0.868 ms** (`0.706 ms` – `1.797 ms`), yielding **~97.1% GPU active utilization** on `M=1` decode.

### Kernel Fusion, Dispatch Count & Prefill Pruning (`crates/gemma4/src/metal/modelwide.rs`, `crates/metal/src/bf16_fast.metal`)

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
  13. **Exact `last_kv_owner` prefill tail pruning:** After layer 23 (`last_kv_owner`) writes its KV cache, intermediate prefill chunks (`out_rows == 0`) stop early and final prefill chunks prune hidden states to only `out_rows` logit-producing rows across the 18 KV-shared tail layers (~43% of layers skipped for prompt tokens). The client comparison below does not isolate the contribution of pruning.
  14. **Adaptive GEMV/GEMM dispatch:** Coalesced SIMD-group GEMV (`m1`/`m2`/`m4`/`m8`) for decode batches (`M <= 8`) and tiled `simdgroup_matrix` GEMM (`m32`) for prefill (`M > 8`).

### Exact Weight & KV Cache Memory Layouts

- **Weight layout (`crates/gemma4/src/metal/modelwide/weight_plan.rs`, `crates/metal/src/bf16/loading.rs`):**
  - BF16 (benchmarked baseline): row-major `[out_features, in_features]` contiguous `u16` (`bfloat16`) in `MTLResourceStorageModeShared` buffers, one Metal buffer per parameter, matching SafeTensors byte layout directly (no weight repack/transpose at startup).
  - Optional Q4/Q8 affine group-64 (`METAL_QUANT_GROUP_SIZE = 64`): packed `u32` weights (`[rows, cols/8]` Q4, `[rows, cols/4]` Q8) + per-group BF16 scales and biases (`[rows, cols/64]`).
- **KV cache layout (`crates/gemma4/src/metal/modelwide/kv_backing.rs`, `crates/metal/src/bf16_fast.metal`):**
  - Allocated only for KV-owner layers (`24` owners on Gemma 4 E4B; `18` shared-tail layers allocate zero KV memory).
  - Separate `keys` and `values` `MTLResourceStorageModeShared` BF16 buffers per owner layer, layout `[phys_block, kv_head, 16, head_dim]`.
  - Flat `u32` block table `[slot, max_pages] -> phys_block` (`page_idx = pos >> 4`, `page_off = pos & 15`).
  - At this revision, `OwnerKv` always allocates both `keys` and `values` (no `unified_k_as_v` optimization for Gemma 4 26B/31B global layers) and allocates per-layer Metal buffers rather than slicing a single contiguous `PageArena`.

---

## Earlier comparison: what accounts for 30.76 seconds?

The [matched benchmark](../benchmarks/gemma4-metal-baseline.md#matched-gemma-e4b-bf16-versus-llamacpp-on-metal-2026-12-01) compared **Ribn `6198704`**, not the later trace revision, against **llama.cpp `6050b46`**. One M3 Max, one warmed server at a time, 128 frozen SQuAD prompts, identical input IDs after handling BOS, greedy streaming completions, EOS enabled, cap 64. The source checkpoint was Gemma E4B BF16; the files were SafeTensors and converted BF16 GGUF, not identical layouts. llama.cpp used Metal offload, unified KV, BF16 K/V and flash attention on. Both cached prompts. Neither the number of physically evaluated prefix tokens nor internal arithmetic was matched by the answer check.

| Finite drain | Ribn | llama.cpp | Rate ratio (llama time / Ribn time) |
|---|---:|---:|---:|
| c1, Ribn first | 61.013 s | 91.773 s | 1.504× |
| c4, llama.cpp first | 35.780 s | 55.668 s | 1.556× |
| c4, Ribn first | 31.795 s | 53.938 s | 1.696× |

I rechecked the six retained `raw.jsonl` files under `benchmarks/results/qualification/gemma4-llama-metal/20261201T005555Z/` (local, not required to read the tracked benchmark). In each pair all 128 IDs, visible answers, finishes and usage records matched. Each arm served 26,421 input and 1,224 output tokens. The timed window starts with the first client request and ends at the last `[DONE]` receipt; **this is not a 1.5× measurement of the decode kernel**, of cold start, or of p99 ITL goodput.

At c1 requests do not overlap. The client clocks give the following additive attribution; positive differences are time saved by Ribn. At c4 the request clocks overlap and this subtraction would double count.

| Disjoint client interval, summed across c1 | Ribn (s) | llama.cpp (s) | Difference (s) |
|---|---:|---:|---:|
| Request start → first visible content | 22.934 | 44.162 | 21.228 |
| First → last visible content | 33.652 | 42.076 | 8.424 |
| Last content → `[DONE]` | 4.387 | 5.477 | 1.090 |
| Between one `[DONE]` and the next request start | 0.040 | 0.058 | 0.018 |
| **Total** | **61.013** | **91.773** | **30.760** |

To reproduce: sort each c1 file by `start_perf_ns`; assert each start follows the preceding start plus `result.clock_ns.done_receipt`. Sum `first_content`, `last_content - first_content`, and `done_receipt - last_content` from `result.clock_ns`; the remainder of the window is the between-request interval. Divide ns by 1e9. About 69% of the difference predates first visible content. That interval includes input processing, cache lookup, scheduling, prefill, first-token work and delivery; it is **not** GPU prefill time.

**What the test rules out:** Ribn did not get this number by omitting batching or paging. The selected Metal forward batches real rows, addresses a shared 16-token page pool, runs fused model kernels in one command buffer per physical forward, and computes a greedy winner on device. It still waits for that command to finish before reading the result. Stochastic sampling was not exercised by *either* arm. On eligible Ribn requests it is a different path, with host sampling from logits; no stochastic speedup follows. The one unpaired llama.cpp c4 default-KV/flash run drained in 49.79 s, so even the incumbent configuration matters. At the faster planned arrival rate **both** engines scored zero joint deadline passes; see the [arrival gate](../benchmarks/gemma4-metal-baseline.md#planned-arrival-gemma-e4b-bf16-versus-llamacpp-2026-12-01).

**Still unknown:** relative kernel execution, host encode/dispatch, queue idle time, and cache savings. Neither client's SSE timestamps nor the older Ribn-only 256-command legacy Metal profile distinguishes these causes on the two compared paths. To close this item, replay both pinned servers and the same prompts in opposite orders, first untraced to reproduce signatures and drain, then under Metal System Trace. Correlate request/physical-step IDs, actual rows, evaluated vs reused tokens, command enqueue/start/end, host waits and output timestamps. Compare *unions* of GPU intervals and exposed gaps on the critical path; do not add host wait to the GPU work it encloses. Use explicit cache-cold vs warm and identical sampling arms to test feature costs. Report profiler perturbation and unresolved intervals; a missing kernel boundary is not a measured dispatch cost.

## Wait and allocation inventory

At `8fab8ff35` (2026-12-07). This is a **static call-site inventory**, grouped so that one shared wait is not counted once per wrapper. Frequencies are conditions in the code, not observed stall durations. A page ID is not a device allocation; a preallocated vector does not allocate on every `push`; an event query, stream-to-stream dependency, GPU threadgroup barrier, CPU queue wait and host wait for the device are five different operations.

### Gemma on Metal

| Where / when | Host–device boundary | Allocation or copy |
|---|---|---|
| Native package load (`text/src/gemma_load.rs`; `gemma4/src/metal/modelwide/{weight_plan,execution_backing,resident_backing,kv_backing,batch_scratch}.rs`) | Preparation, before serving | Weights, pipelines, batch scratch, page-table buffers and K/V per *owner* layer are materialized up front. Shared-tail layers do not own another K/V pair. Windowed attention still uses the common logical block row, not an independently evictable sliding ring. |
| Every native forward (`gemma4/src/paged_executor.rs:417–635`; `metal/modelwide.rs::step_packed`, `encode_and_submit`; `engine-metal`'s `bf16/submission.rs:25–38`) | Executor `submit` records the offer; **`poll` executes it**. One `commit` + `wait_until_completed` per packed forward, including state-only prefill, under the execution owner. No host wait between layers. | Fresh bound rows, decisions, packed item vector, rollback lengths, completions and singleton token vectors on emitting rows. New Metal command buffer and encoder. Reused host staging and resident tensor buffers; live block-table rows rewritten in shared memory. Greedy winner is borrowed after completion. Stochastic rows use host logits and the candidate/probability vectors in `runtime/src/sampling.rs`. |
| Admission / page transitions (`modelwide.rs::allocate_slot_with_prefix`, `commit_packed`; `foundation/src/kv_pool.rs:195–365`) | No independent device wait here: current reuse depends on the completed forward. Not a deferred-free implementation for two in-flight steps. | Prefix lookup allocates a pinned-ID list, slot retains token history, block-ID vector grows, hash maps and the leaf eviction tree insert/remove entries. Rollback collects drained blocks. The key is `(parent node, exact token array)` in one pool; lookup leaves at least one token for logits. Logical allocation/pinning does not allocate another Metal buffer. |
| Serial BF16 fallback (`gemma4/src/{metal.rs,metal/attention.rs,executor/batch.rs}`; `metal/src/bf16/{loading,projection,attention,rotary}.rs`, `projection/{attention,ffn}.rs`) | Each submitted component or fused chain uses the same blocking native submit. `Gemma4MetalDecoder::step` and `project_attention` cross the host boundary repeatedly per layer, unlike the native model-wide path. | Per-step rollback and PLE/position vectors; per-layer projections, RoPE uploads, norm/FFN/PLE intermediates and output buffers. Host KV grows; attention stages Q and the donor K/V history into new buffers even for sliding consumers. `bits()` copies shared data to owned host vectors. Non-emitting serial Metal prefill computes then discards logits. |
| Experimental MPSGraph FFN (`metal/src/{bf16/graph.rs,ffn_graph.m:350–402}`) | Async SDK invocation followed by a host semaphore wait for the terminal callback when needed; timeout/failure retains the flight. Adjacent native calls still wait. | Per-run feed/result arrays, tensor wrappers, descriptor, completion object and semaphore. Not the path timed against llama.cpp. |

### Qwen and Gemma on CUDA

| Where / when | Host–device boundary | Allocation or copy |
|---|---|---|
| Ordinary Qwen submit/poll (`qwen/src/execution.rs:242–415`; `nvidia/src/{adapter,serving,submissions}.rs`) | `submit_batch` enqueues work and records a terminal event. `poll_batch` queries it. Each emitting row copies a device winner to a leased pinned `u32` slot; `read_pinned_output` calls `as_slice()` **after** the terminal event. The pinned-slice accessor synchronizes its event; this is not evidence it waits for unfinished model work. No full-vocabulary D2H on this path. | Segment/item/state/lease/key/member and result vectors, pending batch metadata, one event per submit, per-row token outputs. `engine-core::ExecutionBatch::new` and `ExecutionBatchEvent::new` build uniqueness sets. Pinned slots and device argmax output are prepared/reused. |
| Qwen first use, chunk and layer (`nvidia/src/{state,decode}.rs`, `decode/member_state.rs`, `serving/packed_prefill.rs`) | First use materializes K/V + recurrent state for a reserved reach, including an identity-page-table upload. Batched/chunk `upload_tokens` sends token IDs and positions from pageable host storage. Such copies can block in the driver; the source does not show a host stream drain for each one. D2D GDN gathers and hidden-row copies are not host waits. | Per sequence: layer K/V, recurrent matrices/history, host + device page table. First/larger shapes can grow lane score scratch. Per batch/chunk: token, span and position vectors; attention position lists per span/layer and batched recurrent member references. Scalar arguments differ from the multi-row upload. A sequence's identity-mapped pages are not a shared prefix arena. |
| Opt-in Qwen lanes and eager controls (`nvidia/src/{state/descriptor,model_ops,serving,decode}.rs`) | Member-descriptor bind drains after pageable upload and can drain on recovery/drop. **Eager** `dispatch_segment_eager`/`dispatch_batch` synchronize per row/batch. Direct `argmax` and state `zero` drain; ordinary serving uses `argmax_into` and event polling. `ComputeBackend::wait` polls/yields; it is not the normal HTTP wait. | Descriptor access vectors; integer-dot scratch replacement on exact packed-size changes; optional group/index/packed metadata; eager and diagnostic hidden/logit readbacks allocate host vectors. W8 same-request prefill, opt-in W16, and cross-request packed variants are not interchangeable. |
| Qwen load / failure / shutdown (`qwen/src/{loading,cuda}.rs`; `nvidia/src/{cuda,staging,serving}.rs`) | F32/encoded staging chunks synchronize before host buffer reuse. `fail_device`, dispatcher shutdown and defensive drops drain or quarantine. Not a normal per-token device-wide sync. | Device weight allocations and host staging, prepared lanes and pinned slots at startup. Failed partial enqueues retain output slots/state keys until proven safe. |
| Gemma CUDA scalar and prefill (`gemma4/src/cuda/decoder.rs::run_rows`, `project_logits`; `nvidia/src/bf16_compute/{cuda,commands,attention,copy,factors,blas,rms,rotary,elementwise}.rs`) | Used even by the qualified model-wide owner for unpaired rows/prefill. Upload embeddings, run PLE and read it to host; stage contexts and rotary positions/factors. Blocking GEMM/RMS/rotary/elementwise/attention and K/V append helpers drain before reuse. D2D append needs no host payload but its blocking wrapper still drains. Final head returns a full BF16 logits row; state-only chunks skip it. | Persistent device matrices/workspaces. Repeated host hidden/PLE/context and encoding/position vectors, command/access metadata, readback bytes, decoded/capped logits and token vectors. At E4B vocabulary width, a single full BF16 row is 512 KiB. |
| Gemma CUDA paired decode (`gemma4/src/cuda/decoder/modelwide{.rs,/packed.rs,/executor.rs}`) | Eligible pairs share the queued layer stack; not all offered rows share a forward. PLE readback and per-layer staging/factor prep precede that stack. Terminal event query ≠ retirement: acknowledge/drain before workspace reuse; read back **two** logits rows and select on CPU. | Per pair: host embeddings/PLE and layer contexts; `CudaBf16Commands::new` creates retained-access vector, reference map, progress owner and event; elementwise ops retain operand vectors. Device weights, factors and workspaces are prepared. |
| Gemma CUDA cache admission/release (`gemma4/src/cuda/decoder/{buffers,preparation}.rs`, `decoder/modelwide/preparation.rs`; `nvidia/src/{cuda_allocation,bf16_weights}.rs`) | Raw BF16 allocation transport uses synchronous malloc/free, explicit stream drains on staged I/O and checked retirement. Failed close retains ownership. | K/V matrices per owner layer per admitted sequence; no shared paged physical arena on this path. Staging/host owners accompany allocations; capacity accounting is not a measured device peak. |

The cudarc release pinned at that revision matters: `driver/safe/core.rs` 0.19.9 uses different paths for ordinary slices, pinned slices and device slices. `PinnedHostSlice::as_slice` waits; enqueueing a stream wait on an event does not wait on the CPU. Non-async device allocation/free can synchronize. `driver/safe/launch.rs::LaunchArgs` builds a heap-backed argument vector per launch, even for custom kernels with no application-level tensor allocation. Neither the C ABI spelling nor an `async` suffix proves an exposed host gap.

### Scheduler, ingress, non-AR and reference paths

| Owner / recurrence | Waits and allocations |
|---|---|
| `runtime/src/{driver.rs,driver/worker.rs,engine.rs,engine/*,output.rs}` | One `pending` submission; reusable batch/slot arrays. `drive` checks delivery and resource wakes; only when idle with pending work does it use `recv_timeout` (default 250 µs). This is **not** an unconditional sleep or GPU API wait. Channels/ack/interest and bounded mailboxes per request; mailbox storage and committed history can grow; replay clones history. Shutdown calls executor `synchronize`. Resource-wait registration can allocate an `Arc`/weak entry in `foundation/src/readiness.rs`; it is not a per-layer operation. |
| `text/src/{process,gguf,gemma4,stream,model}.rs`, `gguf/src/tokenizer.rs`, `gemma4/src/{processor,text_decode}.rs` | Request/response channels, prompt render/regex/BPE/token vectors, conversion into owned token slices and codec/stop state per request. Per decoded piece, UTF-8/byte-run handling produces owned text; configured stop matching retains/splits pending text. Offline collection grows text/token buffers. Host-only; don't count these as device stalls. |
| `server/src/{http,transport,protocol,response,state}.rs`, `cli/src/{run,output}.rs` | Connection task and bounded body/parser allocations per request; JSON values, framed serialization buffer and text per visible SSE delta; growing bounded string for collected output. Metrics formatting and CLI output/flush are separate host costs. No model dispatch at this layer; saturation is HTTP 503 today. |
| `batch/src/lib.rs::{step,resolve_queue}` | Non-empty selection uses candidate refs, blocker/wait lists, leases, queued jobs/expected results and output vectors. Pool waits and ownership checks are host-side; dequeue is not proof of device completion. |
| `bert/src/{cuda,executor}.rs`; `nvidia/src/encoder_ops.rs` | One stream, individual request workspaces: `PartialWorkspace::allocate` creates 3 ID/mask and 9 F32 buffers per accepted request; initializer uploads/zeroes them. Reused across layers; an event follows enqueue. Standalone `encode` waits; result `read` copies sequence/pooled outputs to fresh host vectors. On pooled retirement, including normal drop, `EncoderRetirement::drain` can drain producer work, free buffers, then drain frees **before** refund. Synchronous free fallback and partial-allocation quarantine matter under pressure. |
| Gemma CPU text/vision (`gemma4/src/{cpu/decoder.rs,vision/encoder.rs}`); Inkling CPU (`inkling2/src/{cpu/model,cpu/ops,cpu/weights,executor}.rs`) | No device waits. Gemma has activation, attention/history, residual and logits vectors; vision allocates patch/layer results outside text serving. Inkling allocates per-slot KV/short-convolution history, per-layer activations and attention scratch, per-token MoE routing/expert scratch, loop residual banks, completions/logits. Large matvecs join a CPU worker pool. These are controls, not timings for the Metal or NVIDIA endpoint. |
| Artifact IO, examples, tests and probes | HF/SafeTensors metadata/shard and GGUF tensor decoding allocate while opening/materializing, not once per decode step. Full-logit snapshots, weight verification and explicit wait/readback loops in crate tests/examples are not production allocations. `gemma4/examples/metal_latency.rs` exercises serial Metal. CUDA `interop`, `tile`, `simt` and `gate2` probes deliberately upload/read back, fence or time stand-alone work; their runtimes are excluded by workspace configuration. |

**How to inspect individual sites.** These read-only searches expand the grouped inventory at the audited revision. Start in `crates/*/src`; repeat for `crates/*/examples`, `crates/*/tests` and `cuda-rust-probe` only to audit controls. Inline `#[cfg(test)]` sites and error paths must still be classified by their callers.

```sh
rev=8fab8ff35fb31c49295652c178f40789454e62d7
git grep -nE 'synchronize\(|wait_until_completed|dispatch_semaphore_wait|malloc_sync\(|free_sync\(|clone_dtoh|memcpy_[hd]to[hd]|read_pinned_output|read_chunk\(' "$rev" -- 'crates/*/src/*'
git grep -nE 'alloc_zeros|alloc_pinned|clone_htod|new_buffer|allocate_shared|new_event|record_event|launch_builder|::with_capacity|try_reserve|vec!\[|\.to_vec\(|\.collect\(|Arc::new|Box::new|split_off\(' "$rev" -- 'crates/*/src/*'
```

These are source locators, **not a complete dynamic census**: vector growth, clones/formatting, dependency and driver-internal allocations, feature selection and event readiness cannot be counted reliably by text search. To close the requested exhaustive gate, instrument the selected real entry point across ≥100 warmed decode steps, distinguishing allocator calls on the model worker from HTTP/text threads, SDK/device allocations from logical page assignments, and submission from actual completion. Include admission, page boundaries, cancellation and fallback in separately labelled intervals. Compare an uninstrumented control, require identical terminal signatures, and use Metal/CUDA timelines to check exposed host-sync gaps. No new device trace, allocator-count test or ≥100k-op fuzz gate was run for this audit.
