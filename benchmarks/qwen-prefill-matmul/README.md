# Wide Qwen prefill projection screen

This test asks whether large prompt segments can use fast matrix–matrix
projections **without expanding the whole model out of GGUF quantization**.
It is a component screen, not a new executor or an end-to-end comparison.
The CUDA endpoint at `5b7362f` still defaults to width 8, while llama.cpp
processes many more prompt rows per projection. See the
[matched trace](../runtime-contract.md#qwen-serial-first-content-attribution-2026-11-30).

## Build and smoke-test without a GPU

Use [llama.cpp `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`](https://github.com/ggml-org/llama.cpp/tree/6050b467c07a95c7b87debd4ddac2f8ba8d9b807),
the same revision as the endpoint reference. Keep it outside Ribn. From the
Ribn root, with `build` pointing to a temporary directory:

```sh
cmake -S benchmarks/qwen-prefill-matmul -B "$build" \
  -DGGML_SOURCE_DIR="$llama/ggml" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build "$build" -j 2
python3 benchmarks/qwen-prefill-matmul/smoke.py "$build/prefill-matmul"
```

The CPU smoke exercises all four quantizations, the maximum prompt width,
and a file-backed GGUF with a known answer. It checks failure on short or
partial activation rows and malformed control outputs. Its timings aren't
CUDA evidence.

## Measure on CUDA

For the RTX 4090, use a fresh build with `-DGGML_CUDA=ON` and
`-DCMAKE_CUDA_ARCHITECTURES=89`. Keep `-DGGML_CUDA_GRAPHS=OFF` for this
screen. First use the pinned GGML dispatch rules; separately test
`-DGGML_CUDA_FORCE_MMQ=ON` if dispatch matters. Inspect an Nsight Systems
replay before attributing an arm to a specific kernel or Tensor Cores.
Rebuild the benchmark with `-DRIBN_PREFILL_NVTX=ON` for that separate replay:
`nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none` then labels each
synchronized arm. Use the default uninstrumented build for latency samples.
Build the current W8 control from Ribn:

```sh
cargo build --locked --release -p engine-nvidia --features cuda --example prefill_warp_control
```

Run both programs on the same idle GPU under the shared device reservation.
The Rust control uses CUDA ordinal 0. Use the same pinned GGUF, named tensor,
and file of **row-major little-endian F32 input activations** from a common
prompt history. Both read the first `rows` complete input rows; neither pads
or repeats missing rows. The output file must not exist.

```sh
rows=16
samples=40
control="$build/warp-${rows}.f32"
target/release/examples/prefill_warp_control \
  "$rows" "$samples" "$model" "$tensor" "$activations" "$control"
"$build/prefill-matmul" CUDA0 "$rows" "$samples" \
  "$model" "$tensor" "$activations" "$control"
```

Record model, activation and executable hashes. Use both process orders in
fresh runs (omit the optional control file on the GGML-first timing run,
then score the control in a separate run). Sweep 16/32/64/128/256 rows on real
Q4_K, Q5_K, Q8_0 and IQ4_XS projection tensors; include an FFN down projection
and a projection with a smaller input dimension. The archived IQ4_XS captures
in `benchmarks/results/qualification/qwen-mmvq-real/` hold eight rows each.
They can check the eight-row case. To collect larger contiguous histories,
use the disposable capture below. This alternative measures a **synthetic
shape**, not real model operands:

```sh
"$build/prefill-matmul" CUDA0 64 40 --synthetic iq4_xs 17408 5120
```

## Capture contiguous real inputs

The [capture patch](capture-warp.patch) applies to Ribn `5b7362f`. It reads
one named projection's original F32 input on the W8 stream before each
launch. Use a disposable worktree **and a distinct build target directory**.
Do not time the capture binary.
The existing 257-token teacher-forced fixture provides 256 captured rows
before the final sampling token. Choose a tensor supported by both tools,
for example `blk.0.ffn_down.weight` after checking its quantization.

```sh
root=$PWD
scratch=$(mktemp -d)
git worktree add --detach "$scratch/source" 5b7362f
git -C "$scratch/source" apply "$root/benchmarks/qwen-prefill-matmul/capture-warp.patch"
activations="$scratch/input.f32"
( set -C; : > "$activations" )
(
  cd "$scratch/source"
  export CARGO_TARGET_DIR="$scratch/capture-target"
  cargo build --locked --release -p engine-nvidia --features cuda --example qwen_decode_bench
  bin="$CARGO_TARGET_DIR/release/examples/qwen_decode_bench"
  rg -a -q 'RIBN_CAPTURE_TENSOR' "$bin"
  RIBN_CAPTURE_TENSOR="$tensor" RIBN_CAPTURE_OUTPUT="$activations" \
    "$bin" --model="$model" --prefill-chunk=8 --tokens=1 \
    --prompt-fixture="$root/crates/qwen/tests/fixtures/qwen38-code-fill4096-257.tokens"
)
```

Verify the output is exactly `256 * K * 4` bytes and record its hash, tensor
name, prompt fixture hash and capture log. Use independently captured
histories beyond this single fixture for model qualification. Retain the
capture and retire the disposable build and worktree after the run.

## What the measurements can decide

| Arm | Work inside one synchronized sample |
| --- | --- |
| `ribn-warp-tiled8` | Current Ribn W8 Warp kernel for each consecutive group of eight rows |
| `compact-tiled8` | One GGML graph with a separate quantized projection for each group of eight rows; shares encoded weights with `compact-wide` |
| `compact-wide` | One GGML projection on all rows, with quantized weights; includes whatever activation preparation the backend dispatches |
| `dense-f16-wide` | Same full shape with already-expanded FP16 weights; the backend still sees F32 activations |

The GGML arms alternate order after warmup. All timings exclude model I/O,
weight upload, explicit dense weight expansion and output readback. The dense
arm is a resident compute comparison, **not** a memory-feasible whole-model
plan. The reported shared buffer bytes don't include backend-managed scratch
or driver memory. The two executables have different submission APIs; use a
trace to distinguish kernel time from host graph/launch overhead.

The numerical report checks shape and finiteness for every output and compares
up to 33 spread output columns at every token row against an FP64 dot product
on decoded GGUF weights and the original F32 inputs. It reports relative L2
on that sample and worst per-row sampled relative L2. The reference uses GGML
for weight decoding but not its matmul. This screen detects large component
errors; the synthetic smoke bounds are not acceptance tolerances for Qwen.

If the compact wide path wins on real operands, qualify it within bounded
prompt segments before changing defaults. Keep the same GGUF, decode path and
serving API; check independent common-history logits and continuations, KV and
recurrent state, and matched endpoint performance including peer decode under
load. If only dense wins, first include unpack cost and bounded scratch in a
new comparison. Neither a resident dense win nor a win on one projection
qualifies a new production dependency. This tool links GGML only in the
benchmark build.

## Real-operand RTX 4090 screen (2026-12-01)

On native Fedora, CUDA 13.3.73 / driver 620.70.10, four separate captures from
the pinned 257-token fixture produced 256 contiguous F32 rows each. The
W8 benchmark control agrees bitwise across both process orders and at each
shorter width against the corresponding prefix of W256. Both programs use
the same encoded GGUF tensor and activation bytes. The matrix uses 40 samples
per arm and width in each process order, with ascending widths for the
Warp-first pass and descending widths for the GGML-first pass. The table
shows the range of the two uninstrumented median times at W256:

| Tensor (`K × N`) | Encoding | W8 Warp repeated (µs) | Compact wide (µs) | Resident FP16 (µs) | Warp / compact |
| --- | --- | ---: | ---: | ---: | ---: |
| `blk.0.ffn_down.weight` (`17408 × 5120`) | IQ4_XS | 3,904–3,908 | 196.1 | 289.5–289.9 | 19.9× |
| `blk.3.ffn_up.weight` (`5120 × 17408`) | Q4_K | 2,600–2,657 | 221.3–221.7 | 315.7–316.1 | 11.7–12.0× |
| `blk.0.attn_qkv.weight` (`5120 × 10240`) | Q5_K | 2,528–2,717 | 142.0–143.0 | 181.9–182.3 | 17.8–19.0× |
| `blk.11.attn_v.weight` (`5120 × 1024`) | Q8_0 | 882.0–882.3 | 33.60–33.68 | 27.30–27.34 | 26.2× |

Compact wide beats W8 Warp in all 40 measured cells, by **2.7–4.4× at
W16**, **7.6–13.9× at W64** and **10.2–17.9× at W128**. It also beats GGML's
compact tiled graph in every cell. The resident FP16 comparator wins on the
sampled narrow-output Q8_0 matrix at W32–256, but loses on the other three
matrices at every width. No weight expansion time is charged to dense.

A separate NVTX replay on all four matrices at W16 and W256 identifies
GGML's stock CUDA dispatch. The compact wide arm launches `quantize_mmq_q8_1`,
`mul_mat_q`, and `mul_mat_q_stream_k_fixup` once each per projection. The
compact tiled arm uses `quantize_q8_1` and `mul_mat_vec_q` per eight rows.
The dense arm launches `mul_mat_f` at W16 and a cuBLAS half GEMM with
conversion kernels at W256. The trace identifies launches, not occupancy
or utilization. No forced MMQ build was needed.

The compact wide output is **not** a drop-in numerical match. On the 33
sampled columns, relative L2 against FP64 is 0.64–2.94% over the tested
windows, with a worst sampled row at 6.43% on Q8_0. The same reference gives
W8 Warp relative L2 of 5.4e-8–1.5e-7. Resident FP16 changes arithmetic too
(0.011–0.756% over the tested windows). None of these metrics predicts token
or answer equivalence. The measured gain justifies a bounded 64/128-row
compact pilot with per-encoding isolation and its own numerical gates, not
promoting MMQ, expanding all weights, or changing decode. Keep the existing
opt-in W16 lane and W8 baseline separate. The timings exclude layer handoff,
KV/GDN/attention, scheduler work and HTTP; **no model or endpoint speedup
was measured by this screen**.

Raw inputs, hashes, matrices and traces are retained under
`benchmarks/results/qualification/qwen-prefill-matmul/20261201T045034Z-cuda/`.
The initial capture reused a target directory and ran an uninstrumented
binary (zero bytes written); the distinct target build passed the marker,
row-count and input-hash checks. CPU smoke passed with the CUDA-enabled
GGML build as well.

## Earlier offline verification

The CPU smoke passed on macOS, including the file-backed fixture and supplied
FP64 control. The Rust control and the separately patched capture source
passed strict CUDA-feature Clippy before the device runs.

An M3 Max screen used pinned GGML Metal and synthetic matrices at two Qwen
projection shapes. Each shape ran ascending and descending widths, with 20
samples per arm. Width-256 medians:

| Shape and encoding | Compact tiled8 | Compact wide | Resident FP16 wide |
| --- | ---: | ---: | ---: |
| `5120 × 5120` Q8_0 | 1.68–1.96 ms | 1.40–1.73 ms | 1.33–1.66 ms |
| `17408 × 5120` IQ4_XS | 5.55–5.67 ms | 4.37–4.45 ms | 4.15–4.21 ms |

The wide compact arm retained the encoded weights and stayed close to the
resident FP16 comparator in these two cells. At 16 and 64 rows, Q8_0 wide was
not consistently faster than tiled. At width 256 its sampled relative L2
was `2.59e-4`, versus `1.04e-7` for tiled; the change affects arithmetic as
well as geometry. These are repeated single-matrix tests, not measurements
of model-wide weight traffic, real Qwen inputs, or Ribn serving. Raw logs:
`benchmarks/results/qualification/qwen-prefill-matmul/20261201T000519Z-metal/`.
