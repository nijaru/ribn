# Score feature vectors on CPU

From the repository root, with the pinned Rust toolchain:

```sh
cd examples/tensor-cpu
cargo run --locked
cargo test --locked
cargo tree --locked -e normal
```

The first batch projects to `[3,4]` and `[0,0]`. Their scores against
three unit candidates are approximately `[0.6,0.8,-0.6]` and `[0,0,0]`.
A second batch reuses the transposed candidates and returns approximately
`[0.7071,-0.7071,-0.7071]`. Both results remain available.

[The scoring function](src/lib.rs) accepts nonempty FP32 matrix views. Supply
features `[B,D]`, weights `[D,H]` and transposed candidates `[H,N]`.
A shape error prints all three shapes: if the last one is `[N,H]`, pass
its transpose. Candidates must already have unit norm for cosine scores.

## Retrieve the best match without retaining all scores

The [binary](src/main.rs) calls the example library twice: `scores` returns
all scores and `best_matches` returns one (index, score) per row. With
a tile width of two the first batch returns `[(1, 0.8), (0, 0.0)]`.
Both paths project and normalize once per batch. Search reuses one
`B × min(tile_width, N)` score buffer and keeps B winners, including
across the final partial tile. This bounds explicit score storage, not
BLAS scratch or total process memory. Zero tile width and nonfinite
scores are errors. Exact ties choose the lowest index. Different matrix
sizes can change floating-point rounding near ties.

Only the full-score path has a CUDA control. The CPU search demonstrates
a second use of the projection, not a speedup or a public tensor API.

## Why scale before squaring?

For a finite projected row `p`, the target is `p / max(norm(p), ε)` with
`ε = 1e-12`. Directly squaring `[f32::MAX, f32::MAX]` yields infinities
and the wrong direction. Instead, let `s = max(max(abs(p)), ε)` and
`q = p / s`. Compute `q / max(norm(q), ε / s)`. Dividing the floor too
preserves tiny rows. This uses the [safe scaling principle](https://github.com/Reference-LAPACK/lapack/blob/master/BLAS/SRC/snrm2.f90),
not the BLAS implementation. It cannot repair an overflowing projection.

## What the comparison establishes

- **Use ndarray 0.17.2 for this CPU caller.** The rank and element type
  are checked by Rust. The function checks extents before calling `dot`.
  It normalizes the private projection in place, without a second matrix
  of squared values. No Ribn runtime, tokenizer or HTTP stack is required.
- **Keep Candle 0.11.1 test-only.** [Its equivalent expression](src/tests/candle.rs)
  uses explicit reductions and broadcasting, a better starting point for
  reasoning about device operations than a host loop over rows. Its CPU
  dependency tree includes `tokenizers` and `safetensors`. A transpose
  retains storage but observes mutation through a sibling; `copy` isolates it.
- [Tests](src/tests.rs) compare every score to independent FP64 scalar
  loops with absolute error below `1e-6` for these fixtures. They exercise
  nonzero offsets, unequal row norms, changing batch sizes, zero and
  extreme rows, and recoverable input errors. This is not a general error
  bound, performance comparison or GPU qualification.

## Shared computation

[One Rust function](src/compose.rs) checks matrix shapes and composes
matrix multiplication, scaled L2 normalization and matrix multiplication.
The CPU adapter allocates owned products and consumes the projection.
The CUDA adapter supplies three writable views; the projection can be
scratch or a retained result. Only the bindings know which. The CUDA
test also rejects a wrong-sized final output before writing the projection.

## Native CUDA control

This optional test uses a [Rust PTX kernel](normalize.rs) and two
cuBLAS SGEMMs through [cudarc](src/tests/cuda.rs). From this directory
on a Linux CUDA host with an Ada GPU and `ptxas` on PATH:

```sh
rustup toolchain install nightly-2026-12-18 --profile minimal --target nvptx64-nvidia-cuda
mkdir -p target
rustc +nightly-2026-12-18 --edition 2024 --target nvptx64-nvidia-cuda \
  --crate-type lib -O --emit=asm -o target/normalize.ptx normalize.rs &&
ptxas -arch=sm_89 -o target/normalize.cubin target/normalize.ptx &&
cargo test --locked --features cuda tests::cuda::resident_scores -- --ignored --exact
```

Rebuild the cubin whenever the kernel changes. The stable host test
loads that file directly; Cargo does not build it. This uses rustc's
NVPTX target, not cuda-oxide, cuTile or a change to the engine toolchain.
The kernel assigns one thread per row to isolate correctness, not to
demonstrate throughput.

**Passed on RTX 4090**, driver 620.85.02, CUDA assembler 13.4.92,
host Rust 1.100.1, device rustc 1.102.0-nightly (781473635), cudarc
0.19.10. The test checks normalization separately, then runs FP32
batches 2, 4 and 2 with different data. The second product uses a
transpose flag and a four-element offset into padded candidate storage.
Both scores-only and diagnostic submissions check all 40 scores against
the FP64 oracle per mode. The diagnostic also checks 32 raw projection
elements exactly. A fifth row exceeds capacity and is rejected before
dispatch; the test checks the output remains zero.

The scoring fixture uploads inputs, weights and candidates before the
loop. One stream orders both products and normalization. Two reusable
`[4,4]` FP32 buffers cost 128 bytes total. The three score destinations
hold 160 bytes and the three diagnostic destinations hold 128 bytes,
reserved up front even in scores-only mode. Synchronization and readback
follow each group of three submissions. These are explicit buffer sizes,
not allocator peaks or a bound on library workspace. The test covers one
fixed layout and one queue, not general shape support or engine integration.

## PyTorch control

From the repository root, in an environment with PyTorch and a working
TorchInductor host compiler, run:

```sh
python benchmarks/tensor_scores.py --device cpu --compiled
```

Linux x86-64, Python 3.12.16, PyTorch 2.15.0+cpu, FP32 matmul precision
`highest`: eager and TorchInductor both passed the scaled expression
against scalar Python calculations. Each ran batches of 2, 4, then 2
different rows before inspecting any results, first returning only scores,
then also returning and checking the raw projections. The last batch tests
reuse of a previous shape without assuming the compiler reused a plan.

For both `[1e20, 1e20]` and `[f32::MAX, f32::MAX]`, the separate
`torch.nn.functional.normalize` probe returned `[0, 0]` in both modes
instead of approximately `[0.7071, 0.7071]`. In the first case the norm
itself fits FP32 but squaring either component overflows. The script reports
the library result rather than requiring this behavior on other versions
or devices. Use `--device cuda` with a CUDA build for a separate device
check. No timing, GPU result or general compiler guarantee follows from
this CPU observation.

This non-published example has its own lockfile. Run its tests explicitly;
the engine workspace does not build it. See the [framework design](../../docs/tensor-design.md)
for the device integration questions still open.
