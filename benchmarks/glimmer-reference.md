# Glimmer text decoder: short CPU reference

Use `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` from Unsloth revision
`2dd5a0f81302c37277e463196ef0f0fe71d331ee`, SHA-256
`638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`.
The Rust loader checks the header and layout, not this payload digest.

```sh
export RIBN_GLIMMER_GGUF=/path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export RIBN_GLIMMER_REFERENCE=$(mktemp -d)
sha256sum "$RIBN_GLIMMER_GGUF"
OPENBLAS_NUM_THREADS=2 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full
cargo test --release --locked -p ribn-models --lib glimmer:: -- --include-ignored --nocapture
```

The [NumPy oracle](glimmer_reference.py) uses Python gguf dequantization,
F64 matrix products and complex rotations. The [Rust test](../crates/ribn-models/src/arch/glimmer/reference.rs)
unpacks Q4_K rows directly, uses F32 activations and widens dot products.
Both follow the [GGUF graph conventions](https://github.com/ggml-org/llama.cpp/blob/5595b906da7fe0e9b60bdfa70ad657db6ca9e230/src/models/muse-glimmer.cpp),
including folded norm weights, adjacent rotary pairs and post-norm epsilon
`1e-8`. This compares two implementations of that interpretation, not a run
of llama.cpp's quantized activation kernels.

For IDs `[1, 42, 12345, 42]`, compare every element of each finite row to
F32 exports. Absolute tolerances allow for rounding through nonlinear layers,
with a larger budget after 52 blocks. Linux x86-64 CPU results:

| Output | Elements per position | Max absolute error across positions | Limit |
| --- | ---: | ---: | ---: |
| First block residual | 6,656 | 2.87e-6 (rounded up) | 1e-4 |
| Final scaled, softcapped logits | 202,048 | 7.63e-6 (rounded up) | 1e-3 |

A separate synthetic test exercises the first excluded key and value at
position 2,048. No long-prompt logit comparison, incremental cache, tokenizer,
GPU execution, serving or speculative decoding is qualified here.
