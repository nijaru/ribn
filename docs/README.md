# Maintaining Ribn

Read the owner for the change at hand:

| Question | Owner |
| --- | --- |
| Where is the implementation? | [Source owners](architecture.md#source-owners) and [current paths](architecture.md) |
| How should a Rust function work across devices? | [Tensor framework](tensor-design.md) and [trade-offs](tensor-tradeoffs.md) |
| What does the engine own, and where can it specialize? | [Engine design](inference-engine-design.md#four-boundaries) |
| Which upstream implementations should we adopt or adapt? | [Competitive design review](competitive-design.md) |
| Who owns admission, preparation, completion, memory and shutdown? | [Resource protocol](resource-protocol.md) |
| What should ship next, and what evidence would change course? | [Roadmap](roadmap.md#current-execution-order) |
| What does the local endpoint accept? | [Serving](serving.md) |
| How do I collect and audit evidence? | [Benchmark methodology](../benchmarks/README.md), [runtime/device gates](../benchmarks/runtime-contract.md) |
| Is CUDA Rust a qualified replacement? | [Migration gates](cuda-rust-migration.md) |

[Earlier qualification records](qualification-history.md) and the
[pre-rewrite Metal audit](GATE0_AUDIT.md) describe their original revisions. [Foundation](execution-foundation.md) and [composition](pipeline-composition.md)
are counterexamples, not API specifications. Keep qualification data tied to its
artifact, workload, source revision and device; the roadmap records decisions,
not a second copy of experiment timelines.

## Verification

CI commands and the supported Python matrix are in
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml). For Rust changes, run the
affected tests during iteration and the host gate before delivery:

```sh
python3 tools/check-boundaries.py
cargo fmt --all -- --check
cargo test --workspace --locked --exclude ribn-metal
cargo test -p ribn-metal --lib --locked
cargo test --workspace --locked --no-run
cargo clippy --workspace --all-targets --locked -- -D warnings
```

The [standalone example](../examples/tensor-cpu/README.md) has its own
workspace. In `examples/tensor-cpu` run `cargo fmt --all -- --check`,
`cargo test --locked` and
`cargo clippy --locked --all-targets --features cuda -- -D warnings`.
The ignored CUDA test requires a separately built kernel and GPU.

CUDA builds embed the compiled kernel module in the executable. Rebuild with
`nvcc` available for device tests. A build without it supports host checks only.
When comparing revisions, preserve each executable, not a shared path to a
build directory: host launch geometry and the kernel must change together.

For CUDA assembly, backend or CLI changes, also run the CUDA-feature checks from
CI:

```sh
cargo clippy -p ribn-cuda --features cuda --all-targets --locked -- -D warnings
cargo clippy -p ribn-engine -p ribn-cli --features cuda --all-targets --locked -- -D warnings
cargo test -p ribn-cuda --features cuda --lib --locked
cargo test -p ribn-engine -p ribn-cli --features cuda --locked
```

For Metal runner changes on macOS (the `ribn-metal` crate is macOS-targeted;
`ribn-cli` picks it up automatically on macOS):

```sh
cargo clippy -p ribn-metal -p ribn-cli --all-targets --locked -- -D warnings
cargo test -p ribn-metal --locked --release --test metal_parity -- --test-threads=1
```

The Metal parity integration tests are **not ignored** and use the GPU on
macOS. Run them only for device verification. The host gate above compiles
them without executing them. A device skip is not qualification. For other affected device paths, use the
[runtime qualification commands](../benchmarks/runtime-contract.md). Host tests and
feature compilation are not numerical or lifecycle device evidence.

For benchmark changes, use the [Python environment](../benchmarks/README.md#python-environments)
and run `python3 -m unittest discover -s benchmarks -p 'test_*.py'`. For docs-only
changes, check affected links, commands and `git diff --check`; rerun runtime gates
only if their behavior or procedure changed.
