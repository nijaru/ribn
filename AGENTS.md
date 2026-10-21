# Ribn agent guidance

Ribn (pronounced “ribbon”) targets a **state-of-the-art, idiomatic Rust, server-first
inference engine**, initially competing with vLLM, SGLang and similar serving engines.
Broad support for common latest models and hardware is the product goal; Qwen GGUF/CUDA
and the RTX 4090 are qualification workloads, not the product boundary. Training is a
possible later execution system, not inference policy.

## Product direction

- Pursue competitive throughput, latency, memory efficiency, model-support velocity
  and serving reliability together. Correct ownership and Rust ergonomics enable that
  goal; do not substitute a correctness-only, local-only or niche engine strategy.
- Distinguish the destination from implemented and qualified support. Current gaps
  determine staged work, not a smaller product ambition. Do not claim SOTA, universal
  hardware support or automatic day-zero model support without evidence.
- Idiomatic Rust means clear ownership, typed interfaces and errors, and cohesive
  execution—not Rust-only kernels or abstraction for its own sake. Use qualified
  vendor/external kernels when appropriate; retain backend-native optimization.
- Follow `docs/inference-engine-design.md#scope-and-success-criterion` for success
  criteria and `docs/roadmap.md` for sequencing. Do not invent a new competitive niche,
  kernel strategy or hardware priority from the prototype's limitations.
- Select work by `docs/roadmap.md#decision-milestones`, not by whichever host-only
  repair is easiest to finish. When device access is unavailable, advance concrete
  baseline or real-model integration prerequisites; do not accumulate unqualified
  device changes or substitute unrelated subsystem completion for competitive evidence.
- Gemma 4 E4B is the real second decoder. The host CPU decoder is its correctness oracle.
  Metal and CUDA both run the full decoder through the executor and text facade. They
  remain experimental greedy paths, not competitive acceptance; backend qualification
  scopes and fallbacks belong in `docs/roadmap.md`.

## Authority and working reference

- Work on `main` unless asked otherwise. All v0 APIs are unstable: replace flawed
  contracts and remove obsolete paths rather than add compatibility shims.
- At session start read `README.md`, `docs/inference-engine-design.md`,
  `docs/resource-protocol.md`, `docs/roadmap.md` and `docs/architecture.md`; then inspect
  the relevant source/tests. The first three design documents own target architecture,
  execution contracts and sequencing respectively.
- `docs/execution-foundation.md` and `docs/pipeline-composition.md` retain experimental
  counterexamples and limitations, not provisional APIs to preserve. Historical evidence
  and private notes do not override current design owners.
- Resolve observable ownership, failure scope, cancellation, bounds, readiness and
  shutdown before implementing a dependent architectural slice. Record open decisions
  in the roadmap. A counterexample may justify changing the design; update the owning
  contract and tests rather than silently weaken it.
- Choose local data structures, helper names and implementation details within those
  contracts. Do not invent a universal framework to avoid making concrete decisions.
- Keep commits focused and the tree green. Preserve unrelated work and device artifacts.

- Keep `README.md` stable and low-maintenance: identity, setup, current interfaces and
  documentation links. Do not turn it into a status log or a next-steps list.

## Architecture constraints

- Keep one mutable execution owner, bounded application submission and owned requests.
  CLI/HTTP/Python/Rust reuse model behavior, not separate execution loops. Single-model
  use does not require IPC, a stage graph or pass-through worker layers.
- `crates/runtime` (`ribn`) is the AR token runtime, not the universal inference API.
  Keep specialized scheduling for materially different execution regimes.
- Keep raw media, preprocessing and protocol types above token scheduling. A real VLM
  may require coupled encoder/AR scheduling rather than a separate encoder stage.
- Ordinary architecture additions should change model/processor/backend, registration
  and tests. Central enums/factories are fine; family branches throughout unrelated
  lifecycle/routing code are not. A second real decoder and real VLM must prove this.
- Keep architecture semantics separate from artifacts. GGUF and SafeTensors adapters
  expose format data; HF package resolution does not choose model semantics. Models
  own parameter interpretation and backend materialization.
- Physical layouts, kernels and device execution remain backend-specific. Do not build
  a compiler, plugin ABI, universal tensor layer or operator registry without concrete
  model/backend evidence. Preparation-time specialization is preferable to repeated
  hot-path support lookup where appropriate.
- Keep logical parameters separate from encoding, quantization, placement and storage.
  A version label is not executable ownership. Derived state must remain compatible
  with the coherent snapshot that produced it.
- Future training may share artifact/device/storage/completion/collective mechanisms.
  Gradients, autograd, activation retention and optimizer scheduling belong outside
  inference. Shared semantics do not require shared physical materializations.
- Logical model topology is separate from deployment topology. External systems own
  fleet allocation; Ribn owns execution within granted resources.

## Execution invariants

- `RequestId` identifies runtime requests; `SequenceId` identifies continuation owners.
  Do not collapse them or use identity as proof of allocation lifetime.
- Validate whole submissions before logical commitment; reserve output before launch.
  Successful progress is positive. Completed ranges are not pre-submit reservations.
- Cancellation is intent, not device completion. Failed/partial enqueue and failed
  cleanup retain an executor-owned retirement/quarantine path. Never release memory
  the device may still access.
- Discard ownership belongs with the runtime mailbox, including after an execution
  slot is reclaimed. Do not introduce frontend orphan-event or cancellation retry lists.
- Resource waiting must have a real readiness/reactivation protocol, including lost
  wakeup prevention and cancellation. `yield_now` is not parking. Permanently infeasible
  work needs request-local rejection, not endless retries.
- One accounting authority grants reservations per shared pool. Charges follow live
  allocations through handoff/dequeue until safe reuse. Bound aggregate submissions
  and prove downstream progress; count bounds alone are not byte bounds.
- Continuation is not necessarily KV. Reusable hybrid prefixes require all necessary
  attention/recurrent/other components to agree at the boundary.
- Current separate queues, full-reachable reservation and one in-flight batch are
  prototype mechanics, not permanent architecture. Change them with correctness and
  workload evidence, not merely to imitate another engine.

## Qualification and performance

Read `.agents/skills/model-integration/SKILL.md` for model integration, support review
or optimized-variant promotion. Read `.agents/skills/execution-contracts/SKILL.md` when
changing lifecycle, preparation, resource ownership or concurrent application access.

- Compilation and host tests are not GPU evidence. Qualify optimized variants over
  their entire automatic selection scope; preserve a qualified fallback.
- Numerical acceptance is independent of observed failure. Check shape and finiteness;
  bit equality applies when arithmetic preservation is intended. Reordered algorithms
  require independently justified metrics and tolerances. Compare common histories.
- GDN chunk scan remains opt-in while its full-model gate fails. Do not call it harmless
  or widen tolerances based on existing reference error.
- Do not repeat measured losers without new evidence: `MAX_BATCH_ROWS=4`, shared IQ4
  codebook, pre-elimination `decayed_keys`, transposed Metal weight upload and
  warp-cooperative Metal linear reduction. The latter two were numerically acceptable
  but slower than the four-wide exact kernel. See benchmark evidence for conditions.
- Serialize full-model device tests on `ssh gpu-host`, one model process at a time, and
  check GPU utilization before launching. Its login shell is fish, so send multi-line
  scripts with `ssh gpu-host bash -s`. Preserve its untracked `cuda-rust-probe/simt/*`.
  Profiler counters currently require unavailable privilege; do not infer measured
  occupancy/stall causes from speculation.
- Benchmark server workloads with mixed lengths/arrivals, memory pressure and latency
  objectives. One prompt's prefixes are not representative throughput evidence.

## Verification

```sh
python3 tools/check-boundaries.py
cargo fmt --all -- --check
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --locked --features cuda -- -D warnings
# macOS Metal second decoder (ignored tests are release-only; a missing device is the
# only permitted skip, never a kernel/executor build failure):
cargo clippy -p engine-gemma4 -p ribn-text -p ribn-cli --all-targets --locked --features metal -- -D warnings
RIBN_GEMMA_PACKAGE=<package> RIBN_GEMMA_REFERENCE=<reference.json> \
  cargo test -p engine-gemma4 --features metal --release --test metal_decoder -- --ignored --test-threads=1
```

Capture actual exit codes; pipes must not mask failures. Text behavior is host-testable;
CUDA assembly and device-specific CLI paths still require CUDA-feature checks.
Device commands/evidence live in
`benchmarks/runtime-contract.md`; kernel-language qualification lives in
`docs/cuda-rust-migration.md`. Report failed or unrun checks explicitly.
