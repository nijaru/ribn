# Ribn agent guidance

Ribn aims to make Rust inference competitive for both local and datacenter
workloads. [Server-first](docs/inference-engine-design.md#scope-and-success-criterion)
does not mean server-only. Keep current work focused on single-node Linux CUDA
(`sm_89`+), with Metal as a secondary regression backend. Qwen4-35B-A3B is the
lead integration workload. Its BF16 and FP8 checkpoints do not fit the RTX 4090;
packed GGUF results qualify neither. Gemma 4 E4B is the qualified bring-up vehicle,
Qwen3.8 a control. Use qualified vendor kernels where they win.

- Work on `main` (the six-crate v2 workspace replaced the v0 tree there in
  Dec 2026; `v2-clean-slate` is retired). v0 APIs are unstable; replace flawed
  contracts rather than adding compatibility shims for obsolete paths.
- Use [decision milestones](docs/roadmap.md#decision-milestones) to select open-ended
  work. Identify the integration or performance gate the change advances before
  optimizing a reference runner. If device access is unavailable, advance a concrete baseline
  or model integration prerequisite instead of stacking unqualified device changes.
- Follow the relevant owner, not the whole doc set:
  [source map](docs/architecture.md#source-owners) for navigation,
  [target design](docs/inference-engine-design.md) for architecture,
  [resource protocol](docs/resource-protocol.md) for execution semantics, and
  [roadmap](docs/roadmap.md) for priorities and exit gates. Update the owner when a
  change alters its contract; use the roadmap for unresolved choices.
- Use [execution-contracts](.agents/skills/execution-contracts/SKILL.md) for lifecycle
  and resource changes; use [model-integration](.agents/skills/model-integration/SKILL.md)
  for model support, processor or endpoint integration, or automatic variant selection.
- Before retrying rejected kernels, read the relevant
  [Qwen3.8](benchmarks/qwen-prefill-qualification.md) or
  [Gemma](docs/roadmap.md#conditional-work-and-known-non-promotions) evidence.
  The Qwen3.8 GDN chunk scan stays opt-in while its full-model gate fails.
  For [Qwen4](benchmarks/qwen4-qualification.md), distinguish numerical
  reference checks from native CUDA gates and serving qualification.
- On `ssh desktop`, check GPU utilization before launching and serialize full-model
  tests. Use `ssh desktop bash -s` for multiline scripts (login shell is fish).
  Preserve untracked `cuda-rust-probe/simt/*`. Profiler counters currently require
  unavailable privilege; do not report inferred stall/occupancy causes as measured.
- Use the [verification entry points](docs/README.md#verification) for affected
  surfaces. Host and CUDA-feature checks do not qualify device execution. Report
  failed and unrun gates explicitly.
- Keep the public README focused on current use. Keep maintainer contracts and
  reproducible gates with the code, not personal notes or superseded work logs.
