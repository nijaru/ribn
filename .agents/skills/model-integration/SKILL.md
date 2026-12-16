---
name: model-integration
description: Use when adding or reviewing model support, connecting a model to serving endpoints, or qualifying automatic variant selection.
---

# Model integration and qualification

## Establish the change boundary

Use the [model-local gate](../../../docs/roadmap.md#4e-model-local-integration-and-composition)
for acceptance. For composition, compare the [sequential and coupled counterexamples](../../../docs/pipeline-composition.md).
Use [execution-contracts](../execution-contracts/SKILL.md) if admission, ownership or readiness changes.

1. Identify whether this is an existing-architecture checkpoint, a new architecture
   using existing mechanisms, a new state/resource mechanism, or a new execution
   regime. State the supported artifact, operations, shapes, precision and devices.
   For a new release, inspect its actual architecture and processor metadata rather
   than assuming an existing family name implies compatibility. Identify reusable
   components and integration gaps without narrowing the engine to existing models.
2. Inspect the actual loader, processor, executor and tests; do not infer support
   from configuration enums, a registry entry or documentation alone.
3. Keep model semantics above artifact parsing. Keep raw media and model-family
   branches out of unrelated scheduling, cancellation, output routing and protocols.
   A central registration edit is fine. Explain each shared-contract change by a
   concrete model requirement; do not introduce a plugin ABI or generic graph solely
   to avoid editing registration.
4. Reuse qualified backend components where appropriate. Allow physical layouts and
   kernels to specialize. Preserve the direct single-runtime path; distinguish a
   genuinely sequential handoff from coupled encoder/AR scheduling.

## Check processor and endpoint boundaries

When exposing a model, trace each [route](../../../crates/ribn-server/src/router.rs)
through [prompt construction](../../../crates/ribn-server/src/api.rs) to the
IDs the runner receives. Compare literal text and structural markers against
the pinned processor. Equal rendered strings need not produce equal IDs:
[Qwen4 literal text](../../../benchmarks/qwen4-qualification.md#literal-text-processor)
must not turn a user's `<think>` into a reasoning delimiter.

Test that unqualified message formats are rejected, not silently flattened
to `role: content`. Check Responses items separately from the tokenizer's
chat renderer, and include Messages token counting even though it bypasses
engine admission. A passing engine test alone does not qualify CLI or HTTP.

## Review ownership before performance

- Trace request ownership through input errors, admission, abandonment, completion
  and retries. Exercise a dropped stream followed by a later request or batch, and a
  batch whose input fails to prepare: it settles only its own item while admitted
  peers stay owned. Cleanup must not leave orphan events or free in-flight resources.
- Verify count and byte bounds with mixed successes/rejections and stalled consumers.
  For shared device pools, reservations follow live allocations beyond result dequeue.
- Verify preparation can negotiate feasible work and ordinary backpressure without
  faulting unrelated requests. Check reservation rollback before submission and
  completion/quarantine ownership after partial submission.
- For handoffs, test delayed producer completion, consumer failure/cancellation and
  attempted reuse. Reference counting alone is not proof of device completion.
- Pin executable model identity; test derived-state compatibility when weights,
  adapters, processor configuration or physical representation change.

## Qualify the actual execution scope

1. Pin artifact identity, reference implementation revision, inputs, precision,
   hardware and execution options. Use an independent reference, not only a second
   entrypoint into the same implementation. If that reference is itself an
   approximate implementation, check disputed operations against higher precision
   before treating a disagreement as a regression.
2. Check shapes and finiteness before reducing errors. Use bit equality when the
   transformation promises identical arithmetic; use justified absolute/relative
   bounds for reordered algorithms. State the metric precisely: a ratio of maxima
   is not a per-element relative-error bound.
3. Compare common input histories: teacher-force the same continuation or stop
   numerical aggregation after histories diverge. Token agreement alone is not
   distributional equivalence. Existing baseline error grants no extra error budget.
   Keep stage diagnostics separate from sequence acceptance: assert the declared
   output metric at the prefill boundary and each continued decode position.
   A plausible kernel explanation does not turn a failed gate into a pass.
4. Test tails, chunk boundaries, longer contexts and continued execution. Check
   persistent continuation components as well as outputs. Diagnose failures using
   captured real inputs and higher-precision references; do not raise tolerances
   merely above the failing observation. An early failure leaves later work untested.
5. Exercise the intended user/runtime path. Explicitly identify legacy benchmarks
   rather than treating their results as evidence for a replacement runtime.
6. Measure matched baselines across the shapes/encodings/devices selected by the
   variant. Include mixed lengths/arrivals and memory pressure for serving claims;
   one prompt's prefixes are only a bounded timing sweep. Report repetitions and
   variability. For competitive claims, also pin a relevant external serving baseline
   on matched supported workloads, hardware and quality settings; an internal speedup
   is not evidence of parity with vLLM/SGLang. Label bottleneck explanations as
   hypotheses unless discriminated by counters or experiments. Preserve a qualified
   fallback outside the measured scope.

## Deliver reviewable support

Run repository verification and the relevant device gates. Report unrun checks and
remaining unsupported scope. Record reproducible evidence in the established
benchmark documents and update roadmap status only when its exit evidence exists.
Report artifact/operation coverage and the evidence for any shared-runtime change.
