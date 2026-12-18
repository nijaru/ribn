# What a tensor handle promises

The [framework design](tensor-design.md) needs to support two different
uses of memory: ordinary results that can escape a function, and bounded
workspaces that can be reused after a known last read. The same operation
can serve both. The same return type need not.

This review traces published Rust sources (versions in the links) and
pinned execution backends. It describes source behavior, not benchmark or
device results. The examples below are design tests, not shipped APIs.

## Can a retained view change?

Consider a contiguous `C[N,H]`. Make `T = transpose(C)`, keep `T`, replace
row zero of `C` from independent storage, then read column zero of `T`.

- In Candle 0.11.1, [transpose](https://docs.rs/crate/candle-core/0.11.1/source/src/tensor.rs#2293)
  assigns a new tensor ID but shares the storage. The original handle can
  be dropped safely. However, [slice_set](https://docs.rs/crate/candle-core/0.11.1/source/src/tensor_cat.rs#247)
  writes through `&self`. Its source/destination check does not exclude a
  third reader. The transpose observes the replacement. Even
  [contiguous](https://docs.rs/crate/candle-core/0.11.1/source/src/tensor.rs#2494)
  can return a clone. Requiring a layout does not request a snapshot.
- A borrowed read view in safe Rust can instead prevent the write while
  the view is still used. [faer 0.24.4](https://docs.rs/crate/faer/0.24.4/source/src/mat/matmut.rs#1016)
  consumes a mutable view to partition it into disjoint writable regions.
  That is a useful model for a synchronous destination. It does not let
  an ordinary borrowed view outlive its owner.

**Decision:** borrow operands at the function boundary; ordinary returned
values retain storage and expose no write path through an alias. Keep a
scoped destination for native work that cannot escape its owner. Do not
add a public `TensorMut` merely to optimize temporaries. Consuming one
handle is insufficient if a sibling still refers to the allocation.

This narrows the case for a Candle adapter. First use Candle directly in
the comparison. If Ribn offers immutable values backed by Candle, construct
them inside the boundary and keep raw handles private. Accepting a foreign
Candle tensor by value does not rule out an earlier clone. Copy at that
boundary, restrict it to a scoped read with a suitable ownership contract,
or decline the import. A wrapper exposing `Deref` to the underlying tensor
would break the promise. If no caller needs that stronger promise, prefer
documenting shared views over adding an otherwise redundant abstraction.

## Which errors can Rust prevent?

[Burn 0.22.1](https://docs.rs/crate/burn-tensor/0.22.1/source/src/tensor/api/base.rs#76)
uses `Tensor<const D: usize, K = Float>` over a bridge primitive. The
[dispatch layer](https://docs.rs/crate/burn-dispatch/0.22.1/source/src/tensor.rs#242)
selects among enabled backend representations. Rank, element kind and
backend dispatch are separable choices. An API comparison that requires
all Burn users to write a backend type parameter misses this version.

| Input to an operation | What rank buys | What still needs checking |
| --- | --- | --- |
| A vector passed to a matrix-only function | `Tensor<2>` excludes it | A dynamic tensor can reject it at entry instead. |
| `[2,3] × [4,5]` | Both inputs pass the rank check | Inner dimensions disagree. Burn's [matmul](https://docs.rs/crate/burn-tensor/0.22.1/source/src/tensor/api/numeric.rs#841) uses a [panicking check](https://docs.rs/crate/burn-tensor/0.22.1/source/src/tensor/api/check.rs#1379). Candle's [matmul](https://docs.rs/crate/candle-core/0.11.1/source/src/tensor.rs#1499) returns a shape error here. |
| `[B,H] / [B]` when `B == H` | Neither rank proves row-wise intent | Trailing-axis broadcasting can divide columns. Keep the norm `[B,1]` and test non-square **and** square inputs with unequal row norms. |
| `[2,3,M,K] × [3,2,K,N]` | Rank and flattened batch counts agree | Batch axes disagree. Candle's cited front-end check compares products. Do not infer a general batched contract from it. |

**Decision:** use checked matrix multiplication for the first program,
not a general `matmul` broadcasting specification. Require exact shapes
for ordinary elementwise binary operations and request broadcasting
explicitly. Keep runtime validation fallible for externally supplied data;
do not use panic interception as validation. If several layers repeat a
rank check, try a checked matrix view at entry before parameterizing every
operation. Rank alone cannot distinguish two axes with the same extent.

## How much layout freedom is useful?

Take a contiguous `[N+2,H]`, skip the first and last rows and transpose.
The logical `[H,N]` now has element offset `H` and strides `[1,H]`.
A kernel interpreting it as a contiguous matrix at offset zero can pass
square or uniform tests. Fill the excluded rows with distinct sentinels.
[Candle's CPU path](https://docs.rs/crate/candle-core/0.11.1/source/src/cpu_backend/mod.rs#1467)
reads both matrix strides. That alone says nothing about another backend's
packing or temporary allocations.

For nonnegative strides and a nonempty scalar layout, check the last
reachable element `offset + sum((extent - 1) * stride)` with checked
arithmetic, including conversion to bytes. For an empty dimension there
is no last element. Never subtract one from zero or skip checking the
other operand's shape, type and device. A bounds proof is **not** a
writability proof: `[2,2]` with strides `[1,1]` overlaps even without a zero
stride. [ndarray 0.17.2](https://docs.rs/crate/ndarray/0.17.2/source/src/impl_methods.rs#2371)
uses zero strides deliberately to repeat a read during broadcast.

**Decision:** derive views from checked operations. No arbitrary public
stride constructor, negative strides or general overlap solver in the
first slice. Allow broadcast reads; restrict native writes to destinations
whose owner proves disjointness. A packed weight needs its own binding,
not a fictional scalar stride. Report any required packing separately
from the cost of creating a view.

## Does direct execution preclude fusion?

For `P = XW`, `d = max(sqrt(sum(P², axis=1)), ε)`, `S = (P/d) Cᵀ`,
`P` feeds two consumers. A naive elementwise chain can materialize a full
`[B,H]` square. A fused row reduction can accumulate squares without it,
but still needs `P` for division unless it recomputes the projection.
Moving the division after the last matrix product changes the rounding
and can overflow an intermediate. It also scales `[B,N]` rather than
`[B,H]`. The cheaper order depends on dimensions and the arithmetic contract.

| Strategy | What it can see | Where it can lose |
| --- | --- | --- |
| Direct operations | Actual shapes, strides and device at each call | It cannot rely on knowing that a later reduction is the only use of a square. |
| Deferred evaluation | Both consumers before scheduling, if no intervening observation | Reading `P` on the host forces its value to exist. A retained value can pin storage across calls. |
| Prepared region | Repeated structure, explicit bindings and known workspace | A changing batch or layout may require another plan. Retained results cannot silently alias the next invocation. |

**Decision:** start direct. Preserve a pure expression for the numerical
caller and isolate device reads. If temporary traffic matters, compare a
row reduction supplied by an existing backend before building a tracer.
If whole-region reuse matters, compare a prepared region with a compiler.
Do not expose three execution modes up front. A lazy API is not required
for asynchronous submission, and a graph does not make all rewrites legal.

## Who owns the last device read?

Three implementations separate different parts of this problem:

- [Burn Fusion 0.22.1](https://docs.rs/crate/burn-fusion/0.22.1/source/src/tensor/base.rs#109)
  uses a count to mark IR inputs read-only or read-write. Crossing streams
  creates a tracked shared view. The count is not a completion event.
- [MLX](https://github.com/ml-explore/mlx/blob/3ae922c8452bdfbf8b300fc2dce57b582a0f4919/mlx/transforms.cpp#L307)
  uses fences within an evaluation and event waits across evaluations.
  Ordering a consumer need not block the host.
- [Luminal](https://github.com/luminal-ai/luminal/blob/41b70da06a85697069acaa16e01bb1444c1bcc3e/crates/luminal_cuda_lite/src/runtime.rs#L1279)
  explicitly leaves retention of bindings, arena and stream with the
  asynchronous caller. Capture extends obligations into replay.

For Ribn, test the following handoff before exposing native interop:

1. Producer A writes a matrix. Consumer B reads a transpose on another
   execution queue. B must depend on A's write, not on handle creation.
2. Drop both user handles before B finishes. A's completion alone cannot
   return the allocation to an unrelated writer. Retain it until B's last
   read completes or prove ordering before the next write.
3. Submit another invocation while its predecessor's result is still
   observable. Give it independent output or reject reuse before writing.
   Even a completed producer cannot invalidate a live result.
4. Fail after the first enqueue. Keep any submitted work and its storage
   under the existing [settlement owner](resource-protocol.md#current-boundary).
   Dropping the future is not a fence. An implementation supporting only
   one queue should reject unsupported handoffs, not pretend to test them.

## Can Candle execute inside the current engine?

Not as a drop-in CUDA backend. This is a narrower conclusion than rejecting
Candle for standalone computation. There are three independent obstacles.

1. **Build.** [Candle 0.11.1](https://docs.rs/crate/candle-core/0.11.1/source/Cargo.toml#174)
   requests `cudarc` with `dynamic-linking`. [Ribn](../crates/ribn-cuda/Cargo.toml)
   selects `dynamic-loading`. For a shared 0.19.10 resolution, the combined
   features [fail in the build script](https://docs.rs/crate/cudarc/0.19.10/source/build.rs#93).
   Reproduced by compiling that script alone with `rustc --edition 2021`,
   `--cfg 'feature="cuda-13020"'` and both linking features as separate
   `--cfg` arguments. Running it panicked at line 94; the loading-only
   control passed. This is not a full Cargo or device trial. Separate
   builds avoid unification but do not demonstrate in-process interop.
   Do not change the engine's deployment dependencies for a CPU example.
2. **Queue.** Candle's [new_with_stream](https://docs.rs/crate/candle-core/0.11.1/source/src/cuda_backend/device.rs#365)
   creates a stream, not a wrapper around the caller's stream. The helper
   accepting an existing context and stream is private. Ribn's
   [routed projection](../crates/ribn-cuda/src/qwen4/routed.rs) checks
   `Arc::ptr_eq` against the stream of the loaded weights. Even the same
   device ordinal is insufficient. The plausible reverse direction is
   to load the native weights on Candle's exported stream from the start.
   That changes setup ownership; it is not a transparent conversion.
3. **Destination.** Candle's [CUDA matmul](https://docs.rs/crate/candle-core/0.11.1/source/src/cuda_backend/mod.rs#2258)
   allocates output. [CustomOp3](https://docs.rs/crate/candle-core/0.11.1/source/src/custom_op.rs#96)
   accepts three inputs with layouts, but returns storage and shape.
   [Wrapping a CUDA slice](https://docs.rs/crate/candle-core/0.11.1/source/src/cuda_backend/mod.rs#1308)
   takes an owned slice, not the projection's borrowed output. A custom
   destination operation could work, but it would have to prove exclusive
   writes, account for workspace and respect completion. Copying every
   result to new storage would defeat the [prepared path](../crates/ribn-core/src/ops.rs)
   requirement to avoid allocations during a step.

Fixing any one of these does not fix the others. Reconsider direct
integration if a supported configuration preserves deployment, the
initialization path establishes the same queue, and a complete region can
write into reserved storage without hidden allocations or host waits.

## What should the two callers share?

Start with the [dense gated layer](../crates/ribn-models/src/layers/ffn.rs),
not the packed projection. For input `[B,H]`, gate and up weights `[I,H]`
and down weights `[H,I]`, the author writes two projections, a gated
activation and a down projection. The residual belongs to the caller.
Different implementations must agree on weight orientation, activation
(including the GELU approximation), arithmetic and output shape.

| Value | Ordinary function | Current prepared implementation |
| --- | --- | --- |
| Input | Borrowed; still usable for the residual | Read-only binding that must survive both projections and the residual |
| Gate and up | Independent values | Two disjoint `[B,I]` scratch ranges |
| Activation | Logically a new value | Overwrites gate after its last original use; up dies after activation |
| Down result | May outlive the call | Written to a caller-supplied destination |

The two intermediate ranges require `2 × B × I × element_bytes` of payload,
excluding alignment, backend workspace and output. This is a property of
that schedule, not a lower bound. If a diagnostic also returns the raw gate,
the overwrite becomes invalid. Preserve it separately, change the schedule,
or reject that variant before submission. Likewise, two references to the
same scratch range satisfy individual size checks but cannot hold both
projections. Check range relationships where scratch is bound.

**First shared implementation candidate:** validate dimensions and
activation once when binding a layer. Keep names and checkpoint lookup in
the model. Let ordinary operations produce values and the prepared path
choose destinations. Compare both with a scalar function using unequal
`H` and `I`, multiple rows and both activations. If this only shares a
few checks, keep the two functions and share tests. If another block
repeats the same binding and scheduling logic, evaluate a common operation
description then. A trait mirroring every backend call is not the goal.

A backend extension therefore needs a way to validate a binding, declare
reads and writes, and keep resources through completion. Start with a
single internal operation or whole native region. Do not standardize a
public plugin trait, external pointer ABI or shared allocator until two
implementations show what actually crosses that boundary.
