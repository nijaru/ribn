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

## When does the scalar oracle stop deciding correctness?

Take a single input row `[2²⁴, 1, −2²⁴]`, one column of unit weights
and one candidate `[1]`. The exact dot product is one. With round-to-nearest,
ties-to-even FP32 additions, both of these are possible:

```text
round(round(2²⁴ + 1) − 2²⁴) = 0
round(round(2²⁴ − 2²⁴) + 1) = 1
```

The final normalized score is respectively zero or one. There is no
overflow, reduced precision input or layout error. Fixing normalization
alone cannot restore the lost term. This is a scalar counterexample, not
a claim about which reduction a particular GPU implements. Even
[batched versus sliced products](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html)
can differ. A blanket `1e-6` threshold would confuse a change in reduction
order with a broken kernel. Raising it to one would miss a zeroed result.

Keep three distinct checks:

1. **Projection.** Use small exact integer products with bounded partial
   sums for layout and indexing tests. For cancellation probes, record
   the projected row, FP64 reference, input and accumulator precision,
   and whether the implementation promises a reduction order. If it
   promises one, check that order independently. A different result is
   not automatically acceptable just because the input is ill-conditioned.
2. **Normalization.** Inject known rows directly. Include zero, a single
   `ε/4` component, two `0.8ε` components and two FP32 maxima. For the
   last pair expect two components near `1/√2`, not zeros. Check the
   denominator floor rather than requiring unit norm for every nonzero
   row. A naive square-and-reduce is not an equivalent fallback.
3. **End to end.** Retain the original full-matrix fixtures and their
   threshold. Publish the cancellation case separately. To localize an
   unexpected mismatch, apply the independent normalization to the actual
   projected row, then compare the final product. Keep diagnostic copies
   out of timed execution. If the application requires stable ranking,
   also check near ties; matrix error alone does not establish rank order.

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

### Does pointwise composition need a graph compiler?

The [SwiGLU experiment](../benchmarks/tensor-region/compare.rs) compares
`a = g / (1 + exp(-g)); y = a * up` with and without returning `a` too.
This is the split-input [CPU formula](../crates/ribn-core/src/cpu_ref.rs),
not the entire FFN. Run on Apple arm64 with LLVM 23 tools on `PATH`:

```sh
PATH="$(brew --prefix llvm)/bin:$PATH" SHOW_ASM=1 bash benchmarks/tensor-region/run.sh
```

The [MLIR input](../benchmarks/tensor-region/swiglu.mlir) starts with two
`linalg.generic` operations, not a fused kernel. Without fusion, bufferization
allocated a temporary for the private activation. Elementwise fusion removed
both the allocation and the second loop. Returning `a` instead let both
pipelines write directly to caller storage, but both kept two loops. This
is a result for these passes, not a limitation of MLIR. Only allocation-free
MLIR objects from the fusion pipeline ran. Rust's split control used a
preallocated temporary. The composed Rust iterator wrote both results in
one pass: the arm64 loop stores the quotient, multiplies and stores the
product. Both toolchains still called scalar `expf`.

M3 Max, rustc 1.100.1 (LLVM 23.1.5), Homebrew LLVM 23.1.7, native CPU,
no fast math. Ranges of three process medians, ns/element, lower is better:

| Elements | Return `a` | Rust split | Rust fused loop | Rust iterators | MLIR AOT |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 16,384 | no | 1.397–1.439 | 1.305–1.355 | 1.308–1.351 | 1.313–1.402 |
| 16,384 | yes | 1.386–1.438 | 1.394–1.450 | 1.353–1.389 | 1.388–1.448 |
| 1,048,576 | no | 1.408–1.448 | 1.324–1.350 | 1.324–1.352 | 1.335–1.365 |
| 1,048,576 | yes | 1.416–1.447 | 1.379–1.411 | 1.348–1.390 | 1.409–1.455 |

Rotate all four implementations for 12 timed rounds after one warmup.
Include invocation and descriptor construction, exclude compilation, storage
allocation and checks. All returned values matched the scalar formula bit
for bit on the fixture, including 512 and 32,769 elements. This tests lowering,
not independent accuracy of `exp`. The generated objects link into a Rust
binary without an MLIR runtime or a change to the workspace build.

**Decision:** use ordinary Rust composition as the CPU pointwise baseline.
This result does not justify a graph IR or a mandatory LLVM dependency. The
next useful comparison crosses a reduction and opaque matrix products:
can the scoring program below reuse a prepared destination across batches,
preserve requested intermediates and avoid copies of the transpose? Compare
against direct destination binding, not just separately allocated eager ops.
Do not infer CUDA, packed Qwen4 or end-to-end inference performance here.

## Can one Rust function also describe a plan?

A disposable Rust 1.100.1 probe ran the [same function](tensor-design.md#where-preparation-belongs)
on owned CPU matrices and on symbolic handles recording two matrix
products and a normalization. It recorded once per requested output set
and replayed batches of two rows then one, retaining the first result.
Both evaluators used the same scalar math. This tests scheduling, not
numerical independence, CUDA performance or allocation-free execution.

Name the values `P = XW`, `Q = normalize(P)`, `Y = QCᵀ`. A naive planner
counted only later operations as readers. It moved the private projected
matrix into normalization at its apparent last use. Both calls still
produced the expected scores. The diagnostic call lost its other output.

| Requested results | Can Q overwrite P in this schedule? | Probe result after accounting for outputs |
| --- | --- | --- |
| Y | Yes, P is private and dead after normalization. | Moved storage; no projection clone. |
| Y and P | No, returning P is a use after normalization. | Cloned once for Q and preserved P. |

The clone was a property of the prototype, not a requirement. A prepared
implementation can project directly into the requested raw output and
normalize into a separate scratch range. For FP32, these two matrices
then occupy `2 × B × H × 4` bytes while both are live, plus any separate
workspaces. A fused consumer might avoid materializing Q. For this simple
chain the following rule suffices:

1. Treat requested results as reads at function exit. Account for later
   reads through views of the same storage, not just identical node IDs.
2. Overwrite only a private, writable range after its last conflicting
   read, and only for an operation supporting that exact overlap.
3. Otherwise bind a disjoint destination or reject before submission.
   A second invocation still cannot use a previous live output as scratch.

This is narrower than [MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/):
the probe had no arbitrary views, asynchronous readers or alias analysis.
A direct routine can implement the same decision with two bindings. A
general planner has not earned its cost here.

### Recording is a separate scope

Two independent recorders both assigned input ID zero. A bare integer
would have accepted a foreign operand. A runtime recorder identity check
rejected the mix. A second compile-only probe used a private constructor,
an invariant lifetime on both recorder and node, and a higher-ranked entry:

```rust
struct Scope<'s>(PhantomData<fn(&'s ()) -> &'s ()>);
struct Node<'s>(PhantomData<fn(&'s ()) -> &'s ()>);
fn record<R>(f: impl for<'s> FnOnce(Scope<'s>) -> R) -> R {
    f(Scope(PhantomData))
}
```

With `input(&self) -> Node<'s>` and `finish(self, Node<'s>) -> usize`
on `Scope<'s>`, finishing a local node compiled. Returning the node from
`record` failed the lifetime check and finishing a nested recorder's node
in the outer scope failed with E0521. This addresses a class of
[tracer leaks](https://docs.jax.dev/en/latest/errors.html#jax.errors.UnexpectedTracerError)
without putting lifetimes on ordinary owned results. It does not prove
that a plan can bind any runtime buffer or that device work has completed.

Finally, a recorded Rust branch reflects the value observed at recording
time. A batch-dependent fast path traced at `B=1` is not valid at `B=2`
without a guard or both paths represented. The probe could change batches
because it had no such branch. As in [PyTorch export](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export/api_reference.html),
state the allowed shape range. Test the boundary and the first rejected
size before claiming dynamic reuse. Do not silently record a new plan
inside an admitted engine step.

## What should a native operation replace?

A fused implementation should replace **a meaning**, not just a familiar
sequence of kernel names. [StableHLO composite](https://openxla.org/stablehlo/spec#composite)
permits decomposition when it preserves semantics. An opaque call is
different: [JAX FFI](https://docs.jax.dev/en/latest/ffi.html) cannot infer
arbitrary transformations, and [PyTorch custom operators](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)
need accurate mutation, aliasing and output metadata. Neither implies
Ribn should build a compiler.

For the first device implementation, resolve these questions in ordinary
Rust, before considering a registry or IR:

| Decision | Scoring example | Counterexample to a shortcut |
| --- | --- | --- |
| What is observable? | Scores only, or scores plus the raw projection in a diagnostic run | An in-place normalization destroys a requested projection. |
| Which implementation is legal? | Check arithmetic, axis, dtype, layout and placement before choosing a row kernel or decomposition. | Contiguous inputs and a transposed submatrix can have identical extents. |
| Who pays for a copy? | Standalone code may allocate a fresh result. A prepared invocation must have reserved it. | [XLA copy protection](https://openxla.org/xla/aliasing) can allocate when a planned alias is not donated. A plan that fits only if a caller gives up a live value is not a feasible bounded plan. |
| What if no implementation fits? | Reject before enqueue or select a validated same-device alternative before starting. | A failed launch after a previous write is not permission to replay the region or transfer it to CPU. |

The strongest alternative is a compiler-first backend that can see both
uses of a projection and choose storage automatically. Prefer it if it
can express both result sets, bound the cost when inputs are retained,
and preserve numerical semantics with less backend-specific code. The
direct design wins neither fusion nor portability by construction.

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

The [dense CPU check](../crates/ribn-models/src/layers/ffn/tests.rs)
expands both activations by hand in FP64 for two rows, H=2 and I=3.
Fresh and preallocated execution share the same operation sequence, so
their agreement alone is not the oracle. Each leaves the input available
for the residual. The private diagnostic uses a third 24-byte destination
to keep the raw gate. Reusing up instead would save that space, but the
split activation contract only guarantees in-place writes to gate.
The normal Gemma schedule still uses two ranges. Validation checks the
active spans against the arena cursor, not allocation identity or stale
handles after reset. External storage remains the backend's responsibility.

**First shared implementation candidate:** validate dimensions and
activation once when binding a layer. Keep names and checkpoint lookup in
the model. Let ordinary operations produce values and the prepared path
choose destinations. Compare both with a scalar function using unequal
`H` and `I`, multiple rows and both activations. If this only shares a
few checks, keep the two functions and share tests. If another block
repeats the same binding and scheduling logic, evaluate a common operation
description then. A trait mirroring every backend call is not the goal.

### What survived the routed comparison?

The [portable block](../crates/ribn-models/src/layers/moe.rs) now expands
each token into K unweighted rows, keeps the same slot order through
activation, then sums K weighted down projections. The [scalar test](../crates/ribn-models/src/layers/moe/tests.rs)
caught an error shared by the original reference and device algorithms:
mixing (1,0) and (0,1) before SwiGLU gave 0.15561484 in the first output
instead of zero. Nonuniform routes reverse rank between rows and exercise
both activations. For B tokens and intermediate width I, gate/up and
activation now cost 3 × B × K × I FP32 elements, excluding alignment,
routing and output. Preparation and execution use the same sizing routine.

Keep this operation separate from [packed Qwen4](../crates/ribn-cuda/src/qwen4/routed.rs).
The portable caller owns the FP32 destination and selects experts inside
the block. Qwen4 receives eight ranked pairs per row, distinguishes
prefill from decode even at equal widths, checks the weight stream and
returns a BF16 view borrowing its executor. A caller retaining that result
across another projection must first copy it to separately budgeted storage.
Sharing a destination list would hide that difference without removing
a projection or a binding. Revisit if a second packed caller can use the
same ownership and arithmetic contract.

[DLPack](https://dmlc.github.io/dlpack/latest/python_spec.html) is a
candidate for exchanging dense strided arrays. Its stream handshake can
order an import; it does not promise an immutable snapshot or convey the
meaning of packed weights. [IREE timelines](https://iree.dev/developers/design-docs/invocation-execution-model/)
illustrate why dependencies matter more than assuming a fixed queue.
Do not expose either interface until a concrete external caller needs it.

A backend extension therefore needs a way to validate a binding, declare
reads and writes, and keep resources through completion. Start with a
single internal operation or whole native region. Do not standardize a
public plugin trait, external pointer ABI or shared allocator until two
implementations show what actually crosses that boundary.
