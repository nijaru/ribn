# Tensor framework design

The framework should save Rust projects from rewriting numerical functions
for each device. A caller chooses where data lives, borrows inputs and gets
results it can keep. Changing backend should not mean rewriting the math
or importing an inference runtime.

**Current evidence:** the [scoring example](../examples/tensor-cpu/README.md)
shares one function across ndarray and a CUDA test on fixed fixtures.
The [CPU search](../examples/tensor-cpu/README.md#retrieve-the-best-match-without-retaining-all-scores)
reuses its normalized projection but reduces scores one tile at a time.
CUDA still requires explicit destination bindings. The goal is a reusable
library, not exposing those bindings or renaming another library's methods.

Ribn has two independent callers. A numerical programmer wants to transform
arrays and keep intermediate results. A model author wants to reuse those
operations inside a model, sometimes replacing a whole block with a native
implementation. Neither should have to know about requests, token positions,
HTTP or a particular GPU. The [engine](inference-engine-design.md#three-ways-to-use-ribn)
remains usable without either authoring experience.

The [source review](tensor-tradeoffs.md) tests those choices against
aliasing, invalid shapes, graph rewrites and asynchronous device reuse.
The key distinction is between keeping storage alive, keeping its contents
stable and knowing when the device has finished with it.

## Start with a program, not an operator inventory

A retrieval application projects feature rows `X[B,D]` with `W[D,H]`,
normalizes each projected row and scores it against unit vectors `C[N,H]`.
It reuses the transposed candidates and keeps results from different batches.
The [runnable CPU example](../examples/tensor-cpu/README.md) uses ndarray
views and compares against Candle. The following pseudocode specifies
the math, not the floating-point evaluation order:

```rust
fn scores(x: &Tensor, w: &Tensor, candidates_t: &Tensor) -> Result<Tensor> {
    let projected = x.matmul(w)?;
    let norm = projected.square()?.sum_keepdim(1)?.sqrt()?;
    let rows = projected.broadcast_div(&norm.maximum_scalar(1e-12)?)?;
    rows.matmul(candidates_t)
}

let candidates_t = candidates.transpose(0, 1)?;
let a = scores(&first, &weights, &candidates_t)?;
let b = scores(&second, &weights, &candidates_t)?;
```

Use rank-two products and explicit broadcasting along the feature axis.
The caller chooses the denominator floor, so a zero row stays zero.
The implementation scales each projected row and its floor by the same
factor before computing the norm. Squaring even a finite FP32 projection
directly can overflow. See the [extreme inputs](../examples/tensor-cpu/src/tests.rs). The
framework supplies reduction and broadcasting, not a hidden normalization
policy. Compare full matrices as a control. When only the best match
escapes, reuse the normalized projection and reduce candidate tiles.
Check exact ties independently of rounding-sensitive rankings.
Changing `B` must not invalidate `a`. The candidate view survives dropping
the original handle. The public program contains no scratch allocation,
stream selection, model metadata or explicit graph construction.

The model caller computes `x + down(silu(gate(x)) * up(x))`. This tests
repeated inputs, residuals and composition. An ordinary dense layer must
not require an expert axis. For a routed layer, apply each expert's
nonlinearity and down projection before weighting its contribution. With
identity down, equal weights and `(gate, up)` pairs `(1, 0)` and `(0, 1)`,
the correct sum is zero. Mixing the pairs first gives `silu(0.5) * 0.5`.
A graph optimizer, a hand-written kernel and a reference can all make the
same mistake. Keep the scalar oracle independent of the implementation.

## What should be portable?

Port the **function**, not its CPU loop. The numerical caller should be
able to write the equivalent of the following without selecting kernels
or deciding whether intermediate storage can be overwritten:

```rust
let projected = x.mm(w)?;
let rows = projected.normalize_l2(1, eps)?;
let scores = rows.mm(candidates_t)?;
```

These names illustrate three operations, not three launches. Keep the
checked rank-two product distinct from general [Array API matmul](https://data-apis.org/array-api/latest/API_specification/generated/array_api.matmul.html),
which also promotes vectors and broadcasts leading axes. Preserve the
reduced axis internally during normalization. Do not silently turn
`normalize_l2` into RMSNorm: the latter uses a mean square and typically
adds epsilon inside the square root. Keep the floor explicit.

**Why not just use ndarray everywhere?** Its row loop can borrow a mutable
projection and amortize storage on CPU. Applying that same loop to a
device can mean one launch or host read per row. Conversely, making every
CPU caller build a graph merely to normalize a matrix loses the advantage
of a straightforward library function. Keep the algorithm visible as
composable operations. Let CPU mutate a private temporary and CUDA choose
a row kernel. If a caller also returns the unnormalized projection, the
same source expression must still work without corrupting it.

**What would disprove the design?** A standalone CUDA program that
reimplements scoring inside a single opaque kernel proves device execution,
not framework portability. Show the author-level composition separately
from any hand-tuned control. If both backends need different application
code, report the gap. If a direct library call covers both without new
machinery, drop the proposed Ribn abstraction. Do not freeze a public
trait until a second, different computation can be expressed without
adding workload-specific methods.

## Where preparation belongs

The same Rust function can express direct evaluation and recording. A
[small host experiment](tensor-tradeoffs.md#can-one-rust-function-also-describe-a-plan)
tested this shape, with `Rows` standing for just the two operations below:

```rust
fn scores<T: Rows>(x: &T, w: &T, c: &T, keep: bool)
    -> Result<(T, Option<T>), &'static str>
{
    let p = x.mm(w)?;
    let y = p.norm().mm(c)?;
    Ok((y, keep.then_some(p)))
}
```

This is a test of expressibility, not the public error type or a proposed
universal tensor trait. In particular, a single `T` is convenient for
symbolic nodes but a borrowed CPU matrix and an owned result have different
types. Do not force an input clone to make a signature uniform. The direct
[CPU example](../examples/tensor-cpu/src/lib.rs) already handles this well.

**What survived implementation.** The [shared function](../examples/tensor-cpu/src/compose.rs)
checks the three logical shapes and runs two products around a row
normalization. A borrowed view need not be the type of an owned result.
The CPU product returns an array; normalization consumes it and updates
it in place. The [CUDA caller](../examples/tensor-cpu/src/tests/cuda.rs)
instead binds disjoint writable views before the call. It can retain the
raw projection simply by supplying a different destination, without
branching inside the math or copying the projection.

The private interface costs more code than the original direct functions.
Its three ordered destinations expose the schedule: inserting another
operation would change the binding list. That is acceptable for a fixed
prepared chain, not for ordinary numerical authoring. Do not publish this
trait or generalize it into an operation registry. The [gated layer](tensor-tradeoffs.md#what-should-the-two-callers-share)
also needs distinct retained and temporary values. Test bounded retrieval
on a second backend before extracting any shared storage policy. Add recording only if it removes repeated planning decisions.

## What the author can rely on

| Question | First choice | Why and when to revisit |
| --- | --- | --- |
| Shape and type | Use rank-two FP32 inputs where the caller knows that much. Validate dynamic inputs on entry. Keep extents runtime-sized. | The trial removes rank and dtype checks with matrix views, not extent checks. Do not force arbitrary-rank loaders or backend selection into every Rust signature. |
| Layout | Read-only view with storage identity, offset, shape and element strides. A transpose swaps axes without copying. | Check rank, byte extent and overflow before access. Support only layouts with defined behavior. A packed block format is not a strided array of scalar low-bit elements. |
| Ownership | An ordinary value keeps its storage alive. Cloning a handle or making a view does not authorize writes. Results have value semantics. | A surviving transpose defeats reuse based on the lifetime of the original variable. Defer public mutation; internal reuse needs proof there are no conflicting readers. |
| Errors | Fallible operations identify the operation, operand and incompatible shapes or devices. Reject unsupported combinations before dispatch. | A missing implementation must not trigger a surprise transfer or a silent precision change. |
| Placement | Pick the device at construction or explicit transfer. Use the same expression on supported devices. | Require a second implementation before fixing a general backend trait. A CPU reference is not a GPU fallback policy. |
| Execution | Start with direct evaluation. Readback observes completed work. Do not promise one allocation, launch or synchronization per operation. | If composition forces materializations, compare a fused native region with deferred evaluation. Add graph machinery only for work it actually removes. |

Keep numerical behavior separate from physical scheduling. A reduction
can have a tolerance or an ordered accumulation requirement. The
[projection counterexample](tensor-tradeoffs.md#when-does-the-scalar-oracle-stop-deciding-correctness)
shows why a single final tolerance cannot define every operation. Do not infer
permission to reassociate from shape or dtype. The [packed projection](inference-engine-design.md#authoring-a-routed-projection)
is a stress test for that distinction, not the framework's base vocabulary.

## What stays below the API

```text
numerical function ──┐
model layer ─────────┴─→ checked tensor operations ──→ device implementation
model-specific block ──→ optional native region ────→ same device resources
```

The [existing descriptors](../crates/ribn-core/src/ops.rs) name buffers
and shapes. They do not retain an allocation or encode arbitrary strides.
A cloned `TensorViewMut` is not proof of exclusive access. Keep these as
execution details. Never return an arena offset as an owning tensor after
the arena can reset. An adapter must preserve the layout, explicitly
materialize a supported layout within budget, or reject the binding.

For an asynchronous backend, distinguish the last Rust handle from the
last device read. If a submission reads a transpose and the user drops
both handles, the backend must still retain the storage through that read.
If a second invocation needs the same output slot while the first result
is live, use separate budgeted storage or reject the binding before writes.
A borrowed native result can stay scoped to the executor; exporting it as
an ordinary value requires a real lifetime guarantee. After partial enqueue,
follow the [execution owner's settlement rules](resource-protocol.md#current-boundary).
The tensor layer does not acquire request permits or schedule sequences.

Do not start by porting the engine to a tensor API. Reuse an existing
operation when its shape, layout and ownership contract fits. Leave an
optimized region intact when decomposing it would expand packed weights,
lose arithmetic guarantees or duplicate device storage. The first GPU
trial must account for conversions, allocations and host waits at the join.

## Compare the whole program across ecosystems

Use Rust libraries to decide what to reuse. Judge the user experience and
execution against the strongest relevant alternatives regardless of language.
For the scoring example, the authoring baseline is:

```python
torch.nn.functional.normalize(x @ w, dim=1, eps=1e-12) @ candidates.T
```

[PyTorch normalize](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.normalize.html)
specifies the same denominator floor. The expression names the user's
intent more directly than either CPU implementation. That argues for a
composable normalization function, not a special retrieval API. A matching
formula does not establish overflow behavior. The [PyTorch control](../benchmarks/tensor_scores.py)
found that both eager and compiled CPU normalization returned zeros for
a pair of `1e20` values, even though the norm fits FP32. The scaled
expression passed. Compare equivalent numerical behavior first; keep
the shorter expression as an ergonomics reference, not a correctness
oracle. See [reproduction and scope](../examples/tensor-cpu/README.md#pytorch-control).

| Design question | Comparison | What to test |
| --- | --- | --- |
| Does compilation remove intermediates? | PyTorch eager versus compiled execution of the same function | Separate first call, warm reuse and a changed batch. Report materializations and synchronization, not just launch time. |
| When is reuse allowed? | [JAX buffer donation](https://docs.jax.dev/en/latest/buffer_donation.html) | Preserve the reusable candidates and first result. Compare donated inputs only when the caller can give them up. |
| Where does evaluation happen? | [MLX lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html) | On Apple, force both outputs to complete before timing ends. Distinguish graph construction from execution. |
| When does row fusion help? | [Triton's fused softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) | Borrow the data-movement analysis, not the softmax math. Compare scaled normalization for rows that fit on chip and rows requiring multiple passes. |

These are design references, not measured results or a requirement to
install every framework. Choose a direct competitor for each performance
claim. Match precision, input layout, observable outputs and residency.

## Build versus adopt

For the CPU example, use ndarray 0.17.2 directly. Its rank-two views
and exclusive row mutation suffice without a new tensor type. Candle
0.11.1 remains a test dependency for the same expression. This is an
authoring decision, not a speed ranking or a common backend selection. The [backend comparison](competitive-design.md#build-adopt-or-integrate)
covers fusion, replay and external execution.

| Alternative | What it gives the caller | Deciding test |
| --- | --- | --- |
| [Candle Tensor](https://docs.rs/candle-core/0.11.1/candle_core/struct.Tensor.html) | Fallible tensor operations with runtime shapes and device support. Closest starting point. | Try the example unwrapped. Check [mutation through sibling handles](tensor-tradeoffs.md#can-a-retained-view-change) before promising immutable results. Do not re-export the same methods. |
| [Burn Tensor](https://docs.rs/burn/0.22.1/burn/tensor/struct.Tensor.html) | Rank in the Rust type. A useful alternative to dynamic rank. | Compare a rank-two function, a reduction retaining rank and dimensions read at runtime. Count checks actually removed, not just type annotations. |
| [ndarray](https://docs.rs/ndarray/0.17.2/ndarray/struct.ArrayBase.html) and [faer](https://docs.rs/faer/0.24.4/faer/) | Owned arrays, borrowed views and established CPU linear algebra. | Prefer existing CPU math if it handles the required strides. A borrowed matrix view alone cannot carry asynchronous device ownership. |
| [Luminal](competitive-design.md#luminal-is-the-strongest-alternative-to-owning-a-planner) | A compiler and runtime that can bind external CUDA resources. | Consider a whole repeated region if direct composition cannot meet the memory or launch requirements. Compare with the native region, including preparation and retained results. |
| Keep today's operation interface | No migration or second allocator. | Valid for the engine alone. It fails the standalone program if the author must manage scratch offsets, a weight registry or a scheduler. |

The product decision is to build the framework. The implementation decision
is per capability: reuse existing math, storage or execution where it fits.
A [pointwise fusion comparison](tensor-tradeoffs.md#does-pointwise-composition-need-a-graph-compiler)
does not establish a need for a compiler.

Choosing an authoring library does not select the engine runtime.
[Candle's CUDA integration constraints](tensor-tradeoffs.md#can-candle-execute-inside-the-current-engine)
do not apply to its CPU use. Conversely, the [standalone CUDA control](../examples/tensor-cpu/README.md#native-cuda-control)
uses Rust device code and cuBLAS without a tensor framework. That proves
the kernel path, not the usability of an authoring API. The [dense layer
comparison](tensor-tradeoffs.md#what-should-the-two-callers-share) shows
where the callers can share math without sharing storage.
Use the [extraction criteria](roadmap.md#when-to-extract-a-library) before
adding a Ribn abstraction.
