# Resource, submission and snapshot protocol

## Current boundary

The [runtime](architecture.md) runs one synchronous step at a time.
These rules govern current code; the older protocols below are design records.

### Admission and delivery

For HTTP, the transport owns a connection until completion, disconnection
or deadline. Embedded callers and local generation need no connection.
Generation separately acquires a nonblocking admission permit before blocking
preparation. Preparation, worker state and the response stream share the
lease; cancelling a caller cannot release capacity still held by a blocking
job. Publication and drain are serialized. A prepared request that loses the
race to drain cannot enter the worker.

Start drain synchronously when HTTP acceptance ends, before connection
grace. Reserve one control slot at startup so a full command queue cannot
delay closure or lose the drain marker if the waiter is cancelled. Already
published work stays ahead of that marker. Connection grace allows delivery
but grants no right to publish. The receipt covers the execution owner and
arena, not retained response streams or independently running CPU preparation.
Those keep their permits until released. Neither HTTP abandonment nor a
dropped drain waiter interrupts synchronous execution.

Measure admission occupancy from the permit pool, not the scheduler.
A permit remains occupied until its last holder releases it, even after
worker completion. Count a rejection once at the failed reservation or
publication boundary. Invalid input and HTTP transport limits are not
engine admission rejections. Readiness does not imply available permits.

Observe preparation and post-preparation wait together, once per request
at the first runner call that includes it, after pre-step cancellation.
Include non-emitting prompt chunks and prefix restores. Rejections and
requests cancelled or lost before entry contribute neither sample.
Cancellation or failure after entry does not retract them. Preparation
ends before publication; wait includes publication, queueing, scheduling
and mask preparation. Neither interval measures delivery or GPU time.
Use fixed buckets without request labels. A scrape copies both distributions
together; it need not be simultaneous with other counters.

Each published request owns one execution outcome until completion,
cancellation or failure. An unpublished request owns none. Losing the
worker fails unresolved publications, including commands not yet received.
These outcomes describe worker execution, not receipt by a consumer or
physical retirement. Only successful drain certifies reclamation.

The execution thread owns the scheduler, runner and active streams. It services
a bounded number of commands between steps. Each mailbox allows 64 ordinary
events and reserves two slots for final output and termination. A closed
receiver or exhausted ordinary capacity cancels the request rather than
blocking the worker. Retaining an unread stream holds admission even after
execution finishes. This is a count bound, not a byte budget for the process.
For recipient-framed chat the request stream applies a model-owned filter
as it reads the mailbox. Hidden tokens still consume channel capacity and
generation budget. They are counted in terminal usage but never returned
by that stream. A framing error closes the receiver and fails only the
affected stream; the worker observes ordinary disconnection.
Dropping a [request stream](../crates/ribn-engine/src/lib.rs) signals cancellation.
A final text flush has no sampled token ID. Consumers append the text but
must not increment the token count for that event. A closed mailbox without
a terminal event reports failure, not successful completion.

Only values crossing into the execution thread must be `Send`. A worker-local
runner may borrow an owner moved to that thread. Construction waits for
runner preparation and validation of the scheduler, arena and tokenizer
binding. On drain, drop the runner before its owner and both before
publishing the drain receipt.

### State and settlement

- Validate unique live IDs, sampling controls and the entire requested context
  before enqueue. Size capacity conservatively for every running sequence at
  maximum length. Physical pages are acquired as needed. No preemption or
  dynamic overcommit is assumed.
- A logical KV block owns one contiguous page run in group order. Free runs
  coalesce only after pages are safe to reclaim. Reuse requires every group
  to be cacheable and no recurrent or sparse-index state. Pin a matched prefix before pressure
  eviction. Leave at least one prompt token to produce logits. On failed
  admission, release temporary allocations and pins without losing the waiter.
- KV page IDs are a shared snapshot, not a lease. Extend the table on
  growth and redirect deduplicated blocks to the canonical pages before
  the next plan. Retaining an old plan preserves its IDs, not page validity.
- The scheduler retains the immutable plan through settlement. Filter rows
  cancelled before execution; abandon an entirely cancelled, unexecuted plan
  explicitly. Never submit a cancelled row after its storage can be reused.
- Successful runner return is synchronous completion. Validate step identity,
  one sampled token per surviving emitter and requested logprob reports before
  advancing state. Retire the completion fence, publish eligible full blocks
  and release finished state. Fence IDs do not authorize overlapping steps.
  On execution or settlement failure stop the owner, not just the affected row.
  The generic CUDA runner guards a step from forward encoding through
  sampling. A failed step cannot retry with partial KV writes or a cached
  FP8 allocation whose initialization may not have run. Host launch
  descriptors can be recycled once submitted; the backend retains all
  referenced device storage and modules through synchronization.
- `Scheduler::settled_inputs` counts surviving prompt and continuation
  inputs only after successful settlement. Include the initial prefix
  match once, separately from evaluated prompt rows. Newly published
  blocks are not reuse. A later cancellation does not undo settled work.
  The execution owner publishes the [aggregate counters](serving.md)
  before delivering the step's events.
- On a healthy worker, each request that entered the runner gets one
  `ModelRunner::retire_request` call before terminal delivery and before
  another plan can reuse its grant. This includes non-emitting chunks,
  stop matches, request-local failures and disconnects. No callback for
  requests cancelled before entry. Retire private bindings, not published
  checkpoints. This synchronous notification is not a device fence. On
  owner failure, stop and tear down the runner instead of calling back
  into potentially faulted state.
- Drain closes admission and waits for worker teardown. Flush unpinned cache
  entries and check full page recovery before reporting success. Observers
  share the terminal result. Drain does not wait for a client to consume
  already delivered output or promise to interrupt a device call.

### Host rejection control

[Partial settlement](../crates/ribn-core/tests/partial_settlement.rs)
tests the current one-token boundary, not a multi-token receipt. A
deterministic target evaluates six draft inputs in private storage.
Only the matching prefix survives verification. A staged state enters
the scheduler's pages only when its token becomes an ordinary planned
input. Zero matches still produce the target correction. The last
sampled token is not yet an input, and only complete committed blocks
can enter the radix cache.

The test sweeps zero through six matches on paged and hybrid layouts,
then cancels after one through seven outputs with five matches. It
compares a surviving peer and a probe of the draft branch with cold
execution, checks actual reuse depth, and recovers every page. The
fixture charges physical evaluations separately from settled inputs.
It drives the same retirement hook as the worker between synchronous calls.
This is not evidence of device rollback, stochastic equivalence or
speculative serving.

### Hybrid state and placement

For an indexed layout the scheduler partitions an initially free arena into
equal per-request address ranges sized for the configured context. It claims
pages only as planned tokens require them. Recurrent pages have request
lifetime. The compressed index is an independent byte stream in entry order,
with slots packed in declaration order inside each entry. A partial entry
counts; crossing a physical page may split an entry. Its page table, unlike
the KV table, never rounds each KV block up to a new page. KV blocks remain
contiguous. New pages for a step are claimed together before exposing any
table. Cancellation and completion release all three resources. No partial
state is published to the prefix cache. A page claim is not a GPU mapping
or evidence that a shipped model implements sparse attention.
`StateLayout::index_entry_spans` resolves complete or partial entries only
within the planned history. At position zero the CPU reference clears
recurrent carry keyed to the recycled lane before executing any rows.

Device-bound weights and host row lookups have different owners. Loading a
host lookup must not copy the entire tensor into a staging store or implicitly
upload it. The lookup retains its source and charges the logical table size
separately from device-bound payload. A lookup read is bounded by the caller's
row buffer. [WeightStore](../crates/ribn-core/src/weights.rs) accepts dense
provider-backed matrices and [IQ4_NL tables](../crates/ribn-core/src/weights/iq4.rs)
from a canonical single-table second GGUF shard. The latter checks the
expected split directory and file length, not payload identity. Decoding
uses caller-owned packed and FP32 row buffers. Neither path changes Gemma
placement or implements expert spill or GPU lookup kernels.

The [Glimmer runner](../crates/ribn-cuda/src/glimmer/runner.rs) leases its
single, non-shareable KV allocation as one recurrent grant. The arena
charges all 52 layers including the two extra full-attention positions.
Serving limits prompt plus output to 2,048 tokens. A continuation requires
the same request ID, exact next position and complete ordered grant.
Retirement clears the request binding. Position zero resets the visible
history, not the physical allocation.
The runner synchronizes before returning logits for host sampling.
Weights and temporary device allocations are outside the KV grant.
At startup the runner synchronizes its default stream before checking free
device memory once, so a prior decoder's stream-ordered frees can retire
before placement selection and KV allocation.
With at least 18 GiB free it loads all decoder and output weights; otherwise
it loads only layer zero and stages other weights on demand. The stream
synchronizes before readiness. This threshold is not a memory reservation:
a failed upload aborts startup rather than retrying with a partial set.

For the pinned Qwen4 GGUF, the [base decoder upload](../crates/ribn-cuda/src/qwen4.rs)
checks the peak upload payload against a caller-supplied weight allowance
before allocation. The model filters out the host embedding and prediction
block. The 30 GDN inputs replace their Q5_K blocks with prepared tiles;
the 80 routed gate/up banks transpose their IQ4_XS headers and code
pairs in place, eight channels per block. This uses 8,704 bytes of
block-local shared memory, no additional device allocation. Other
tensors retain file layout. The 19,608,941,056-byte resident
allocation is shared by both lanes. One 1,441,792-byte device stripe brings
the upload peak to 19,610,382,848 bytes and drops before workspace binding.
The serving workspace exceeds this temporary charge; do not add both peaks.
The CUDA owner synchronizes each bounded transfer before staging reuse and
publishes borrowed tensor views only after the entire upload succeeds.
Failure drops the partial allocation. Weight residency alone reserves no
request state or scratch and does not authorize admission.

The [Qwen4 routed branch](../crates/ribn-cuda/src/qwen4/routed.rs) borrows
those weights and reserves 49,664 bytes per row of workspace capacity:
4,608 for reusable Q8 groups, 8,192 for BF16 activations, 32,768 for rank
slots and 4,096 for output. Input rows, router IDs and coefficients are
caller-owned views on the same stream. For prefill of 32 or 64–256 rows, the
output allocation holds the expert grouping plan until gate/up and down
have scattered to their original rank slots. The final weighted reduction
overwrites the plan on the same stream. The output borrows the workspace;
enqueuing kernels does not establish completion. Reuse follows stream order
and publication requires a successful completion check.

The [packed Qwen4 MoE](../crates/ribn-cuda/src/qwen4/routed/moe.rs)
includes that workspace, not a second copy. Its additional payload is
40 × 257 × 2,048 BF16 router weights, a 32 MiB cuBLASLt workspace and
5,162 bytes per row for scores, IDs, coefficients, shared gate and output.
The shared expert reuses the routed activation and Q8 buffers after rank
reduction. Preparation binds exact GEMM shapes from two rows through the
configured maximum (at most 256) and accepts decode batches up to capacity.
At capacity `C >= 64`, reserve [wide projection buffers](../crates/ribn-cuda/src/qwen4/wide.rs):
25,165,824 weight bytes, `4096*C` activation bytes and `49152 + 4*C`
scale bytes. Prepare exact FP8 shapes from 64 through `C` before use.
Prefills of at least 64 rows reuse them for GDN, attention and shared experts,
one projection at a time on the same stream. QKV banks share one output
layout. FP8 descriptors share the existing Lt workspace. The GDN rate
projection borrows the idle output buffer; shared gate/up borrow routed
activations and shared output before down. Calls below 64 rows use packed
arithmetic even on that binding. Serving prepares 256 rows.

The caller supplies mixed rows,
injection coefficients and four unpublished residual branches per row on
the same stream. Injection mutates those branches in place. A failed
enqueue or completion invalidates the candidate, not the last committed
state.

The [Qwen4 GDN prefix](../crates/ribn-cuda/src/qwen4/block/prefix.rs)
reuses one projection, scan and MoE workspace across blocks 0–2.
Reserve 270,336 device bytes per 32-row scan tile, rounding prepared
capacity up to whole tiles. Each active tile prepares its own matrices
from layer inputs in parallel. One application launch on the same stream
advances all tiles in token order. Each warp holds 16 carry rows in 8 KiB
of block-local memory and writes back once after the final tile. The
workspace belongs to the prepared decoder, not to each history.
PLE and router GEMMs share the same 32 MiB scratch in stream order. Reserve
pinned staging separately: one 8,192-byte lookup pair for decode and one
per prepared prefill row. Each buffer waits for its previous transfer
event before refill. Neither host table is staged in full.

Each sequence owns three independent GDN histories (32 × 128 × 128 FP32
matrix entries and three 8,192-channel FP32 convolution rows per layer),
nine 8,192-channel FP32 PLE history rows and the host token suffix.
One row advances decode; prefill must fit the prepared capacity. The
prefix consumes all histories together and updates them in place. Caller
branches must be unpublished BF16 storage on the weight stream. The
candidate successor may feed subsequent ordered work but enqueue success
cannot publish it. On failure retire the branches and histories after
outstanding uses finish; there is no rollback copy. Interleaved histories
do not imply physical batching or serving admission.

The default dense path adds block 3 to that same workspace. Its sequence
owns the prefix state, a position and two fixed E4M3 arrays of 2,048 × 512
bytes each. Reject a call crossing 2,048 tokens before lookup or device work.
Decode selects the short reduction through 256 visible keys and the dense
split reduction above that, independently per lane. The upper bound covers
four 16-key tiles per split. All visible keys participate. Dense split
attention borrows 528,384 bytes of the idle GEMM workspace for 16 heads
× 32 splits × 258 FP32 values. Eight CTAs per head produce disjoint
partials. A second kernel merges them in split order before another
lane or projection can reuse that storage on the same stream.
Only the new suffix is written. The position advances with the candidate
state, never independently of the GDN and PLE histories. No sparse index
is retained, so the state cannot continue into sparse execution.

The packed base decoder advances all ten groups under one position. Its
per-sequence allowance covers 30 recurrent histories, ten KV pairs and
one PLE history. All groups reuse the same physical scratch. The caller
supplies branch rows and one unpublished FP32 vocabulary row per sequence
on the weight stream. A single sequence projects its last row. A decode
pair packs one token from each of two independently validated histories,
not a two-token suffix. Each stateful operation uses its own history and
position; the two heads read distinct branch rows in invocation order. Neither the logits nor the in-place continuation are committed by
enqueue. The caller must observe successful completion before publication.

The [direct sparse decoder](../benchmarks/qwen4-qualification.md#sparse-prefill)
must opt in **before** prefill. Each attention layer retains 2,112 KV rows,
528 four-token E4M3 index entries and a 128-element FP32 partial sum.
Only complete entries participate in ranking. Read the top 512 in score
order, breaking ties by lower block ID, then the zero to three unpooled
KV rows in position order. A chunk may append all its KV and index keys
first, but query position `p` ranks only the first `floor((p+1)/4)` entries.
Rows through key 2,048 use dense attention. Each later row owns 512
scratch IDs until its attention finishes. Decode lanes reuse the same
scratch in stream order. Reject a history from the other layout or any
call ending past 2,112 before lookup. Neither layout exposes independently reusable KV pages.

An optional single dense lane may reserve one complete prefix checkpoint
at a fixed 768- or 1,024-token chunk boundary. Reserve 66,158,592 bytes
plus 10,240 per checkpoint token outside live grants, plus a bounded
host key and two PLE tokens. A pending replacement may hold a second
host key. No sparse, paired or multi-tenant HTTP reuse. The operator
must opt into sharing within a single trust domain.

The scheduler matches the runner's published key by namespace and all
prefix IDs before admission. Leave a nonempty suffix, preserve chunk
boundaries and grant the entire live state as on a miss. On restore,
retire graph bindings and copy complete state into fresh storage; never
advance the saved image. On a miss only a non-emitting boundary may
replace it. A synchronous copy fence precedes key publication. The
worker cannot plan again until successful step completion. Failure
faults the owner; cancellation before submission does no work, and
later cancellation does not invalidate an already completed prefix.
Dropping the owner releases the reservation. Report restored tokens
after completion, not on lookup. Report fixed device checkpoint capacity
at binding, even before a key is ready. It is additional to the arena.
Radix pages instead occupy part of the arena; use its page size to
convert them to bytes. Neither capacity measures allocator peak or
certifies retirement.

The Qwen4 serving plan fixes the layout for all lanes before loading.
The default dense slot costs 1,330 logical pages. An indexed slot costs
1,350, including the entire KV, index pool and partial sums in the same
non-cacheable grant as GDN and PLE. The scheduler never grants separate
index pages for this layout. Each slot starts at its slot number times
its page count in a dedicated arena. These are exclusive grants, not CUDA
addresses. Validate the whole step, including distinct requests and slots,
before taking any history. A missing row does not release its slot. Each
request takes a fixed 256-token prefill chunk or the entire shorter
remainder. The aggregate step budget is 256 for one lane, 257 for two.
One decode therefore leaves room for a full chunk. Two prefills must
still fit together or defer without splitting the next chunk, reserving
a new slot or bypassing the waiter. A single 257-token row is invalid.
Mixed steps run serially with separate logits. A dense runner owns one
private stream and may retain one CUDA graph for a solo step, regardless
of configured capacity. Bind it to the validated history slot, not the
step row. Retire it before reset, slot change, non-replay work or a
two-request step, including when the other history remains live.
The first hybrid group stays eager and publishes the decode position in
one four-byte workspace scalar. Only emitting single-token steps may
replay the remaining groups and head. At 257 visible keys, retire the
short graph before capturing split attention. Both dense kernels read
the current position from the same scalar. The graph
borrows the same model, scratch, branch row, history and logits until
retirement. Drop it before replacing the grant or releasing those buffers.
Only one topology is retained at a time. Driver storage is not included in
tensor payload bytes. A capture or launch failure faults the worker;
never retry a partially advanced step.

Reserve a full FP32 score row and one four-byte device result per lane.
After eager execution or replay, plain greedy rows without masks or
logprob requests select on the same stream and copy only the token ID.
Lowest ID wins ties. Any nonfinite score produces an out-of-range sentinel
and faults the step, even if that score could not win. Other emitting rows
copy the full row for host validation and sampling. Synchronize before
consuming either result; publish nothing until all rows succeed.
For a non-emitting prompt chunk, the packed runner may stop after the last layer appends KV and
updates any sparse index. The branch buffer is then scratch, not an
output. Neither logits nor a sampled token are consumed for that chunk.
The worker waits for stream completion and returns one receipt
keyed by request ID; a partial failure faults the worker. Position zero always
starts empty, even after cancellation or request ID reuse. Other steps must
match the live request and exact position. On normal retirement, drop
any graph bound to the retiring lane before dropping its decoder state.
The independent checkpoint and surviving lane remain valid. Stream-ordered
frees need not return memory to the driver immediately.

Regression owners: [core invariants](../crates/ribn-core/tests/core_invariants.rs),
[weight placement](../crates/ribn-core/tests/weight_placement.rs),
[engine contracts](../crates/ribn-server/tests/server_contract.rs) and
[transport tests](../crates/ribn-server/src/router.rs).

## Historical protocols and future requirements

**Scope break:** the remainder records the pre-rewrite architecture and
proposals. References to current code, accepted APIs and qualification below
apply only to their original revisions. In particular, the current runtime
does not implement the old driver, snapshot replacement, encoder lifecycle,
distributed submission or overlapping execution.

`GenerationExecutor` combines admission, aggregate preparation, submission and completion. Since roadmap 4a,
Qwen reserves the continuation capacity its own request can reach instead of the
model's whole context (see [AR continuation resources](#ar-continuation-resources));
it still reserves that capacity once, at admission, and executes the offered range.
`poll` returns one positive `StepCompletion` per row. `None` means submitted work
remains pending, not a settled request waiting for a resource.

The incomplete completion-time `Blocked` enum was removed: it had no readiness source
or parking and could immediately resubmit unchanged work. Positive partial-prefill
completion remains: it reports a contiguous consumed range, not permission to exceed
physical capacity and not a pre-submit reservation. Ordinary resource waiting belongs to pre-submit preparation and its readiness source,
not another isolated completion enum. Admission and preparation waits carry an
authority-owned readiness registration. Direct callers recheck registrations when stepping; the driver arms
one-shot notifications on its capacity-one wake channel before parking. Device
completion alone retains the bounded polling fallback.

Keep these invariants throughout replacement:

- validate every submitted row before logical commitment;
- reserve output capacity before launch;
- cancellation records intent; it never proves completion;
- malformed completion or uncertain executor state faults the execution owner,
  including its other live requests; ordinary request rejection is different;
- retain ownership of anything the device may access until completion is known.

## One authority, four ownership states

For each shared physical pool, one allocator/accountant grants reservations. The
model/backend calculates concrete demand and asks that authority during preparation.
The scheduler does not charge the same reservation again.

1. **Candidate:** scheduler policy offers work; no new allocation is owned by the
   candidate. Token counts are policy bounds, not a universal memory cost.
2. **Prepared:** the backend owns newly granted reservations and an accepted range
   for each ready request. Existing continuation remains sequence-owned. Preparation
   may shorten work, report temporary waiting, or reject an impossible request.
3. **Submitted:** the executor consumes the prepared work and owns every resource
   visible to partially or fully enqueued device work, even if enqueue fails.
4. **Settled:** after completion, temporary storage can return to its pool; accepted
   persistent growth transfers to continuation or result ownership. Logical progress
   reflects the actual valid continuation boundary, not speculative physical work.

Demand estimates are plain values. Reservations are owning, non-duplicable leases.
Moving a lease between owners does not reserve again. Physical storage and its
charge live together; popping a result from a queue does not release its charge.
Reference-counted sharing is valid where necessary, but must not duplicate accounting.

A resident arena/slab owns its physical byte charge until it is actually retired.
A block allocator separately tracks which slots may be reused. Releasing or evicting
a slot returns occupancy to that allocator, not physical bytes to sibling runtimes:
the backing allocation still exists. Accounting a live slab once and then charging
its blocks again is equally wrong. Preparation must identify both the physical
resident owner and the authority granting safe slot reuse.

Abandoning prepared, unsubmitted work releases **all new** reservations, including
uncommitted persistent growth. It does not release pre-existing continuation. Ordinary
RAII can handle host-only reservation release; fallible device retirement needs an
explicit executor-owned retry/quarantine path. Drop cannot assert device completion.

An enqueue error must distinguish a clean rejection before device access from
uncertain partial submission. Never return ownership to the caller as though nothing
happened after device-visible mutations. A separate `prepare` method alone cannot
make enqueue infallible; the implementation must retain a concrete completion owner.

Keep prepared ownership concrete to the model/backend. Add shared types only where
real consumers demonstrate the same lifetime and settlement contract; no public
universal claim/lease interface follows from these states.

## Execution observation

Diagnostics do not grant resources, commit progress or authorize retirement. Keep
aggregate dispatch observation opt-in and bounded: one execution owner publishes fixed-size
snapshots without retaining requests, device owners, callbacks or per-step traces.
Counters saturate rather than wrap. Reading a snapshot must not expose its write lock.

Distinguish offered work, fully enqueued work and completed work. Count each physical
model-step group once, not once per member; same-sequence prefill chunks are not
cross-request decode batches. A failed enqueue can launch partial work: record the
failure and identify any work excluded from the counters. State clock boundaries;
host routing/enqueue/event-recording time is not GPU execution time. Per-row backend
metrics may repeat a group-wide interval and are not implicitly additive.

## Feasible batches and waiting

Preparation considers aggregate submission resources, including shared encoder work,
cache residency, workspace, continuation growth and output capacity. A per-row budget
reset is not a batch bound. Choose the accepted ranges before executing their work.

A prepared report distinguishes:

- **Ready:** positive feasible work with owned reservations;
- **Waiting:** no committed work; a concrete condition can change;
- **Rejected:** permanent request-local infeasibility, with a useful diagnostic.

One oversized indivisible item must not wait forever for a per-step budget that
cannot grow. Do not infer impossibility from an arbitrary retry count.

Waiting requests park outside runnable queues. Readiness uses a generation/epoch or
registration-and-recheck protocol so notification before parking cannot be lost.
Reactivation works with no device batch in flight. Cancellation and shutdown wake
parked owners; output consumption wakes output-blocked work. A new compute-budget
epoch differs from an external encoder dependency becoming ready.

Device completion may initially require timed event polling. A worker should sleep
on commands/readiness while idle and use bounded timed waits while polling such a
backend. Document that fallback rather than claiming fully event-driven execution.
Do not stall healthy requests merely because another request is waiting.


### Model-wide physical preparation and result mapping

Status: depth-one Gemma CUDA implementation, selected by the ordinary loader only
within its qualified RTX 4090/E4B/prepared-4K scope. The [model-wide device gate](../benchmarks/runtime-contract.md#model-wide-gemma-cuda-device-gate-2026-11-11)
covers two-member shared projections and whole-offer ownership; the subsequent
[exact-row qualification](../benchmarks/runtime-contract.md#genuine-ragged-prefill-qualification-2026-11-12)
and [fresh serving gate](../benchmarks/gemma4-cuda-baseline.md#genuine-ragged-prefill-serving-qualification-2026-11-12)
pass. Wider hardware/model and competitive qualification remain open.
The AR runtime keeps ordinary `BatchItem` offers and
`GenerationExecutor`. The model/backend binds every accepted row to
a stable sequence identity/incarnation, committed prefix, exact positive
range, snapshot and concrete continuation owner. Physical lanes record
packed token/position spans, state indices, compatible kernel/layout,
output slots and the mapping back to the original sequence. Physical
row order or an allocation pointer never establishes logical identity.

Aggregate preparation budgets persistent growth, immutable input/PLE
staging, descriptor/table versions, simultaneous scratch, output/reorder
buffers and retirement overlap across **all** selected lanes. A mixed
logical offer may use separately batched physical prefill/decode lanes.
Infeasible requests reject or park on a real readiness condition;
no accepted row executes beyond its prepared boundary. Actual physical
batching must reuse weight work across requests; repeated whole-decoder
calls are serial fallback even if logically offered together.

Completion maps original identities and accepted ends, not the current
physical row order. Validate every row before committing any logical
progress. A partially enqueued failure retains every referenced
submission, sequence owner and physical charge and faults the execution
owner. Measure offered, accepted, physically batched, fallback, enqueued
and completed work separately.

The optional settled model-work receipt counts successful whole-offer
completions, actual model-stack forwards, and consumed prefill/decode tokens.
A token counts as shared only if its forward shares projections with another
sequence, not if its request merely shares a logical offer. Exclude padded
rows, logits-only projections and failed or still-pending offers. This is a
work count, not a kernel timer or a bill for delivered output. A completed
cancelled row can count even when no bytes are delivered. A backend without
an implementation reports no receipt.

The opt-in Qwen packed-prefill lane consumes a complete fixed-width set of
prefill segments from one offer, without splitting or padding any segment.
Each segment owns one consecutive span of packed token rows and its own KV,
convolution and recurrent state. Projection work is shared across spans;
causal operations stay within each span and sampling uses that span's final
row. Pinned output leases and state keys remain associated with the original
offer slots even if intervening rows use another lane. Partial enqueue uses
the same submission fault and retirement path as the ordinary Qwen lanes.

For the depth-one Gemma candidate, submission retains the prepared offer without
advancing physical work; polling starts and advances its lanes. This keeps the next
offer's blocking fallback out of the delivery path for already settled output.
One offer may contain multiple two-member ordinary-decode lanes plus qualified
single-request fallback work. Acknowledge each
lane before reusing mutable workspace; retain every result until the entire offer
validates, then commit in original offer order. A cancelled sequence outside the
submitted offer may be logically released while a lane is pending. Mark its existing
physical cache owner retired without waiting or refunding bytes; reclaim it only
after lane acknowledgement or explicit shutdown. The retained population stays
within the prepared sequence bound. Submitted members cannot be released before
whole-offer completion. A failed acknowledgement or cache retirement faults the
owner and retains all uncertain resources, including those retired caches.

## Output ownership and boundedness

The execution owner owns cancellation and discarded mailboxes. A frontend dropping
a request relinquishes interest once; it does not maintain a second cleanup queue.
Discard must work after an execution slot is freed but its terminal mailbox remains.
It suppresses future delivery without releasing in-flight storage early.

Bound submission count, owned input/options bytes, retained event count/bytes and
physical storage separately. Payload length is not retained allocation size: include
string/vector capacity, message-container storage, stop lists and retained clones.
At application acceptance, validate or normalize owned allocations before queue
insertion, including bounded temporary overlap during normalization. Define shared
immutable storage accounting explicitly: conservative per-request envelopes may
count shared input in each request's allowance, but a physical allocation has only one
charged owner. Caller-owned storage before acceptance is outside the application budget,
not after acceptance.
Allocator overhead and external library/device pools need separately stated margins;
do not describe payload accounting as a process-RSS or device-wide peak bound.

A bounded channel containing arbitrarily large vectors is not a memory bound. Public
collect helpers intentionally allocate the requested result; document their limit
and offer incremental consumption for large workloads.

Cancellation must remain deliverable when the ordinary submission queue is full.
Use per-request cancellation intent plus a wakeup, or a separately bounded control
path whose capacity follows admitted requests—not an unbounded emergency queue. The
concrete non-AR form (2026-09-15) is intent recorded on the waiting request itself: a
cancelled request keeps its FIFO place and reports cancellation instead of executing,
so the intent occupies no additional structure and cannot be lost to a full terminal
queue. Cancelling a request whose result is already retained gives that result — and
the charge covering it — back to the executor through the same retirement path a
malformed completion uses; the runtime never releases device storage or its charge by
itself.

## Encoder preparation and prepared resources

Status: implemented for the first real encoder (2026-09-15, roadmap slices 3b.2–3b.3).
The concrete representation is deliberately not generic: `ribn-foundation`'s
`BytePool`/`PoolLease`/`AllocationId` is the authority, `ribn-batch` owns reservation,
accepted ranges, capacity registration, result retention and the enqueue-failure
contract, and `engine-bert` supplies the concrete shape decisions
(`crates/bert/src/request.rs`), its device result and its retirement list
(`crates/bert/src/executor.rs`, `crates/bert/src/cuda.rs`). Roadmap 3c qualified the failure
paths on device (constrained pool, cancellation before and after enqueue, a lagging
consumer beside a healthy peer, permanent rejection with peer progress, charges
surviving dequeue) except for one criterion whose precondition does not exist yet:
downstream workspace headroom needs a real downstream stage sharing the pool; it
is not established by the separate AR/encoder fixtures. Two limits are recorded:
a request's whole envelope remains with its result rather than releasing temporary
storage early. BERT's explicit quarantine drain now proves producer completion,
submits frees with checked driver calls and waits for those frees before refunding
leases. A failed completion wait keeps the same retirement owner for retry. A free
call that returns an error leaves an ambiguous allocation and faults the encoder
without refunding or retrying that pointer. BERT's quarantine and retryable shutdown
were exercised on the RTX 4090, including a failed wait after frees were submitted.
A batch result is one owning `JobOutput`: generic completions cannot split its
storage from the lease. Device executors supply a retirement callback when ordinary
output Drop cannot prove reuse. BERT's callback transfers both storage and charge
into a shared retirement owner and attempts the same checked drain. This may block;
a returned delivery slot is not a returned byte grant. The retirement owner can
outlive the encoder; callers can keep a drain handle across result Drop to retry
failed waits. Dropping the last owner with unresolved work retains the stream/context
and leases for process lifetime rather than refunding them. Request construction
installs each successful allocation in a partial workspace before the next
allocation. Upload and initialization start only after all buffers have owners.
A failure with workspace storage transfers it and the full request lease to the
same retirement owner. BERT uses one private stream per encoder: all buffer
accesses are ordered there, so request allocation does not attempt fallible
cross-stream tracking-event creation after acquiring a pointer. Enqueue and
retirement drain serialize stream operations. They acquire the stream lock before
the retirement-state lock and release both before returning pool leases. A submission
waits on its own completion event. Encoder construction waits for the host weight
uploads to finish before returning. The
[device gate](../benchmarks/encoder-qualification.md#cuda-shutdown-and-consumer-retirement-2026-11-28)
qualifies refund and retry after encoder shutdown and partial construction, with
sibling pool pressure on another CUDA stream. This is request-workspace
accounting, not a hard physical peak bound for the device or its allocator.
Locked [cudarc 0.19.9](https://github.com/coreylowman/cudarc/blob/08ae53f143b635e77df5f68f273b7e277632c449/src/driver/safe/core.rs#L1534-L1560)
also calls `malloc_async`/`malloc_sync` before creating tracking
events in `CudaStream::alloc`. If event creation fails, it returns without a `CudaSlice`
owner for the pointer. A stream drain alone cannot free that unreachable allocation;
allocation failure cannot uniformly be classified as a clean refusal. Resolve the
allocator failure owner as well as stream-ordered free completion before claiming a
hard shared CUDA bound. The pinned-host allocator has the same allocate-before-event
failure gap; it is used for Qwen output slots. Failed pinned-event synchronization must
not authorize host-buffer reclamation while a device copy can still access it.

1. **One authority, owning byte leases.** The first concrete authority is a shared byte
   pool that grants an owning, non-duplicable lease per reservation. Moving a lease
   between owners does not reserve again. Physical storage and its charge live in one
   owner, so a backend that materializes device memory for a lease keeps both together,
   and popping a result from a queue does not release its charge. A lease carries the
   allocation identity that a later derived-state compatibility check needs; a bare byte
   count is not an allocation identity.
2. **Accepted work.** Preparation reports the concrete work the executor accepted and
   its reservations. Current BERT selects a bounded FIFO prefix. The target permits
   bounded indexed selection/bucketing with age protection so a temporarily infeasible
   head cannot strand feasible peers. Selection order is not caller-visible result order;
   retain request identity and reserve bounded delivery/reorder storage. Aggregate
   resources are budgeted across the whole accepted work, never reset per row.
   BERT host preparation binds an immutable model configuration to the backend's
   sequence limit. The usable range is their intersection; a larger position table
   remains valid for shorter requests rather than being rewritten or rejected.
   Shape/envelope validation and batch selection must apply this same prepared
   limit before reservation or enqueue. The CUDA attention backend owns its current
   4096-token limit; exceeding it is request-local rejection, not a peer-wide launch
   failure.
3. **Waiting versus rejection.** Waiting names both a condition and a readiness source.
   Byte-pool and AR capacity waits share `ReadinessWait`: register before checking,
   then arm the caller's wake transport before parking. Arming rechecks the
   source epoch so a release between the capacity check and parking cannot be lost.
   Pool closure also publishes, allowing a waiter to observe terminal refusal without
   waiting for a live lease to release; closure does not refund those leases.
   Callbacks run after the accounting lock is released. Rejection is permanent
   request-local infeasibility — an indivisible input
   larger than the pool can ever grant, or an unsupported shape — and is delivered
   without waiting. A retry count never establishes impossibility. Waiting work parks
   outside runnable queues and does not stall healthy requests; while a backend provides
   no completion notification, a bounded timed fallback is explicit, not implied.
4. **Pre-submit abandonment.** Abandoning prepared, unsubmitted work releases all new
   reservations, including uncommitted persistent growth, and never releases
   pre-existing continuation. Host-only reservations may rely on ordinary RAII; fallible
   device retirement needs an executor-owned retry/quarantine path, and Drop cannot
   assert device completion.
5. **Partial enqueue.** An enqueue failure distinguishes clean rejection before device
   access from uncertain partial submission. After any device-visible mutation the
   executor retains completion ownership of everything that may have been enqueued; a
   caller is never given ownership back as though nothing happened. Concretely, a
   granted reservation travels into the submission with the request it covers, so a
   failure returns either "nothing was created, every reservation released" or "the
   executor keeps the storage and the charge". The distinction is part of the reported
   error, an enqueue error carries no reservation, and output the runtime cannot commit
   is handed back to the executor rather than released by the runtime.
6. **Producer/consumer completion ownership.** A device-resident result carries its
   representation, model identity, pool charge and a producer completion dependency. The
   consumer waits on that dependency before reading. [Cross-runtime device
   ownership](#cross-runtime-device-ownership) already owns the reuse, cancellation and
   quarantine rules; preparation adds only the lease and dependency that make them
   checkable. Before a model-coupled multimodal handoff, also bind the feature
   representation to its processor/model snapshot, input identity and model-local prompt
   layout: placeholder ranges, feature lengths and required grids/timestamps. Validate
   layout and retained-byte bounds before consumption; enough metadata may avoid repeating
   media preprocessing, but does not establish producer completion. Encoder-only work
   establishes completion through its own dependency, never by waiting for sampled tokens.

### Non-AR application lifecycle

Status: accepted target, not qualified by the current direct BERT fixture. `BatchRuntime`
bounds waiting/result counts and aggregate heap capacity retained by queued inputs.
Executors report queued input allocation capacity before admission; the runtime rejects
an input exceeding the entire limit or temporarily refuses admission if queued inputs
occupy the remaining budget. This queue-local budget ends on removal for execution,
rejection, or cancellation settlement; it is separate from device/result leases.
The runtime prefers a FIFO runnable prefix. If the executor temporarily blocks
its head or the shared pool cannot reserve it, the runtime can try up to eight
following requests in order. It runs the first same-version singleton the
executor accepts and the pool can reserve. It permits at most eight such
submissions past a given head across both sources of contention; each
consumes a bypass even if enqueue fails. After that, only settling the head
allows this runtime to advance (queued cancellation still comes first). The
runtime does not hold partial reservations for the head. This policy bounds
local overtaking; it does not guarantee fairness across sibling runtimes.
`close_admission` permanently refuses
new submissions to this runtime without closing the shared pool or discarding
accepted work. Existing requests can still execute or settle cancellation.
Once the waiting queue is empty, `step` reports `AdmissionDrained` instead of
`Idle`; terminal entries remain deliverable. This is not evidence of device
completion, retirement, or release of output leases. If a caller no longer wants
any results, `abandon` closes admission, discards queued inputs and terminal
entries without producing further completions, and hands undelivered outputs
and their leases to executor retirement. Dequeued outputs remain with their
consumers. Abandonment is not a drain acknowledgement; it neither closes the
shared pool nor refunds bytes on the runtime's authority.
Before driving, callers register `local_wait` and, for a possible pool block,
`capacity_wait`. Idle and retained-result waits arm the local registration.
For a pool or executor block, `BlockReason::wake_on_change` arms the pre-step
pool registration (including for pool closure) and any head or peer executor
waits. Executors register their own `ReadinessWait`
before checking a resource; `step` carries those registrations unchanged. The local source publishes after successful
submission, first queued cancellation, terminal dequeue, admission closure,
or abandonment that changes local state.
Dequeue returns a delivery slot without releasing the output's byte lease.
Publication means retry, not reservation; a fresh step must check capacity
again. A peer too large for the pool or permanently rejected is not a wakeup
condition. Peers outside the bounded scan and peers behind an overtake-limited
head do not contribute waits. On a drive step, queued
cancellation settles before runnable selection,
oldest cancelled request first, subject to the same terminal count bound as results.
Terminal entries are delivered in settlement order, not submission order.

Before exposing owned encoder access, establish these contracts through the real runtime:

- Bound retained input/options before acceptance, independently of device/result leases.
- Bound overtaking and scan cost; keep result ordering in the chosen application contract,
  not as a compulsory execution FIFO. Byte and executor pressure have bounded singleton
  bypass; bucketing and scheduling beyond this window remain open. Cancelled queued
  work settles independently of head feasibility, subject to delivery backpressure.
- Every temporary wait carries registration/recheck or an explicit completion dependency.
  A reason enum alone is insufficient. Local wakeups cover submission, cancellation,
  delivery-slot release, admission closure and owner fault.
- An uncertain enqueue or malformed completion faults `BatchRuntime` and closes
  admission. Later `submit` and `step` return `RuntimeError::Faulted`. Retained
  entries remain deliverable or discardable, and the executor remains available for
  abandonment and shutdown. Cancellation of a settled rejection or cancellation
  preserves the entry and its position in the delivery queue.
- `BatchRuntime::shutdown` is available only for executors that implement
  `BatchExecutorShutdown`. It abandons local delivery before asking the same executor
  to shut down; failure leaves admission closed and the executor available for retry.
  Success is idempotent. It does not close sibling pools or retire dequeued results.
  BERT closes direct submission on the first attempt and retries quarantined frees.
  The CUDA fixture covers shutdown and consumer-owned retirement after shutdown.
- Output dequeue returns delivery capacity, not physical bytes. Charges release only when
  backing is safely reusable within its charged arena or proven released to the byte pool.

## AR continuation resources

Status: the declared-shape/concrete-capacity split and capacity backpressure are
implemented for the Qwen path (2026-09-15, roadmap 4a, device-qualified at `cc6dc0a`).
The backend block-table reader was qualified at `45c3e78`; production Qwen append and
attention now use table addressing (`b013f9e`). The host contract is page-granular —
fixed page size per model, whole pages per sequence, capacity `pages * page_tokens` —
while Qwen still materializes one contiguous run per sequence with an identity-bound
table. The Gemma 4 Metal model-wide path shares a resident pool of 16-token blocks,
reuses exact prefix pages, evicts unpinned pages and opts into the AR engine's
completion-safe recomputation preemption. The eviction index contains only
unpinned cached leaves, ordered by last use. Pinning removes a leaf from the
index. Losing the final child can expose an unpinned ancestor without refreshing
its age. Eviction recycles a resident block; it does not refund backing bytes.
Qwen's shared-arena work remains open.

Continuation is the state a sequence must keep to continue: full-attention KV,
sliding-window KV, recurrent matrices and convolution history, and hybrid combinations
of them. It is owned per sequence until a cache owns it. The target is one physical
byte authority per shared device pool. AR and encoder use the same `BytePool` mechanism,
but production Qwen still owns a private authority; neither common types nor readiness
establish shared physical capacity. Resident backing and slot occupancy remain distinct.
Gemma 4's native Metal model-wide loader reserves one checked grant for the
requested lengths of its resident weights, RoPE/GeLU tables, BF16 K/V owner
buffers and BF16/u32 batch scratch before device preparation. Prepared weight
sources and scratch layouts drive both accounting and allocation. Ordinary
loading uses a private authority; a caller can supply a shared one with
`load_with_resident_authority` or the text facade's `load_gemma_with_resident_authority`.
The ordinary CLI can supply a private upper limit with `--max-resident-bytes`
and choose the fixed page count with `--kv-blocks`. These controls require
the native model-wide Metal path and never fall back to an uncharged loader.
The byte cap checks the chosen layout; it does not choose or resize the pool.
`ribn inspect` calculates the same layout without reserving bytes or loading
the weights; it is not a device admission decision. If startup fails, `serve`
closes the listener, reports the load error and exits nonzero. The buffers and
lease stay together until terminal retirement and backing release. Slot release, prefix eviction and
reuse within that backing do not refund the lease. Packed Metal staging checks
its token bound before copying a row range. An offer whose combined KV growth
exceeds currently available pages is rejected before eviction or pinning; this
is a prelaunch capacity refusal, not an owner fault. A defensive drop without
terminal proof quarantines the buffers and their charge. Host staging, pipeline
state, driver overhead and a whole-device memory bound are outside this grant.

The first paged Qwen materialization uses bounded resident K/V arenas matching the
qualified common-base reader. Account recurrent storage, workspace, immutable table/copy
staging and retirement overlap separately. Online arena growth is outside the initial
path until its allocation, peak overlap and physical retirement are qualified.

### Mixed-retention and shared KV

Status: Gemma 4's model-local range semantics are host-checked; its decoders
retain complete owner histories. Trimmed shared-donor backing and charged
preparation remain open. The Inkling 2 CPU reference has no cross-layer KV
donors: it appends one row per sliding query and discards the oldest row after
its last use. Each sliding slot retains at most `w` rows during attention and
`w-1` between queries; full-attention slots retain their complete prefix. Host
fixtures check this against an append-only forward. This is not a shared byte
grant, real-checkpoint parity, or device qualification.

The model owns the layer-to-KV-owner mapping, head widths, retention and last consumers.
The AR runtime sees sequence progress through `GenerationExecutor`, not model-family
branches or layer scheduling. A valid committed prefix requires every owner to cover
its model-required range. Shared consumers create no independent persistent KV.

Preparation binds one positive accepted input range to the actual sequence incarnation,
current committed prefix and request reach. Reject stale/mismatched coverage, overflow,
over-capacity work or a second outstanding transaction before launch. A pure range plan
contains no storage, reservation, completion proof or restoration capability.

For a sliding window `w`, prefix `p` and accepted end `e`, retained input is
`[max(0,p-(w-1)),p)`; the current attention span includes that suffix **plus the entire
accepted chunk**, ending at `e`. The next persistent suffix begins at
`max(0,e-(w-1))`. Each query still uses its own causal/window mask. Full attention keeps
`[0,p)` and supplies `[0,e)`. Never substitute the post-trim suffix for a donor span:
a 513-token Gemma prefill needs 513 donor positions while retaining only 511.

Producer and shared-consumer layers of the same accepted chunk are one model/backend
transaction. Pin donor storage until its last consumer's device read completes, not
until host dispatch or persistent-cache trimming. E4B owner 22 serves through layer 40;
owner 23 serves through layer 41. Segmented views, concatenation and overlapping backing
are backend choices, not changes to these ranges. Count shared backing once, but charge
actual allocation/page sizes, copy/append overlap, workspace, staging and retirement;
logical payload sums are not physical byte bounds.

Start with one in-flight batch and no dependent next chunk before settlement. Validate
all required owner completions and all rows before advancing any committed metadata.
Initially execute exactly the range selected during preparation, rather than executing
farther and reporting a shorter prefix without rollback. Abandonment leaves committed
state unchanged; this is not device rollback. A partial in-place enqueue may destroy
resumability: fault the owner and drain/quarantine old/new storage with its charges.
Cancellation intent and failed drain never release donor storage early.

Multi-row prefill also bounds activation, PLE and attention workspace for the accepted
range, including both head widths and the supplied context. Return logits for the last
accepted input row; intermediate output heads are unnecessary. Batching does not require
eviction: complete owner histories are a valid exact baseline. Qualify row batching
separately from changing cache retention, so their numerical and lifetime effects can
be distinguished.

### AR reservation authority

AR's transitional state manager uses supplied `BytePool` authorities, not another
counter/epoch implementation. Bundle allocation validates all components and grants
one aggregate lease before committing any allocation records. Failed feasibility or
validation retains no grant and publishes no artificial rollback wake. The lease is
shared only among that bundle's manager records: it charges once and stays reserved
until the last component retires. Individual allocations have independent grants.

Pool usage/readiness includes every owner of that authority, not just one manager.
Closure wakes waiters and refuses new allocation while live charges remain. A logical
handle does not prove physical retirement. Explicit release is allowed only after its
backend establishes safe reuse; dropping a manager with unreleased records retains
those charges rather than silently refunding memory whose lifetime it cannot prove.

Production Qwen still constructs a private continuation pool. No shared CUDA deployment
or resident-byte bound follows from this common mechanism: backend teardown and
partial-construction retirement must qualify before sharing it with the encoder.

1. **A declaration is a shape and a bound.** A model declares each continuation
   component's shape and maximum capacity. A concrete state materializes a capacity
   within that bound, and validation accepts any concrete capacity whose shape matches
   the declaration. Reserving less is the point: capacity that a request cannot reach is
   not reserved. The bound is a hard limit, not a suggestion.
2. **Capacity is a reservation request.** Requested capacity is derived from the request
   (prompt plus output budget, or the accepted range for growth), granted by the
   authority, and charged as granted. Growing continuation is a new reservation
   transaction; it never edits the declaration and never borrows unreserved capacity.
   Insufficient capacity is ordinary backpressure and an indivisible demand larger than
   the authority can ever grant is request-local rejection, delivered without waiting.
   Admission returns `Deferred(ReadinessWait)` registered before checking the blocking
   condition. The runtime retains this registration on the waiting request, outside
   runnable queues, and re-offers it only after the source changes. The capacity authority
   publishes after a successful release, never after commit, failed release or allocation.
   A change permits retry, not allocation: a peer may already have consumed the capacity.
   A retry that still cannot fit registers again. Cancellation and shutdown remove the
   wait with its request; no executor-owned waiter list is needed. Before parking,
   the driver arms each retained wait with its existing capacity-one wake channel.
   Arming rechecks the epoch: publication before subscription wakes immediately;
   publication afterward sends a one-shot notification. Sources retain only weak
   subscriptions, pruned on arming/publication; dropping a wait releases its waker.
   A notification already racing cancellation may arrive but grants no resource and
   cannot restore the cancelled request. Wake callbacks run outside source locks.
   With no device work in flight the driver parks without a resource polling timer;
   device completion retains its explicit bounded polling fallback.
3. **One owner holds storage and its charge.** A backend materializes device storage for
   the lease it was granted, and the same owner releases both together. A lease is never
   duplicated to share storage: storage shared between sequences is owned once (by the
   cache or another owner) and handed out as a reference, so the charge is counted once
   and reference counting does not duplicate accounting.
   When sizing hybrid backing, include live recurrence, retained checkpoint occupancy,
   private writable restoration and copy transients. Coincident logical boundaries share
   a charge only when they actually share storage; separately materialized copies need
   separate capacity. Arena backing remains charged once even when checkpoint slots empty.
4. **A sequence's continuation is a bundle with per-component validity.** A prefix is
   reusable only when every component the model requires at that boundary is present and
   valid — for a hybrid model, KV without the matching recurrent checkpoint is not a
   continuation. A partial match is not partially usable; it advances only to the last
   boundary where all required components agree.
5. **Commit reports the valid boundary.** After completion, the runtime advances the
   sequence's committed prefix to what the model actually validated, not to what was
   enqueued. Persistent growth that was charged as prepared work settles into
   continuation ownership at that boundary; temporary work returns to its pool.
6. **Release follows proven completion.** Dropping continuation is logical until the
   device may have finished reading it. A release the backend cannot prove keeps its
   storage and its charge, on the same retirement path as any other uncertain device
   work. Cancellation is intent and does not by itself release continuation.
7. **Eviction and preemption are different owners.** Cache eviction returns
   unreferenced slots for reuse, not a resident arena's bytes. Preemption takes
   continuation from a live sequence only after completion-safe retirement. Cancellation,
   preemption and eviction remain distinct outcomes because they imply different work
   and accounting. Recompute requires one bounded owner of the prompt and committed
   generated history. Its physical replay cursor is separate from externally committed
   progress; replay must not duplicate output, usage or sampling. Survivor growth takes
   precedence over victim readmission. Initial partial-envelope admission uses recomputation
   preemption, not resource waiting alone or a host-swap tier. Before admitting partial
   envelopes, demonstrate that a selected survivor can finish within the available grant
   after completion-safe victim/cache reclamation, including workspace and replay storage.
   Capacity feasibility is not consumer-dependent liveness: choose an output-ready survivor.
   If its consumer stalls and credits run out, relinquish protection through completion-safe
   preemption and reselect a healthy peer. Park its replay/readmission until output readiness
   changes; do not require client cancellation or release in-flight storage early.
   While a survivor remains runnable, do not readmit victims/newcomers at the expense of
   its required growth. Keep victims bounded and age their readmission; new arrivals cannot
   repeatedly displace them. Individually impossible requests reject locally, never through
   endless self-preemption.
   Failure to prove safe reclamation faults the owner; it is not a reason to refund early.
8. **Restore includes execution semantics.** A matching hash is not proof of model-required
   retained KV coverage or hybrid checkpoints. Full attention requires prefix coverage;
   sliding attention requires its valid window, and recurrent/other components must agree
   at the same boundary. Restore only a complete valid boundary and reserve a private
   writable recurrent copy. Initially that boundary must
   be strictly before the final prompt sampling token; execute the remaining suffix to
   produce logits. Re-consuming a token after restoring its post-token recurrent state
   would advance state twice. Cached logits/output state is a separate deferred policy.
9. **Growth negotiates before launch.** An AR preparation transaction accepts positive
   ranges within the offered budgets, parks waiting rows with registered readiness, and
   rejects permanently impossible rows locally. Selection is not submission: do not mark
   omitted rows as in flight or encode shortage as a submit fault/zero-progress completion.
   Refund omitted/shortened output reservations. Abandoning unsubmitted preparation
   releases only new growth; uncertain enqueue retains it together with old continuation
   until executor-owned settlement or quarantine. Aggregate demand, not per-row resets,
   determines the accepted batch.

### AR admission transaction

`GenerationExecutor::admit` publishes `Admission::Ready` only after it owns a coherent
initial continuation. `Deferred` registers a recoverable resource wait,
`InvalidRequest` reports invalid input or individually infeasible demand, and
`Rejected` reports a clean backend refusal. These outcomes retain no new
admission resources. An `Err`
faults the execution owner immediately: no later admission, preparation or submission
may proceed, and uncertain construction storage stays owned until synchronization
establishes safe retirement. An allocation failure is not automatically request-local:
failed cleanup can retain partial caches even before any sequence was admitted.
Unsupported inputs and permanently infeasible demand must be rejected without touching
healthy peers. Do not move ordinary capacity refusal into fatal preparation merely to
hide an ambiguous constructor error. Classify failure at the resource owner.

For recomputation preemption, `Engine` calls `GenerationExecutor::admit_replay`
with the new sequence ID, retained prompt and generation history, remaining output
budget and number of committed generated tokens. The default delegates to
`admit`. Gemma 4's paged executor advances its initial SplitMix64 state by the
committed output count, preserving the sampling stream across physical incarnations.

### AR preparation transaction

`GenerationExecutor::prepare` negotiates one offered batch at a time. The executor,
not the returned report, owns newly granted resources. `BatchPreparation::Ready`
accepts the entire offer without allocating a per-row report; `Selected` returns exactly
one ordered `PreparedRow` per offered row: a ready `BatchItem`, a registered deferred
wait, or a permanent request-local error. Ready rows preserve sequence, kind and prefix;
only positive token budgets and their corresponding output budgets may shrink.

The engine reserves output before offering work, validates the **whole** report before
changing any row, refunds omitted/shortened credits, and marks only accepted rows in
flight. Deferred rows retain their old continuation but no new preparation reservation.
They park outside runnable queues and share the admission wake transport. Rejected rows
finish locally; peers remain eligible. An all-omitted offer triggers a bounded rebuild
for unoffered runnable peers before parking, without reactivating unchanged waits.
A source change permits another attempt, not a guaranteed allocation.

`submit` consumes the exact ready subset in its original order. Current source supports
at most one outstanding preparation and one submission; another preparation cannot
overwrite either. This is the depth-one implementation, not the target limit.
`abandon_preparation` is idempotent and releases only new, unsubmitted reservations.
The engine abandons an invalid report or an offer with no accepted rows. Preparation,
abandonment or enqueue errors fault the owner and keep executor retirement ownership;
`synchronize` must also settle any outstanding preparation. Fallible retirement cannot
turn into implicit Drop-based proof of device completion.

In current source preparation and submission are synchronous within one `Engine::step`;
driver intent cannot interrupt that call. Cancellation observed after launch waits for
completion.
Cancellation of a parked row drops its registration and retires its old continuation
without restoring it to a runnable queue. Logical prefixes still advance only at valid
completion. This control seam does not enable partial-envelope Qwen admission or prove
all-active growth progress.

The engine owns which sequence holds which committed prefix and the policy decisions
(admission, eviction, preemption, priority). The model/backend owns layout, block or
page granularity, checkpoint materialization and kernel-facing indexing. The authority
owns bytes. None of these three charges the same reservation again.


### Prepared programs and submission settlement

An immutable executable snapshot owns weights, kernels/graphs and
numerical policy. Every submitted physical batch separately owns
mutable token/position/PLE staging, live continuation references,
page/descriptor versions, workspace, output slots, device events and
byte charges. Captured/replayed variants must explicitly order cache/feature restores
and metadata producers before every captured consumer. Host or per-layer waits used by
the eager path are not evidence that replay waits: encode the dependency on device,
wait for the complete load before replay, or retain a qualified eager fallback.
A shared-table read-complete fence may permit later metadata writes only after the last
actual read; it does not establish whole-model completion or authorize cache release.
A replay cannot overwrite staging still visible to an older device submission.
No release acknowledgement may refund
backing before it is safely reusable, including asynchronous frees.

Native and externally compiled, Rust-invocable programs obey the same
execution authority. Offline Python preparation is permitted, but
external per-token scheduling, untracked allocations and unowned
mutation of a live model are not. Failed enqueue after any device
access enters the model-wide uncertain-retirement envelope. Validated
completion may produce device-selected token IDs; full logits and
logprobs are separately bounded outputs. Cancellation or client
disinterest is never a completion fence. Gemma's paged executor checks the
packed output row count, vocabulary width, logit extent and token IDs before
publishing any logical completion. A malformed result faults the execution
owner and retains its slots for retirement; it is not a request-local refusal.

### Bounded overlap and submission ownership

Status: accepted target; current AR/Qwen remains depth one. One mutable execution owner
remains authoritative even when CPU preparation overlaps device execution. Do not widen
`prepare`/`submit` until pending records, completion mapping and release semantics own
multiple submissions without singleton overwrite.

- Configure a finite preparation/submission depth and aggregate byte/output-credit bounds.
  Each concrete prepared record is uniquely identifiable and consumed once; abandoned
  records release only their new unsubmitted resources. Completion refers to its actual
  submission and sequence generation, not a reused row index or current batch ordering.
- The first overlap increment permits independent sequences only, with at most one
  unresolved state-mutating transaction per sequence. Logical prefixes advance on validated
  completion. Persistent request rows are independent of gathered kernel input order.
- Each submission owns immutable transfer staging, block-table versions, descriptors,
  output slots, workspaces and referenced storage until every device dependency completes.
  Safe shared immutable backing can be charged once; scratch cannot be shared concurrently
  without an execution dependency. Depth-one buffer reuse is not proof of overlap safety.
- Dependent same-sequence work ahead of host commitment needs an explicit device dependency
  and a separate projected versus committed cursor. The backend must own the input token
  and tentative state; guessed progress cannot enter ordinary scheduling or cache validity.
  EOS/cancellation may leave extra physical work to drain but never extra delivery or usage.
  This later capability is separate from independent-sequence overlap and speculation.
- Validate an entire completion report before committing its rows. Deliver per-request
  output in order even if independent submissions complete out of order. Reserve delivery
  and temporary reorder capacity before launch; a stalled consumer cannot hold an
  unbounded reorder list. Unknown completion faults the owner across all dependent work.
- A backend release acknowledgement must prove storage safely reusable/released, or
  transfer storage **and its charge** to an executor-owned retirement record.
  `ComputeBackend::release_inference_state` reports `StateRelease::Released` when
  the physical state has been removed from the registry or is already absent.
  NVIDIA reports `StateRelease::Deferred` while a pending submission references the
  state. Qwen keeps the sequence and its full `BytePool` charge until a release retry
  returns `Released`. An unproven drain returns an error and also retains the charge.
  Kernel completion alone does not prove queued frees completed.
- Shutdown closes admission, abandons new unsubmitted preparation and drains/quarantines
  every submitted owner. Failed drain retains table/staging/output slots and charges for
  retry; no slot generation or pool charge recycles on cancellation, Drop or timeout.
  After a Qwen partial enqueue or completion-event recording failure, the NVIDIA
  dispatcher quarantines the offer's pinned slot leases and state references without
  a completion event, faults execution and attempts one stream barrier. Successful
  completion recycles the quarantined slots once and leaves execution faulted. A failed
  barrier retains the resources for a later retry. Dispatcher Drop checks for unresolved
  work and retains CUDA resources if its final barrier fails.

### Speculative settlement

Status: prerequisites for a future concrete implementation, not a current capability.
Draft/verification work owns tentative KV, recurrent/convolution state, scratch and
sampling state separately from committed continuation. Reserve its entire envelope and
potential output before launch. Report physical work and the accepted logical boundary
separately; cache publication, usage and delivery follow only accepted commitment.

Rejected drafts must restore **every** model-required component to that boundary,
including recurrent state and the chosen RNG/sampling semantics. KV truncation alone is
not hybrid rollback. Early stop/cancellation settles or retires all later tentative work
without delivering it. A zero-acceptance draft round must either commit a valid correction
or terminate/park for a named external condition; it cannot spin on zero progress.

Qualify the actual contract: reproducible greedy/keyed token equality versus ordinary
decode, or independently justified target-distribution preservation for stochastic
sampling. Those are different guarantees. Multi-token positive-completion fixtures do not
establish either, nor do they provide rejection rollback. Choose a concrete representation
only with a real drafter/target backend; no public speculative framework is selected here.

## Owned AR driver contract

The first owned-access increment drives the existing token runtime; it is not the
loaded-model or multimodal application API. `Driver::spawn(engine, config)` consumes
an idle, open engine and returns a shutdown owner and cloneable submission handle.
Direct `Engine` use remains channel-free. One worker owns execution, including failed
retirement. Moving an engine requires its existing `GenerationExecutor: Send` contract;
this increment does not support non-Send/thread-affine executor construction.

### Admission and bounds

- Admission is fail-fast. `try_reserve` acquires one request permit or returns typed
  overload; there is no hidden, potentially unbounded queue of waiting producers.
  A frontend must acquire this permit **before** expensive preprocessing. The token
  driver itself accepts already-encoded input, not raw media or preprocessing tasks.
- Permits cover unsubmitted preparation, queued commands, execution and undelivered
  stream output. A permit returns only after runtime retirement and stream delivery
  both relinquish it. A private runtime lifetime guard pins the admission charge even
  after the worker drops a discarded route; there is no frontend retirement retry list.
  Runtime execution-slot counts are not application request counts.
- Each permit has a configured encoded-input byte envelope covering token storage and
  stop-token vector capacity plus the runtime's cloned stop list. The aggregate bound
  is request permits times this envelope. Overflow is rejected. Caller-owned inputs
  before acceptance, allocator overhead and immutable loaded model storage are not
  included. Raw-input/tokenizer scratch bounds remain a frontend obligation.
- Each stream has a bounded channel of token events. Runtime mailboxes remain bounded
  separately: at most the runtime event limit plus permit count times stream capacity
  are buffered. Runtime global event capacity must cover every permitted request's
  per-request mailbox limit, so a stalled peer cannot monopolize delivery credits.
  This conservative configuration can be revisited with shared-credit evidence.
- Tokens/usage are copied values, not shared device storage. Runtime execution-error
  diagnostic strings are bounded to 4096 UTF-8 bytes at construction; overflow ends
  with an explicit truncation marker. This bounds retained diagnostic payload, not
  backend formatting scratch. Collected caller-owned results are deliberately outside
  buffered-delivery accounting; physical output leases belong to a later real encoder.

### Delivery, wakeups and failure

Use Flume 0.12 bounded channels for both blocking and runtime-independent async waits.
One capacity-one wake channel coalesces notifications; commands and persistent atomic
cancellation/discard flags are the authoritative state. The worker drains old wake
notifications **before** inspecting state, never after checking a condition and before
sleeping. Mutators publish state before notifying. This covers arrivals, stream drops,
explicit cancel and output-credit return without a second cancellation queue.

- `stream(...).await` or its blocking counterpart returns after runtime enqueue, not
  model admission or device completion. Rejection before enqueue returns a typed error.
  Dropping the submission future relinquishes its request even across enqueue/ack races.
- An owned stream yields ordered token events and one terminal event or owner error,
  then remains exhausted. Dropping an individual `next` future loses no event.
  Explicit cancel preserves already-buffered output and requests a `Cancelled` terminal;
  it can race with an already-settled terminal. Dropping the stream suppresses delivery.
- The worker never blocks sending output. Only it sends to each stream; it checks channel
  space before draining that runtime mailbox. After a batch completes and its terminal
  work settles, the worker offers committed events to the stream channels before
  preparing or submitting another batch. Full channels still impose backpressure.
  Consumption wakes the execution owner.
- An idle/output-blocked owner sleeps on the wake channel. Registered admission/preparation waits
  arm one-shot notifications before parking and recheck the source epoch; unchanged
  registrations do not rerun model admission. Only pending device completion uses the
  configured nonzero timed-poll fallback. Synchronous backend calls remain non-preemptible;
  wakeups cannot interrupt a blocked driver operation.
- Request-local runtime admission failures remain `FinishReason::Failed`. Driver-level
  enqueue rejection retains its `EngineError` source. Execution-owner failure stops
  admission, preserves events already handed to stream channels, then exposes an
  owner-scoped error. Undelivered runtime-mailbox events are abandoned; no final
  request usage is promised after owner failure. It does not relabel healthy peers
  as individually invalid.

### Shutdown

The non-cloneable shutdown owner has blocking and async shutdown methods. Shutdown
closes admission first, abandons outstanding delivery and synchronizes/releases the
engine. Previously queued stream events remain readable, followed by an owner-closed
error unless a terminal was already delivered. Shutdown is not per-request cancellation.
A failed shutdown reports its source and leaves the same worker owning the engine for
explicit retry. Cancelling the shutdown future does not reopen admission or discard
that retry owner: its next shutdown call observes the same attempt's result before
another retry starts. Successful shutdown reports cleanup success, not recovery from
an earlier execution fault; handles retain that fault as their diagnostic.
Dropping the owner requests final shutdown without joining; the
worker retains resources through cleanup, with the runtime's conservative quarantine
on unresolved completion. Explicit shutdown is required for error reporting.

Worker exit closes queue insertion before explicitly draining queued acknowledgements.
Flume receiver disconnection alone does not drop queued values while senders remain;
otherwise a queued reply sender can keep a waiting client alive forever.
Worker unwind is reported distinctly, never as successful exhaustion. Defensive engine
Drop still establishes completion or retains device-visible ownership. Process abort,
OOM abort and a backend that never returns cannot promise recoverable notification.
No force-kill timeout may release device-visible memory.

## Text application facade

Status: implemented; host-qualified, with the CUDA lifecycle, cancellation and
multi-request determinism gates passing on the RTX 4090. Retained input/options bounds
are separately host-qualified: spare capacity, chat-container storage, joint allocations
and stop-list copies reject before preprocessing queue insertion, even with a blocked
worker. These heap-capacity checks are not process-RSS or device-memory qualification.
The one accepted deviation from the first draft is that this layer does **not** own an
architecture registry or a second worker: it owns text preprocessing, incremental
decoding and offline batching above the owned token driver. It holds no scheduler,
no second execution loop and no device state.

`TextOwner` is the non-cloneable lifecycle owner; it owns the token driver's
shutdown owner and the preprocessing pool. `TextModel` is a cloneable generation
handle over the same worker. Assembly rejects a shutdown owner and generation handle
that came from different workers, because that pair would shut down one worker while
another served requests. `TextConfig` carries preprocessing worker count and batch
window. `ProcessorLimits` carries the text byte bounds. For ordinary local
loading, `LocalModelLoad::resolve` checks the path and rejects incompatible
controls without allocating device resources. A file selects Qwen GGUF/CUDA;
a directory selects the native Gemma Metal path on a macOS Metal build, or
Gemma CUDA on a CUDA-only build. The selected loader validates the artifact
and owns preparation; rejection never falls back to a second backend. The
CLI resolves before binding HTTP and resolves after bounded input for `run`.

For Qwen CUDA text loading, `QwenCudaLoadOptions::max_sequences` selects both prepared sequence
capacity and the AR active-sequence limit; assembly must not silently apply the
runtime's default eight-request cap. Keep at least the existing default global
event grant, increasing it when necessary to cover the requested active sequences'
per-request mailboxes. Validate the active-plus-queued count and this global event
grant's arithmetic before device preparation.
Application request permits and HTTP slots remain separate bounded admission limits;
report them separately. None of these counts claims a physical kernel batch size or
proves requests feasible within a continuation-memory grant.

Stop IDs and control-token visibility are model-owned, never a model-name list in
routing or scheduling. Gemma 4 uses its generation metadata's stop IDs and otherwise
preserves special markers. Each GGUF request carries the base end-of-generation IDs
from the tokenizer. For Qwen GPT-2 BPE without an explicit EOS list, when the primary
EOS is the control token `<|im_end|>` and BOS is the control token `<|endoftext|>`,
both end generation. This preserves the document stop in exports with a single EOS
field without turning arbitrary BOS or control tokens into stops.
A chat request also carries each control token its **own** rendered prompt used:
those are the delimiters that conversation's template
rendered, so a model emitting one is ending or restarting a turn rather than writing
text. Grounding and vision markers are control tokens too, which is why they stop
exactly when a conversation used them and a raw prompt adds nothing. Control tokens
decode to no bytes, so an emitted marker never reaches user-visible output, while
user-defined content markup such as a thinking or tool-call tag stays visible. Every
delivered event carries its token ID, so a structured consumer loses nothing to the
text policy. Caller-supplied stop tokens are added to this set, not replaced by it.

Implementation status and host evidence: [architecture](architecture.md#text-generation)
and [runtime evidence](../benchmarks/runtime-contract.md#owned-text-facade-host-gate-2026-09-14).

### Preprocessing ownership and bounds

The token driver accepts encoded input only. Text preprocessing therefore sits
above it and must be bounded independently:

- A caller acquires a request permit **before** preprocessing. The permit covers
  retained raw/message input, template rendering, encoded tokens and driver
  delivery until retirement. Preprocessing may not run before that reservation.
- Raw prompt/message content, rendered chat-template bytes, encoded prompt tokens,
  one vocabulary piece's bytes, decoder pending bytes and emitted delta bytes are
  separate limits. A delta can contain text withheld from many earlier tokens. Raw content and rendered
  bytes are rejected while the payload is produced, and decoded bytes are bounded as
  they are decoded. Encoded prompt tokens are bounded by those byte bounds and by an
  explicit token limit; a caller-supplied token vector is checked before admission.
  Exceeding any limit is a request-local rejection with a typed error; it is never a
  device fault.
- `ProcessorLimits::max_retained_bytes` bounds owned input and generation-option heap
  capacity **before** queue insertion, separately from `max_input_bytes` payload length.
  Include string/token capacity, `Vec<Message>` capacity and role/content allocations,
  caller stop-token capacity, `Vec<String>` stop-container capacity and every stop string's
  capacity. Text-stop count/payload limits are separate from these retained allocations. Reject excess capacity without copying/shrinking;
  many empty messages cannot bypass container accounting. Fixed jobs are count-bounded,
  and allocator overhead is outside this envelope. Assembly rejects aggregate-bound
  overflow; queued input/options capacity is at most permits times this envelope.
- Stop capacity plus its future runtime copy must fit the permit's encoded envelope
  before queuing. After encoding and model-stop merging, check the complete encoded
  token count and stop storage before publishing a prepared reply. Submission rechecks
  the same driver rule. The text layer does not enlarge that envelope; rejection is
  request-local and returns the unused permit. Processor workspace/rendering have their
  own bounds, not a hard process-RSS guarantee derived from retained input.
- Preprocessing runs on a fixed, bounded worker pool with a bounded queue. Jobs
  own their permit, so outstanding preprocessing cannot exceed the permit pool
  and the queue is bounded by construction. A dropped submission may let its job
  finish; the permit returns only when that work releases its input.
- Preprocessing must not occupy the execution worker or an async executor thread.
  Cancelling an async submission does not strand state: the permit is released by
  the job, not by the cancelled future.
- A pool that loses its last worker — including through a processor panic — becomes
  observably closed: queued jobs are released and later submissions are refused, so
  no caller waits on a queue nothing will serve. Once closure begins, a worker that
  is about to start a queued job drops it instead of beginning new work.
- Preparation creates one owned model-specific decoder, under the request permit,
  before publishing its prepared reply or submitting to execution. Constructor errors
  return the unused permit. Cancelled preparation drops the decoder with its reply.
  Preparation couples the decoder and decoded-text stop matcher to a delivery lease on
  the same permit, before moving the permit into submission. That owned pair survives
  acknowledgement waits, failed/cancelled submissions and finalization/drop: consuming the
  underlying token terminal must not return capacity while decoder or stop-matching state
  is still live. This extends the existing grant, not a second accounting authority or
  device reservation. Raw token streams keep their existing
  terminal-delivery release semantics. Shared immutable vocabulary is not cloned per
  request. Model-codec pending bytes and emitted delta bytes have explicit per-request
  bounds; assembly includes the separate `MAX_STOP_BYTES` matcher workspace when checking
  aggregate arithmetic with the permit count. These are payload/state envelopes, not
  allocator or process-RSS guarantees. Immutable vocabulary and caller-collected results are outside them.
- Gemma's worst-case pending run is one byte per generated token. Its decoder factory
  rejects output budgets exceeding the pending-byte envelope before enqueue, and
  reserves that run once. A malformed run can expand to three bytes per byte;
  exceeding the delta bound during push or finalization is request-local.

### Delivery and terminal semantics

- Each request owns model-specific incremental decoder state. Every runtime token
  retains its ID, including an empty text delta while text is withheld. Emitted
  fragments are irrevocable. GGUF retains incomplete UTF-8 code points and rejects
  invalid UTF-8. Gemma retains entire consecutive byte-fallback runs: one invalid
  byte makes every byte in that run a replacement character, including a formerly
  valid-looking prefix. Neither policy belongs in the token runtime.
- A normal or explicitly cancelled terminal consumes the decoder's finalizer once,
  including when the stop token itself was not ingested, unless a decoded-text stop
  already closed output. That match drops decoder/matcher scratch without finalizing
  irrelevant text. Continue consuming committed token IDs and the actual runtime outcome:
  cancellation is intent, the delivery grant remains live, and owner failure still errors.
  Otherwise any trailing text is a token-less delta before the text terminal. GGUF replaces
  an incomplete final code point once; Gemma flushes the final fallback run. Finalization may fail.
- A push or finalization error abandons only its own request. Peers continue, and
  the failing request yields one typed error instead of a text terminal.
- Stop-prefix release and terminal matching obey the same decoded-delta byte bound as
  the model codec; combining withheld text with a later chunk grants no extra allowance.
- A terminated stream releases its decoder and stop-matching scratch and keeps only its
  terminal outcome until its consumer reads it, so a retained finished stream does not
  accumulate request payload.
- Owner failure preserves events already handed to stream channels, then yields
  one owner error. It does not invent successful usage or perform an ordinary
  terminal flush, and it does not relabel healthy peers as invalid.
- Text cancellation forwards to the driver's intent flag. It does not wait for
  device completion and does not discard buffered output.

### Offline batching

- Batching consumes a caller iterator lazily through a bounded admission window.
  It never collects or prepares an arbitrary iterator before admission. Lookahead
  is bounded by the window; a stalled earliest item bounds how far later items
  advance rather than admitting replacements ahead of the ordered head.
- Results are yielded in input order. Each item settles independently: an
  unencodable input, an admission failure, a decode error or an item-local
  terminal failure affects only that item. There is no batch-wide error variant;
  the collect helper returns ordered per-item outcomes.
- Collect helpers intentionally allocate the requested result. The incremental
  iterator is the bounded interface for large workloads. Dropping either abandons
  live streams without waiting for device completion; the driver retains
  retirement ownership.
- Admission is fail-fast. An item that cannot reserve because other handles hold
  permits reports overload for that item. There is no unbounded waiter queue and
  no silent spin-retry.

### Shutdown

`TextOwner` closes preprocessing admission, disconnects the queue and joins the
preprocessing workers before shutting down the driver. In-progress preprocessing
can finish, and queued jobs return their permits. Cloned text handles cannot keep
preprocessing threads alive. The owner retains the driver's retry state across a
failed or cancelled shutdown. Successful shutdown acknowledges cleanup.

## Text HTTP adapter

Status: implemented; host TCP gates and a bounded CUDA HTTP gate passed.
[Qualification](../benchmarks/runtime-contract.md#initial-text-http-qualification-2026-10-13)
scopes the evidence; matched competitive and physical-peak measurement remain open.

The initial server is a thin adapter over `TextModel` and `TextOwner`, with no scheduler
or device state of its own. Its public protocol subset is documented in
[serving](serving.md). Only loopback binding is accepted; authentication, TLS and
non-local exposure remain unsupported rather than silently insecure defaults.

Bound accepted connections before spawning tasks, and reserve a separate fail-fast
HTTP request slot before reading generation bodies. Health/readiness and metrics do
not consume generation slots. Bound header bytes/count, body bytes, message count,
output tokens and response bytes. Accept at most one flat sequence of 65,536
`u32` prompt IDs on `/v1/completions`; reject empty or oversized token arrays
while parsing. Body, message and token count bound parsing allocations. Accepted
input allocations also pass the facade's retained-capacity checks before
preprocessing. The model processor validates token IDs before runtime admission;
there is no string round trip, implicit BOS, or template for pretokenized prompts.
These envelopes exclude allocator overhead, kernel socket buffers, immutable weights
and processor workspace; they are not process-RSS bounds.

`POST /tokenize` shares the same HTTP request slots and bounded text
preprocessing pool as generation. The existing text permit covers the queued
input, encoding and returned token buffer; after serialization only the HTTP
slot remains until body consumption or drop. The response uses the existing
bounded JSON writer. No decoder, runtime submission or continuation state is
created, and generation counters are not used for this route.

Use one HTTP/1 request per connection initially. A finite absolute connection deadline
covers slow headers/bodies, preparation, generation and stalled writes. This deliberately
limits long generations too; it is not an idle timeout or proof of device completion.
Streaming pulls one bounded SSE frame at a time directly from the owned text stream;
there is no producer task or unbounded response channel. Disconnect, deadline and server
closure drop request interest, leaving retirement with the execution owner. Non-streaming
collection has a separate byte limit. HTTP request metrics count each outcome once.
The active HTTP count tracks requests awaiting an outcome, while the HTTP permit
stays charged through response consumption. It does not count model-resident
sequences: the prepared Metal sequence limit bounds runtime admission and
sequence scratch independently. Extra accepted requests wait in existing bounded
runtime storage under their text/HTTP permits; lowering the sequence limit does
not create a new queue or change the fixed KV arena capacity.

Normal streaming delivers ordered deltas, one finish chunk and `[DONE]`. A failure after
headers yields one error frame then `[DONE]`, never fabricated successful usage. Before
headers, malformed/unsupported input and initial admission reported as `InvalidRequest`
are 400, oversize is 413 and temporary overload is 503. After SSE headers, the same
invalid request uses the `invalid_request` code in the error frame. Both forms count
a typed initial admission refusal as rejected, even after SSE headers have committed
HTTP 200. Before headers, request-local text-preparation errors also count as
rejected, not generation failures. Neither path exposes backend diagnostics on the wire. A failure during execution
or readmission is not an initial refusal. Owner failure makes readiness faulted;
request-local rejection leaves peers serving. Readiness distinguishes loading,
serving, closing and faulted.
An initial load error closes transport and returns to the caller: there is no
model to serve or retry. Metrics use fixed names and no request/model label
cardinality.

For a streaming request with `X-Ribn-Timing: capture`, Ribn can attach one
`ribn_timing` object to the first nonempty SSE content frame. Its nanosecond
marks are relative to the HTTP request slot grant, on one server monotonic
clock. They mark request-body validation and HTTP preparation, actual runtime
enqueue, first successful model admission, entry to the first successful
executor submit call containing this request's prefill row, first committed
token (which is not necessarily visible text), and the first nonempty SSE
frame before serialization. The enqueue mark is not the later HTTP
acknowledgement. Deferral does not record admission, and readmission does
not overwrite it. A prefill offer omitted by preparation does not record
submit, and later chunks do not replace the first mark. Submit is the runtime
executor boundary, not a driver/kernel timestamp. No clock is joined to a
client clock, and the final mark is not socket delivery.

The receipt retains only fixed-size marks with the existing bounded request;
it opens no additional queue or output credit. It contains no prompt or
server wall-clock time. Requests without visible output or a complete receipt
emit no receipt. A receipt that does not fit the frame envelope is omitted
rather than changing delivery. Non-streaming and ordinary streams are unchanged.

Shutdown closes transport admission and abandons connections before invoking text
shutdown. After successful text shutdown the server drops its model handle. A pending load must settle into an owner before cleanup, not be detached by
cancelling a blocking load. Failed cleanup retains that same `TextOwner` for explicit
retry; a network deadline never releases device-visible ownership.

## Cross-runtime device ownership

A device-resident result needs its representation, model identity, pool charge and
producer completion dependency. The consumer must wait on that dependency before
reading. Storage cannot be overwritten until all consumer device accesses finish;
an `Arc` alone proves neither completion nor exclusive reuse.

Cancellation before downstream admission leaves the producer/transport owner
responsible for retirement. Successful admission transfers that responsibility to
the consumer. Failed handoffs retain an owner. Unknown completion quarantines the
storage and its charge rather than returning it to a free list.

Async host-to-device transfers likewise own an immutable staging buffer until the
copy completes. Reusable pinned metadata is not automatically safe transfer storage.

Pool boundedness is not progress: upstream results can fill a pool and starve the
consumer workspace needed to release them. Reserve downstream headroom or admit
whole pipeline resource envelopes for the concrete pipeline; prove this with a
constrained-pool test before generalizing it.

## Owning executable snapshot

A snapshot is the owned executable configuration: prepared weights/materializations,
adapters, processor configuration and execution resources. A numeric version is not
an owner. Mutable request state stays in the runtime, not inside a shared mutable
snapshot object protected by one global lock.

Immutable CPU-accessible backend storage may serve both host reads and device inputs.
CPU views borrow that storage's owner, require completed initialization/producer writes
and expose no mutable alias. A loading mirror can retire after copy completion when no
consumer still needs it. Shared CPU visibility does not make loading zero-copy or, by
itself, reduce the preparation peak.

Local GGUF preparation selects one open source for metadata, processor/template,
complete-artifact identity and streamed weights. Pathnames are diagnostics, not
source identity: replacing or unlinking the pathname must not redirect existing
readers. Readers retain the source independently and share its descriptor without
sharing logical cursors. The selected file must not be overwritten or truncated
through any alias while artifact owners/readers live. Descriptor retention is not
a copied or filesystem-enforced immutable snapshot; publish updates by replacing
the pathname, not by mutating the selected file in place. Prepare the executor and
processor together before exposing the application handle. A bounded F32 weight
stream yields exactly the element count and canonical order declared by its
`WeightTensorSpec`; the artifact's encoded byte range is a separate bound.

SafeTensors file access validates a bounded header and the complete payload layout
against the selected file's length, then retains that opened file for independent,
bounded readers. File-backed artifacts retain no encoded payload in application heap;
reads use caller-provided buffers with no hidden prefetch or background queue. An explicit
in-memory artifact instead owns its supplied bytes. Readers and clones retain their
source after cache eviction or artifact drop. The same no-in-place-mutation requirement
applies to file sources. Package config/index and shards not yet opened must remain
unchanged throughout loading; retaining individual files is not an atomic package snapshot.
Shard-count limits bound cache entries, not caller-retained descriptors, metadata bytes,
decoded model weights, OS page cache or upload staging. Model/backend owners must budget
those separately before claiming a whole-loader or device-memory bound.

### Qwen CUDA weight staging

Each staged tensor is either a canonical F32 block stream or an encoded quantized
payload. There is no second representation to retain or override: the F32 stream's
spec supplies the name, layout and element count for both the device byte budget
and upload. An encoded source instead carries its logical spec, quantized value
type and exact bounded byte range from the format adapter. Its budget is the
encoded length, not the size of the decoded scalar view.

The host checks byte sizes, the total budget and supported quantized types before
reading payloads. Uploads preserve input order, F32 stream order and native encoded
bytes. Only encoded sources select GEMV kernels, one per value type in first-use
order. The budget covers tensor payloads, not CUDA context, allocator or kernel
overhead.

### Native BF16 weight preparation

The Gemma 4 loading slice materializes the already-validated text inventory,
not an executable model. Here `WeightTensorSpec` describes native `ScalarType::Bf16`
bytes. Keep those bytes and their row ordering unchanged; the raw input embedding and
output head borrow the same physical region. No whole-model F32 conversion, duplicate
tied allocation or GGUF value-type tag represents this path.

- Validate the complete shape/dtype/name inventory and checked aligned layout before
  allocation. One supplied `BytePool` grants the entire allocation request, including
  inter-tensor padding. A single immutable weight allocation avoids per-tensor partial
  construction and grants no permission to omit workspace or continuation charges.
- The NVIDIA owner captures a synchronous raw CUDA allocation immediately on success,
  without a fallible tracking-event step that can lose the pointer. All access belongs
  to its associated stream. Publish immutable weights only after every parameter's
  exact-length upload and completion; a failed set cannot be partly used or repaired
  by mixing another source into it.
- Stream one parameter at a time through one explicitly bounded owner-held host buffer.
  Establish copy completion before buffer reuse. Failed/partial copy or failed drain
  retains allocation, charge, stream/context and staging together. Readback uses the
  same ownership rule: do not return an unowned borrowed destination after uncertain DMA.
- Cleanup drains the associated stream, acknowledges synchronous deallocation, then
  releases the charge. Failed drain retains a retry owner. If a failed free leaves
  allocation identity uncertain, quarantine rather than blindly retry a possibly
  released/reused pointer. Defensive Drop must not refund an unresolved allocation or
  free staging the device may still access; explicit cleanup is the observable path.
- The model's load failure carries that cleanup ownership until settlement. Loader
  publication is separate from request submission; cancellation of a load future does
  not establish completion. A loaded weight set alone is not Gemma execution support.

The [native BF16 device gate](../benchmarks/gemma4-reference/README.md#native-bf16-device-weight-gate)
qualifies real-package byte preservation, tied ownership and successful load/unload,
plus bounded partial-source failure cleanup. Failed drain/free and unwind retention
remain host fault-injection evidence, not injected hardware failures. Requested bytes
plus padding do not measure driver rounding, context/library storage or full inference
peaks; keep those margins separate from encoded payload totals and logical grants.

### Metal Shared BF16 preparation

Metal prepares the fully preflighted Gemma source directly into privately owned Shared
buffers. One 64 KiB scratch buffer bounds backend read/copy staging; neither a complete
CPU inventory nor a parameter-sized encoded copy is required. Validate each allocation's
length/device limit and handle a null allocation before accessing storage. Exact-length
reads and EOF checks finish before publishing an immutable parameter. No GPU command
can access it during initialization. A read failure or unwind drops the unpublished
allocation; failure of a later parameter drops the entire incomplete set. Successful
publication preserves one native token-embedding/output-head allocation and its config.
The prepared Metal model separately owns a 128 KiB host GELU table, computed from the
unchanged CPU reference before weight loading. Temporary table input is another 128 KiB;
these are mathematical preparation state, not source read/copy staging. Lookup preserves
finite BF16 results and non-finite-input rejection, and sequences borrow the immutable
table from the shared model rather than constructing per-sequence copies. Qualified
native main FFNs additionally borrow one model-owned 128 KiB Shared copy of that table;
other geometries, devices and the opt-in Graph policy do not prepare that copy.
This synchronous path does not establish a global loading grant, bound source metadata,
OS page cache or driver storage, or qualify asynchronous/failed-command retirement.

### Synchronous Metal projection chains

A fixed linear → RMS chain uses the same kernels and BF16 projection boundary as
standalone calls. Validate the whole linear geometry, grouped RMS extent, epsilon,
scale and u32 kernel offsets before allocating outputs or encoding either operation.
Allocate a private projection and normalized output, each `rows × columns` BF16
elements. These are concrete per-call native buffers, not a universal graph, a shared
workspace grant or an asynchronous output promise. A normalized projection can also
rotate each RMS group as one head. Validate `heads × width == columns`, positive/even
head width and both full `[rows, width]` factor arrays, including both halves, before
any allocation/submission. Rotation adds a third output-sized private buffer and keeps
both BF16 materialization boundaries. Query/key consumers may share immutable factors;
those factors stay owned through each consuming command's terminal wait.

A second fixed chain normalizes the input and projects it through two same-shaped
weights. Validate both weights and RMS before allocation. Its private normalized
input contains `rows × inner` BF16 elements; each of its two outputs contains
`rows × columns`. Neither output is published unless all three dispatches succeed.
Model-side copies drop each native output owner before copying the next, rather than
deliberately retaining both owners alongside both CPU copies.

A fixed main-FFN chain can retain RMS → Gate/Up → table lookup/product → Down/RMS
in one serial command, preserving every BF16 boundary. Validate both input projections,
both norms, Down, the complete table and all offsets before even uploading the host
input. The lookup/product uses integer BF16 significands and RNE to preserve the CPU's
FP32-product/BF16-round policy, including subnormals and signed zero; the existing Metal
FP32 multiply path is not an exact substitute over that domain. A private four-byte
status flags non-finite gate inputs. Inspect it only after successful terminal completion
and reject before publishing output. For selected E4B chunks of at most 64 rows, input,
normalized input, Gate/Up/product, Down and normalized output plus status total at most
5 MiB + 4 bytes of native payload, excluding immutable model bindings and driver or
allocator overhead. This is a per-call envelope, not a shared physical-memory grant;
retain separate calls outside the qualified selection scope.

Attention preparation may normalize the input once and fan out to query and optional
key/value normalized/rotary projections in the same serial command. Validate every
branch before allocating any intermediate, including equal key/value column counts;
attention also validates the actual value extent against keys before encoding. No query
or partial key/value output is published before the whole command succeeds. Model selection bounds the sum of all
simultaneously live native intermediates and outputs and retains separate calls outside
that envelope; this is not a shared device-memory grant.

Attention may also feed its completed BF16 values directly into an output projection
and grouped RMS in the same serial command. Validate attention spans, actual K/V
extents and the entire projection/normalization before allocating scratch or outputs.
Keep scores, row summaries, attended values and projection intermediates private until
the whole command completes. Model selection bounds their checked total payload;
separate calls remain available outside that envelope.

All dispatches use one default serial compute encoder. Each consumer observes its
producer's writes without a host readback/upload; no published immutable buffer is modified.
The call retains inputs, weights, optional scale/factors and all private allocations through
`waitUntilCompleted`. That synchronous Metal wait establishes terminal completion,
including aborted execution. Status must then be `Completed` before publishing any
output; other statuses return an execution error, not an initialized result. Queue,
command-buffer and encoder creation check nullable native handles before constructing
Rust references. Pre-submit failure drops only unpublished work. A terminal command
error releases private work only after the wait; no partial output escapes.

Command-buffer and encoder factories scope their known autoreleased (`+0`) handles
inside local pools, retaining owned (`+1`) Rust wrappers before those pools drain.
Their temporary references therefore do not accumulate until a frontend or worker
pool happens to drain. The returned owners still outlive encoding and terminal wait;
draining an autorelease pool is not evidence of GPU completion. Queue/buffer allocations
with newly owned native references keep their existing ownership path.

The same checked preparation/completion path owns standalone Metal commands. A decoder
error follows the existing synchronous executor failure path; cancellation does not
interrupt a committed command or release its storage before completion. This contract
does not establish a concurrent device-memory grant or qualify hardware-fault recovery.
The CPU full-history oracle and CUDA execution/retirement contracts remain independent.

#### Prepared Metal Graph retirement

BF16 Graph selection is explicit and immutable for each prepared Metal model. Native
execution remains the default. The experimental Rust load option prepares Gate/Up
pairs at 16/64 rows and Down at 64 rows for E4B geometry on the M3 Max; other shapes
use native kernels. It rejects unavailable SDK/runtime support or unqualified device/
model geometry before weight loading, without raising the native deployment floor.
Preparation binds existing BF16 weights, not FP32 shadows or a second weight inventory.
Internal Graph storage and physical-memory acceptance remain separate qualification.
The [SDK/memory screen](../benchmarks/gemma4-metal-baseline.md#model-local-graph-memory-screen-2026-10-23)
found no public Graph allocator hook or worst-case workspace query in SDK 27.0.
Caller-owned I/O and sampled allocation totals do not establish complete accounting
for opaque SDK storage or pre-enqueue reservation authority.

The BF16 Graph lane keeps one submission owner per Metal executor, shared by
native commands and prepared Graph calls. Before possible enqueue it retains all
accessible buffers, compiled execution, tensor wrappers, device and queue. A successful
terminal callback establishes physical completion; result validity is a separate check.
A synchronous API return, reference count or later queue fence is not a substitute for
Graph completion after an exception or partial enqueue.

Any possible-enqueue failure closes that execution owner to further native and Graph
work, without closing independent models/devices. At most one unresolved submission
remains in its retirement envelope. Explicit settlement may retry terminal observation;
until it succeeds, buffers and their existing ownership/charges cannot be released or
reused. Settlement discards partial outputs and never reopens a faulted owner. Defensive
Drop quarantines the unresolved envelope instead of asserting completion. The Gemma
runtime must settle the shared model before releasing sequence state, including when
no decoder was successfully constructed.

The [integrated experimental path](../benchmarks/gemma4-metal-baseline.md#model-local-graph-integration-2026-10-23)
exercises this contract through actual delayed writes, runtime shutdown and the public
text loader. CLI/HTTP loading still selects native execution. Clean prelaunch rejection
leaves the owner usable only after verified cleanup; uncertain cleanup closes it even
without known enqueue. A reported failure may also be terminal work whose cleanup raised.

Normal synchronous native submission still waits; failure settlement refuses a busy
execution mutex and queries pending native status rather than adding an unbounded wait. The Graph bridge's 30-second
missing-callback deadline starts **after** the SDK's asynchronous CPU method returns;
it does not bound that method itself. Logical submission/cancellation stays with the
existing runtime; no extra worker, frontend retry list, universal graph API or
physical-memory grant follows from this experimental option.

### Native BF16 linear execution

The linear execution slice computes row-major `output = input × weightᵀ` through
cuBLAS with BF16 operands/results, FP32 accumulation and reduced-precision reductions
disabled. It is a backend operation, not a model or universal tensor interface.
Matrices and the explicit cuBLAS workspace are prepared and charged before launch;
immutable weight slots retain their source layout. Model owners bind logical roles.

A call validates the complete dimensions, initialized input, actual allocation ranges
and common stable stream before invalidating output or entering cuBLAS. Reject CUDA's
per-thread default pseudo-stream: moving a Send owner/error to another thread would
drain a different queue despite retaining the same stream wrapper. A successful call
includes stream completion and publishes initialized output. Error or unwind after
possible enqueue retains weights, both matrices, handle/workspace and stream together.
Those retained references forbid close, staging access or reuse until an explicit
successful drain. Reference release alone is not device completion; defensive Drop
retries drain or quarantines the entire access envelope. Uncertain handle destruction,
like uncertain allocation free, is never blindly retried. No asynchronous application
submission, cancellation protocol or model-level failure recovery is added here.

Numerical qualification starts with exactly representable dot products and independent
BF16 round-to-nearest-even results, including odd dimensions and multi-row transposition.
That component gate is not whole-model parity or a performance claim. Real model
execution still requires independently justified numerical acceptance and mixed-KV
lifetime qualification.

### Native BF16 ordered transactions

The optional ordered regime reuses the blocking primitives' validation, arithmetic
and launches. `CudaBf16Stream` creates a private nonblocking stream and typed resource
factories; it exposes neither a raw stream nor capture/replay authority. Commands cannot
adopt caller-controlled streams. A capture-status check alone is insufficient: capture
may begin after the check, and a later drain does not prove captured work executed.

`CudaBf16Commands` reserves a positive, checked operation bound, allocation-reference
metadata and one terminal event before enqueue. The transaction owns every transitive
allocation, weight, kernel/module, workspace, stream/context and charge through settlement.
Allocation access permits only the root plus the exact references retained by this
transaction, on its associated stream; it does not relax general storage exclusivity.
Host metadata and driver/event storage are outside the device byte pool.

A queued producer may supply its initialized rows to later operations in the same
transaction. That is not external readiness: staging, mutation, close and foreign
transactions remain excluded while access guards are held. Closed/failed state is checked
before accessing transport resources; permanently failed output is poisoned, not pending.
A validation failure after earlier enqueue faults the whole transaction and retains
the earlier accesses. Error or caught unwind cannot revive its results.

Submission records the terminal event without waiting. `CudaBf16Submission::poll`
only queries that event: only `CUDA_ERROR_NOT_READY` means pending, other driver errors
fault the transaction, and even success does not release guards or publish output.
Explicit `retire` drains the stream, releases guards and publishes initialized rows
only for execution that never failed. It may wait for later stream work; a depth-one
model owner acknowledges before enqueueing its next transaction. Failed drain retains
the same owner for retry; successful cleanup after failure never restores validity.
Dropping unacknowledged work faults readiness and drains or quarantines the complete
envelope. A domain-level synchronize alone is not acknowledgement.

This is a native component prerequisite, not a model-wide executor, overlap protocol
or automatic backend selection. Existing blocking APIs and qualified Gemma fallback
remain unchanged. See the [component receipt](../benchmarks/runtime-contract.md#native-bf16-command-stream-foundation-2026-11-11).

### Native BF16 cache-row copies

A same-stream device copy may overwrite or extend a matrix's contiguous initialized row
prefix, but never create a gap or change untouched rows. An explicit, nonempty source
row range must lie within both its allocation shape and initialized prefix, with matching
column width; a partial matrix may supply that initialized subrange. Validate both row
ranges and byte offsets before enqueue. Copies preserve raw BF16 encodings, without
conversion or host staging. Whole-matrix consumers still require full initialization;
attention, row copies and diagnostic readback validate the initialized span they actually
consume, not just allocation capacity. Invalid calls preserve prior initialization and bytes.

Possible enqueue retains source and destination allocations, their charges and the stable
stream/context before device access. Success includes completion; error or unwind poisons
the destination and retains both owners through the same retry/quarantine envelope as
compute. Source reuse/close is forbidden while that envelope remains live. This synchronous
component does not add overlapping model submissions or authorize cache trimming.

### Bounded CUDA Gemma prefill

Qualified preparation selects a maximum width of sixteen or eight rows and prepares
all usable model-owned activation/PLE working sets, including scalar, before publication.
It never reallocates workspace after an accepted chunk starts. The same shared pool
charges weights, every prepared working set, factors and attention scratch. The
caller supplies an attention-scratch ceiling. Executor admission advertises the prepared
cache reach, not a larger architecture context, and validates vocabulary/media semantics
before creating continuation state. Invalid input or excess prompt/output reach must be
request-local, not discovered as a decoder failure that faults peers. Reject a ceiling
unable to cover one query against the declared cache reach before uploading weights.
Choose sixteen, then eight, then scalar according to the qualified device/geometry,
cache reach and ceiling. Reserve one attention workspace for the largest selected width
against the maximum key span; smaller groups reuse it.

Validate the entire accepted token/media/capacity range before changing any cache. Split
it into sixteen-row groups, then eight-row groups, then scalar tails, using only the
prepared widths. Each KV owner appends the complete group
before attention; later shared layers borrow that owner's full `[0, group_end)` donor
span. Per-query absolute causal/window masks still determine the visible keys. Keep full
histories: batching neither requires nor authorizes trimming or eviction. All operations
stay synchronous, all private outputs are allocated before launch, and a failed operation
faults the model with its existing retirement owner rather than publishing partial progress.
Only the final input row reaches the vocabulary head, using the checked device row copy
when the final group has a prepared batched width.

Reordered GEMMs retain BF16 operands/results and FP32 accumulation without reduced-precision
reductions. Their component gate uses an independent encoded-operand dot product and a
forward-error bound derived from FP32 accumulation and BF16 conversion, not observed
scalar/GPU differences. Other operators preserve per-row arithmetic and visible-key order.
Full-model greedy qualification requires finite complete rows, exact common histories and
positions, all 12 archived winners, no-tail final-row extraction and a window crossing
inside a batch. Distribution metrics are diagnostic, not a newly inferred error budget;
this scope does not establish sampling fidelity, task quality or SLO goodput.

### Reordered cross-sequence CUDA decode

Status: the loader selects the qualified RTX 4090/E4B/prepared-4K model-wide path
described under [model-wide physical preparation](#model-wide-physical-preparation-and-result-mapping).
The original reordered four-sequence prototype still fails its frozen bit-equality
gate. A new experiment may
qualify reordered decode without scalar-logit bit equality; it must not relabel that
old result. The [frozen Gemma gate](../benchmarks/gemma4-cuda-baseline.md#reordered-four-sequence-decode-advancement-contract-2026-10-29)
owns the concrete cohort and pass criteria.

Keep BF16 operands/results, FP32 accumulation and disallowed reduced-precision
reductions. This permits different GEMM reduction order, not different precision,
model equations, normalization or rounding boundaries. Inventory every changed matrix
geometry, including the vocabulary head: prefill keeps that head scalar and therefore
does not qualify a batched head. Independently bound changed GEMMs and compare unchanged
operators on shared operands exactly. A binary64 diagnostic is not automatically an
exact reference or a certified bound; prove its domain or use an enclosure.

Validate full-model common histories, positions, finite complete logits, independent
archived predictions and continuation routing. Cache bytes must match each sequence's
own produced K/V and prior history; they need not equal serial K/V after a legitimate
upstream GEMM difference. Preserve exact checks for unchanged prefill and serial fallback.
A component bound is not an accumulated-logit budget. KL, TV and logit errors remain
diagnostic unless a separate independent distributional contract is accepted.

Require independent labeled generation evidence before performance advancement. The
initial finite-corpus screen permits no per-item EM or token-F1 loss against a fresh
serial control; improvements elsewhere cannot offset a loss. This avoids fitting a
numerical tolerance but establishes neither population non-inferiority nor general
quality equivalence. A pass permits only a private performance experiment. Automatic
selection still needs the intended runtime path, ownership/failure gates and repeatable
end-to-end benefit; sampling, broad quality and competitive acceptance remain separate.

### Native BF16 normalization

Grouped RMS uses the same completion-owned matrix storage as linear execution.
The model selects epsilon, direct learned scales and contiguous group widths;
NVIDIA validates equal input/output shapes, whole groups and live BF16 scale ranges
before invalidating output. Scale-free RMS does not allocate an all-ones parameter.
Gemma normalizes Q/K per head and PLE per layer slice. Fresh V is normalized without
scale at its KV owner; shared-tail consumers must not normalize cached V again.

Possible kernel enqueue retains compiled code/module, associated stable stream,
optional scale allocation and both matrices together. Successful stream completion
publishes output; failure or unwind follows the same retirement/quarantine rule as
linear execution. Kernel code/context overhead is not an application buffer grant;
this operation adds no global device workspace or application submission protocol.
The [RMS component gate](../benchmarks/gemma4-reference/README.md#native-bf16-rms-component-gate)
owns its bounded numerical policy, not a whole-model error budget.

### Native BF16 rotary execution

Rotary execution has two completion-owned operations. Factor preparation consumes the
model's padded FP32 inverse frequencies and integer positions, evaluates FP32 phase and
device cosine/sine, duplicates the half-head vector and stores BF16 factors. Application
owns the split-half arithmetic and its eager rounding boundaries. The model owns the
frequency values, position selection and any padded halves; the backend does not derive
frequencies from theta.

Factor storage is charged at construction: one frequency buffer and one position buffer
sized by the declared row capacity, with positions re-uploaded and drained per call.
Factor matrices are caller-owned outputs that need not hold earlier results. Application
validates dimensions, whole heads, positive even widths, initialized input and factors,
actual allocation ranges and one common stable stream before output changes. Each pending
completion retains exactly the buffers and code its launch can access, so failed or
uncertain enqueue/completion quarantines that envelope and retained access blocks close
or reuse until an acknowledged drain. Compiled code and context overhead is not charged
as an application buffer. No asynchronous submission, cancellation or model-recovery
protocol is added here.

### Snapshot replacement

Start with one loaded execution owner's lifetime pinning one snapshot. Implement
**drain-and-replace** first: stop new admission, finish/cancel old work, establish
completion, release old resources, then publish the replacement. Concurrent old/new
snapshots are a distinct double-buffered policy requiring measured extra capacity,
not another name for draining.

An accepted request uses one coherent snapshot. Derived-state reuse requires semantic
compatibility (parameters, adapters, processor, numerical policy and trust domain)
and physical compatibility (backend, encoding, layout, addresses where captured).
Do not partially reuse hybrid continuation unless all required components form a
valid boundary. Exact snapshot identity is a safe initial compatibility policy;
relax it only with evidence.

Trainer-to-rollout updates eventually prepare a serving materialization and publish
it at an explicit version boundary. Inference must never observe tensors while an
optimizer mutates them. Sharing logical parameter identity does not require training
master weights and quantized serving weights to share an allocation.

## Acceptance evidence

- Positive partial prefill, final-prefill output rules, credit refunds, malformed
  mixed rows with no logical commit, cancellation during delayed completion.
- Discard before admission, during execution, after terminal publication, on decoder
  errors and on batch failure; stalled and healthy consumers together; bounded memory.
- Multiple callers, queue saturation, cancellation under saturation, owner shutdown,
  lost-wakeup interleavings and worker failure propagation.
- A real asynchronous encoder: aggregate resource pressure, partial enqueue failure,
  abandonment of new persistent growth, consumer stalls, failed handoffs and delayed
  producer/consumer completion without premature reuse or leaked reservations.
- AR continuation: per-request capacity within the declared bound, capacity exhaustion
  as waitable backpressure rather than a fault or an unbounded deferral, reuse only at a
  boundary whose every component is valid, eviction of unreferenced storage, preemption
  by recomputation, and cancellation that leaves no continuation charge behind.
- Small payloads with large capacities, many empty messages, oversized options behind
  blocked preprocessing, non-AR input-byte saturation and local shutdown with sibling progress.
- Multiple independent submissions, out-of-order completion, immutable staging/table ownership,
  EOS/cancellation with extra physical work, and failed-drain retention without slot reuse.
- Speculative zero/partial acceptance, correction, early stop, all-component rollback and
  sampling consistency; no cache publication of tentative state.
- Snapshot draining and replacement, incompatible adapter/processor state, and later
  explicit overlap accounting before supporting concurrent versions.

Host fixtures prove lifecycle transitions, not GPU memory safety or model support.
Run real device qualification for the affected execution path.
