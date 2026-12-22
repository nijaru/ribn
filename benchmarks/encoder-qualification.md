# BERT encoder device qualification

Date: 2026-09-15
Status: hardware-qualified at `11e3c7c` for the fixture geometry, the pool-backed
runtime wiring (slices 3b.2–3c), the encoder's own retirement cycle behind an injected
post-enqueue failure, cancellation before and after enqueue, and a lagging consumer
beside a healthy peer. This fixture does not establish downstream workspace
headroom; that needs a real encoder-to-decoder pipeline sharing the pool. The
[2026-11-28 follow-up](#cuda-shutdown-and-consumer-retirement-2026-11-28) also
qualifies retryable shutdown, consumer discard and partial request construction.

Result: the device encoder reproduces an independent Hugging Face `transformers`
reference for all four fixture cases, worst absolute deviation `4.77e-7` on hidden
states and `1.77e-8` on pooled output — fp32 accumulation-order agreement, not a
tolerance grant. The same build runs the encoder through `ribn-batch` under a
constrained shared pool, hands each result to its consumer device-resident, and keeps a
quarantined submission together with the pool charge covering it until a drain proves
completion.

## What this qualifies

`engine-bert` runs a BERT-style bidirectional encoder on CUDA: embedding summation,
mean-centred LayerNorm, exact-erf GELU, masked scaled-dot-product attention, dense
projections on cuBLAS, and a pooler head. The primitives live in
`crates/nvidia/src/encoder_ops.rs`; the model composition and parameter mapping live
in `crates/bert`.

This is the first non-decoder model path in the repository. It exists as the real
device work that the resource protocol's encoder/prepared-resource representation
must be determined from (roadmap slice 3), and as a second model family that
pressure-tests model-local integration.

## Oracle

The oracle is deliberately not another Ribn entrypoint. `crates/batch/tests/fixtures/
bert-tiny/generate.py` seeds PyTorch, builds a `BertModel`, and writes
`config.json`, `model.safetensors` and `reference.json`; the expected
`last_hidden_state` and `pooler_output` values come from Hugging Face
`transformers` 4.53.2 / torch 2.14.0. The host reference in
`crates/batch/tests/bert_architecture.rs` consumes the same fixture, so the device
path is checked against the same independent implementation rather than against the
host path.

Fixture geometry: `vocab_size=13`, `hidden_size=12`, `num_hidden_layers=2`,
`num_attention_heads=3`, `intermediate_size=20`, `type_vocab_size=3`,
`max_position_embeddings=16`, `hidden_act=gelu`, `layer_norm_eps=1e-12`, fp32.

Cases: one single-token request, one three-token request with real attention scores,
one four-token request with two token types, and one padded request whose mask
removes the last position as a key.

## Command

Run serially on an idle GPU, one model process at a time:

```sh
# From the repository root on the CUDA host
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
cargo test --release -p engine-bert --features cuda --offline \
  -- --ignored --test-threads=1 --nocapture
```

## Results

Measured 2026-09-15 on the idle RTX 4090 (driver 615.71.09), Rust 1.98.0, release
mode. Absolute deviation from the reference, one element at a time, tolerance
`2.0e-5`:

| Case | hidden elements | `last_hidden_state` max abs | `pooled_output` max abs |
| --- | ---: | ---: | ---: |
| `single_token` | 12 | 1.19e-7 | 7.45e-9 |
| `real_attention_scores` | 36 | 2.38e-7 | 1.77e-8 |
| `segment_types` | 48 | 2.38e-7 | 1.49e-8 |
| `padded_tail` | 48 | 4.77e-7 | 1.68e-8 |
| worst over cases | — | **4.77e-7** | **1.77e-8** |

Two further device tests pass: a submission reports its real completion state and
its device-byte envelope and can be read repeatedly after completion, and requests
outside the model's vocabulary/type/position range are refused before touching the
device with the encoder still usable afterwards.

## Runtime wiring

`crates/bert/tests/encoder_runtime.rs` runs the same encoder as a `ribn-batch`
executor. All three tests pass in the command above, in the same serialized run as
the parity cases:

- **The shared pool bounds execution.** With a pool sized to exactly two requests'
  envelopes and three queued requests, one step executes two and the next reports
  `Blocked(Pool { requested, available: 0 })`. The envelope the pool was charged for
  equals the storage that actually exists: `EncoderSubmission::device_bytes` counts
  the live buffers and is asserted against `CudaBertEncoder::request_bytes`, so a
  prediction that under-reports the device footprint fails here.
- **A device-resident result keeps its charge across dequeue.** Taking a completion
  out of the runtime leaves the pool charged until the result is dropped: a stalled
  consumer blocks a sibling, and releasing one result admits exactly one queued
  request. The consumer establishes completion before reading.
- **Permanent infeasibility is rejected while a peer progresses.** A sequence longer
  than the model's position embeddings is rejected as `SequenceTooLong`, and a
  sequence whose envelope exceeds the whole pool is rejected as
  `RetainedOutputTooLarge`; the healthy request queued behind each one still runs.
- **Cancellation releases nothing it does not hold, and never lets go of what it
  does.** Cancelling a request that is waiting for capacity executes nothing and leaves
  the sibling's charge untouched; cancelling a request whose result was already retained
  hands that result and its charge to the encoder through `retire`, and the charge is
  released only by a proven drain.
- **A lagging consumer does not block a peer.** Two runtimes share one pool while the
  first never awaits or releases its result: the peer is admitted as soon as it consumes
  its own, the lagging charge is untouched, and consuming the lagging result releases
  exactly that envelope.
- **A rejected work submission keeps its charge and refuses new work.** With the
  encoder's completion event deliberately not recorded after the forward pass was
  launched, and the following drain reported as unprovable, the encoder holds one
  quarantined submission whose device bytes and pool charge are equal and still
  reserved, refuses new submissions with `EncoderError::Faulted`, and returns to
  service once a drain succeeds and releases exactly that charge. Fault injection is
  the only way to reach this path on demand: production reaches it on an OOM or a
  device fault, and a qualification run can schedule neither.

Host evidence for the same contract (constrained pool, deferred completion that must
be awaited before reading, charge surviving dequeue, a stalled consumer beside a
healthy peer) is in `crates/batch/tests/{capacity_readiness,device_result_handoff}.rs`,
which exercise the real `BatchRuntime` and `BytePool` against a fixture device.

## CUDA shutdown and consumer retirement (2026-11-28)

The release suite above passed all 13 device tests on the RTX 4090, driver
620.70.10, CUDA toolkit 13.3. The four pinned reference cases retained their
original worst deviations.

- A failed producer drain keeps the checkout charged and faults the encoder.
  A failed wait after checked frees keeps the full grant without submitting
  those frees again. Retrying runtime shutdown keeps direct admission closed.
- Both direct Drop of a dequeued `Completed` and Drop after conversion to
  `EncoderResult` keep the grant across an injected post-free wait failure.
  The producer runtime was shut down and dropped first. A sibling runtime
  could not reserve the bytes until the retained retirement handle retried the
  wait successfully and published capacity readiness.

That run used the default CUDA stream, so the sibling test did not cover
separate streams.

### Partial workspace retirement

The follow-up release run passed all 14 device tests with a private stream per
encoder and the same reference deviations. It explicitly checked that producer
and sibling used different streams. Failing the first allocation returned a
clean refusal. Failing the fourth left three allocations (48 bytes), and
failing after the first token upload left the full workspace. In both latter
cases, the full request lease remained charged when a wait failed. The sibling
was blocked until checked retirement succeeded and woke the pool waiter.

These tests inject errors; they do not exercise natural CUDA OOM, concurrent
forward-pass throughput, or a full physical-memory bound.

## Host sequence-limit repair

```sh
cargo test -p engine-bert --features cuda --locked
```

`EncoderPreparation` replaces the unbound shape/selection helpers. It owns a validated
model-config snapshot and the intersection of model positions with a positive backend
sequence limit. CUDA construction uses `CudaEncoderOps::MAX_ATTENTION_SEQUENCE`, the
same 4096-token bound enforced by the attention launch. Selection, byte-envelope
calculation and enqueue consume that preparation. Model position tables are not
truncated: a larger table remains valid for requests within the backend limit.

A host regression reproduced the old selection accepting both a 4097-token request
and its healthy peer (exit 101 against the expected local rejection). The fixed gate
passes, accepts the 4096 boundary and keeps the original 4097 model-position capacity.
A separate profile-backed `BatchRuntime` test substitutes only execution and proves
that an infeasible request between healthy peers is rejected under its own identity,
reserves nothing, never reaches execution and leaves both peers progressing.
Existing envelope and request-validation coverage now exercises the prepared interface.

These are host preparation/runtime results, not new CUDA numerical, long-context,
physical-memory or failed-drain qualification. Unchanged kernels' existing tiny fixture
cases were [rerun on device](runtime-contract.md#device-re-execution-2026-10-16-7d99af9);
that does not device-qualify the host-tested 4096/4097 boundary. See the
[qualification history](../docs/qualification-history.md#immediate-bounds-and-lifecycle-repairs)
for the encoder application gates at that revision.

## Limits

- One tiny fixture geometry. A production-size encoder must be re-qualified at its
  own width, depth and sequence length; nothing here claims support for any specific
  published checkpoint.
- fp32 only. No quantized, f16/bf16 or fused execution variant exists on this path.
- Attention runs one block per (query position, head) and is not a throughput
  implementation. This is correctness evidence, not a performance claim, and no
  serving comparison follows from it.
- The masked case covers key masking, not a fully masked query row; that row is
  defined to produce zeros rather than NaN, which the fixture does not exercise.
- Runtime wiring is exercised, not qualified under stress. Delayed completion with a
  genuinely lagging consumer, cancellation before and after enqueue, and a failed
  handoff are roadmap slice 3c; the uncertain-failure path is qualified behind fault
  injection rather than a natural device failure.
- The shared pool covers request workspace, not model weights, CUDA allocator
  caching, or all driver allocations. Prepared-model loading and pinned staging
  do not use the request workspace's retirement owner.
- The whole request envelope stays charged through result retirement. Releasing
  completed temporary storage early (the activations after the last kernel) is not
  implemented, so peak pool demand is the request's full footprint rather than its
  settled footprint.
- Batching means several single-request submissions enqueued on one stream, not one
  padded device batch. A fused batch would need its own numerical and throughput
  qualification.
