# Qwen multi-token prefill qualification

These results cover the existing `qwen35` GGUF path, including the pinned
Qwen3.8-27B workload. They are not Qwen4 evidence; see the separate
[Qwen4 qualification plan](qwen4-qualification.md).

Initial qualification: 2026-09-12, `0496f79`, pinned artifact. Production Qwen loading
now selects an eight-token same-sequence prefill lane independently of request concurrency.
It batches token-independent operations and multi-row causal attention; convolution/GDN
recurrence remains ordered per token. Serial remainder stays on the batch-1 path. By
default the lane also samples the final prompt token from the last chunk row when the
prompt is an exact whole number of chunks and the lane runs warp projections without the
chunk scan; every other shape or mode keeps the serial final step. On the 2026-10-17
endpoint cohort that halved short-prompt TTFT p95 and left the mixed cohorts within noise;
see the
[sampled-final measurement](runtime-contract.md#sampled-final-prefill-chunk-2026-10-17-promoted).
GDN scan remains opt-in while its full-model numerical gate fails. The
[64/128-row compact MMQ pilot](#compact-mmq-full-model-pilot-2026-12-01)
uses a disposable build and does not change these paths.
See [current source and limits](../docs/architecture.md) and
[recent device re-execution](runtime-contract.md#device-re-execution-2026-10-16-dc4aed0).

The dated results below retain their measured implementation and conditions. The initial
intermediate candidate was 1.71x–1.79x serial at the eight-member cap with no decode
regression; later sections record its integration and multi-row attention changes.

This gate decides whether Ribn's experimental same-sequence Qwen prefill path is
safe and useful enough to consider for serving. It is deliberately separate from
the scheduler: the scheduler already emits prompt chunks, while this work changes
how the Qwen/CUDA backend executes one chunk.

The initial candidate was an intermediate optimization. It batched prompt-token rows
through token-independent projection, normalization and FFN work, while keeping
convolution history, Gated DeltaNet recurrent-state updates, KV append and causal
attention ordered by token. A separate host-only test proves the true chunked GDN
triangular formulation against the direct recurrent definition; that algebra is the
oracle for a later scan/chunk CUDA kernel, not evidence that such a kernel is already
implemented.

## Preconditions

Use an authorized, idle RTX 4090. Do not evict or interrupt another GPU workload to
run this gate.

Record before every qualification session:

```sh
git rev-parse HEAD
nvidia-smi
sha256sum ~/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
rustc --version
cargo --version
```

Keep driver/CUDA versions, clocks or power limits, other visible GPU processes, and
thermal state with the raw logs. Use one unchanged release build and one unchanged
model artifact for compared timings.

## 1. Correctness: hybrid-prefix diagnostic

This faster ignored test stages the first four language layers (three recurrent,
then one full-attention layer). It compares every prompt-row hidden state from a
four-token same-sequence chunk against serial batch-1 prefill, then executes one
additional continuation token through both persisted states.

```sh
cargo test -p engine-nvidia --features cuda --test cuda_reference \
  same_sequence_prefill_chunk_matches_batch1_hybrid_prefix \
  -- --ignored --exact --test-threads=1 --nocapture
```

Use this first because failures are cheaper to bisect than the full model. A failure
means the candidate is not eligible for serving selection regardless of benchmark
results.

## 2. Correctness: full 64-layer model

This ignored test stages the complete 64-layer Qwen text path, runs eight prompt
tokens through serial batch-1 and same-sequence chunk prefill, compares every final
layer hidden row, then executes a continuation token through both states. That last
step is important: matching prompt residuals alone is not enough if recurrent or KV
state was persisted incorrectly.

```sh
cargo test -p engine-nvidia --features cuda --test cuda_reference \
  same_sequence_prefill_chunk_matches_batch1_full_model \
  -- --ignored --exact --test-threads=1 --nocapture
```

Both ignored parity tests currently use the pinned local path
`~/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf`. If the qualification
artifact moves, update the test path deliberately rather than silently substituting
a different checkpoint.

Passing this test qualifies the current eight-row candidate only for the tested
artifact, implementation and tolerance. It does not qualify arbitrary Qwen geometry,
other quantization formats, or a future true chunked GDN kernel.

## 3. Prefill timing: serial baseline versus chunk execution

The benchmark stages the model before starting the prefill timer, so the reported
prefill interval excludes the one-time checkpoint read/device upload. Decode remains
the same host-driven batch-1 path in both modes.

Run a serial baseline and chunk sizes 2, 4 and 8 at multiple prompt lengths. Keep the
output budget fixed so the benchmark remains within its 512-token test KV cache.

Example 257-token matrix:

```sh
export ENGINE_QWEN_GGUF=~/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf

cargo run --release -p engine-nvidia --features cuda --example qwen_decode_bench -- \
  --tokens=64 --prompt-tokens=257
cargo run --release -p engine-nvidia --features cuda --example qwen_decode_bench -- \
  --tokens=64 --prompt-tokens=257 --prefill-chunk=2
cargo run --release -p engine-nvidia --features cuda --example qwen_decode_bench -- \
  --tokens=64 --prompt-tokens=257 --prefill-chunk=4
cargo run --release -p engine-nvidia --features cuda --example qwen_decode_bench -- \
  --tokens=64 --prompt-tokens=257 --prefill-chunk=8
```

Repeat the matrix at prompt lengths 65, 257 and 447. With `--tokens=64`, 447 is the
largest of these that fits the benchmark's 512-token state allocation. Run each cell
at least five times after one discarded warmup run and keep all raw output.

For each cell record median prefill wall time and spread. Also retain decode time as
a regression check even though the candidate does not intentionally change decode.
Do not compare staging time as part of the prefill result.

## 4. Correctness: consecutive chunks

The single-chunk gate proves one chunk against one serial prefix. Serving drives chunks
in sequence, so a second gate runs three consecutive eight-token chunks (24 prompt
tokens) through all 64 layers, compares every chunk's rows against the serial batch-1
hidden states for the same positions, then continues one token on both paths:

```sh
cargo test -p engine-nvidia --features cuda --test cuda_reference \
  same_sequence_multi_chunk_prefill_matches_batch1_full_model \
  -- --ignored --exact --test-threads=1 --nocapture
```

This covers what a single chunk cannot: KV rows and recurrent state carried across a
chunk boundary. A stale convolution history, a GDN matrix advanced out of prompt order,
or a position-dependent full-attention write would only diverge from the second chunk
on, and would leave a one-chunk gate green.

## 5. Correctness and effect through the serving seam

The integration is gated, not only the kernels:

```sh
cargo test -p engine-nvidia --features cuda --test cuda_reference \
  serves_chunked_prefill_matching_the_serial_path \
  -- --ignored --exact --test-threads=1 --nocapture
```

One 21-token prefill segment goes to two dispatchers that differ only in the prefill
lane: the chunked one runs two eight-token chunks, four serial tokens, then the sampling
token, while the serial one runs all 21 tokens serially. Both must sample the same
token and agree on the following eight decode steps. The prompt is the base prompt plus
the first sixteen tokens llama-server generated for it, so the expected continuation
comes from an independent engine. The test also asserts the lane is configured, because
a regression that silently dropped it would otherwise leave the test green while
measuring nothing.

Serving-level effect uses the serving benchmark, which drives the real scheduler and
runtime rather than the decoder directly, at a 257-token prompt and one unchanged
release build:

```sh
ENGINE_QWEN_GGUF=/path/Qwen3.8-27B-UD-Q4_K_M.gguf \
target/release/examples/qwen_serving_bench \
  --concurrency=4 --tokens=32 --prompt-tokens=257 --print-tokens [--prefill-chunk=8]
```

The prompt is the same five tokens cycled to length, which makes this a prefill-cost
fixture rather than a realistic prompt distribution; the token streams it prints are
the parity check for the same run. *The sweep section at the end of this document
repeats the measurement with a real prompt's content at three lengths, and the
`--prompt-fixture` flag added there is the way to do it.*

## 6. Where prefill time goes

Before optimizing further, measure. `nsys` over one 257-token prefill with one decode
step, release build, pinned artifact:

```sh
ENGINE_QWEN_GGUF=/path/Qwen3.8-27B-UD-Q4_K_M.gguf \
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-memory-usage=false \
  -o /tmp/prefill target/release/examples/qwen_decode_bench \
  --prompt-fixture=crates/qwen/tests/fixtures/qwen38-code-fill4096-257.tokens \
  --tokens=1 --prefill-chunk=8
nsys stats --report cuda_gpu_kern_sum /tmp/prefill.nsys-rep
```

| mode | prefill wall | GPU kernel time | kernel launches |
| --- | --- | --- | --- |
| chunk 8 | 6.582 s | 6.55 s | 69,512 |
| serial | 11.629 s | 11.44 s | 309,864 |

Both modes are GPU-bound; wall time is within 2% of kernel time, so launch overhead is
not the limiter and neither is host code. Composition of the chunk-8 prefill:

| family | GPU time | share |
| --- | --- | --- |
| quantized GEMV (`*_gemv_warp_batch`) | 5.41 s | 83% |
| attention (`attn_score_gqa`) | 0.68 s | 10% |
| recurrent/GDN kernels | 0.34 s | 5% |
| norms, rope, elementwise | ~0.12 s | 2% |

The GEMV share is the finding, and one kernel pair shows why it is larger than it
should be. `iq4_xs_gemv_warp_batch` decodes each weight element once per launch and
reuses it across all eight members, so a chunk-8 launch reads exactly the bytes a
batch-1 launch reads:

| kernel | launches | time per launch | weight bandwidth |
| --- | --- | --- | --- |
| `iq4_xs_gemv_warp` (batch 1) | 30,186 | 83 us | ~447 GB/s |
| `iq4_xs_gemv_warp_batch` (batch 8) | 3,744 | 479 us | ~95 GB/s |

Same bytes, 5.8x the time. Per member the batch kernel is therefore only 1.38x cheaper
(60 us against 83 us) although it reads one eighth of the weights per member, and its
throughput is about a tenth of the card's HBM peak. Switching kernel family does not fix
it: `--gemv=int-dot` completes the same chunked prefill in 5.346 s (1.23x) and the same
serial prefill in 10.851 s (1.07x).

The consequence for sequencing is that the two named next steps are worth about 15% of
prefill between them - attention 10% and the recurrent scan 5% - while a batched GEMV
that reached the batch-1 kernel's own bandwidth would cut roughly 2.8x off the whole
prefill (5.41 s to about 1.9 s) with no numerical change and no new kernels. Optimize
the batch GEMV's memory behavior first; the multi-token attention and chunked GDN work
remains worth doing, and is now second.

Not measured here: achieved occupancy and stall reasons, which need `ncu`. Profiling
counters are unavailable on this host (`ERR_NVGPUCTRPERM` without root), so the cause
inside the batch kernel is inferred from bandwidth and launch geometry rather than
observed. *Resolved: the batched-GEMV result section below names the cause (strided
scalar activation loads) and measures the fix; the ordering above is now satisfied, and
multi-token attention leads the remaining work at 27% of prefill kernel time.*

## Promotion rule

Do not wire the candidate into serving unless all of the following are true:

- both ignored parity gates pass on the pinned 4090/artifact;
- repeated chunk timings show a meaningful prefill improvement over serial execution
  on more than one prompt length and the improvement is larger than run-to-run noise;
- no material decode regression appears in the same runs;
- memory use remains safe on the qualification GPU;
- cancellation/error lifetime rules remain conservative when the path is integrated
  through the serving dispatcher.

If chunk size 8 wins only on one synthetic prompt or the effect is within timing
noise, keep the path experimental and continue directly toward a true chunked GDN
and multi-token attention implementation instead of adding serving complexity for a
weak result.

## After the intermediate gate

The next performance step should be evidence-driven, and section 6 is that evidence.
The host test `gdn_chunk_reference.rs` already validates the unit-lower-triangular chunk
transform against token recurrence for nonzero initial state and multiple chunk sizes,
so a backend-specific chunked GDN kernel that scans recurrent state across chunks rather
than across every token remains well supported and worth building. It is also worth
about 5% of prefill, while the batched quantized GEMV kernels hold 83% and run at a
fraction of the bandwidth the batch-1 kernels achieve on identical weight bytes. Fix the
GEMV memory behavior first; the GDN and attention kernels remain the next qualified
targets after it. *The GEMV fix landed in the batched-GEMV result section below, which
re-measures this composition: multi-token attention is now the largest single item and
the batch GEMV families the next.*

Full-attention prefill should likewise move toward an actual multi-token attention
implementation rather than repeatedly invoking the decode attention kernel. These
are model/backend execution changes; they do not require inventing a new top-level
scheduler contract.

## Qualification result, 2026-09-12 (head `0496f79`)

Session preconditions, recorded before the run:

```text
git rev-parse HEAD      0496f792d22ae93c3db465bb781fe19afbf4f5e0
artifact sha256         322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482
rustc / cargo           1.98.0 / 1.98.0
driver / CUDA UMD       615.71.09 / 13.4
GPU                     RTX 4090, 24564 MiB, idle (only gnome-shell/Xwayland resident)
```

Across the 72 timing runs the GPU stayed at 45-57 C and 241-361 W with no reported
HW or thermal slowdown. Raw output is kept at
`benchmarks/results/legacy-desktop/ribn-prefill-gate-2026-09-12/`; benchmark output is gitignored by the
`benchmarks/results/` policy, so the summary below is the committed record.

### Correctness

Both ignored gates passed on the pinned artifact:

```text
same_sequence_prefill_chunk_matches_batch1_hybrid_prefix  ok  164.78 s
same_sequence_prefill_chunk_matches_batch1_full_model    ok  173.74 s
```

The hybrid gate compares every prompt row of a four-token chunk through three
recurrent layers plus one full-attention layer against serial batch-1 execution, then
runs a continuation token through both persisted states. The full gate does the same
across all 64 layers with an eight-token prompt. Passing qualifies this implementation
at this artifact and tolerance (5.0e-3), and nothing else.

### Prefill timing

Three prompt lengths, four modes, six runs each with rep 0 discarded as warmup, one
unchanged release build, `--tokens=64`. Mode order rotates per repetition so no mode
is confounded with thermal drift. Values are medians of the five measured runs in
seconds; the parenthesized number is speedup against that prompt length's serial
median.

| prompt tokens | serial | chunk 2 | chunk 4 | chunk 8 |
| --- | --- | --- | --- | --- |
| 65 | 2.786 | 2.772 (1.01x) | 1.900 (1.47x) | 1.556 (1.79x) |
| 257 | 11.573 | 11.460 (1.01x) | 7.931 (1.46x) | 6.549 (1.77x) |
| 447 | 21.134 | 20.844 (1.01x) | 14.681 (1.44x) | 12.350 (1.71x) |

Per-cell spread was 0.006-0.029 s, so every speedup above is two orders of magnitude
outside run-to-run noise. Decode medians were 2.921/3.215/3.505 s at 65/257/447 prompt
tokens and within 0.002 s of that in every chunked mode at the same prompt length, so
no decode regression appears. Chunk 2 is indistinguishable from serial; the win grows
with chunk size up to the 8-member cap, which is consistent with amortizing weight
reads across prompt rows.

Device memory during a chunk-8 447-token run peaked at 16221 MiB used of 24564 MiB
(7940 MiB free) including the full staged model, so the candidate does not create
memory pressure at this workload size.

### Decision

This is promotion case C: parity passes and the prefill win is substantial and
repeatable across all three prompt lengths, so the candidate is eligible for
backend-local serving integration with the scheduler contract unchanged. Independent
same-sequence lane sizing, backend subchunking, keeping the logits-producing prompt
token on the existing output path, and conservative asynchronous fault handling are
the integration conditions. Production serving was not changed in this session, so
serving still executes prompt tokens serially and this path stays opt-in through the
benchmark flag until that integration is qualified in turn.

## Serving integration result, 2026-09-12 (heads `150bb62`..`4c22e11`)

Case C was carried out. Chunked prefill is now the backend's default prefill strategy
for this path, and nothing above the backend changed: a prefill segment is still one
segment with one outcome, the scheduler still asks for its 16-token prefill chunks,
and the lane is a private copy of the batch-1 executor's bindings that adds only
per-lane scratch. Whole leading chunks leave the serial path; the tail, and on a
sampling segment the final logits-producing token, stay serial. Lane size is
independent of `max_pending_rows` and of the decode lanes, so one long prompt chunks
even in a dispatcher prepared for two concurrent decodes - the serving-seam gate
asserts exactly that, because a regression silently tying the lane to request
concurrency would otherwise leave a differential test green while measuring nothing.

Session preconditions: the same artifact (sha256
`322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`), driver 615.71.09
on an idle RTX 4090 (241 MiB used, 0% utilization, 43 C between stages), rustc/cargo
1.98.0. Raw logs and per-stage `nvidia-smi` records are in the session evidence
directory.

### Gates

| gate | test | head | result |
| --- | --- | --- | --- |
| single chunk, 4 layers | `same_sequence_prefill_chunk_matches_batch1_hybrid_prefix` | `0496f79` | ok, 164.78 s |
| single chunk, 64 layers | `same_sequence_prefill_chunk_matches_batch1_full_model` | `3183d44` | ok, 173.89 s |
| three consecutive chunks | `same_sequence_multi_chunk_prefill_matches_batch1_full_model` | `3183d44` | ok, 174.81 s |
| serving seam | `serves_chunked_prefill_matching_the_serial_path` | `4c22e11` | ok, 174.18 s |
| end-to-end runtime | `prepared_qwen_matches_reference_and_preserves_cancelled_peers` | `4c22e11` | ok, 1256.57 s |

The end-to-end gate is the only one that exercises the production loader, `Engine`,
scheduler, and live cancellation together: a 257-token prompt at concurrency 1/2/8/9
plus in-flight decode cancellation with peer progress at 2 and 8, against the
llama.cpp fixture in `crates/qwen/tests/fixtures`. Chunking was enabled by default for
that run, and the same fixture is what exposed the long-prompt item below. Two
construction faults in the new gates are part of the record only as fixes: the
three-chunk gate first used a KV capacity its own prompt outgrew, and the first
attempt at that fix raised the layer count instead of the token block.

### Serving effect

`qwen_serving_bench` driving the real scheduler and runtime, 257-token prompt, 32
output tokens, one unchanged release build (`754ab23`, whose serving code is identical
to `150bb62`):

| concurrency | prefill | TTFT | elapsed | ITL |
| --- | --- | --- | --- | --- |
| 1 | serial | 11.569 s | 13.113 s | 49.82 ms |
| 1 | chunk 8 | 6.595 s | 8.140 s | 49.83 ms |
| 4 | serial | 46.316 s | 50.716 s | 141.92 ms |
| 4 | chunk 8 | 26.369 s | 30.756 s | 141.52 ms |

Time to first token improves 1.75x at concurrency 1 and 1.76x at concurrency 4, with
inter-token latency unchanged, and the printed token streams are identical between
modes. TTFT at concurrency 4 is four times the concurrency-1 value in both modes,
because queued requests' prefills run one after another; chunking shortens each of
them rather than overlapping them. The serial TTFT of 11.569 s also reproduces the
decoder-level benchmark's 11.573 s serial prefill of the same prompt length through a
completely different seam, which is a useful cross-check on both benches.

### Long-prompt finding, and why it is not a chunking effect

The 257-token fixture diverges from llama.cpp at generated step 18, where llama.cpp's
own top-2 margin was 0.2242 nats and ribn prefers the runner-up token. Later
free-running disagreements use changed contexts and cannot identify additional flips. The item is pre-existing
and independent of this work: with chunking disabled the token stream is byte-identical
to the chunked stream, and both diverge at the same step. The earlier harness could not
see it because its five-token prompt gave drift far less room, which is why "200 greedy
tokens match" was never evidence about long prompts. It is recorded in the fixture's
provenance with the full reference continuation, and it is a numerical-fidelity item for
the long-prompt path, not a scheduling or ownership defect.

Margins were then measured rather than assumed, because two engines can pick the same
token for different reasons. `--logit-margins=N` reads the vocabulary logits back
through `CudaQwen35Decode::copy_logits` and prints each step's top five log-probabilities
and top-1/top-2 margin. The old `benchmarks/llama_reference_margins.py` free-ran
llama.cpp from the same fixture prompt, with token IDs and `add_special` disabled.
The histories agree through step 18, so the rows below compare the same input history;
later rows of those historical logs must not be compared across engines. Same
257-token prompt, serial Ribn prefill for this historical comparison:

| step | llama.cpp margin | ribn margin | margin error | worst shared top-5 error |
| --- | --- | --- | --- | --- |
| 0 | 0.8779 | 0.7967 | 0.0812 | 0.1064 |
| 11 | 3.6355 | 3.6820 | 0.0465 | 0.1055 |
| 12 | 0.1855 | 0.1655 | 0.0200 | 0.0910 |
| 14 | 0.3488 | 0.2044 | 0.1444 | 0.1245 |
| 17 | 2.9102 | 2.8642 | 0.0460 | 0.1040 |
| 18 | 0.2242 | 0.0088 | 0.2154 | 0.1953 |

The 0.0088-nat Ribn margin confirms a near-tie in its own distribution, but does not
justify the cross-engine error or establish its cause. The shared-top-five
discrepancies recorded above are not an acceptance tolerance. Their roughly flat
step profile cannot distinguish quantized kernel ordering from state, position or
other numerical defects; common-history and intermediate-state comparisons remain
necessary. No error budget follows from the reference's margin.

That pass also produced a stronger statement about the integration than token equality:
**chunked and serial prefill emitted identical log-probability tables for all 20 steps**
(`diff` of the two runs is empty), so chunking changes which kernels execute, not what
they compute. The 20-step tables are in the session evidence directory as
`11-margins-reference.log` and `12-margins-ribn-{serial,chunk8}.log`. That property is
load-bearing, not incidental: it is why the chunked prefill gates below can compare
against the serial oracle at all. The batched-GEMV result section re-verifies it at a
later head with a different kernel-internal accumulation order; the tables recorded here
shifted by at most 2e-4 nats as a result, and the reference comparison and step-18 flip
above are unchanged.

### Margin probe procedure

The collector now requests one prediction at each exact Ribn token history, including
after a disagreement. It requires the artifact/prompt context emitted by the current
Ribn bench; old logs without that context must be regenerated. It never starts or stops
a model server. On an available device, serialize these model processes under the existing
qualification lock and confirm the GPU is idle before each launch:

```sh
# Run Ribn first, then stop it before starting the reference.
ENGINE_QWEN_GGUF=/path/Qwen3.8-27B-UD-Q4_K_M.gguf \
cargo run --release -p engine-nvidia --features cuda --example qwen_decode_bench -- \
  --prompt-fixture=crates/qwen/tests/fixtures/qwen38-code-fill4096-257.tokens \
  --tokens=20 --logit-margins=20 > /tmp/ribn-margins.txt

# In an owned process, start the independently pinned reference and wait for /health.
llama-server -m /path/Qwen3.8-27B-UD-Q4_K_M.gguf -c 1024 -np 1 -ngl all \
  -fa on --host 127.0.0.1 --port 8099

# In another shell, after readiness; output directory must not already exist.
python3 benchmarks/llama_reference_margins.py \
  --ribn-margins /tmp/ribn-margins.txt --url http://127.0.0.1:8099 \
  --reference-build 'llama.cpp 4e416ee73; independently checked server build' \
  --output /tmp/qwen-common-history
```

The native API contract was checked against llama.cpp
[`4e416ee73`'s server README](https://github.com/ggml-org/llama.cpp/blob/4e416ee73/tools/server/README.md)
and [response serializer](https://github.com/ggml-org/llama.cpp/blob/4e416ee73/tools/server/server-task.cpp).
Negative temperature requests greedy selection with raw-logit softmax probabilities;
only the temperature sampler is enabled, post-sampling probabilities and EOS bias are
disabled, and special tokens are not inserted. Each prefix is fully recomputed with
prompt reuse disabled. That is a different reference evaluation schedule from one
continuous AR session and must remain identified in the evidence, not interpreted as
bit-identical execution. Unexpected settings, cache reuse, truncation, malformed/nonfinite
probabilities or a failed request leave an incomplete report and a nonzero exit.

`comparison.json` reports winner disagreements and log-probability differences only
where both top-five lists contain the token; missing support is `null`, not zero error.
Ribn's printed values have four decimal places. Exact requests/responses, source-log
hashes and partial evidence are retained, including after failure; existing output
is never replaced. Server build/model identity remains a caller assertion, so preserve
its command, artifact hash and logs separately. These files contain prompt/response
content; use public fixtures and keep them outside version control. No numerical or
task-quality threshold is inferred. The new collector is host-tested with a CPU HTTP
fixture; it has not yet collected new real-model evidence.

### Decision

Chunked same-sequence prefill is selected by default through `QwenLoadOptions`, with
the scheduler contract, state ownership, cancellation semantics, and output path
unchanged. Still open in this area: true chunked GDN and multi-token attention (the
lane batches projections and feed-forward work per position while recurrence still
advances token by token), the long-prompt fidelity item above, and a serving-relevant
prompt-length sweep with a realistic prompt distribution rather than the repeated
timing fixture (measured in the sweep section at the end of this document).

## Batched GEMV result, 2026-09-13 (head `f68e345`)

Section 6 put 83% of chunked prefill GPU time in the batched quantized-GEMV kernels
and left the reason inferred from bandwidth and launch geometry. The reason was the
activation access, not the weight read. The kernels already decoded each weight
element once per launch and reused it across all eight members, but each lane read
its eight activations one scalar at a time: a warp load spanned 32 different 32-byte
sectors and used 4 bytes of each, so a 1 KiB activation block cost eight L1
wavefronts where one suffices. The weight decode does not scale with the member
count while the per-member activation loads and FMAs do, which is why the batched
kernel landed at about a tenth of HBM peak and only 1.38x cheaper per member than
eight batch-1 launches.

### The change

Raw output - the `int_dot_bench` before/after tables, the nsys report and its kernel
summary, both margin tables, the serving streams, the two gate logs, and per-stage
preconditions (same artifact sha256 as above, driver 615.71.09, RTX 4090) - is in the
session evidence directory `benchmarks/results/legacy-desktop/ribn-prefill-kernels-2026-09-13/`.

Each lane now owns four consecutive activations in the low half of a quantization
block (elements `4*lane`) and four in the high half (elements `128 + 4*lane`). Both
runs are 16-byte aligned, so one member's activations are two `float4` loads per lane
and a warp load covers 512 contiguous bytes. The same lane mapping turns the packed
nibbles of those four elements into one word load per half, so the decode-once
property survives: the K-quant families whose block stride is not a multiple of four
(110 and 210 bytes) read that word as two aligned halfwords, because a 32-bit load
inside such a block faults on the odd rows.

The batch-1 warp kernels take the same mapping and the same decode expressions. They
had the same activation access pattern, and sharing the accumulation order - rather
than only the layout - is what keeps chunked prefill bit-identical to serial prefill
instead of merely within a tolerance. The first attempt changed only the batched
kernels, and the three-chunk gate then measured 6.2e-3 against its 5.0e-3 tolerance:
a valid but different summation order through 64 layers. Restoring one shared order
removed the question instead of widening the gate.

`decode_f16` is now `cvt.f32.f16`. Every binary16 value is exactly representable in
binary32, so it is bit-identical to the sign/exponent expansion it replaces while
costing one instruction instead of a per-block shift loop. The 32-element block
families notice it most: one scale covers 32 elements there against 256 in the
K-quants, so the same decode is amortized over eight times fewer elements.

### Kernel-level effect

`crates/nvidia/examples/int_dot_bench --iters=50`, synthetic weights at representative
Qwen shapes, weight bytes counted once per launch:

| family | shape | batch 8 before | batch 8 after | batch 1 before | batch 1 after |
| --- | --- | --- | --- | --- | --- |
| IQ4_XS | 5120x5120 | 82.0 | 379.5 | 419.6 | 719.1 |
| IQ4_XS | 5120x17408 | 85.3 | 363.1 | 494.7 | 965.4 |
| IQ4_XS | 17408x5120 | 83.6 | 427.3 | 469.8 | 864.3 |
| Q4_K | 5120x5120 | 88.5 | 276.1 | 423.3 | 1027.4 |
| Q4_K | 5120x17408 | 87.2 | 433.3 | 517.3 | 1454.1 |
| Q4_K | 17408x5120 | 88.7 | 296.2 | 474.5 | 1353.8 |
| Q5_K | 5120x5120 | 105.6 | 323.3 | 477.5 | 975.0 |
| Q5_K | 5120x17408 | 107.8 | 504.1 | 574.0 | 1303.2 |
| Q5_K | 17408x5120 | 105.6 | 351.7 | 529.1 | 1178.5 |
| Q6_K | 5120x5120 | 117.3 | 403.9 | 578.5 | 1157.6 |
| Q6_K | 5120x17408 | 123.0 | 597.1 | 678.1 | 1537.7 |
| Q6_K | 17408x5120 | 67.2 | 418.4 | 639.1 | 1417.0 |
| Q8_0 | 5120x5120 | 25.2 | 63.1 | 44.7 | 224.4 |
| Q8_0 | 5120x17408 | 28.0 | 87.4 | 34.7 | 104.7 |
| Q8_0 | 17408x5120 | 20.8 | 49.0 | 26.6 | 83.4 |

Values are weight GB/s. The batch-1 rows show the same activation fix on the path
that decode and serial prefill use; the batch-8 rows are the ones the chunked lane
runs. Both columns include the `cvt.f32.f16` change, whose largest single effect is
in the 32-element block families (Q8_0 batch 1, 5120x5120, 5.0x); the K-quant gains
in both columns come from the activation remapping.

### Prefill, decode, and serving effect

`qwen_decode_bench` and `qwen_serving_bench`, pinned artifact, 257-token fixture, one
release build. Before values are the head `b5475b0` measurements recorded above.

| measurement | before | after | speedup |
| --- | --- | --- | --- |
| chunk-8 prefill (5 runs) | 6.553-6.567 s | 2.576-2.588 s | 2.54x |
| serial prefill (3 runs) | 11.587 s | 7.417-7.427 s | 1.56x |
| decode 20 tokens (same runs) | 1.054-1.133 s | 0.667-0.668 s | 1.60x |
| `--gemv=int-dot` chunk-8 prefill | 5.346 s | 4.478 s | 1.19x |

The integer-dot variant is no longer the faster family: the float warp path is now
1.7x faster than it on the same prefill, so the earlier 1.23x advantage in its favor
is inverted and nothing needs the quantize-then-dot round trip on this workload. Its
own 1.19x improvement is the float fallback path it uses for `Q3_K`/`IQ4_NL`/`IQ3_S`
plus the serial tail and sampling token, not its integer kernels, which do not call
`decode_f16`.

Through the serving scheduler and runtime at a 257-token prompt and 32 output tokens:

| concurrency | mode | prefill | TTFT | elapsed | ITL |
| --- | --- | --- | --- | --- | --- |
| 1 | serial | 7.430 s | 7.430 s | 8.470 s | 33.54 ms |
| 1 | chunk 8 | 2.581 s | 2.588 s | 3.627 s | 33.52 ms |
| 4 | serial | 29.653 s | 29.654 s | 31.715 s | 66.49 ms |
| 4 | chunk 8 | 10.301 s | 10.302 s | 12.363 s | 66.47 ms |

Chunking is now worth 2.87x of TTFT at concurrency 1 and 2.88x at concurrency 4,
against 1.75x and 1.76x before this change, and inter-token latency improves rather
than merely holding: 49.8 ms to 33.5 ms at concurrency 1 and 141.7 ms to 66.5 ms at
concurrency 4. The printed token streams at concurrency 2 are identical between serial
and chunked prefill (`diff` of the `tokens[...]` lines is empty), which is the
serving-seam check that this path still computes what it computed before.

### Where prefill time goes now

`nsys` over the same chunk-8 prefill. GPU kernel time is 2.56 s of a 2.605 s wall, so
the workload is still GPU-bound. Shares are of kernel time.

| kernel | before | after | speedup |
| --- | --- | --- | --- |
| `attn_score_gqa` | 682.5 ms | 683.2 ms | 1.00x |
| `iq4_xs_gemv_warp_batch` | 1794.5 ms | 433.1 ms | 4.14x |
| `q5_k_gemv_warp_batch` | 1476.7 ms | 410.6 ms | 3.60x |
| `q4_k_gemv_warp_batch` | 1287.4 ms | 300.2 ms | 4.29x |
| `gdn_state_update` | 276.2 ms | 277.8 ms | 1.00x |
| `q8_0_gemv_warp_batch` | 291.1 ms | 91.5 ms | 3.18x |
| `q6_k_gemv_warp_batch` | 132.1 ms | 38.9 ms | 3.40x |
| `q3_k_gemv_warp_batch` | 127.4 ms | 30.1 ms | 4.23x |
| `iq3_s_gemv_warp_batch` | 123.4 ms | 23.6 ms | 5.23x |
| `iq4_nl_gemv_warp_batch` | 100.3 ms | 40.3 ms | 2.49x |

The eight batched GEMV families fall from 5.33 s to 1.37 s together (3.9x). Multi-token
attention is now the largest single item at 26.7%, then the three large GEMV families
at 44.7%, then the recurrent scan at 10.9%. That ordering is the new short list:
`attn_score_gqa` is still the decode-shaped kernel invoked per token, and the remaining
GEMV time is activation traffic that more rows per warp would amortize. *The attention
item is taken up in the next section, which leaves the GEMV families and the recurrent
scan as the open ones.*

### Numerics

Serial and chunked prefill emitted identical 20-step log-probability tables at this
head (`diff` of the two runs is empty), so the bit-identical property recorded in the
serving integration result survived the kernel rewrite. Both tables shifted by at most
2e-4 nats against the tables recorded at `0496f79` - for example step 14 moves from
0.2044 to 0.2040 nats and step 18 from 0.0088 to 0.0087 - with the same chosen tokens
and the same top-5 ranking at every step. The reference comparison above is unaffected:
ribn still sits 0.08-0.26 nats from llama.cpp and still flips the same near-tie of
0.2242 nats at step 18.

### Decision

The fix is a kernel-internal change: the scheduler contract, state ownership,
cancellation semantics, backend lane sizing, and the output path are untouched, and
the logits are unchanged in every way the gates can see. Chunked prefill stays the
default prefill strategy for this path. Next in this area are true multi-token
attention (now the largest single item), a chunked GDN scan, and the long-prompt
fidelity item and serving prompt-length sweep that remain open above. *Multi-token
attention is resolved in the next section; the GDN scan, the long-prompt item, and the
prompt-length sweep remain open.*

## Multi-row prefill attention, 2026-09-13 (head `b0d2c4e`)

The batched-GEMV section above left multi-token attention as the largest single item
in the chunked prefill profile at 26.7%, and it was larger than it should be for the
same reason the GEMV kernels were: the work was not parallel. The chunked lane runs
eight consecutive positions of one sequence into one shared KV cache, so its rows
differ only in how much of the prefix they read - but it invoked the decode-shaped
attention kernel once per row, which re-read that prefix eight times per layer and put
**eight warps** (one per q head) on the whole GPU. A 257-token prefill issued 4,128
launches averaging 165 us each.

### The change

`attn_score_gqa` takes a row count. One warp now handles one (row, q head) pair and
row `r` attends `tokens - rows + 1 + r` keys of the shared cache, where `tokens` is
the last row's token count; the grid is `rows * q_heads` warps instead of `q_heads`.
Per-row base offsets are the only arithmetic change: every row runs exactly the loop a
single-row launch runs, so chunked prefill stays bit-identical to serial prefill and
the decode paths, which pass a row count of 1, are untouched. Batch decode still
issues one launch per member, because distinct requests have distinct caches.

The chunk lane now appends every row's K/V before attending. That is safe because row
`r` only reads keys at or before its own position, so the per-member append/attend
interleave it replaces was never load-bearing.

### Effect

`nsys` over the same chunk-8 257-token prefill as the batched-GEMV section, one
release build. Raw output for both kernel changes is in the session evidence directory
`benchmarks/results/legacy-desktop/ribn-prefill-kernels-2026-09-13/`:

| | before | after |
| --- | --- | --- |
| `attn_score_gqa` | 683.2 ms, 4,128 launches | 109.5 ms, 544 launches |
| chunk-8 prefill | 2.576-2.588 s | 2.007-2.015 s |
| GPU kernel time | 2.56 s | 1.98 s |

Chunked prefill is now 3.26x the serial baseline this track started from (6.55 s), and
chunking is worth more than it was: serial prefill (7.427 s) and decode (0.667 s for 20
tokens) are unchanged, because both run the single-row path this change does not touch.
Through the serving scheduler at a 257-token prompt and 32 output tokens:

| concurrency | mode | prefill | TTFT | elapsed | ITL |
| --- | --- | --- | --- | --- | --- |
| 1 | serial | 7.427 s | 7.427 s | 8.466 s | 33.52 ms |
| 1 | chunk 8 | 1.998 s | 2.004 s | 3.042 s | 33.50 ms |
| 4 | serial | 29.688 s | 29.689 s | 31.753 s | 66.57 ms |
| 4 | chunk 8 | 7.991 s | 8.015 s | 10.078 s | 66.56 ms |

Chunking is now worth 3.71x of TTFT at concurrency 1 and 3.70x at concurrency 4,
against 2.87x and 2.88x before this change. Against the head that opened this track
(`b5475b0`, chunk-8 TTFT 6.60 s at concurrency 1 and 26.37 s at concurrency 4), the
two kernel changes together are 3.30x at both concurrencies. Inter-token latency is
unchanged at 33.5 ms and 66.6 ms, and the concurrency-2 printed token streams are
identical between serial and chunked prefill.

### Numerics

The serial path's arithmetic is unchanged, and the 20-step log-probability table it
emits at this head is byte-identical to the table recorded at `f68e345`. Chunked and
serial tables are again identical to each other (`diff` of the two runs is empty), so
the multi-row launch preserves the property rather than approximating it.

### Where prefill time goes now

Shares of the 1.98 s kernel time:

| kernel | time | share |
| --- | --- | --- |
| `iq4_xs_gemv_warp_batch` | 433.8 ms | 21.9% |
| `q5_k_gemv_warp_batch` | 410.4 ms | 20.7% |
| `q4_k_gemv_warp_batch` | 301.0 ms | 15.2% |
| `gdn_state_update` | 278.0 ms | 14.0% |
| `attn_score_gqa` | 109.5 ms | 5.5% |
| `q8_0_gemv_warp_batch` | 91.6 ms | 4.6% |
| norms, gates, remaining GEMV families | 345.5 ms | 17.5% |

The eight batched GEMV families are 69% of what is left, and their remaining cost is
activation traffic rather than weight traffic: the next lever there is more weight
rows per warp so each `float4` activation load feeds more than one output row. The
recurrent scan (`gdn_state_update`, 14%) is the other qualified target. Attention is
no longer a first-order item at 5.5% and 201 us per launch, and the launch is now
latency-bound at 256 warps rather than bandwidth-bound. *The row-blocking lever is
taken up in the next section, which measures it at 1.10x of chunked prefill and records
why four rows per warp and a shared-memory codebook both measure worse.*

### Decision

Kernel-internal, like the batched-GEMV change: no scheduler, ownership, cancellation,
or output-path behavior changed, and the gates see identical logits. Chunked prefill
remains the default strategy for this path.

## Batched GEMV row blocking, 2026-09-13 (head `f372a60`)

The multi-row attention section left the eight batched GEMV families at 69% of chunked
prefill kernel time. Their remaining traffic after the activation-access fix is the
activation side: every output row streams all eight members' activations, so a
5120x17408 chunk-8 launch requests roughly 2.8 GB of L1-resident activation reads
against 47 MB of encoded weights, and none of it is deduplicated because each row
reads the same members independently. Holding two weight rows in the same warp lets
one member's `float4` loads feed both.

### The change

`MAX_BATCH_ROWS = 2` is internal to the batched kernels. A warp resolves two weight
rows (`row_base = warp * 2`), decodes both rows' weights per block, and applies each
member's two `float4` activation loads to both; the grid shrinks to
`ceil(output_size / 2)` warps and the entry points the lanes call are unchanged. Each
row's accumulation is the same expression it was, so a batched member row stays
bit-identical to the batch-1 warp row.

That identity is now asserted rather than observed: the per-family parity test compares
`to_bits()` instead of allowing 1e-3. The chunked prefill lane is qualified against the
serial path, and a batched kernel that merely approximated the batch-1 row would spend
the model gates' 5e-3 tolerance silently, which is exactly what happened when the
activation remapping first changed only the batched kernels.

The API is also unchanged, and so is the numerical contract: serial prefill, decode,
and the serial 20-step log-probability table are byte-identical to the previous head,
and chunked and serial tables remain identical to each other.

### Effect

| | before | after | |
| --- | --- | --- | --- |
| chunk-8 prefill | 2.007-2.015 s | 1.817-1.828 s | 1.10x |
| serving TTFT, concurrency 1 | 2.004 s | 1.828 s | 1.10x |
| serving TTFT, concurrency 4 | 8.015 s | 7.264 s | 1.10x |
| chunking against serial, concurrency 1 | 3.71x | 4.06x | |
| serial prefill / decode / ITL | 7.427 s / 0.667 s / 33.5, 66.6 ms | unchanged | |

Per family in the chunk-8 profile:

| kernel | before | after | |
| --- | --- | --- | --- |
| `iq4_xs_gemv_warp_batch` | 433.8 ms | 365.6 ms | 1.19x |
| `q5_k_gemv_warp_batch` | 410.4 ms | 330.3 ms | 1.24x |
| `q4_k_gemv_warp_batch` | 301.0 ms | 256.2 ms | 1.17x |
| `iq4_nl_gemv_warp_batch` | 40.4 ms | 31.3 ms | 1.29x |
| `q6_k_gemv_warp_batch` | 39.3 ms | 37.7 ms | 1.04x |
| `q3_k_gemv_warp_batch` | 30.2 ms | 28.6 ms | 1.06x |
| `q8_0_gemv_warp_batch` | 91.6 ms | 114.4 ms | 0.80x |
| `attn_score_gqa`, `gdn_state_update` | 109.5 / 278.0 ms | 109.6 / 278.6 ms | unchanged |

### What the negative results say

Three measurements constrain what is left in these kernels, and two of them are
negative. Recording them matters more than the 10% above.

- **Four rows per warp is worse, not better.** Prefill measures 2.46 s at
  `MAX_BATCH_ROWS = 4` against 1.82 s at 2 and 2.01 s at 1. Driver-JIT register counts
  (printable with `RIBN_LOG_KERNEL_ATTRS=1`, which is the only per-kernel resource view
  this host allows because `ncu` counters need root) show 56-64 registers with no local
  memory at two rows, so R=4 fits in registers; what it does not fit is occupancy, and
  the kernel is latency-bound.
- **A shared-memory codebook is worse than the local one.** `IQ4_XS`/`IQ4_NL` index
  their 16-entry codebook dynamically, which puts it in local memory (16 bytes, the one
  non-zero local count in the set). Eight bank-spread replicas in shared memory,
  mirroring the integer-dot kernels, measured 1.86 s of prefill against 1.82 s and
  `iq4_xs` 407.8 ms against 365.6 ms, so the local table stays.
- **No single resource is saturated.** At two rows, `iq4_xs` issues about 30% of the
  warp-instruction rate at the card's boost clock and 18% of the FP32 FMA rate, with
  roughly half the activation traffic it started from. (The issue share is quoted
  against 128 SMs at 2.5 GHz; it moves by a few points with the clock and does not
  change the reading.) The per-family gains are therefore below what
  halving activation requests would give if L1 bandwidth were binding, and the honest
  reading is that the remaining time is latency and per-element work rather than a
  saturated pipe. Going further needs the occupancy and stall counters this host
  refuses, or cheaper per-element arithmetic (`dp4a`-style integer dots) rather than
  more amortization.

`q8_0` is the one family that regresses. Its per-element work is the smallest in the
set - one byte per element, so its decode is amortized over eight times fewer elements
than the K-quants - and it is warp-count-bound; halving its warps costs more than the
shared activation load saves. A per-family row count is the fix if that family grows in
importance, and it needs the compile-time constant to become a per-family define, so it
is deliberately not in this change.

### Decision

Kernel-internal again: no scheduler, ownership, cancellation, or output-path change,
and the logits are unchanged in every way the gates can see. The 10% is worth keeping
because it is reproducible across five prefill runs and two serving concurrencies, and
because the bit-equality assertion it added protects the chunked-versus-serial property
for every future kernel change. The evidence for this section is in
`benchmarks/results/legacy-desktop/ribn-prefill-kernels-2026-09-13/` alongside the earlier two.

## Chunk-parallel recurrent scan, 2026-09-13 (head `d1fb55d`)

The row-blocking section left `gdn_state_update` at 16% of chunked prefill kernel
time: 278.6 ms in 12,384 launches of 22.5 us, each launch 48 blocks of 128 threads
with two 128-iteration dependent sweeps per thread. That launch count is forced by
the semantics, not by the kernel: a prefill chunk's eight tokens are **one sequence**,
so token `i`'s update consumes the matrix token `i-1` produced, and the lane has to
serialize eight launches per layer-chunk. Arithmetic is not the cost (the family runs
at about 23 GFLOP/s effective); the serial chain and the 48-block launches are.

`crates/nvidia/tests/gdn_chunk_reference.rs` has validated the alternative since
before this track started, explicitly "before a CUDA chunk kernel exists": the
unit-lower-triangular chunk transform. This section is that kernel.

### The change

One launch per (layer, chunk), one warp per (v head, 32 value columns) — 48 x 4 = 192
blocks of 32 threads. Per block: build the intra-chunk coefficients, solve
`A * update = beta * (V - D_i * K^T S)` by forward substitution, fold the old state
once, write the chunk's outputs, then decay and carry the state in one fused sweep.
Three details are load-bearing:

- **Decay is already exponentiated.** `gdn_scalar_gate` writes the per-token factor the
  per-token kernel multiplies the state by, so every interval factor is a *product* of
  those factors — never a ratio of cumulative sums, which would need a logarithm and
  can underflow. A design review of the first draft caught this before any code ran.
- **`decayed_keys` is unnecessary.** Both right-hand sides share the same triangular
  system, so solving the combined right-hand side is the reference's two solved
  systems subtracted.
- **The scan is a different summation order** from the per-token recurrence, so it
  cannot be bit-identical to it. That is why it is opt-in: `set_gdn_chunk_scan`,
  `--gdn-chunk-scan` on the decode bench, and `RIBN_GDN_CHUNK_SCAN=1` on the
  three-chunk gate. Nothing selects it by default.

### Effect when selected

| | before | after | |
| --- | --- | --- | --- |
| chunk-8 prefill | 1.819-1.826 s | 1.622-1.625 s | 1.12x |
| `gdn_state_update` / `gdn_chunk_scan` | 278.6 ms, 12,384 launches | 75.2 ms, 1,536 launches | 3.7x |
| per-launch | 22.5 us | 49.0 us | |

The kernel is still latency-bound: 192 blocks of one warp is 1.5 warps per SM, and the
49 us per launch is dominated by the two 128-iteration state sweeps with too few warps
to overlap them. The design review's four-warp key-partition split (lanes on value
columns, warps on key partitions, partial projections reduced through shared memory,
carry writes distributed the same way) is the next lever; larger or smaller value tiles
would idle lanes or shrink the grid.

### Correctness

| gate | scope | result |
| --- | --- | --- |
| `gdn_chunk_scan_matches_the_per_token_recurrence` | pinned geometry, chunk 1/5/8 | worst relative 7e-7 output, 3e-7 state; asserted at 1e-5 |
| `gdn_chunk_scan_matches_a_double_precision_recurrence` | small geometry, two carried chunk launches | 7e-8 output, 8.4e-8 state against an f64 host recurrence |
| `gdn_chunk_scan_matches_the_per_token_recurrence_on_gate_extremes` | pinned geometry, aligned keys, `beta` of exactly 0 and 1, decay of exactly 0 and 1 | 5.5e-7 output, 3.8e-7 state, all finite |
| serial prefill's 20-step log-probability table | 257-token prompt, scan selected | at most 8e-4 nats in the top-1/2 gap, 1.7e-3 nats in shared log-probs, all 20 chosen tokens identical |
| `same_sequence_multi_chunk_prefill_matches_batch1_full_model` | 24 tokens, 64 layers, scan selected | **fails: 1.10e-2 against its 5.0e-3 tolerance** (chunk 1, row 6) |

The gate-extremes fixture exists because a design review of the first draft listed the
failure modes that still produce *plausible* output: `beta` multiplying in the wrong
place, the intra diagonal carrying a decay it should not, and interval factors computed
as ratios of cumulative sums rather than products of the gate. Aligned keys make the
lower triangle dense, `beta = 0` must leave the state decayed but unchanged, and a zero
gate must zero every interval spanning it - which a ratio-based implementation turns
into a NaN, and which the finite-output assertion catches.

**The reference comparison is narrow evidence, not an adoption gate.** The recorded
20-step comparison against llama.cpp gave mean absolute top-1/top-2 gap errors of
0.1348 nats for serial and 0.1349 for the scan, with maxima of 0.5937 and 0.5934.
Both selected the reference token at 19 of 20 positions. However, the first different
chosen token is at step 18: step 19 compares different histories and must not count
as same-input numerical evidence, even though its selected token agrees again.
Recomputing over same-history steps 0–18 gives mean gap errors of approximately
0.11221 and 0.11224 nats. Source logs are `29-margins-serial-rows2.log`,
`41-margins-chunk8-gdn-scan.log`, and `46-llama-reference-margins.log` under
`benchmarks/results/legacy-desktop/ribn-prefill-kernels-2026-09-13/`; the reference was originally recorded
under `benchmarks/results/legacy-desktop/ribn-prefill-serving-gate-2026-09-12/11-margins-reference.log`.

These similar aggregates on one prompt do not establish distributional or
long-context equivalence. An existing discrepancy against llama.cpp is not an error
budget for a new optimization. Future comparisons should teacher-force a common
continuation or stop numerical aggregation at the first history divergence.

The full-model failure remains unexplained. Summation-order drift through 64 layers
is a plausible cause, not proof that there is no defect. The kernel tests' relative
metric is maximum absolute error divided by maximum absolute reference magnitude,
not a per-element relative guarantee. Their passing fixtures do not qualify the
later chunks or continuation skipped when the full-model test fails early.

Keep the scan opt-in. Before adoption, capture real inputs and carried state around
the first failure, replay both algorithms against a higher-precision recurrence,
and check finite outputs and persisted recurrent/convolution/KV components across
chunk boundaries and continued decoding. Set numerical acceptance criteria from
that analysis and broader fixtures, not merely above the observed failing maximum.
Keep exact arithmetic-preserving checks separate from qualification of reordered
algorithms. This corrects the earlier unsupported claim that the failure was known
to be harmless.

### Decision

Landed unwired and opt-in, with its device gates green and its adoption blocker recorded
rather than argued away. The default path is untouched: serial prefill, decode, the
default chunked lane, and every other gate behave exactly as at `765f565`.

## Serving prompt-length sweep, 2026-09-13 (head `ed367d9`)

Every serving number recorded above used the same five tokens cycled to the requested
length, which is a prefill-cost fixture rather than prompt content, and the missing
work list has carried "a serving-relevant prompt-length sweep with a realistic prompt
distribution" since the integration result. `qwen_serving_bench` now takes
`--prompt-fixture=<path>`, which uses a reference fixture's real prompt tokens at the
requested length (no cycling, and a length beyond the fixture is an error), and prints
which source it used. This sweep is the fixture prompt's real content at three lengths,
32 output tokens, one unchanged release build:

| prompt tokens | concurrency | mode | TTFT | elapsed | ITL |
| --- | --- | --- | --- | --- | --- |
| 64 | 1 | serial | 1.708 s | 2.606 s | 28.95 ms |
| 64 | 1 | chunk 8 | 0.603 s | 1.500 s | 28.94 ms |
| 64 | 4 | serial | 6.814 s | 8.261 s | 46.67 ms |
| 64 | 4 | chunk 8 | 2.377 s | 3.825 s | 46.70 ms |
| 128 | 1 | serial | 3.509 s | 4.453 s | 30.47 ms |
| 128 | 1 | chunk 8 | 1.054 s | 2.000 s | 30.51 ms |
| 128 | 4 | serial | 14.032 s | 15.670 s | 52.83 ms |
| 128 | 4 | chunk 8 | 4.188 s | 5.826 s | 52.84 ms |
| 257 | 1 | serial | 7.426 s | 8.466 s | 33.55 ms |
| 257 | 1 | chunk 8 | 1.821 s | 2.861 s | 33.53 ms |
| 257 | 4 | serial | 29.723 s | 31.742 s | 65.11 ms |
| 257 | 4 | chunk 8 | 7.264 s | 9.280 s | 65.04 ms |

Within this sweep, the two tested prompt contents give similar timings: at 257 tokens the real
prompt gives 1.821 s and 7.264 s against the repeated-cycle prompt's 1.828 s and
7.264 s. This does not establish content independence across workloads. The chunking
win **grows over the tested prompt lengths** — 2.83x
at 64 tokens, 3.33x at 128, 4.08x at 257 at concurrency 1, and 2.87x/3.35x/4.09x at
concurrency 4. These end-to-end timings do not isolate the cause of the changing ratio. The chunked
cost per prompt token falls from 9.4 ms at 64 tokens to 8.2 at 128 and 7.1 at 257, while
serial prefill sits at 26.7-28.9 ms per token across the same range. Inter-token
latency is unchanged by the mode and grows with concurrency exactly as before, so the
lane remains a prefill-only change.

Serial and chunked prefill also print identical token streams at both 128 and 257 prompt
tokens, which is the same parity check the 257-token run has carried since the
integration result.

## Compact MMQ full-model pilot, 2026-12-01

The [real-operand RTX 4090 screen](qwen-prefill-matmul/README.md#real-operand-rtx-4090-screen-2026-12-01)
found a 7.6–17.9× component gain at W64/W128, with measurable output drift.
This pilot tests what the substitution changes after a full Qwen forward pass.
It uses an RTX 4090 (driver `620.70.10`, CUDA `13.3.73`), the pinned Qwen
3.8 27B GGUF (`322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`),
Ribn `847a40b`, and stock GGML `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`.
A disposable release build sends selected projection operands through host
memory to GGML CUDA and returns their outputs to the Ribn stream. The bridge
isolates numerical changes; its elapsed time does **not** measure a native
prefill lane. Convolution, ordered recurrence, attention and decode are not
replaced.

### Common-history fixture

Both sides start with the same 64 W8 prompt tokens. The next 128 tokens run as
sixteen W8 chunks on the reference and as two W64 chunks or one W128 chunk
on the candidate. The remaining 65 prompt tokens use the reference path on
both sides. After the 257-token prompt, the test compares 18 complete output
logit rows while feeding known tokens from the independently agreed code-fill
continuation. This is teacher-forced, not a 4K or free-running gate.

The wide Warp controls are bit-exact at both widths across 655,360 residual
values, four full-vocabulary window rows, 37,748,736 recurrent values,
1,474,560 convolution-history values, 10,485,760 KV values including the
untouched tail, and 4,469,760 continuation logits. Replacing projections
changes every checked state family, but every arm still picks the reference
winner at the four sampled window rows and all 18 continuation rows. The
relative errors below agree at W64 and W128 for this one fixture.

| Projection substitution | Calls per wide chunk | Residual rel. L2 | Window logits rel. L2 | Continuation logits rel. L2 |
| --- | ---: | ---: | ---: | ---: |
| IQ4_XS | 117 | 4.764% | 0.378% | 0.548% |
| Q4_K | 103 | 7.848% | 0.913% | 1.068% |
| Q5_K | 131 | 13.163% | 1.353% | 1.139% |
| Q8_0 | 104 | 1.158% | 0.139% | 0.172% |
| All four | 455 | 8.577% | 2.220% | 1.346% |

The first run of the diagnostic bridge printed a passing Rust test but
aborted during C++ static teardown after the CUDA runtime had shut down.
It does not count as a passing process. Explicitly freeing the GGML backend
before destroying the owning CUDA context fixed teardown; both controls and
all ten substitution processes exited successfully on the rerun.

### Free-running held-out answers

A separate direct-CUDA replay uses the frozen 32-question [held-out endpoint
trace](runtime-contract.md#qwen-held-out-answer-quality-at-c1-and-c4-2026-11-30)
(`0f6f7be5a34f7750cfbc4999025b6b2c2bd28e4eb7a1925884f46cb5cf37d55f`).
Prompts span 121–569 tokens, with fresh state per question and greedy decode
up to 64 tokens. The control uses W8; substitution arms use W64 where a
complete chunk fits, W8/serial for the remainder, and the same serial final
prompt step and decode. The replay checks every case's text, finish reason
and input/output counts against both previously matched HTTP engines. It
never feeds the reference answer into decode.

| Replay | Compact projection calls | Exact signatures | SQuAD EM | Mean token F1 |
| --- | ---: | ---: | ---: | ---: |
| W8 control | 0 | 32/32 | 21/32 | 85.25% |
| W64, IQ4_XS only | 10,296 | 32/32 | 21/32 | 85.25% |
| W64, all four encodings | 40,040 | 32/32 | 21/32 | 85.25% |

Each run used 6,648 prompt and 374 completion tokens, with the same two
length finishes. Both substitution arms exercised 88 wide chunks across
all 32 requests; no unexpected variant fell back. This shows answer parity
on this trace, not bitwise state parity, W128 QA parity, or a serving gain.

The [on-stream follow-up](#on-stream-w64-full-model-timing-2026-12-01)
measures the four-encoding arm without host copies at the projection
boundary. Raw logs, analyses, bridge source and patches for this numerical
pilot are retained in
`benchmarks/results/qualification/qwen-prefill-pilot/20261201T050649Z/`.

## On-stream W64 full-model timing, 2026-12-01

A disposable release build at `b6cfebf` passes the resident encoded weights,
activations, output and scratch to the compact kernels on the caller's CUDA
stream. It uses pinned GGML `6050b467c` activation packing and four CUDA MMQ
specializations, not a GGML executor, allocator, or second stream. The scratch
bound is 5,456,896 bytes per W64 lane for quantized activations and stream-K
fixup, in addition to that lane's normal model scratch. It is not a physical
memory peak. The adapter admits only the tested Ada/128-SM shape envelope;
production build, GPU selection and defaults are unchanged.

On the 257-token fixture, W64 Warp again matches W8 bitwise. The on-stream
W64 compact arm reproduces the archived host-copy bridge's changed-element
counts, relative errors, winners and margins, including persistent state and
18 teacher-forced output rows. The comparison checks these reported statistics,
not full bitwise equality between compact implementations.

For timing, the same release binary replays the 32 frozen QA prompts on the RTX
4090 in six fresh processes, with the arm order reversed for the second set.
The interval starts after tokenization and state initialization and ends at
the completed first sampled token. The final prompt token and all ongoing
free-running decode use the same serial path. W64 arms use identical chunk
and W8-tail policies, attention and ordered recurrence. This is direct CUDA
execution, not an HTTP TTFT or serving drain result.

| Arm | First-token median, forward / reverse | First-token p95, forward / reverse | Sum of first-token intervals | Exact signatures |
| --- | ---: | ---: | ---: | ---: |
| W8 Warp | 1,430 / 1,437 ms | 2,764 / 2,779 ms | 49.98 / 50.20 s | 32/32 in each run |
| W64 Warp | 1,093 / 1,092 ms | 2,079 / 2,079 ms | 38.75 / 38.70 s | 32/32 in each run |
| W64 compact | 512 / 512 ms | 884 / 885 ms | 17.93 / 17.96 s | 32/32 in each run |

The compact arm reaches the first token in **36% of W8's median time**
(2.80× speedup) and **47% of W64 Warp's** (2.13×). It is faster than W8 on
all 32 prompts in both orders (paired ratios 1.50–4.06×). All six runs match
text, finish reasons and token counts against the frozen HTTP signatures:
6,648 input and 374 output tokens per run, including the same two length
finishes. Neither the component ratios nor these direct timings measure how
much of the original roughly 10× c4 serving gap is closed.

A separate Nsight Systems run traces 455 compact quantize, matmul and fixup
launches each per W64 chunk, all on the caller's stream. Between the first
compact quantization and last fixup of each chunk, it sees no host/device
copies. The trace does see 6,144 device-to-device copies (48 MiB) per chunk:
two Q/K slice copies per row in each of 48 recurrent layers. In these
79–81 ms slices, the compact kernels total about 24.2 ms and the four
remaining Warp encodings (`IQ4_NL`, `Q3_K`, `Q6_K`, `IQ3_S`) total 22.9 ms.
Those are summed activity times, not profiler counters or a predicted
end-to-end gain. Measure serving first; the fallback projections and
row-at-a-time Q/K staging are concrete targets if the next trace still
shows them on the critical path.

Raw logs, analyses, adapter, and patch are retained in
`benchmarks/results/qualification/qwen-stream-mmq/20261201T053822Z/`.
The Nsight report is retained on the device host; its SQL export is regenerable.

## Compact W64 through the HTTP owner, 2026-12-01

The on-stream adapter now runs through `ribn serve` in a detached build at
`410497c`. It uses the existing state, preparation, submission and retirement
owners. The W64 lane and its W8 remainder prepare attention scratch through
4096 positions before readiness, in addition to the fixed MMQ scratch. W64
keeps serial sampling of the last prompt position and leaves the decode width
cap and 128-token aggregate offer cap unchanged. Nothing here changes the
shipping binary or the meaning of its W16 flag.

Compare stock W8 (16-token scheduler offers, sampled-final enabled), W8 with
64-token offers and serial final sampling, and compact W64 with that same
64-token/serial-final policy. The second arm holds scheduler and final-row
policy fixed against W64. Pinned llama.cpp `6050b467c` is the external baseline.
All arms use the same RTX 4090, GGUF, 4096 positions per active slot, 32 frozen
prompts, greedy completions, 64 output-token cap, and one loopback client.
Both arm orders use fresh servers. c1 and c4 are bounded, zero-offset client
backlogs, not open-loop planned arrivals or a sustained overload test.

The audit reconstructs text, finish and usage from timestamped raw SSE.
Drain spans the first dispatch through the last `[DONE]`; first/last content
and inter-content gaps use nonempty text frames. Joint diagnostic goodput
counts responses within 1 s to first content and 3 s to last content from their
own client start. These are comparison limits, not a product SLO.

| c1 arm | Drain (two orders) | Median first content | p95 inter-content gap | Joint passes |
| --- | ---: | ---: | ---: | ---: |
| Stock W8 | 60.37–60.38 s | 1,324–1,326 ms | 36.5–36.6 ms | 3/32 in both runs |
| W8, same offer policy as W64 | 61.19–61.21 s | 1,425 ms | 36.5–36.7 ms | 1/32 in both runs |
| Compact W64 | 29.22–29.42 s | 509–510 ms | 36.6 ms | 30/32 in both runs |
| llama.cpp | 9.40–9.43 s | 68 ms | 22.5–23.0 ms | 32/32 in both runs |

All eight c1 runs match all 32 frozen signatures. Both W64 runs execute
88 compact chunks (5,632 of 6,648 prompt tokens). The longer scheduler offer
alone does not account for the speedup. W64 cuts W8 drain by about half,
but the incumbent still drains the same c1 work about 3.1× as fast.

| c4 arm | Drain (two orders) | Median first content | p95 inter-content gap | Joint passes |
| --- | ---: | ---: | ---: | ---: |
| Stock W8 | 59.37 s | 4,284–4,299 ms | 372 ms | 0/32 in both runs |
| W8, same offer policy as W64 | 60.07–60.49 s | 3,563–3,634 ms | 1,046–1,048 ms | 0/32 in both runs |
| Compact W64 | 34.43–34.63 s | 2,058–2,074 ms | 685–686 ms | 2/32 in both runs |
| llama.cpp | 5.19–5.47 s | 182–184 ms | 123–124 ms | 32/32, 30/32 |

All eight c4 runs also match every frozen signature. Under the 128-token
batch budget, 4,544 of 6,648 prompt tokens use W64 in both runs (71 chunks).
The rest use W8 or scalar; a 64-token policy cap does not guarantee that the
executor receives a full W64 chunk. W64 improves c4 drain about 1.7× and
roughly halves median first content, but increases p95 inter-content time
by 84% over stock W8. W8 with longer offers has worse tails still. W64 joint
goodput is about 0.058 requests/s versus 5.48–6.16 for llama.cpp. The incumbent
still drains 6.3–6.7× as fast at c4.

### Near-4K peer progress and disconnect

Start a verified 64-token decode stream, then offer two 3,968-token ID
prompts at a c4 server. One prompt repeats the pinned code fixture and the
other reverses that ID list. Close the reversed-prompt socket after three
HTTP bodies are active; finish the kept prompt and retry a known QA prompt.
This is a structural reach and lifecycle probe, not a quality corpus.

| Arm | Live peer gap p95 / max | Cancelled prompt tokens enqueued | Sampled process memory, ready / max |
| --- | ---: | ---: | ---: |
| Stock W8 | 191 / 248 ms | 16 | 15,782 / 16,774 MiB |
| W8, same offer policy as W64 | 1,229 / 2,147 ms | 63 | 15,782 / 16,774 MiB |
| Compact W64 | 214 / 680 ms | 64 | 15,846 / 16,992 MiB |

The peer and recovery signatures match exactly in every arm. Each server
accounts for four completions and one abandonment, with zero active requests,
failures or rejections after drain and a clean process exit. Extra enqueued
prefill tokens beyond completed usage independently confirm that the cancelled
request reached device submission. They do not establish free timing at the
socket close. GPU memory is sampled every 100 ms, not an allocator peak; the
last in-process reading still includes reserved GPU memory.

The kept long prompt is **not equal work for timing**: both W8 arms emit
eight tokens and finish by length; compact W64 changes the text and stops
after two tokens. This blocks a long-context quality claim even though the
short HTTP trace matched and the cancellation probe passed.

A separate c1 replay holds the W64 lane, chunk policy, prepared reach and
serial final step fixed and disables just compact projections for a Warp
control. **Both** arithmetic modes match the eight-token W8 signature in
both arm orders. Each runs 61 full W64 chunks before the final W8/scalar
tail. The long-prompt difference does not reproduce on length alone.

A second mixed probe also matches the W8 signature in both W64 arms. It does
not reproduce the first probe's offered work exactly: compact W64 now enqueues
63 instead of 64 cancelled prompt tokens and takes 71 instead of 72 compact
chunks across the requests. Its live peer still makes progress, but the largest
inter-content gap grows to 2.15 s. The initial signature difference remains a
failed parity observation. The current evidence does not distinguish changes
in which prompt positions use compact math from other effects of mixed
execution. Capture and replay the per-sequence physical chunk ranges before
assigning a cause. A configured reach of 4097 is refused before device use.

Keep compact W64 out of the default path. Compare a decode-protecting offer
policy on the same matched c4 workload, and qualify compact arithmetic on
fixed long histories and independent long-context tasks. Raw SSE, dispatch
counts, device samples, scripts and detached patches are retained under
`benchmarks/results/qualification/qwen-w64-http/20261201T061417Z/`.

### Exact-range replay and decode protection

The host scheduler contract test reproduces one source of range drift: under
128 aggregate tokens, one decode plus two long prefills receives offers of
1, 64 and 63 tokens. The clipped sequence's next offer starts at position
63 rather than 64; if it gets a full W64 chunk, the compact positions shift.
With the existing separate-prefill policy, decode-only offers
run first; once aged, the prefill gets a separate 16-token offer, and without
ready decode it can use 64. This tests offer selection, not CUDA time, a
wall-clock bound, or the cause of the earlier output difference.

The detached range diagnostic records each sequence's absolute position,
offered span, actual W64/W8 chunk counts and final-row marker. The
[extractor](qwen_prefill_replay.py) reconciles the records against the final
enqueue counters and refuses truncation, gaps, an ambiguous completed
sequence, or a failed enqueue. Given the independently pinned input IDs it
writes the exact W64, W8 and scalar operations for an isolated replay. The
replay changes only the W64 projection arithmetic and compares generated
IDs, text and finish policy. It does not replay other sequences' interleaving
or recover ranges that the original failing process never logged.

Three traced near-4K probes produce two distinct long-prompt plans. In the
first two, all 61 compact chunks start at multiples of 64 and the prompt
returns the eight-token W8 signature. In the third, an initial 63-token
offer uses W8/scalar before the same 61 compact chunks start at positions
63, 127, …, 3903. That process reproduces the two-token early stop. The
completed decode peer and post-cancel retry still match. Trace logging can
change interleaving, so these runs are not used for timing.

Replay each distinct plan in a fresh process with Warp and compact arithmetic
at the exact captured W64 positions. The first two plans have identical hashes
and share one replay pair. On the aligned plan, both arms produce the same
eight IDs and length finish. On the shifted plan, Warp still produces those
eight IDs, while compact produces the visible token `12669` and then stops,
matching the two-token HTTP usage and text. Mixed traffic is not needed to
reproduce the change once its physical plan is fixed. On this fixture the
failure depends on which prompt positions receive compact arithmetic, not
chunk count, and the Warp control shows that wider chunks alone do not cause
it. This is not evidence that alignment makes other prompts safe.

A separate untraced c4 comparison uses the same binary, frozen 32-request
backlog, and two fresh-process arm orders. Changing only the offer policy
matches all signatures (128/128 across the four runs):

| Compact W64 policy | Drain | p95 first content | p95 inter-content gap | W64 prompt tokens | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed, 64-token cap | 32.21–32.30 s | 2,913–2,921 ms | 682–684 ms | 4,864/6,648 | 3/32 in both runs |
| Separate, 16 aged / 64 idle | 31.95–32.16 s | 6,991–7,038 ms | 141 ms | 5,120/6,648 | 1/32 in both runs |

Separate prefill cuts p95 inter-content gaps by about 79% at similar drain,
but more than doubles first-content p95 and reduces joint goodput from about
0.093 to 0.031 requests/s. It protects decode at the expense of waiting
prompts; it is not a general win or an automatic-selection candidate. It
also does not guarantee fixed compact placement: a 16-token aged offer can
still shift the next 64-token chunk. The diagnostic patch, runners and raw
receipts are retained at
`benchmarks/results/qualification/qwen-w64-replay/20261201T075109Z/`.

### Fixed W64 mixed offers

The detached build at `cfe5016` keeps the 128-token aggregate budget, decode
priority and existing prefill ageing. It defers a prefill row if the remaining
budget cannot fit its full 64-token range or its shorter final offer. It does
not extend a submission, change the decode lane, or let a peer split the next
prefill range. In the host contract, one decode plus two 129-token prefills
previously triggered a 63-token offer. Now both prefills consume 64, 64 and 1
tokens at the same absolute positions. The full host runtime suite passes.

On the pinned RTX 4090, three more traced near-4K disconnect probes use all
61 compact chunks at starts 0, 64, …, 3840. Every recorded prefill row starts
on a 64-token boundary; every nonfinal row has 64 tokens. The kept prompt
matches the eight-token W8 signature in all three trials. The live decode peer
and retry also match. The servers each drain four completions and one
abandonment, with zero active requests, failures or rejections. The trace and
final enqueue receipt account for 64, 128 and 64 cancelled prompt tokens,
respectively. These runs validate placement and retirement, not latency.

An untraced c4 comparison changes only whether mixed offers can clip. Two
fresh-process arm orders match all 128 short-cohort signatures (6,648 input
and 374 output tokens per run). The fixed policy executes all 88 compact
chunks available after reserving each prompt's serial sampling token.

| Compact W64 policy | Drain | p95 first content | p95 inter-content gap | Max inter-content gap | W64 prompt tokens | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clipped mixed | 32.44–34.63 s | 2,919–4,832 ms | 683–686 ms | 721–735 ms | 4,544–4,864/6,648 | 2/32, 3/32 |
| Fixed mixed | 26.71–26.79 s | 2,193–2,215 ms | 425–487 ms | 874–957 ms | 5,632/6,648 | 5/32, 3/32 |

Fixed mixed drains the same work 17–23% sooner and lowers the p95 visible
inter-content gap, but increases the worst gap. Joint passes remain low
under the same 1 s first-content / 3 s last-content limits. The earlier
llama.cpp baseline drained this same backlog about 4.9–5.2× as fast as
fixed W64; llama.cpp was not rerun in this window.

A separate c4 screen uses six newly frozen SQuAD target questions, not used in
the short cohort. Each prompt names the target passage among distinct
distractor passages, with the target first or near the middle. The tokenized
lengths are 1,061, 1,149, 1,855, 1,782, 2,880 and 2,761. Stock W8 and fixed
W64 match all six visible signatures, including 11,488 input tokens, 40
output tokens and six stop finishes. Both score 5/6 exact match and 96.67%
mean token F1 against the answer aliases. Fixed W64 processes 11,200 prompt
tokens in 175 compact chunks. Each arm drains with no failed, rejected or
active requests.

In this single matched pair, drain falls from 119.63 s to 26.43 s and median
first content from 63.45 s to 14.03 s. The maximum visible inter-content gap
increases from 743 ms to 1,382 ms; neither arm meets the joint limits on any
request. This is a small, assembled span-retrieval screen with one arm order.
It does not qualify general long-context quality, mixed-traffic deadlines, or
automatic selection. W8 remains the default. Inputs, detached patch, command
lines, raw ledgers and audits are retained under
`benchmarks/results/qualification/qwen-w64-fixed/20261201T083000Z/`.

### Fused Q/K normalization in fixed W64

The detached build at `56ee225` keeps fixed W64 offers, the same four compact
projection encodings, and ordered convolution and recurrence. Instead of
copying each Q and K row from convolution scratch and normalizing the two
buffers in separate launches, one kernel reads strided Q/K heads and writes
the normalized buffers. It keeps the same per-head accumulation and epsilon
clamp; V, request state, and scratch allocations are unchanged. Only the W64
lane uses the candidate. W8 tails and decode keep their original paths.

The RTX 4090 kernel differential is bit-exact at widths 1, 8 and 64,
including signed zero and inputs below the epsilon clamp. In the 257-token
full-model fixture, two compact chunks on the same history give bit-exact
residuals, logits, KV, recurrent matrix and convolution state against W64
with copies. All four sampled window winners and 18 teacher-forced winners
match. In one traced near-4K disconnect run, all 61 kept chunks are aligned
and the long completion, live peer and retry match. The server accounts for
64 enqueued cancelled prompt tokens and drains cleanly. The traced run is
not a latency measurement.

A separate Nsight Systems capture of the two compact chunks measures from
the first compact pack to the last fixup on the caller's stream. The fused
path removes all 6,144 device-to-device copies (48 MiB) in each slice and
replaces 96 normalization launches with 48. Copy activity had taken
5.63 ms per slice; summed normalization drops from 1.33 ms to 0.63–0.64 ms.
Elapsed slice time falls from 79.59–81.34 ms to 68.34–69.94 ms. These are
profiled slices, not full-model or HTTP latencies. The remaining four Warp
encodings still take about 22.9 ms of summed activity per slice.

Untraced fixed W64 serving changes only Q/K normalization. Both fresh-process
arm orders match all 128 short signatures and use the same 88 compact chunks
per run (5,632 of 6,648 prompt tokens).

| Fixed W64 Q/K path | Drain | p95 first content | p95 inter-content gap | Max inter-content gap | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-row copies | 26.86–26.91 s | 2,242–2,479 ms | 426–450 ms | 957–959 ms | 4/32, 5/32 |
| Fused normalization | 25.83–26.09 s | 2,327–2,397 ms | 426–430 ms | 717–959 ms | 7/32, 8/32 |

Fusion shortens drain by 2.9–4.0% in the paired runs. More requests meet the
joint limits, but neither first-content p95 nor peer gap tails consistently
improve. The incumbent gap remains large.

The same six long cases match every frozen signature in both arms (5/6
exact match, 96.67% F1, and 175 compact chunks). In one arm order, drain
falls from 26.40 s to 25.10 s. The largest gap is similar (1,379 vs 1,364 ms),
but p95 rises from 325 to 998 ms on this small sample. Neither arm meets the
joint limits. Treat this as a numerical check and a single matched timing
pair, not reliable long-context tail qualification.

The copy removal is useful in the compact experiment, but does not justify
a production selection change. Keep W8 as the default. Screen the remaining
four Warp encodings with the pinned MMQ kernels, holding Q/K staging and tile
placement fixed so the arithmetic change can be evaluated separately. The
detached patches, raw ledgers, profile reports and audits are retained under
`benchmarks/results/qualification/qwen-w64-cost/20261201T180433Z/`.

## Cross-request packed W16 prefill

The default-off Warp lane shares a model forward across complete prefill
spans from the same execution offer. A tile must contain exactly 16 tokens
from at least two requests. It does not split or pad spans, wait for another
offer, or change the scheduler's budget. Each span keeps its own recurrence,
causal attention and sampled result row. An offer without a fit uses the
existing paths. This is separate from the detached W64 compact MMQ work.

On the RTX 4090 (driver 620.70.10, CUDA 13.3.73) with the pinned
Qwen3.8-27B-UD-Q4_K_M artifact, an async dispatcher test packs 5 and 11
rows from sequences with distinct prefixes and KV capacities around an
intervening decode row. Greedy outputs, original result slots and subsequent
peer decode match the unpacked control. An in-flight member stays leased
through retirement; a deliberately failed offer after the packed enqueue
leaves no pending work or leaked state after release. Existing full-model
multi-chunk, sampled-final hidden-bit and serving regression gates pass.

The native AR benchmark runs the same eight-request trace in opposite arm
orders: four active slots, four queued, two arrival bursts at 0 and 750 ms,
and distinct rotations and truncations of the pinned 257-token structural
fixture. Both arms keep the eight-token prefill offer and same-sequence
chunk width. Each run completes all eight requests with the same 1,578
prompt tokens and exactly the same 160 generated token IDs. This tests
routing and timing, not broader answer quality.

| Native AR path | Drain | p95 first token | p95 inter-token gap | Max inter-token gap | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Row-at-a-time dispatch | 15.81–15.83 s | 13.74–13.75 s | 292–293 ms | 458 ms | 0/8 |
| Packed W16 | 14.54 s | 12.47 s | 251 ms | 458 ms | 0/8 |

The candidate packs 992 of the 1,578 prompt tokens in 62 tiles per run
and reduces physical chunk calls from 194 to 132. Drain improves by about
8%, but the worst gap is unchanged and no request in either arm meets the
joint limits (1 s first token, 250 ms maximum inter-token gap, 3 s end to
end). The comparison includes the ordered W16 recurrence path and does not
isolate projection reuse as the sole cause of the gain. These are not HTTP
or incumbent comparisons. Coverage in ordinary serving is unmeasured.

Keep the lane opt-in. Try larger tiles that share compact projections across
compatible spans without letting peer offers change a request's numerical
plan. Measure coverage, quality and deadline goodput before considering a
selection change. Commands, pins, raw logs and the audit are retained under
`benchmarks/results/qualification/qwen-packed-prefill/20261201T194215Z/`.

## Fixed compact W64 across requests

This detached candidate combines four compact projection encodings with the
span-based Qwen forward. Every prompt span, including singletons and tails,
uses the same 64-row projection shape; the remaining encodings use four
W16 Warp panels. Unused rows pad the projections but have no request state
or output slot. Packed and solo modes differ only in whether spans from the
same offer share a tile. There is no fill wait or fallback to a different
prompt arithmetic plan. Decode and the execution owner are unchanged.

On the same pinned artifact and RTX 4090, the device parity test runs 33
prompt tokens after a common 19-token prefix. It compares an underfilled
solo tile with a full tile carrying 17 target tokens at row 7, followed by
an underfilled tile carrying the remaining 16 at row 43. All 33 residuals,
final logits, KV, recurrent matrices and convolution state match bitwise on
the target sequence. The existing async W16 retirement and failed-enqueue
regression also passes. This covers the tested placements and boundaries,
not bitwise parity for arbitrary architectures or against Warp arithmetic.

The native four-slot trace reuses the eight requests from the W16 screen,
with matched 16-token prefill offers and opposite arm orders. Both compact
arms complete all requests and emit identical 160 generated token IDs for
1,578 input tokens. The Warp arm completes the same counts but changes one
request's output, so it is not ranked here.

| Native compact W64 path | Drain | p95 first token | p95 inter-token gap | Max inter-token gap | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo padded tiles | 10.49 s | 8.35 s | 305–306 ms | 317–318 ms | 0/8 |
| Packed padded tiles | 7.39–7.40 s | 5.25–5.26 s | 225 ms | 231 ms | 0/8 |

Sharing projections cuts drain by about 29% against the same compact
arithmetic. It shares 1,352 prompt tokens in 31 multi-request tiles. Total
physical tiles fall from 103 to 47; padding drops from 5,014 to 1,430 rows
but still fills nearly half of the packed projection slots. Neither arm
meets the joint limits (1 s first token, 250 ms maximum gap, 3 s end to end).
The one-slot compact run matches the four-slot signatures without packing.
A separate structural trace with a 3,968-token target and three short peers
matches all 56 emitted IDs between solo and packed, including the target's
eight length-limited tokens. Only 766 of 4,494 input tokens share a tile in
that trace. It is not a long-context answer-quality screen or a disconnect
test.

The unaligned-context failure also exposed a bug in the opt-in W16 loader:
attention scratch was prepared to the logical context limit, while sequence
KV capacity rounds up to a multiple of the 16-token page size. That could
silently suppress packing for a request at the configured limit. The loader
now uses the physical capacity from the declared KV requirement; token
admission still uses the logical limit. A two-request regression with a
41-token logical reach and 48-token KV capacity packs 64 of 66 prompt tokens.

### Planned HTTP arrivals against llama.cpp

The detached CLI runs through the real text and HTTP owners. It uses the
same pinned Qwen GGUF and four active slots as llama.cpp at `6050b467c`,
with prompt caching disabled for llama.cpp. The client offers the 32 frozen
SQuAD questions at 400 ms or 1 s intervals without waiting for a completion.
First and last content are measured from planned arrival, so time in a
queue counts. There is one run per engine and rate, not a capacity estimate
or a statistical tail comparison.

Both engines complete all 32 offers at each rate with identical text,
finish reasons and usage (6,648 input and 374 output tokens per run).
They match all frozen signatures, score 21/32 exact match and 85.25% F1,
and have no per-answer score losses. The solo compact control at 2.5/s
returns 5 HTTP 503s; only its 27 completed responses match. Retain that
arm as a load failure, not a matched timing pair.

| Offers/s | HTTP path | Drain | p95 first content | p95 visible gap | Joint passes | Deadline goodput |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.0 | llama.cpp | 31.30 s | 122 ms | 43 ms | 32/32 | 1.02/s |
| 1.0 | Packed compact W64 | 34.02 s | 4,041 ms | 165 ms | 15/32 | 0.44/s |
| 2.5 | llama.cpp | 12.69 s | 165 ms | 81 ms | 31/32 | 2.44/s |
| 2.5 | Packed compact W64 | 25.82 s | 11,016 ms | 164 ms | 3/32 | 0.12/s |

Goodput counts completions within 1 s to first and 3 s to last visible
content, divided by the window through retirement. At 2.5/s, Ribn shares
5,385 prompt tokens but spends 7,176 of 13,824 projection slots on padding.
At 1.0/s, it shares only 2,132 prompt tokens and pads 15,624 of 22,272 slots.
At both rates more than 88% of decode tokens still run as single-row calls.
These counts show where work remains; they do not attribute the latency
by themselves.

Keep W8 as the default. Test a compact projection shape that accepts fewer
active columns without changing the reduction order, and account for
separate prefill and decode costs on the same mixed timeline before changing
the scheduler. Repeat the arrival tests and broader long-context quality
gates before selecting the lane. Neither vLLM nor SGLang was tested on a
matched artifact and precision in this pass. The detached patch, adapter,
commands, raw ledgers and audits are retained under
`benchmarks/results/qualification/qwen-packed-w64/20261201T195831Z/`.

### Exact-fit compact projection widths

A detached comparison substitutes stock GGML `6050b467c` J=8, J=16 or
J=32 compact kernels for J=64 when the active rows fill that width exactly.
It keeps the same four compact encodings, stream-K partition, accepted
spans, scheduler offers, and output head. Other active counts keep J=64.
The four Warp encodings and the rest of the layer stack still use the
64-row view; the experiment clears the unused compact output suffix used
by that padded path. It does **not** remove all padding from the forward.

An RTX 4090 full-model differential runs successive 8/16/32/8 spans from
the same prompt on both variants. Every tested active residual, sampled
logit, greedy winner, KV entry, convolution history and recurrent matrix
matches bitwise. The previous same-arithmetic split and offset check also
passes. The pinned native eight-request trace then completes identical
1,578 prompt and 160 generated tokens in every arm, with two opposite arm
orders per concurrency. Forward counts and packed token counts match.

| Active slots | Compact projection columns, padded → exact-fit | Native drain, padded → exact-fit | Joint passes |
| --- | ---: | ---: | ---: |
| 1 | 2,999,360 → 902,720 (−70%) | 11.44–11.46 → 11.39–11.40 s | 0/8 in both arms |
| 4 | 1,368,640 → 844,480 (−38%) | 7.38–7.39 → 7.37 s | 0/8 in both arms |

A projection column is one activation column in one compact operation,
not a token or an elapsed-time unit. Reducing that count changes drain by
less than 0.5% in these pairs; the worst inter-token gap is slightly larger
in each exact-fit arm. Do not promote or claim that total padding is free:
the other half of this experiment is deliberately the old padded stack,
and no per-kernel timing isolates the benefit from the suffix clears. Do
not tune smaller MMQ widths in isolation again. The next comparison must
reduce full-model forwards or carry active rows through the full stack,
then measure prompt-to-first-token and peer latency. No HTTP or Gemma
performance result follows from this test. Raw runs, the bridge and the
detached patch are retained under
`benchmarks/results/qualification/qwen-active-mmq/20261201T223142Z/`.

### Exact-fit rows through the full Qwen forward

The detached lane prepares exact 8-, 16- and 32-row workspaces at load.
It uses them only when the existing span selection fills that width.
Token staging, projections, norms, recurrence and attention then all
use the active width; other shapes keep the 64-row path. The padded control
uses the same compact projection widths at exact fits, so this comparison
isolates the rest of the layer stack rather than repeating the MMQ-only
change. Both variants have the same offer grouping, state owners and
completion mapping. The three extra prepared lanes are an experimental
memory trade-off, not a plan to allocate one workspace per width.

The RTX 4090 test compares an 8/16/32/8 continuation with the padded
control. All tested active residuals, final logits, greedy winners, KV,
convolution and recurrent state match bitwise. All eight native arms
complete identical 1,578 input and 160 output tokens. At one active slot
there are two opposite-order triples. The wider-offer arm changes the
prefill cap from 16 to 64 only in the one-slot benchmark. At four slots
there is one same-offer pair; it keeps 1,352 shared prefill tokens in both
arms and does not widen offers.

| Native arm | Prefill forwards | Padded model rows | Drain | Joint passes |
| --- | ---: | ---: | ---: | ---: |
| 1 slot, padded stack, 16-token offers | 103 | 5,014 | 11.41–11.53 s | 0/8 |
| 1 slot, exact-fit stack, 16-token offers | 103 | 406 | 9.30–9.44 s | 1/8, 0/8 |
| 1 slot, exact-fit stack, 64-token offers | 28 | 214 | 7.09 s | 1/8 in both |
| 4 slots, padded stack, 16-token offers | 47 | 1,430 | 7.37 s | 0/8 |
| 4 slots, exact-fit stack, 16-token offers | 47 | 278 | 6.83 s | 0/8 |

At the original offer size, drain improves 18% at one slot and 7.3% in
the single four-slot pair. The one-slot runs report 64 MiB less free
memory after preparation for exact-fit, not a peak-memory measurement.
Widening offers after changing the physical path saves another 24–25%
at one slot, but its worst token gap grows from 59 to 91 ms versus
exact-fit at 16 tokens. This does not qualify late-peer service. See the
[HTTP follow-up](#full-stack-exact-fit-over-http) for the endpoint gate.
Raw data and executable patch are retained under
`benchmarks/results/qualification/qwen-exact-stack/20261201T231027Z/`.

### Full-stack exact fit over HTTP

On the same RTX 4090 and pinned Qwen3.8-27B GGUF, serve the frozen 32-question
schedule at 2.5 offers/s, with four active slots, a 4,096-token context per slot
and up to 64 output tokens. Padded and exact use the same 16-token offer cap,
fixed compact packing policy and MMQ width selector. Faster execution can
change which requests are ready together, so the two arms need not dispatch
identical tiles. Wide changes only the offer policy on exact: up to 64 prompt
tokens when only one prefill row is queued and the offer is otherwise empty. The
aggregate cap stays 128. Each Ribn arm starts fresh in each of two opposite
orders. The pinned llama.cpp `6050b467c` reference runs once with prompt caching
and context shift disabled.

All seven runs match the frozen text, finish reason and usage for all 32
requests (6,648 input and 374 output tokens per run, 21/32 exact match and
85.25% F1). These are narrow held-out scores, not broad quality equivalence.
Latency starts at the scheduled arrival. A pass meets both 1 s to first
content and 3 s to last content; goodput is passes divided by time from
schedule start to final client retirement.

| HTTP arm | Joint passes | Goodput (req/s) | Drain (s) | p95 first content (s) | p95 content gap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Padded | 3/32 | 0.117 | 25.57–25.71 | 10.79–10.93 | 163–164 |
| Exact | 3/32 | 0.131 | 22.96–22.97 | 9.01 | 142 |
| Exact + wide offers | 4/32 | 0.178 | 22.50–22.52 | 9.20–9.22 | 142 |
| llama.cpp | 31/32 | 2.442 | 12.69 | 0.161 | 81 |

Exact cuts drain 10–11% under the same offer policy, but no extra request
meets both deadlines. The dispatch counters show 7,112–7,176 → 1,352 dummy
model rows, with 215–216 → 217 prefill tiles and 5,385–5,449 → 5,369 shared
prompt tokens. Wide reduces tiles to 199 and shared prompt tokens to 5,215.
It saves another 2% drain and one joint pass, but its p95 first content is
slower than exact alone. All Ribn arms issue 455 compact MMQ projections per
tile, with no enqueue failures. These counters describe work, not a timing
breakdown.

The separate peer window warms each arm and repeats the isolated 138-token
prompt three times. In two trials per arm, the peer arrives about 25 ms after
the 640-token request's SSE headers and before its first content. All isolated
and late-pair signatures match across the three arms.

| HTTP arm | Isolated median first content | Late peer first content (two trials) |
| --- | ---: | ---: |
| Padded | 545 ms | 618, 618 ms |
| Exact | 371 ms | 475, 474 ms |
| Exact + wide offers | 206 ms | 517, 517 ms |

Wide trades about 42 ms of late-peer latency for 165 ms less isolated latency
versus exact at the original cap. It is still faster than padded in this peer
fixture. There was no llama.cpp arm in the separate peer window.

All three arms preserve the 3,968-token prompt's known eight-token `length`
finish and exact text (leading newline followed by `# --- module: pipeline_stage_`).
The live peer and the short retry match their frozen signatures. After the
peer-alone setup, the server accounts for four additional attempts, three
completions and one abandonment, then reports zero active requests. In each
arm, compact prefill enqueue counters exceed terminal prompt usage by 48
positions, evidence of partial device enqueue for the disconnected request.
This tests HTTP retirement and retry, not a device fault or broad long-context
quality.

Keep both variants detached. Exact-fit shortens the queue but meets no extra
deadlines at this load, and wide trades away some peer responsiveness for one
more pass. Neither approaches llama.cpp's matched goodput. The W8 default and
W16 opt-in are unchanged. Raw ledgers, launch commands, candidate patch and
artifact pins are retained under
`benchmarks/results/qualification/qwen-exact-http/20261201T233549Z/`.

### HTTP cost attribution and a whole-forward control

Repeat the 2.5 offers/s schedule on exact fit at the 16-token cap and pinned
llama.cpp `6050b467c`: one trace and one untraced control per engine. All four
runs match all 32 frozen text/finish/usage signatures, with 6,648 input and
374 output tokens. Exact passes 3/32 with or without tracing; llama.cpp passes
32/32 untraced and 31/32 traced. Keep the untraced runs for ranking.

On exact fit, the untraced request at the p95 first-content rank spends 7.62 s
queued for admission and 1.65 s from first submit to first token commit,
out of 9.32 s. Admission to first submit is 4 µs for that request; commit to
the first SSE mark is 0.13 ms. First submit to commit can include work for
other requests. The CPU marks identify where the request waits; they do not
make all time after submission request-local device work.

| Traced engine | Schedule span | CUDA activity union | Kernel records |
| --- | ---: | ---: | ---: |
| Ribn exact | 23.28 s | 22.10 s | 1,275,930 |
| llama.cpp | 12.70 s | 7.87 s | 630,340 |

These are same-clock NVTX schedule bounds and the union of observed CUDA
kernel, copy and memset intervals, not SM utilization. Exact fit is active
in that sense for 95% of the traced schedule; 9.01 s of the traced p95
request's 9.33 s first-content window overlaps CUDA activity across all
requests. Its largest summed kernel
groups are scalar Warp projections (6.69 s), compact MMQ including packed
activation and fixup (4.86 s), `attn_score_gqa_paged` (3.41 s), and batched
Warp projections (3.36 s). llama.cpp includes 4.98 s in `mul_mat_vec_q` and
1.85 s in the MMQ group. Launch shapes and offered batch compositions differ
between engines. The exact trace's 98,735 `mul_mat_q` records match its
217 compact prefill tiles at 455 projections per tile. Neither the activity
difference nor the sum of any kernel
family measures recoverable latency or identifies a bandwidth limit.

The detached libllama probe removes the external scheduler: one context,
explicit input tokens, positions, sequence ID and output flags, a sync after
each offer, and greedy selection from returned logits. Each short/long pair
is repeated in opposite width orders, after an excluded warmup. A whole
sequence removal and empty-position check precede each reuse. Pass the same
raw input IDs to the Ribn HTTP owner, at its 16- and 64-token isolated caps.
All measured arms return four tokens and `length`. The native timer stops
at the first greedy selection; HTTP stops at the first content frame, so the
times are not an endpoint ranking.

| Input | Offer cap | Ribn HTTP first content | libllama native first selection | Text/finish/usage match? |
| --- | ---: | ---: | ---: | --- |
| 138 IDs | 16 | 364 ms | 241–246 ms | Matches |
| 138 IDs | 64 | 200 ms | 96–97 ms | Matches |
| 138 IDs | 128 | — | 79 ms | Matches Ribn at 16 and 64 |
| 640 IDs | 16 | 1,766 ms | 1,068–1,082 ms | **Differs** |
| 640 IDs | 64 | 747–748 ms | 328–329 ms | Matches |
| 640 IDs | 128 | — | 244–245 ms | **Differs** |

At 640 IDs, libllama emits `#` instead of the triple backtick on token four
at caps 16 and 128. The changed arms are not comparable speedups. This is
one isolated shape-sensitive mismatch, not an explanation of which operator
changed or a refutation of the matched llama.cpp endpoint result. The probe
doesn't exercise mixed offers, live peers, partial enqueue failure, or an
external context under the Rust execution contract.

The measured gap justifies a [replay of recorded mixed offers](#recorded-mixed-offers-through-libllama),
not replacing the serving owner or widening caps again. The library can
split a logical batch for hybrid memory and retain processed sub-batches
on abort or fatal error. The Rust owner must not publish partial progress
as a whole offer or recycle a live slot on those paths. No default or
dependency change. Raw ledgers, trace reports, source and executable pins are under
`benchmarks/results/qualification/qwen-http-attribution/20261201T235852Z/`.

### Recorded mixed offers through libllama

Capture successfully completed offers at the Qwen executor boundary during
one fresh run of the same 32-request, 2.5 offers/s schedule. The HTTP run
matches every frozen response (6,648 input and 374 output tokens; 3/32 joint
passes). The capture keeps request incarnations, admission and retirement,
raw IDs, consumed ranges, final-logit flags and sampled IDs. It contains
228 offers, 168 of them mixed, with 342 one-token decode inputs in addition
to the prompt inputs. It reconciles to the CUDA dispatch receipt.

Replay that ledger through the exact-fit executor and pinned libllama
`6050b467c` in separate fresh processes on the RTX 4090. Both replay lanes
retain 4,096 positions per sequence and four sequence slots. The capture's
input IDs fix the histories in libllama even if an argmax changes. An ELF
hook on `process_ubatch` records the actual input multiset and verifies it
against every offer, including output flags. Libllama's second replay maps
free sequence IDs in reverse order; it is not an identical-repeat timing.
The exact-fit control verifies every returned identity, accepted end and
sample in both replays.

| Replay | Sum of host-visible step times | Sum on mixed offers | Model-stack forwards |
| --- | ---: | ---: | ---: |
| Ribn exact, first order | 23.09 s | 19.39 s | 541 |
| libllama, ascending free slots | 14.49 s | 12.12 s | 563 |
| libllama, descending free slots | 17.35 s | 14.59 s | 706 |
| Ribn exact, opposite order | 22.91 s | 19.39 s | 541 |

Clock starts after input preparation and stops at host-visible results.
Ribn submits and polls its settled token IDs; libllama decodes, synchronizes
and selects argmax from host logits. These are sums over a fixed ledger,
including first-use costs, not GPU utilization, endpoint latency or goodput.
With these offers libllama spends 24–37% less time on the steps than the
paired exact-fit controls. It splits **all 168 mixed offers** (475 or 599
mixed sub-batches, depending on slot assignment). The different physical
cuts are part of the cost, not a different logical workload. No measured
claim about the cause of the timing difference between mappings.

Both libllama mappings and a separate one-sequence-at-a-time projection of
the same ledger match all **374 sampled token IDs**, including each last
sample. Both mixed runs remove every sequence and reuse slots 28 times. A
separate clean-versus-dirty comparison removes a partially prefilled sequence,
reuses its slot and then makes a mixed offer with a live decode peer. Both
rows' final logits match bitwise in that comparison. These checks do not
reverse the earlier width-dependent 640-ID mismatch or establish broad
peer invariance. No libllama HTTP run was made from this replay.

For the failure probe, allow the first 20-token, two-sequence sub-batch
through libllama and inject an abort at the next sub-batch of the same
26-token prefill offer. The library returns `2` with both sequences ten
positions ahead of their pre-offer ends. The probe publishes no result for
that offer and does not recycle any sequence in the failed context; it
synchronizes and destroys the context. This is an injected split-offer
abort, not a failed CUDA drain or a proof that void `llama_synchronize`
can certify device retirement after a fault.

The result warrants a **detached** external executor on the existing Rust
serving path, not selection. Before it can serve, the adapter must keep
context and all leases together on partial failure, publish only a validated
whole offer, and establish fallible quiescence or quarantine the entire
context on a failed drain. Then repeat the real HTTP goodput, peer,
long-stop and overload/recovery gates. Raw capture, parsers, device results,
source patches and build pins are under
`benchmarks/results/qualification/qwen-mixed-replay/20261202T003227Z/`.

### Detached libllama executor through Ribn HTTP

Use the same Rust engine, text processor, streaming endpoint, four active
slots and 16-token prefill offer cap as exact fit. The detached executor
binds each request incarnation to a fixed library slot, prepares one
immutable offer and sends it to the thread that owns the libllama context.
That thread runs one offer at a time and has no scheduling policy. It uses
explicit token IDs, positions and output flags, and verifies a successful
barrier on its retained CUDA primary context before reading outputs.
It checks all accepted ends before publishing any samples; the Rust engine
validates the complete result again. Only whole sequence removal permits
reuse. Startup is restricted to the pinned single-device 4×4,096 fixture;
the library owns its preallocated KV and recurrent storage.

At the actual HTTP entry point, inject an abort at the second sub-batch of
an offer after the first 40 inputs reach the library graph. All four
sequence ends advance by ten, but all four requests fail with no successful
terminal usage, readiness returns 503 and the retry is refused. With the
ordinary checked drain, shutdown exits 0. With a simulated drain-proof
failure, repeated drain attempts leave the context allocated; the CLI
exits nonzero rather than claiming successful retirement. This tests the
failure path in the adapter and HTTP owner, not a physical CUDA fault.

At 2.5 offers/s, run exact and external in opposite orders, with a fresh
process for every run, and one pinned llama.cpp reference. All five runs
match the frozen 32 text/finish/usage signatures and 6,648 input / 374 output
tokens (21/32 exact match and 85.25% F1). Passes require both 1 s to first
content and 3 s to last content from the scheduled arrival.

| HTTP arm | Joint passes | Goodput (req/s) | Drain (s) | p95 first content | p95 content gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ribn exact fit | 3/32 | 0.131 | 22.98–22.99 | 9.08 s | 141–142 ms |
| Ribn + libllama | 13/32 | 0.788–0.790 | 16.46–16.50 | 3.74–3.79 s | 100 ms |
| llama.cpp | 31/32 | 2.442 | 12.69 | 0.163 s | 81 ms |

The external executor drains the matched schedule 28% sooner than exact
fit and reaches about six times its deadline goodput, still about one
third of the incumbent's. It settles 288–290 whole offers, splitting 211
into multiple sub-batches and executing 655 sub-batches in each run. All
32 sequence retirements succeed. These are closed-loop runs under the same
Rust policy, not identical offer ledgers: the faster executor changes
which requests are ready together. They do not isolate the remaining gap
against llama.cpp's different offer sizes and scheduler.

In a separate window, the 138-token isolated median improves from 370 to
244 ms with matching output. The late 138-token peer starts about 25 ms
after the 640-token request's SSE headers and before its first content.
The peer's signature matches, with first content in 283 ms instead of
475 ms. Do not count this as a
matched-pair speedup: the 640-token request repeats the known token-four
change from triple backtick to `#` in both trials. The 3,968-token case,
by contrast, preserves the eight-token `length` result. Its live peer and
short retry match; the live peer's worst visible gap is 98 ms on exact and
53 ms on external in this one probe. The disconnect retires cleanly in
each arm, with 48 exact-fit and 80 external prompt positions enqueued
beyond terminal usage.

The external-only pressure probe adds a synchronized 36-request burst
beside an already streaming peer. The driver admits 15 of the burst
requests and refuses 21 with HTTP 503. The admitted outputs and live peer
match, all requests retire, and the next short request succeeds. This
checks recovery at the existing 16-request driver capacity, not load
parity against either control. At readiness, GPU process memory is
16,974 MiB external versus 15,912 MiB exact fit and 16,990 MiB llama.cpp;
these are samples, not peaks or a residency charge.

Keep the adapter detached. Reconcile the 640-token arithmetic before a
selection change, and use matched traces to separate the incumbent gap
into offer geometry, physical splits and host costs. The pilot does not
bind the tokenizer and library to one immutable artifact handle or
integrate library residency with the device byte authority. Neither the
injected abort nor the simulated barrier failure qualifies real device
fault recovery. No dependency or default changes. Raw ledgers, build
pins and the complete detached patch are under
`benchmarks/results/qualification/qwen-external-http/20261202T010944Z/`.

### Supervised libllama child process

The pinned CUDA backend can abort the process on a CUDA API error. A
fallible drain in the in-process adapter cannot contain that failure or
return control when the library never replies. The detached child variant
keeps the same Rust engine, request IDs, four-slot lease table, validation
and delivery. Only the backend context moves into a child. The HTTP process
no longer links libllama. The child takes one offer on an inherited Unix
socket and returns a fixed-size success or error tagged with an operation
and ticket. Messages are bounded by the existing 128-token offer cap.

The supervisor applies an absolute 1.5 s deadline to each offer's write and
complete reply. Loss faults all outstanding requests. The supervisor reaps
the direct child, killing it if it has not exited after closing the socket.
It never retries an offer or starts another child after the failure. A
normal close requires both the child's checked CUDA drain reply and a clean
process exit. An abnormal exit is not proof that an affected GPU can be
reused.

| Injected child failure | Longest request to close | Child exit | Health probes during requests |
| --- | ---: | --- | ---: |
| `SIGABRT` after the first sub-batch of an aborted split offer | 564 ms | `SIGABRT`, reaped | 14, max 1.84 ms |
| No reply after a successful GPU barrier | 1.77 s | Supervisor `SIGKILL`, reaped | 42, max 2.50 ms |

The crash case advances all four child sequences ten positions before
terminating. In both cases, the same HTTP process stays responsive, sends
four streaming errors without successful usage, and reports zero active
requests. `/health` and `/ready` respond with `503` and `faulted`; retry is
refused. Neither child is listed as an active GPU compute process after
reaping. Explicit shutdown of each faulted frontend exits nonzero rather
than reporting a checked drain. The stall is in host code; neither probe
injects an illegal CUDA access or a hung GPU kernel.

Two fresh normal child runs match all 32 frozen text, finish and usage
signatures (6,648 input / 374 output tokens). Both meet both deadlines on
13/32 at 2.5 offers/s and drain in 16.46–16.49 s. Both reap the child after
its normal drain. These times lie within the earlier in-process range; there
is no interleaved measurement of IPC overhead. This run did not repeat
llama.cpp, resolve the 640-token mismatch, or qualify a device lost to a
hardware fault. Idle-child death notification, coordinated device replacement,
immutable artifact identity and residency accounting remain open. The child
path stays detached. Source, ledgers and build pins are under
`benchmarks/results/qualification/qwen-process-http/20261202T013634Z/`.

### 640-token continuation against stock and CPU arithmetic

Stock llama.cpp `6050b467c` returns `[str]` followed by a newline and seven
spaces (four tokens, `length`) on the same 640 raw IDs. It does so twice
alone and twice with a 138-token peer offered about 25.5 ms after the long
request starts and before its first content. The short peer's signature
matches the earlier probe. Stock HTTP therefore matches neither Ribn's
exact-fit backticks nor the external adapter's `#` in this fixture.

For the numerical comparison, keep the artifact and all 640 positions
fixed, record all 248,320 logits, and teacher-force the three preceding
output IDs (`16793, 60, 198`). Those are also the greedy winners at the first
three positions in every arm. GPU native tests vary the prefill widths for
the first 512 and last 128 positions independently. The stock-shaped native
control submits all 640 in one call and records physical sub-batches of
512 and 128. It agrees with stock HTTP on output, not a measured server
sub-batch trace.

| Arithmetic and prefill partition | Fourth token | Top-two logit gap |
| --- | --- | ---: |
| CUDA 16 throughout | `#` (2) | 0.03144 |
| CUDA 16 then 64 | `#` (2) | 0.13794 |
| CUDA 64 then 16 | `#` (2) | 0.09694 |
| CUDA 64 throughout | Backticks (71093) | 0.20712 |
| CUDA 128 throughout | `#` (2) | 0.00093 |
| CUDA stock-shaped 512 + 128 | Seven spaces (285) | 0.13380 |
| CPU quantized, 16 / 64 / stock-shaped | Seven spaces (285) | 0.15719 |
| CPU FP32 projection reference, 64 throughout | `#` (2) | 0.10579 |
| CPU FP32 projection reference, 512 + 128 | Seven spaces (285) | 0.01141 |

The CPU reference independently dequantizes the encoded weight rows and
multiplies them by FP32 activations with SGEMM instead of quantizing the
activations for the projection. It still uses the pinned GGML model graph,
other CPU operators and FP16 KV storage. A strided projection fixture checks
its orientation and column partitions against scalar FP64 accumulation;
the full-model probe records 4,995 and 1,931 reference projection calls
for the two plans. This is an independent projection arithmetic check,
not an independently implemented model or an unquantized checkpoint.

Repeated CUDA 16 and 64 plans match all four logit vectors bitwise within
plan; so do the three quantized CPU plans. Switching only the first 512 or
only the last 128 positions to CUDA width 64 does not reproduce the
all-64 winner. The FP32 reference itself flips from `#` to spaces with the
partition, and neither CPU reference plan picks backticks. This is a
repeatable partition-sensitive ranking, not a fixed two-token tie or a
peer-only regression. It does not locate a single responsible operator.

Keep this fixture as a numerical regression check, but do not use the
old backticks as the sole quality oracle or force a specific token. Screen
candidate partitions against pinned endpoint outputs, stop behavior and
broader quality at the traffic shapes they actually execute. No throughput
comparison, selection or default change in this probe. Sources, full logits,
physical receipts and HTTP ledgers are under
`benchmarks/results/qualification/qwen-640-numerics/20261202T023418Z/`.

### Logical offer and physical split attribution

Run the supervised child at the unchanged 16-token prefill offer cap and
stock llama.cpp `6050b467c` on the same 32-request schedule at 2.5 offers/s.
Use fresh processes, one untraced control and one Nsight process-tree trace
per engine. All four match text, finish reasons and usage (6,648 input /
374 output tokens). The untraced child passes 13/32 deadline pairs and drains
in 16.44 s; stock passes 30/32 and drains in 12.70 s. The traced results are
14/32 and 31/32, respectively. Child trace drain is 17.54 s, 6.6% longer than
its control, so use the trace to compare work, not to rank endpoint timing.

The observer records the child's legacy flat calls, stock's extended-batch
calls and the actual `process_ubatch` inputs. It matches each sub-batch's
token IDs, positions, sequence slots and output flags to its logical call.
Whole prompt ID sequences match as a multiset across engines; the receipt
reconciles all 6,648 prefill and 342 decode inputs. A sequence's first
output flag closes its prompt; subsequent input positions are decode.
One stock startup probe is outside the schedule and excluded.

| Work measured in the traced schedule | Stock llama.cpp | Ribn child |
| --- | ---: | ---: |
| Logical calls | 262 | 278 |
| Mixed logical calls | 8 | 187 |
| Logical calls split internally | 47 | 217 |
| Physical sub-batches | 315 | 657 |
| Sub-batches with prefill | 38 | 515 |
| Prefill tokens in sub-batches with at most 32 prefill tokens | 5 | 6,282 |
| Decode tokens in multi-sequence sub-batches | 113 | 246 |
| Observed CUDA activity union | 7.87 s | 15.63 s |
| Summed compact MMQ, activation packing and fixup kernels | 1.85 s | 8.21 s |

Stock offers every prompt as one logical span, though the library can
split it. The child puts most prefill in small physical groups even where
the library combines requests. The two paths differ much more in prefill
fragmentation than in logical call count. The child already places more
of its decode inputs in multi-sequence sub-batches; that count is not
proof that every kernel shares projections. The CUDA union clips kernel,
copy and memset spans to the NVTX schedule and avoids double-counting
overlap. Kernel sums are not recoverable latency, and these traces do not
isolate the effect of widening offers from changes in backlog and packing.

The untraced child's p95 first-content request waits 2.45 of 3.77 s for
admission, then 1.32 s from first submit to first token commit. That second
interval can include other requests' work. Commit to the SSE mark is
0.10 ms. The traces point to fragmented prefill as the next experiment,
not first-token serialization. Test a bounded wider external prefill arm
separately from changes to how mixed offers are split. Require
matched responses, long stops and peer/recovery checks before selection.
The supervised path and offer policy stay unchanged. Raw receipts, trace
reports, and control ledgers are under
`benchmarks/results/qualification/qwen-shape-attribution/20261202T025838Z/`.

### Wider lone prefill with the supervised child

Compare a 16-token per-sequence cap to 64 only when one prefill is queued
and the offer is still empty after aging and decode selection. All other
prefill offers, including mixed offers, keep the 16-token per-sequence cap.
The Rust owner still admits, schedules and retires requests. The child,
slot mapping, aggregate 128-token cap, vendor batch limits and splitter
are unchanged. The candidate stays detached.

On the frozen 32-request schedule at 2.5 offers/s, both arm orders match
all response texts, finish reasons and usage (6,648 prompt / 374 output
positions per run). Deadline passes require first content within 1 s and
last content within 3 s of the planned arrival. The forward pair uses the
same lightweight shape observer on both arms, without Nsight. The reverse
pair runs wide first, with no observer on either arm.

| Arrival metric (range over the two orders) | 16-token control | Lone 64-token cap |
| --- | ---: | ---: |
| Joint deadline passes | 13/32 | 19/32 |
| Joint deadline goodput | 0.79 requests/s | 1.30 requests/s |
| Drain | 16.44 s | 14.59 s |
| p95 first content | 3.77 s | 2.19 s |
| p95 last content | 5.65 s | 3.38 s |
| Worst inter-content gap | 105.5 ms | 106.0–106.1 ms |
| Logical calls | 286–295 | 316 |
| Physical sub-batches | 648–652 | 475 |

The observed pair matches all prompt token IDs as a multiset, including
against the prior stock trace, and reconciles 342 decode inputs per arm.
The wide arm uses 68 spans above 16 tokens, including 54 full-width spans.
They cover 3,958 prompt positions (59.5%); none shares an offer with other
prefill or decode rows. Per-sequence prefill spans fall from 427 to 241,
and physical sub-batches with prefill fall from 469 to 290. The number of
prompt positions in sub-batches with at most 32 prefill positions falls
from 6,648 to 2,434. The wider arm issues more logical calls but fragments
physical prefill less. The paired runs do not hold the later mix of ready
work fixed.
These receipts are work counts, not device timing or an overhead estimate.
The prior stock endpoint passed 30/32 without tracing. It was not rerun here.

The matched 138-token isolated probe improves from 246 to 99 ms median
first content (three trials each). The short late peer matches its
isolated output in all four probes. It starts about 25 ms after the
640-token request's SSE headers and before that request's first content.
Its first content is 284 ms on control and 289–290 ms on wide; its maximum
inter-content gap is about 50 ms on both. The long request emits
`"[str]\n#"` on control and `"[str]\n"` followed by three backticks on wide.
Neither matches the prior stock suffix of seven spaces. Report the peer
observations, but do not rank the unmatched pairs.

The 3,968-token disconnect probe misses the archived signature on both
arms. The reference is `"\n# --- module: pipeline_stage_"`, eight tokens
with `length`. Control produces `"_r\n# --- module: pipeline_stage"`,
also eight and `length`; wide produces `" configurations"`, two and
`stop`. This one pair shows an early stop on wide, not its cause or a
repeatable rate. The same live peer and retry match the frozen responses.
After observing three active requests and closing one stream, each arm
records one abandon, three completions, no failed requests and zero active
at settle. Each child drains cleanly with 80 more enqueued prompt positions
than the terminal usage, attributable to the disconnected request. That
counts enqueue, not cancellation fence latency.

At driver capacity 16, both arms admit 15 of the 36 burst requests beside
one live decode peer and return 21 structured 503s. All admitted burst
outputs, the live peer and the retry match; both arms settle to zero
active. The six labelled long-QA cases at concurrency two match the
archived signatures on both arms (5/6 exact answers, 96.67% mean F1).
This small QA check does not outweigh the unmatched continuation and
stop behavior.

Keep wide detached. The arrival gain justifies investigating physical
prefill shape, but not selection. Capture exact offers and slot history
in the near-4K case before changing widths or the splitter again. Replay
both partitions against the reference with the same accepted IDs and
separate numerics from retirement. Raw SSE, observer receipts, pins and
offline audits are under
`benchmarks/results/qualification/qwen-external-wide/20261202T033155Z/`.

### Near-4K offer and slot replay

Repeat the overlapping 3,968-token request and disconnect with both child
policies. Record every child command, sampled ID and checked slot removal,
including the preceding short-request history. An independent observer
reconciles the logical rows with the physical `process_ubatch` rows. This
is a correctness probe, not another latency comparison. Also send the raw
prompt twice in isolation to the pinned stock endpoint. The stock receipts
confirm the exact same 3,968 input IDs, with no prefix reuse in either call.

| Execution | Visible continuation (escaped) | Output tokens / finish |
| --- | --- | --- |
| Archived near-4K reference | `"\n# --- module: pipeline_stage_"` | 8 / `length` |
| Observed child, cap 16 | `"_r\n# --- module: pipeline_stage"` | 8 / `length` |
| Observed child, lone cap 64 | `"\n# --- module: pipeline_stage_"` | 8 / `length` |
| Pinned stock HTTP, both solo trials | `" as a single JSON object.\n\nThe"` | 8 / `length` |

The control reproduces its previous text change. The wide capture does
not reproduce the earlier two-token `stop`; that unobserved run remains a
failed gate. The archived text is not the pinned stock answer. In the
captured probe, both child arms preserve the live peer and retry, retire
one disconnected request, and reconcile 80 extra enqueued prompt positions
beyond terminal usage. The target occupies slot 1 on control and slot 2 on
wide. Both offer 62 sixteen-token spans with other rows; the wide arm then
starts lone 64-token spans at position 992.

Replay each full command stream twice through the same child over a local
socket, with no HTTP or scheduler. All four replays preserve all 180
sampled IDs per arm, all slot removals, and the order and exact rows of
all physical sub-batches. This reproduces the disagreement at the first
sample (1650 versus 198) with HTTP timing removed. It does not recreate
the earlier two-token run, whose offers were not captured.

In the pinned non-unified hybrid cache, `split_equal` groups adjacent
slot IDs and extends each group only as far as its shortest row. The
control's 62 mixed target spans all split into `1+15`. On wide the five
three-sequence offers split the target the same way, but when only
slots 0 and 2 remain the other 57 target spans stay at 16. In a clean
child, replay only the target's prefill rows at its captured slot and
logical widths. The 62 and five split boundaries disappear respectively,
and both pick stock's first ID 430. This projection changes peer history
as well as the split; it does not isolate a single kernel. With no peers,
identical IDs in slot 0 still pick 430 at uniform width 16 and 3481 at
uniform width 64. Mixed splitting is a concrete lever, but removing it
cannot by itself guarantee width-invariant numerics.

Keep both width options detached. Replay equal-width physical groups
inside the same accepted mixed offer before changing admission or width
again. Preserve original sample slots and whole-offer failure/retirement;
measure whether the grouping prevents fragmentation and improves
matched endpoint goodput. Use pinned stock and broader long-context
quality for selection, not the archived synthetic text alone. Captured
commands, row receipts, SSE and replay audits are under
`benchmarks/results/qualification/qwen-near4k-replay/20261202T050626Z/`.

### Equal-width groups inside the supervised child

Keep the Rust offer, slots and wire format unchanged. When adjacent
occupied slots have unequal row lengths, the child emits maximal
contiguous equal-width runs in reverse run order, with ascending slots
within each run. The pinned sequential splitter scans forward, so it
cannot join a run to an unequal adjacent slot already passed in the
input. Per-sequence token order is unchanged. The child validates the
original offer, remaps sample indices in the vendor batch, and publishes
one result keyed by the original slots after one vendor call and checked
drain. Equal-width offers are untouched. This is detached physical
lowering, not a second scheduler or width increase.

Four fresh child replays hold the two near-4K command streams fixed with
grouping off and on. All 6,900 prefill and 168 decode inputs, original
sample slots and 13 removals match. With grouping on, the target no longer
splits into `1+15` on any mixed offer (previously 62 at cap 16 and five in
the wide trace). Total physical sub-batches do not change in these
captures: 581 at cap 16 and 342 in the wide trace. The first target ID
becomes stock's 430 in both, from 1650 and 198 respectively. All 172
non-target picks match at cap 16; two change in the wide trace. Replay
feeds old decode IDs after divergence, so this is not free-running stop
parity. Do not combine grouping with the wider cap in the endpoint trial.

On the 2.5 offers/s HTTP schedule without row observers, both arm orders at cap 16
match all 32 frozen response signatures (6,648 prompt / 374 output tokens).
The grouped arm improves the first≤1 s and last≤3 s joint deadline passes
from 13/32 to 15/32 in both orders, or 0.79 to 0.94 goodput requests/s.
Drain moves from 16.45–16.47 s to 15.97–15.98 s, and p95 first content
from 3.75–3.78 s to 3.26–3.28 s. The worst inter-content gap moves from
105.6–106.0 to 104.0–104.2 ms. Physical sub-batches drop from 653 to 640,
with more logical calls (290–295 to 304). The later mixture of ready
work differs, so this is not a fixed-work per-kernel speedup.

Three matched isolated short probes have median first content of 245 ms
on base and 244 ms on grouped. Both 640-token late pairs match across
arms, including the long `"[str]\n#"` text and short peer output. The
late peer waits 282–284 ms on base and 287 ms on grouped. These two
trials per arm do not establish peer latency neutrality.

The real near-4K overlap probe fails stop parity at the same cap 16.
This base process matches the archived eight-token `length` response.
Grouped emits `" as"`, the first visible piece of the stock response,
then stops after two tokens including the stop. It matches neither the
archived response nor stock's eight-token `length` response. There is
no wire observer on this run, so the visible prefix is not proof that
it chose the same token ID. Both arms preserve live peer and retry
signatures, retire one abandoned request, and reconcile 80 prompt
positions enqueued beyond terminal usage. At driver capacity 16 both
admit 15 of 36 alongside a live peer, return 21 structured 503s, and
match the admitted outputs and retry. All six labelled long-QA outputs
match the archived signatures (5/6 exact answers, 96.67% mean F1).

Keep grouping detached. Replaying old decode IDs after a changed first
pick hid the immediate next-token decision. Compare that second sample
with the stock first ID teacher-forced in both paths, and retain a
free-running near-4K trace before another width or grouping change.
Qualification still requires broader content-real quality, matched
endpoint goodput and the supervised path's outstanding lifetime gates.
Source, raw command/shape/SSE records, pins and audits are under
`benchmarks/results/qualification/qwen-equal-width/20261202T055534Z/`.

### Near-4K second-token stop with matched history

Keep cap 16 and record the sampled rows and full logits at the end of
the long prompt. Two live grouped captures emit `" as"` and finish after
two tokens with `stop`: token 430, then the model's end-of-generation
ID 248046. The fresh ungrouped control emits the archived eight-token
`length` response, beginning with ID 198. Replay the first grouped
capture's exact commands, including earlier slot use and removals,
without HTTP. It matches all sampled IDs and both long-request logit
vectors bitwise. The child selects an end token before serialization;
this is not a delivery or stop-mapping error.

Compare the second sample at logical position 3968 with identical prompt
IDs and first token 430 fed to every path. In the two fixed mixed replays,
use the same previously captured offer stream and slot history through
the second sample and change only the target's decode input from 1650 to
430. In the solo control retain its target slot and all width-16 prefill
spans, but remove all peers and prior slot use. The stock-shaped direct
control uses logical calls of 2,048 and 1,920 tokens and physical groups
of seven 512-token spans and a 384-token tail, as seen on pinned stock
HTTP. It chooses the first two stock IDs, without the HTTP sampler.

| Common-history execution | First pick | Second pick | Logit of 248046 minus logit of 264 |
| --- | ---: | ---: | ---: |
| Prior mixed plan, base lowering | 1650 | 248046 | +1.8443 |
| Same plan, equal-width lowering | 430 | 248046 | +0.5934 |
| Isolated width 16 | 430 | 248046 | +0.5934 |
| Isolated stock-shaped control | 430 | 264 | −0.0729 |

Both grouped live runs, the exact replay, the grouped fixed plan and
the isolated width-16 projection match both long-request logit rows
bitwise. Neither peer state, slot reuse nor HTTP timing is necessary for
this early stop. Grouping removes the fragmented computation that
changed the first pick, but the intact width-16 plan itself prefers the
end token on the shared history. This probe does not isolate a responsible
operator or separate context reservation geometry from physical prefill
width in the stock-shaped comparison.

Do not suppress the end token or tune the splitter against this prompt.
Use stock-shaped prefill as a numerical control when qualifying candidate
physical widths at fixed context geometry. Require matched live stops and
content-real long-context quality before measuring the deadline benefit
with peers. Both detached variants stay unselected. Full logits, wire and
physical receipts, SSE ledgers and replays are under
`benchmarks/results/qualification/qwen-second-token/20261202T063540Z/`.

### Physical width at fixed context geometry

Hold the artifact, slot, FP16 cache, four 4,096-token sequence capacities,
2,048-token vendor batch limit and 512-token sub-batch limit fixed. Run
isolated prefill at widths 16, 32, 64, 128, 256 and 512, and compare to
stock-shaped logical calls of 2,048 and 1,920. Reconcile every physical
row's token ID, position and sample flag. For the near-4K fixture, sample
once at the end of the 3,968 inputs and once with first token 430 forced.
Retire the sequence and run free generation separately (cap eight).

| Physical width | First pick | Second pick after 430 | Free-running output / finish |
| --- | ---: | ---: | --- |
| 16 | 430 | 248046 | 2 / `stop` |
| 32 | 1243 | 248046 | 8 / `length` |
| 64 | 3481 | 248046 | 3 / `stop` |
| 128 | 34356 | 248046 | 8 / `length` |
| 256 | 1243 | 248046 | 2 / `stop` |
| 512 | 430 | 264 | 8 / `length` |
| Stock shape (repeat agrees) | 430 | 264 | 8 / `length` |

The second-pick column holds history fixed; the free run does not. Widths
32 and 128 reach eight on different continuations. Width 512 matches
both complete stock logit vectors bitwise and all eight emitted IDs. It
submits eight logical calls instead of two, but both produce the same
ordered physical spans: seven at 512 and a 384-token tail. At widths 16
and 128, reducing the reserved vendor batch/sub-batch limits to 128/128
leaves both logit vectors and the free response identical to their
same-width controls. Physical width is sufficient to change the tested
outcome without a context-geometry change. This does not identify the
responsible kernel or establish invariance at other widths and shapes.

On six labelled prompts of 1,061–2,880 tokens, the stock-shaped rows
match the six archived output signatures (5/6 exact answers, 96.67% mean
F1). Widths 16, 32, 128, 256 and 512 also match all six token sequences,
usage and finish reasons. Width 64 changes one answer from `tree growth
stages` to `tree growth stages within different parts of the forest`,
F1 0.8→0.4, while still stopping. The near-4K case finds substantial stop
drift even where all six QA outputs match. Neither screen is a general
quality guarantee.

Take physical 512 forward as the stock-shape control under the Rust
owner, not as a selected width or blanket 512-token offer cap. Preserve
actual span boundaries and measure live-peer gaps, readiness memory,
retirement and matched deadline goodput before selection. The measured
vendor compute-buffer allocation is 529.02 MiB at the stock geometry
and 132.26 MiB at 128/128; neither figure is peak or total residency.
No HTTP timing or default change in this probe. Sources, row receipts,
logits and decoded cases are under
`benchmarks/results/qualification/qwen-fixed-geometry/20261202T071047Z/`.

### Stock-shaped prefill through the HTTP owner at 225 W

The detached `stock512` child uses vendor geometry 2048/512. The Rust
owner offers separate prefill with the same 512-token width when idle
or aged, plus the exact final tail. Aging after eight decode-only offers
bounds scheduling in steps, not elapsed time. The child checks its
geometry at startup and faults rather than committing a split singleton
prefill. The `legacy16` control retains mixed width-16 prefill and
128/128 geometry. This two-arm trace changes both geometry and policy;
it is not an ablation or an endpoint performance ranking.

At the 225 W cap, the live near-4K probe executes all 3,968 exact prompt
IDs in eight physical sub-batches: seven at 512 and one at 384. A live
decode peer continues during the prompt. The eight output tokens and
`length` finish match the pinned stock HTTP signature; the legacy arm
also reaches eight but differs in text. The 640-ID late-peer probe also
matches the pinned stock continuation (`[str]` then newline and seven
spaces), whereas `legacy16` ends with `#`. The 138-token response, the
overlapping peer, and the recovery request match across arms. Both arms
retire 13 requests, with one abandon and zero active at final settlement.
There are 64 prompt positions of excess traced work beyond completed
usage on `legacy16`, and none on `stock512`; the latter does not exercise
retirement after a canceled prefill has reached the device.

The phase captures 511 logical calls and 581 physical sub-batches on
`legacy16`, versus 189 and 189 on `stock512`, with 168 decode input
positions on both. These counts include the other probe requests and
the unequal canceled work. Ready GPU memory samples are 16,974 and
17,370 MiB respectively (not peak or charged residency). The traced
maximum gap on the overlapping peer grows from 62 to 287 ms. Treat that
as a reason to rerun an uninstrumented, matched peer comparison, not a
latency claim.

### Matched arrivals at 225 W, first order

One uninstrumented run per arm, in table order, on the same four-slot
Qwen GGUF workload at 2.5 scheduled requests/s. Prompts range from 121 to
569 tokens; completions range from 3 to 64. Every arm matches all 32
frozen text, usage and finish signatures (6,648 input, 374 output; 21/32
exact answers, 85.25% mean F1). No refusals or failures. The child
settles 342 decode input positions and retires all 32 requests per arm.
Deadlines are first content ≤1 s and last content ≤3 s from scheduled
arrival; goodput divides joint passes by the full trace window.

| Arm | Joint passes | Goodput (req/s) | Window (s) | p95 first / last (ms) | Child sub-batches | Ready compute (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy mixed 16, 128/128 | 10/32 | 0.520 | 19.22 | 6,088 / 7,856 | 687 | 16,974 |
| Mixed 16, 2048/512 | 9/32 | 0.467 | 19.26 | 6,095 / 7,713 | 700 | 17,370 |
| Separate 16, 2048/512 | 6/32 | 0.292 | 20.57 | 7,841 / 7,970 | 769 | 17,370 |
| Stock-shaped separate 512, 2048/512 | 32/32 | 2.505 | 12.77 | 503 / 2,374 | 302 | 17,370 |
| Stock llama.cpp, 2048/512 | 30/32 | 2.350 | 12.77 | 257 / 3,599 | — | 16,990 |

Changing reservation geometry without changing width and separating
prefill at width 16 do not improve joint passes. Widening separate
prefill at the same geometry cuts physical work from 769 to 302
sub-batches. The 15 split offers in `stock512` are decode-only; prompt
offers cannot settle split. Stock512 and stock drain in nearly identical
time. Stock has faster p95 first content; its two deadline misses are
both 64-token completions with late last content (3.60 s and 3.78 s).
Stock512's advantage here is meeting those two deadlines, not increasing
completion throughput. Pooled p95 inter-content gap is 47 ms on
`stock512` vs 160 ms on stock, which does not resolve the long-prompt
peer gap seen in the shape probe. Ready memory is a point sample, not
peak residency.

The 225 W comparison has one arm order only. Do not combine it with
runs at other power limits. Raw and audited evidence for the shape and
arrival phases is in
`benchmarks/results/qualification/qwen-stock-shape/20261202T075126Z/`.

### Matched arrivals at 450 W, both orders

After the device returned to its 450 W cap, rerun the same matrix in
both orders. Compare only within this cap. Each arm in each order
matches all 32 frozen signatures, 6,648 input and 374 output tokens. No
refusals or failures; each child settles 342 decode inputs and retires
all 32 requests. Ranges below span the two orders, not confidence
intervals.

| Arm | Joint passes (each order) | Goodput (req/s) | Window (s) | p95 first / last (ms) | Child sub-batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy mixed 16, 128/128 | 13/32 | 0.790–0.794 | 16.37–16.45 | 3,658–3,725 / 5,512–5,561 | 642–654 |
| Mixed 16, 2048/512 | 13/32 | 0.792–0.793 | 16.39–16.42 | 3,726–3,757 / 5,606–5,636 | 652–653 |
| Separate 16, 2048/512 | 10/32 | 0.530–0.531 | 18.82–18.86 | 6,265–6,287 / 6,399–6,442 | 769 |
| Stock-shaped separate 512, 2048/512 | 32/32 | 2.519–2.520 | 12.70 | 290–291 / 1,872–1,876 | 312 |
| Stock llama.cpp, 2048/512 | 31/32 | 2.438–2.443 | 12.69–12.71 | 163–164 / 2,941–2,942 | — |

The stock-shaped child closes the deadline gap to stock on this short
trace. It still has slower p95 first content but lower p95 last
content. The one stock miss is the same 64-token request in both runs;
it exceeds the 3 s last-content objective by 1–3 ms. Drain is effectively
tied. Do not read the resulting 32/32 vs 31/32 as a general goodput win.
Ready compute is 17,370 vs 16,990 MiB (child vs stock, not peak).
The arrival trace does not exercise long-prompt peer interference or
overload recovery.

### Peer latency, quality, and pressure at 450 W

A separate uninstrumented A/B runs the legacy child then the stock-shaped
child, not the stock HTTP server. Stock512 again matches the pinned
near-4K response (eight tokens, `length`) with a live peer, and the
640-token late-peer probe recovers the pinned stock text. Legacy16
changes the text on both prompts. Both arms preserve the peer and retry
signatures. Six labelled long-QA cases at concurrency two match their
frozen outputs, with five exact answers and 96.67% mean F1 on each arm.

| Existing or late peer | Legacy16 | Stock512 |
| --- | ---: | ---: |
| Solo 64-token stream, max content gap | 22 ms | 22 ms |
| Late peer behind 640-token prompt, first content (two trials) | 283–293 ms | 288–291 ms |
| Stream overlapping near-4K prefill, p95 / max gap | 50.5 / 53.6 ms | 163.7 / 165.4 ms |
| Stream during 36-request overload burst, p95 / max gap | 55 / 57 ms | 102 / 103 ms |

All 63 intervals in each long stream were observed. With near-4K
prefill, `stock512` has seven gaps over 100 ms; legacy has none. The
worst gap in both arms falls between arrival of the near-4K request and
its first content. This confirms the earlier peer-latency warning
without a shape observer. It does not identify what fraction is kernel
execution or prove the spans were non-preemptible. The overload burst
returns 21 driver-capacity 503s and completes 15 in both arms. Each live
peer completes with the expected output, and the retry works after
active work drains. Each child retires 36 requests with zero faults.
Legacy executes 80 more prefill positions than finished usage; `stock512`
executes none beyond completed usage. Its disconnect test therefore
still does not establish retirement after prefill submission.

**Do not promote stock512.** At matched outputs and acceptable overload
outcomes, the longer existing-peer gaps fail the non-regression goal.
Preserve the proven near-4K shape/stop signature; do not mask it with
stop policy. Post-submit cancellation and device fault/recovery remain
separate gates. Evidence for both-order arrivals and this peer A/B is in
`benchmarks/results/qualification/qwen-stock-shape/20261202T164840Z-450w/`.

### Stock HTTP peer comparison and host scopes at 450 W

Compare fresh stock llama.cpp and `stock512` without an observer, then
reverse engine order with the physical row observer enabled. Each arm
runs one solo 303-ID peer, one solo 3,968-ID prompt, then three pairs
that send the same long prompt after the peer's first visible content.
Each peer emits the same 64-token signature; each long prompt emits
eight tokens with `length`. Both solo long outputs match the pinned
stock text. In all six stock overlap trials, the long output instead
starts `Config:`. All six `stock512` overlaps preserve the solo output.
Prompt IDs, token counts and stops are matched, but text is not: do not
rank these as equivalent endpoint performance.

| Untraced overlapping pair (three trials per arm) | Stock llama.cpp | Stock512 |
| --- | ---: | ---: |
| Existing peer gap p95 | 22.4–22.5 ms | 163.1–163.3 ms |
| Existing peer max gap | 586.1–586.8 ms | 165.1–166.1 ms |
| Gaps over 100 ms, per peer | 2 | 7 |
| Long prompt first content | 1.180 s | 2.374–2.376 s |

The stock trace shows two vendor calls. Each starts with one long
prefill position paired with one peer decode position in a two-row
physical group. Long prompt positions across physical groups are
`1+512+512+512+510` and `1+512+512+512+384`. Each of the two long
peer gaps overlaps one of those calls; the larger gap contains about
524 ms of the first host call. `stock512` keeps the solo `7×512+384`
layout across all overlaps and separates peer decode. Each of the seven
large peer gaps overlaps a different prompt call; the largest overlaps
83 ms of host call time. These scopes are not CUDA kernel times or fence
measurements. The observed scheduling trades fewer, much longer stock
pauses for more frequent, shorter pauses; a pooled p95 alone misses
that trade-off. The 450 W legacy-child non-regression failure still
stands. Keep the pilot detached and preserve both gap measures and
per-request output in any follow-up.

The initial all-call audit rejected one stock two-row startup call.
The corrected audit verifies its exact shape and timestamp before the
first HTTP send, retains it unmeasured, and accounts for every later
call against the requests; no device rerun. Evidence is in
`benchmarks/results/qualification/qwen-stock-shape/peer-attribution-450w/`.

### Child settlement timing at 450 W

Use the same stock512 workload and Rust parent with a detached child
that records timestamps in a bounded buffer. Compare the same helper
with the receipt off and on; neither arm loads the shape observer. No
wire, submission, or fence change. Both arms preserve all eight frozen
request signatures. Across three overlapped pairs per arm, worst peer
gaps are 166.1–166.3 ms without the receipt and 164.7–165.8 ms with it.
Do not infer a speedup from that small between-arm difference.

| Host interval | Range over 21 full-width prompt spans |
| --- | ---: |
| Prefill inside `llama_decode` | 80.97–83.05 ms |
| Prefill inside explicit `cuCtxSynchronize` | 57.44–61.41 ms |
| Prefill fence return to child reply written | 0.003–0.007 ms |
| Child reply written to its next peer command read | 0.046–0.318 ms |
| Peer `llama_decode` return to visible content | 19.80–20.25 ms |
| Peer inside explicit `cuCtxSynchronize` | 19.47–19.51 ms |

The explicit completion wait explains essentially all of the previously
unassigned interval after prefill vendor return on this fixture. The
next peer's wait explains most of its own return-to-content interval.
The data do not identify CUDA kernels or indicate that synchronization
is redundant: its duration can be outstanding device work. Child
IPC and the next offer boundary are not the main delay here. Do not
remove the completion barrier to make this measurement look faster;
preserve settlement and the tested physical spans while evaluating any
future work overlap. Evidence is in
`benchmarks/results/qualification/qwen-stock-shape/settlement-receipts-450w/`.

### Disconnect after prefill submission at 450 W

Earlier peer runs disconnected before stock512 submitted a span. In a
fresh isolated stock512 run, a client sends the same 3,968-ID prompt and
waits for the complete first 512-row vendor receipt before closing its
socket. The receipt establishes returned submission, not a context
fence. The socket closes 1.79 ms after vendor return. No further span
or sample is observed for that request; the public ledger records one
abandonment and no completion or usage.

The active request count reaches zero in the first observed snapshot,
0.34 ms after close. The following request's first vendor call starts
55.7 ms after that snapshot. The count is logical accounting, not proof
of immediate CUDA retirement. The retry starts at position zero on the
same physical slot and returns the pinned eight-token `length` response.
The child accounts for 512 canceled and 3,968 completed prefill positions,
seven decode inputs, two retirements and all 16 calls settled. It drains
and exits cleanly. This isolated probe does not qualify saturation,
concurrent retirement, arbitrary injected CUDA faults or device
replacement. The peer gap still blocks promotion. Evidence is in
`benchmarks/results/qualification/qwen-stock-shape/cancel-after-submit-450w/`.
