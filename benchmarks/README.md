# Ribn benchmark methodology

Benchmarking is part of the architecture, not a release-time exercise. Headline Ribn claims must be reproducible against current incumbents on matched hardware, model, precision, workload, and endpoint semantics.

## Load generators

Use three complementary surfaces:

1. **AIPerf** as the primary backend-neutral online load generator for OpenAI-compatible endpoints. It supports request/concurrency control, arrival-pattern sweeps, latency/throughput/goodput analysis, raw exports, server/GPU telemetry, custom datasets, trace replay, and multimodal endpoints.
2. **vLLM `bench serve`** as an incumbent-native cross-check for vLLM and OpenAI-compatible serving behavior.
3. **SGLang `sglang.benchmark.serving`** as an incumbent-native cross-check for SGLang and OpenAI-compatible serving behavior.

Do not rely on one benchmark client for all conclusions. If the neutral and incumbent-native tools materially disagree, investigate before publishing a comparison.
Include [mistral.rs](https://github.com/EricLBuehler/mistral.rs) when evaluating the
Rust-native engine proposition; it is an existing engine/server, not merely a tensor
framework. Confirm support and pin its deployed configuration like other incumbents.

Current references:

- https://docs.nvidia.com/aiperf/
- https://docs.vllm.ai/en/latest/cli/bench/serve/
- https://github.com/sgl-project/sglang/blob/main/docs/developer_guide/benchmark_and_profiling.md

## Python environments

Ribn's Rust crates, CLI and HTTP server do not require Python. HTTP clients use the
[serving protocol](../docs/serving.md), not a Ribn Python package, so a client's Python
version is independent of the tools below.

The standalone endpoint runner, result validators, NumPy-only analyzers and boundary
checker support **CPython 3.11–3.15**, using the latest patch of each minor release.
Use the latest stable Python for new environments. CI tests every supported minor;
its primary `3.x` target tracks the latest stable release, not prereleases. Python
3.11 provides the required standard-library `tomllib`; it is also the oldest
[upstream-maintained release](https://devguide.python.org/versions/). Review the
support floor at upstream end of life and qualify new stable minors as they arrive.

Install NumPy-dependent host tools and their unit tests from
[`requirements-host.txt`](requirements-host.txt). NumPy 2.5 requires Python 3.12+;
the requirements select NumPy 2.4.6 on Python 3.11 rather than forcing users to
upgrade their interpreter. The endpoint runner and boundary checker need only the
standard library. See [host verification](#host-verification) for setup and checks.

Model captures and Torch-based component probes retain the Python and dependency
pins of their qualified reference environments. AIPerf runs as a separate executable
in its own pinned environment. These restrictions do not set the support range for
Ribn's host tools or HTTP clients. Free-threaded builds and alternative Python
implementations are not currently qualified.

## Reproducibility rules

Every recorded run must capture at least:

- Ribn/incumbent name, version, and commit/container digest;
- exact model and revision;
- tokenizer and revision;
- dtype/quantization and any model transformation;
- device model, VRAM, driver, CUDA/runtime versions, clocks/power policy when relevant;
- server command/config and environment variables;
- benchmark-client version and exact command/config;
- endpoint type and streaming behavior;
- warmup method;
- input/output length distribution or dataset identity;
- request-rate/concurrency/arrival pattern and seed;
- sampling parameters and EOS behavior;
- benchmark duration/request count;
- any SLO/goodput thresholds;
- raw result artifacts and server logs sufficient to reproduce anomalies.

Do not compare results produced with materially different semantic settings merely because the nominal model name is the same.

## Metrics

Minimum online serving metrics:

- time to first token (TTFT), including p50/p95/p99;
- inter-token latency / time per output token (ITL/TPOT), including tails;
- end-to-end request latency;
- request throughput;
- output-token throughput;
- total-token throughput where meaningful;
- goodput under explicit TTFT/ITL/E2E SLOs;
- error/cancellation rate;
- server CPU utilization and RSS;
- GPU utilization, memory use, and relevant device telemetry;
- scheduler/host overhead when Ribn instrumentation can separate it;
- cold and warm startup time for startup comparisons.

Throughput without latency/SLO context is not sufficient for a serving claim.
Report freshly computed input tokens separately from cache hits; reused tokens are not
new device work. For multi-turn/branching workloads, also measure completed jobs per
device and job-latency distributions under declared objectives. Keep tool delays,
prefix identity, compaction and branch/join structure in client-side replay; the engine
is not an agent orchestrator. Structural synthetic replay does not establish speculative
acceptance, MoE routing or output quality; use content-real cases for those comparisons.
The [target design's research basis](../docs/inference-engine-design.md#research-basis)
records the primary sources and their scope.

### Host scheduler scaling

```sh
cargo test --locked --release -p ribn-core --test core_invariants host_dispatch -- --ignored --nocapture
```

Compare identical release builds on an idle host. Each case reports the median
of nine runs of 256 decode steps after untimed prompt settlement. Requests
have distinct namespaces; batch sizes 1, 16 and 128 exercise 16- and
2,048-token histories. Timing includes planning, synthetic one-token
receipts, completion and disposal. It excludes the model, GPU, adapters
and request teardown. Do not interpret it as serving throughput.

## Qualification evidence

Raw qualification artifacts on each host live in the canonical checkout under
`benchmarks/results/qualification/`, ignored by Git. Historical
`~/ribn-qualification/...` paths, including their absolute home-directory forms,
map to the same suffix beneath that directory. Desktop lifecycle/prefill directories
and loose profiling receipts are retained under `benchmarks/results/legacy-desktop/`
with their original names. Historical receipts and manifests retain their original
path strings.

- [Runtime contract](runtime-contract.md) — runtime, driver and text-facade device gates.
- [Encoder qualification](encoder-qualification.md) — BERT encoder numerical parity with an
  independent Hugging Face reference.
- [Glimmer numerical and endpoint gates](glimmer-reference.md) and [single-lane chat baseline](glimmer-serving.md) against ordinary and speculative NInfer; [mixed chat arrivals](glimmer-serving.md#mixed-chat-arrivals) and [Rust replay with cancellation](glimmer-serving.md#direct-chat-replay-and-cancellation); [HTTP disconnects and sampled VRAM](glimmer-serving.md#http-disconnects-and-sampled-vram).
- [Qwen4 qualification](qwen4-qualification.md) — packed GGUF reference checks, CUDA decoder, literal processor, [single-turn chat](qwen4-qualification.md#single-turn-chat), [dense continuation](qwen4-qualification.md#dense-continuation), [sparse transition](qwen4-qualification.md#sparse-transition), [two-lane decode](qwen4-qualification.md#two-lane-serving-engine), [HTTP timing](qwen4-qualification.md#short-endpoint-control) and [mixed load and recovery](qwen4-qualification.md#mixed-load-and-chunk-stability).
- [Qwen3.8 prefill qualification](qwen-prefill-qualification.md) — qualified artifact and retained CUDA experiments.
- [Runtime alignment](runtime-alignment/README.md) — host and CUDA frontend overhead.
- [Loader memory](loader-memory/README.md) — sharded BERT host-loading peak and bit preservation.
- [Gemma 4 reference](gemma4-reference/README.md) — pinned E4B CPU numerical inputs/tensors
  and staged native decoder qualification.
- [Gemma 4 CUDA serving](gemma4-cuda-serving.md) — matched planned arrivals, joint latency objectives and paired answer checks against vLLM and SGLang.
- [Gemma 4 CUDA baseline](gemma4-cuda-baseline.md) — same-artifact native/stock/prepared
  direct-call and bounded loopback serving diagnostics; not quality-equivalent competitive
  acceptance or a task-quality result.

## Unqualified historical tools

Do not use `incumbent-serving-bench.py` or the custom `incumbent-qwen38/*stream_bench.py`
clients for new competitive claims. They can count requested tokens or content events
rather than authoritative generated tokens, and do not consistently reject incomplete
or error-only streams. Their historical outputs are not retroactively validated by a
successful process exit. Use the neutral/native clients above and inspect terminal
outcomes and actual usage.

`run-qwen-serving-sweep.sh` resolves the executable from Cargo's build messages,
including custom `CARGO_TARGET_DIR` and target configuration. Build failure prevents
execution. Native diagnostics remain separate from matched HTTP/EOS-enabled comparisons.

**Do not run `quality-probes/probe.py` on an ordinary host.** It evaluates/executes
model-produced Python without isolation; subprocess timeouts are not a sandbox. Its
marker-based code checks are not an independent task-quality gate. It is retained as
historical experiment source, not a qualified evaluation tool.

## Initial workload matrix

Start with deterministic synthetic workloads because they isolate engine behavior, then add realistic traces/datasets.

| Workload | Purpose |
|---|---|
| batch-1 / low concurrency | decode latency and host overhead floor |
| short 256 -> 128 | interactive short chat |
| balanced 1k -> 256 | general serving baseline |
| prefill-heavy 4k -> 128 | prompt processing pressure |
| decode-heavy 256 -> 1k | long generation / reasoning pressure |
| long-context 8k+ -> 256 | KV/state and chunked-prefill behavior |
| mixed lengths | scheduler robustness under heterogeneity |
| repeated shared prefix | prefix-cache/reuse behavior |
| multi-turn continuation / branching with tool delays | retained-cache economics and job-level latency/throughput |
| request-rate sweep | saturation curve and goodput frontier |
| concurrency sweep | queueing and scheduling behavior |

Add modality-, MoE-, speculation- and distribution-specific cases when the corresponding
capability exists. Client-side text trace replay does not require an engine stage graph,
agent runtime or prefix cache; with reuse disabled it establishes the no-cache baseline.

### Agent-session workload qualification

Status: acceptance methodology, not an implemented closed-loop runner. The current
`endpoint.py` fixed-schedule path supports finite single-turn text traces only;
precomputed timestamps and growing prompts do not establish causal session progress
or completed-job metrics.

Keep open-loop arrivals for saturation/fairness and add independent **closed-loop**
replays for agent progress. A sequential session's next request follows the prior
terminal response plus the recorded tool/user delay; preserve planned arrivals
rather than hiding generator lag. Include concurrent sibling/subagent branches,
cache-unfriendly prompt edits or compaction, cancellation, restart and failures.
Shared session identity does not imply equal prompts or serialized requests.
Pair long-idle exact-prefix returns with recently accessed histories replaced by
compaction, and retain active versus finished branch structure where available.
Add shifts in the mix of prefill-heavy and decode-heavy work rather than measuring
only a stationary blend. Compare policies on the same recorded cases; these patterns
must not be selected after observing which policy wins.

Use at least two cohorts: long, growing-context coding (state capacity and
tool-delay retention) and shared-system-prompt workflows (cross-session reuse).
The ~100k input/~500 output token Modal Kimi workload is a vendor example, not
a Ribn default or a reason to exceed the qualified model context. Scale controlled
traces to available hardware and add real long-context traces only after device
qualification. Treat MLPerf Agentic Inference as a version-pinned methodology
reference, not an automatic certification of current results.

A replay manifest should pin model/processor/tokenizer/adapter snapshot,
sampling/stop behavior, optional session/parent IDs, request dependencies and
timing, length distributions, prefix identity/isolation and whether future turns
come from recorded text or actual prior model output. Where justified and
authorized, retain exact output token IDs for speculation studies; decoded and
re-tokenized strings are not equivalent. Do not collect private prompts,
responses or token IDs by default. Content-free hashed/structural replay may
test scheduling and cache patterns but cannot establish speculative acceptance,
model quality, or actual agent task success.

Report both:

- **Request/replica:** TTFT/ITL/E2E tails, interactive decode rate, computed
  versus valid reused prompt tokens by tier, admission/queue delay, physical
  device/host peak and residency, transfer/replay costs, rejections/cancellation.
- **Session/deployment:** inference wait separately from tool idle, completed
  job latency and jobs/device-time, per-session fairness, interactivity versus
  aggregate SLO goodput, cache-miss penalties and restart/scale-out tails.

When distributed serving exists, compare random, load-only, session-affinity
and cache-plus-load routing on identical inputs/hardware. Include overlapping
requests sharing a session hint, skewed context sizes, cache churn, scale-up and
stale/unavailable cache metadata. Require task-level quality checks for lossy
state or draft changes; trace-level replay alone is not an accuracy gate.
See the [conditional target](../docs/inference-engine-design.md#multi-replica-inference-placement-conditional)
and [delivery criteria](../docs/roadmap.md#conditional-multi-replica-placement).

## Native Qwen serving sweep

The Qwen-owned `qwen_serving_bench` example exercises the production AR engine with
the pinned Qwen GGUF path. It replaces the legacy core-runtime harness; historical
measurements do not qualify the migrated harness or imply directly comparable timing:

```text
ENGINE_QWEN_GGUF=/path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  bash benchmarks/run-qwen-serving-sweep.sh
```

Defaults are 32 output tokens at concurrency 1, 2, 4, and 8. Override them with `TOKENS` and `CONCURRENCIES`, for example:

```text
TOKENS=64 CONCURRENCIES="1 4 8" \
  ENGINE_QWEN_GGUF=/path/to/model.gguf \
  bash benchmarks/run-qwen-serving-sweep.sh
```

The script builds `engine-qwen`'s example and records revision, environment and one
raw log per concurrency under `benchmarks/results/`. Compatible multi-row decode uses
backend batch lanes; mixed/single rows stay per-row. Explicit `--gemv=scalar|warp|int-dot`,
`--prefill-chunk`, fixture prompts and six divergence probes remain available.
Preparation timing now includes loading/staging/kernels; execution timing includes
AR admission and event observation. The effective batch-token limit is printed.
This fixed-arrival sweep is not representative online serving evidence. Only the
separately documented [device cases](runtime-contract.md#mixed-arrival-native-qwen-gate)
are qualified; neither old timings nor a smoke trace qualify the complete sweep matrix.

### Planned-arrival endpoint diagnostic

The [Gemma/llama.cpp Metal replay](gemma4-metal-baseline.md#planned-arrival-gemma-e4b-bf16-versus-llamacpp-2026-12-01)
uses [`endpoint_arrivals.py`](endpoint_arrivals.py) to schedule offers and
record request clocks in one process. Each offer runs once, waits in the
bounded client queue, or is counted as a client refusal. Neither client
waiting nor failed attempts disappear from the declared-arrival denominator.
Planned latency includes time spent waiting before HTTP dispatch. This
loopback diagnostic is separate from the AIPerf export audit and does not
change the scope of AIPerf's clock claims.

For a finite server-side overload wave, set the client worker count to the
number of offers and the client queue to zero. Use
[`endpoint_overload.py`](endpoint_overload.py) to record HTTP send, headers,
SSE frames and retirement; verify that every offer actually sent its request
before interpreting server behavior. The audit separates structured HTTP 503s,
verified completions, deliberate disconnects on first content, and failures.
A valid completion may still differ from the frozen reference. Keep that
quality result separate from transport success. Check server counters and
idle gauges separately: a client disconnect is not proof of model retirement.
Compare drain only across equal work; keep shed requests in the denominator
for deadline goodput.

### Mixed-arrival native traces

Replay a finite open-loop workload through the same AR engine:

```sh
WORKLOAD=benchmarks/workloads/qwen-mixed-arrivals.json \
QUEUED_REQUESTS=4 CONCURRENCIES="1 2 4" \
CONTINUATION_CAPACITY_BYTES=524288000 \
TTFT_SLO_MS=5000 ITL_SLO_MS=200 E2E_SLO_MS=10000 \
ENGINE_QWEN_GGUF=/path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
bash benchmarks/run-qwen-serving-sweep.sh
```

Trace mode defaults to the qualified warp GEMV and production same-sequence prefill
chunking; the old burst sweep retains its scalar-script/serial-prefill baseline.
The example accepts `--prefill-chunk=off` for a serial comparison.
`--grouped-decode` opts into the experimental compatible-row subgroup candidate;
bounded device gates passed, but the mixed trace showed no measurable benefit and
failed-drain qualification remains open. Omit it for the default whole-batch policy.
JSON records the choice; it does not enable paging or change admission.

A workload is a JSON array. Each row specifies a nondecreasing `arrival_ms`,
positive `output_tokens`, a `prompt_fixture` path relative to the workload file,
and optional `prompt_tokens` selecting a nonempty fixture prefix. Fixture files use
the three-line artifact/prompt/reference format in
[`crates/qwen/tests/fixtures`](https://github.com/nijaru/ribn/blob/a59be8ee929151acfcbba2c0d2c1ac1e601e4f33/crates/qwen/tests/fixtures/README.md).
The trace supplies request lengths; do not combine it with burst prompt/token flags.

`--concurrency` bounds active requests; `--queue-capacity` bounds additional requests
(default zero). `--continuation-capacity-bytes` optionally constrains the model's private
continuation authority. Rejected arrivals are counted, never delayed or retried.
TTFT and E2E start at the **planned arrival**, so host dispatch lateness is included
rather than erased; submit-lag statistics expose that lateness. A blocking engine step
can delay actual submission, so this is not an independent network load generator.
ITL measures successive host-observed token events. Successful-request distributions
report nearest-rank p50/p95/p99; failures and rejections are separate. SLO goodput counts
completed requests satisfying every supplied TTFT, maximum-ITL and E2E threshold.
A one-token request has no ITL interval.

The script writes JSON with configuration, workload and per-request outcomes alongside
raw logs and environment metadata. Direct invocation uses `--workload=PATH`,
`--result-json=PATH` (a new file, never overwriting inputs/results) and optional
`--ttft-slo-ms`, `--itl-slo-ms`, `--e2e-slo-ms`.
Inputs are preloaded; model load and client-bookkeeping initialization are outside the
arrival timeline. There is no execution warmup. Reservation capacity and device-free
snapshots are **not** a measured physical peak.

Direct example invocation also accepts `--dispatch-diagnostics` (off by default).
It prints a bounded snapshot to stderr, including on measurement/shutdown failure;
trace JSON includes it under `dispatch_diagnostics`, or `null` when disabled. Rust
callers can enable the same observer with `QwenCuda::observe_dispatch()` before
moving the executor into an engine. The observer retains counters, not device state.

The snapshot separates submitted backend rows/tokens from fully enqueued model-step
work: decode lane calls by width (index 1 is scalar decode), same-sequence prefill
chunks and row-wise fallback reasons. Grouped-policy selection does not imply a
physical group was formed. Work/route totals exclude failed submissions, which may
have launched partial work; `enqueue_failures` preserves that limitation. Successful
enqueue is not device completion, logical output usage or numerical acceptance.

`host_submit_nanos` covers routing, enqueue and completion-event recording, including
failed cleanup, but excludes initial validation and diagnostic publication. It is
not device time, host/device idle time or a sum of per-row durations. Counters saturate;
publication uses one fixed-size snapshot per observed attempt, with no per-step log.
[Bounded device probes](runtime-contract.md#bounded-device-mapping-and-trace-2026-10-16-7d99af9)
now cover specific lane/chunk histories; broad instrumentation overhead remains unqualified.
Keep observation settings matched across performance comparisons. Device phase costs,
queue age and physical-memory peaks still need separate instrumentation/qualification;
these native diagnostics are not exposed by the HTTP endpoint.

The checked-in eight-request trace is a heterogeneous smoke workload, not steady-state
traffic or competitive evidence. It excludes HTTP and tokenization. Use matched endpoint
load generators above for serving comparisons. Its initial device evidence and the
heterogeneous-capacity regression are in the [runtime contract](runtime-contract.md#mixed-arrival-native-qwen-gate).
The [qualified capacity-independent decode lane](runtime-contract.md#heterogeneous-capacity-decode-2026-10-16)
now batches whole decode offers of two through eight rows with matching KV model layout,
even when capacities/positions differ. Each request retains its own allocation; no
continuation padding is introduced. Mixed prefill/decode and larger offers still use
their existing fallbacks. The v0 diagnostics reason `incompatible_kv` replaces
`nonuniform_kv`; historical snapshots retain their original keys.

The 2026-10-07 subgroup comparison used three `33a6f4a` baseline runs followed by three
`ea9e5bf` runs with `--grouped-decode`, otherwise identical flags including
`--print-tokens`. At four active/four queued requests and 500 MiB continuation capacity,
median throughput was 13.735 versus 13.736 tok/s; TTFT/ITL/E2E p95 were effectively
unchanged and both earned zero goodput at 5000/200/10000 ms objectives. All runs completed
8 requests/136 tokens without rejection or failure; every request's tokens matched.
This is **no measurable improvement**, not competitive evidence or an isolated bottleneck.
The [six-run CSV](qwen-trace/2026-10-07-grouped-comparison.csv) and median-throughput
[baseline](qwen-trace/2026-10-07-grouped-baseline.json)/[candidate](qwen-trace/2026-10-07-grouped-candidate.json)
JSON preserve outcomes and configuration. Runs were process-cold, not filesystem-cache-cold,
without warmup, on RTX 4090/driver 615.71.09/Rust 1.98.0. Pre/post-load free-memory
snapshots were identical; they are not peak-memory evidence. Use separate Cargo target
directories for compared worktrees: shared example paths can be overwritten while
another worktree's fingerprints still report fresh.

## Qwen multi-token prefill gate

Before selecting the experimental same-sequence Qwen prefill path in serving, follow
[`qwen-prefill-qualification.md`](qwen-prefill-qualification.md). It records the
four-layer diagnostic and full 64-layer ignored parity gates plus a matched serial
versus chunk-size 2/4/8 timing matrix for the RTX 4090. The qualified scope and selected default are recorded there; new geometry or variants
need their own device gates. CPU CI and CUDA-feature compilation are not performance
or numerical evidence.

## Mixed planned-arrival scoring

Use [`endpoint_arrivals.verify_by_class`](endpoint_arrivals.py) to score a
single open-loop ledger with different first- and last-content deadlines
per workload class. Freeze one class per offer ID and one pair of positive
millisecond limits per class before dispatch. Supply the same audited
response parser as for `verify`. Include every scheduled offer, even a
client refusal. Completed deadline misses, failed attempts and refusals are
disjoint. Each class contributes passes divided by the **whole** run window
through final retirement, not its isolated service rate. Report per-class
pass fractions alongside aggregate goodput. These two deadlines alone do
not qualify quality, stream stalls or sustainable capacity. Keep this
planned clock distinct from AIPerf's issued-request clocks.

### Gemma QA mixed sweep

Use the script’s pinned `tokenizers==0.23.3`, SQuAD v1.1 dev file and Gemma 4
E4B tokenizer. Capture once per running `gemma` endpoint in a fresh directory,
then compare offline (one JSON report per phase):

```sh
uv run benchmarks/gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" control --workload mixed --capture-port 8000
uv run benchmarks/gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" candidate --workload mixed --capture-port 8001
uv run benchmarks/gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" candidate --workload mixed --baseline control
```

For the 64-client screen, append `--max-inflight 64` to all three commands.
The client defaults to 32 in flight with no queue. Every ledger, including
both sides of each `--repeat`, must match the selected cap. Keep the server
at c32; the client flag does not change server concurrency.

After 16 warmup pairs at 48 offers/s, each 16/32/48/64 offers/s phase
alternates 64 fresh pairs in question-hash order within each prompt band:

| Class | Prompt tokens | Output cap | First / last content (ms) |
| --- | ---: | ---: | ---: |
| short | ≤192 | 16 | 250 / 750 |
| long | 257–960 | 64 | 500 / 1000 |

Use `--workload short` or `long` in separate directories to isolate the same
IDs at half the phase rate, preserving relative offsets. Omit `--workload`
for the original sweep. `deadline_passes` counts both content deadlines;
`passes` and goodput also require defined mean ITL ≤50 ms and, for these
new workloads, no gap over 100 ms between nonempty text events. A single
visible event has no intervening gap. Compare paired
EM/F1 and missing answers overall and under `by_class`; `--repeat CONTROL
CANDIDATE` adds a matched pair. Caps do not guarantee output lengths, and
these finite phases do not establish sustained capacity or bound every stall.

### Fixed-cohort sustained QA

In the three [mixed sweep commands](#gemma-qa-mixed-sweep), replace
`--workload mixed` with `--workload sustained --rate 48 --max-inflight 64`.
Use fresh servers and capture directories per rate. Repeat at 64 and 80
offers/s. The rate is required and applies only to the measured phase.
Keep the server at c32. Compare within a rate with identical arguments.

Use every SQuAD question as a candidate instead of just the first per
paragraph. Preserve the same prompt bands, output caps and deadlines.
In question-hash order within each band, alternate 64 short/long pairs
at 48/s for warmup, drain, then alternate the next 1,536 pairs at the
selected rate. The measured questions are identical across rates, not
independent samples. Different questions can share context, even across
warmup and measurement. This is a prefix-reuse workload, not a cold-cache
test. Run time varies with rate; one sweep does not establish capacity.

`drain_ms` runs from the final **planned** arrival through the last
retirement or offer. `p95_stream_ms` measures first-to-last visible
content, excluding setup and terminal cleanup. `http_rejected` counts
valid HTTP 503 refusals within `failed`; `client_refused` is separate.
`matched_latency` restricts diagnostics to paired completions with equal
text and token counts. It reports last-content misses and median paired
timing differences (candidate minus baseline) by completion length. Equal
counts do not prove identical token IDs. Quality still uses all pairs;
goodput still counts all offers.

Above 64 offers/s use `--max-inflight 128` on **both** clients and in
the audit. Do not change server concurrency. Check `client_refused`,
`http_rejected`, peak overlap and `p95_dispatch_lag_ms` (planned offer to
worker start, attempted requests only). More workers do not guarantee
that the full schedule reached the server.

### Isolating class interference

Use a fresh server for each arm. Keep the sustained schedule, client
cap and mixed warmup fixed. For example, after capturing `mixed64`
with `--workload sustained --rate 64 --max-inflight 64`:

```sh
qa() {
  uv run benchmarks/gemma4_arrivals.py dev-v1.1.json "$MODEL/tokenizer.json" "$@" \
    --workload sustained --rate 64 --max-inflight 64 --isolate long
}
qa long64 --capture-port 18000
qa long64 --mixed-reference mixed64
# Restart and smoke-test the server before this second capture.
qa first64 --keep-peer-prefill --capture-port 18000
qa first64 --keep-peer-prefill --mixed-reference mixed64
```

`--isolate long` retains the 1,536 long requests at their original
offsets, including the gap before the first. The rate names the parent
schedule: 32 long requests/s here. `--isolate short` reverses the roles.
`--keep-peer-prefill` also submits the other prompts at their original
offsets but stops each after one token. Those peers must complete with
visible content; they have no meaningful ITL or QA score. Use `target`
for the retained class. The probe omits combined goodput.

`--mixed-reference` requires a complete mixed ledger and checks the full
schedule before pairing only the target questions. Deltas are diagnostic
arm minus mixed. Compare target passes over all target offers first.
Check matched text and completion counts separately. Removing peers
changes cache reuse, admission and batch shapes too; this is not an
isolated kernel cost.

### Sustained runner trace

For `step-trace` builds, inspect the JSON after clean server drain:
`calls` records up to 16,384 successful runner invocations independently
of the first 65,536 per-sequence `entries`. Check `calls_truncated` and
`truncated` separately. Count `runner_us` once per call. `gap_us` includes
idle time, and first-token status follows dispatch history, not row length.
Join the numeric suffix of the SSE completion ID to `entries[].request`.
For ordinary text prefill, the first entry's `position_offset` gives the
reused prefix length. Later offsets include work from earlier steps.
Group entries by step in plan order to recover peers and input row ranges.
The trace does not identify the request that built a shared prefix.
On the first entry, `prepare_us` measures engine submission through request
preparation. Subtract it from `age_us` to include publication, queueing
and planning before runner entry. Later entries repeat the preparation
time; do not sum it.

## Shared streaming pressure

Use [engine_pressure.py](engine_pressure.py) with a fresh dedicated
loopback server. Build with `cargo build --release --locked -p ribn-cli
--features cuda,step-trace`. For Gemma use the BF16 checkpoint directory
and `--max-model-len 1024`; for [packed Qwen4](qwen4-qualification.md#raw-http-completions)
use shard 1 as the model and add `--ple-shard "$RIBN_PLE_SHARD"` instead
of the context override.

```sh
target/release/ribn serve "$MODEL" --max-model-len 1024 --model-name pressure \
  --max-concurrency 2 --max-requests 2 --bind 127.0.0.1:18080 >run.trace &
pid=$!
# Once /readyz returns 200:
python3 benchmarks/engine_pressure.py run.jsonl
kill -TERM "$pid"
wait "$pid" && python3 benchmarks/engine_pressure.py run.jsonl --trace run.trace
```

Each of ten cycles completes a solo request, stops reading a longer
stream after first content, then completes a 12-token peer. After its
first content, read all three probes and require a third request to
receive a slot-exhaustion 503. Close the paused stream, wait for both
permits to be free, and repeat the solo request. Require three completions,
one cancellation, one rejection and no failures per cycle. Require all
12 peer calls to overlap the paused request, first content within 1 s,
visible gaps and probes within 250 ms, and permit recovery within 2 s.
The peer reader also performs the probes, so its gaps include client work.
The trace is available only after successful drain and arena reclamation.

### RTX 4090 results (2026-12-31)

Run Gemma, Qwen4, Qwen4, Gemma with fresh servers. All 40 cycles passed:
120 completions, 40 cancellations, 40 admission rejections and no failed
publications. All 480 peer calls shared execution. Median milliseconds
across 20 cycles per model, including first requests:

| Model | Solo / peer / retry first content | Peer prepare | Peer wait | Peer runner | Peer residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 13.18 / 24.73 / 13.14 | 0.19 | 11.24 | 12.83 | 0.49 |
| Qwen4 UD-IQ4_XS | 11.09 / 20.74 / 11.18 | 0.18 | 4.35 | 15.68 | 0.52 |

The residual is client time to first visible text minus first entry age
and runner time. It includes HTTP ingress, settlement, delivery and client
work, not just socket writes. Medians are independent. Solo wait was about
0.10 ms on both. Gemma's solo runner took 12.55 ms; most added delay was
before runner entry. Qwen4's took 10.60 ms, so both waiting and mixed
execution mattered. The arrival trigger favors waiting behind an ongoing
step; this is not a steady-state latency distribution.

Maximum peer gaps were 15.75 / 8.72 ms (Gemma / Qwen4), maximum probe
times 0.72 / 0.52 ms and maximum observed permit recovery 15.49 / 5.93 ms
with 2 ms polling. The paused requests ran only 15–16 steps. These results
qualify disconnection during shared execution, not a full TCP send buffer,
connection exhaustion, or sustained overload.

### Arrival phase sweep

Use the same dedicated servers and drain procedure. Pass the same options
to capture and trace audit. Run Gemma, Qwen4, Qwen4, Gemma with fresh
servers, then two distinct-prefix Gemma controls:

| Workload | Options |
| --- | --- |
| Gemma BF16 | `--cycles 15 --sweep-ms 6` |
| Qwen4 UD-IQ4_XS | `--cycles 15 --sweep-ms 2.5` |
| Gemma distinct | `--cycles 9 --sweep-ms 6 --distinct` |

Rotate peer submission after SSE headers plus 1 ms, immediately after
first content, and after first content plus the specified delay. Audit
where **peer preparation ended**, not when the client timer fired. On the
first mixed call, subtract preparation and the inter-call gap from peer
age. Require the remainder to fall inside the preceding single-stream
runner call, prefill for headers and decode otherwise. This measures
overlap with host runner time, not GPU occupancy or publication time.
Paired throughput counts 22 emissions over the next 11 decode calls
including their preceding gaps. It excludes the first mixed call and is
not end-to-end throughput.

RTX 4090, 2026-12-31. Medians in ms except paired tokens/s; maximum
visible peer gap in ms. Ten cycles per cell (six for distinct), including
first runs. All 78 cycles passed, with 936 shared peer calls, probes
within 0.70 ms, admission recovery within 15.66 ms and six clean drains.

| Model | Trigger | First content | Prior call remaining | Mixed runner | Max gap | Paired tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | Headers | 24.65 | 11.18 | 12.82 | 14.00 | 166.6 |
| Gemma | Content | 24.73 | 11.36 | 12.81 | 12.15 | 166.5 |
| Gemma | Delayed | 18.56 | 5.05 | 12.82 | 12.22 | 166.6 |
| Qwen4 | Headers | 44.00 | 27.83 | 15.49 | 9.95 | 264.7 |
| Qwen4 | Content | 20.69 | 4.41 | 15.65 | 7.77 | 264.8 |
| Qwen4 | Delayed | 18.06 | 1.72 | 15.65 | 7.66 | 264.9 |
| Gemma distinct | Headers | 25.53 | 12.08 | 12.86 | 13.86 | 166.4 |
| Gemma distinct | Content | 24.76 | 11.43 | 12.83 | 12.15 | 166.4 |
| Gemma distinct | Delayed | 18.54 | 5.08 | 12.82 | 12.14 | 166.5 |

Gemma reused 32 of 39 prompt tokens after each server's first cycle.
Changing the first digit forced all 39 rows on every distinct run.
Qwen4 always processed 38 rows. Median inter-call gaps were 2–6 µs.
Most variation across triggers tracks the unfinished call, not scheduling
between calls. Qwen4 still spent about 5 ms more in the mixed runner than
its 10.55 ms solo first call. Delaying submission moves part of the wait
outside the measurement; it is not a latency optimization.

### Prefill step budgets

Use [prefill_pressure.py](prefill_pressure.py) with the same two-permit
server and trace build. Each fresh server runs ten pairs. Vary the first
digit of five concatenated counting prompts to prevent prefix hits. Start
the short peer 1 ms after the incumbent's SSE headers, read concurrently
and require 12 greedy output tokens per stream, terminal usage, `[DONE]`,
reconciled completions and free permits. Stop and drain as above.

- Gemma: use `--max-tokens-per-step` 1024, 128, 64, then reverse.
- Packed Qwen4: **omit CLI budget overrides**. Use stock `CHUNK = 256`
  and separate disposable builds changing only `CHUNK` in
  `crates/ribn-cuda/src/qwen4/runner.rs` to 128 and 64, then reverse.
  Two lanes budget one additional row, so audit widths are 257, 129, 65.
  This also changes scratch sizing and fixed chunk boundaries. It is not
  an isolated scheduler change or a supported serving configuration.

```sh
python3 benchmarks/prefill_pressure.py "$run.jsonl"
kill -TERM "$pid"
wait "$pid" && python3 benchmarks/prefill_pressure.py "$run.jsonl" \
  --trace "$run.trace" --width "$budget" > "$run.json"
# After auditing stock, repeat the audit with --reference "$stock.json"
# for every other capture of that model, including the stock repeat.
```

Audit rejects reused prefixes, incomplete traces, over-budget calls and
arrivals whose preparation did not finish inside the initial prefill.
Compare text, finish reason and usage by prompt and role, not just length.
`wait_ms` ends at the peer's first runner entry. `peer_to_emit_ms` runs
from there through the return of its first emitting call, including any
intervening steps. Client times start at each stream's own submission.
Pair throughput counts both streams' generated tokens from incumbent
submission until both readers finish, excluding between-pair work.

RTX 4090, 2026-12-31. All 120 pairs finished, including first runs.
All 12 servers drained with complete traces. Both streams matched stock
on the tested outputs; this is not logits parity or broad quality
qualification. Median first content / completion and maximum peer gap
in ms over 20 pairs per row. Aggregate output tokens/s is the harmonic
mean of pair rates (24 generated tokens per pair).

| Model | Budget | Incumbent first / done | Peer first / done | Max peer gap | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 1024 | 16.92 / 153.22 | 28.36 / 163.25 | 14.50 | 139.57 |
| Gemma | 128 | 24.48 / 159.87 | 22.77 / 158.26 | 14.98 | 145.36 |
| Gemma | 64 | 31.50 / 167.76 | 42.98 / 177.98 | 14.55 | 128.05 |
| Qwen4 | 257 | 42.29 / 137.18 | 56.50 / 140.46 | 9.69 | 161.22 |
| Qwen4 | 129 | 83.65 / 170.61 | 82.00 / 168.94 | 8.25 | 137.42 |
| Qwen4 | 65 | 89.68 / 184.03 | 103.74 / 187.32 | 8.24 | 124.43 |

Gemma at 128 finished the remaining 63 incumbent rows and all six peer
rows together. Both repeats improved throughput, but incumbent first
content regressed by 7.56 ms pooled. At 64 the incumbent consumed two
full calls and 63 rows of the third. The peer got one non-emitting row,
then five more in the fourth call. Median time from its first runner
entry through first emission rose from 13.14 to 27.53 ms.

Qwen4 at 129 reduced median peer wait from 39.93 to 28.52 ms, but the
62-row incumbent suffix and five-row peer shared a call taking 52.69 ms
versus 15.82 ms for stock decode plus peer prefill. At 65 the five-row
peer could not fit alongside the suffix and waited for all 190 incumbent
rows. Both smaller builds lost throughput in both orders. These results
do not justify a smaller global budget.

### Short-peer fit boundary

Use the [paired completion procedure](#prefill-step-budgets) on Gemma
BF16, adding `--boundary` on both capture and audit. Compare stock with
a disposable build after `git apply benchmarks/prefill-reserve.patch`.
The [experimental patch](prefill-reserve.patch) withholds the waiting
prompt's length from the running prefill, then returns those rows before
normal admission. It requires two lanes, one incumbent, one waiter, no
decode work and a waiting prompt at most a quarter of the remaining
budget. It does not split fixed chunks or change resource grants.
Packed Qwen4 uses fixed chunks and is outside this comparison.

Use fresh servers in this order: 96 stock/reserve, 64 reserve/stock,
64 stock/reserve, 96 reserve/stock. Pass each budget to the server and
audit; compare every run to the first stock capture at that budget.
Each run rotates four blocks of 185–194 incumbent tokens against six
peer tokens. Require the expected lengths and uninterrupted incumbent
progress on every call until completion. A 192-row cumulative budget
(two 96-row or three 64-row calls) fits both prompts through 186.
At 187–191 stock splits the peer across two calls; at 192–194 the
peer starts later without splitting.

RTX 4090, 2026-12-31. All 320 pairs passed the execution and output
checks and all eight servers drained. Across 80 pairs per row, medians
for first content / completion, worst visible gap per role (all ms),
and aggregate generated tokens/s:

| Budget | Policy | Incumbent first / done | Peer first / done | Worst gap incumbent / peer | Tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 96 | Stock | 24.44 / 160.49 | 35.15 / 170.16 | 15.06 / 14.87 | 140.88 |
| 96 | Reserve | 37.15 / 172.46 | 22.47 / 158.60 | 14.69 / 16.04 | 139.98 |
| 64 | Stock | 31.55 / 167.61 | 42.33 / 177.25 | 15.02 / 14.57 | 135.19 |
| 64 | Reserve | 50.23 / 185.39 | 21.08 / 159.42 | 14.60 / 15.91 | 129.22 |

At 96 on just the 187–191 prompts, the reservation removed a peer
chunk but added an incumbent chunk in every pair. Median peer first
content improved from 35.46 to 22.45 ms while the incumbent went from
24.40 to 36.90 ms. Throughput was 139.03 versus 139.02 tokens/s. At
64, reserving on the second call pushed 72 of 80 incumbents to four
prefill calls instead of the stock 16. Throughput fell in both orders.
Keep stock: the candidate shifted delay and did not earn a sustained
promotion run.

### Sustained overload and recovery

Use [engine_recovery.py](engine_recovery.py) with the same trace builds
and loopback models as the shared streaming gate. Change to **four**
request permits (`--max-requests 4`) but keep `--max-concurrency 2`.
Use a fresh dedicated server per run. Do not restart between phases.

```sh
python3 benchmarks/engine_recovery.py "$run.json"
kill -TERM "$pid"
wait "$pid" && python3 benchmarks/engine_recovery.py "$run.json" --trace "$run.trace"
```

The open-loop client offers the same short greedy 12-token request on
an absolute schedule. Warm up for 1 s at 5/s, measure 5 s at 5/s, then
8 s at 40/s. Return immediately to 5/s, scoring the first second as
transition and the next five as recovery. Keep all 380 offers, including
client refusals, in the ledger. A client refusal, transport failure or
unexplained outcome fails the run. Use 16 client workers with no queue.
Only a slot-exhaustion 503 counts as rejection. Require accepted and
rejected offers in **each** overload second; allow lingering rejections
in transition but none in warmup, baseline or recovery.

- Require dispatch within 25 ms of schedule, rejection headers within
  250 ms of client start and visible gaps at most 250 ms. First and last
  content must arrive within 1 and 2 s of schedule. Independently poll
  health, readiness and metrics at 200 ms intervals; require responses
  within 250 ms and no sampling gap over 500 ms per route.
- Compare nearest-rank p95 first content and `[DONE]` from scheduled
  arrival for completed requests. Recovery must be within 1.2× baseline
  plus 2 ms for both. Count 12 tokens at `[DONE]` in the actual receipt
  window, not the offer cohort. Require baseline 60 tokens/s and at least
  that rate in recovery. This measures completed output, not GPU speed.
- Reconcile all publications, completions and rejections, zero failed or
  cancelled requests and no held permits. Require a successful drain,
  complete trace and 12 emitting steps per matched request. `wait_ms`
  spans preparation end to runner entry. `outside_ms` includes HTTP
  ingress, settlement, delivery and client work, not just socket latency.

RTX 4090, 2026-12-31, Gemma BF16, packed Qwen4 UD-IQ4_XS, then reverse.
All four servers drained. Across 1,520 offers: 772 completions, 748
slot rejections, no client refusals or failed or cancelled publications.
Peak client concurrency was five. Maximum dispatch lag was 2.75 ms,
rejection headers 1.37 ms, probe time 3.05 ms and visible gap 16.77 ms.
Each run produced one distinct completion text.

| Model / run | Overload complete / rejected | Load tokens/s | First p95 base / load / recovery (ms) | Done p95 base / load / recovery (ms) |
| --- | ---: | ---: | ---: | ---: |
| Gemma 1 | 113 / 207 | 163.5 | 15.2 / 156.9 / 14.1 | 145.2 / 288.4 / 143.4 |
| Gemma 2 | 113 / 207 | 165.0 | 15.2 / 155.7 / 15.9 | 144.6 / 287.4 / 145.4 |
| Qwen4 1 | 154 / 166 | 225.0 | 12.9 / 121.1 / 12.8 | 67.0 / 211.2 / 66.8 |
| Qwen4 2 | 154 / 166 | 226.5 | 13.9 / 120.3 / 14.9 | 67.2 / 209.8 / 70.2 |

Overload p95 post-preparation wait was 142–143 ms on Gemma and
104–105 ms on Qwen4. First runner calls took 12.7–12.9 and 15.5–15.6 ms
at p95 respectively; the residual stayed below 0.8 ms at p95 on both.
The first transition offer was rejected in run 1 of each model. Both
repeats accepted it but still showed elevated transition latency. All
baseline and recovery offers completed at 60 tokens/s. This qualifies
recovery after the one-second transition for four permits, not immediate
recovery, larger queues or heterogeneous production traffic.

### Live entry histogram checks

On servers with [live latency histograms](../docs/serving.md#live-preparation-and-wait-latency),
the recovery trace audit compares the last live scrape with the first
entry of each traced request. Reconstruct preparation from `prepare_us`
and wait from `age_us - prepare_us`. Check every cumulative bucket, count
and sum, not just a quantile. These runs have no failed or cancelled
publications. A failed runner call need not be in the successful-call
trace even though it contributes a live sample.

For an overhead control build with `--features cuda` instead of
`cuda,step-trace`. Use the same recovery capture and successful shutdown,
then run `python3 benchmarks/engine_recovery.py "$run.json" --client-only`.
This checks client clocks, stream outcomes and live counters, not internal
phase times, trace coverage or physical reclamation by itself.

RTX 4090, 2026-12-31. Against stock `5c60a462`, use the four-permit
single-prompt gate above. In trace builds run Gemma and Qwen4 stock,
then Qwen4 and Gemma instrumented. All 42 cumulative buckets (including
overflow), counts and sums matched for 173 Gemma and 213 Qwen4 entries.
In ordinary CUDA builds run Gemma stock then instrumented and Qwen4
in reverse. Overload window, stock / instrumented, client p95 in ms:

| Model | Tokens/s | First content | Done | Worst visible gap |
| --- | ---: | ---: | ---: | ---: |
| Gemma BF16 | 165 / 165 | 156.23 / 155.94 | 287.79 / 287.63 | 14.58 / 19.08 |
| Qwen4 UD-IQ4_XS | 226.5 / 226.5 | 120.56 / 120.83 | 210.01 / 210.46 | 16.43 / 16.58 |

Worst gaps cover the entire run. All eight servers drained successfully.
One pair per configuration does not bound overhead under heavy scraping
or establish the cause of an individual gap.

### Admission headroom at fixed execution width

Repeat the [recovery gate](#sustained-overload-and-recovery) with two
execution lanes, 16 client workers and `--max-requests "$n"` on the
server. Pass `--mixed --permits "$n"` to **both** client invocations.
Use a fresh server for each limit. The schedule and rejection checks
stay the same. The short class requests eight tokens after a 6/5-token
prompt (Gemma/Qwen4); the long class requests 16 after 115/114 tokens.
Long prompts use unique four-digit prefixes. Require no reused rows.
Repeat short, long, long, short, long, short, short, long from the start
of each phase. Each class has 160 scheduled offers in overload.

- Count a completion only if it emits the entire requested budget.
  For deadline goodput, require first content within 150 ms and `[DONE]`
  within 300 ms (short) or 450 ms (long), both from the scheduled offer.
  Divide on-time completions by eight seconds. A rejection never passes.
  These are transport and latency objectives, not answer-quality scores.
- `stable_ms` is the first scheduled offer after the final post-load miss
  or rejection, measured from the rate drop at 200 ms resolution. Zero
  means no subsequent miss, not that the queue was empty. Require all
  offers from one second onward on time, and retain the recovery p95
  checks. Baseline and recovery must each complete all 25 scheduled
  requests (296 tokens). Report `[DONE]`-window throughput separately:
  a 16-token request can finish across a phase boundary.

RTX 4090, 2026-12-31. One run per setting, Gemma BF16 at 4/2/8
permits then packed Qwen4 UD-IQ4_XS at 8/2/4. All six servers drained.
Across 2,280 offers, 1,043 completed and 1,237 received slot rejections.
No client refusals, cancellations or failed publications. Peak client
concurrency was nine; probes took at most 2.57 ms and visible gaps at
most 42.43 ms. Every offer from 200 ms after the rate drop met both
deadlines at two and four permits; at eight this took 400 ms.

Overload only, per 320 scheduled offers. Class cells show on-time /
completed. Wait is p95 preparation end to first runner entry for
completions. Tokens/s counts receipts in the overload window.

| Model | Permits | Rejected | Short | Long | Wait ms | Tokens/s | On time/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | 2 | 215 | 74/74 | 31/31 | 11.6 | 133 | 13.125 |
| Gemma | 4 | 200 | 38/76 | 39/44 | 174.6 | 158 | 9.625 |
| Gemma | 8 | 207 | 1/58 | 2/55 | 573.6 | 158 | 0.375 |
| Qwen4 | 2 | 230 | 15/15 | 75/75 | 13.6 | 161 | 11.250 |
| Qwen4 | 4 | 188 | 50/72 | 37/60 | 175.8 | 187 | 10.875 |
| Qwen4 | 8 | 192 | 1/62 | 2/66 | 473.0 | 184 | 0.375 |

Four permits delivered more tokens than two, but fewer completions
met both deadlines. The aggregate hides a class tradeoff: Qwen4 at two
permits served only 15 of 160 short offers, versus 50 on time at four.
The arrival pattern is periodic. These runs cannot distinguish persistent
class bias from alignment with permit release. Do not infer a general
limit or change production defaults from this screen.

### Class order and arrival timing

Repeat the [mixed admission sweep](#admission-headroom-at-fixed-execution-width)
at two and four permits. Cross the following options on capture and audit,
keeping 160 offers per class, the same prompts and the same deadlines:

| Schedule | Additional `engine_recovery.py` options |
| --- | --- |
| Periodic | None |
| Swapped | `--swap` |
| Jitter | `--jitter-seed 471` |
| Jitter + swap | `--jitter-seed 471 --swap` |

`--swap` exchanges request identities within adjacent overload slots,
not just class labels. This is a four-slot phase shift of the repeating
class pattern. `--jitter-seed` delays each overload slot by 0–24 ms
using one draw from Python's seeded `Random.random()` per slot. Both
orders get identical scheduled times. No offer crosses its original
25 ms slot. The other phases do not change. Reconstruct this schedule
when validating clocks and attributing receipts across phase boundaries.

`worst_class_share` is the lower of the two on-time counts divided by
160. Also inspect `max_consecutive_rejections` within each class: another
class's completion does not interrupt the streak, but a late completion
of the same class does. This is an offer count, not elapsed time.

RTX 4090, 2026-12-31. Re-audit the original periodic captures above.
For swapped and jitter + swap run Gemma 2, Qwen4 2, Qwen4 4, Gemma 4;
for jitter alone reverse that order. Use fresh servers, stock scheduling
and the same CUDA builds. One run per cell. Each cell below gives
**short / long on-time completions** (out of 160 each); divide the
smaller number by 160 for worst-class share or the sum by eight for
total on-time requests/s.

| Model, permits | Periodic | Swapped | Jitter | Jitter + swap |
| --- | ---: | ---: | ---: | ---: |
| Gemma, 2 | 74 / 31 | 72 / 32 | 54 / 43 | 61 / 39 |
| Gemma, 4 | 38 / 39 | 24 / 27 | 23 / 26 | 28 / 26 |
| Qwen4, 2 | 15 / 75 | 6 / 79 | 42 / 65 | 52 / 61 |
| Qwen4, 4 | 50 / 37 | 34 / 43 | 40 / 41 | 27 / 37 |

The 12 new runs reconciled 4,560 offers: 2,013 completions, 2,547
slot rejections and no client refusals or failed publications. All
servers drained. Each run returned to uninterrupted on-time completions
by the second post-load offer (200 ms). Across both models, two permits
beat four on total on-time completions in all four schedules. With jitter,
two also beat four on worst-class share in both orders.

At two permits every admitted overload request met both deadlines.
Swapping periodic offers did not remove the skew. On Qwen4, 29 of 40
periodic eight-offer blocks admitted only the long pair at zero-based
slots 1 and 2. After the swap, 35 blocks admitted only the long pair
at slots 5 and 6. The longest streaks of short rejections were 80 and
142; jitter reduced them to 16 and 10. Worst-class shares rose from
9.4% and 3.8% to 26.3% and 32.5%. Gemma favored short offers at two
permits in all four schedules, but jitter narrowed the difference.

[Admission](../crates/ribn-engine/src/lib.rs) tries to acquire a permit
before preparation. The scheduler never sees a slot rejection. These
results show sensitivity to offer timing, not a measured permit-release
clock or an intrinsic preference for either class. One seed cannot
establish fairness under arbitrary traffic.

### Mixed continuation economics

Run [continuation_mix.py](continuation_mix.py) against fresh trusted
single-lane servers as in [the aligned controls](#continuation-under-pressure),
but set Gemma context to **2,048**. Keep its step budget at 256. Use
four permits and stream one greedy token per request. Run in this order:

- `paged`: Gemma 4 E4B BF16. For `cold`, rebuild a disposable control
  with `let cacheable = false && index.is_none()` in
  [Scheduler::new](../crates/ribn-core/src/scheduler.rs) instead of
  `let cacheable = index.is_none()`. This disables both lookup and
  publication, not arena allocation. Do not use that binary for Qwen4.
- `off`, `768`, `1024`: packed Qwen4 UD-IQ4_XS, no checkpoint then
  `--prefix-checkpoint` at the indicated width. Use the dense 2,048 context.
- Repeat in reverse server order, also reversing the cells with `--reverse`.

```sh
# Add --qwen for structural chat and --reverse on the second pass.
python3 benchmarks/continuation_mix.py "$stem.json"
# SIGTERM, wait for successful drain, then audit the matching trace.
python3 benchmarks/continuation_mix.py "$stem.json" --trace "$stem.trace" --mode "$mode"
```

After one warmup, each of 28 cells primes a new 96-entry region table.
Change the question only or also edit entry 44, 76 or 92. Query entry 76:
expect North except after the relevant edit (South). Interpose zero,
one or three unrelated lookups with 24, 80 or 96 entries each. Start
an eight-entry peer after returning lookup headers and require peer
headers before lookup `[DONE]`. Check answers, usage, settled work,
retained capacity and reuse offsets against the planned histories.
Unlike the aligned controls, paged suffix widths can change. This tests
one-token answers, not full logits or longer generation.

Score correct lookup and peer responses through `[DONE]` within 200
and 150 ms respectively, each from its own submission. These diagnostic
thresholds were selected during the first pass, before the reverse pass.
Count a pair only if both pass. The runner sum includes setup traffic,
checkpoint capture/restore, suffix execution and sampling; exclude warmup.
It is neither wall-clock throughput nor isolated copy time.

RTX 4090, 2026-12-31, forward / reverse. All 1,320 measured answers
and ten warmups were correct. All ten drains reclaimed every page without
failed or cancelled publications. Hit counts were identical in both orders.
Medians are client ms to `[DONE]` over all 28 pairs per pass.

| Configuration | Hits | Lookup ms | Peer ms | Pairs meeting both deadlines | Runner seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma cold | 0 | 77.0 / 77.0 | 91.2 / 91.1 | 28 / 28 | 7.31 / 7.30 |
| Gemma paged | 20 | 23.8 / 23.8 | 38.1 / 38.0 | 28 / 28 | 6.33 / 6.33 |
| Qwen4 off | 0 | 242.8 / 241.6 | 290.3 / 280.2 | 0 / 0 | 23.80 / 22.96 |
| Qwen4 768 | 9 | 243.3 / 241.7 | 282.4 / 280.6 | 8 / 9 | 22.16 / 21.91 |
| Qwen4 1024 | 10 | 242.9 / 241.9 | 281.6 / 281.3 | 10 / 10 | 21.00 / 21.18 |

Gemma skipped 16,992 tokens per pass. A single unrelated 1,101-token
prompt left at most 944 reusable tokens. Three 309-token prompts still
allowed the full 1,072-token question-only match. The shorter peer
median tracks lower wait before runner entry (75.6 to 22.5 ms forward).

Qwen4 missed more than half the time at either width. Pooling both orders,
hit-only lookup / peer medians were 88.5 / 127.5 ms at 768 and 35.4 /
74.3 ms at 1,024. The shorter checkpoint uniquely survived the entry-76
edit in three cells. The longer one uniquely survived unrelated 939-token
work in four cells: it was too long to match that prompt, so the server
did not replace it. The two widths shared six hits. This mix is not an
estimate of production locality.

Before lookups, Gemma held up to 116,523,008 radix bytes **inside** the
1,792-page grant. Qwen4 added 0 / 74,022,912 / 76,644,352 device bytes
to a fixed 1,330-page grant. To check scratch, log `prepared.scratch_bytes`
in Gemma loading and `self.history.workspace()?` and `self.pinned_bytes()?`
in Qwen4 serving plan loading. Gemma requested 62,918,660 scratch bytes
in both builds. Qwen4 requested 220,339,716 decoder workspace bytes and
2,105,344 pinned bytes in all three modes. These are component payloads,
not allocator peaks. Keep single-lane checkpoint sharing opt-in.

### Lane turnover during continuation

Use the five [active decode modes](#continuation-alongside-active-decode)
on separate fresh servers, but with **two admission permits**. Keep
the same trace and stderr naming convention.

```sh
python3 benchmarks/continuation_turnover.py "$stem.json" --mode "$mode"
# SIGTERM and wait for successful drain before auditing.
python3 benchmarks/continuation_turnover.py "$stem.json" --audit
```

Record eight cold region lookups with distinct revisions. For each
revision prime the original table, start the 64-token completion and
wait for four settled decode inputs. Submit a lookup with entry 44
edited. Close the stream while queued (one lane) or after observing
one settled prefill chunk (two lanes). Require full admission before
close. As soon as a permit returns, submit the cold case again: repeat
the interrupted edit, change entry 76, return to the original table
or change entry 92. Repeat each case twice. Require the replacement to
arrive during visible generation and match the cold answer and usage
counts. Check every surviving completion against the frozen text.

No token carries the interrupted ID. Require adjacent IDs and reconcile
trace rows with settled input totals and publication outcomes. Queued
cancellations must have no runner entry. For paired execution require
two non-emitting chunks shared with the survivor, including one beyond
the observed trigger. Reject runs that miss this window. The client
clock does not establish when the worker observed the close.

RTX 4090, 2026-12-31: 165 completed, 40 cancelled, no failures, five
full drains. All 40 replacements matched and all 40 survivors met the
[active limits](#continuation-alongside-active-decode). Medians in ms,
eight cycles per mode. Resubmit measures close to replacement submission
including polling, not device retirement. Lookup measures submission to
`[DONE]`; gap is the survivor's largest visible gap.

| Mode | Resubmit | Lookup | Gap | Survivor done | Lookup ≤200 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma one lane | 12.2 | 688.8 | 12.1 | 767.6 | 0/8 |
| Gemma two lanes | 22.5 | 28.1 | 22.3 | 792.4 | 8/8 |
| Qwen4 768 | 4.8 | 356.5 | 5.0 | 333.0 | 0/8 |
| Qwen4 1024 | 4.8 | 406.6 | 5.1 | 332.5 | 0/8 |
| Qwen4 two lanes | 54.3 | 262.3 | 55.6 | 666.7 | 0/8 |

Paired Gemma matched 496 tokens then evaluated two 255-row chunks.
Repeating that edit restored 992 tokens, not the full 1,006 settled
inputs: only complete 16-token blocks were eligible. Paired Qwen4
evaluated 512 tokens and reused none. The single-lane checkpoints
survived queued cancellation. In all 16 paired cycles the first
one-permit sample still reported two active requests. Scheduler gauges
can lag admission; verify reclamation separately at drain.

Repeating all five modes with [explicit request retirement](../docs/resource-protocol.md#state-and-settlement)
preserved every cold answer, survivor and deadline outcome. All 40
cancellations reconciled with 165 completions and five full drains.
This covers packed Qwen4 solo checkpoint reuse and paired turnover,
not Glimmer. It does not measure when device allocations return to the
driver.

### Greedy feedback between decode steps

At `251a44cb` on the RTX 4090, use one lane and two permits on the
2,048-token [active stream](#continuation-alongside-active-decode)
servers, no Qwen4 checkpoint. Call `active(18080)` alone 27 times per
fresh server. Run Gemma, Qwen4, Qwen4, Gemma. In a disposable build:

1. Warm once. Record all 64 device-selected IDs and a SHA-256 digest
   per finite FP32 vocabulary row on the next request. Feed back those
   exact IDs **instead** of selecting or downloading IDs on request
   three. Check every full row against request two. A preliminary
   comparison to cold Gemma failed on the first row despite an equal
   ID: cold processed 39 prompt tokens, warm reused 32 and processed
   seven. Compare only matching prompt paths. Qwen4 processed 38 on
   every request.
2. Run six ordinary / fixed / fixed / ordinary blocks without full-row
   checks. Require ordinary IDs to match the recording, frozen stream
   text, length finish and the same dispatch positions. Keep the
   normal vocabulary projection, final stream fence, worker, HTTP
   delivery and next-step input path. This gives the fixed arm advance
   knowledge of every choice, not a usable sampling algorithm.
3. For Gemma keep the output allocation but omit `sample_greedy` and
   `read_u32s` in the fixed arm. Require graph hits in both timed decode
   paths. For Qwen4 skip `read_greedy` outside solo replay. Time from
   just before the ID copy through the final sync, also timing the
   sync separately. In the fixed arm time only the final sync.
4. Join the drained trace to the client IDs. Average runner time plus
   the preceding inter-call gap over the 63 decode calls, excluding
   prompt work. Report total client time through stream completion
   separately. Each cell covers 12 requests (756 decode calls) per
   process. Positive savings favor fixed history.

| Model / pass | Ordinary round µs | Fixed round µs | Saved | Client ms ordinary / fixed |
| --- | ---: | ---: | ---: | ---: |
| Gemma BF16 A | 11,997 | 11,981 | 0.13% | 769.6 / 768.5 |
| Gemma BF16 B | 11,990 | 11,981 | 0.08% | 769.1 / 768.6 |
| Qwen4 packed A | 4,813 | 4,752 | 1.26% | 333.5 / 329.5 |
| Qwen4 packed B | 4,817 | 4,758 | 1.21% | 333.8 / 329.9 |

On packed Qwen4 the ordinary copy-through-sync interval had a median
of 4.653 / 4.657 ms. The final sync itself took less than 1 µs median.
Without selection or a copy, the sync took 4.592 / 4.595 ms. Most of
the apparent copy cost was waiting for work already submitted. The
median time to enqueue the ordinary forward was 144 / 145 µs; it can
overlap execution and is not an additive saving. The eager
[first group](../crates/ribn-cuda/src/qwen4/block/prefix.rs) still
uses the chosen token for host embedding and PLE suffix lookups and
uploads both before replaying the tail.

Gemma instead queues device gathers for both tables from staged IDs.
Its ordinary stream wait preceded ID readback, which took only 4.25 / 4.21
µs median. Median traced inter-call gaps were at most 1 µs across
both models and arms (whole µs, rounded down). All 108 streams in the
four completed processes passed, including 256 bitwise full-row
comparisons, with four full drains.

Keep current greedy sampling and completion semantics. This measures
skipping selection and feedback at the existing fence, not removing
the fence, pipelining multiple steps or speculative verification. It
does not cover masked sampling, logprobs or mixed batches.

### Continuation alongside active decode

Use [active_continuation.py](active_continuation.py) with the same
2,048-token servers and four permits as [mixed continuation](#mixed-continuation-economics).
Run fresh servers in this order, then reverse both server and case order:

- `gem2` and `qwen2`: two lanes (`--max-concurrency 2`), Gemma BF16
  paged and packed Qwen4 dense without a checkpoint respectively.
- `gem1`, `768`, `1024`: one lane, Gemma paged then packed Qwen4 with
  `--prefix-checkpoint` at the indicated width.

```sh
# Add --qwen for Qwen4, --reverse for the second pass.
python3 benchmarks/active_continuation.py "$stem.json"
# SIGTERM and wait for success. Save stdout as $stem.trace, stderr as $stem.server.
python3 benchmarks/active_continuation.py "$stem.json" --audit "$mode"
```

Warm the 64-token greedy completion once. For each of the four edits
(including question-only), prime a fresh table. Start the completion
and schedule the returning lookup at 80 or 200 ms from the same origin,
without waiting for response headers or tokens. Require both submissions
within 10 ms of schedule and the lookup during visible generation.
Require serial lookups to wait through at least the last decode call,
or every paired lookup chunk to share a runner call with ongoing decode.
A shared call does not prove concurrent GPU kernels.

Check exact region answers, full completion text, finish reasons, usage,
dispatch positions, settled work and the final drain receipt. Frozen
completion text checks drift, not factual quality. Score from scheduled
arrival through `[DONE]`: 200 ms for lookup. The active-stream diagnostic
limits (chosen after the first screen) are 100 ms to first visible text,
100 ms between visible events and 1 s to completion. These isolated pairs
do not measure sustained capacity.

RTX 4090, 2026-12-31: 250 completions including ten warmups, no
cancellations or failures, ten full drains. All 160 answers and 90
completion strings matched. Medians in ms over 16 pairs per mode.
Wait excludes preparation; gap is each stream's largest visible gap.

| Mode | Lookup | Wait | Active first | Gap | Active done | Both pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma one lane | 659.4 | 626.5 | 14.4 | 12.1 | 767.8 | 0/16 |
| Gemma two lanes | 24.3 | 3.5 | 13.6 | 19.3 | 775.8 | 16/16 |
| Qwen4 768 | 340.3 | 192.1 | 30.2 | 5.1 | 333.5 | 0/16 |
| Qwen4 1024 | 330.8 | 192.1 | 30.1 | 5.0 | 333.2 | 4/16 |
| Qwen4 two lanes | 260.4 | 1.3 | 30.1 | 55.6 | 567.3 | 0/16 |

Gemma shared 24 lookup chunks with decode. Packed Qwen4 shared all
80 chunks but still evaluated the full prompt. Only the later arrival
with an intact 1,024-token checkpoint (question-only or entry 92 edit)
met both targets on Qwen4. The 768 checkpoint hit more often (12 versus
8 times) without meeting the lookup deadline. Every active stream passed.

The reverse pass also logged loader payloads as in the mixed gate.
Gemma went from 1,792 to 3,584 arena pages and 62,918,660 to 63,967,240
scratch bytes. Qwen4 went from 1,330 to 2,660 pages but dropped the
checkpoint. All pages were 65,536 bytes. Qwen4 serving plan
`device_bytes()?` returned 19,995,637,768 / 19,998,259,208 / 20,009,738,252
bytes in table order, including the same 220,339,716 workspace bytes.
Pinned bytes stayed at 2,105,344. Do not add logical page grants to
those device totals or interpret them as observed memory peaks.

#### Budget for one shared snapshot

Use the 16 packed two-lane traces above. Match the primed and returning
prompt IDs at 768 or 1,024 tokens as in the single-lane cases. Every
lookup shared four 256-token calls and a final 91-token call with decode.
On a hypothetical hit, subtract the **entire** runner time of the first
three or four shared calls from scheduled lookup latency. Leave other
timing unchanged. The survivor still needs its tokens, but not necessarily
before the lookup completes. This is a sensitivity calculation, not a
schedule or a prediction of throughput.

All 16 requests missed by 59.5–66.1 ms. The 768 boundary matched 12
requests; their residual latency was 96.1–103.2 ms. The 1,024 boundary
matched eight with 40.5–47.7 ms left. Even the slowest modeled hit at
768 leaves 96.8 ms for restore and changed execution before the deadline.
A miss gets no savings. This justifies testing one separately charged
snapshot alongside live decode, not a checkpoint per lane. Measure
actual copy, survivor, replacement and cancellation costs before changing
the [single-lane contract](../docs/resource-protocol.md#current-boundary).

#### Restoring a snapshot alongside decode

On the RTX 4090 at `dcf38f47`, test a disposable two-lane dense Qwen4
build, not a supported server option. Allow two lanes in the CLI,
CUDA plan and scheduler checkpoint guards. Keep **one** separately
charged snapshot, not one per lane. Preserve the 257-token step budget,
256-token chunks and full live grants. Save only on a single-sequence,
non-emitting step ending exactly at the boundary. Resolve the source
request by ID rather than assuming the first running request. Restore
only on exact namespace and prefix match with a nonempty suffix. Copy
into reset private state on the same stream before suffix execution.
Keep graph invalidation and the step completion fence.

Repeat [the active workload](#continuation-alongside-active-decode)
with `--max-concurrency 2`, four permits and `--prefix-checkpoint` set
to 768, 1024, then omitted. Reverse both case and server order. Audit as
`qwen2-768`, `qwen2-1024`, `qwen2` respectively. Check the extra
74,022,912 / 76,644,352 / 0 device bytes and 2,660 arena pages separately.
Log step, sequence index, physical slot and request on save and restore.
Join each operation to the step trace. All 32 saves were solo primes.
All 20 restores used slot 1 alongside the survivor in slot 0.

Medians in ms. Split hits from misses because the equal mix at 1,024
puts the overall median between two distinct latency ranges.

| Snapshot | Outcome | Lookup | Survivor max gap | Survivor done | Both pass |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | Miss | 260.8 | 55.7 | 568.9 | 0/16 |
| 768 | Hit | 97.9 | 56.3 | 420.9 | 12/12 |
| 768 | Miss | 261.2 | 55.6 | 569.5 | 0/4 |
| 1,024 | Hit | 42.0 | 39.4 | 369.5 | 8/8 |
| 1,024 | Miss | 261.2 | 55.8 | 569.3 | 0/8 |

Every hit met both targets; every miss exceeded 200 ms. At 768, editing
entry 76 retained the prefix but the next full chunk still stretched
the survivor gap. At 1,024 a hit left only 91 prompt tokens. All 150
responses passed, including warmups, and all six processes drained.

Median prime latency was 241.6 ms off, 246.9 at 768 and 248.1 at 1,024.
The save call took 25.5 / 26.2 ms **including** the wait for preceding
prefill. Restore submission took 90 / 89 µs, not a device copy timing.
The complete shared runner calls on hits totaled 95.1 / 39.3 ms median,
versus 258.1 ms with reuse disabled. These include the stream fence.

**Restored lane turnover.** Use the same candidate with two permits
and [turnover client](#lane-turnover-during-continuation) modes
`qwen2-768` and `qwen2-1024`. Instead of editing entry 44 on the
interrupted request, extend the original table to 144 entries so the
prefix matches and two complete chunks still leave a suffix. Close
after observing the first 256 evaluated tokens. Require exactly two
shared non-emitting chunks, one credit of the restored width and no
change of snapshot on the mixed step. Repeat each width in a diagnostic
variant: on the first four cycles close immediately after a host marker
following restore submission for the interrupted ID. Require zero new
prefill or reuse credit at the trigger and exactly one settled chunk
by permit recovery. The marker does not establish whether the GPU was
still copying or when the worker observed cancellation.

In these four runs separately download each emitting FP32 row after
synchronization. Require finite scores, device ID equal to lowest-ID
host argmax and a SHA-256 digest over little-endian FP32 values. Check
every survivor against the warm stream and every replacement against
its cold answer by row ordinal. Exclude these runs from latency claims.

For the ordinary two-chunk turnover runs, write `SAVE` and `RESTORE`
followed by step, plan index, physical slot, request ID and host ns.
Write `ROW` followed by request ID, step, token and lowercase hex digest.
Run `python3 benchmarks/continuation_turnover.py "$stem.json" --audit --restore-slot 1`.
To test the inverse, allocate each contiguous live grant at the high end
of its free run in the diagnostic build, without reversing pages within
a grant. Require `--restore-slot 0`. Plan index remains 1. A synthetic
audit fixture is not device evidence for that placement.

All 2,400 emitting rows passed the host selection check. All 32 survivor
streams (2,048 rows) and 32 replacements matched their controls bitwise.
The full set of 600 rows also matched across all four processes.
Eight early closes settled 256 inputs after restore and 24 later closes
settled 512. All 132 completions and 32 cancellations reconciled across
four full drains. These runs test slot 1 reuse under a slot 0 survivor,
not arbitrary save/restore ordering. Paired checkpoints remain disabled
in the shipped server.

### Continuation under pressure

Use three fresh, trusted loopback servers, one at a time. Build
`ribn-cli` with `--release --features cuda,step-trace`, redirect stdout
to a separate trace per run, and use `--model-name pressure --max-requests 4
--max-concurrency 1 --bind 127.0.0.1:18080`. Modes:

- `off`: packed Qwen4 UD-IQ4_XS pair, default dense 2,048 context.
- `checkpoint`: same pair with `--prefix-checkpoint 768`.
- `paged`: Gemma 4 E4B BF16, `--max-model-len 1024 --max-tokens-per-step 256`.

For each mode capture, send SIGTERM and require successful exit with
17 completions, three cancellations, no failures and every page free.
Audit the off run first and pass it to the checkpoint audit:

```sh
python3 benchmarks/engine_continuation.py "$mode.json"
# After drain:
python3 benchmarks/engine_continuation.py "$mode.json" --trace "$mode.trace" --mode "$mode"
python3 benchmarks/engine_continuation.py checkpoint.json --trace checkpoint.trace \
  --mode checkpoint --control off.json
```

The [gate](engine_continuation.py) branches at token offsets 768 and 512
of a 769-token synthetic history. Unrelated 1,009-token prompts force
eviction or replacement. Disconnect after visible content and separately
during prefill: close after observing 256 or 512 settled tokens and
require exactly 512 or 768 settled tokens respectively in the trace.
A missed boundary fails the experiment. Check every step offset, width
and emission, plus cumulative work, reuse, outcomes and retained pages
after each request. The 256-row chunks and final single-row prompt step
align suffix dispatch across cold and restored paths.

RTX 4090, 2026-12-31. All three runs drained. All tested cold/reused
choices matched exactly, including text, finish reason, sampled and
top-three logprob reports for eight tokens. All 17 completed Qwen4
choices also matched with checkpoints disabled. This is not a comparison
of every logit or a natural-language quality test.

| Settled history | Gemma reused tokens | Qwen4 checkpoint reused tokens |
| --- | ---: | ---: |
| Repeat or final-token branch | 768 | 768 |
| Edit at offset 512 | 512 | 0 |
| Return after unrelated full pressure | 0 | 0 |
| Prior history after unrelated 512-token cancellation | 512 | 768 |
| New history after 768-token cancellation | 768 | 768 |

Gemma retained up to 896 × 64 KiB (56 MiB) of radix pages inside the
arena. Qwen4 retained zero radix pages and reserved 74,022,912 device
bytes outside its unchanged 1,330-page arena before the first key.
With checkpoints disabled that reservation was zero. Across 20 offers,
Gemma skipped 4,864 prompt tokens and Qwen4 skipped 4,608 with reuse on.
After the 768-token cancellation, runner time through first emission
was 14.43 vs 57.57 ms cold for Gemma, 6.70 vs 157.41 ms cold for Qwen4.
These single observations include suffix execution and sampling, not
isolated copy times. Capacities exclude scratch and allocator overhead.

### Shutdown under load

Build the CLI with `--release --features cuda,step-trace`. Use a fresh
capture stem, free loopback port and the model arguments from the pressure
runs. The harness starts and signals its own server:

```sh
python3 benchmarks/engine_shutdown.py --port 18080 "$stem" \
  target/release/ribn serve "${model_args[@]}"
```

Require two running and two waiting 512-token streams, plus two accepted
requests confirmed by HTTP 100 Continue. Keep a spare generation permit.
Send SIGTERM, require listener refusal within 250 ms and finish one pending
body: it must receive admission-closed 503, not slot exhaustion. The other
must see EOF in 0.8–1.5 s. Require successful exit within another 30 s,
an untruncated trace, reconciled outcomes and all pages free. The harness
timeout is a test failure, not a retirement guarantee.

Repeat with `--blocked` before the stem, a fresh port and the small-buffer
diagnostic build from [TCP pressure](#tcp-pressure). This adds one already
cancelled stream retaining its permit and the same positive TCP `notsent`
count through the pre-signal scrape. The ordinary runs make no assumption
about kernel backpressure.

RTX 4090, 2026-12-31. One run per cell. Times from SIGTERM in ms:

| Model | Diagnostic unsent bytes | Listener refusal | Incomplete peer EOF | Process exit | Free pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma BF16 | — | 2.19 | 1001 | 1593 | 1792/1792 |
| Qwen4 UD-IQ4_XS | — | 2.16 | 1002 | 1857 | 2660/2660 |
| Gemma BF16 | 4588 | 2.31 | 1002 | 1687 | 1792/1792 |
| Qwen4 UD-IQ4_XS | 4326 | 0.52 | 1002 | 1892 | 2660/2660 |

All 18 publications cancelled, none failed. Exit includes teardown and
trace output, not just device work. [Host tests](../crates/ribn-server/tests/server_contract.rs)
separately hold preparation and execution, saturate the command queue and
inject execution and teardown failures. They do not simulate a GPU fault.

### TCP pressure

Run [transport_pressure.py](transport_pressure.py) on Linux with `ss`
from iproute2. Use the same two-permit setup above, a fresh server and
an unused loopback port for each case (pass `--port` to the client).
After each run send SIGTERM, require a successful exit and check both
trace truncation flags before counting entries.

- **Listener:** add `--max-connections 2 --connection-deadline-secs 2`
  to the stock server. Run `python3 benchmarks/transport_pressure.py listener`.
  Two incomplete headers must hold readiness for 1.8–2.5 s, then close
  without a response. Require all probes within 250 ms after recovery
  and no generation work.
- **Blocked write:** in a disposable checkout replace
  `let listener = TcpListener::bind(bind).await?;` in
  `crates/ribn-server/src/router.rs` with the following IPv4 diagnostic
  and rebuild. Leave Hyper unchanged. Use `--max-connections 8
  --connection-deadline-secs 6` and run
  `python3 benchmarks/transport_pressure.py blocked`.

```rust
let socket = tokio::net::TcpSocket::new_v4()?;
socket.set_send_buffer_size(4096)?;
socket.bind(bind)?;
let listener = socket.listen(1024)?;
```

The client requests a 1 KiB receive buffer before connecting and never
reads its 512-token SSE request. After worker cancellation, require the
same positive server-side TCP `notsent` count before and after a 12-token
peer. The peer checks probes and slot exhaustion as above. Admission
must return to zero at 5.8–6.5 s with the client still open, then a retry
must complete. These are requested socket sizes, not effective capacities.

RTX 4090, one diagnostic run per model on 2026-12-31 (20 ms polling):

| Model | Unsent bytes | Cancellation | Permit free | Peer first / max gap | Slowest probe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 4608 | 1592 ms | 6020 ms | 24.75 / 13.55 ms | 0.63 ms |
| Qwen4 UD-IQ4_XS | 4588 | 702 ms | 6002 ms | 15.45 / 5.62 ms | 0.44 ms |

Both drained successfully with 122 trace entries for the unread stream
and 12 each for peer and retry. Each recorded two completions, one
cancellation, one rejection and no failures. The peer ran after cancellation,
not concurrently with the stalled request's model steps. This tests bounded
delivery under forced pressure, not time to fill default socket buffers.

On stock Gemma, readiness took 2002 ms with both connections occupied;
the trace was empty and subsequent probes took at most 1.49 ms. The
listener can delay probes without any worker contention.

## Audited endpoint runner

`endpoint.py` runs **AIPerf 0.13.0** against an already running
`/v1/completions` endpoint, then audits its native aggregate, per-request and raw
exports. It supports synthetic fixed or variable nominal prompt lengths with fixed
output caps, greedy sampling with EOS enabled, concurrency-limited traffic and
constant/Poisson rate control. It also supports the finite single-turn text traces
below. Output caps are not expected generated-token counts. Variable output caps,
media, multi-turn traces and chat are not implemented here.

Set `workload.input_tokens_stddev` to a nonnegative integer: zero keeps the fixed
nominal length; positive values use AIPerf's seeded positive-normal length generator.
For example, mean 256 and standard deviation 128 exercise heterogeneous input reaches
without changing generation caps. These are distribution parameters, not a context
ceiling or exact token-count promise: inspect the generated prompts and server usage,
and stay within the independently qualified context scope. The manifest seed, pinned
client/tokenizer and exported effective distribution preserve the run configuration;
they do not establish identical wall-clock arrivals or a representative production mix.
`output_tokens_stddev` must remain integer zero.

The runner follows the [host Python support range](#python-environments). AIPerf
0.13.0 needs Python 3.11–3.13; use a separate environment rather than installing it
into an unsupported interpreter:

```sh
uv venv /tmp/ribn-aiperf --python 3.13
uv pip install --python /tmp/ribn-aiperf/bin/python 'aiperf==0.13.0'
cp benchmarks/manifest.example.toml /tmp/ribn-baseline.toml
# Fill in the manifest, including model/tokenizer revisions, artifact SHA-256,
# server provenance, quality scope and independently chosen objectives.
python3 benchmarks/endpoint.py run /tmp/ribn-baseline.toml \
  --aiperf /tmp/ribn-aiperf/bin/aiperf \
  --output benchmarks/results/my-baseline
uv pip freeze --python /tmp/ribn-aiperf/bin/python \
  > benchmarks/results/my-baseline/client-environment.txt

# Re-audit the preserved evidence without contacting a server:
python3 benchmarks/endpoint.py validate benchmarks/results/my-baseline
```

If a deep `TMPDIR` exceeds the platform's UNIX socket pathname limit, add
`--aiperf-ipc-path "$PWD/benchmarks/results/qualification/ipc"` to `run`.
Use a fresh, private directory; the socket filename also counts toward the limit.
The runner forwards AIPerf's native `--zmq-ipc-path` and records the resolved argument
in `invocation.json`; omitting it preserves the native default. Linux supervisors
that read ownership cookies from `/proc/PID/environ` should also set per-process
`SPT_NOENV=1` when `setproctitle` rewrites worker titles. This preserves ownership
visibility rather than bypassing the supervisor's checks.

With `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1`, AIPerf 0.13.0's tokenizer
loader resolves `model.tokenizer` as a cached Hub repository ID, not a local directory.
Use the repository ID and exact `model.tokenizer_revision`; verify that they resolve
to the intended byte-pinned snapshot before issuing load.

The output directory must be new; existing evidence is never replaced by `run`.
It retains the manifest/hash, exact client command, process exit code, log, raw
exports and, when auditing completes, `validation.json`. Early failures may leave
only partial evidence; a missing validation report never counts as success.
Enable `run.gpu_telemetry` on the measured device
host when collecting GPU telemetry; sampled memory is not a physical-peak proof.
Server command, engine/model revisions, artifact hash and hardware are caller
assertions, not discovered or verified against the remote server. Preserve server
logs/configuration independently. The runner does not launch or stop the server.

Validation reconciles the effective client configuration, record identities,
profiling/warmup counts and usage totals. `attempted_requests` counts issued profiling
records, including failures; it is not a ledger of every planned arrival. A successful stream must have a finish
reason, coherent integer usage and `[DONE]`, without late errors or extra data.
Request-level custom stop strings/token IDs reject rather than silently changing the
manifest's EOS-only generation policy; absent, null or empty stop lists add no override.
Cleanly truncated streams can pass AIPerf itself, so ordinary summaries and HTTP
trace metadata alone are insufficient. Failed requests remain in issued-work
accounting; warmup errors are separate and invalidate the audit. Missing exports,
nonzero client exit, incomplete runs and zero validated successes cannot pass.
The audit also accepts MLX-LM 0.32.2's `chat.completion` label on an empty-choice,
usage-only frame after the completion finish. This is a vendor wire-format
exception, not support for chat content on this endpoint; usage and terminal-order
checks still apply.
AIPerf 0.13.0 treats replies without visible content, including immediate EOS, as
`InvalidInferenceResultError`. The audit preserves that client classification:
these requests remain failures in the attempted-SLO denominator, with no content
latencies, and the top-level token totals and rate audit still cover native
successes only.

`terminal_usage` separately sums server-reported profiling usage for validated
successes and recoverable empty stops. Recovery requires matching no-content client
errors in both exports, a noncancelled HTTP 200 response with no visible text, a
`stop` finish, coherent terminal usage reporting one completion token, and `[DONE]`.
The report lists recovered usage by request ID in `empty_stop_usage_by_request` and
counts profiling requests with and without verified terminal usage. If
`unverified_requests` is nonzero, the token sums cover only the verified subset;
missing or partial usage is not counted as zero device work. The audit cannot
attest the identity of a hidden token. An all-error population still exits nonzero
without an auditable aggregate. Do not suppress EOS, force nonempty output or drop
attempts to work around the pinned client's limitation.

`protocol_valid` validates protocol/accounting and the per-request clocks below.
`audited_request_timing_metrics` lists the reconciled per-request metrics;
`aggregate_rate_audit` covers the selected phase rates below. General
`performance_metrics_audited` remains false. This is not numerical acceptance, a
matched comparison, a SOTA result or proof of physical-memory bounds. Server usage remains a server
assertion; normalized raw SSE exports are not byte-exact wire captures. Readiness
probes are explicitly disabled to avoid unrecorded inference; start with a ready
endpoint. Zero warmup requests does not establish cold execution.

`prompt_cohort` fingerprints the actual profiling prompt multiset, including failed
requests and excluding warmup. Identical seeds and nominal lengths alone do not
establish identical inputs. Compare non-null fingerprints to check prompt identity;
request IDs and record order do not affect the digest, but repeated prompts retain
their multiplicity. A missing, non-string or non-UTF-8-encodable prompt makes `sha256`
null and lists its request ID in `unavailable_request_ids`, never silently dropping it.
Failed attempts with a recorded payload must pass the same generation-policy
checks as successful ones. A missing or empty payload can still pass protocol
accounting as a failure, but makes the cohort unavailable. A matching prompt
digest alone says nothing about the generation policy or admission envelope.

The versioned `sha256-utf8-prompt-multiset-v1` algorithm hashes each decoded prompt's
UTF-8 bytes without Unicode normalization, counts the resulting lowercase hex
digests, and sorts `(digest, count)` pairs. It hashes their compact ASCII JSON
(`separators=(",", ":")`), prefixed by `ribn:profiling-prompt-multiset:v1` and a NUL byte.
The report contains no prompt text, but hashes do not anonymize private prompts.
Matching prompts does not establish matching artifacts, tokenizers, tokenized lengths,
generation policies, arrival order/schedules or output quality; check those separately.

Optional `[slo]` values must be positive; omit unset objectives. Their boundaries are:

- `ttft_ms`: request start to first nonempty content chunk, not first headers or an empty event.
- `last_content_ms`: request start to last nonempty content chunk (AIPerf's `request_latency`).
  It excludes later empty finish, usage and `[DONE]` frames, so it is **not stream-completion
  E2E**. The misleading `e2e_ms` manifest key is no longer accepted.
- `itl_ms`: the first-to-last content window divided by server-reported output tokens
  minus one. Without per-chunk token counts, that assumes one token in the first chunk;
  bundled/withheld output and suppressed stop tokens can change the interpretation.
  It is undefined below two output tokens: the per-request metric must be absent,
  not zero. It is not an individual-token or chunk-gap tail. Inspect
  `inter_chunk_latency` separately.

These clocks start at actual client request initiation, not planned arrival. With a
positive request rate, AIPerf skips scheduled ticks when its concurrency ceiling is full
and can reanchor a late schedule. The count target covers issued requests, not suppressed
ticks; exported credit times are stamped after admission to the concurrency gate. Report
nominal rate separately from actual starts and achieved throughput. `planned_arrivals_audited`
remains false: neither a complete planned-arrival ledger nor planned-arrival SLO goodput
can be recovered from these exports.

The audit checks integer, nonnegative raw `start_perf_ns` and response `perf_ns`
clocks: responses cannot precede the request or regress, but frames received together
may share a timestamp. It reconciles each successful request's native TTFT and
`request_latency` against first/last nonempty content. It also checks per-request
`inter_token_latency` against that content window and actual terminal usage, including
absence below two output tokens. Exact effective settings disable per-chunk usage,
so the client's assumed first-chunk count is one. Arithmetic occurs in nanoseconds
before the pinned nanosecond-to-millisecond conversion, without a fitted tolerance.
This audits the client's average-ratio formula, not actual token delivery intervals.
`request_timing_ns` retains first-content, last-content and `[DONE]`-receipt
durations from actual request start for validated profiling successes. DONE receipt
is not HTTP EOF.

Set `capture_server_timing = true` in `[run]` to opt into the
[Ribn first-content receipt](../docs/serving.md#responses-and-limits).
The runner sends `X-Ribn-Timing: capture`. Revalidation checks that header in the
effective configuration and raw request, then requires the six ordered nanosecond
marks, including first prefill submit, on the first nonempty SSE frame of every
successful stream. Revalidate older five-mark runs with their recording revision. It rejects
missing, duplicate, misplaced or malformed receipts and inconsistent response IDs.
`server_timing.by_request` correlates the server response ID with the raw client
request ID. Failed attempts count as unverified for timing, including hidden EOS
with verified terminal usage. The server-relative marks are not aligned to client
clocks and cannot establish planned-arrival timing or socket delivery.

`issued_load` reports the configured rate/concurrency separately from actual profiling
start span and minimum/median/maximum start intervals, in nanoseconds. It includes
failed issued requests and excludes warmup; a single start has zero span and null
interval statistics. These clocks belong to the single-host client, not a distributed
clock synchronization protocol. They do not reveal suppressed arrivals.

For configured SLOs, `slo_attainment` reconciles each successful request's native
`good_request_count`, the profiling aggregate count and `good_request_fraction`.
All configured thresholds must pass, inclusively. The comparison uses internal
nanoseconds after converting manifest thresholds from milliseconds; comparing
rounded displayed metrics can change a boundary decision. An ITL requirement below
two output tokens is undefined, not a zero-latency pass: the native counter must be
absent and the request does not qualify. Failed attempts remain in the fraction's
denominator; warmup does not. The report separates met, violated and undefined
profiling outcomes, and returns no attainment audit without configured SLOs or
when protocol/metric validation fails. These are issued-request attainment counts,
not planned-arrival or product SLO acceptance.

For the single profiling phase, `aggregate_rate_audit` reconciles native
`request_throughput`, `output_token_throughput` and configured `goodput` against
validated success, terminal completion-token and SLO-pass counts. `total_osl` must
also equal the validated completion-token sum. The denominator is the profiling
lifecycle's `end_time - start_time`, including idle time, failed attempts and drain—not
`benchmark_duration`, which ends at content. These are successful-request/work rates,
not attempted-arrival rates or all consumed work when the client reports errors.
Undefined SLO metrics leave native goodput absent (reported as null), not zero;
defined outcomes that all violate their SLOs produce an audited zero.

The audit requires recorded UTC timestamps and bounds each exported timestamp's
integer-nanosecond → binary64-seconds → microsecond-datetime serialization error by
2 µs, below epoch 2³² seconds. `duration_ns_bounds` combines both endpoints; rates
must fit the resulting interval with an analytically bounded binary64 arithmetic
envelope, not a fitted percentage tolerance. A nonpositive lower duration bound,
missing fields, wrong units or inconsistent counts/rates rejects the audit. Older
artifacts without a recorded timezone retain `aggregate_rate_audit: null`; the
validator does not infer that timezone from its current environment.

This checks selected scalar arithmetic against the client's reported phase clock,
not that clock's physical accuracy, monotonic alignment or lifecycle fidelity.
Aggregate percentiles, timeslice/per-user rates and load-generator capacity remain
unaudited; `performance_metrics_audited` stays false. The per-request ITL arithmetic
audit does not establish its aggregate tails or the first chunk's real token count.

Zero warmup omits AIPerf's positive-only warmup option; it does not establish cold execution.
The [client timing/Metal gate](runtime-contract.md#gemma-endpoint-client-qualification-2026-10-21)
records the earlier per-request qualification, not this additional scalar-rate audit
or load-generator capacity.
See the pinned [metrics definitions](https://docs.nvidia.com/aiperf/v0.13.0/reference/ai-perf-metrics-reference).

**Raw exports contain prompts and responses.** Use public/synthetic data, keep
artifacts outside version control, and do not enable private-content collection
merely to obtain a benchmark.

### Frozen Gemma endpoint QA

`gemma4_endpoint_quality.py` adapts the existing
[frozen 128-question corpus](gemma4-cuda-baseline.md#independent-generated-qa-screen)
to this runner; it does not generate load or change the kernel scorer. Preparation
checks the dataset, selected IDs/aliases, frozen token-ID digest and separately sealed
publisher-rendered strings. It emits a zero-offset, concurrency-limited single-turn
trace with cap 64, not a representative arrival schedule.

```sh
python3 benchmarks/gemma4_endpoint_quality.py prepare \
  --dataset /path/dev-v1.1.json --cases /path/cases.json \
  --output benchmarks/results/qa-inputs
# Put the emitted schedule.jsonl beside each manifest. Use fixed_schedule,
# request_count=128, output_tokens_mean=64, warmup_requests=0, greedy/EOS,
# and the pinned BF16 package/tokenizer policy. Collect with endpoint.py above.
python3 benchmarks/gemma4_endpoint_quality.py compare \
  --dataset /path/dev-v1.1.json --cases /path/cases.json \
  --baseline /path/incumbent/run --candidate /path/ribn/run \
  --output benchmarks/results/qa-comparison
```

Comparison reaudits the native exports and exact frozen trace, reconstructs whole
answers without stripping/extraction, checks prompt-token counts and scores human
aliases with exact-rational token F1. Every request remains in the report, including
partial text, observed terminal/error/usage frames and invalid streams. Any failed or
invalid item makes the screen incomplete; no zero substitution or survivor mean is
reported. A complete candidate passes only with no per-question EM or F1 loss against
the baseline; gains elsewhere cannot compensate. A completed loss exits one and
retains its complete failure report. Both actions require a new output directory.

Exports attest neither server input IDs nor generated IDs/physical widths. Preserve
independent processor, package, server and retirement evidence; do not fabricate
those fields to feed the stricter executor scorer. See the
[HTTP QA receipt](gemma4-cuda-baseline.md#frozen-corpus-http-qa-2026-11-11)
for the measured scope and remaining quality gap.

### Host verification

Use the latest stable Python by default, or an existing supported interpreter with
`uv venv --python 3.11` (for example). CI runs this CPU-only suite and the boundary
checker across the [supported host interpreters](#python-environments).

```sh
uv python install 3
uv venv /tmp/ribn-benchmark-tests --python 3
uv pip install --python /tmp/ribn-benchmark-tests/bin/python -r benchmarks/requirements-host.txt
/tmp/ribn-benchmark-tests/bin/python tools/check-boundaries.py
PYTHONDONTWRITEBYTECODE=1 /tmp/ribn-benchmark-tests/bin/python -m unittest discover -s benchmarks -p 'test_*.py'
# Explicit integration gate: real AIPerf plus a CPU-only HTTP fixture, no model/GPU.
PYTHONDONTWRITEBYTECODE=1 /tmp/ribn-aiperf/bin/python -m unittest discover -s benchmarks -p '*_integration.py'
# Real AIPerf + Ribn TCP/HTTP, with only device execution substituted:
RIBN_AIPERF_PYTHON=/tmp/ribn-aiperf/bin/python \
RIBN_AIPERF_OUTPUT=/tmp/ribn-timing-capture \
  cargo test --locked -p ribn-server --test http aiperf_captures_ribn_server_timing \
    -- --ignored --exact
RIBN_AIPERF_PYTHON=/tmp/ribn-aiperf/bin/python \
RIBN_AIPERF_OUTPUT=/tmp/ribn-adapter-overload \
  cargo test --locked -p ribn-server --test http aiperf_reconciles_adapter_overload_and_recovery \
    -- --ignored --exact
```

`RIBN_AIPERF_OUTPUT` must be a new directory for each test. Both tests
check the original raw export and offline revalidation. No model or GPU is
required.

The overload test offers four trace rows at the same scheduled offset to an
adapter with one HTTP request slot and four runtime permits. The host executor
defers model admission for the request holding the slot while the adapter
returns HTTP 503 for the other three. Once the test releases the admission
gate, the remaining stream completes and its
audited usage matches server counters. A separate request completes on the
same server after saturation clears. The snapshots distinguish transport
rejection, actual model admission and terminal usage. They do not qualify
device KV pressure, sustained overload or planned-arrival latency.

The pinned 0.13.0 gate passed at `b53e835`. Later macOS repeats for the
initial-model-refusal fix did not reproduce that result: two timed out before
a client capture, and a copy-mode environment reported `records_manager`
exiting before registration. The fixture never reached saturation in those
attempts, so they do not requalify overload with AIPerf. The default host
HTTP tests, including initial refusal counters in both response modes, passed.
Evidence is under
`benchmarks/results/qualification/ribn-http-overload/20261130T053633Z-final/`
and `benchmarks/results/qualification/metal-cli-daily/20261130T070543Z-metrics-fixed/`.

Leave `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` unset for this integration gate:
the pinned client's offline resolver treats its generated local tokenizer directory
as a Hub repository ID and fails during setup. Normal local-path loading needs no
model or tokenizer download.

The integration gate exercises early EOS, silent truncation, late JSON errors,
missing usage and rate-controlled partial overload through the actual client and
CLI. A seeded variable-input case verifies that different tokenized prompt lengths
reach the endpoint and that actual usage excludes warmup rather than substituting
nominal lengths or output caps. Prompt fingerprints are independently reconciled
against actual profiling payloads, retaining failed requests and excluding warmup.
Delayed empty/terminal frames check content versus DONE clocks and the usage-based
ITL divisor rather than visible chunk count or output cap. A single-token response
checks ITL absence and undefined SLO attainment; without an ITL requirement, its
other latency SLOs remain measurable. Joint SLO rejection and partial overload check
attainment counts and the all-attempt fraction. EOS-only fixtures check the pinned
client's all-error exit and mixed-population denominator, and reconcile recovered
terminal usage without inflating native success rates. The quality tests retain
the empty answer and terminal usage without inventing a score or survivor mean.
A concurrency-capped rate case checks actual start intervals against raw timestamps.
Delayed terminal frames also distinguish phase-rate denominators from the shorter
content window. Corrupted copies of native exports check that the offline CLI rejects
doubled request throughput, output-token throughput and goodput. These checks qualify
the selected scalar arithmetic, not aggregate
percentiles, device behavior or load-generator capacity.

### HTTP SDK compatibility gate

Host TCP tests exercise the real HTTP entry point, tokenizer, text facade and driver
with only the device substituted. An opt-in official OpenAI JavaScript SDK gate
uses that same CPU fixture, not a second HTTP server or model execution loop:

```sh
RIBN_OPENAI_NODE=/absolute/path/to/node \
RIBN_OPENAI_SDK=/absolute/path/to/openai/index.mjs \
  cargo test -p ribn-server --test http --locked openai_sdk_ -- \
  --ignored --test-threads=1 --nocapture
```

Both paths must refer to an existing local installation; the gate installs nothing
and contacts only its owned loopback server. It checks completion/chat streams,
usage-only empty choices, a hidden EOS token with below-cap usage, flat token-ID
prompts, typed request rejection and healthy reuse. Early stream iteration exit must produce observable
server abandonment **before the SDK process exits**, followed by runtime retirement
and a healthy request. Child output and execution time are bounded; failure kills
and reaps the owned child before model cleanup. SDK and Node versions are printed
with the result. The CPU gate passed with OpenAI JavaScript 7.19.0 on Node 26.12.1;
this does not qualify arbitrary SDK versions. This gate checks protocol and delivery lifecycle, not incumbent performance,
model quality or device behavior.

## Timestamped text replay

For a finite declared arrival cohort, use `kind = "fixed_schedule"` rather than
a rate target whose ticks can be suppressed at the concurrency ceiling. Keep the
other manifest sections and replace its workload section with:

```toml
[workload]
kind = "fixed_schedule"
trace_file = "schedule.jsonl"
output_tokens_mean = 8
output_tokens_stddev = 0
request_count = 4
warmup_requests = 0
max_concurrency = 1
request_timeout_seconds = 10
```

Place `schedule.jsonl` beside that manifest:

```jsonl
{"session_id":"req-0","timestamp":0,"text_input":"hello","output_length":8}
{"session_id":"req-1","timestamp":50,"text_input":"hello hello","output_length":8}
{"session_id":"req-2","timestamp":100,"text_input":"hello hello hello","output_length":8}
{"session_id":"req-3","timestamp":150,"text_input":"hello hello hello hello","output_length":8}
```

Run the same entry point with a new output directory:

```sh
python3 benchmarks/endpoint.py run /path/to/manifest.toml \
  --output /tmp/ribn-fixed-replay --aiperf /tmp/ribn-aiperf/bin/aiperf
```

This small example is a smoke, not a representative serving workload. The initial
trace subset accepts exactly these four row fields: unique nonempty session IDs
using ASCII letters, digits, `_.:-`; sorted nonnegative integer millisecond offsets
starting at zero; nonempty UTF-8 text; and a uniform output cap matching the manifest.
The row count must match `request_count`. The sidecar must have a simple ASCII
`.jsonl` filename, not a path. Warmup must be zero, and synthetic length, rate and
arrival-pattern controls are rejected rather than ignored. Cache hashes, payloads,
messages, media, delays and multi-turn sessions are outside this subset.

The runner validates the whole trace before launching the client, copies its bytes
beside the copied manifest, records its SHA-256, and binds the effective native file
configuration to that snapshot. Revalidation rejects changed bytes or mismatched
session IDs, turns, prompts and caps—including failed attempts. `trace_cohort`
reports the checked input offsets and attempt coverage; `issued_load` still reports
actual starts, with no configured request rate. Keep the snapshot and exports at
their recorded location when revalidating.

Before treating two fixed-schedule runs as the same offered workload, check the
pair:

```sh
python3 benchmarks/endpoint.py compare /path/to/left-run /path/to/right-run
```

This read-only check re-audits both runs from native exports, not from cached
`validation.json` reports. Both must pass individually, cover every trace row
exactly once (including failed attempts), and have the same verified trace hash.
The check requires matching declared model artifact, revision, precision,
tokenizer and revision, hardware, client environment (recorded Python,
platform and timezone), telemetry, quality scope, seed, generation policy,
concurrency cap, timeout and SLOs. Engine identity, server command, base URL
(within the same HTTP scheme), API model ID and sidecar filename may differ.
A mismatch exits nonzero.

On success the JSON shows each run's attempted, successful and failed counts,
issued-load summary, verified terminal usage and any audited SLOs and rates.
Matching the offer does not imply equal dispatch timing, equal server admission
or numerical quality. Check server-side limits, logs and model quality
independently before comparing performance.

The CPU replay gate exercises the actual runner at concurrency four and one, proves
that the single-slot streams do not overlap, and retains a partial-overload cohort.
It reconciles native relative send-lag scalars using the client's float64 epoch-offset
column, including its low-bit loss before centering—not integer-exact quantiles.
The client's 500 ms `replay_sched_degraded` threshold is a diagnostic, not Ribn's SLO.

The runner now sets `TZ=UTC` only in its client subprocess environment and records
`client_timezone` in `invocation.json`; it does not change the caller's timezone.
AIPerf's summary exports the profiling lifecycle's wall-clock start as `start_time`,
converted through floating-point seconds to a timezone-naive, microsecond-resolution
string. This is not the exact monotonic schedule origin.

For UTC-pinned runs, `trace_cohort.reported_phase_clock` reports an epoch-origin
interval with a conservative ±2,000 ns serialization uncertainty, restricted to
1970 through epochs below 2³² seconds. `dispatch_offset_ns_bounds` subtracts that
interval and each declared offset from the recorded request-start epoch, including
failed attempts. Signed results are retained, not clamped. Snapshots without a
recorded client timezone return a null diagnostic rather than guessing local time;
malformed UTC origins or unsupported recorded timezones reject revalidation.

These bounds cover **origin serialization only**, not alignment between worker and
controller clock anchors. `monotonic_alignment_audited` remains false. Do not add
these epoch-coordinate offsets to monotonic `request_timing_ns` or treat them as
qualified planned-arrival latency/SLO goodput. Native relative lag still cannot
detect uniform lateness, and dispatch-based TTFT excludes queued time.
`planned_arrivals_audited` and `performance_metrics_audited` remain false.

A private CPU fixture in `gemma4-phase-origin/20261028T085747Z` observes the native
lifecycle anchors and shifts scheduler targets by 2³⁰ ns without changing trace
offsets. Both retained four-request delay cases place the captured epoch origin
inside the reported interval, including one HTTP-overload failure. Actual monotonic
send lateness exceeds 1.07 s, yet native centered-lag p99 is 5.87/0.99 ms and its
500 ms degradation flag stays zero. Subtracting the common delay leaves those
centered scalars unchanged. Epoch-derived offsets differ from the directly observed
monotonic offsets by 12.58–23.79 µs, beyond the serialization interval: clock alignment
is a separate prerequisite, not a tolerance to widen.

The intended three-case private cohort remains incomplete. Its control exits 1
before issuing requests because the private harness incorrectly enabled the pinned
client's offline resolver for a generated local tokenizer. That failure is retained;
only the two unstarted delay cases use the documented local-path environment, with
child-only outbound Python connections blocked. No control is repeated or filled.
Installed dependency files remain unchanged; the observation/delay hooks stay private.
The separate stock-client integration suite exercises the ordinary runner without
these hooks. This is CPU client qualification, not device-performance evidence.

## Ribn endpoint client configuration

The initial [protocol subset](../docs/serving.md) has no model-list endpoint or EOS
bypass. Use AIPerf inference readiness, request terminal usage, and keep model stops
enabled. These commands reproduced the small [compatibility smokes](runtime-contract.md#initial-text-http-qualification-2026-10-13);
increase workload scope and add repeats/SLOs for a representative comparison.

```sh
# The pinned tokenizer snapshot must already be cached for offline operation.
HF_HUB_OFFLINE=1 aiperf profile \
  --model ribn --tokenizer Qwen/Qwen3.8-27B \
  --tokenizer-revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --endpoint-type completions --endpoint /v1/completions --streaming \
  --url http://127.0.0.1:18000 --isl 16 --isl-stddev 0 --osl 8 --osl-stddev 0 \
  --concurrency 1 --request-count 4 --num-prompts 4 --warmup-request-count 1 \
  --random-seed 42 --use-server-token-count --extra-inputs '{"temperature":0}' \
  --connection-reuse-strategy never --wait-for-model-mode inference \
  --wait-for-model-timeout 30 --output-artifact-dir /tmp/ribn-aiperf-smoke \
  --no-auto-plot --ui none --export-http-trace

# TOKENIZER_PATH is that pinned local snapshot. The random dataset sets
# ignore_eos=true; keep the explicit override so this smoke matches the
# recorded policy.
HF_HUB_OFFLINE=1 vllm bench serve \
  --backend openai --base-url http://127.0.0.1:18000 --endpoint /v1/completions \
  --model ribn --tokenizer "$TOKENIZER_PATH" --dataset-name random \
  --random-input-len 16 --random-output-len 8 --num-prompts 2 \
  --max-concurrency 1 --request-rate 1 --seed 42 \
  --extra-body '{"temperature":0,"ignore_eos":false}' --disable-tqdm \
  --save-result --result-dir /tmp/ribn-vllm-client-smoke
```

A native client exit of zero can still mean every request failed. Check exported
completion/failure counts before using timing fields. These commands measure Ribn
through two clients, not a vLLM engine or a matched incumbent result.

## Baseline run shape

For an OpenAI-compatible completion endpoint, a current AIPerf synthetic example is conceptually:

```text
aiperf profile \
  --model <model> \
  --endpoint-type completions \
  --endpoint /v1/completions \
  --streaming \
  --synthetic-input-tokens-mean <isl> \
  --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean <osl> \
  --output-tokens-stddev 0 \
  --url localhost:8000 \
  --request-count <n>
```

Use the installed AIPerf version's `--help` as the authority for exact flags before a run; preserve the version and full command with the result.

Current vLLM cross-check shape:

```text
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --model <model> \
  --dataset-name random \
  --input-len <isl> \
  --output-len <osl> \
  --request-rate <rps> \
  --num-prompts <n>
```

Current SGLang cross-check shape:

```text
python -m sglang.benchmark.serving \
  --backend <backend> \
  --base-url http://127.0.0.1:8000 \
  --model <model> \
  --dataset-name random \
  --max-concurrency <n> \
  --num-prompts <n>
```

This SGLang shape is **not a qualified Ribn invocation**. In the pinned
[v0.5.22 client](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/benchmark/serving.py),
source review of its `sglang-oai` and `vllm` completion backends (not the vLLM CLI)
found:

- They send `best_of=1`, outside Ribn's supported request fields. Ribn rejects it.
- They index `choices[0]` on each non-DONE frame, including usage frames. Ribn's
  terminal usage frame has `choices: []` and cannot pass that parser.
- Output length starts at the requested cap and updates only from usage on
  nonempty content frames. Without those counts, early EOS can inflate reported
  output tokens and distort TPOT. Separate retokenized counts do not establish
  the actual generated token count.
- Latency ends at the last nonblank frame, including `[DONE]`, rather than the
  last-content clock audited for AIPerf. HTTP stream EOF can mark a request
  successful without checking for `[DONE]`.

For Ribn, `--disable-ignore-eos`, an explicit `--model`, and
`--ready-check-timeout-sec 0` avoid the default EOS bypass and unsupported
`/v1/models` readiness probe, but **do not resolve the gaps above**. Qualify a
compatible native client before using its results; do not omit terminal usage or
force generation to the cap to make a cross-check pass. These are source-reviewed
client limitations, not an executed cross-check or a claim about SGLang's engine.

Preserve exact installed versions and commands rather than treating these
examples as frozen APIs.

## Result layout

Store benchmark outputs outside version control by default. A run should be reproducible from a small checked-in manifest plus external/raw artifacts:

```text
results/
  <date>-<engine>-<model>-<workload>/
    manifest.toml
    client/
    server/
    telemetry/
    summary.json
```

`results/` should remain ignored unless a small curated result is intentionally committed for a regression or published benchmark.

## First success criterion

Before adding broad Ribn features, establish a repeatable baseline suite that can answer:

> On one model and one RTX 4090, where do current vLLM and SGLang spend time and host resources, and what performance envelope must Ribn match or beat to be credible?
