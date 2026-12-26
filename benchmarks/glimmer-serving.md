# Glimmer: single-lane chat baseline

Prefill is the first performance target. On one RTX 4090, a warm one-token
request with a 1,064-token prompt took 22.14 s in Ribn versus 150 ms in
ordinary NInfer. For scale, generating 128 more tokens after the short
prompt took Ribn about 5.34 s.

This is a workload diagnostic, **not an equal-artifact or quality-matched
comparison**. The engines use different quantizations, and generated
histories can diverge. DFlash is a separate speculative configuration. The
counting task is particularly predictable; do not extrapolate acceptance
to coding, tool calls or conversational requests.

## Conditions

- 2026-12-25, Linux RTX 4090, driver 620.85.02, CUDA toolkit 13.4.92.
  One server at a time on an otherwise idle GPU. One lane, context 2,048,
  greedy, low reasoning effort, no prefix reuse. No startup time in the rows.
- Ribn `fb6adcc2`, release CUDA, [Unsloth UD-Q4_K_XL](glimmer-reference.md),
  resident decoder. NInfer `tensorninja/ninfer-4090` `63bc03bfd7f4`,
  `ninfer-serve` SHA-256 `1376109e384db173ca54ae474bb08fe71de2aebb977ab3bd865196960283548f`,
  `tensorninja2/Muse-Glimmer-1.5-30B-NInfer` `427814c31b713e5ddbc7104c0f5a6a9d2f2d8ac3`,
  `muse_glimmer_1_5_30b.ninfer` INT4. Run order: ordinary NInfer, NInfer
  with DFlash (15 draft tokens), Ribn.
- Ready process memory from `nvidia-smi`: 13,688, 15,508 and 14,850 MiB
  respectively. These are not peaks. Raw receipts and server logs:
  `benchmarks/results/qualification/glimmer-4090-fb6adcc2/` (ignored).

## Protocol and checks

[Client](glimmer_serving.py): serial non-streaming `/v1/chat/completions`
over fresh loopback connections, timed from connection creation through
JSON decoding. NInfer inserts its local date. Ribn receives that same
paragraph as a system message. During untimed warmup, NInfer returned the
prompt IDs. SHA-256 over little-endian u32 IDs matched both NInfer modes,
the [GGUF Jinja reference](glimmer_chat.py) and the [Rust processor](../crates/ribn-models/src/arch/glimmer/chat.rs)
for all three shapes. The regression fixes the date at 2026-12-25. On
other dates, recheck the digests before claiming identical inputs.

All three returned exactly `7` and stopped on the 160-token answer check;
Ribn generated 53 tokens and the NInfer variants 26. The timed task asks
for numbers 1 through 200 separated by commas, with `context ` repeated
0, 384 or 896 times before the instruction. It measures capped generation,
not answer quality. One warmup per shape, then three rounds of 168+1,
168+129, 552+1 and 1,064+1. All 36 timed requests reached their caps.
NInfer logged zero cached tokens and a full reset on all 17 requests per
configuration. Ribn does not share this lane's KV between requests.

## Results

Median end-to-end milliseconds [min–max], three repeats. **One-token
latency includes prefill and the first sample, not time to a visible answer.**
Headers and reasoning count as generated tokens. The endpoints differ in
how they expose reasoning; response serialization is included.

| Prompt + output | Ribn | NInfer | NInfer DFlash |
| --- | ---: | ---: | ---: |
| 168 + 1 | 3472.9 [3458.8–3474.6] | 38.2 [37.7–38.9] | 39.9 [39.3–40.0] |
| 552 + 1 | 11428.1 [11411.0–11436.4] | 91.0 [90.6–91.2] | 95.3 [95.1–95.3] |
| 1064 + 1 | 22135.7 [22114.3–22149.5] | 150.1 [149.8–150.2] | 155.9 [155.5–156.0] |
| 168 + 129 | 8811.9 [8805.1–8816.7] | 2150.0 [2149.5–2150.2] | 433.5 [433.3–433.5] |

Paired differences within each round, median tokens/s [min–max]:

| Estimate | Ribn | NInfer | NInfer DFlash |
| --- | ---: | ---: | ---: |
| Marginal prefill: 896 / (1064+1 minus 168+1 seconds) | 48.01 [47.98–48.03] | 8028 [7968–8048] | 7722 [7685–7762] |
| Incremental decode: 128 / (168+129 minus 168+1 seconds) | 23.96 [23.94–23.97] | 60.61 [60.61–60.63] | 325.25 [324.87–325.32] |

These are estimates from separate requests, not kernel timings or a
steady-state load test. As a cross-check, NInfer's median `predicted_ms`
for the 128 decode intervals was 2111.85 ms ordinary and 393.70 ms with
DFlash (60.61 and 325.12 tokens/s). DFlash accepted 109 of 270 proposed
tokens per timed continuation. No contention, queueing or SLO claims.

## Reproduce

Use the pinned local weights. Run each server separately and wait for
readiness. Use the same local date throughout. From the workspace root:

```sh
cargo build --release --locked -p ribn-cli --features cuda
cargo test --release --locked -p ribn-models --lib glimmer::tokenizer -- --ignored

# NInfer: append --spec dflash --draft-tokens 15 for the second run.
ninfer-serve "$NINFER_GLIMMER" --host 127.0.0.1 --port 18080 --model-id glimmer \
  --max-context 2048 --kv-capacity 2048 --max-concurrency 1 --no-prefix-reuse \
  --continuation-cache off --vision off --greedy --no-repetition-guard

# Ribn: at least 18 GiB free before loading.
target/release/ribn serve "$RIBN_GLIMMER_GGUF" --model-name glimmer --bind 127.0.0.1:18080
```

In a second terminal run `python3 benchmarks/glimmer_serving.py ENGINE --port 18080`
with `ninfer`, `dflash` or `ribn`. Save JSONL separately. The existing
[AIPerf runner](README.md#audited-endpoint-runner) requires raw completions,
which this NInfer server does not expose. Mixed arrivals, client-visible
stream timing, quality and a same-artifact control remain separate gates.
