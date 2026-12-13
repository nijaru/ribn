# Gemma 4 E4B BF16: single-GPU serving

## Results (2026-12-12)

On the first pass through 128 frozen questions, moving the KV-sharing tail
from all prompt rows to just emitters raised Ribn throughput from 42.70 to
54.47 requests/s and cut median inter-token latency from 45.25 to 33.48 ms.
The immediate repeat improved less (92.12 to 94.57 requests/s). Those runs
used `dd733a5` and `b61ff10`, respectively. Each completed all requests with
no per-question exact-match or token-F1 losses against its corresponding
vLLM pass. This is a sample check, not general quality equivalence.

The second round measured joint latency objectives. Goodput counts only
requests with TTFT ≤500 ms, ITL ≤50 ms and last content ≤1,000 ms, divided
by the measured profiling interval. TTFT and ITL below are client medians.

| Engine | Pass | Requests/s | Good/s | Met / 128 | TTFT ms | ITL ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ribn `dd733a5` | First | 43.25 | 25.34 | 75 | 135.31 | 44.31 |
| Ribn `b61ff10` | First | 55.15 | 50.41 | 117 | 92.33 | 33.29 |
| vLLM 0.34.0 | First | 60.54 | 58.18 | 123 | 116.58 | 29.59 |
| SGLang 1.0.0 | First | 50.21 | 41.58 | 106 | 114.61 | 34.04 |
| Ribn `dd733a5` | Repeat | 91.11 | 90.39 | 127 | 47.49 | 19.05 |
| Ribn `b61ff10` | Repeat | 94.70 | 93.96 | 127 | 44.18 | 18.33 |
| vLLM 0.34.0 | Repeat | 104.87 | 104.05 | 127 | 62.04 | 14.61 |
| SGLang 1.0.0 | Repeat | 55.21 | 44.00 | 102 | 90.58 | 33.28 |

Both Ribn builds generated 1,224 tokens per pass in this round. The tail
change raised first-pass throughput 28% but nearly doubled goodput because
42 more requests met all three objectives. Repeat goodput rose 4%.
Optimized Ribn reached 87% of vLLM goodput on first exposure and 90% on repeat,
with lower median first-token latency but slower subsequent tokens.
First-pass p95 TTFT was 374 vs 370 ms and p95 ITL 48.2 vs 42.6 ms.
All three engines completed 128/128 with 26,421 prompt tokens per pass.
Against vLLM, Ribn had no per-question losses on either pass. SGLang had
one loss (`56f82454…`) and one gain on first exposure, no losses on repeat.
The first-pass SGLang timing therefore lacks a matching quality pass.

The comparison is sensitive to startup and JIT activity: in the earlier round, vLLM recorded 46.77
requests/s on first exposure and 106.29 on repeat. SGLang logged a 1.42 s
Triton compile during the first workload and measured 30.99 then 54.75
requests/s. Do not treat either first-pass ordering as a steady-state ranking.

## What changed

The 16-token cold-start fixture still expected a continuation from before the
Gemma correctness fixes. Both CUDA launch modes and the live CPU reference
now start with `507, 236743, 478`. The [live parity test](../crates/ribn-cuda/tests/real_model_parity.rs)
checks the shared fixture so the [cold test](../crates/ribn-cuda/tests/cold_start_parity.rs)
can run immediately after construction without a CPU pass masking timing bugs.

There was also a real numerical regression at `3141a46`: both modes agreed
on greedy tokens but failed the second step's raw-logit KL gate (0.001166
against 0.001). At `dd733a5` the small batched GEMV path keeps FP32 inputs
through 16 rows instead of rounding them to BF16 for cuBLAS. Step-two KL
fell to 0.000347. This control doesn't qualify every larger cuBLAS shape.

Gemma E4B has 24 KV-writing layers followed by 18 layers that read earlier
layers' KV. The optimized path moves emitting rows to the front before
embedding, retaining sequence IDs and absolute positions. It runs the last
18 layers only for those rows. No device gather is needed. Changing row
counts can change the selected linear kernel, so compare logits and served
answers rather than assuming bit identity.

At `b61ff10`, CUDA passed seven synthetic tests and the cold-start and
eight-step live parity gates with graphs enabled and disabled. Metal passed
four synthetic tests and eight steps against the CPU reference. After the
second CUDA serving round, three clients disconnected after first content.
All three cancellations registered; active, queued and pending-free counts
returned to zero. Free plus prefix-cached pages accounted for all 28,672
pages after each disconnect. A follow-up request answered correctly.

## Reproduce the c32 screen

Use the [pinned checkpoint](gemma4-reference/model.toml) and a separate
[AIPerf 0.13.0 environment](README.md). The 2026-12-12 runs used one RTX
4090 (24,564 MiB), driver 620.85.02, NVCC 13.4.92, release Ribn with CUDA,
and separate Python 3.12 environments. Start one server at a time:

```sh
ribn serve "$MODEL" --bind 127.0.0.1:18000 --model-name gemma \
  --max-concurrency 32 --max-model-len 1024

VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$MODEL" --host 127.0.0.1 --port 18000 \
  --served-model-name gemma --max-model-len 1024 --max-num-seqs 32 \
  --dtype bfloat16 --language-model-only --kv-cache-memory-bytes 3221225472 \
  --max-num-batched-tokens 1024

sglang serve --model-path "$MODEL" --tokenizer-path "$TOKENIZER" \
  --host 127.0.0.1 --port 18000 --served-model-name gemma --context-length 1024 \
  --max-running-requests 32 --dtype bfloat16 --language-model-only
```

vLLM 0.34.0's automatic KV sizing returned zero blocks after warmup here;
the explicit 3 GiB budget worked. For SGLang 1.0.0, copy the snapshot's
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
and `processor_config.json` into a separate tokenizer directory. Set
`add_bos_token` to `false` in the copied `tokenizer_config.json`. The frozen
prompts already contain BOS. SGLang's `get_tokenizer` matched 0/128 frozen
ID lists before this change (two initial `2` IDs), 128/128 afterward.
This checks the tokenizer, not an attestation of the server's internal IDs.

Use `gemma4_endpoint_quality.py prepare` with SQuAD v1.1 dev and the frozen
128 cases. Verify `schedule.jsonl` SHA-256
`db10bf4c58c8c7c339b6d3109d11404c8ff9398c1f428a8c12a3c5764a7da591`.
Use [the manifest template](manifest.example.toml) with model ID `gemma`,
`dtype = "bf16"`, `quantization = "none"`, streaming completions, seed 42,
greedy sampling and EOS enabled. Replace the workload and set the objectives:

```toml
[workload]
kind = "fixed_schedule"
trace_file = "schedule.jsonl"
output_tokens_mean = 64
output_tokens_stddev = 0
request_count = 128
warmup_requests = 0
max_concurrency = 32
request_timeout_seconds = 120

[slo]
ttft_ms = 500.0
itl_ms = 50.0
last_content_ms = 1000.0
```

After `/v1/models` responds, issue one unrelated greedy completion (capital
of France, cap 16). Run `endpoint.py run` twice against that process with
separate output directories. Compare first pass to first pass and repeat
to repeat with `gemma4_endpoint_quality.py compare`. Never pool them:
the second pass reuses the same prompts. All trace timestamps are zero;
this measures a finite backlog under a concurrency cap, not sustained
open-loop capacity. ITL is the client content interval divided by the
remaining output token count, not the worst token gap. Last content excludes
terminal stream delivery.
