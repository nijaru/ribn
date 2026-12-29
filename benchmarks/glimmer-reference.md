# Glimmer text decoder: numerical checks

Use `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` from Unsloth revision
`2dd5a0f81302c37277e463196ef0f0fe71d331ee`, SHA-256
`638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`.
Direct numerical tests check the header and layout. The engine also verifies the full payload digest.

```sh
export RIBN_GLIMMER_GGUF=/path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export RIBN_GLIMMER_REFERENCE=$(mktemp -d)
sha256sum "$RIBN_GLIMMER_GGUF"
OPENBLAS_NUM_THREADS=2 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full --window
cargo test --release --locked -p ribn-models --lib glimmer:: -- --include-ignored --nocapture
```

The [NumPy oracle](glimmer_reference.py) uses Python gguf dequantization,
F64 matrix products and complex rotations. The [Rust test](../crates/ribn-models/src/arch/glimmer/reference.rs)
unpacks Q4_K rows directly, uses F32 activations and widens dot products.
Both follow the [GGUF graph conventions](https://github.com/ggml-org/llama.cpp/blob/5595b906da7fe0e9b60bdfa70ad657db6ca9e230/src/models/muse-glimmer.cpp),
including folded norm weights, adjacent rotary pairs and post-norm epsilon
`1e-8`. This compares two implementations of that interpretation, not a run
of llama.cpp's quantized activation kernels.

For IDs `[1, 42, 12345, 42]`, compare every element of each finite row to
F32 exports. Absolute tolerances allow for rounding through nonlinear layers,
with a larger budget after 52 blocks. Linux x86-64 CPU results:

| Output | Elements per position | Max absolute error across positions | Limit |
| --- | ---: | ---: | ---: |
| First block residual | 6,656 | 2.87e-6 (rounded up) | 1e-4 |
| Final scaled, softcapped logits | 202,048 | 7.63e-6 (rounded up) | 1e-3 |

## Cached continuation across the window

The prompt is 2,045 copies of ID `1` followed by `[42, 12345, 42]`.
For the constant prefix, causal attention over identical values returns
that value regardless of the scores. By induction, one hidden row per layer
suffices for the prefix in exact arithmetic. Both implementations exploit
this shortcut but expand all keys before applying position-specific RoPE.
This is not a 2,048-row dense prefill test.

Rust keeps the 52 layers' keys and values between calls and restricts reads
to the last 2,048 positions except on every fourth layer. NumPy recomputes
the history with a mask derived from GGUF metadata. Compare all 202,048
logits with the same `1e-3` absolute limit and require equal greedy IDs
before feeding back each of the first two predictions.

| Zero-based position | Greedy ID | Max absolute error (rounded up) |
| ---: | ---: | ---: |
| 2,047 | 220 | 6.97e-5 |
| 2,048 | 28 | 1.05e-4 |
| 2,049 | 26 | 9.68e-5 |

A separate synthetic test isolates the first excluded key and value.
These tests do not qualify arbitrary long prompts, physical cache eviction,
tokenization, serving or speculative decoding.

## CUDA projections with host attention

With the same environment and oracle files, run on an idle Linux CUDA device:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib glimmer:: \
  -- --ignored --skip long --skip device_text --skip resident_reload \
  --skip capture_ --skip replay_decode --skip draft:: --test-threads=1 --nocapture
```

The projection-only [CUDA tests](../crates/ribn-cuda/src/glimmer/tests.rs) (`short_prompt`
and `cached_window`) stream one packed matrix
at a time. Eight warps compute one output dot directly from GGUF Q4_K blocks
and F32 inputs. All eight projections per layer and the vocabulary projection
run on the GPU. Embeddings, norms, rotary transforms, attention, cache, gating,
residuals, logit scaling and greedy selection remain on the host.

On RTX 4090, maximum absolute errors (rounded up) were `2.87e-6` for the first
block, `1.19e-5` for short logits and `1.06e-4` for the three window rows.
All greedy IDs matched. This verifies the packed projection arithmetic, not
resident weights, device attention or end-to-end inference speed.

## CUDA decoder blocks with streamed weights

The same command also runs `device_blocks` and `device_window`. All 52
blocks, final normalization and output projection run on CUDA. The host
supplies normalized embeddings and weights, then scales and softcaps logits
and selects greedy IDs. The window test checks device memory before and
after each append: only slots 0 then 1 change in the 39 local layers;
only slots 2,048 then 2,049 change in the 13 full-attention layers.
RoPE uses absolute positions even when local slots wrap.

On RTX 4090, maximum absolute errors (rounded up) were `2.87e-6` for the first
block, `1.01e-5` for short logits and `1.03e-4` across the three window rows.
All greedy IDs matched. These tests exercise the repeated-prefix shortcut
and two physical overwrites, not general prefill, resident-weight performance
or an engine integration.

## Literal text to CUDA logits

`Checkpoint::open_with_vocabulary` uses the digest-checked GGUF token table
and GPT-4o splitting. Literal encoding optionally prepends BOS (200000);
EOS (200001) and EOT (200008) stop generation. Literal encoding never applies chat framing.

```sh
cargo test --release --locked -p ribn-models --lib glimmer::tokenizer -- --ignored
OPENBLAS_NUM_THREADS=2 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full --text
cargo test --release --locked -p ribn-cuda --features cuda --lib glimmer::tests::device_text \
  -- --exact --ignored --nocapture
```

For the ordinary-text fixtures use `llama-tokenize` at `5595b906da7fe0e9b60bdfa70ad657db6ca9e230`
with `-m "$RIBN_GLIMMER_GGUF" --ids --stdin --no-escape --no-parse-special`.
The rank digest covers all 200,000 ordinary pieces decoded from the GGUF
byte alphabet, each prefixed with its little-endian u64 byte count. Test the
2,048 control spellings separately: Ribn encodes them as ordinary text even
where llama.cpp recognizes a whole control piece despite `--no-parse-special`.

For `The capital of France is` (no trailing newline), llama.cpp returned
`[200000, 954, 7963, 323, 11698, 373]`. NumPy uses these fixed IDs; the CUDA
test encodes the string through Ribn. All six greedy IDs matched and the
maximum absolute logit error was below `5.73e-6` on RTX 4090.

The [CUDA decoder](../crates/ribn-cuda/src/glimmer.rs) then appends its own
greedy choices while NumPy recomputes each complete prefix independently.
The last prompt row and two decode rows selected `13796`, `26`, `589`;
the decode rows had maximum absolute errors below `4.92e-6` and `6.38e-6`.
The same test rejects empty and out-of-vocabulary appends without advancing,
resets the lane and rechecks BOS logits. This qualifies one streamed lane,
not CLI or HTTP routing.

A lane holds at most 2,050 positions. Append multiple rows only through
position 2,047 inclusive; subsequent appends must be single tokens. Reset
retains allocations but starts attention at position zero. A failed device
submission invalidates the lane; discard the decoder rather than resetting it.

## Shared engine and raw completions

On an idle Linux CUDA device with `RIBN_GLIMMER_GGUF` set:

```sh
cargo test --release --locked -p ribn-engine --features cuda --lib glimmer::tests::literal_generation \
  -- --exact --ignored --nocapture
cargo build --release --locked -p ribn-cli --features cuda
python3 benchmarks/glimmer_endpoint.py
```

On RTX 4090 the engine rejected an overlength request and an assistant-only
chat, cancelled a dropped stream after its first token, then emitted
`[13796, 26, 589]` for the six-token prompt above. Drain recovered all
arena pages. The [endpoint check](glimmer_endpoint.py) matched CLI JSON,
non-streaming HTTP text and SSE from explicit IDs (` Paris. The`, length
stop, six input and three output tokens). Invalid IDs returned 400 and
Responses and Messages routes returned 404. This is a single-lane correctness
check, not a resident-weight or latency result.

## Single-turn structural chat

With the same environment and binary:

```sh
uv run --python 3.13 benchmarks/glimmer_chat.py
cargo test --release --locked -p ribn-models --lib glimmer::tokenizer -- --ignored
python3 benchmarks/glimmer_endpoint.py --chat
```

The [independent processor](glimmer_chat.py) renders the pinned GGUF Jinja
template with no clock or tools and uses Python tiktoken with GPT-4o
splitting and the GGUF ranks. The first run may fetch tiktoken's base
encoding for its split pattern. The six SHA-256 digests of little-endian
u32 IDs match the Rust processor for all strengths, the default, optional
system text, the strength override, control markers and media placeholders.

On RTX 4090, `Reply with just the number 7.` at low effort and temperature
zero used 149 prompt tokens and 53 generated tokens. Chat Completions
returned only `7` with a stop finish. With a 40-token budget the same
prompt returned empty content with a length finish. The ordinary endpoint
gate also truncates an SSE request at four generated tokens: only the
assistant role, length finish, usage and stream terminator reach the client.
Host contract tests cover visible SSE deltas after a filtered header and
malformed framing. No multi-turn, tools, media or latency claim follows.

## Distinct-token prefill and continuation

The long gate uses token ID `(7919 * position + 17) % 100000` at positions
0 through 2,049. NumPy computes the full causal sequence in F64, one query
head at a time to limit score storage. CUDA processes 2,048 prompt rows
without prefix expansion, then appends two teacher-forced tokens separately.
The test checks all 202,048 logits and the greedy ID at positions 2,047,
2,048 and 2,049, plus the physical slot changes described above. The greedy
IDs are checked, not fed back.

```sh
OPENBLAS_NUM_THREADS=12 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full --long
cargo test --release --locked -p ribn-cuda --features cuda --lib glimmer::tests::device_long \
  -- --exact --ignored --nocapture
```

With [four-head attention](glimmer-serving.md#four-head-attention) on RTX 4090
the maximum absolute errors were `7.66e-5`, `7.73e-5` and `1.22e-4` (rounded up), below `1e-3`. Greedy IDs and slot checks passed.
The streamed decoder tests retain layer zero's 14 tensors across steps and
upload the remaining layers and output weights on demand. Only the last
prompt row reaches the vocabulary projection in the window and long cases.

## DFlash context injection

Use the same pinned target and the [matching assistant](glimmer-serving.md#dflash-width-and-rejection).
Set `RIBN_GLIMMER_DRAFT` to the sidecar file. Both the independent
oracle and the CUDA test authenticate both artifacts by SHA-256.
Use a fresh directory, separate from the window and long fixtures:

```sh
export RIBN_GLIMMER_REFERENCE=$(mktemp -d)
OPENBLAS_NUM_THREADS=2 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full --draft "$RIBN_GLIMMER_DRAFT"
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::draft::context_injection -- --ignored --exact --nocapture
```

Capture the four-token fixture's residual rows entering target layers
2/14/26/38/50. Concatenate in that order and compare all 33,280 values
per row. Check the raw FC projection separately so RMS normalization
cannot hide a scale error. The 6,656-wide normalized result feeds each
assistant layer's own K and V projections. Normalize K per 128-value
head, then rotate pairs (j, j+64) at absolute positions with base 500,000.
V stays unnormalized and unrotated. See the
[upstream injection graph](https://github.com/ggml-org/llama.cpp/blob/6a72ead/src/models/dflash.cpp#L419-L449).

Use four rows at once, two pairs and four singleton appends. For the
first pair, run four target inputs with a deliberately different suffix,
commit all five taps for the first two rows and recompute the last two
positions. After each injection check that every later assistant KV
slot is still zero. Compare the final keys and values of all five layers
with the independent F64 computation exported as F32. This tests a
prescribed commit length, not an assistant or scheduler acceptance decision.

On RTX 4090 the largest absolute differences across the three schedules
were 9.16e-5 for the residuals, 2.45e-4 before FC normalization, 7.75e-7
after it and 3.36e-6 for assistant KV (limit 1e-3). The regenerated
target block and logit files matched their earlier SHA-256 hashes.
With resident weights and captured rows already on device, synchronized
median injection times over 21 calls with the interleaved SDPA cache
were 277/269/331 µs for 1/2/4 rows.
These include projection, normalization, position setup, rotation and
cache writes, not target capture, proposal generation or verification.
The test allocates 80 MiB of F32 assistant KV. No production cache
or serving mode is qualified.

## DFlash noncausal proposals

The same oracle now produces the five residual files, `assistant.f32`
and `selector.f32`. Regenerate older fixtures before running:

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::draft::proposal::noncausal_block -- --ignored --exact --nocapture
```

Use the final target greedy token and three masks (201818), starting at
position four. The pinned GGUF shares the target's **raw** embeddings
and output matrix, not its input RMSNorm, logit scale or softcap.
Each of the five [decoder layers](https://github.com/ggml-org/llama.cpp/blob/6a72ead/src/models/dflash.cpp#L515-L654)
has two residual branches. In each, project the RMS-normalized input
once to get both sets of dynamic coefficients. Apply one convolution
before attention or SwiGLU and one to its projected output before adding
the residual. Tap zero reads the current row and tap one the previous
row, with zero left padding at the block boundary. Add the destination
row's dynamic coefficient per group of 16 to the learned per-channel
base. All queries see the four injected rows **and** all four noisy rows.
The existing paged SDPA kernel gets one inclusive limit for every query;
RoPE still uses each query's own position. Check that scratch writes
change neither the committed prefix nor slots past the noisy block.
Then prescribe commit lengths one through four and compare all five
layers' committed KV bit for bit against fresh singleton reconstruction.
The next proposals must also agree.

The [selector](https://github.com/ggml-org/llama.cpp/blob/6a72ead/src/models/dflash2.cpp#L141-L211)
uses the final normalized state for both projections. For each mask, take
the raw head's top 16. Add the dot product of each successor vector with
the elementwise product of the predecessor vector and rank-256 hidden
projection. Start with the anchor, then use the previous **corrected**
winner. The gate reads only the needed BF16 table rows on the host.
Compare all candidate IDs, corrected scores and selected IDs against
NumPy. A separate synthetic test forces a non-top-1 first choice and
checks its effect on the next proposal.

On RTX 4090, all four 202,048-wide assistant logit rows matched greedy
IDs and stayed within 1.34e-5 maximum absolute error. Selector scores
were within 1.15e-5. Both use the 1e-3 absolute gate. For unnormalized
intermediate residuals only, use `1e-3 + 1e-5 * abs(reference)` per
element: magnitudes reach 19,355, where one F32 ULP exceeds 1e-3.
Maximum absolute residual differences by layer were 1.84e-4, 2.06e-4,
7.33e-4, 1.47e-3 and 9.77e-3 (at most 98.1% of the mixed bound).
Median four-row injection plus proposal generation and selection was
4.65 ms over 21 synchronized calls with captured taps on device.
See [complete rounds](glimmer-serving.md#ribn-greedy-rounds) for
acceptance and target verification.

## Four-column resident verification

These CUDA tests use the same pinned pair. For the first command use the
[`--full --draft` fixtures](#dflash-context-injection). For the second,
point `RIBN_GLIMMER_REFERENCE` at the separate
[`--full --long` fixtures](#distinct-token-prefill-and-continuation).
Keep `RIBN_GLIMMER_DRAFT` set for both.

```sh
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::draft::proposal:: -- --ignored --test-threads=1 --nocapture
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::draft::packed::packed_long -- --ignored --exact --nocapture
```

[Prepare](../crates/ribn-cuda/src/glimmer/tests/draft/packed.rs) the
417 target and 36 assistant Q4_K matrices once, reusing one temporary
buffer sized for the shared head. Keep the original quantization and
byte count. For each block index, group four adjacent output columns.
Store their four 16-byte headers separately from the payload, transposing
the six-bit factors so each lane gets two groups for all four columns.
Interleave the payload by 32-bit word. The
[verification kernel](../crates/ribn-cuda/kernels/glimmer_verify.cuh)
shares activation loads across columns while preserving the original
eight-warp reduction order. Pad incomplete four-row tiles and discard
padding. Expand directly into the F32 SGEMM tile or grouped integer
workspace for dense prefill. No request-time conversion back to GGUF.
Check the second 128-column tile of layer zero's K projection and
the full matrix's centered bytes and group factors bit for bit against
native expansion. To isolate MMA fragment ordering, signed recombination
and the partial final row tile without a checkpoint, run the ignored
`glimmer::tests::draft::packed::grouped_projection` test. It checks
both layouts against exact integer products rounded once to F32.
Run the usual partial-tile, prefill boundary and physical cache checks.

Only the assistant readback changes. A stable radix sort returns 16
scores and IDs per 1,024 entries. Any omitted score already has at
least 16 predecessors in its own block. Merge in block order so equal
scores still prefer lower IDs. Map all nonfinite inputs to positive
infinity for sorting and reject such a result before selection. Check
signed-zero ties, cross-block ties, the partial final block, NaNs and
both infinities. Compare the merged shortlist against the complete
host scan before checking the independent proposal oracle. The target
still validates every logit.

On RTX 4090 both layouts passed the proposal and rejection checks above.
Median injection plus proposal and selection was 4.73 ms native vs
3.48 ms converted in the same run. The converted target stayed within
1.53e-4 on all three long rows. With the [long chat replay](#long-chat-replay)
environment, run `glimmer::tests::draft::packed::packed_prefill_replay`
instead of `packed_long` to compare the converted target against the
trusted ordinary capture. Maximum absolute error was zero over 30 rows.
See the
[paired decoder timings](glimmer-serving.md#four-column-resident-rounds)
for the combined effect, including prefill and rejected work.

## Common-history decode replay

For packed kernel changes, compare the 168-token fixed-date chat fixture
(2026-12-25) and 128 greedy continuations with a trusted resident CUDA build.
Use the same test source in both builds. For the first comparison, overlay
`crates/ribn-cuda/src/glimmer/tests.rs` on `7446be1b` in a disposable
baseline checkout. Use separate build directories and the same absolute
path to a **new** file under an ignored results directory.

```sh
export RIBN_GLIMMER_REPLAY=/absolute/path/to/new-baseline.f32
# Baseline checkout only, with the pinned RIBN_GLIMMER_GGUF:
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::capture_decode -- --ignored --exact --nocapture
# Candidate checkout:
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::replay_decode -- --ignored --exact --nocapture
```

Capture writes 129 rows of 202,048 little-endian F32 logits. Replay
checks finite values, maximum absolute difference below 1e-3 and greedy
agreement on every row, feeding back the baseline choice. The
[eight-warp kernel](glimmer-serving.md#packed-decode) matched all choices
with worst error 2.021e-5. With [split attention](glimmer-serving.md#decode-launch-and-attention-costs)
the same replay matched all choices with worst error 2.319e-5.
This verifies a real decode history against the
previous implementation, not an independent oracle or output quality.

### Long chat replay

The 168-token capture bypasses dense long prefill. For changes to that
path, also capture a separate file with the trusted corrected build
(`38f934ed` plus the new test source). Run the same two commands above
with these substitutions, retaining `--exact`:

- `RIBN_GLIMMER_PREFILL_REPLAY` instead of `RIBN_GLIMMER_REPLAY`, pointing
  to a different, initially nonexistent file.
- `capture_decode_prefill` and `replay_decode_prefill` as test names.

Each of six fixed-date chats starts with an independent reset. The
fixture uses repeated context padding and count, digit, code and science
questions at 552, 1,064, 1,800, 1,056, 643 and 1,557 tokens respectively.
Compare the final prompt row and four teacher-forced continuations per
chat (30 full F32 vocabulary rows total). Require finite logits, greedy
agreement and maximum absolute error below 1e-3. A same-build replay
matched exactly on RTX 4090. This is a differential regression check,
not an independent reference or task-quality assessment. It caught
[grouped integer projections](glimmer-serving.md#grouped-integer-projections-rejected)
that passed the distinct-token oracle.

### Independent long chat logits

Use the same 30-row **trusted** replay as teacher input, not a new
candidate capture. The numerical oracle shares the Rust prompt IDs
but not the CUDA decoder implementation. It checks the pinned GGUF
payload, the exact prompt batch and the shape and finiteness of the
capture. Record its printed SHA-256 with the results. For this run
the capture was `b6c778bf8fab20a891e6c9ef727fff8c75aece4ccfef9e67e5bd1b741f9fba28`.

```sh
# Keep RIBN_GLIMMER_GGUF and RIBN_GLIMMER_PREFILL_REPLAY from above.
export RIBN_GLIMMER_REFERENCE=$(mktemp -d)
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::capture_decode_prefill_prompts -- --ignored --exact
OPENBLAS_NUM_THREADS=8 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full \
  --prefill "$RIBN_GLIMMER_PREFILL_REPLAY"
```

The first command only exports the six fixed prompts. The second
appends four teacher choices to each prompt in memory. A causal forward
can then check the final prompt row and next four rows without a
second decode implementation. The [prefix batch](glimmer_prefill.py)
uses one row per distinct token prefix (1,895 instead of 6,696).
RoPE uses the logical position along each path. Attention sees only
that row and its ancestors; repeated padding at different positions
is **not** collapsed. Gather the last five rows per path in replay
order and project all 202,048 scores. Check every greedy choice,
including the fifth, and require finite logits and maximum absolute
error <1e-3. No generated IDs or text are printed.

Unlike the other fixtures, keep `prefill.f64` in little-endian F64
through comparison. The oracle uses a fresh file and returns failure
on disagreement even though it retains the reference for diagnosis.
Do not pass this file to the F32 CUDA replay reader. To compare a new
30-row F32 capture after the same-history replay, run:

```sh
uv run --with-requirements benchmarks/requirements-host.txt \
  benchmarks/glimmer_prefill.py "$RIBN_GLIMMER_REFERENCE/prefill.f64" \
  /path/to/candidate.f32 --replay "$RIBN_GLIMMER_PREFILL_REPLAY"
```

With `--replay`, both comparisons must pass. The report counts
individual logits that miss the CUDA bound, how many moved closer to
F64 and how many already missed the independent gate in the trusted
capture. It also reports where the reference and replay are at least
2e-3 apart, so no value can be strictly within 1e-3 of both. These
counts are diagnostic only. Omit `--replay` to check just the independent
gate.

A candidate captured on its own greedy trajectory is comparable only
through the first divergent choice. On divergence fail the gate and
use the trusted history for subsequent attribution. This checks
arithmetic, not tokenization, answer quality or endpoint latency.

**The split FP16 baseline failed this independent gate** on RTX 4090.
It matched the trusted CUDA replay exactly. Of 30 rows, three
in the 1,064-token case and one in the 1,557-token case exceeded the
limit (109 logits in all). All greedy choices matched. Recomputing
the 1,064-token case alone with the earlier dense causal mask
(`f625d6a2`, same inputs, last five rows in F64) matched the batched
reference within 6.40e-13 and reproduced the 1.56e-3 error. A passing
differential check does not guarantee agreement with the oracle.

For the controls below, keep the same six prompts, teacher choices,
KV, attention, singleton continuations and packed output projection.
Change only the dense prefill projections. Force tiled F32 SGEMM
instead of the corrected split FP16 path or substitute the
[grouped integer probes](glimmer-serving.md#grouped-integer-projections-rejected).
Maximum absolute error against F64 over five rows per case, rounded up:

| Prompt tokens | Split FP16 | F32 SGEMM | Two bytes | Three bytes |
| ---: | ---: | ---: | ---: | ---: |
| 552 | 3.20e-4 | 1.93e-4 | 1.26e-2 | 2.84e-4 |
| 1,064 | 1.56e-3 | 9.34e-4 | 3.40e-2 | 1.58e-3 |
| 1,800 | 9.95e-4 | 6.72e-4 | 1.65e-2 | 1.23e-3 |
| 1,056 | 5.69e-4 | 6.24e-4 | 2.35e-2 | 7.49e-4 |
| 643 | 2.88e-4 | 5.32e-4 | 6.44e-3 | 4.75e-4 |
| 1,557 | 1.39e-3 | 5.78e-4 | 1.83e-2 | 7.24e-4 |

All four produced finite logits and identical winners. Of these, only
F32 SGEMM passed every independent comparison. It differed from the
historical CUDA capture by up to 1.44e-3, so switching back would fail
the existing replay gate.

Two additional controls changed only one projection family at a time:

| F32 SGEMM during prefill | Other projections | Max vs F64 | Max vs CUDA capture |
| --- | --- | ---: | ---: |
| Attention projections | Split FP16 | 9.95e-4 | 1.64e-3 |
| FFN projections | Split FP16 | 1.56e-3 | 8.33e-4 |

Both matched all greedy choices. Attention projections are the first
place to look for error growth, not a proven sole cause. Changing the
FFN also changed which histories missed. **No tested configuration
passed both logit gates.** No change to serving dispatch.

Local receipts: `benchmarks/results/qualification/glimmer-masks-f625d6a2/`
(`pref64.log`, `iso.log`, `candidates.log`, `parts_check.log`, `compare/`,
`chat/prefill.f64` and F32 captures).

### Layer and reduction controls

On RTX 4090, trace the 52 blocks at positions 0, 32, half the prompt
length (rounded down), the last prompt row and four cached continuation
rows. Gather the same logical positions from the F64 prefix batch. With
taps enabled the logits still matched the previous split and attention
SGEMM captures byte for byte, and the F64 file kept its digest.

To separate local error from inherited error, apply each projection to
the **same** four sampled prefill activations per chat from the split
run. Use the normalized block input for Q/K/V/gate and the gated
attention result for the output projection. Shadow GEMMs still use the
entire prompt shape. Recompute the sampled dots with dequantized weights
in F64. Median relative L2 error per row, in parts per million
(1,248 rows per projection, including shared prefixes):

| Projection | Split | Split, shorter sums | F32 SGEMM |
| --- | ---: | ---: | ---: |
| Q | 1.46 | 0.81 | 0.30 |
| K | 1.87 | 0.81 | 0.28 |
| V | 2.19 | 0.88 | 0.35 |
| Gate | 1.32 | 0.74 | 0.24 |
| Output | 1.60 | 0.91 | 0.39 |

Shorter sums split only the high × high reduction into consecutive
512-element cuBLAS products, each adding to the F32 output initialized
by the unchanged cross terms. At layers 0, 8, 16, 24, 32, 40, 48 and 51,
reproducing the three split products in F64 gave median errors of
0.019–0.040 ppm across projections. The omitted low × low term alone
was 0.014–0.029 ppm. The executed GEMMs account for much more local
error than the split representation. This does not identify a particular
hardware rounding mode or cuBLAS algorithm.

Error also grows downstream. Across the six last prompt rows the median
relative residual error after blocks 0, 26, 31 and 39 (zero-based)
was 1.2, 6.6, 15.1 and 41.4 ppm. For the worst 1,064-token continuation,
block 27's attention update multiplied absolute RMS residual error by
3.75. The failing 1,557-token prompt row already had 30 ppm relative
error by block 23. No single block explains both failures.

Cross the shorter sums and attention SGEMM controls with a rotary
control: compute frequencies, phases and sine/cosine in F64 for both
queries and keys, round coefficients once to F32, and retain F32
rotation arithmetic. This affects cached continuations too. The GEMM
changes affect only dense prefill. No latency claim for these probes.

### Observation-log control

Keep a separate reference directory for three held-out chats. Instead
of repeated padding, they share a growing list of station measurements.
Ask for retrieval, code and an explanation at 1,010, 1,494 and 1,662
tokens respectively. This checks different inputs, not three independent
domains. The 15 rows are **not** part of the historical 30-row file.

```sh
export RIBN_GLIMMER_REFERENCE=$(mktemp -d)
export RIBN_GLIMMER_OBSERVATIONS="$RIBN_GLIMMER_REFERENCE/observations.f32"
# Use the trusted decoder for this capture, never the candidate.
for test in capture_observation_prompts capture_observations; do
  cargo test --release --locked -p ribn-cuda --features cuda --lib \
    "glimmer::tests::$test" -- --ignored --exact || exit 1
done
OPENBLAS_NUM_THREADS=8 uv run --python 3.13 benchmarks/glimmer_reference.py \
  "$RIBN_GLIMMER_GGUF" "$RIBN_GLIMMER_REFERENCE" --full --observations \
  --prefill "$RIBN_GLIMMER_OBSERVATIONS"
```

As above, failure still saves the F64 reference. Use `--observations`
on `glimmer_prefill.py` for comparisons. The prompt exporter needs
only the pinned GGUF. The second test requires resident CUDA and
writes greedy outputs to a new file. Keep the teacher fixed when
evaluating changes; do not use a divergent suffix for attribution.
The split teacher here (`7cb11986` decoder) had SHA-256
`f0c4bac37b00ca7027067ad332ff1dc259e1c0fc8e418c6875263505ade42029`.

### Long-chat results across both fixtures

Peak absolute logit error against F64 on RTX 4090, rounded up. All
eight variants produced finite logits and agreed with all 45 greedy
choices. The observation-log runs repeated the same-input projection
check: across the five projections the median local errors were
2.17–2.88 ppm for split and 0.69–0.87 ppm with shorter sums.

| Dense prefill | Rotary coefficients | Padded | Observations |
| --- | --- | ---: | ---: |
| Split (baseline) | F32 | 1.56e-3 | 3.87e-3 |
| F32 attention projections | F32 | 9.95e-4 | 2.21e-3 |
| Shorter attention sums | F32 | 1.51e-3 | 2.80e-3 |
| Shorter sums throughout | F32 | 1.29e-3 | 1.71e-3 |
| Split | F64 → F32 | 1.35e-3 | 2.59e-3 |
| F32 attention projections | F64 → F32 | 5.53e-4 | 1.07e-3 |
| Shorter attention sums | F64 → F32 | 5.74e-4 | 1.16e-3 |
| Shorter sums throughout | F64 → F32 | 3.18e-4 | 3.31e-4 |

Only the last probe passed F64 on both sets. It **failed historical
replay** by reaching 1.24e-3. Of 25 individual replay misses across
four rows, 24 were already outside the F64 bound in the historical
capture. All 25 moved closer to F64, as implied by the probe's peak
error below half the tolerance. The historical and F64 bounds overlap
on every padded logit; the problem there is not mathematical
incompatibility.

On the observation logs the split decoder missed F64 on three rows,
including the final prompt row at 1,662 tokens. At 19 logits of the
1,494-token case and two of the 1,662-token case, its error exceeded
2e-3. **Do not add this new teacher as a second numerical bound** on
those histories: agreement with it and F64 would be impossible.
Keep it as an input-history control. This finding does not change
either existing replay gate. No dispatch change or speed qualification.

Local receipts: `benchmarks/results/qualification/glimmer-layer-7cb11986/`
(`device-commands.txt`, `matched.log`, `freshmatched.log`, `growth.log`,
`variants.log`, `segments.log`, `conflict.log`, `holdout.log`, traces and captures).

### Adjudicating long-prefill corrections

Keep strict replay for ordinary regression testing. For a deliberate
arithmetic correction, report the strict result **and** run
[`glimmer_corrections.py`](glimmer_corrections.py). It can classify a
historical miss as a correction, not turn it into a strict pass:

- Require finite logits, absolute error **<1e-3 against F64** at every
  coordinate and the same greedy winners as both F64 and the teacher
  on all 45 rows, including the last winner in each chat.
- On the six padded chats, identify misses by the original F32 replay
  subtraction. **Every** miss must have strictly smaller absolute
  error against F64 than the teacher at that coordinate. A tie or one
  regression fails, regardless of improvements elsewhere. This does
  not require improvement at every sub-threshold coordinate.
- The observation logs are an independent accuracy check, not another
  CUDA score bound. Both teachers and both F64 arrays must match the
  pinned SHA-256 digests. Regenerating numerically similar files on
  another host does not establish byte identity.

Use one resident decoder and a verified checkpoint for the entire
candidate. Keep the build revision, settings and printed capture hash
together. The file contains the six padded chats followed by the
three observation logs; never splice different implementations.
Candidate generation follows greedy history: the first divergence
fails the comparison, so a pass implies identical input histories.
On failure do not attribute differences after a divergent choice
without teacher forcing.

```sh
export RIBN_GLIMMER_CANDIDATE="$(mktemp -d)/candidate.f32"
cargo test --release --locked -p ribn-cuda --features cuda --lib \
  glimmer::tests::capture_prefill_candidate -- --ignored --exact
uv run --with-requirements benchmarks/requirements-host.txt \
  benchmarks/glimmer_corrections.py "$RIBN_GLIMMER_CANDIDATE" \
  --padded "$PADDED_DIR/prefill.f64" "$RIBN_GLIMMER_PREFILL_REPLAY" \
  --observations "$OBS_DIR/prefill.f64" "$RIBN_GLIMMER_OBSERVATIONS"
```

Here `PADDED_DIR` and `OBS_DIR` are the two reference directories from
the preceding checks. The candidate must be a fresh file. Keep the
original CUDA capture and the short decode replay unchanged.

Only shorter sums throughout plus F64-derived coefficients passed
when pairing the two archived captures per configuration above.
On RTX 4090 the same probe applied to `a23d642b` reproduced all 45
rows byte for byte in **one** resident decoder (candidate SHA-256
`1f65436dae7a85a41f1e696f9368cf6cabaa2a8c261c88e559dd29a839384d32`).
The correction check passed. The separate strict long replay still
failed at 1.24e-3; the 129-row short replay passed at 1.16e-4.
`resident_long` passed physical KV, dispatch boundaries and 2,048+2
with a peak of 2.32e-5 on the three long rows. This qualifies the
numerical probe, not a change to the serving default.

Local receipts under `benchmarks/results/qualification/`:
`glimmer-judge-cdfc5c45/` (offline) and `glimmer-check-a23d642b/`
(`checks.log`, `candidate.f32`, `decision.log`; use `seg.rs` with
`FULLCHUNK=1` and `rotary.cuh` from the layer controls, keeping
the committed test module).

#### Cost of the accurate control

On the same RTX 4090, compare unmodified `a23d642b` to the probe
without taps or environment dispatch. This timing build also reproduced
the 45-row capture byte for byte. Run separate release test
processes in baseline/probe/probe/baseline order. Per process, warm
one cycle, then time three cycles of 168, 1,064 and 1,800 prompt
tokens, resetting before each prompt. The short control is the first
168 IDs of the 552-token fixture; the other two are complete padded
chats. Time resident `Decoder::append` through host logits, then 32
greedy singleton appends including host selection. Generated sequence
fingerprints matched. Medians across six warm samples per variant:

| Prompt tokens | First row ms, baseline → probe | Decode ms/token, baseline → probe |
| ---: | ---: | ---: |
| 168 | 365 → 367 | 19.77 → 20.05 |
| 1,064 | 1,346 → 1,517 | 20.21 → 20.52 |
| 1,800 | 2,217 → 2,488 | 20.56 → 20.85 |

Long prefill took 12–13% **more** time in both orders. Keep this
as an accuracy control, not a faster default. These are decoder
measurements, not engine or HTTP latency. See `cost.rs`, `perf.rs`
and `times.log` in the same receipt directory.

## Integrated long-prefill correction

The [grouped decoder](../crates/ribn-cuda/src/glimmer/prefill.rs)
reproduced the fused probe's 45-row capture byte for byte on RTX 4090
(SHA-256 `4d71e2a90366be3aa54e167552eaa58ba1ae153b080ccbe5f5848c2b213c9880`).
The independent maxima were 4.12e-4 across the six padded chats and
4.58e-4 across three observation logs (rounded up). All greedy choices
matched both teachers and F64.

**Strict historical replay failed** at step 25, peak 1.5790462e-3.
Of 367 misses, 93 already exceeded the independent bound in the
teacher. All 367 moved closer to F64. This passes the
[correction rule](#adjudicating-long-prefill-corrections) without
changing any capture or tolerance. Keep running both checks. The
separate 129-row short replay passed at 1.16e-4.

Local receipts: `benchmarks/results/qualification/glimmer-fused-15951c2d/`
(`candidate.f32`, `candidate.judge`, `gates.log`, `hashes`).

## Resident execution

With at least 18 GiB free on RTX 4090, substitute
`glimmer::tests::resident_long` in the long gate. The test checks all 730
decoder and output tensors are resident before prefill and after each step.
Embedding lookup remains on the host. The resident gate requires cuBLAS
to exercise grouped prefill and tiled attention.
Maximum absolute errors at positions 2047–2049 were 1.29e-5, 6.68e-6 and
8.51e-6 (rounded up). Greedy IDs and physical slot checks passed. The
same decoder compares every element of 33-row [tiled F32](glimmer-serving.md#tiled-short-prefill)
attention-output, FFN-up and FFN-down projections against packed dots,
including the partial final tiles. For the same three projection widths,
[packed row and column tiles](glimmer-serving.md#packed-row-and-column-tiles)
at 2–7 rows must match independent one-row calls bit for bit in every
column, including partial final tiles of one, two and three rows.
It also compares one-shot prefixes with
single-token appends across 31–33, 127–129, 159–161, 192–194 and 511–513
rows. All greedy IDs matched. Worst absolute logit error across those
boundaries was 2.08e-5 (rounded up). Two successive 193-row appends
and the next singleton also matched a one-shot 386-row prompt and
continuation within 1e-3. This exercises grouped projections with
offset-aware attention. Without a loadable cuBLAS library, resident
serving retains packed projections.

On an exclusive 24 GiB device, `glimmer::tests::resident_admission`
reserves device memory before automatic placement, verifies free
memory is within 32 MiB above the 18 GiB floor and holds the reservation
through the 2,048+2 oracle. On RTX 4090 it passed at 18,446 MiB free
(14 MiB above the floor). This is a capacity check for one decoder,
not a measurement of peak memory.

Run `glimmer::tests::resident_reload` separately or with `resident_long`
using `--test-threads=1`. It requires two successive automatic loads to
retain all 730 tensors. Before synchronizing at placement selection,
a second load could see only 9,230 MiB free; synchronizing the default
stream recovered 23,694 MiB on the same device.

The engine selects this placement at startup when at least 18 GiB is free.
The engine cancellation and drain test, CLI JSON, raw HTTP, truncated SSE
and 53-token chat checks passed on the resident path. To repeat the short
timing check with the release binary, run:

```sh
python3 benchmarks/glimmer_endpoint.py --timing
```

On an otherwise idle RTX 4090, `nvidia-smi` reported 14,850 MiB for the
server at readiness. After one untimed matching request, three serial
loopback completions took 216.00, 216.42 and 216.83 ms. Each measured a new
HTTP connection through JSON decoding, with six input tokens, three greedy
output tokens and the text and usage checks above. Startup is excluded.
The low-memory path also passed the fixture (866 MiB at readiness); other
GPU traffic overlapped that run, so its timings are not a matched baseline.
These short requests measure neither sustained decode nor competitive speed.
