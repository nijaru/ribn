# Ribn

Ribn is developing a portable Rust tensor framework and inference engine.
You can run the engine today. The framework is at the standalone example
stage, not yet a library you can depend on.

- **Score feature vectors.** The [CPU example](examples/tensor-cpu/README.md)
  returns all scores or finds the best match using a bounded score buffer.
  It runs without a GPU or model weights.
- **Generate text on one GPU.** The CLI and HTTP server share an engine.
  Run Gemma 4 from local SafeTensors on CUDA or Metal, or
  [packed Qwen4](docs/serving.md#packed-qwen4) on Linux with CUDA.
  Both support raw completions and single-turn text chat.
  [Muse Glimmer](docs/serving.md#packed-glimmer) supports both on Linux
  CUDA. It preloads weights with 18 GiB free and streams them otherwise.
  Allow extra tokens for chat framing.

## Try it

Use the Rust toolchain selected by [rust-toolchain.toml](rust-toolchain.toml).
These commands need neither a model nor a GPU:

```sh
cargo run --locked -p ribn-cli -- serve --help
cargo run --locked -p ribn-cli -- verify
```

`verify` checks a small CPU linear operation and scheduler prefix reuse.
It does not run a checkpoint, compare devices or measure serving speed.

For generation, build for your host:

```sh
# Linux with the CUDA toolkit, nvcc and a supported NVIDIA GPU (target: sm_89+)
cargo build --release --locked -p ribn-cli --features cuda

# Or macOS on Apple silicon
cargo build --release --locked -p ribn-cli
```

### Generate locally

For [Gemma 4](#serve-gemma), pass the checkpoint directory:

```sh
target/release/ribn generate /path/to/checkpoint --prompt "The capital of France is" --max-tokens 8 --json
```

On Linux CUDA, use the two [pinned Qwen4 GGUF shards](docs/serving.md#packed-qwen4)
in order. No server is needed.

```sh
target/release/ribn generate "$RIBN_QWEN4_SHARD" --ple-shard "$RIBN_PLE_SHARD" \
  --prompt 'The capital of France is' --max-tokens 10
```

Add `--json` for token IDs and usage. To embed the same model in Rust,
see the [standalone application](crates/ribn-engine/examples/embedded.rs)
and [engine guide](docs/serving.md#embed-in-rust).

### Serve Gemma

Use a local **Gemma 4 E4B IT BF16** directory containing `config.json`,
`model.safetensors` and `tokenizer.json`. Keep `generation_config.json` with
it for special token IDs. Start a loopback server, then send a request
from another terminal:

```sh
target/release/ribn serve /path/to/checkpoint --model-name gemma \
  --max-model-len 2048 --max-concurrency 1
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"What is a prefix cache?"}],"max_tokens":64}'
```

The [serving guide](docs/serving.md) covers streaming, API limits and memory
settings. Ribn does not download models or expose a public network endpoint.
GGUF support is limited to the pinned Qwen4 UD-IQ4_XS pair and Glimmer UD-Q4_K_XL file.

See the [source map](docs/architecture.md), [verification guide](docs/README.md)
and [roadmap](docs/roadmap.md) for implementation status and performance evidence.
