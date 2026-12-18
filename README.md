# Ribn

Ribn is a Rust inference engine for running text models on a single GPU. The current
server loads the Gemma 4 text tower from local SafeTensors or, on Linux CUDA,
[packed Qwen4](docs/serving.md#packed-qwen4) for raw completions and single-turn text chat. Linux CUDA is the
primary performance target; macOS Metal is the local and regression backend.
The CPU runner is a numerical reference, not a serving option.

## Try it

Use the Rust toolchain selected by [rust-toolchain.toml](rust-toolchain.toml).
These commands need neither a model nor a GPU:

```sh
cargo run --locked -p ribn-cli -- serve --help
cargo run --locked -p ribn-cli -- verify
```

`verify` checks a small CPU linear operation and scheduler prefix reuse.
It does not run a checkpoint, compare devices or measure serving speed.

For a standalone numerical program, try the [CPU tensor example](examples/tensor-cpu/README.md).
It scores feature vectors without loading a model or starting the engine.

For generation, build for your host:

```sh
# Linux with the CUDA toolkit, nvcc and a supported NVIDIA GPU (target: sm_89+)
cargo build --release --locked -p ribn-cli --features cuda

# Or macOS on Apple silicon
cargo build --release --locked -p ribn-cli
```

### Generate locally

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
GGUF support is limited to the pinned Qwen4-35B-A3B UD-IQ4_XS pair.

See the [source map](docs/architecture.md), [verification guide](docs/README.md)
and [roadmap](docs/roadmap.md) for implementation status and performance evidence.
