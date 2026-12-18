# Which designs should Ribn adopt?

Compare two independent uses: an application embedding or serving inference,
and a Rust developer writing numerical programs. The [tensor review](tensor-design.md#build-versus-adopt)
covers the author's API. The [source comparison](tensor-tradeoffs.md)
traces storage aliases, runtime checks and device handoffs. This document
compares execution mechanisms.

These are alternatives, not planned dependencies. Check whether an option
removes device-specific work from a second caller or model, including setup,
conversions and maintenance. Refresh the linked revisions before adoption.
Use the [acceptance matrix](roadmap.md#first-competitive-acceptance-matrix)
for claims about performance.

## Engine decisions

| Question | Source precedent | Decision for Ribn |
| --- | --- | --- |
| Can a local engine reuse work without reusing the wrong history? | [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/e24105dc935c74598eb405540d3b7b37a68df1c3/src/llama-context.cpp) checks compatibility before reusing graph infrastructure. | Distinguish a reusable plan from a reusable sequence. Equal shapes can share a plan without sharing any tokens or recurrent state. |
| How do we retire overlapped steps? | [vLLM](https://github.com/vllm-project/vllm/blob/2bb0055ea8eb580baa5d77daab5cf565b9c191c7/vllm/v1/engine/core.py#L831) queues futures with scheduler output and processes aborts before settlement. [SGLang](https://github.com/sgl-project/sglang/blob/9b0ad089062627f263a7148faf3ed223973baab3/python/sglang/srt/managers/scheduler.py#L1567) tracks launched steps whose results are still pending. | Keep the accepted row mapping with its result. Resolve cancellation against that mapping, never the next batch. Do not introduce an overlap queue on the synchronous path. |
| When can a cancelled request release resources? | [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/90213aa95cb8c35a180533e2adb7cfb8080ec108/tensorrt_llm/_torch/pyexecutor/py_executor.py#L15678) protects transfer claims at termination. [mistral.rs](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/paged_attention/scheduler.rs#L1426) clears staged speculative tokens and tracks deferred releases. | Stop delivery separately from retiring physical claims. A free request slot is not evidence that device storage can be overwritten. |
| Does a shared execution engine require one scheduler? | [MAX](https://github.com/modular/modular/blob/8d17e033b5870ec6576bbc3ef15152f601c6a96f/max/python/max/serve/scheduler/__init__.py#L157) selects different schedulers for embeddings and text. | Share resource limits and completion rules. Let embeddings finish as a batch while generation advances continuations. No token loop in the compute library. |

For local UX, compare the steps from a supported checkpoint to a first result:
installation dependencies, explicit device choice, memory errors, first output
and cancellation. A Rust caller should not have to start the HTTP server.
For serving, compare admitted work, latency under load and recovery, not just
the speed of a successful isolated call. Neither case requires Ribn to own a
new language or to reproduce every facility in MAX.

## What to borrow from Mojo

Modular's [INT4 example](https://github.com/modular/modular/blob/8d17e033b5870ec6576bbc3ef15152f601c6a96f/max/examples/gpu-tensor-cores/int4_matmul.mojo#L23)
packs weights on the host in the order the device loader consumes them and
decodes packed words into BF16 fragments. The useful unit to port is the
packer and kernel together, not just the multiply loop. Bind an artifact to
its encoding, packing revision and geometry. Charge conversion time and peak
resident bytes when comparing it with a kernel that reads checkpoint bytes
directly. This example does not establish compatibility with Qwen4's GGUF
encodings or a language-level performance advantage.

## Build, adopt or integrate?

| Candidate | What the implementation buys | Integration question |
| --- | --- | --- |
| [Candle custom operations](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/custom_op.rs) | Per-device operations over storage and layouts, an appealing route for adding a missing primitive. | Can the consuming model avoid intermediate storage across operations? If most of the model becomes one opaque custom op, compare direct integration instead. |
| [Burn fusion](https://github.com/tracel-ai/burn/blob/e967b0bb097c920e22d2a2a9f3bcbddff43b655c/crates/burn-fusion/src/stream/execution/processor.rs) | A stream processor can defer, explore and reuse execution plans. | Can the chosen backend bound preparation and workspace before admission, including native specializations? Prefer it over a new fusion engine if so. |
| [MLX arrays](https://github.com/ml-explore/mlx/blob/3ae922c8452bdfbf8b300fc2dce57b582a0f4919/mlx/array.h) and [evaluation](https://github.com/ml-explore/mlx/blob/3ae922c8452bdfbf8b300fc2dce57b582a0f4919/mlx/transforms.cpp) | Lazy composition, donation and dependency tracking across streams. | A good frontend reference. If adopting on Apple, compare a complete prepared region against direct Metal rather than wrapping every array twice. |
| [Zyx tape](https://github.com/zk4x/zyx/blob/5e416ed70f04651ab43983cd2fb1100800a12ebf/zyx/src/tape.rs) | Promoted inputs separate changing buffers from replayable graph structure. | Use an explicit boundary for repeated computation. General lazy evaluation need not ship before the first reusable region. |
| [PyTorch CUDA graph trees](https://github.com/pytorch/pytorch/blob/14c2ead9282f688632e7e0e045cca8b53ca7b0e6/torch/_inductor/cudagraph_trees.py#L22) | Tracks live outputs and allocator state across replays. | Offer caller-owned output destinations before adding transparent replay across arbitrary live tensor handles. |

### Luminal is the strongest alternative to owning a planner

[Luminal's CUDA runtime](https://github.com/luminal-ai/luminal/blob/41b70da06a85697069acaa16e01bb1444c1bcc3e/crates/luminal_cuda_lite/src/runtime.rs)
accepts external pointers and a borrowed stream, reports arena requirements
and can enqueue a warmed zero-copy plan. Its caller must retain the stream,
bindings, arena and staging through completion. Its [bufferizer](https://github.com/luminal-ai/luminal/blob/41b70da06a85697069acaa16e01bb1444c1bcc3e/src/buffer/bufferize.rs)
checks writability and conflicting reads before in-place reuse. These are
reasons to consider integrating a whole region before writing equivalents.

The [kernel interface](https://github.com/luminal-ai/luminal/blob/41b70da06a85697069acaa16e01bb1444c1bcc3e/crates/luminal_cuda_lite/src/kernels.rs#L482)
generates source. The [lowered form](https://github.com/luminal-ai/luminal/blob/41b70da06a85697069acaa16e01bb1444c1bcc3e/crates/luminal_cuda_lite/src/lowered.rs)
can hold precompiled PTX, but custom host operations without portable call
records are process-local. These are different constraints: a process-local
integration can be useful even if it cannot export a standalone plan.

For a proposed replacement, trace a packed region from import through binding,
submission and reuse. Identify who owns every conversion, temporary, stream
and live output. Compare the additional code needed for a second shape and a
second consumer. Adopt the existing implementation if it meets the
[compute boundary](inference-engine-design.md#computational-foundation)
and the engine gate at lower total integration cost. If it fails, record the
specific missing contract and own only that part. A preference for Rust syntax
alone does not justify a new planner.
