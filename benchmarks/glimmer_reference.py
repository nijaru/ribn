# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0", "numpy==2.5.5"]
# ///
"""Independent CPU oracle for the pinned Glimmer GGUF. Writes little-endian F32 rows."""

import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np


def rms(x, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def rotate(x, positions):
    # Conversion interleaves rotary pairs in the GGUF projections.
    phase = positions[:, None, None] * 500000.0 ** (-np.arange(64) / 64)
    z = (x[..., ::2] + 1j * x[..., 1::2]) * np.exp(1j * phase)
    return np.stack([z.real, z.imag], axis=-1).reshape(x.shape)


def linear(weights, name, x):
    # Bound temporary memory even for the vocabulary projection.
    t = weights[name + ".weight"]
    chunks = []
    for i in range(0, len(t.data), 512):
        w = gguf.dequantize(t.data[i : i + 512], t.tensor_type)
        chunks.append(x @ w.astype(np.float64).T)
    return np.concatenate(chunks, axis=1)


def draft_context(path, output, taps):
    """Independent DFlash context projection and per-layer cache rows."""
    reader = gguf.GGUFReader(path)
    weights = {t.name: t for t in reader.tensors}

    assert reader.fields["dflash.target_layers"].contents() == list(taps)
    x = np.concatenate(list(taps.values()), axis=1)
    x.astype("<f4").tofile(output / "taps.f32")
    fc = linear(weights, "fc", x)
    fc.astype("<f4").tofile(output / "fc.f32")
    g = rms(fc) * weights["enc.output_norm.weight"].data
    g.astype("<f4").tofile(output / "context.f32")
    # Assistant uses split halves, not the target's interleaved pairs.
    phase = np.arange(len(x))[:, None, None] * 500000.0 ** (-np.arange(64) / 64)
    for layer in range(5):
        prefix = f"blk.{layer}.attn_"
        k = linear(weights, prefix + "k", g).reshape(-1, 8, 128)
        k = rms(k) * weights[prefix + "k_norm.weight"].data
        z = (k[..., :64] + 1j * k[..., 64:]) * np.exp(1j * phase)
        k = np.concatenate([z.real, z.imag], axis=-1).reshape(len(x), -1)
        v = linear(weights, prefix + "v", g)
        np.concatenate([k, v], axis=1).astype("<f4").tofile(
            output / f"draft{layer}.f32"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--window",
        action="store_true",
        help="also recompute two greedy steps after a repeated prefix",
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help="only export the last three logits rows for 2050 distinct token IDs",
    )
    parser.add_argument(
        "--text", action="store_true", help="literal text fixture from llama-tokenize"
    )
    parser.add_argument(
        "--draft", type=Path, help="DFlash sidecar for four-token context injection"
    )
    args = parser.parse_args()
    if args.draft and (not args.full or args.text or args.long or args.window):
        parser.error("--draft requires --full alone")
    if args.text and (args.long or args.window or not args.full):
        parser.error("--text requires --full and excludes --long and --window")
    if args.long and (args.window or not args.full):
        parser.error("--long requires --full and excludes --window")
    if args.window and not args.full:
        parser.error("--window requires --full")
    if args.draft:
        for path, digest in [
            (
                args.model,
                "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa",
            ),
            (
                args.draft,
                "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9",
            ),
        ]:
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    parser.error(f"unexpected checkpoint: {path}")
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name: t for t in reader.tensors}
    ids = (
        [(i * 7919 + 17) % 100000 for i in range(2050)]
        if args.long
        else [1, 42, 12345, 42]
    )

    if args.text:
        # The capital of France is (with BOS; see glimmer-reference.md).
        ids = [200000, 954, 7963, 323, 11698, 373]

    def rows(name, index):
        t = tensors[name + ".weight"]
        return gguf.dequantize(t.data[index], t.tensor_type).astype(np.float64)

    def project(name, x):
        return linear(tensors, name, x)

    def norm(name, x, eps=1e-5):
        return rms(x, eps) * tensors[name + ".weight"].data

    def forward(extra):
        x = rms(rows("token_embd", ids))
        positions = np.arange(len(ids)) + extra
        positions[0] = 0
        distance = positions[:, None] - np.arange(len(ids) + extra)
        local = reader.fields[
            "muse-glimmer.attention.sliding_window_pattern"
        ].contents()
        window = reader.fields["muse-glimmer.attention.sliding_window"].contents()
        taps = {}
        for layer in range(52 if args.full else 1):
            if args.draft and layer in (2, 14, 26, 38, 50):
                taps[layer] = x.copy()
            mask = np.where(
                (distance < 0) | (local[layer] & (distance >= window)), -np.inf, 0.0
            )
            p = f"blk.{layer}."
            h = norm(p + "attn_norm", x)
            q = rotate(
                norm(p + "attn_q_norm", project(p + "attn_q", h).reshape(-1, 32, 128)),
                positions,
            )
            k = norm(p + "attn_k_norm", project(p + "attn_k", h).reshape(-1, 2, 128))
            v = project(p + "attn_v", h).reshape(-1, 2, 128)
            # A constant prefix has identical values at every position: each
            # attention row returns that value regardless of its normalized scores.
            # Expand keys before RoPE so every position gets its own rotation.
            counts = [extra + 1] + [1] * (len(ids) - 1)
            k = rotate(k.repeat(counts, axis=0), np.arange(len(ids) + extra))
            v = v.repeat(counts, axis=0)
            # Work one head at a time to bound score storage for long prompts.
            attn = np.empty_like(q)
            for head in range(32):
                group = head // 16
                scores = q[:, head] @ k[:, group].T / np.sqrt(128) + mask
                prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
                prob /= prob.sum(axis=-1, keepdims=True)
                attn[:, head] = prob @ v[:, group]
            attn = attn.reshape(len(ids), -1)
            gated = attn / (1 + np.exp(-project(p + "attn_gate", h)))
            x += norm(
                p + "post_attention_norm", project(p + "attn_output", gated), 1e-8
            )
            h = norm(p + "ffn_norm", x)
            g = project(p + "ffn_gate", h)
            down = project(
                p + "ffn_down", project(p + "ffn_up", h) * g / (1 + np.exp(-g))
            )
            x += norm(p + "post_ffw_norm", down, 1e-8)
            if args.long:
                print(f"layer {layer} complete", flush=True)
            elif layer == 0 and not extra and not args.text:
                x.astype("<f4").tofile(args.output / "block0.f32")
        if args.draft:
            draft_context(args.draft, args.output, taps)
        if args.full:
            logits = project("output", norm("output_norm", x[-3:] if args.long else x))
            scale = reader.fields["muse-glimmer.logit_scale"].contents()
            return (20 * np.tanh(logits * scale / 20)).astype("<f4")

    logits = forward(0)
    if args.text:
        logits.tofile(args.output / "text.f32")
        # Recompute every prefix, without importing the runner's KV history.
        for step in range(1, 3):
            ids.append(int(logits[-1].argmax()))
            logits = forward(0)
            logits[-1].tofile(args.output / f"text{step}.f32")
    elif args.full:
        logits.tofile(args.output / ("long.f32" if args.long else "logits.f32"))
    if args.window:
        for step in range(3):
            logits = forward(2044)
            logits[-1].tofile(args.output / f"window{step}.f32")
            ids.append(int(logits[-1].argmax()))


if __name__ == "__main__":
    main()
