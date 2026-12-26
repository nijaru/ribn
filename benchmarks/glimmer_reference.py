# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0", "numpy==2.5.5"]
# ///
"""Independent CPU oracle for the pinned Glimmer GGUF. Writes little-endian F32 rows."""

import argparse
from pathlib import Path

import gguf
import numpy as np


def rms(x, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def rotate(x):
    # Conversion interleaves rotary pairs in the GGUF projections.
    phase = np.arange(len(x))[:, None, None] * 500000.0 ** (-np.arange(64) / 64)
    z = (x[..., ::2] + 1j * x[..., 1::2]) * np.exp(1j * phase)
    return np.stack([z.real, z.imag], axis=-1).reshape(x.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name: t for t in reader.tensors}
    ids = [1, 42, 12345, 42]

    def rows(name, index):
        t = tensors[name + ".weight"]
        return gguf.dequantize(t.data[index], t.tensor_type).astype(np.float64)

    def linear(name, x):
        # Bound temporary memory even for the vocabulary projection.
        n = len(tensors[name + ".weight"].data)
        return np.concatenate(
            [x @ rows(name, slice(i, i + 512)).T for i in range(0, n, 512)], axis=1
        )

    def norm(name, x, eps=1e-5):
        return rms(x, eps) * tensors[name + ".weight"].data

    x = rms(rows("token_embd", ids))
    mask = np.triu(np.full((len(ids), len(ids)), -np.inf), 1)
    for layer in range(52 if args.full else 1):
        p = f"blk.{layer}."
        h = norm(p + "attn_norm", x)
        q = rotate(
            norm(p + "attn_q_norm", linear(p + "attn_q", h).reshape(-1, 32, 128))
        )
        k = rotate(norm(p + "attn_k_norm", linear(p + "attn_k", h).reshape(-1, 2, 128)))
        v = linear(p + "attn_v", h).reshape(-1, 2, 128)
        scores = (
            np.einsum("thd,shd->hts", q, k.repeat(16, axis=1)) / np.sqrt(128) + mask
        )
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        attn = np.einsum("hts,shd->thd", prob, v.repeat(16, axis=1)).reshape(
            len(ids), -1
        )
        gated = attn / (1 + np.exp(-linear(p + "attn_gate", h)))
        x += norm(p + "post_attention_norm", linear(p + "attn_output", gated), 1e-8)
        h = norm(p + "ffn_norm", x)
        g = linear(p + "ffn_gate", h)
        down = linear(p + "ffn_down", linear(p + "ffn_up", h) * g / (1 + np.exp(-g)))
        x += norm(p + "post_ffw_norm", down, 1e-8)
        if layer == 0:
            x.astype("<f4").tofile(args.output / "block0.f32")
    if args.full:
        logits = linear("output", norm("output_norm", x))
        scale = reader.fields["muse-glimmer.logit_scale"].contents()
        (20 * np.tanh(logits * scale / 20)).astype("<f4").tofile(
            args.output / "logits.f32"
        )


if __name__ == "__main__":
    main()
