# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0", "numpy==2.5.5"]
# ///
"""Independent Glimmer oracle. Little-endian F32 exports except F64 long chat."""

import argparse
import hashlib
from pathlib import Path

import gguf
import glimmer_prefill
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


def draft_rotate(x, start):
    # Assistant uses split halves, not the target's interleaved pairs.
    positions = start + np.arange(len(x))
    phase = positions[:, None, None] * 500000.0 ** (-np.arange(64) / 64)
    z = (x[..., :64] + 1j * x[..., 64:]) * np.exp(1j * phase)
    return np.concatenate([z.real, z.imag], axis=-1)


def draft(path, output, taps, target, anchor):
    """Inject target context, run a four-row DFlash2 block and walk the selector."""
    reader = gguf.GGUFReader(path)
    weights = {t.name: t for t in reader.tensors}

    assert reader.fields["dflash.target_layers"].contents() == list(taps)
    x = np.concatenate(list(taps.values()), axis=1)
    x.astype("<f4").tofile(output / "taps.f32")
    fc = linear(weights, "fc", x)
    fc.astype("<f4").tofile(output / "fc.f32")
    g = rms(fc) * weights["enc.output_norm.weight"].data
    g.astype("<f4").tofile(output / "context.f32")
    mask = reader.fields["tokenizer.ggml.mask_token_id"].contents()
    embedding = target["token_embd.weight"]
    x = gguf.dequantize(
        embedding.data[[anchor, mask, mask, mask]], embedding.tensor_type
    ).astype(np.float64)

    def branch(name, residual):
        u = rms(residual) * weights[name + "_norm.weight"].data
        dynamic = linear(weights, name + "_conv_proj", u).reshape(len(u), 2, 2, -1)
        coeff = weights[name + "_conv_base"].data + dynamic.repeat(16, axis=-1)

        def conv(side, values):
            result = coeff[:, side, 0] * values
            result[1:] += coeff[1:, side, 1] * values[:-1]
            return result

        return conv(0, u), lambda values: conv(1, values)

    for layer in range(5):
        p = f"blk.{layer}."

        def project(name, h, prefix=p):
            return linear(weights, prefix + name, h)

        def heads(name, h, start, prefix=p):
            y = project("attn_" + name, h).reshape(len(h), -1, 128)
            return draft_rotate(
                rms(y) * weights[prefix + "attn_" + name + "_norm.weight"].data, start
            )

        ck = heads("k", g, 0)
        cv = project("attn_v", g).reshape(len(g), 8, 128)
        np.concatenate([ck, cv], axis=1).astype("<f4").tofile(
            output / f"draft{layer}.f32"
        )
        h, post = branch(p + "attn", x)
        q = heads("q", h, len(g))
        k = np.concatenate([ck, heads("k", h, len(g))]).repeat(4, axis=1)
        v = np.concatenate([cv, project("attn_v", h).reshape(len(h), 8, 128)]).repeat(
            4, axis=1
        )
        # Every query sees the committed prefix and ALL four noisy rows.
        scores = np.einsum("thd,shd->ths", q, k) / np.sqrt(128)
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        attention = np.einsum("ths,shd->thd", prob, v)
        x += post(project("attn_output", attention.reshape(len(x), -1)))
        h, post = branch(p + "ffn", x)
        gate = project("ffn_gate", h)
        x += post(
            project("ffn_down", project("ffn_up", h) * gate / (1 + np.exp(-gate)))
        )
        x.astype("<f4").tofile(output / f"residual{layer}.f32")

    hidden = rms(x) * weights["output_norm.weight"].data
    logits = linear(target, "output", hidden)
    logits.astype("<f4").tofile(output / "assistant.f32")
    gates = linear(weights, "selector_hidden", hidden)
    pred = anchor
    selected = []

    def lookup(name, ids):
        t = weights["selector_" + name + ".weight"]
        return gguf.dequantize(t.data[ids], t.tensor_type).astype(np.float64)

    for row, gate in zip(logits[1:], gates[1:], strict=True):
        ids = np.argsort(-row, kind="stable")[:16]
        scores = row[ids] + lookup("successor", ids) @ (
            lookup("predecessor", [pred])[0] * gate
        )
        pred = ids[scores.argmax()]
        selected.append(np.concatenate([ids, scores, [pred]]))
    np.asarray(selected, dtype="<f4").tofile(output / "selector.f32")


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
        "--draft",
        type=Path,
        help="DFlash sidecar for four-token context and three proposals",
    )
    parser.add_argument(
        "--prefill",
        type=Path,
        help="trusted long-chat replay for teacher forcing; requires exported prompts",
    )
    parser.add_argument(
        "--observations",
        action="store_true",
        help="use the observation-log fixture with --prefill",
    )
    args = parser.parse_args()
    if args.observations and not args.prefill:
        parser.error("--observations requires --prefill")
    modes = [args.prefill, args.draft, args.text, args.long, args.window]
    if sum(map(bool, modes)) > 1 or (any(modes) and not args.full):
        parser.error("fixture options require --full and are mutually exclusive")
    baseline = None
    if args.prefill:
        if (args.output / "prefill.f64").exists():
            parser.error("use a fresh reference directory")
        fixture = (
            glimmer_prefill.OBSERVATIONS
            if args.observations
            else glimmer_prefill.PADDED
        )
        baseline = glimmer_prefill.load_capture(args.prefill, fixture)
    if args.draft or args.prefill:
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
            if path is None:
                continue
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
        if baseline is not None:
            tokens, positions, distance, output = glimmer_prefill.inputs(
                args.output, baseline, fixture
            )
        else:
            tokens = ids
            positions = np.arange(len(tokens)) + extra
            positions[0] = 0
            distance = positions[:, None] - np.arange(len(tokens) + extra)
            output = slice(-3, None) if args.long else slice(None)
        x = rms(rows("token_embd", tokens))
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
            if extra:
                counts = [extra + 1] + [1] * (len(tokens) - 1)
                k = rotate(k.repeat(counts, axis=0), np.arange(len(tokens) + extra))
                v = v.repeat(counts, axis=0)
            else:
                k = rotate(k, positions)
            # Work one head at a time to bound score storage for long prompts.
            attn = np.empty_like(q)
            for head in range(32):
                group = head // 16
                scores = q[:, head] @ k[:, group].T / np.sqrt(128) + mask
                prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
                prob /= prob.sum(axis=-1, keepdims=True)
                attn[:, head] = prob @ v[:, group]
            attn = attn.reshape(len(tokens), -1)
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
            if args.long or args.prefill:
                print(f"layer {layer} complete", flush=True)
            elif layer == 0 and not extra and not args.text:
                x.astype("<f4").tofile(args.output / "block0.f32")
        if args.full:
            logits = project("output", norm("output_norm", x[output]))
            scale = reader.fields["muse-glimmer.logit_scale"].contents()
            logits = 20 * np.tanh(logits * scale / 20)
            if args.prefill:
                return logits.astype("<f8", copy=False)
            logits = logits.astype("<f4")
            if args.draft:
                draft(args.draft, args.output, taps, tensors, logits[-1].argmax())
            return logits

    logits = forward(0)
    if baseline is not None:
        passed = glimmer_prefill.compare(logits, baseline, fixture)
        with (args.output / "prefill.f64").open("xb") as file:
            logits.tofile(file)
        if not passed:
            raise SystemExit("trusted capture failed the independent prefill gate")
        return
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
