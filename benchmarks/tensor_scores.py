"""Compare eager and compiled FP32 scoring against the Rust example's fixtures."""

import argparse
import math

import torch
from torch.nn.functional import normalize

EPS = 1e-12


def scaled(p):
    scale = p.abs().amax(dim=1, keepdim=True).clamp_min(EPS)
    q = p / scale
    return q / torch.maximum(q.square().sum(dim=1, keepdim=True).sqrt(), EPS / scale)


def scores(x, weights, candidates_t, retain):
    p = x @ weights
    y = scaled(p) @ candidates_t
    return y, p if retain else None


def reference(x, weights, candidates):
    def dot(a, b):
        return math.fsum(i * j for i, j in zip(a, b, strict=True))

    raw = [[dot(row, column) for column in zip(*weights, strict=True)] for row in x]
    result = []
    for row in raw:
        denom = max(math.hypot(*row), EPS)
        result.append([dot(row, c) / denom for c in candidates])
    return result, raw


def check(actual, expected):
    torch.testing.assert_close(
        actual.cpu().double(),
        torch.tensor(expected, dtype=torch.float64),
        rtol=0,
        atol=1e-6,
    )


def run(device, mode):
    def tensor(data):
        return torch.tensor(data, device=device, dtype=torch.float32)

    def execute(fn):
        return torch.compile(fn, fullgraph=True) if mode == "compiled" else fn

    rows = tensor(
        [
            [torch.finfo(torch.float32).max] * 2,
            [1e20, 1e20],  # The norm fits FP32, but its square does not.
            [EPS / 4, 0],
            [0.8 * EPS, -0.8 * EPS],
            [0, 0],
        ]
    )
    expected = [[v / max(math.hypot(*row), EPS) for v in row] for row in rows.tolist()]
    check(execute(scaled)(rows), expected)
    # Report the library default separately: it may square before scaling.
    default = execute(normalize)(rows, dim=1, eps=EPS)
    print(
        f"{mode}: default normalize for MAX and 1e20 pairs: {default[:2].tolist()}",
        flush=True,
    )

    w = [[1, 2, -1, 0], [0, 1, 2, 1], [-2, 0, 0, 3]]
    c = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1],
        [0.5, -0.5, 0.5, -0.5],
    ]
    batches = [[[1, -2, 3], [0, 0, 0]], [[2, 0, 0], [1, 1, 0], [0, 1, 3], [-4, 2, 1]]]
    # Return to the first shape with different values to expose stale output slots.
    batches.append([[0, 1, -1], [3, 0, 0]])
    inputs = [tensor(x) for x in batches]
    weights = tensor(w)
    candidates_t = tensor([[99] * 4, *c, [-77] * 4])[1:-1].T
    assert candidates_t.storage_offset() == 4 and candidates_t.stride() == (1, 4)
    score = execute(scores)
    for retain in (False, True):
        results = [score(x, weights, candidates_t, retain) for x in inputs]
        for (y, p), x in zip(results, batches, strict=True):
            values, raw = reference(x, w, c)
            check(y, values)
            if retain:
                check(p, raw)
            elif p is not None:
                raise AssertionError("unexpected projection")
    print(f"{mode}: scaled normalization, scores and retained projections passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--compiled", action="store_true", help="also run TorchInductor"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    print(torch.__version__, args.device, torch.get_float32_matmul_precision())
    with torch.no_grad():
        run(args.device, "eager")
        if args.compiled:
            run(args.device, "compiled")
