"""Audit checkpoint locality on a fresh isolated Qwen4 chat server."""

import argparse
import json
from time import monotonic

from qwen4_workload import measure, overlap, source


def checked(row, case, width, hit=False):
    expected = (width if hit else 0) if width else None
    assert row["cached_tokens"] == expected, (case, expected, row)
    return {"case": case, **row}


def cycle(size):
    # Two passes, same files but a new question on the second pass.
    for target in (74, 76):
        for file in range(size):
            yield file, target, target == 76 and size == 1


def workload(port, width, base):
    origin = monotonic()
    for size in (1, 2, 4):
        for file, target, hit in cycle(size):
            name = "fresh" if target == 74 else "suffix"
            prompt = source(base + size + file, target)
            row = measure(name, prompt, port, 1, origin)
            yield checked(row, f"files-{size}", width, hit)

    for index, worker in enumerate((32, 76, 92)):
        revision = base + 8 + index
        case = f"edit-{worker}"
        # These workers all start as North. Query the edited value itself.
        survives = worker == 92 or (worker == 76 and width == 768)
        for name, hit in [("suffix", False), ("edit", survives), ("suffix", survives)]:
            prompt = source(revision, worker, name == "edit", edit_at=worker)
            yield checked(measure(name, prompt, port, 1, origin), case, width, hit)

    for revision, same in [(base + 11, True), (base + 12, False)]:
        case = "same" if same else "other"
        prime = measure("fresh", source(revision, 74), port, 1, origin)
        yield checked(prime, case, width)
        prompt = source(revision if same else revision + 1, 74)
        active, peer = overlap(port, prompt, origin)
        yield checked(active, case, width)
        yield checked(peer, case, width, same)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce workload checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=(0, 768, 1024), help="0 for off")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    for i in range(4):
        for result in workload(args.port, args.width, 200 + 20 * i):
            print(json.dumps({"round": i, **result}), flush=True)
