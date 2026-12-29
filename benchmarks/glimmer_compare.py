"""Compare two Glimmer release binaries on one idle GPU, in both orders."""

import argparse
import json
import os
import subprocess
import time
import urllib.request
from datetime import date
from functools import partial
from statistics import median

from glimmer_endpoint import serve
from glimmer_serving import TASK, request

PREFILL = (168, 552, 1064, 1800, 2047)
DECODE = (168, 1800)


def prefill(port, n):
    data = json.dumps(
        {
            "model": "glimmer",
            "prompt": [(7919 * j + 17) % 100000 for j in range(n)],
            "temperature": 0,
            "max_tokens": 1,
        }
    ).encode()
    url = f"http://127.0.0.1:{port}/v1/completions"
    start = time.perf_counter()
    with urllib.request.urlopen(
        urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        ),
        timeout=120,
    ) as response:
        result = json.load(response)
        elapsed = (time.perf_counter() - start) * 1000
    usage = result["usage"]
    (choice,) = result["choices"]
    if (
        usage["prompt_tokens"] != n
        or usage["completion_tokens"] != 1
        or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        or choice["finish_reason"] != "length"
    ):
        raise ValueError("invalid raw prefill response")
    return {"ms": elapsed}


def decode(port, n, *, system_date):
    # Use the counting task, not an arbitrary raw prefix that may stop early.
    text = "context " * (n - 168) + TASK
    first, last = [
        request(port, "ribn", text, limit, system_date=system_date)
        for limit in (1, 129)
    ]
    if first["prompt"] != n or last["prompt"] != n or last["ms"] <= first["ms"]:
        raise ValueError("invalid decode pair")
    return {
        "one_ms": first["ms"],
        "all_ms": last["ms"],
        "tokens/s": 128000 / (last["ms"] - first["ms"]),
    }


def sweep(binary, model, measure, lengths, unit):
    with serve(binary, model, stdout=subprocess.DEVNULL) as (port, _):
        cycles = [{n: measure(port, n) for n in lengths} for _ in range(4)]
    print(
        json.dumps({"binary": binary, "warmup": cycles[0], "measured": cycles[1:]}),
        flush=True,
    )
    return {n: median(row[n][unit] for row in cycles[1:]) for n in lengths}


def compare(mode, runs):
    current, candidate, reverse_candidate, reverse_current = runs
    ratios = {}
    passed = True
    for n in PREFILL if mode == "prefill" else DECODE:
        pairs = ((current[n], candidate[n]), (reverse_current[n], reverse_candidate[n]))
        if mode == "prefill":
            ratios[n] = [a / b for a, b in pairs]
            if n in (1064, 1800):
                passed &= min(ratios[n]) >= 2
        else:
            ratios[n] = [b / a for a, b in pairs]
            passed &= min(ratios[n]) >= 0.98
    return ratios, passed


def main():
    if not __debug__:
        raise SystemExit("run without -O to enforce server checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefill", "decode"))
    parser.add_argument("current")
    parser.add_argument("candidate")
    parser.add_argument("--system-date", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    model = os.environ["RIBN_GLIMMER_GGUF"]
    measure, lengths, unit = (
        (prefill, PREFILL, "ms")
        if args.mode == "prefill"
        else (partial(decode, system_date=args.system_date), DECODE, "tokens/s")
    )
    order = (args.current, args.candidate, args.candidate, args.current)
    if args.mode == "decode":
        print(json.dumps({"system_date": args.system_date.isoformat()}), flush=True)
    runs = [sweep(binary, model, measure, lengths, unit) for binary in order]
    ratios, passed = compare(args.mode, runs)
    print(
        json.dumps(
            {"unit": unit, "medians": runs, "speedup": ratios, "timing_passed": passed}
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
