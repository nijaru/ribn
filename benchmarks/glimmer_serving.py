"""Single-lane Glimmer chat diagnostics, not an equal-artifact comparison."""

import argparse
import hashlib
import json
import struct
import time
from contextlib import closing
from datetime import date
from http.client import HTTPConnection

TASK = "Write every integer from 1 through 200 in order, separated by commas."
CHECK = "Reply with just the number 7."


def request(port, engine, text, limit, trace=False, *, system_date=None):
    # NInfer inserts the local date. Supply the equivalent system paragraph
    # to Ribn, whose renderer otherwise has no clock.
    messages = []
    if engine == "ribn":
        messages.append(
            {
                "role": "system",
                "content": f"Current date: {system_date or date.today()}.",
            }
        )
    messages.append({"role": "user", "content": text})
    body = {
        "model": "glimmer",
        "messages": messages,
        "temperature": 0,
        "reasoning_effort": "low",
        "max_tokens": limit,
    }
    if trace:
        body["return_token_ids"] = True
    payload = json.dumps(body)
    start = time.perf_counter()
    with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            payload,
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            result = json.loads(response.read())
            elapsed = (time.perf_counter() - start) * 1000
            if response.status != 200:
                raise RuntimeError((response.status, result.get("error")))
    (choice,) = result["choices"]
    usage = result["usage"]
    timings = result.get("timings", {})
    cached = (usage.get("prompt_tokens_details") or {}).get(
        "cached_tokens", 0
    ) or timings.get("cache_n", 0)
    if cached:
        raise ValueError(f"unexpected reuse: {cached}")
    n = usage["completion_tokens"]
    if text == CHECK:
        if choice["finish_reason"] != "stop" or choice["message"]["content"] != "7":
            raise ValueError("single-digit answer check failed")
    elif n != limit or choice["finish_reason"] != "length":
        raise ValueError((limit, n, choice["finish_reason"]))
    row = {
        "engine": engine,
        "prompt": usage["prompt_tokens"],
        "generated": n,
        "ms": round(elapsed, 3),
        "finish": choice["finish_reason"],
    }
    if limit == 129 and (engine == "dflash") != (timings.get("draft_n", 0) > 0):
        raise ValueError("unexpected speculative decoding mode")
    if trace:
        ids = result["prompt_token_ids"]
        if len(ids) != row["prompt"]:
            raise ValueError("partial prompt trace")
        row["prompt_sha256"] = hashlib.sha256(
            b"".join(struct.pack("<I", i) for i in ids)
        ).hexdigest()
    for key in ("prompt_ms", "ttft_ms", "predicted_ms", "draft_n", "draft_n_accepted"):
        if key in timings:
            row[key] = timings[key]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("ribn", "ninfer", "dflash"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--long-decode",
        action="store_true",
        help="Add paired 1/129-token continuations with 1,632 padding tokens.",
    )
    args = parser.parse_args()
    print(json.dumps({"date": str(date.today()), "engine": args.engine}), flush=True)

    def trial(text, limit, phase, repeat, trace=False):
        row = request(args.port, args.engine, text, limit, trace)
        print(json.dumps({"phase": phase, "repeat": repeat, **row}), flush=True)
        return row

    def decode_pair(text, size, repeat):
        first = trial(text, 1, "measure", repeat)
        last = trial(text, 129, "measure", repeat)
        if not (first["prompt"] == last["prompt"] == size and last["ms"] > first["ms"]):
            raise ValueError("invalid decode pair")
        return first, 128000 / (last["ms"] - first["ms"])

    trial(CHECK, 256, "check", 0)
    prompts = ["context " * padding + TASK for padding in (0, 384, 896)]
    sizes = [
        trial(text, 1, "warm", 0, args.engine != "ribn")["prompt"] for text in prompts
    ]
    if [size - sizes[0] for size in sizes] != [0, 384, 896]:
        raise ValueError(f"unexpected padding costs: {sizes}")
    trial(TASK, 129, "warm", 0)
    long_prompt = "context " * 1632 + TASK
    if args.long_decode:
        warm = trial(long_prompt, 1, "warm", 0, args.engine != "ribn")
        if warm["prompt"] != sizes[0] + 1632:
            raise ValueError("unexpected long prompt padding cost")
        trial(long_prompt, 129, "warm", 0)
    for repeat in range(1, 4):
        first, decode_tps = decode_pair(TASK, sizes[0], repeat)
        padded = [trial(text, 1, "measure", repeat) for text in prompts[1:]]
        if [first["prompt"], *(row["prompt"] for row in padded)] != sizes:
            raise ValueError("prompt lengths changed after warmup")
        delta = padded[-1]["ms"] - first["ms"]
        if delta <= 0:
            raise ValueError("invalid prefill pair")
        estimates = {
            "engine": args.engine,
            "phase": "estimate",
            "repeat": repeat,
            "incremental_decode_tps": decode_tps,
            "marginal_prefill_tps": 896000 / delta,
        }
        if args.long_decode:
            _, estimates["long_decode_tps"] = decode_pair(
                long_prompt, sizes[0] + 1632, repeat
            )
        print(json.dumps(estimates), flush=True)


if __name__ == "__main__":
    main()
