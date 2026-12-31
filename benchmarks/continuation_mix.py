"""Mixed history lookup and queued peer costs on a dedicated single-lane server."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median
from threading import Event
from time import monotonic_ns

from engine_continuation import check_steps, require, settled
from engine_pressure import request
from qwen4_workload import source


def cells(reverse):
    gaps = [(0, 0), *product((1, 3), (24, 80, 96))]
    cases = list(product((None, 44, 76, 92), gaps))
    indices = range(len(cases))
    for i in reversed(indices) if reverse else indices:
        edit, (distance, size) = cases[i]
        yield {"revision": 200 + i, "edit": edit, "distance": distance, "size": size}


def prompts(case):
    revision = case["revision"]
    yield "prime", source(revision, 74), "East"
    for i in range(case["distance"]):
        yield (
            "gap",
            source(400 + 4 * (revision - 200) + i, 2, size=case["size"]),
            "East",
        )
    edit = case["edit"]
    yield (
        "lookup",
        source(revision, 76, edit is not None, edit_at=edit),
        "South" if edit == 76 else "North",
    )
    yield "peer", source(revision + 500, 2, size=8), "East"


def lookup_body(qwen, prompt):
    body = {
        "model": "pressure",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if qwen:
        body["reasoning_effort"] = "off"
    return body


def chat(port, qwen, prompt, published=None):
    body = lookup_body(qwen, prompt)
    rid = usage = finish = None
    text = ""
    start = monotonic_ns()
    with request(port, "/v1/chat/completions", body) as response:
        headers = monotonic_ns()
        if published:
            published.set()
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                end = monotonic_ns()
                break
            event = json.loads(line[5:])
            require("error" not in event, event)
            current = int(event["id"].removeprefix("chatcmpl-"))
            require(rid in (None, current), event)
            rid = current
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                delta = choice["delta"]
                require(not delta.get("reasoning_content"), event)
                text += delta.get("content", "")
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("missing [DONE]")
    return {
        "id": rid,
        "start": start,
        "headers": headers,
        "end": end,
        "text": text,
        "usage": usage,
        "finish": finish,
    }


def capture(port, qwen, reverse):
    initial = settled(port, 0)
    require(not initial["prefix_cache_pages"], "warm server")
    rows = []

    def run(item, published=None):
        role, prompt, _ = item
        return {"role": role, **chat(port, qwen, prompt, published)}

    with ThreadPoolExecutor(max_workers=1) as pool:
        warm = run(("warm", source(100, 74), "East"))
        count = 1
        for case in cells(reverse):
            *setup, lookup, peer = prompts(case)
            requests = [run(item) for item in setup]
            before = settled(port, count + len(setup))
            published = Event()
            target = pool.submit(run, lookup, published)
            if not published.wait(5):
                target.result()
                raise TimeoutError("no lookup headers")
            short = run(peer)
            requests.extend([target.result(), short])
            count += len(requests)
            rows.append(
                {
                    "case": case,
                    "requests": requests,
                    "before": before,
                    "after": settled(port, count),
                }
            )
    return {"initial": initial, "warm": warm, "reverse": reverse, "rows": rows}


def expected_reuse(case, mode):
    """First divergent block or checkpoint; an intervening save replaces the key."""
    gap = case["size"]
    edit = case["edit"]
    if mode in ("cold", "off"):
        return 0
    if mode == "paged":
        # 128 blocks, one transient final block. Completed full gap blocks
        # displace the oldest leaves of the 68-block prime before the lookup.
        shared = {None: 1072, 44: 496, 76: 848, 92: 1024}[edit]
        blocks = {0: 0, 24: 19, 80: 57, 96: 68}[gap]
        remaining = max(0, 127 - case["distance"] * blocks)
        return min(shared, remaining * 16)
    width = int(mode)
    replaced = gap == 96 or (gap == 80 and width == 768)
    changed = edit == 44 or (edit == 76 and width == 1024)
    return 0 if replaced or changed else width


def check_request(row, steps, role, answer, length, depth, mode):
    require(row["role"] == role and row["finish"] == "length", row)
    require(row["start"] < row["headers"] <= row["end"], row)
    usage = row["usage"]
    require(
        usage["prompt_tokens"] == length
        and usage["completion_tokens"] == 1
        and usage["total_tokens"] == length + 1,
        usage,
    )
    if mode in ("768", "1024"):
        require(usage["prompt_tokens_details"]["cached_tokens"] == depth, usage)
    pos, runner = check_steps(role, length, depth, steps)
    require(pos == length, row)
    require(steps[0]["age_us"] >= steps[0]["prepare_us"], "invalid timing")
    return {
        "correct": row["text"] == answer,
        "ms": (row["end"] - row["start"]) / 1e6,
        "runner_ms": runner / 1000,
        "wait_ms": (steps[0]["age_us"] - steps[0]["prepare_us"]) / 1000,
    }


def check_state(state, mode, count, total, reused):
    capacity = {"768": 74_022_912, "1024": 76_644_352}.get(mode, 0)
    pages = 1792 if mode in ("paged", "cold") else 1330
    require(
        state["checkpoint_capacity_bytes"] == capacity
        and state["arena_page_bytes"] == 65536
        and state["arena_total_pages"] == pages,
        state,
    )
    require(
        state["completed_total"] == count
        and not state["failed_total"]
        and not state["cancelled_total"]
        and not state["decode_tokens_total"],
        state,
    )
    require(
        state["reused_prompt_tokens_total"] == reused
        and state["prefill_tokens_total"] == total - reused,
        state,
    )
    require(
        0 <= state["prefix_cache_pages"] <= pages
        and (state["prefix_cache_pages"] > 0) == (mode == "paged" and count > 0),
        state,
    )


def summarize(results):
    limits = {"lookup": 200, "peer": 150}

    def passed(cell, role):
        return cell[role]["correct"] and cell[role]["ms"] <= limits[role]

    hits = [cell for cell in results if cell["reuse"]]
    return {
        "hits": len(hits),
        "correct": sum(
            c["setup_correct"] + c["lookup"]["correct"] + c["peer"]["correct"]
            for c in results
        ),
        "passes": {role: sum(passed(c, role) for c in results) for role in limits},
        "pair_pass": sum(all(passed(c, role) for role in limits) for c in results),
        "median_ms": {role: median(c[role]["ms"] for c in results) for role in limits},
        "hit_median_ms": {role: median(c[role]["ms"] for c in hits) for role in limits}
        if hits
        else None,
        "runner_ms": sum(c["runner_ms"] for c in results),
        "lookup_runner_ms": sum(c["lookup"]["runner_ms"] for c in results),
        "peer_wait_ms": median(c["peer"]["wait_ms"] for c in results),
        "hit_peer_wait_ms": median(c["peer"]["wait_ms"] for c in hits)
        if hits
        else None,
        "peak_sampled_retained_bytes": max(c["retained_bytes"] for c in results),
    }


def audit(data, trace, mode):
    require(not trace["truncated"] and not trace["calls_truncated"], "truncated trace")
    entries = {}
    require(len(trace["entries"]) == len(trace["calls"]), "expected a single lane")
    last_step = None
    for step, call in zip(trace["entries"], trace["calls"], strict=True):
        require(
            step["step"] == call["step"]
            and step["runner_us"] == call["runner_us"]
            and step["rows"] == call["rows"],
            "inconsistent runner call",
        )
        require(last_step is None or last_step < step["step"], "unordered trace")
        last_step = step["step"]
        entries.setdefault(step["request"], []).append(step)
    check_state(data["initial"], mode, 0, 0, 0)
    warm = data["warm"]
    ids = [warm["id"]]
    framing = 45 if mode in ("paged", "cold") else 59
    total = framing + 96 * 11
    require(
        check_request(warm, entries[warm["id"]], "warm", "East", total, 0, mode)[
            "correct"
        ],
        warm,
    )
    reused = 0
    results = []
    for case, row in zip(cells(data["reverse"]), data["rows"], strict=True):
        require(row["case"] == case, case)
        scores = []
        depth = expected_reuse(case, mode)
        for req, (role, _, answer) in zip(row["requests"], prompts(case), strict=True):
            rid = req["id"]
            ids.append(rid)
            size = {"gap": case["size"], "peer": 8}.get(role, 96)
            skip = depth if role == "lookup" else 0
            length = framing + size * 11
            if role == "lookup":
                check_state(row["before"], mode, len(ids) - 1, total, reused)
            scores.append(
                check_request(req, entries[rid], role, answer, length, skip, mode)
            )
            reused += skip
            total += length
        check_state(row["after"], mode, len(ids), total, reused)
        target, peer = row["requests"][-2:]
        require(
            target["headers"] <= peer["start"] < peer["headers"] < target["end"],
            "missed peer overlap",
        )
        require(
            entries[target["id"]][-1]["step"] < entries[peer["id"]][0]["step"],
            "not serial",
        )
        results.append(
            {
                **case,
                "reuse": depth,
                "lookup": scores[-2],
                "peer": scores[-1],
                "setup_correct": sum(s["correct"] for s in scores[:-2]),
                "runner_ms": sum(s["runner_ms"] for s in scores),
                "retained_bytes": row["before"]["prefix_cache_pages"] * 65536
                + row["before"]["checkpoint_capacity_bytes"],
            }
        )
    require(list(entries) == ids, "trace population or order")
    return {
        "mode": mode,
        "reverse": data["reverse"],
        "cells": results,
        "reused": reused,
        **summarize(results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--mode", choices=["off", "768", "1024", "paged", "cold"])
    args = parser.parse_args()
    if args.trace and args.mode:
        if args.qwen or args.reverse:
            parser.error("--qwen and --reverse apply only to capture")
        print(
            json.dumps(
                audit(
                    json.loads(args.capture.read_text()),
                    json.loads(args.trace.read_text()),
                    args.mode,
                )
            )
        )
    elif args.trace or args.mode:
        parser.error("pass --trace and --mode together")
    else:
        with args.capture.open("x") as out:
            json.dump(capture(args.port, args.qwen, args.reverse), out)
