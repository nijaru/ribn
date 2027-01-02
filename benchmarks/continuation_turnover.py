"""Cancel one lookup under full admission and replace it during a peer's decode."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from statistics import median

from active_continuation import MODES, TOKENS, RunAudit, active, overlap
from continuation_mix import chat, expected_reuse, lookup_body
from engine_continuation import require, settled
from engine_pressure import metrics, request
from qwen4_workload import source


def cases():
    return enumerate((44, 76, None, 92) * 2, 500)


def returning(revision, edit):
    return source(revision, 76, edit is not None, edit_at=edit)


def wait(port, predicate):
    deadline = time.monotonic() + 3
    while True:
        state = metrics(port)
        if predicate(state):
            return {
                k: int(state[k])
                for k in (
                    "admission_in_use",
                    "active_requests",
                    "waiting_requests",
                    "completed_total",
                    "cancelled_total",
                    "prefill_tokens_total",
                    "decode_tokens_total",
                    "reused_prompt_tokens_total",
                    "arena_free_pages",
                    "arena_pending_free_pages",
                    "prefix_cache_pages",
                )
            }
        require(time.monotonic() < deadline, state)
        time.sleep(0.001)


def capture(port, mode):
    lanes, policy = MODES[mode]
    qwen = policy != "paged"
    paired = lanes == 2
    require(metrics(port)["admission_limit"] == 2, "need two permits")
    initial = settled(port, 0)
    warm = active(port)
    cold = [chat(port, qwen, returning(r, e)) for r, e in cases()]
    rows = []
    with ThreadPoolExecutor(1) as pool:
        for revision, edit in cases():
            prime = chat(port, qwen, source(revision, 74))
            n = 2 + len(cold) + 4 * len(rows)
            before = settled(port, n)
            future = pool.submit(active, port)
            live = wait(
                port,
                lambda m, before=before: (
                    m["decode_tokens_total"] >= before["decode_tokens_total"] + 4
                ),
            )
            # Leave two full non-emitting chunks after even a 1,024-token restore.
            interrupted = (
                source(revision, 76, size=144)
                if paired and qwen and policy != "off"
                else returning(revision, 44)
            )
            body = lookup_body(qwen, interrupted)
            with request(port, "/v1/chat/completions", body):
                trigger = wait(
                    port,
                    lambda m, live=live: (
                        m["admission_in_use"] == 2
                        and (
                            m["prefill_tokens_total"] > live["prefill_tokens_total"]
                            if paired
                            else m["waiting_requests"] == 1
                        )
                    ),
                )
            closed = time.monotonic_ns()
            released = wait(port, lambda m: m["admission_in_use"] == 1)
            replacement = chat(port, qwen, returning(revision, edit))
            rows.append(
                {
                    "prime": prime,
                    "before": before,
                    "live": live,
                    "trigger": trigger,
                    "closed": closed,
                    "released": released,
                    "replacement": replacement,
                    "active": future.result(),
                    "after": settled(port, n + 3),
                }
            )
    return {"mode": mode, "initial": initial, "warm": warm, "cold": cold, "rows": rows}


class TurnoverAudit(RunAudit):
    def interrupted(self, row, decode):
        """No SSE ID before a first token: bracket the publication by adjacent IDs."""
        rid = row["active"]["id"] + 1
        require(row["replacement"]["id"] == rid + 1 and rid not in self.seen, rid)
        live, trigger, released = (row[k] for k in ("live", "trigger", "released"))
        require(
            live["admission_in_use"] == released["admission_in_use"] == 1
            and trigger["admission_in_use"] == 2,
            row,
        )
        require(
            live["decode_tokens_total"] >= row["before"]["decode_tokens_total"] + 4,
            live,
        )
        require(
            trigger["cancelled_total"] == self.cancelled
            and released["completed_total"] == row["before"]["completed_total"],
            released,
        )
        self.cancelled += 1
        steps = self.entries.get(rid, [])
        delta = trigger["prefill_tokens_total"] - live["prefill_tokens_total"]
        if not self.paired:
            require(
                released["prefill_tokens_total"] == live["prefill_tokens_total"],
                released,
            )
            require(
                not steps and trigger["waiting_requests"] == 1 and delta == 0, trigger
            )
            return 0
        self.seen.add(rid)
        depth = 496 if self.gemma else 0
        if self.checkpoint:
            depth = int(self.policy)
            require(
                released["reused_prompt_tokens_total"]
                - live["reused_prompt_tokens_total"]
                == depth,
                released,
            )
        width = 255 if self.gemma else 256
        require(delta == width and len(steps) == 2, "missed interruption window")
        overlap(decode, steps, True)
        pos = depth
        for step in steps:
            require(
                step["position_offset"] == pos
                and step["rows"] == width
                and not step["emit"],
                step,
            )
            pos += width
        require(
            released["prefill_tokens_total"] - live["prefill_tokens_total"]
            == pos - depth,
            released,
        )
        self.total += pos
        self.reused += depth
        return pos

    def cycle(self, row, cold, edit):
        prime, survivor, answer = (row[k] for k in ("prime", "active", "replacement"))
        require(
            prime["text"] == "East"
            and answer["text"] == cold["text"] == ("South" if edit == 76 else "North"),
            answer,
        )
        self.verify(prime, self.length, 1, 0)
        self.check(row["before"])
        decode = self.verify(survivor, self.prompt, TOKENS, None)
        settled_end = self.interrupted(row, decode)
        depth = expected_reuse(
            {"edit": edit, "size": 0, "distance": 0},
            self.policy,
        )
        if self.gemma and edit == 44 and settled_end:
            depth = settled_end // 16 * 16
        steps = self.verify(answer, self.length, 1, depth)
        self.check(row["after"])
        shared, wait_ms = overlap(decode, steps, self.paired)
        if self.paired:
            require(
                steps[0]["step"] > self.entries[survivor["id"] + 1][-1]["step"],
                "overlapping slot reuse",
            )
        start = survivor["start"]
        require(
            start + survivor["first_ms"] * 1e6
            < row["closed"]
            <= answer["start"]
            < start + survivor["done_ms"] * 1e6,
            "survivor not live",
        )
        return {
            "edit": edit,
            "settled_end": settled_end,
            "depth": depth,
            "shared": shared,
            "wait_ms": wait_ms,
            "resubmit_ms": (answer["start"] - row["closed"]) / 1e6,
            "lookup_ms": (answer["end"] - answer["start"]) / 1e6,
            "gap_ms": survivor["gap_ms"],
            "first_ms": survivor["first_ms"],
            "done_ms": survivor["done_ms"],
        }


def audit_snapshot(data, entries, server, width, slot):
    """Check actual physical grants and full-row controls, not just token counts."""
    producers = {r["id"] for r in data["cold"]} | {
        row["prime"]["id"] for row in data["rows"]
    }
    ops = {}
    rows = {}
    for line in server.splitlines():
        if line.startswith(("SAVE ", "RESTORE ")):
            op, step, index, physical, rid, elapsed = line.split()
            key = (int(rid), int(step))
            require(key not in ops and int(elapsed) >= 0, line)
            ops[key] = (op, int(index), int(physical))
        elif line.startswith("ROW "):
            _, rid, step, token, digest = line.split()
            key = (int(rid), int(step))
            require(key not in rows and re.fullmatch("[0-9a-f]{64}", digest), line)
            rows[key] = (int(token), digest)

    expected = {}
    outputs = {}
    for number, group in groupby(entries, key=lambda e: e["step"]):
        batch = list(group)
        for index, step in enumerate(batch):
            rid = step["request"]
            key = (rid, number)
            if rid not in outputs:
                outputs[rid] = []
                if step["position_offset"] == width:
                    require(len(batch) == 2 and index == 1, step)
                    expected[key] = ("RESTORE", index, slot)
            if step["emit"]:
                require(key in rows, f"missing row {key}")
                outputs[rid].append(rows.pop(key))
            if rid in producers and step["position_offset"] + step["rows"] == width:
                require(len(batch) == 1 and not step["emit"], step)
                expected[key] = ("SAVE", 0, 1 - slot)
    require(not rows and ops == expected, "unexpected row or snapshot binding")
    require(
        sum(op == "SAVE" for op, _, _ in ops.values()) == len(producers), "missing save"
    )
    for cold, cycle in zip(data["cold"], data["rows"], strict=True):
        for control, actual in (
            (cold, cycle["replacement"]),
            (data["warm"], cycle["active"]),
        ):
            require(outputs[control["id"]] == outputs[actual["id"]], actual["id"])
    return {
        "restore_slot": slot,
        "restores": len(ops) - len(producers),
        "rows": sum(map(len, outputs.values())),
    }


def audit(data, trace, server, restore_slot=None):
    mode = data["mode"]
    run = TurnoverAudit(data, trace, mode)
    for cold in data["cold"]:
        run.verify(cold, run.length, 1, 0)
    results = [
        run.cycle(row, cold, edit)
        for row, cold, (_, edit) in zip(
            data["rows"], data["cold"], cases(), strict=True
        )
    ]
    run.drain(server)
    result = {
        "mode": mode,
        "rows": results,
        "medians": {
            k: median(r[k] for r in results)
            for k in (
                "resubmit_ms",
                "lookup_ms",
                "wait_ms",
                "first_ms",
                "gap_ms",
                "done_ms",
            )
        },
        "active_pass": sum(
            r["first_ms"] <= 100 and r["gap_ms"] <= 100 and r["done_ms"] <= 1000
            for r in results
        ),
        "lookup_pass": sum(r["lookup_ms"] <= 200 for r in results),
    }
    if restore_slot is not None:
        require(run.paired and run.checkpoint, "need paired snapshot mode")
        result["snapshot"] = audit_snapshot(
            data, trace["entries"], server, int(run.policy), restore_slot
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--mode", choices=MODES)
    choice.add_argument("--audit", action="store_true")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--restore-slot", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.restore_slot is not None and not args.audit:
        parser.error("--restore-slot requires --audit")
    if args.audit:
        print(
            json.dumps(
                audit(
                    json.loads(args.path.read_text()),
                    json.loads(args.path.with_suffix(".trace").read_text()),
                    args.path.with_suffix(".server").read_text(),
                    args.restore_slot,
                )
            )
        )
    else:
        with args.path.open("x") as out:
            json.dump(capture(args.port, args.mode), out)
