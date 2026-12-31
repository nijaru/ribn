"""Single-lane continuation controls for paged KV and a dense 768-token checkpoint."""

import argparse
import json
import time
from pathlib import Path

from engine_pressure import metrics, request, stream, visible_id

ABORT = {"abort_early": 512, "abort_late": 768}


def histories():
    base = [100 + (i * 197 + i // 19) % 30000 for i in range(769)]
    edit = base.copy()
    edit[512] += 1
    branch = [*base[:-1], base[-1] + 1]
    pressure = [*base, *base[:240]]
    early = [base[0] + 100, *base[1:]]
    late = [base[0] + 200, *base[1:]]
    for index, (name, prompt, reuse) in enumerate(
        [
            ("original", base, 0),
            ("repeat", base, 768),
            ("branch", branch, 768),
            ("edit", edit, 512),
            ("repeat_edit", edit, 768),
            ("pressure", None, 0),
            ("cold_branch", branch, 0),
            ("pressure", None, 0),
            ("cold_edit", edit, 0),
            ("pressure", None, 0),
            ("cancel", base, 0),
            ("after_cancel", base, 768),
            ("pressure", None, 0),
            ("return", base, 0),
            ("abort_early", early, 0),
            ("prior", base, 512),
            ("abort_late", late, 0),
            ("resume", late, 768),
            ("pressure", None, 0),
            ("cold_resume", late, 0),
        ]
    ):
        if prompt is None:
            prompt = [pressure[0] + index, *pressure[1:]]
        yield name, prompt, reuse


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def settled(port, count):
    deadline = time.monotonic() + 5
    while True:
        state = metrics(port)
        if (
            state["requests_total"] == count
            and not state["admission_in_use"]
            and not state["active_requests"]
            and not state["waiting_requests"]
            and state["arena_free_pages"] + state["prefix_cache_pages"]
            == state["arena_total_pages"]
            and not state["arena_pending_free_pages"]
        ):
            return {
                k: int(state[k])
                for k in (
                    "completed_total",
                    "cancelled_total",
                    "failed_total",
                    "prefill_tokens_total",
                    "decode_tokens_total",
                    "reused_prompt_tokens_total",
                    "arena_total_pages",
                    "arena_page_bytes",
                    "checkpoint_capacity_bytes",
                    "prefix_cache_pages",
                )
            }
        require(time.monotonic() < deadline, state)
        time.sleep(0.005)


def capture(port):
    initial = settled(port, 0)
    rows = []
    for name, prompt, _ in histories():
        result = None
        if name in ABORT:
            # The next synchronous chunk can settle even after the peer goes away.
            before = rows[-1]["state"]["prefill_tokens_total"]
            with stream(port, prompt, 8):
                deadline = time.monotonic() + 3
                while (
                    metrics(port)["prefill_tokens_total"] - before < ABORT[name] - 256
                ):
                    require(time.monotonic() < deadline, name)
                    time.sleep(0.001)
            # No event carries an ID yet. Check the adjacent IDs in the trace.
            rid = rows[-1]["id"] + 1
        elif name == "cancel":
            with stream(port, prompt, 200) as response:
                rid = visible_id(response)
        else:
            with request(
                port,
                "/v1/completions",
                {
                    "model": "pressure",
                    "prompt": prompt,
                    "max_tokens": 8,
                    "temperature": 0,
                    "logprobs": 3,
                },
            ) as response:
                result = json.load(response)
            rid = int(result["id"].removeprefix("cmpl-"))
        rows.append(
            {
                "name": name,
                "id": rid,
                "result": result,
                "state": settled(port, len(rows) + 1),
            }
        )
    return {"initial": initial, "rows": rows}


def check_capacity(state, mode):
    require(state["arena_page_bytes"] == 65536, state)
    require(state["arena_total_pages"] == (896 if mode == "paged" else 1330), state)
    require(
        state["checkpoint_capacity_bytes"] == (74022912 if mode == "checkpoint" else 0),
        state,
    )


def compare_control(data, control):
    """Pair all completed outputs, including unrelated eviction traffic."""
    check_capacity(control["initial"], "off")
    for actual, cold in zip(data["rows"], control["rows"], strict=True):
        name = actual["name"]
        require(name == cold["name"], "control order")
        require(cold["state"]["reused_prompt_tokens_total"] == 0, "warm control")
        if actual["result"] is None:
            require(cold["result"] is None, name)
        else:
            require(
                actual["result"]["choices"] == cold["result"]["choices"],
                (name, "control differs"),
            )


def check_steps(name, length, depth, steps):
    pos = depth
    first_us = 0
    for step in steps:
        require(step["position_offset"] == pos, (name, pos, step))
        width = min(256, length - pos) if pos < length else 1
        require(
            step["rows"] == width and step["emit"] == (pos + width >= length),
            (name, step),
        )
        if pos < length:
            first_us += step["runner_us"]
        pos += width
    emitted = pos - length + 1
    if name in ABORT:
        require(pos == ABORT[name], (name, "missed cancellation boundary", pos))
    else:
        require(emitted >= 1, name)
    return pos, first_us


def audit(data, trace, mode):
    check_capacity(data["initial"], mode)
    require(data["initial"]["prefix_cache_pages"] == 0, "warm server")
    rows = data["rows"]
    require(not trace["truncated"] and not trace["calls_truncated"], "truncated trace")
    entries = {}
    for entry in trace["entries"]:
        entries.setdefault(entry["request"], []).append(entry)
    require(list(entries) == [row["id"] for row in rows], "trace population")
    choices = {}
    reused = prefill = decode = cancelled = 0
    summary = []
    for index, (row, (name, prompt, depth)) in enumerate(
        zip(rows, histories(), strict=True), 1
    ):
        require(row["name"] == name, name)
        if mode == "off":
            depth = 0
        elif mode == "checkpoint" and depth == 512:
            depth = 768 if name == "prior" else 0
        steps = entries[row["id"]]
        pos, first_us = check_steps(name, len(prompt), depth, steps)
        emitted = pos - len(prompt) + 1
        reused += depth
        prefill += min(pos, len(prompt)) - depth
        decode += max(0, emitted - 1)
        if name == "cancel" or name in ABORT:
            cancelled += 1
        else:
            result = row["result"]
            usage = result["usage"]
            require(
                usage["prompt_tokens"] == len(prompt)
                and usage["completion_tokens"] == emitted == 8,
                (name, usage),
            )
            if mode == "checkpoint":
                require(usage["prompt_tokens_details"]["cached_tokens"] == depth, name)
            choice = result["choices"][0]
            require(
                choice["finish_reason"] == "length"
                and all(
                    len(choice["logprobs"][key]) == 8
                    for key in ("tokens", "token_logprobs", "top_logprobs")
                )
                and all(choice["logprobs"]["top_logprobs"]),
                name,
            )
            choices[name] = choice
        state = row["state"]
        check_capacity(state, mode)
        expected = {
            "completed_total": index - cancelled,
            "cancelled_total": cancelled,
            "failed_total": 0,
            "prefill_tokens_total": prefill,
            "decode_tokens_total": decode,
            "reused_prompt_tokens_total": reused,
        }
        for key, value in expected.items():
            require(state[key] == value, (name, key, state[key], value))
        pages = state["prefix_cache_pages"]
        if mode == "paged":
            expected_pages = 672 if index <= 3 else 896 if name in ABORT else 882
        else:
            expected_pages = 0
        require(pages == expected_pages, (name, pages))
        summary.append([name, depth, first_us, pages])
    for cold, hits in [
        ("original", ["repeat", "after_cancel", "return", "prior"]),
        ("cold_resume", ["resume"]),
        ("cold_branch", ["branch"]),
        ("cold_edit", ["edit", "repeat_edit"]),
    ]:
        for hit in hits:
            require(choices[cold] == choices[hit], (cold, hit, "choices differ"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--mode", choices=["paged", "checkpoint", "off"])
    parser.add_argument(
        "--control", type=Path, help="audited Qwen4 capture with checkpoint off"
    )
    args = parser.parse_args()
    if args.control and not (args.trace and args.mode == "checkpoint"):
        parser.error("--control requires a checkpoint trace audit")
    if args.trace and args.mode:
        data = json.loads(args.capture.read_text())
        if args.control:
            compare_control(data, json.loads(args.control.read_text()))
        print(
            json.dumps(
                audit(
                    data,
                    json.loads(args.trace.read_text()),
                    args.mode,
                )
            )
        )
    elif args.trace or args.mode:
        parser.error("pass --trace and --mode together")
    else:
        with args.capture.open("x") as out:
            json.dump(capture(args.port), out)
