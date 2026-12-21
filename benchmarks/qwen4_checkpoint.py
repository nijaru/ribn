"""Exercise --prefix-checkpoint on an isolated dense Qwen4 server with three request slots on port 18080."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from qwen4_chat import chat
from qwen4_endpoint import metrics, wait_for
from qwen4_http import post
from qwen4_workload import source


def cached(result):
    return result["usage"]["prompt_tokens_details"]["cached_tokens"]


def lookup(revision, target, changed, expected, reused):
    with chat(
        messages=[{"role": "user", "content": source(revision, target, changed)}],
        reasoning_effort="off",
        max_tokens=1,
    ) as response:
        result = json.load(response)
    assert result["choices"][0]["message"]["content"] == expected, result
    assert cached(result) == reused, result


def exercise(width):
    # The changed question shares 1094 tokens; the edited entry shares 872.
    lookup(200, 74, False, "East", 0)
    lookup(200, 74, False, "East", width)
    lookup(200, 76, False, "North", width)
    lookup(200, 76, True, "South", width if width == 768 else 0)
    lookup(200, 76, True, "South", width)
    lookup(200, 74, False, "East", width if width == 768 else 0)
    lookup(201, 74, False, "East", 0)
    lookup(200, 74, False, "East", 0)

    ids = [100 + (i * 197 + i // 19) % 30000 for i in range(width + 1)]
    # A one-token tail exercises the graph immediately after restoration.
    with post(ids) as response:
        cold = json.load(response)
    assert cached(cold) == 0
    before = metrics()["ribn_cancelled_total"]

    def queued_hit():
        with post(ids) as response:
            result = json.load(response)
        assert cached(result) == width and result["choices"] == cold["choices"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        with post(ids, max_tokens=256, stream=True) as stream:
            first = next(line for line in stream if line.startswith(b"data:"))
            assert json.loads(first[5:])["choices"][0]["text"]
            waiting = [pool.submit(queued_hit) for _ in range(2)]
            wait_for(lambda m: m["ribn_waiting_requests"] == 2)
            with post(ids, status=503) as rejected:
                assert (
                    "request slots exhausted" in json.load(rejected)["error"]["message"]
                )
        wait_for(lambda m: m["ribn_cancelled_total"] == before + 1)
        for request in waiting:
            request.result(timeout=5)
    with post(ids, stream=True, stream_options={"include_usage": True}) as stream:
        pieces = []
        usage = None
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            pieces.extend(choice["text"] for choice in event["choices"])
            if event.get("usage"):
                usage = event
        else:
            raise AssertionError("missing [DONE]")
    assert cached(usage) == width and "".join(pieces) == cold["choices"][0]["text"]
    # Without a suffix there is no saved logit row to sample.
    with post(ids[:-1]) as response:
        assert cached(json.load(response)) == 0
    wait_for(
        lambda m: (
            m["ribn_active_requests"] == m["ribn_waiting_requests"] == 0
            and m["ribn_arena_free_pages"] == m["ribn_arena_total_pages"] > 0
            and m["ribn_arena_pending_free_pages"] == 0
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce checkpoint checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=[768, 1024])
    exercise(parser.parse_args().width)
