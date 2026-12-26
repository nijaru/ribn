"""Check the pinned Glimmer greedy fixture through the CLI and a loopback server."""

import argparse
import json
import os
import socket
import subprocess
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection

PROMPT = "The capital of France is"
IDS = [200000, 954, 7963, 323, 11698, 373]
TEXT = " Paris. The"


def check_usage(usage):
    assert usage["prompt_tokens"] == len(IDS), usage
    assert usage["completion_tokens"] == 3, usage


def check_http(port, chat, timing):
    def post(path, payload, status=200):
        with closing(HTTPConnection("127.0.0.1", port, timeout=1200)) as conn:
            conn.request(
                "POST",
                f"/v1/{path}",
                json.dumps(payload),
                {"Content-Type": "application/json"},
            )
            with conn.getresponse() as response:
                data = response.read()
                assert response.status == status, (path, response.status, data)
                return data

    for route in ("responses", "messages", "messages/count_tokens"):
        post(route, {}, 404)
    request = {
        "model": "glimmer",
        "messages": [{"role": "user", "content": "Reply with just the number 7."}],
        "max_tokens": 128,
        "temperature": 0,
        "reasoning_effort": "low",
    }
    post("chat/completions", dict(request, reasoning_effort="off"), 400)
    post("chat/completions", dict(request, messages=request["messages"] * 2), 400)
    if chat:
        result = json.loads(post("chat/completions", request))
        print(result["usage"], result["choices"][0]["finish_reason"], flush=True)
        assert result["usage"]["prompt_tokens"] == 149
        assert result["usage"]["completion_tokens"] == 53
        (choice,) = result["choices"]
        assert choice["finish_reason"] == "stop" and choice["message"] == {
            "role": "assistant",
            "content": "7",
        }, choice
        return
    # Stop within the first, non-user message. No header or private text may
    # reach the wire, and usage must still include all four generated tokens.
    chunks = sse(
        post(
            "chat/completions",
            dict(
                request,
                max_tokens=4,
                stream=True,
                stream_options={"include_usage": True},
            ),
        )
    )
    assert chunks[-1]["usage"]["completion_tokens"] == 4
    assert chunks[-1]["usage"]["prompt_tokens"] == 149
    role, finish = [choice for event in chunks for choice in event["choices"]]
    assert role["delta"] == {"role": "assistant"}
    assert finish["delta"] == {} and finish["finish_reason"] == "length"
    args = {"model": "glimmer", "max_tokens": 3, "temperature": 0}
    post("completions", dict(args, prompt=[202048]), 400)
    for trial in range(4 if timing else 1):
        start = time.perf_counter()
        result = json.loads(post("completions", dict(args, prompt=PROMPT)))
        elapsed = time.perf_counter() - start
        check_usage(result["usage"])
        (choice,) = result["choices"]
        assert choice["finish_reason"] == "length" and choice["text"] == TEXT, choice
        if trial:
            print(f"warm completion {trial}: {elapsed * 1000:.2f} ms", flush=True)
    data = post(
        "completions",
        dict(args, prompt=IDS, stream=True, stream_options={"include_usage": True}),
    )
    events = sse(data)
    check_usage(events[-1]["usage"])
    choices = [choice for event in events for choice in event["choices"]]
    assert choices[-1]["finish_reason"] == "length", choices
    assert "".join(choice["text"] for choice in choices) == TEXT, choices


def sse(data):
    chunks = [
        line[5:].strip() for line in data.splitlines() if line.startswith(b"data:")
    ]
    assert chunks.pop() == b"[DONE]"
    return [json.loads(chunk) for chunk in chunks]


@contextmanager
def serve(binary, model, *options, stdout=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with subprocess.Popen(
        [
            binary,
            "serve",
            model,
            "--bind",
            f"127.0.0.1:{port}",
            "--model-name",
            "glimmer",
            "--connection-deadline-secs",
            "1200",
            *options,
        ],
        stdout=stdout,
    ) as server:
        try:
            deadline = time.monotonic() + 120
            while True:
                assert server.poll() is None and time.monotonic() < deadline, (
                    "server startup failed"
                )
                try:
                    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
                        conn.request("GET", "/readyz")
                        with conn.getresponse() as response:
                            assert response.status == 200
                    break
                except ConnectionRefusedError:
                    time.sleep(0.2)
            yield port, server.pid
        finally:
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
                raise
        assert server.returncode == 0, server.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--timing",
        action="store_true",
        help="time three warm six-input, three-output loopback requests",
    )
    modes.add_argument(
        "--chat",
        action="store_true",
        help="check structural chat instead of literal completions",
    )
    args = parser.parse_args()
    chat = args.chat
    binary = "target/release/ribn"
    model = os.environ["RIBN_GLIMMER_GGUF"]
    if not chat:
        result = json.loads(
            subprocess.check_output(
                [
                    binary,
                    "generate",
                    model,
                    "--prompt",
                    PROMPT,
                    "--max-tokens",
                    "3",
                    "--json",
                ],
                timeout=180,
            )
        )
        check_usage(result)
        assert result["text"] == TEXT and result["token_ids"] == [13796, 26, 589], (
            result
        )
        print(result, flush=True)
    with serve(binary, model) as (port, pid):
        if args.timing:
            rows = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            for row in rows.splitlines():
                gpu_pid, memory = row.split(",")
                if int(gpu_pid) == pid:
                    print(f"ready GPU memory: {memory.strip()} MiB", flush=True)
        check_http(port, chat, args.timing)
    print("Glimmer endpoint checks passed")


if __name__ == "__main__":
    main()
