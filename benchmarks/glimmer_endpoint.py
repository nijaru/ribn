"""Check the pinned Glimmer greedy fixture through the CLI and a loopback server."""

import json
import os
import socket
import subprocess
import time
from contextlib import closing
from http.client import HTTPConnection

PROMPT = "The capital of France is"
IDS = [200000, 954, 7963, 323, 11698, 373]
TEXT = " Paris. The"


def check_usage(usage):
    assert usage["prompt_tokens"] == len(IDS), usage
    assert usage["completion_tokens"] == 3, usage


def check_http(port):
    def post(path, payload, status=200):
        with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as conn:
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

    for route in ("chat/completions", "responses", "messages", "messages/count_tokens"):
        post(route, {}, 404)
    args = {"model": "glimmer", "max_tokens": 3, "temperature": 0}
    post("completions", dict(args, prompt=[202048]), 400)
    result = json.loads(post("completions", dict(args, prompt=PROMPT)))
    check_usage(result["usage"])
    (choice,) = result["choices"]
    assert choice["finish_reason"] == "length" and choice["text"] == TEXT, choice
    data = post(
        "completions",
        dict(args, prompt=IDS, stream=True, stream_options={"include_usage": True}),
    )
    chunks = [
        line[5:].strip() for line in data.splitlines() if line.startswith(b"data:")
    ]
    assert chunks.pop() == b"[DONE]"
    events = [json.loads(chunk) for chunk in chunks]
    check_usage(events[-1]["usage"])
    choices = [choice for event in events for choice in event["choices"]]
    assert choices[-1]["finish_reason"] == "length", choices
    assert "".join(choice["text"] for choice in choices) == TEXT, choices


def main():
    binary = "target/release/ribn"
    model = os.environ["RIBN_GLIMMER_GGUF"]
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
    assert result["text"] == TEXT and result["token_ids"] == [13796, 26, 589], result
    print(result, flush=True)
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
        ]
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
            check_http(port)
        finally:
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
                raise
        assert server.returncode == 0, server.returncode
    print("Glimmer CLI and loopback completions passed")


if __name__ == "__main__":
    main()
