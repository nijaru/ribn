"""Check an isolated packed Qwen4 `ribn serve` on loopback, not throughput."""

import json
from http.client import HTTPConnection

PROMPT = "The capital of France is"
IDS = [760, 6511, 314, 9338, 369]
PIECES = [
    " Paris",
    ".",
    " The",
    " capital",
    " of",
    " Germany",
    " is",
    " Berlin",
    ".",
    " The",
]
EXPECTED = "".join(PIECES)


def post(prompt, *, path="completions", status=200, **options):
    body = {
        "model": "qwen4-35b-a3b",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 10,
    }
    body.update(options)
    conn = HTTPConnection("127.0.0.1", 18080, timeout=60)
    conn.request(
        "POST", f"/v1/{path}", json.dumps(body), {"Content-Type": "application/json"}
    )
    response = conn.getresponse()
    allowed = (status,) if isinstance(status, int) else status
    assert response.status in allowed, (path, response.status, response.read())
    return response


def dense_boundary():
    """The 1,021-token reference ends in a 29-row prefill tail."""
    prompt = [100 + (i * 197 + i // 19) % 30000 for i in range(1021)]
    post(prompt, status=400, max_tokens=4).close()
    with post(prompt, max_tokens=3) as response:
        result = json.load(response)
    assert result["usage"] == {
        "prompt_tokens": 1021,
        "completion_tokens": 3,
        "total_tokens": 1024,
    }
    assert result["choices"][0]["text"] == "ur.0", result
    assert result["choices"][0]["finish_reason"] == "length"
    print("PASS: dense boundary", result["choices"][0])


def main():
    for path in ("responses", "messages", "messages/count_tokens"):
        post(PROMPT, path=path, status=404).close()
    for invalid in ([248320], [1] * 1024, "1" * 1024):
        post(invalid, status=400, max_tokens=1).close()
    with post(PROMPT, stream=True, max_tokens=128) as stream:
        first = next(line for line in stream if line.startswith(b"data:"))
        assert json.loads(first[5:])["choices"][0]["text"] == " Paris"
    for prompt in (PROMPT, IDS):
        with post(prompt) as response:
            result = json.load(response)
            assert result["choices"][0]["text"] == EXPECTED, result
            assert result["usage"]["prompt_tokens"] == 5
            assert result["usage"]["completion_tokens"] == 10
    with post(PROMPT, stream=True) as stream:
        events = [line[5:].strip() for line in stream if line.startswith(b"data:")]
        assert events.pop() == b"[DONE]"
        assert (
            "".join(json.loads(event)["choices"][0]["text"] for event in events)
            == EXPECTED
        )
    print("PASS: routes, limits, disconnect recovery, literal/ID parity and SSE")


if __name__ == "__main__":
    main()
