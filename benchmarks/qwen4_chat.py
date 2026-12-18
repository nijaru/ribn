"""Single-turn Qwen4 chat and raw reference-ID parity on loopback."""

import json
from http.client import HTTPConnection

from qwen4_http import post


def chat(status=200, *, port=18080, **options):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Reply yes."}],
        "temperature": 0,
        "max_tokens": 200,
        **options,
    }
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(body),
        {"Content-Type": "application/json"},
    )
    response = conn.getresponse()
    assert response.status == status, (response.status, response.read())
    return response


def main():
    for invalid in [
        {"reasoning_effort": "medium"},
        {"messages": [{"role": "assistant", "content": "x"}]},
        {"stop": "yes"},
        {"logprobs": True},
        {"tools": []},
        {"max_tokens": 2048},
    ]:
        chat(400, **invalid).close()
    with chat(max_tokens=1) as response:
        truncated = json.load(response)["choices"][0]
        assert truncated["finish_reason"] == "length"
        assert truncated["message"] == {
            "role": "assistant",
            "reasoning_content": "The",
            "content": "",
        }
    for effort, suffix in [
        ("off", [974]),
        ("low", [3238]),
        ("high", [1496]),
        ("xhigh", [830, 11553]),
    ]:
        ids = [
            248045,
            8678,
            198,
            24342,
            286,
            4879,
            369,
            716,
            310,
            *suffix,
            13,
            248046,
            198,
            248045,
            846,
            198,
            20206,
            9542,
            13,
            248046,
            198,
            248045,
            74455,
            198,
            248068,
        ]
        if effort == "off":
            ids.append(248069)
        with post(ids, max_tokens=200) as response:
            raw = json.load(response)
        with chat(reasoning_effort=effort) as response:
            full = json.load(response)
        print(effort, full["usage"], flush=True)
        choice = full["choices"][0]
        message = choice["message"]
        assert message["content"] == "Yes."
        assert bool(message.get("reasoning_content")) == (effort != "off")
        assert (
            full["usage"]["completion_tokens"]
            == {"off": 3, "low": 17, "high": 39, "xhigh": 132}[effort]
        )
        assert full["usage"] == raw["usage"]
        assert full["usage"]["prompt_tokens"] == len(ids)
        assert choice["finish_reason"] == raw["choices"][0]["finish_reason"]
        assert (
            message.get("reasoning_content", "") + message["content"]
            == raw["choices"][0]["text"]
        )
        fields = {"content": ""}
        if effort != "off":
            fields["reasoning_content"] = ""
        with chat(
            reasoning_effort=effort, stream=True, stream_options={"include_usage": True}
        ) as response:
            finish = usage = None
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                for part in event["choices"]:
                    finish = part.get("finish_reason") or finish
                    for key, value in part["delta"].items():
                        if key != "role":
                            fields[key] += value
            else:
                raise AssertionError("missing [DONE]")
        assert finish == choice["finish_reason"] and usage == full["usage"]
        assert message == {"role": "assistant", **fields}


if __name__ == "__main__":
    main()
