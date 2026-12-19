"""Serial Qwen4 chat extraction screen on a local SQuAD v1.1 dev file."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from gemma4_decode_quality import DATASET_SHA256, answer_score
from qwen4_chat import chat


def cases(dataset):
    data = dataset.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("expected SQuAD v1.1 dev")

    def key(qa):
        return hashlib.sha256(("ribn-qwen4-v1:" + qa["id"]).encode()).digest()

    # Select three paragraphs per article without consulting answer lengths or scores.
    for article in json.loads(data)["data"]:
        pool = [(min(p["qas"], key=key), p["context"]) for p in article["paragraphs"]]
        for qa, context in sorted(pool, key=lambda pair: key(pair[0]))[:3]:
            prompt = (
                "Answer the question with the shortest exact span from the passage. "
                "Return only that span, without explanation.\n\n"
                f"Passage: {context}\n\nQuestion: {qa['question']}"
            )
            yield qa, prompt


def trial(qa, prompt):
    with chat(
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="off",
        max_tokens=48,
    ) as response:
        result = json.load(response)
    choice = result["choices"][0]
    text = choice["message"]["content"]
    em, f1 = answer_score(text, qa["answers"])
    return {
        "id": qa["id"],
        "answer": text,
        "em": em,
        "f1": float(f1),
        "finish": choice["finish_reason"],
        "usage": result["usage"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    exact = truncated = 0
    total_f1 = 0.0
    seen = set()
    for qa, prompt in cases(args.dataset):
        row = trial(qa, prompt)
        if row["id"] in seen or row["finish"] not in ("stop", "length"):
            raise ValueError(f"invalid result: {row}")
        seen.add(row["id"])
        exact += row["em"]
        total_f1 += row["f1"]
        truncated += row["finish"] == "length"
        print(json.dumps(row), flush=True)
    if len(seen) != 144:
        raise ValueError("incomplete question set")
    print(
        f"EM {exact}/{len(seen)}, F1 {total_f1 / len(seen):.6f}, truncated {truncated}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
