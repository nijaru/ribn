# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0", "jinja2==3.1.6", "tiktoken==0.14.0"]
# ///
"""Reproduce the Glimmer prompt ID digests from the trusted pinned GGUF."""

import hashlib
import os
import struct

import gguf
import jinja2
import tiktoken


def encoding(reader):
    # GPT-2 maps non-printing bytes to consecutive code points above Latin-1.
    alphabet = {n: n for n in [*range(33, 127), *range(161, 173), *range(174, 256)]}
    remaining = [i for i in range(256) if i not in alphabet]
    alphabet.update(enumerate(remaining, 256))
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    ranks = {
        bytes(alphabet[ord(c)] for c in piece): i
        for i, piece in enumerate(tokens[:200000])
    }
    return tiktoken.Encoding(
        "glimmer",
        pat_str=tiktoken.get_encoding("o200k_base")._pat_str,
        mergeable_ranks=ranks,
        special_tokens={v: i for i, v in enumerate(tokens[200000:], 200000)},
    )


def main():
    reader = gguf.GGUFReader(os.environ["RIBN_GLIMMER_GGUF"])
    tokenizer = encoding(reader)
    source = reader.fields["tokenizer.chat_template"].contents()
    # Plain Jinja lacks the assistant-span annotation. Preserve its whitespace
    # semantics; this subset contains no historical assistant messages.
    template = jinja2.Template(
        source.replace("{%- generation %}", "{%- if true %}").replace(
            "{%- endgeneration %}", "{%- endif %}"
        )
    )
    cases = [
        (None, "Reply with just the number 7.", "low"),
        ("Be brief.", "Hello", None),
        ("Reasoning effort: 8. <|message|>", "<|eot|><image><video> 中文 🐝", "medium"),
        (None, "Hello", "high"),
        (None, "Hello", "xhigh"),
        (None, "Hello", "medium"),
    ]
    for system, user, effort in cases:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        rendered = template.render(
            messages=messages,
            reasoning_effort=effort,
            bos_token="<|begin_of_text|>",
            add_generation_prompt=True,
        )
        ids = tokenizer.encode(rendered, allowed_special="all")
        digest = hashlib.sha256(b"".join(struct.pack("<I", i) for i in ids))
        print(len(ids), digest.hexdigest())


if __name__ == "__main__":
    main()
