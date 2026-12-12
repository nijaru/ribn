"""Logical state in the pinned Seppia Qwen4 FP8 path, not a VRAM estimator."""

SEPPIA_REVISION = "cc104b51f6cabe5180c8434df74a84635dafb7df"
INITIAL = 16_384
GROWTH = 8_192


def state_profile(metadata, vocab, context):
    """One base-model sequence growing from empty, without a drafter or reuse."""
    cfg = {k.removeprefix("qwen4exp."): v for k, v in metadata.items()}
    if not 16 <= context <= cfg["context_length"]:
        raise ValueError(f"context must be in 16..{cfg['context_length']}")
    layers = cfg["block_count"] - cfg["nextn_predict_layers"]
    recurrent = cfg["attention.recurrent_layers"][:layers]
    ratios = cfg["attention.compress_ratios"][:layers]
    interval = cfg["full_attention_interval"]
    if recurrent != [bool((i + 1) % interval) for i in range(layers)]:
        raise ValueError("layer order disagrees with Seppia full-attention interval")
    attention = recurrent.count(False)
    ratio = max(ratios)
    if not ratio or ratios != [0 if r else ratio for r in recurrent]:
        raise ValueError("expected one compression ratio for attention layers")
    budget = cfg["attention.indexer.top_k"]
    if budget < ratio or budget % ratio:
        raise ValueError("indexer budget must span whole compressed blocks")

    # arch.h: FP32 GDN convolution and matrix state, PLE convolution and QSA tail.
    keys = cfg["ssm.group_count"]
    values = cfg["ssm.time_step_rank"]
    width = cfg["ssm.state_size"]
    index_width = cfg["attention.indexer.key_length"]
    fixed = {
        "gdn_conv": 4
        * sum(recurrent)
        * (cfg["ssm.conv_kernel"] - 1)
        * (2 * keys + values)
        * width,
        "gdn_matrix": 4 * sum(recurrent) * values * width**2,
        "ple_conv": 4
        * (cfg["ple.conv_kernel"] - 1)
        * cfg["ple.ngram_size"]
        * cfg["hyper_connection.count"]
        * cfg["embedding_length"],
        "index_tail": 4 * attention * ratio * index_width,
    }
    checkpoint = sum(fixed.values()) + 4 * vocab
    # kv.h: no auxiliary bytes for FP8. Sparse selection limits reads, not storage.
    kv = (
        attention
        * cfg["attention.head_count_kv"]
        * (cfg["attention.key_length"] + cfg["attention.value_length"])
    )
    pool = attention * index_width
    rows = []
    for tokens in sorted(
        {1, budget, budget + 1, INITIAL, INITIAL + 1, 65536, 131072, context}
    ):
        if tokens > context:
            continue
        target = min(context, max(INITIAL, (tokens + GROWTH - 1) // GROWTH * GROWTH))
        kv_bytes = kv * target
        index_bytes = pool * ((target + ratio - 1) // ratio)
        rows.append(
            {
                "processed_tokens": tokens,
                "sparse_selection": tokens > budget,
                "growth_target_tokens": target,
                "kv_bytes": kv_bytes,
                "index_pool_bytes": index_bytes,
                "state_and_checkpoint_bytes": sum(fixed.values())
                + checkpoint
                + kv_bytes
                + index_bytes,
            }
        )
    return {
        "seppia_revision": SEPPIA_REVISION,
        "context_limit": context,
        "fixed_live_bytes": fixed,
        "checkpoint_payload_bytes": checkpoint,
        "kv_bytes_per_token": kv,
        "index_block_tokens": ratio,
        "index_bytes_per_block": pool,
        "selected_block_budget": budget // ratio,
        "growth_targets_before_allocator_rounding": rows,
    }
