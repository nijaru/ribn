import unittest

from qwen4_state import state_profile

# The final attention entry belongs to the prediction block, not the base tower.
HEADER = {
    "qwen4exp.block_count": 41,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.context_length": 1048576,
    "qwen4exp.full_attention_interval": 4,
    "qwen4exp.attention.recurrent_layers": [True, True, True, False] * 10 + [False],
    "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 10 + [4],
    "qwen4exp.attention.indexer.top_k": 2048,
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.value_length": 256,
    "qwen4exp.ssm.group_count": 16,
    "qwen4exp.ssm.time_step_rank": 32,
    "qwen4exp.ssm.state_size": 128,
    "qwen4exp.ssm.conv_kernel": 4,
    "qwen4exp.ple.conv_kernel": 4,
    "qwen4exp.ple.ngram_size": 3,
    "qwen4exp.hyper_connection.count": 4,
    "qwen4exp.embedding_length": 2048,
}


class HybridStateTest(unittest.TestCase):
    def test_sparse_selection_does_not_bound_retained_state(self):
        profile = state_profile(HEADER, 248320, 262144)
        self.assertEqual(profile["selected_block_budget"], 512)
        self.assertEqual(profile["checkpoint_payload_bytes"], 67172352)
        rows = {
            r["processed_tokens"]: r
            for r in profile["growth_targets_before_allocator_rounding"]
        }
        self.assertFalse(rows[2048]["sparse_selection"])
        self.assertTrue(rows[2049]["sparse_selection"])
        self.assertEqual(rows[2048]["kv_bytes"], rows[2049]["kv_bytes"])
        self.assertEqual(rows[16384]["growth_target_tokens"], 16384)
        self.assertEqual(rows[16385]["growth_target_tokens"], 24576)
        self.assertEqual(rows[262144]["state_and_checkpoint_bytes"], 2901592064)

    def test_ceiling_clamps_growth_and_preserves_partial_index_block(self):
        rows = state_profile(HEADER, 248320, 2049)[
            "growth_targets_before_allocator_rounding"
        ]
        self.assertEqual(rows[-1]["growth_target_tokens"], 2049)
        self.assertEqual(rows[-1]["index_pool_bytes"], 513 * 1280)
        self.assertEqual(rows[-1]["kv_bytes"], 2049 * 10240)

    def test_rejects_unsupported_layout_and_context(self):
        for context in [15, 1048577]:
            with self.assertRaises(ValueError):
                state_profile(HEADER, 248320, context)
        for field, value in [
            ("full_attention_interval", 5),
            ("attention.indexer.top_k", 2049),
            ("attention.compress_ratios", [1] * 41),
        ]:
            with self.assertRaises(ValueError):
                state_profile({**HEADER, f"qwen4exp.{field}": value}, 248320, 4096)
