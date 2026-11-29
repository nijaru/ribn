//! Checked layout and materialization for fixed batch scratch on Metal.

use engine_metal::{MetalDeviceBf16, MetalDeviceU32};

use super::{Gemma4MetalModelWideConfig, execution_backing::checked_buffer_bytes};
use crate::{Gemma4Config, Gemma4Error};

pub(super) struct BatchScratch<B = MetalDeviceBf16, U = MetalDeviceU32> {
    pub(super) hidden: B,
    pub(super) normed: B,
    pub(super) proj_out: B,
    pub(super) ple_id: B,
    pub(super) ple_proj: B,
    pub(super) per_layer_ple: B,
    pub(super) q_buf: B,
    pub(super) k_buf: B,
    pub(super) v_buf: B,
    pub(super) attn_out: B,
    pub(super) ffn_gate: B,
    pub(super) ffn_up: B,
    pub(super) ple_gate: B,
    pub(super) tail_hidden: B,
    pub(super) tail_normed: B,
    pub(super) tail_ple: B,
    pub(super) final_normed: B,
    pub(super) logits: B,
    pub(super) token_ids: U,
    pub(super) row_slot: U,
    pub(super) row_pos: U,
    pub(super) out_row_slot: U,
    pub(super) out_row_pos: U,
    pub(super) block_table: U,
    pub(super) output_rows: U,
    pub(super) argmax_out: U,
    pub(super) error_flag: U,
}

pub(super) struct ScratchLayout {
    batch_rows: usize,
    output_rows: usize,
    hidden: usize,
    packed_ple: usize,
    q: usize,
    kv: usize,
    ffn: usize,
    ple: usize,
    output_hidden: usize,
    output_ple: usize,
    output_logits: usize,
    block_table: usize,
}

impl ScratchLayout {
    pub(super) fn new(
        config: &Gemma4Config,
        limits: Gemma4MetalModelWideConfig,
        max_pages_per_seq: usize,
    ) -> Result<Self, Gemma4Error> {
        let batch_rows = limits.max_batch_tokens;
        let output_rows = limits.max_sequences;
        let max_head_dim = config
            .layers()
            .iter()
            .map(|layer| layer.head_dim)
            .max()
            .ok_or_else(invalid_size)?;
        let q_cols = elements(config.num_attention_heads(), max_head_dim)?;
        let kv_cols = elements(config.num_key_value_heads(), max_head_dim)?;
        Ok(Self {
            batch_rows,
            output_rows,
            hidden: elements(batch_rows, config.hidden_size())?,
            packed_ple: elements(batch_rows, config.packed_ple_dim())?,
            q: elements(batch_rows, q_cols)?,
            kv: elements(batch_rows, kv_cols)?,
            ffn: elements(batch_rows, config.intermediate_size())?,
            ple: elements(batch_rows, config.ple_dim())?,
            output_hidden: elements(output_rows, config.hidden_size())?,
            output_ple: elements(output_rows, config.ple_dim())?,
            output_logits: elements(output_rows, config.vocab_size())?,
            block_table: elements(output_rows, max_pages_per_seq)?,
        })
    }

    pub(super) fn bytes(&self) -> Result<u64, Gemma4Error> {
        let mut bf16 = 0_u64;
        let mut u32 = 0_u64;
        self.build(
            |n| add_buffer_bytes(&mut bf16, n, size_of::<u16>()),
            |n| add_buffer_bytes(&mut u32, n, size_of::<u32>()),
        )?;
        bf16.checked_add(u32).ok_or_else(invalid_size)
    }

    // The same typed inventory drives accounting and actual buffer allocation.
    pub(super) fn build<B, U>(
        &self,
        mut bf16: impl FnMut(usize) -> Result<B, Gemma4Error>,
        mut u32: impl FnMut(usize) -> Result<U, Gemma4Error>,
    ) -> Result<BatchScratch<B, U>, Gemma4Error> {
        Ok(BatchScratch {
            hidden: bf16(self.hidden)?,
            normed: bf16(self.hidden)?,
            proj_out: bf16(self.hidden)?,
            ple_id: bf16(self.packed_ple)?,
            ple_proj: bf16(self.packed_ple)?,
            per_layer_ple: bf16(self.packed_ple)?,
            q_buf: bf16(self.q)?,
            k_buf: bf16(self.kv)?,
            v_buf: bf16(self.kv)?,
            attn_out: bf16(self.q)?,
            ffn_gate: bf16(self.ffn)?,
            ffn_up: bf16(self.ffn)?,
            ple_gate: bf16(self.ple)?,
            tail_hidden: bf16(self.output_hidden)?,
            tail_normed: bf16(self.output_hidden)?,
            tail_ple: bf16(self.output_ple)?,
            final_normed: bf16(self.output_hidden)?,
            logits: bf16(self.output_logits)?,
            token_ids: u32(self.batch_rows)?,
            row_slot: u32(self.batch_rows)?,
            row_pos: u32(self.batch_rows)?,
            out_row_slot: u32(self.output_rows)?,
            out_row_pos: u32(self.output_rows)?,
            block_table: u32(self.block_table)?,
            output_rows: u32(self.output_rows)?,
            argmax_out: u32(self.output_rows)?,
            error_flag: u32(1)?,
        })
    }
}

fn elements(rows: usize, cols: usize) -> Result<usize, Gemma4Error> {
    rows.checked_mul(cols).ok_or_else(invalid_size)
}

fn add_buffer_bytes(
    total: &mut u64,
    elements: usize,
    element_bytes: usize,
) -> Result<(), Gemma4Error> {
    *total = checked_buffer_bytes(elements, element_bytes)
        .and_then(|bytes| total.checked_add(bytes))
        .ok_or_else(invalid_size)?;
    Ok(())
}

fn invalid_size() -> Gemma4Error {
    Gemma4Error::new("Metal batch scratch", "invalid or overflowing buffer size")
}
