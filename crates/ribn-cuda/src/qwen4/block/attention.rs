//! First hybrid group: the GDN prefix followed by dense attention.
//! The short decode reduction changes above 256 keys. Do not cross that
//! boundary or build an unused sparse index for this bounded execution.
use super::{Blocks, GdnPrefix, PackedWeights, PrefixState, error, tensor};
use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;

const LIMIT: usize = 256;
const KV: usize = LIMIT * 512;

pub(super) struct Attention<'a> {
    query: CudaView<'a, u8>,
    key: CudaView<'a, u8>,
    value: CudaView<'a, u8>,
    q_norm: CudaView<'a, u8>,
    k_norm: CudaView<'a, u8>,
    pub(super) output: CudaView<'a, u8>,
}

impl<'a> Attention<'a> {
    pub(super) fn load(weights: &'a PackedWeights, layer: usize) -> Result<Self> {
        let get = |name, bytes| tensor(weights, layer, name, bytes);
        Ok(Self {
            query: get("attn_q.weight", 8192 * 64 * 34)?,
            key: get("attn_k.weight", 512 * 64 * 34)?,
            value: get("attn_v.weight", 512 * 64 * 34)?,
            q_norm: get("attn_q_norm.weight", 256 * 4)?,
            k_norm: get("attn_k_norm.weight", 256 * 4)?,
            output: get("attn_output.weight", 2048 * 128 * 34)?,
        })
    }
}

/// One private candidate history. Position counts complete rows, not bytes.
pub struct GroupState {
    prefix: PrefixState,
    keys: CudaSlice<u8>,
    values: CudaSlice<u8>,
    position: usize,
}

impl GroupState {
    pub const DEVICE_BYTES: usize = PrefixState::DEVICE_BYTES + 2 * KV;
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }
}

fn end_position(start: usize, rows: usize) -> Result<usize> {
    start
        .checked_add(rows)
        .filter(|&end| end <= LIMIT)
        .ok_or_else(|| {
            RibnError::CapacityExceeded("Qwen4 short attention exceeds 256 tokens".into())
        })
}

/// Reuses the entire prepared prefix workspace, including the QKV,
/// normalized query, head and output projection buffers.
pub struct HybridGroup<'a>(GdnPrefix<'a>);

impl<'a> HybridGroup<'a> {
    #[must_use]
    pub fn new(prefix: GdnPrefix<'a>) -> Self {
        Self(prefix)
    }

    pub fn reset(&self, allowance: usize) -> Result<GroupState> {
        if allowance < GroupState::DEVICE_BYTES {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 group history allowance".into(),
            ));
        }
        let stream = &self.0.blocks.stream;
        Ok(GroupState {
            prefix: self.0.reset(PrefixState::DEVICE_BYTES)?,
            keys: stream.alloc_zeros(KV).map_err(error)?,
            values: stream.alloc_zeros(KV).map_err(error)?,
            position: 0,
        })
    }

    /// Consume the entire history. Only publish branches and successor
    /// after successful completion of the weight stream.
    pub fn enqueue(
        &mut self,
        mut prior: GroupState,
        tokens: &[u32],
        branches: &mut CudaSlice<u16>,
    ) -> Result<GroupState> {
        let end = end_position(prior.position, tokens.len())?;
        prior.prefix = self.0.enqueue(prior.prefix, tokens, branches)?;
        self.0.blocks.attend(&mut prior, branches, tokens.len())?;
        prior.position = end;
        Ok(prior)
    }
}

impl Blocks<'_> {
    fn attend(
        &mut self,
        history: &mut GroupState,
        state: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        let split = i32::from(DenseBatch::for_rows(rows) == DenseBatch::Short);
        self.mix(3, state, rows, split, false)?;
        let w = &self.dense;
        let start = i32::try_from(history.position).unwrap();
        let n = i32::try_from(rows).unwrap();
        // SAFETY: prefix validated the row count and stream of the inseparable
        // history and branches. 9216 projected elements fit the GDN workspace
        // of 12288 elements per row. Eighteen CTAs write 16 queries and 2 KV heads; the
        // checked suffix ends within both fixed 512-byte-per-token arrays.
        unsafe {
            launch!(
                self,
                quantize,
                rows * 64,
                1,
                32,
                &self.mixed,
                &mut self.q,
                &0i32
            );
            launch!(
                self,
                qkv_dense,
                72,
                rows,
                128,
                &w.query,
                &w.key,
                &w.value,
                &self.q,
                &mut self.qkv
            );
            launch!(
                self,
                rotary,
                18,
                rows,
                256,
                &self.qkv,
                &w.q_norm,
                &w.k_norm,
                &start,
                &mut self.qk,
                &mut history.keys,
                &mut history.values
            );
            if rows == 1 {
                let count = start + 1;
                launch!(
                    self,
                    decode,
                    16,
                    1,
                    128,
                    &self.qk,
                    &self.qkv,
                    &history.keys,
                    &history.values,
                    &count,
                    &mut self.heads
                );
            } else {
                launch!(
                    self,
                    prefill,
                    16,
                    rows.div_ceil(16),
                    256,
                    &self.qk,
                    &self.qkv,
                    &history.keys,
                    &history.values,
                    &start,
                    &n,
                    &mut self.heads
                );
            }
        }
        self.finish(3, state, rows, split)
    }
}

#[cfg(test)]
mod tests;
