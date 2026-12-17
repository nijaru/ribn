//! First hybrid group: the GDN prefix followed by dense attention.
//! Dense only: sparse selection would first be needed at 2,049 keys.
use super::{Blocks, GdnPrefix, PackedWeights, PrefixState, error, tensor};
use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;

const LIMIT: usize = super::super::DENSE_CONTEXT;
// q4_attention_split stores four 16-key tiles for each of 32 splits.
const _: () = assert!(LIMIT <= 32 * 4 * 16);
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

pub(super) struct Kv {
    keys: CudaSlice<u8>,
    values: CudaSlice<u8>,
}
impl Kv {
    pub(super) const BYTES: usize = 2 * KV;
    pub(super) fn new(blocks: &Blocks<'_>) -> Result<Self> {
        Ok(Self {
            keys: blocks.stream.alloc_zeros(KV).map_err(error)?,
            values: blocks.stream.alloc_zeros(KV).map_err(error)?,
        })
    }
}

/// One private candidate history. Position counts complete rows, not bytes.
pub struct GroupState {
    prefix: PrefixState,
    kv: Kv,
    position: usize,
}

impl GroupState {
    pub const DEVICE_BYTES: usize = PrefixState::DEVICE_BYTES + Kv::BYTES;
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
            RibnError::CapacityExceeded("Qwen4 dense attention capacity exceeded".into())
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

    pub(super) fn blocks(&self) -> &Blocks<'a> {
        &self.0.blocks
    }
    pub(super) fn blocks_mut(&mut self) -> &mut Blocks<'a> {
        &mut self.0.blocks
    }

    pub fn reset(&self, allowance: usize) -> Result<GroupState> {
        if allowance < GroupState::DEVICE_BYTES {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 group history allowance".into(),
            ));
        }
        Ok(GroupState {
            prefix: self.0.reset(PrefixState::DEVICE_BYTES)?,
            kv: Kv::new(&self.0.blocks)?,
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
        self.enqueue_rows([&mut prior], tokens, branches)?;
        Ok(prior)
    }

    pub(super) fn enqueue_rows<const N: usize>(
        &mut self,
        mut histories: [&mut GroupState; N],
        tokens: &[u32],
        branches: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let n = tokens.len() / N;
        for h in &histories {
            end_position(h.position, n)?;
        }
        self.0.enqueue_rows(
            histories.each_mut().map(|h| &mut h.prefix),
            tokens,
            branches,
        )?;
        self.0.blocks.attend(
            0,
            histories.each_mut().map(|h| (&mut h.kv, h.position)),
            branches,
        )?;
        for h in histories {
            h.position += n;
        }
        Ok(())
    }
}

impl Blocks<'_> {
    pub(super) fn attend<const N: usize>(
        &mut self,
        group: usize,
        histories: [(&mut Kv, usize); N],
        state: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let rows = state.len() / 8192;
        let layer = group * 4 + 3;
        let split = i32::from(DenseBatch::for_rows(rows) == DenseBatch::Short);
        self.mix::<N>(layer, state, rows, split, false)?;
        let w = &self.banks[group].dense;
        let n = i32::try_from(rows / N).unwrap();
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
            for (lane, (history, position)) in histories.into_iter().enumerate() {
                let start = i32::try_from(position).unwrap();
                // Attention packs 9216 BF16 QKV and 4096 BF16 queries per row.
                // Query scratch is allocated in f32 units for GDN.
                let raw = self.qkv.slice(lane * 9216..);
                launch!(
                    self,
                    rotary,
                    18,
                    n,
                    256,
                    &raw,
                    &w.q_norm,
                    &w.k_norm,
                    &start,
                    &mut self.qk.slice_mut(lane * 2048..),
                    &mut history.keys,
                    &mut history.values
                );
                if n == 1 {
                    let count = start + 1;
                    let (kernel, threads) = if count <= 256 {
                        (&self.k.decode, 128)
                    } else {
                        (&self.k.split_decode, 256)
                    };
                    self.stream
                        .launch_builder(kernel)
                        .arg(&self.qk.slice(lane * 2048..))
                        .arg(&raw)
                        .arg(&history.keys)
                        .arg(&history.values)
                        .arg(&count)
                        .arg(&mut self.heads.slice_mut(lane * 4096..))
                        .launch(LaunchConfig {
                            grid_dim: (16, 1, 1),
                            block_dim: (threads, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(error)?;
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
        }
        self.finish::<N>(layer, state, rows, split)
    }
}

#[cfg(test)]
mod tests;
