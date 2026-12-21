//! First hybrid group: the GDN prefix followed by attention.
use super::sparse::{self, IndexState};
use super::{Blocks, GdnPrefix, PackedWeights, PrefixState, error, tensor};
use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;

const LIMIT: usize = super::super::DENSE_CONTEXT;
// q4_attention_split stores four 16-key tiles for each of 32 splits.
const _: () = assert!(LIMIT <= 32 * 4 * 16);
// Each split writes 256 values, one peak and one mass per head.
const _: () = assert!(super::super::gemm::WORKSPACE >= 16 * 32 * 258 * size_of::<f32>());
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
    pub(super) keys: CudaSlice<u8>,
    pub(super) values: CudaSlice<u8>,
    pub(super) index: Option<IndexState>,
}
impl Kv {
    pub(super) const BYTES: usize = 2 * KV;
    pub(super) const SPARSE_BYTES: usize = sparse::LIMIT * 1024 + IndexState::BYTES;
    pub(super) fn new(blocks: &Blocks<'_>) -> Result<Self> {
        let size = if blocks.sparse.is_some() {
            sparse::LIMIT * 512
        } else {
            KV
        };
        Ok(Self {
            index: blocks
                .sparse
                .as_ref()
                .map(|_| IndexState::new(blocks))
                .transpose()?,
            keys: blocks.stream.alloc_zeros(size).map_err(error)?,
            values: blocks.stream.alloc_zeros(size).map_err(error)?,
        })
    }
}

/// One private candidate history. Position counts complete rows, not bytes.
pub struct GroupState {
    pub(super) prefix: PrefixState,
    pub(super) kv: Kv,
    pub(super) position: usize,
}

impl GroupState {
    pub const DEVICE_BYTES: usize = PrefixState::DEVICE_BYTES + Kv::BYTES;
    pub(super) const SPARSE_BYTES: usize = PrefixState::DEVICE_BYTES + Kv::SPARSE_BYTES;
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }
}

fn end_position(start: usize, rows: usize, indexed: bool) -> Result<usize> {
    let limit = if indexed { sparse::LIMIT } else { LIMIT };
    start
        .checked_add(rows)
        .filter(|&end| end <= limit)
        .ok_or_else(|| {
            RibnError::CapacityExceeded("Qwen4 attention suffix exceeds prepared capacity".into())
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
        let required = if self.blocks().sparse.is_some() {
            GroupState::SPARSE_BYTES
        } else {
            GroupState::DEVICE_BYTES
        };
        if allowance < required {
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
            let indexed = self.blocks().sparse.is_some();
            if h.kv.index.is_some() != indexed {
                return Err(RibnError::InvalidArgument(
                    "wrong Qwen4 history layout".into(),
                ));
            }
            end_position(h.position, n, indexed)?;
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
            AttentionOutput::Branches,
        )?;
        for h in histories {
            h.position += n;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AttentionOutput {
    Branches,
    HistoryOnly,
}

impl Blocks<'_> {
    fn decode_attention(
        &mut self,
        group: usize,
        history: &Kv,
        start: i32,
        lane: usize,
    ) -> Result<()> {
        let count = start + 1;
        let q = self.qk.slice(lane * 2048..);
        let raw = self.qkv.slice(lane * 9216..);
        let mut out = self.heads.slice_mut(lane * 4096..);
        // SAFETY: one output CTA per head. The checked suffix includes
        // this row. Sparse IDs were ranked on this stream. Dense split
        // borrows the idle GEMM workspace for 32 disjoint partials per
        // head; merge completes before the next lane or projection.
        unsafe {
            if start as usize >= LIMIT {
                let index = self.sparse.as_ref().unwrap();
                self.stream
                    .launch_builder(&index.attend)
                    .arg(&q)
                    .arg(&raw)
                    .arg(&history.keys)
                    .arg(&history.values)
                    .arg(&count)
                    .arg(&index.indices[group].selected)
                    .arg(&mut out)
                    .launch(super::grid(16, 1, 256))
                    .map_err(error)?;
            } else if count as usize <= super::SHORT_KEYS {
                launch!(
                    self,
                    decode,
                    16,
                    1,
                    128,
                    &q,
                    &raw,
                    &history.keys,
                    &history.values,
                    &self.decode_position,
                    &mut out
                );
            } else {
                launch!(
                    self,
                    split_decode,
                    16,
                    8,
                    128,
                    &q,
                    &history.keys,
                    &history.values,
                    &self.decode_position,
                    &mut self.moe.workspace
                );
                launch!(
                    self,
                    merge_decode,
                    16,
                    1,
                    256,
                    &self.moe.workspace,
                    &raw,
                    &self.decode_position,
                    &mut out
                );
            }
        }
        Ok(())
    }

    fn prefill_attention(
        &mut self,
        group: usize,
        history: &Kv,
        start: i32,
        rows: i32,
    ) -> Result<()> {
        let dense = (i32::try_from(LIMIT).unwrap() - start).clamp(0, rows);
        // SAFETY: both kernels use the same checked QKV and output rows,
        // partitioned at the first sparse query. Only ranks for the suffix
        // were materialized, starting at selection row zero.
        unsafe {
            if dense > 0 {
                launch!(
                    self,
                    prefill,
                    16,
                    (dense + 15) / 16,
                    256,
                    &self.qk,
                    &self.qkv,
                    &history.keys,
                    &history.values,
                    &start,
                    &dense,
                    &mut self.heads
                );
            }
            if dense < rows {
                let sparse = self.sparse.as_ref().unwrap();
                self.stream
                    .launch_builder(&sparse.prefill)
                    .arg(&self.qk)
                    .arg(&self.qkv)
                    .arg(&history.keys)
                    .arg(&history.values)
                    .arg(&start)
                    .arg(&dense)
                    .arg(&sparse.indices[group].selected)
                    .arg(&mut self.heads)
                    .launch(super::grid(16, (rows - dense) as usize, 128))
                    .map_err(error)?;
            }
        }
        Ok(())
    }

    fn project_attention(&mut self, group: usize, rows: usize, split: i32) -> Result<()> {
        let w = &self.banks[group].dense;
        // SAFETY: prefix validated the row count and stream of the inseparable
        // history and branches. 9216 projected elements fit the GDN workspace
        // of 12288 elements per row.
        unsafe {
            if rows >= 64 {
                let wide = self.moe.wide.as_mut().expect("wide binding");
                wide.project(
                    crate::qwen4::wide::Projection::Attention,
                    &[&w.query, &w.key, &w.value],
                    &self.mixed.slice(..rows * 2048),
                    &mut self.qkv,
                    &mut self.moe.workspace,
                )?;
            } else {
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
                if split == 0 {
                    // Each warp owns 16 channels in one bank and up to eight rows.
                    launch!(
                        self,
                        qkv_prefill,
                        576,
                        rows.div_ceil(8),
                        32,
                        &w.query,
                        &w.key,
                        &w.value,
                        &self.q,
                        &i32::try_from(rows).unwrap(),
                        &mut self.qkv
                    );
                } else {
                    launch!(
                        self,
                        qkv_dense,
                        288, // 9,216 outputs × four lanes
                        rows,
                        128,
                        &w.query,
                        &w.key,
                        &w.value,
                        &self.q,
                        &mut self.qkv
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn attend<const N: usize>(
        &mut self,
        group: usize,
        histories: [(&mut Kv, usize); N],
        state: &mut CudaSlice<u16>,
        output: AttentionOutput,
    ) -> Result<()> {
        let rows = state.len() / 8192;
        let layer = group * 4 + 3;
        let split = i32::from(DenseBatch::for_rows(rows) == DenseBatch::Short);
        self.mix(layer, state, rows, split, false)?;
        if let Some(index) = &mut self.sparse {
            index.project::<N>(
                group,
                &self.mixed.slice(..rows * 2048),
                &mut self.moe.workspace,
                histories.iter().any(|(_, pos)| *pos + rows / N > LIMIT),
            )?;
        }
        self.project_attention(group, rows, split)?;
        let n = i32::try_from(rows / N).unwrap();
        // SAFETY: eighteen CTAs write 16 queries and two KV heads. The
        // checked suffix fits both fixed 512-byte-per-token arrays.
        unsafe {
            for (lane, (history, position)) in histories.into_iter().enumerate() {
                let start = i32::try_from(position).unwrap();
                // Only the single-lane decode tail has a stable position source
                // across groups. Paired lanes interleave on the same scratch.
                let rotary_start = if N == 1 && n == 1 && group != 0 {
                    -1
                } else {
                    start
                };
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
                    &self.banks[group].dense.q_norm,
                    &self.banks[group].dense.k_norm,
                    &rotary_start,
                    &mut self.decode_position,
                    &mut self.qk.slice_mut(lane * 2048..),
                    &mut history.keys,
                    &mut history.values
                );
                if let Some(index) = &mut self.sparse {
                    index.append(group, history.index.as_mut().unwrap(), start, n, lane)?;
                }
                // Rotary and index append are the last writes to history.
                if output == AttentionOutput::HistoryOnly {
                    continue;
                }
                if n == 1 {
                    self.decode_attention(group, history, start, lane)?;
                } else {
                    self.prefill_attention(group, history, start, n)?;
                }
            }
        }
        match output {
            AttentionOutput::Branches => self.finish::<N>(layer, state, rows, split),
            AttentionOutput::HistoryOnly => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
