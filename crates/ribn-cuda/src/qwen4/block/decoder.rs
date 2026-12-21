//! Packed base decoder. The first group also owns embedding lookup and PLE;
//! the remaining nine need only their private GDN and KV histories.
use super::{
    Blocks, GROUPS, GdnCarry, GdnPrefix, GroupState, HybridGroup, PackedWeights,
    attention::{AttentionOutput, Kv},
    error,
    sparse::Sparse,
};
use cudarc::driver::{CudaGraph, CudaSlice, CudaView, LaunchConfig, PushKernelArg, sys};
use ribn_core::{HostTable, Result, RibnError};
use ribn_models::arch::qwen4::shard::Shard;
use std::sync::Arc;

const VOCAB: usize = 248_320;

struct Head<'a> {
    norm: CudaView<'a, u8>,
    down: CudaView<'a, u8>,
    up: CudaView<'a, u8>,
    vocab: CudaView<'a, u8>,
}

impl<'a> Head<'a> {
    fn load(weights: &'a PackedWeights) -> Result<Self> {
        let get = |name, bytes| {
            let tensor = weights.tensor(name)?;
            if tensor.len() != bytes {
                return Err(RibnError::TensorFormat(format!("wrong Qwen4 {name} size")));
            }
            Ok(tensor)
        };
        Ok(Self {
            norm: get("output_hc_norm.weight", 8192 * 4)?,
            down: get("output_hc_down.weight", 256 * 256 * 34)?,
            up: get("output_hc_up.weight", 8192 * 8 * 34)?,
            vocab: get("output.weight", VOCAB * 8 * 210)?,
        })
    }
}

mod snapshot;
pub(in crate::qwen4) use snapshot::Snapshot;

struct History {
    gdn: [GdnCarry; 3],
    kv: Kv,
}

/// All 40 layer histories advance or retire together, under one position.
pub struct DecoderState {
    first: GroupState,
    rest: Vec<History>,
}

impl DecoderState {
    pub const DEVICE_BYTES: usize =
        GroupState::DEVICE_BYTES + (GROUPS - 1) * (3 * GdnCarry::BYTES + Kv::BYTES);
    pub const INDEXED_CONTEXT: usize = super::sparse::LIMIT;
    pub const SPARSE_DEVICE_BYTES: usize =
        Self::DEVICE_BYTES + GROUPS * (Kv::SPARSE_BYTES - Kv::BYTES);
    #[must_use]
    pub fn position(&self) -> usize {
        self.first.position()
    }
}

/// Prefill up to the prepared capacity and single-token decode. No sampling or
/// vocabulary copies are implicit. The caller owns both output buffers.
pub struct Decoder<'a> {
    first: HybridGroup<'a>,
    head: Head<'a>,
}

impl<'a> Decoder<'a> {
    pub const VOCAB_SIZE: usize = VOCAB;

    pub(in crate::qwen4) fn greedy_kernel(&self) -> Result<cudarc::driver::CudaFunction> {
        self.first
            .blocks()
            .moe
            .module()
            .load_function("q4_greedy")
            .map_err(error)
    }

    /// Excludes packed weights, caller branches and logits, and per-sequence state.
    pub fn device_bytes(rows: usize) -> Result<usize> {
        GdnPrefix::device_bytes(rows)
    }
    pub fn pinned_bytes(rows: usize) -> Result<usize> {
        GdnPrefix::pinned_bytes(rows)
    }

    pub fn new(
        weights: &'a PackedWeights,
        shard: Shard,
        table: HostTable,
        rows: usize,
        device: usize,
        pinned: usize,
    ) -> Result<Self> {
        Ok(Self {
            head: Head::load(weights)?,
            first: HybridGroup::new(GdnPrefix::new(weights, shard, table, rows, device, pinned)?),
        })
    }

    /// Additional index projections are prepared once, not per sequence.
    pub fn sparse_device_bytes(rows: usize) -> Result<usize> {
        Ok(Self::device_bytes(rows)? + Sparse::bytes(rows))
    }

    /// Direct indexed prefill and decode through key 2,112. Not used by serving.
    pub fn new_sparse(
        weights: &'a PackedWeights,
        shard: Shard,
        table: HostTable,
        rows: usize,
        device: usize,
        pinned: usize,
    ) -> Result<Self> {
        if device < Self::sparse_device_bytes(rows)? {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 sparse workspace".into(),
            ));
        }
        let mut decoder = Self::new(weights, shard, table, rows, device, pinned)?;
        let blocks = decoder.first.blocks_mut();
        blocks.sparse = Some(Sparse::new(weights, blocks)?);
        Ok(decoder)
    }

    pub fn reset(&self, allowance: usize) -> Result<DecoderState> {
        let indexed = self.first.blocks().sparse.is_some();
        let required = if indexed {
            DecoderState::SPARSE_DEVICE_BYTES
        } else {
            DecoderState::DEVICE_BYTES
        };
        if allowance < required {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 decoder history allowance".into(),
            ));
        }
        let first = self.first.reset(if indexed {
            GroupState::SPARSE_BYTES
        } else {
            GroupState::DEVICE_BYTES
        })?;
        let blocks = self.first.blocks();
        let carry = || blocks.reset(GdnCarry::BYTES);
        let mut rest = Vec::with_capacity(GROUPS - 1);
        for _ in 1..GROUPS {
            rest.push(History {
                gdn: [carry()?, carry()?, carry()?],
                kv: Kv::new(blocks)?,
            });
        }
        Ok(DecoderState { first, rest })
    }

    /// Write all final branch rows and the last token's vocabulary scores.
    /// Returned state can feed ordered work, but publication requires successful
    /// stream completion. On failure discard state and outputs; never retry in place.
    pub fn enqueue(
        &mut self,
        prior: DecoderState,
        tokens: &[u32],
        branches: &mut CudaSlice<u16>,
        logits: &mut CudaSlice<f32>,
    ) -> Result<DecoderState> {
        let [next] = self.enqueue_rows([prior], tokens, branches, Some([logits]))?;
        Ok(next)
    }

    /// Advance a non-emitting prompt chunk. Scratch is not a final branch
    /// output: only the continuation is observable after stream completion.
    pub(in crate::qwen4) fn enqueue_prefix(
        &mut self,
        prior: DecoderState,
        tokens: &[u32],
        scratch: &mut CudaSlice<u16>,
    ) -> Result<DecoderState> {
        let [next] = self.enqueue_rows([prior], tokens, scratch, None)?;
        Ok(next)
    }

    /// Advance two independent single-token histories. Both candidates are
    /// consumed on failure. Outputs follow input order, not persistent slots.
    pub fn enqueue_pair(
        &mut self,
        prior: [DecoderState; 2],
        tokens: [u32; 2],
        branches: &mut CudaSlice<u16>,
        logits: [&mut CudaSlice<f32>; 2],
    ) -> Result<[DecoderState; 2]> {
        self.enqueue_rows(prior, &tokens, branches, Some(logits))
    }

    fn enqueue_rows<const N: usize>(
        &mut self,
        mut prior: [DecoderState; N],
        tokens: &[u32],
        branches: &mut CudaSlice<u16>,
        logits: Option<[&mut CudaSlice<f32>; N]>,
    ) -> Result<[DecoderState; N]> {
        if logits.iter().flatten().any(|out| {
            out.len() != VOCAB || !Arc::ptr_eq(out.stream(), &self.first.blocks().stream)
        }) {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 logits shape or stream".into(),
            ));
        }
        // This validates the entire suffix, branch storage and state stream
        // before any layer writes. No per-layer position can drift.
        self.first
            .enqueue_rows(prior.each_mut().map(|h| &mut h.first), tokens, branches)?;
        self.tail(&mut prior, tokens.len() / N, branches, logits)?;
        Ok(prior)
    }

    /// Replay groups 1–9 and the head. The eager first group updates PLE,
    /// advances the host position and publishes the device position.
    ///
    /// # Safety
    /// Only a solo dense step may call this. A cached graph must have
    /// been captured with this decoder, history, branch row and logits on
    /// its exclusive stream on the immediately preceding step. All allocations
    /// must outlive the launch.
    pub(in crate::qwen4) unsafe fn enqueue_replay(
        &mut self,
        mut prior: DecoderState,
        token: u32,
        branches: &mut CudaSlice<u16>,
        logits: &mut CudaSlice<f32>,
        replay: &mut Option<CudaGraph>,
    ) -> Result<DecoderState> {
        let stream = self.first.blocks().stream.clone();
        debug_assert!(self.first.blocks().sparse.is_none());
        debug_assert_eq!(logits.len(), VOCAB);
        debug_assert!(Arc::ptr_eq(logits.stream(), &stream));
        // Consecutive positions cross this boundary at most once. Retire
        // the short graph before recording the split-attention kernels.
        if prior.position() == super::SHORT_KEYS {
            *replay = None;
        }
        let cached = replay.take();
        self.first
            .enqueue_rows([&mut prior.first], &[token], branches)?;
        let graph = if let Some(graph) = cached {
            graph
        } else {
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(error)?;
            // Always end capture, including after a failed kernel enqueue.
            // No eager retry: the first group already mutated this history.
            let recorded = self.tail(
                std::array::from_mut(&mut prior),
                1,
                branches,
                Some([logits]),
            );
            let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
            recorded?;
            graph
                .map_err(error)?
                .ok_or_else(|| RibnError::Execution("empty Qwen4 decode graph".into()))?
        };
        graph.launch().map_err(error)?;
        *replay = Some(graph);
        Ok(prior)
    }

    fn tail<const N: usize>(
        &mut self,
        prior: &mut [DecoderState; N],
        per_sequence: usize,
        branches: &mut CudaSlice<u16>,
        logits: Option<[&mut CudaSlice<f32>; N]>,
    ) -> Result<()> {
        let blocks = self.first.blocks_mut();
        for group in 1..GROUPS {
            for j in 0..3 {
                let carries = prior.each_mut().map(|h| &mut h.rest[group - 1].gdn[j]);
                blocks.enqueue(4 * group + j, carries, branches)?;
            }
            let kv = prior.each_mut().map(|h| {
                let start = h.position() - per_sequence;
                (&mut h.rest[group - 1].kv, start)
            });
            let output = if group == GROUPS - 1 && logits.is_none() {
                AttentionOutput::HistoryOnly
            } else {
                AttentionOutput::Branches
            };
            blocks.attend(group, kv, branches, output)?;
        }
        for (lane, out) in logits.into_iter().flatten().enumerate() {
            let end = (lane + 1) * (branches.len() / N);
            blocks.head(&self.head, &branches.slice(end - 8192..end), out)?;
        }
        Ok(())
    }
}

impl Blocks<'_> {
    fn head(
        &mut self,
        w: &Head<'_>,
        last: &CudaView<'_, u16>,
        logits: &mut CudaSlice<f32>,
    ) -> Result<()> {
        // SAFETY: exactly one validated four-branch row on the weight stream.
        // Launch only 256 blocks so the head never accesses injection entries.
        // The vocabulary uses one warp per score with no partial CTA.
        unsafe {
            launch!(
                self,
                hc_prepare,
                4,
                1,
                256,
                last,
                &w.norm,
                &1i32,
                &mut self.normalized,
                &mut self.q
            );
            launch!(
                self,
                down_split,
                256,
                1,
                256,
                &w.down,
                &self.q,
                &mut self.lo,
                &mut self.inject
            );
            launch!(self, quantize, 8, 1, 32, &self.lo, &mut self.q, &0i32);
            launch!(
                self,
                head_mix,
                16,
                1,
                128,
                &w.up,
                &self.q,
                &self.normalized,
                &mut self.mixed
            );
            launch!(self, quantize, 64, 1, 32, &self.mixed, &mut self.q, &0i32);
            launch!(self, vocab, VOCAB / 4, 1, 128, &w.vocab, &self.q, logits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
