//! Packed base decoder. The first group also owns embedding lookup and PLE;
//! the remaining nine need only their private GDN and KV histories.
use super::{
    Blocks, GROUPS, GdnCarry, GdnPrefix, GroupState, HybridGroup, PackedWeights, attention::Kv,
    error,
};
use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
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

    pub fn reset(&self, allowance: usize) -> Result<DecoderState> {
        if allowance < DecoderState::DEVICE_BYTES {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 decoder history allowance".into(),
            ));
        }
        let first = self.first.reset(GroupState::DEVICE_BYTES)?;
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
        mut prior: DecoderState,
        tokens: &[u32],
        branches: &mut CudaSlice<u16>,
        logits: &mut CudaSlice<f32>,
    ) -> Result<DecoderState> {
        if logits.len() != VOCAB || !Arc::ptr_eq(logits.stream(), &self.first.blocks().stream) {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 logits shape or stream".into(),
            ));
        }
        let start = prior.position();
        // This validates the entire suffix, branch storage and state stream
        // before any layer writes. No per-layer position can drift.
        prior.first = self.first.enqueue(prior.first, tokens, branches)?;
        let blocks = self.first.blocks_mut();
        for (i, history) in prior.rest.iter_mut().enumerate() {
            let group = i + 1;
            for (j, carry) in history.gdn.iter_mut().enumerate() {
                blocks.enqueue(4 * group + j, carry, branches)?;
            }
            blocks.attend(group, &mut history.kv, start, branches)?;
        }
        blocks.head(&self.head, &branches.slice(branches.len() - 8192..), logits)?;
        Ok(prior)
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
        // Launch only 256 down threads, so no injection entries are accessed.
        // The vocabulary uses four lanes per score with no partial CTA.
        unsafe {
            launch!(
                self,
                norm,
                4,
                1,
                256,
                last,
                &w.norm,
                &1i32,
                &mut self.normalized
            );
            launch!(
                self,
                quantize,
                256,
                1,
                32,
                &self.normalized,
                &mut self.q,
                &0i32
            );
            launch!(
                self,
                down,
                2,
                1,
                128,
                &w.down,
                &self.q,
                &1i32,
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
            launch!(self, vocab, VOCAB / 32, 1, 128, &w.vocab, &self.q, logits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
