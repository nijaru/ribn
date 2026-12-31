//! One dense chunk boundary. This allocation never backs a live grant.
use super::{DecoderState, GROUPS, Kv, error};
use cudarc::driver::{CudaSlice, CudaStream};
use ribn_core::{
    Result, RibnError,
    runner::{CheckpointKey, CheckpointView},
};
use ribn_models::arch::qwen4::PleHistory;
use std::sync::Arc;

const FIXED: usize = DecoderState::DEVICE_BYTES - GROUPS * Kv::BYTES;
const ROW: usize = 512;

pub(in crate::qwen4) struct Snapshot {
    recurrent: CudaSlice<f32>,
    kv: CudaSlice<u8>,
    suffix: PleHistory,
    width: usize,
    key: Option<Arc<CheckpointKey>>,
}

impl Snapshot {
    pub(in crate::qwen4) fn bytes(width: usize) -> usize {
        FIXED + GROUPS * 2 * ROW * width
    }

    pub(in crate::qwen4) fn new(stream: &Arc<CudaStream>, width: usize) -> Result<Self> {
        Ok(Self {
            recurrent: stream.alloc_zeros(FIXED / 4).map_err(error)?,
            kv: stream
                .alloc_zeros(Self::bytes(width) - FIXED)
                .map_err(error)?,
            suffix: PleHistory::default(),
            width,
            key: None,
        })
    }

    pub(in crate::qwen4) fn view(&self) -> CheckpointView<'_> {
        CheckpointView {
            width: self.width,
            device_bytes: Self::bytes(self.width),
            ready: self.key.as_ref(),
        }
    }

    pub(in crate::qwen4) fn save(
        &mut self,
        state: &mut DecoderState,
        key: &Arc<CheckpointKey>,
    ) -> Result<()> {
        if state.position() != self.width || key.width() != self.width {
            return Err(RibnError::Execution("invalid checkpoint boundary".into()));
        }
        self.key = None;
        self.transfer(state, true)?;
        self.recurrent.stream().synchronize().map_err(error)?;
        self.suffix = state.first.prefix.suffix;
        self.key = Some(Arc::clone(key));
        Ok(())
    }

    pub(in crate::qwen4) fn restore(
        &mut self,
        state: &mut DecoderState,
        key: &Arc<CheckpointKey>,
    ) -> Result<()> {
        if state.position() != 0
            || !self
                .key
                .as_ref()
                .is_some_and(|saved| Arc::ptr_eq(saved, key))
        {
            return Err(RibnError::Execution("stale checkpoint".into()));
        }
        self.transfer(state, false)?;
        state.first.prefix.suffix = self.suffix;
        state.first.position = self.width;
        Ok(())
    }

    // Walk all histories in the same order in both directions. Restores
    // precede the suffix kernels on the same private stream.
    fn transfer(&mut self, state: &mut DecoderState, save: bool) -> Result<()> {
        let stream = self.recurrent.stream().clone();
        let prefix = &mut state.first.prefix;
        let layers =
            std::iter::once(&mut prefix.gdn).chain(state.rest.iter_mut().map(|h| &mut h.gdn));
        let arrays = std::iter::once(&mut prefix.history).chain(
            layers
                .flatten()
                .flat_map(|g| [&mut g.history, &mut g.matrix]),
        );
        let mut offset = 0;
        for data in arrays {
            let end = offset + data.len();
            if save {
                stream.memcpy_dtod(data, &mut self.recurrent.slice_mut(offset..end))
            } else {
                stream.memcpy_dtod(&self.recurrent.slice(offset..end), data)
            }
            .map_err(error)?;
            offset = end;
        }
        debug_assert_eq!(offset, self.recurrent.len());
        let layers =
            std::iter::once(&mut state.first.kv).chain(state.rest.iter_mut().map(|h| &mut h.kv));
        let n = self.width * ROW;
        for (i, data) in layers
            .flat_map(|kv| [&mut kv.keys, &mut kv.values])
            .enumerate()
        {
            let range = i * n..(i + 1) * n;
            if save {
                stream.memcpy_dtod(&data.slice(..n), &mut self.kv.slice_mut(range))
            } else {
                stream.memcpy_dtod(&self.kv.slice(range), &mut data.slice_mut(..n))
            }
            .map_err(error)?;
        }
        Ok(())
    }
}
