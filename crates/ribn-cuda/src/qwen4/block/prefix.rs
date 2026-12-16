//! Packed decoder prefix through the last GDN layer before attention.
use super::{Blocks, DenseBatch, GdnCarry, PackedWeights, error, tensor};
use crate::qwen4::gemm::Gemm;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use ribn_core::{HostTable, Result, RibnError, dtype::f32_to_bf16};
use ribn_models::arch::qwen4::{PleHistory, shard::Shard};
use std::sync::Arc;

const WIDTH: usize = 2048;
const BRANCHES: usize = WIDTH * 4;
const HISTORY: usize = 9 * BRANCHES;

/// Private histories advance together. There is no reusable predecessor
/// after enqueue, even if a later layer fails.
pub struct PrefixState {
    gdn: [GdnCarry; 3],
    suffix: PleHistory,
    history: CudaSlice<f32>,
}

impl PrefixState {
    pub const DEVICE_BYTES: usize = GdnCarry::BYTES * 3 + HISTORY * 4;
}

struct Projection {
    codes: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    dense: Option<(CudaSlice<u16>, Gemm<u16>)>,
    output: CudaSlice<u16>,
}

fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Projection {
    fn new(blocks: &Blocks<'_>, source: &CudaView<'_, u8>, cols: usize) -> Result<Self> {
        let stream = &blocks.stream;
        let rows = blocks.rows;
        let mut codes = stream.alloc_zeros(cols * WIDTH).map_err(error)?;
        let mut scales = stream.alloc_zeros(cols).map_err(error)?;
        let mut dense = if DenseBatch::for_rows(rows) == DenseBatch::Unsplit {
            Some((
                stream.alloc_zeros(cols * WIDTH).map_err(error)?,
                Gemm::new(stream, rows, cols)?,
            ))
        } else {
            None
        };
        let pack = blocks
            .moe
            .module()
            .load_function("q4_ple_pack")
            .map_err(error)?;
        let mut args = stream.launch_builder(&pack);
        args.arg(source).arg(&mut codes).arg(&mut scales);
        if let Some((expanded, _)) = &mut dense {
            args.arg(expanded);
        } else {
            args.arg(&0u64);
        }
        // SAFETY: exact BF16 source and destination sizes checked at binding;
        // the last argument is an optional device pointer (null on short batches).
        unsafe {
            args.launch(grid(cols, 1, 32)).map_err(error)?;
        }
        Ok(Self {
            codes,
            scales,
            dense,
            output: stream.alloc_zeros(rows * cols).map_err(error)?,
        })
    }

    fn project(
        &mut self,
        input: &CudaView<'_, u16>,
        short: &CudaFunction,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let rows = input.len() / WIDTH;
        if DenseBatch::for_rows(rows) == DenseBatch::Unsplit {
            let (matrix, gemm) = self
                .dense
                .as_mut()
                .ok_or_else(|| RibnError::InvalidArgument("unprepared PLE projection".into()))?;
            return gemm.project(&matrix.slice(..), input, &mut self.output, workspace);
        }
        // SAFETY: private input contains rows of WIDTH elements, within the
        // prepared capacity. Each half-warp writes exactly one BF16 result.
        unsafe {
            self.codes
                .stream()
                .launch_builder(short)
                .arg(&self.codes)
                .arg(&self.scales)
                .arg(input)
                .arg(&mut self.output)
                .launch(grid(self.scales.len(), rows, 16))
                .map_err(error)?;
        }
        Ok(())
    }
}

struct Ple<'a> {
    key: Projection,
    value: Projection,
    norm_key: CudaView<'a, u8>,
    norm_query: CudaView<'a, u8>,
    norm_conv: CudaView<'a, u8>,
    filter: CudaView<'a, u8>,
    short: CudaFunction,
    gate: CudaFunction,
    update: CudaFunction,
    normalized_key: CudaSlice<u16>,
}

impl<'a> Ple<'a> {
    fn new(weights: &'a PackedWeights, blocks: &Blocks<'_>) -> Result<Self> {
        let get = |name, bytes| tensor(weights, 1, name, bytes);
        let kernel = |name| blocks.moe.module().load_function(name).map_err(error);
        let ple = Self {
            key: Projection::new(
                blocks,
                &get("ple_key.weight", BRANCHES * WIDTH * 2)?,
                BRANCHES,
            )?,
            value: Projection::new(blocks, &get("ple_value.weight", WIDTH * WIDTH * 2)?, WIDTH)?,
            norm_key: get("ple_norm_key.weight", BRANCHES * 4)?,
            norm_query: get("ple_norm_query.weight", BRANCHES * 4)?,
            norm_conv: get("ple_norm_conv.weight", BRANCHES * 4)?,
            filter: get("ple_conv1d.weight", BRANCHES * 4 * 2)?,
            short: kernel("q4_ple_project")?,
            gate: kernel("q4_ple_gate")?,
            update: kernel("q4_ple_update")?,
            normalized_key: blocks
                .stream
                .alloc_zeros(blocks.rows * BRANCHES)
                .map_err(error)?,
        };
        blocks.stream.synchronize().map_err(error)?;
        Ok(ple)
    }

    fn apply<const N: usize>(
        &mut self,
        blocks: &mut Blocks<'_>,
        input: &CudaView<'_, u16>,
        histories: [&mut CudaSlice<f32>; N],
        state: &mut CudaSlice<u16>,
    ) -> Result<()> {
        self.key
            .project(input, &self.short, &mut blocks.moe.workspace)?;
        self.value
            .project(input, &self.short, &mut blocks.moe.workspace)?;
        let rows = input.len() / WIDTH;
        let stream = &blocks.stream;
        let norm = |src: &CudaSlice<u16>,
                    weight: &CudaView<'_, u8>,
                    dst: &mut CudaSlice<u16>|
         -> Result<()> {
            // SAFETY: four 2048-channel branches per row, standalone RMS.
            unsafe {
                stream
                    .launch_builder(&blocks.k.norm)
                    .arg(src)
                    .arg(weight)
                    .arg(&0i32)
                    .arg(dst)
                    .launch(grid(rows * 4, 1, 256))
                    .map_err(error)?;
            }
            Ok(())
        };
        norm(&self.key.output, &self.norm_key, &mut self.normalized_key)?;
        norm(state, &self.norm_query, &mut blocks.normalized)?;
        // Key projection storage is dead after normalization; reuse it for gated values.
        let gated = &mut self.key.output;
        // SAFETY: each block reads two normalized branches and the corresponding
        // value row, then writes one non-aliasing branch of the same width.
        unsafe {
            stream
                .launch_builder(&self.gate)
                .arg(&self.normalized_key)
                .arg(&blocks.normalized)
                .arg(&self.value.output)
                .arg(&mut *gated)
                .launch(grid(rows * 4, 1, 256))
                .map_err(error)?;
        }
        norm(gated, &self.norm_conv, &mut blocks.normalized)?;
        // SAFETY: exactly 8192 channels, each with four filter coefficients
        // and nine exclusive history entries. Caller validated the row count.
        unsafe {
            let n = rows / N;
            for (lane, history) in histories.into_iter().enumerate() {
                let offset = lane * n * BRANCHES;
                stream
                    .launch_builder(&self.update)
                    .arg(&self.filter)
                    .arg(&gated.slice(offset..))
                    .arg(&blocks.normalized.slice(offset..))
                    .arg(&i32::try_from(n).unwrap())
                    .arg(history)
                    .arg(&mut state.slice_mut(offset..))
                    .launch(grid(64, 1, 128))
                    .map_err(error)?;
            }
        }
        Ok(())
    }
}

/// Bounded prefill chunks and one-token decode. The first shard and
/// PLE table stay host-side for bounded lookup; projection weights are resident.
pub struct GdnPrefix<'a> {
    pub(super) blocks: Blocks<'a>,
    ple: Ple<'a>,
    shard: Shard,
    table: HostTable,
    embed: CudaFunction,
    prefill: PinnedHostSlice<u16>,
    decode: PinnedHostSlice<u16>,
    input: CudaSlice<u16>,
}

fn staging(stream: &Arc<CudaStream>, rows: usize) -> Result<PinnedHostSlice<u16>> {
    // SAFETY: initialize the entire allocation before exposing typed slices.
    unsafe {
        let mut buf = stream
            .context()
            .alloc_pinned::<u16>(rows * 2 * WIDTH)
            .map_err(error)?;
        buf.as_mut_ptr()
            .map_err(error)?
            .write_bytes(0, rows * 2 * WIDTH);
        Ok(buf)
    }
}

impl<'a> GdnPrefix<'a> {
    /// Includes projection copies and device lookup staging. Caller supplies
    /// branch storage and a separate allowance for every sequence history.
    pub fn device_bytes(rows: usize) -> Result<usize> {
        let blocks = Blocks::device_bytes(rows)?;
        let cols = WIDTH + BRANCHES;
        let copies = if DenseBatch::for_rows(rows) == DenseBatch::Unsplit {
            3
        } else {
            1
        };
        Ok(blocks + cols * (WIDTH * copies + 4) + rows * (2 * WIDTH + cols + BRANCHES) * 2)
    }

    pub fn pinned_bytes(rows: usize) -> Result<usize> {
        Blocks::device_bytes(rows)?;
        Ok((rows + 1) * 2 * WIDTH * 2)
    }

    pub fn new(
        weights: &'a PackedWeights,
        shard: Shard,
        table: HostTable,
        rows: usize,
        device: usize,
        pinned: usize,
    ) -> Result<Self> {
        if device < Self::device_bytes(rows)? || pinned < Self::pinned_bytes(rows)? {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 prefix allowance".into(),
            ));
        }
        let blocks = Blocks::new(weights, rows, Blocks::device_bytes(rows)?)?;
        Ok(Self {
            ple: Ple::new(weights, &blocks)?,
            embed: blocks
                .moe
                .module()
                .load_function("q4_embed")
                .map_err(error)?,
            prefill: staging(&blocks.stream, rows)?,
            decode: staging(&blocks.stream, 1)?,
            input: blocks.stream.alloc_zeros(rows * 2 * WIDTH).map_err(error)?,
            blocks,
            shard,
            table,
        })
    }

    pub fn reset(&self, allowance: usize) -> Result<PrefixState> {
        if allowance < PrefixState::DEVICE_BYTES {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 prefix history allowance".into(),
            ));
        }
        let empty = || self.blocks.reset(GdnCarry::BYTES);
        Ok(PrefixState {
            gdn: [empty()?, empty()?, empty()?],
            suffix: PleHistory::default(),
            history: self.blocks.stream.alloc_zeros(HISTORY).map_err(error)?,
        })
    }

    /// Advance one sequence from token IDs. The returned histories and branch
    /// rows are candidates until stream completion. Discard both on failure.
    pub fn enqueue(
        &mut self,
        mut prior: PrefixState,
        tokens: &[u32],
        state: &mut CudaSlice<u16>,
    ) -> Result<PrefixState> {
        self.enqueue_rows([&mut prior], tokens, state)?;
        Ok(prior)
    }

    pub(super) fn enqueue_rows<const N: usize>(
        &mut self,
        mut histories: [&mut PrefixState; N],
        tokens: &[u32],
        state: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let rows = tokens.len();
        let stream = &self.blocks.stream;
        if !(1..=self.blocks.rows).contains(&rows)
            || state.len() != rows * BRANCHES
            || !Arc::ptr_eq(stream, state.stream())
            || (N != 1 && N != rows)
            || histories
                .iter()
                .any(|h| !Arc::ptr_eq(stream, h.history.stream()))
        {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 prefix shape or stream".into(),
            ));
        }
        let host = if rows == 1 {
            &mut self.decode
        } else {
            &mut self.prefill
        };
        // as_mut_slice waits on the previous copy event, not the full forward.
        let (embeddings, lookup) = host
            .as_mut_slice()
            .map_err(error)?
            .split_at_mut(rows * WIDTH);
        for (i, &token) in tokens.iter().enumerate() {
            embeddings[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&self.shard.embedding(token)?);
            let mut gathered = [[0.; 128]; 16];
            histories[if N == 1 { 0 } else { i }].suffix.gather(
                token,
                &self.table,
                &mut gathered,
            )?;
            for (dst, &x) in lookup[i * WIDTH..(i + 1) * WIDTH]
                .iter_mut()
                .zip(gathered.as_flattened())
            {
                *dst = f32_to_bf16(x);
            }
        }
        stream.memcpy_htod(&*host, &mut self.input).map_err(error)?;
        // SAFETY: one 2048-element embedding per row fans out to four
        // complete branches. The second half of the upload holds PLE rows.
        unsafe {
            stream
                .launch_builder(&self.embed)
                .arg(&self.input)
                .arg(&mut *state)
                .launch(grid(16, rows, 128))
                .map_err(error)?;
        }
        for layer in 0..3 {
            if layer == 1 {
                self.ple.apply(
                    &mut self.blocks,
                    &self.input.slice(rows * WIDTH..rows * 2 * WIDTH),
                    histories.each_mut().map(|h| &mut h.history),
                    state,
                )?;
            }
            self.blocks.enqueue(
                layer,
                histories.each_mut().map(|h| &mut h.gdn[layer]),
                state,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
