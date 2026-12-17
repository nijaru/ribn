//! Row-scaled INT8 weights shared by PLE and the sparse indexer.
use super::{Blocks, DenseBatch, error, grid};
use crate::qwen4::gemm::Gemm;
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, PushKernelArg};
use ribn_core::{Result, RibnError};

const WIDTH: usize = 2048;

pub(super) struct Projection {
    codes: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    dense: Option<(CudaSlice<u16>, Gemm<u16>)>,
    pub(super) output: CudaSlice<u16>,
}

impl Projection {
    pub(super) fn bytes(cols: usize, rows: usize) -> usize {
        // One INT8 matrix, optional BF16 expansion, FP32 scales and BF16 output.
        let copies = if DenseBatch::for_rows(rows) == DenseBatch::Unsplit {
            3
        } else {
            1
        };
        cols * (WIDTH * copies + 4 + rows * 2)
    }

    pub(super) fn new(blocks: &Blocks<'_>, source: &CudaView<'_, u8>, cols: usize) -> Result<Self> {
        Self::for_rows(blocks, source, cols, blocks.rows)
    }

    pub(super) fn for_rows(
        blocks: &Blocks<'_>,
        source: &CudaView<'_, u8>,
        cols: usize,
        rows: usize,
    ) -> Result<Self> {
        if rows == 0 || rows > blocks.rows || source.len() != cols * WIDTH * 2 {
            return Err(RibnError::TensorFormat(
                "wrong Qwen4 INT8 projection shape".into(),
            ));
        }
        let stream = &blocks.stream;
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
            .load_function("q4_int8_pack")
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

    pub(super) fn project(
        &mut self,
        input: &CudaView<'_, u16>,
        short: &CudaFunction,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let rows = input.len() / WIDTH;
        if rows == 0
            || !input.len().is_multiple_of(WIDTH)
            || rows > self.output.len() / self.scales.len()
        {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 projection batch".into(),
            ));
        }
        if DenseBatch::for_rows(rows) == DenseBatch::Unsplit {
            let (matrix, gemm) = self
                .dense
                .as_mut()
                .ok_or_else(|| RibnError::InvalidArgument("unprepared Qwen4 projection".into()))?;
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
