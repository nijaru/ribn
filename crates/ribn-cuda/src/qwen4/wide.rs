//! Exactly 64 prefill rows. Convert one packed matrix at a time; no FP8 cache.
use super::{gemm::Gemm, upload_error as error};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DeviceSlice, LaunchConfig,
    PushKernelArg,
};
use ribn_core::{Result, RibnError};
use std::sync::Arc;

const ROWS: usize = 64;
const MAX_N: usize = 12288;
const MAX_K: usize = 4096;
const WEIGHTS: usize = MAX_N * 2048;
#[derive(Clone, Copy)]
pub(super) enum Projection {
    Gdn,
    Rates,
    Attention,
    Output,
    GateUp,
    Down,
}

impl Projection {
    const ALL: [Self; 6] = [
        Self::Gdn,
        Self::Rates,
        Self::Attention,
        Self::Output,
        Self::GateUp,
        Self::Down,
    ];

    // Rows of each packed source bank and common input width.
    fn shape(self) -> (&'static [usize], usize) {
        match self {
            Self::Gdn => (&[12288], 2048),
            Self::Rates => (&[64], 2048),
            Self::Attention => (&[8192, 512, 512], 2048),
            Self::Output => (&[2048], 4096),
            Self::GateUp => (&[512], 2048),
            Self::Down => (&[2048], 512),
        }
    }
}

pub(super) struct Wide {
    gemms: Vec<Gemm<u16, u8>>,
    input: CudaFunction,
    weight: CudaFunction,
    gdn: CudaFunction,
    scale: CudaFunction,
    pub(super) rates: CudaFunction,
    pub(super) gate: CudaFunction,
    pub(super) inject: CudaFunction,
    codes: CudaSlice<u8>,
    cols: CudaSlice<f32>,
    acts: CudaSlice<u8>,
    rows: CudaSlice<f32>,
}

impl Wide {
    pub(super) const BYTES: usize = WEIGHTS + ROWS * MAX_K + (MAX_N + ROWS) * 4;

    pub(super) fn new(stream: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<Self> {
        let function = |name| module.load_function(name).map_err(error);
        Ok(Self {
            gemms: Projection::ALL
                .into_iter()
                .map(|projection| {
                    let (banks, k) = projection.shape();
                    Gemm::fp8(stream, banks.iter().sum(), k)
                })
                .collect::<Result<_>>()?,
            input: function("q4_fp8_input")?,
            weight: function("q4_fp8_weight")?,
            gdn: function("q4_fp8_gdn")?,
            scale: function("q4_fp8_scale")?,
            rates: function("q4_fp8_rates")?,
            gate: function("q4_fp8_gate")?,
            inject: function("q4_fp8_inject")?,
            codes: stream.alloc_zeros(WEIGHTS).map_err(error)?,
            cols: stream.alloc_zeros(MAX_N).map_err(error)?,
            acts: stream.alloc_zeros(ROWS * MAX_K).map_err(error)?,
            rows: stream.alloc_zeros(ROWS).map_err(error)?,
        })
    }

    // Keep Q,K,V together: the Lt reduction may change with the output width.
    pub(super) fn project(
        &mut self,
        projection: Projection,
        banks: &[&CudaView<'_, u8>],
        x: &CudaView<'_, u16>,
        out: &mut CudaSlice<u16>,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let stream = self.codes.stream().clone();
        let (sizes, k) = projection.shape();
        let n: usize = sizes.iter().sum();
        let tiled = matches!(projection, Projection::Gdn);
        let stride = if tiled { 1536 } else { k / 32 * 34 };
        if x.len() != ROWS * k
            || out.len() < n * ROWS
            || !Arc::ptr_eq(x.stream(), &stream)
            || !Arc::ptr_eq(out.stream(), &stream)
            || banks.len() != sizes.len()
            || banks.iter().zip(sizes).any(|(bank, &count)| {
                bank.len() != count * stride || !Arc::ptr_eq(bank.stream(), &stream)
            })
        {
            return Err(RibnError::InvalidArgument(
                "invalid 64-row dense projection".into(),
            ));
        }
        let ki = i32::try_from(k).unwrap();
        let grid = |rows| LaunchConfig {
            grid_dim: (rows, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the fixed shapes bound both work buffers. Each source has exactly
        // one complete encoded row per CTA. All uses follow stream order.
        unsafe {
            let mut start = 0;
            for &bank in banks {
                let count = bank.len() / stride;
                stream
                    .launch_builder(if tiled { &self.gdn } else { &self.weight })
                    .arg(bank)
                    .arg(&mut self.codes.slice_mut(start * k..))
                    .arg(&mut self.cols.slice_mut(start..))
                    .arg(&ki)
                    .launch(grid(u32::try_from(count).unwrap()))
                    .map_err(error)?;
                start += count;
            }
            stream
                .launch_builder(&self.input)
                .arg(x)
                .arg(&mut self.acts)
                .arg(&mut self.rows)
                .arg(&ki)
                .launch(grid(64))
                .map_err(error)?;
        }
        self.gemms[projection as usize].project(
            &self.codes.slice(..n * k),
            &self.acts.slice(..ROWS * k),
            out,
            workspace,
        )?;
        // SAFETY: n is divisible by four, so the grid covers exactly 64*n
        // elements. Round to BF16 before and again after row/column scaling.
        unsafe {
            stream
                .launch_builder(&self.scale)
                .arg(out)
                .arg(&self.cols)
                .arg(&self.rows)
                .arg(&i32::try_from(n).unwrap())
                .launch(grid(u32::try_from(n / 4).unwrap()))
                .map_err(error)?;
        }
        Ok(())
    }
}
