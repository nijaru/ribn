//! Fixed UD-IQ4_XS routed branch. Router and shared expert are separate.
use super::PackedWeights;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaView, DeviceSlice, DriverError, LaunchConfig, PushKernelArg,
};
use ribn_core::{Result, RibnError};
use std::sync::Arc;

mod moe;
pub use moe::Moe;

const HIDDEN: usize = 2048;
const INNER: usize = 512;
const TOP: usize = 8;
// Q8 input scratch is reused for all eight prefill activations after gate/up.
const Q_BYTES: usize = TOP * INNER / 32 * 36;
const ROW_BYTES: usize = Q_BYTES + 2 * (TOP * (INNER + HIDDEN) + HIDDEN);

fn error(err: DriverError) -> RibnError {
    RibnError::Execution(format!("Qwen4 routed experts: {err}"))
}

struct Banks<'a> {
    gate: CudaView<'a, u8>,
    up: CudaView<'a, u8>,
    down: CudaView<'a, u8>,
}

/// Reduction and quantization follow the logical operation, not batch size.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RoutedPhase {
    Prefill,
    Decode,
}

/// One stream-ordered workspace, reused across layers. Outputs borrow it
/// until the next call. Inputs and router slots remain on the weight stream.
pub struct RoutedExperts<'a> {
    module: Arc<cudarc::driver::CudaModule>,
    weights: &'a PackedWeights,
    banks: Vec<Banks<'a>>,
    quantize: CudaFunction,
    prefill: [CudaFunction; 2],
    decode: [CudaFunction; 2],
    reduce: CudaFunction,
    q: CudaSlice<u8>,
    act: CudaSlice<u16>,
    slots: CudaSlice<u16>,
    output: CudaSlice<u16>,
}

impl<'a> RoutedExperts<'a> {
    /// Workspace payload including output, excluding caller inputs and module overhead.
    pub fn workspace_bytes(rows: usize) -> Result<usize> {
        if !(1..=64).contains(&rows) {
            return Err(RibnError::InvalidArgument(
                "expected 1..=64 routed rows".into(),
            ));
        }
        Ok(rows * ROW_BYTES)
    }

    pub fn new(weights: &'a PackedWeights, capacity: usize, allowance: usize) -> Result<Self> {
        let bytes = Self::workspace_bytes(capacity)?;
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "routed workspace needs {bytes} bytes"
            )));
        }
        let mut banks = Vec::with_capacity(40);
        for layer in 0..40 {
            let bank = |part, stride| {
                let view = weights.tensor(&format!("blk.{layer}.ffn_{part}_exps.weight"))?;
                if view.len() != 256 * stride {
                    return Err(RibnError::TensorFormat(format!(
                        "wrong layer {layer} {part} bank"
                    )));
                }
                Ok(view)
            };
            banks.push(Banks {
                gate: bank("gate", INNER * 1088)?,
                up: bank("up", INNER * 1088)?,
                down: bank("down", HIDDEN * 288)?,
            });
        }
        let stream = weights.data.stream();
        let module = stream
            .context()
            .load_module(cudarc::nvrtc::Ptx::from_binary(std::fs::read(env!(
                "RIBN_CUDA_CUBIN"
            ))?))
            .map_err(error)?;
        let function = |name| module.load_function(name).map_err(error);
        Ok(Self {
            weights,
            banks,
            quantize: function("q4_quantize")?,
            prefill: [function("q4_prefill_gate")?, function("q4_prefill_down")?],
            decode: [function("q4_decode_gate")?, function("q4_decode_down")?],
            reduce: function("q4_reduce")?,
            module,
            q: stream.alloc_zeros(capacity * Q_BYTES).map_err(error)?,
            act: stream.alloc_zeros(capacity * TOP * INNER).map_err(error)?,
            slots: stream.alloc_zeros(capacity * TOP * HIDDEN).map_err(error)?,
            output: stream.alloc_zeros(capacity * HIDDEN).map_err(error)?,
        })
    }

    /// Enqueue BF16 rows and eight (ID, FP32 weight) pairs per row in rank
    /// order. All rows must belong to the same phase.
    /// The caller must observe stream completion before publishing results.
    pub fn project(
        &mut self,
        layer: usize,
        phase: RoutedPhase,
        input: &CudaView<'_, u16>,
        ids: &CudaView<'_, u8>,
        weights: &CudaView<'_, f32>,
    ) -> Result<CudaView<'_, u16>> {
        let stream = self.weights.data.stream();
        let rows = input.len() / HIDDEN;
        if rows == 0
            || input.len() != rows * HIDDEN
            || input.len() > self.output.len()
            || ids.len() != rows * TOP
            || weights.len() != ids.len()
            || [input.stream(), ids.stream(), weights.stream()]
                .iter()
                .any(|s| !Arc::ptr_eq(s, stream))
        {
            return Err(RibnError::InvalidArgument(
                "invalid routed rows, slots or stream".into(),
            ));
        }
        let bank = self
            .banks
            .get(layer)
            .ok_or_else(|| RibnError::InvalidArgument("invalid routed layer".into()))?;
        let decode = i32::from(phase == RoutedPhase::Decode);
        let (kernels, gate, down) = if phase == RoutedPhase::Decode {
            (
                &self.decode,
                config(INNER, ids.len(), 32),
                config(HIDDEN, ids.len(), 16),
            )
        } else {
            (
                &self.prefill,
                config(INNER / 128, ids.len(), 128),
                config(HIDDEN / 128, ids.len(), 128),
            )
        };
        // SAFETY: exact dimensions above bound every grid and output. A byte
        // ID indexes one of 256 validated matrices. Q8 has 36 bytes per 32
        // values and an aligned allocation base. All buffers share one stream;
        // the second quantization overwrites q only after gate/up consumes it.
        unsafe {
            stream
                .launch_builder(&self.quantize)
                .arg(input)
                .arg(&mut self.q)
                .arg(&decode)
                .launch(config(input.len() / 32, 1, 32))
                .map_err(error)?;
            stream
                .launch_builder(&kernels[0])
                .arg(&bank.gate)
                .arg(&bank.up)
                .arg(ids)
                .arg(&self.q)
                .arg(&mut self.act)
                .launch(gate)
                .map_err(error)?;
            if phase == RoutedPhase::Prefill {
                stream
                    .launch_builder(&self.quantize)
                    .arg(&self.act)
                    .arg(&mut self.q)
                    .arg(&decode)
                    .launch(config(ids.len() * INNER / 32, 1, 32))
                    .map_err(error)?;
                stream
                    .launch_builder(&kernels[1])
                    .arg(&bank.down)
                    .arg(ids)
                    .arg(&self.q)
                    .arg(&mut self.slots)
                    .launch(down)
                    .map_err(error)?;
            } else {
                stream
                    .launch_builder(&kernels[1])
                    .arg(&bank.down)
                    .arg(ids)
                    .arg(&self.act)
                    .arg(&mut self.slots)
                    .launch(down)
                    .map_err(error)?;
            }
            stream
                .launch_builder(&self.reduce)
                .arg(&self.slots)
                .arg(weights)
                .arg(&decode)
                .arg(&mut self.output)
                .launch(config(HIDDEN / 128, rows, 128))
                .map_err(error)?;
        }
        Ok(self.output.slice(..input.len()))
    }
}

fn config(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests;
