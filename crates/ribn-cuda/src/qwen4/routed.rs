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
    route_plan: CudaFunction,
    down_singles: CudaFunction,
    down_tiles: CudaFunction,
    gate_singles: CudaFunction,
    gate_tiles: CudaFunction,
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
        if !(1..=256).contains(&rows) {
            return Err(RibnError::InvalidArgument(
                "expected 1..=256 routed rows".into(),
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
            .load_module(crate::kernels()?)
            .map_err(error)?;
        let function = |name| module.load_function(name).map_err(error);
        Ok(Self {
            weights,
            banks,
            quantize: function("q4_quantize")?,
            prefill: [function("q4_prefill_gate")?, function("q4_prefill_down")?],
            route_plan: function("q4_route_plan")?,
            down_singles: function("q4_down_singles")?,
            down_tiles: function("q4_down_tiles")?,
            gate_singles: function("q4_gate_singles")?,
            gate_tiles: function("q4_gate_tiles")?,
            decode: [function("q4_decode_gate")?, function("q4_decode_down")?],
            reduce: function("q4_reduce")?,
            module,
            q: stream.alloc_zeros(capacity * Q_BYTES).map_err(error)?,
            act: stream.alloc_zeros(capacity * TOP * INNER).map_err(error)?,
            slots: stream.alloc_zeros(capacity * TOP * HIDDEN).map_err(error)?,
            output: stream.alloc_zeros(capacity * HIDDEN).map_err(error)?,
        })
    }

    // SAFETY: project validated 32 or 64–256 rows, eight slots per row and the stream. The
    // resulting plan stays live in output until grouped_down completes.
    unsafe fn grouped_gate(
        &mut self,
        layer: usize,
        ids: &CudaView<'_, u8>,
        gate: LaunchConfig,
    ) -> Result<()> {
        let stream = self.weights.data.stream();
        let bank = &self.banks[layer];
        // SAFETY: 64 rows use two 256-slot groups. Wider plans use one thread per expert.
        unsafe {
            // The output buffer is idle until the final rank reduction.
            // Its aligned base fits RoutePlan (checked in the CUDA module).
            stream
                .launch_builder(&self.route_plan)
                .arg(ids)
                .arg(&mut self.output)
                .arg(&i32::try_from(ids.len()).unwrap())
                .launch(config(1, 1, if ids.len() == 512 { 512 } else { 256 }))
                .map_err(error)?;
            // Each tile consumes at least three slots.
            for (kernel, grid) in [
                (&self.gate_singles, gate),
                (&self.gate_tiles, config(INNER / 32, ids.len() / 3, 64)),
            ] {
                stream
                    .launch_builder(kernel)
                    .arg(&bank.gate)
                    .arg(&bank.up)
                    .arg(ids)
                    .arg(&self.q)
                    .arg(&mut self.act)
                    .arg(&self.output)
                    .launch(grid)
                    .map_err(error)?;
            }
        }
        Ok(())
    }

    // SAFETY: consume the plan for these IDs after activation quantization.
    unsafe fn grouped_down(
        &mut self,
        layer: usize,
        ids: &CudaView<'_, u8>,
        down: LaunchConfig,
    ) -> Result<()> {
        let stream = self.weights.data.stream();
        let bank = &self.banks[layer];
        // SAFETY: same slot partition as grouped_gate, now writing HIDDEN channels.
        unsafe {
            for (kernel, grid) in [
                (&self.down_singles, down),
                (&self.down_tiles, config(HIDDEN / 32, ids.len() / 3, 64)),
            ] {
                stream
                    .launch_builder(kernel)
                    .arg(&bank.down)
                    .arg(ids)
                    .arg(&self.q)
                    .arg(&mut self.slots)
                    .arg(&self.output)
                    .launch(grid)
                    .map_err(error)?;
            }
        }
        Ok(())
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
        if layer >= self.banks.len() {
            return Err(RibnError::InvalidArgument("invalid routed layer".into()));
        }
        let grouped = phase == RoutedPhase::Prefill && matches!(rows, 32 | 64..=256);
        let decode = i32::from(phase == RoutedPhase::Decode);
        let (kernels, gate, down) = if phase == RoutedPhase::Decode {
            (
                &self.decode,
                config(INNER, ids.len(), 32),
                config(HIDDEN / 8, ids.len(), 128), // eight half-warps, one output each
            )
        } else {
            (
                &self.prefill,
                config(INNER * 8 / 128, ids.len(), 128), // eight lanes per gate/up output
                config(HIDDEN * 4 / 128, ids.len(), 128), // four lanes per down output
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
            if grouped {
                self.grouped_gate(layer, ids, gate)?;
            } else {
                stream
                    .launch_builder(&kernels[0])
                    .arg(&self.banks[layer].gate)
                    .arg(&self.banks[layer].up)
                    .arg(ids)
                    .arg(&self.q)
                    .arg(&mut self.act)
                    .launch(gate)
                    .map_err(error)?;
            }
            if phase == RoutedPhase::Prefill {
                stream
                    .launch_builder(&self.quantize)
                    .arg(&self.act)
                    .arg(&mut self.q)
                    .arg(&decode)
                    .launch(config(ids.len() * INNER / 32, 1, 32))
                    .map_err(error)?;
                if grouped {
                    self.grouped_down(layer, ids, down)?;
                } else {
                    stream
                        .launch_builder(&self.prefill[1])
                        .arg(&self.banks[layer].down)
                        .arg(ids)
                        .arg(&self.q)
                        .arg(&mut self.slots)
                        .launch(down)
                        .map_err(error)?;
                }
            } else {
                stream
                    .launch_builder(&self.decode[1])
                    .arg(&self.banks[layer].down)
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
