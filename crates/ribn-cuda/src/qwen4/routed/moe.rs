//! Mixture of experts from mixed rows through injection into four residual branches.
use super::{HIDDEN, INNER, PackedWeights, RoutedExperts, RoutedPhase, TOP, config, error};
use crate::qwen4::{gemm, wide::Wide};
use cudarc::driver::CudaViewMut;
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, DeviceSlice, PushKernelArg};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;
use std::sync::Arc;
#[cfg(test)]
mod tests;

const MATRIX: usize = 257 * HIDDEN;
const EXTRA_ROW: usize = 256 * 4 + TOP * 5 + 2 + HIDDEN * 2;

struct Layer<'a> {
    gate: CudaView<'a, u8>,
    up: CudaView<'a, u8>,
    down: CudaView<'a, u8>,
}

/// Packed prefill chunks up to capacity (2–256), or independent decode rows.
/// All operations use the packed model's stream and reuse the routed scratch.
pub struct Moe<'a> {
    pub(in crate::qwen4) wide: Option<Wide>,
    routed: RoutedExperts<'a>,
    layers: Vec<Layer<'a>>,
    matrices: CudaSlice<u16>,
    prefill: gemm::Gemm<f32>,
    pub(in crate::qwen4) workspace: CudaSlice<u8>,
    dot: CudaFunction,
    select: CudaFunction,
    gate: CudaFunction,
    down: CudaFunction,
    joint_gate: CudaFunction,
    joint_down: CudaFunction,
    inject: CudaFunction,
    scores: CudaSlice<f32>,
    ids: CudaSlice<u8>,
    weights: CudaSlice<f32>,
    logits: CudaSlice<u16>,
    shared: CudaSlice<u16>,
}

impl<'a> Moe<'a> {
    /// Additional device payload beyond packed weights. Includes BF16 router
    /// copies, Lt workspace and routed storage; excludes caller inputs/state.
    pub fn device_bytes(rows: usize) -> Result<usize> {
        if !(2..=256).contains(&rows) {
            return Err(RibnError::InvalidArgument(
                "expected 2..=256 packed MoE rows".into(),
            ));
        }
        Ok(RoutedExperts::workspace_bytes(rows)?
            + rows * EXTRA_ROW
            + 40 * MATRIX * 2
            + gemm::WORKSPACE
            + if rows >= 64 { Wide::bytes(rows) } else { 0 })
    }

    pub fn new(weights: &'a PackedWeights, rows: usize, allowance: usize) -> Result<Self> {
        let bytes = Self::device_bytes(rows)?;
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "Qwen4 MoE needs {bytes} bytes"
            )));
        }
        let routed = RoutedExperts::new(weights, rows, RoutedExperts::workspace_bytes(rows)?)?;
        let stream = weights.data.stream();
        let function = |name| routed.module.load_function(name).map_err(error);
        let pack = function("q4_router_pack")?;
        let mut layers = Vec::with_capacity(40);
        let mut matrices = stream.alloc_zeros(40 * MATRIX).map_err(error)?;
        for layer in 0..40 {
            let tensor = |part, bytes: usize| {
                let view = weights.tensor(&format!("blk.{layer}.ffn_{part}.weight"))?;
                if view.len() != bytes {
                    return Err(RibnError::TensorFormat(format!(
                        "wrong layer {layer} {part} size"
                    )));
                }
                Ok(view)
            };
            for (name, offset, n) in [
                ("gate_inp", 0, 256 * HIDDEN),
                ("gate_inp_shexp", 256 * HIDDEN, HIDDEN),
            ] {
                let start = layer * MATRIX + offset;
                let input = tensor(name, n * 4)?;
                let mut dst = matrices.slice_mut(start..start + n);
                // SAFETY: aligned F32 tensors from the pinned directory, n
                // divisible by 256; destination has exactly n BF16 elements.
                unsafe {
                    stream
                        .launch_builder(&pack)
                        .arg(&input)
                        .arg(&mut dst)
                        .launch(config(n / 256, 1, 256))
                        .map_err(error)?;
                }
            }
            let size = INNER * HIDDEN / 32 * 34;
            layers.push(Layer {
                gate: tensor("gate_shexp", size)?,
                up: tensor("up_shexp", size)?,
                down: tensor("down_shexp", size)?,
            });
        }
        stream.synchronize().map_err(error)?;
        Ok(Self {
            wide: (rows >= 64)
                .then(|| Wide::new(stream, &routed.module, rows))
                .transpose()?,
            layers,
            matrices,
            prefill: gemm::Gemm::new(stream, rows, 256)?,
            workspace: stream.alloc_zeros(gemm::WORKSPACE).map_err(error)?,
            dot: function("q4_router_dot")?,
            select: function("q4_select")?,
            gate: function("q4_shared_gate")?,
            down: function("q4_shared_down")?,
            joint_gate: function("q4_joint_gate")?,
            joint_down: function("q4_joint_down")?,
            inject: function("q4_moe_inject")?,
            routed,
            scores: stream.alloc_zeros(rows * 256).map_err(error)?,
            ids: stream.alloc_zeros(rows * TOP).map_err(error)?,
            weights: stream.alloc_zeros(rows * TOP).map_err(error)?,
            logits: stream.alloc_zeros(rows).map_err(error)?,
            shared: stream.alloc_zeros(rows * HIDDEN).map_err(error)?,
        })
    }

    pub(in crate::qwen4) fn module(&self) -> &Arc<cudarc::driver::CudaModule> {
        &self.routed.module
    }

    /// Enqueue one layer on unpublished residual state. The owner must check
    /// completion before publication and discard the candidate on any error.
    pub fn enqueue(
        &mut self,
        layer: usize,
        phase: RoutedPhase,
        input: &CudaView<'_, u16>,
        inject: &CudaView<'_, f32>,
        state: &mut CudaViewMut<'_, u16>,
    ) -> Result<()> {
        let rows = input.len() / HIDDEN;
        let stream = self.matrices.stream();
        if layer >= self.layers.len()
            || rows == 0
            || rows > self.logits.len()
            || (phase == RoutedPhase::Prefill && rows < 2)
            || input.len() != rows * HIDDEN
            || inject.len() != rows * 4
            || state.len() != rows * HIDDEN * 4
            || [input.stream(), inject.stream(), state.stream()]
                .iter()
                .any(|s| !Arc::ptr_eq(s, stream))
        {
            return Err(RibnError::InvalidArgument(
                "invalid Qwen4 MoE layer, rows or stream".into(),
            ));
        }
        let joint = rows == 1 && phase == RoutedPhase::Decode;
        let matrix = self.matrices.slice(layer * MATRIX..(layer + 1) * MATRIX);
        let prefill = i32::from(phase == RoutedPhase::Prefill);
        if prefill != 0 {
            self.prefill
                .project(&matrix, input, &mut self.scores, &mut self.workspace)?;
        }
        // SAFETY: validated input rows and 257 matrix rows. Launch one warp
        // per score (only the shared logit for prefill), then one per token.
        // Joint decode appends 128 warps writing disjoint Q8 groups into
        // one row of routed scratch. No expert selection result is needed.
        unsafe {
            stream
                .launch_builder(&self.dot)
                .arg(&matrix)
                .arg(input)
                .arg(&mut self.scores)
                .arg(&mut self.logits)
                .launch(config(if prefill != 0 { 1 } else { 257 }, rows, 32))
                .map_err(error)?;
            stream
                .launch_builder(&self.select)
                .arg(&self.scores)
                .arg(&prefill)
                .arg(&mut self.ids)
                .arg(&mut self.weights)
                .arg(input)
                .arg(&mut self.routed.q)
                .arg(&i32::from(joint))
                .launch(config(
                    if joint { 1 + 2 * HIDDEN / 32 } else { rows },
                    1,
                    32,
                ))
                .map_err(error)?;
        }
        if joint {
            self.decode_one(layer)?;
        } else {
            self.routed.project(
                layer,
                phase,
                input,
                &self.ids.slice(..rows * TOP),
                &self.weights.slice(..rows * TOP),
            )?;
            self.project_shared(layer, phase, input)?;
        }
        let stream = self.matrices.stream();
        let r = &self.routed;
        // SAFETY: both schedules produced rows × HIDDEN elements per expert path.
        unsafe {
            stream
                .launch_builder(&self.inject)
                .arg(&r.output)
                .arg(&self.shared)
                .arg(&self.logits)
                .arg(inject)
                .arg(state)
                .launch(config(HIDDEN / 128, rows, 128))
                .map_err(error)?;
        }
        Ok(())
    }

    fn decode_one(&mut self, layer: usize) -> Result<()> {
        let stream = self.matrices.stream();
        let r = &mut self.routed;
        let bank = &self.layers[layer];
        let ex = &r.banks[layer];
        // SAFETY: enqueue checked layer, stream and input. One routed scratch
        // row holds 128 Q8 groups: 64 per encoding. Gate writes 512 shared
        // activations into the 2048-element shared output. After gate, only
        // shared down needs Q8; routed down reads BF16 directly. The ninth
        // plane never indexes the eight routed IDs, activations or slots.
        unsafe {
            stream
                .launch_builder(&self.joint_gate)
                .arg(&ex.gate)
                .arg(&ex.up)
                .arg(&self.ids)
                .arg(&r.q)
                .arg(&mut r.act)
                .arg(&bank.gate)
                .arg(&bank.up)
                .arg(&mut self.shared)
                .launch(config(INNER, TOP + 1, 32))
                .map_err(error)?;
            stream
                .launch_builder(&r.quantize)
                .arg(&self.shared)
                .arg(&mut r.q)
                .arg(&0i32)
                .launch(config(16, 1, 32))
                .map_err(error)?;
            stream
                .launch_builder(&self.joint_down)
                .arg(&ex.down)
                .arg(&self.ids)
                .arg(&r.act)
                .arg(&mut r.slots)
                .arg(&bank.down)
                .arg(&r.q)
                .arg(&mut self.shared)
                .launch(config(HIDDEN / 8, TOP + 1, 128))
                .map_err(error)?;
            stream
                .launch_builder(&r.reduce)
                .arg(&r.slots)
                .arg(&self.weights)
                .arg(&1i32)
                .arg(&mut r.output)
                .launch(config(HIDDEN / 128, 1, 128))
                .map_err(error)?;
        }

        Ok(())
    }

    fn project_shared(
        &mut self,
        layer: usize,
        phase: RoutedPhase,
        input: &CudaView<'_, u16>,
    ) -> Result<()> {
        let stream = self.matrices.stream();
        let rows = input.len() / HIDDEN;
        let split = i32::from(
            phase == RoutedPhase::Decode || matches!(DenseBatch::for_rows(rows), DenseBatch::Short),
        );
        let gate_lanes = if split != 0 { 32 } else { 16 };
        let bank = &self.layers[layer];
        let r = &mut self.routed;
        if rows >= 64 && phase == RoutedPhase::Prefill {
            let wide = self.wide.as_mut().expect("wide binding");
            wide.project(
                crate::qwen4::wide::Projection::GateUp,
                &[&bank.gate],
                input,
                &mut r.act,
                &mut self.workspace,
            )?;
            wide.project(
                crate::qwen4::wide::Projection::GateUp,
                &[&bank.up],
                input,
                &mut self.shared,
                &mut self.workspace,
            )?;
            // SAFETY: both projections contain rows of 512 BF16 values.
            unsafe {
                stream
                    .launch_builder(&wide.gate)
                    .arg(&mut r.act)
                    .arg(&self.shared)
                    .launch(config(rows * INNER / 256, 1, 256))
                    .map_err(error)?;
            }
            wide.project(
                crate::qwen4::wide::Projection::Down,
                &[&bank.down],
                &r.act.slice(..rows * INNER),
                &mut self.shared,
                &mut self.workspace,
            )?;
        } else {
            // SAFETY: enqueue checked all row spans. The routed reduction has
            // consumed q and act on this stream. Shared Q8 uses direct division
            // even on decode, so requantize instead of reusing the routed input.
            unsafe {
                stream
                    .launch_builder(&r.quantize)
                    .arg(input)
                    .arg(&mut r.q)
                    .arg(&0i32)
                    .launch(config(rows * 64, 1, 32))
                    .map_err(error)?;
                stream
                    .launch_builder(&self.gate)
                    .arg(&bank.gate)
                    .arg(&bank.up)
                    .arg(&r.q)
                    .arg(&split)
                    .arg(&mut r.act)
                    .launch(config(INNER * gate_lanes / 128, rows, 128))
                    .map_err(error)?;
                stream
                    .launch_builder(&r.quantize)
                    .arg(&r.act)
                    .arg(&mut r.q)
                    .arg(&0i32)
                    .launch(config(rows * 16, 1, 32))
                    .map_err(error)?;
                stream
                    .launch_builder(&self.down)
                    .arg(&bank.down)
                    .arg(&r.q)
                    .arg(&mut self.shared)
                    .launch(config(HIDDEN * 16 / 128, rows, 128))
                    .map_err(error)?;
            }
        }
        Ok(())
    }
}
