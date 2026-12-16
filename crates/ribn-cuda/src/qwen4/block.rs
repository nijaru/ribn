//! First packed decoder block. All temporaries are stream ordered and
//! reusable; convolution history and recurrent matrices belong to a sequence.
use super::{Moe, PackedWeights, RoutedPhase};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, DriverError, LaunchConfig, PushKernelArg,
};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;
use std::sync::Arc;

const HISTORY: usize = 3 * 8192;
const MATRIX: usize = 32 * 128 * 128;
const SCAN: usize = 32 * (2 * 32 * 32 + 2 * 32);
// Peak groups are the four normalized branches, quantized in blocks of 32.
const Q_BYTES: usize = 256 * 36;
const ROW_BYTES: usize = Q_BYTES
    + 2 * (8192 + 256 + 2048 + 12288 + 8192 + 4096 + 4096 + 2048)
    + 4 * (4 + 32 + 32 + 4096);

fn error(e: DriverError) -> RibnError {
    RibnError::Execution(format!("Qwen4 block zero: {e}"))
}

/// A single sequence's continuation. Never share these buffers across
/// sequences, including sequences using the same block workspace.
pub struct GdnCarry {
    history: CudaSlice<f32>,
    matrix: CudaSlice<f32>,
}

impl GdnCarry {
    pub const BYTES: usize = (HISTORY + MATRIX) * 4;
}

struct Mixer<'a> {
    norm: CudaView<'a, u8>,
    down: CudaView<'a, u8>,
    up: CudaView<'a, u8>,
}

fn tensor<'a>(w: &'a PackedWeights, name: &str, bytes: usize) -> Result<CudaView<'a, u8>> {
    let view = w.tensor(&format!("blk.0.{name}"))?;
    if view.len() != bytes {
        return Err(RibnError::TensorFormat(format!(
            "wrong block zero {name} size"
        )));
    }
    Ok(view)
}

impl<'a> Mixer<'a> {
    fn load(w: &'a PackedWeights, part: &str) -> Result<Self> {
        let get = |key, bytes| tensor(w, &format!("hc_{part}_{key}.weight"), bytes);
        Ok(Self {
            norm: get("norm", 8192 * 4)?,
            down: get("down_inject", 260 * 256 * 34)?,
            up: get("up", 8192 * 210)?,
        })
    }
}

struct Gdn<'a> {
    qkv: CudaView<'a, u8>,
    ba: CudaView<'a, u8>,
    filter: CudaView<'a, u8>,
    rate: CudaView<'a, u8>,
    bias: CudaView<'a, u8>,
    norm: CudaView<'a, u8>,
    output: CudaView<'a, u8>,
}

impl<'a> Gdn<'a> {
    fn load(w: &'a PackedWeights) -> Result<Self> {
        Ok(Self {
            qkv: tensor(w, "attn_qkv_gate.weight", 12288 * 8 * 176)?,
            ba: tensor(w, "ssm_beta_alpha.weight", 64 * 64 * 34)?,
            filter: tensor(w, "ssm_conv1d.weight", 8192 * 4 * 4)?,
            rate: tensor(w, "ssm_a", 32 * 4)?,
            bias: tensor(w, "ssm_dt.bias", 32 * 4)?,
            norm: tensor(w, "ssm_norm.weight", 128 * 4)?,
            output: tensor(w, "ssm_out.weight", 2048 * 128 * 34)?,
        })
    }
}

struct Kernels {
    quantize: CudaFunction,
    norm: CudaFunction,
    down: CudaFunction,
    mix: CudaFunction,
    input: CudaFunction,
    rates: CudaFunction,
    conv: CudaFunction,
    qk: CudaFunction,
    prepare: CudaFunction,
    apply: CudaFunction,
    step: CudaFunction,
    gate: CudaFunction,
    output: CudaFunction,
}

impl Kernels {
    fn load(moe: &Moe<'_>) -> Result<Self> {
        let get = |name| moe.module().load_function(name).map_err(error);
        Ok(Self {
            quantize: get("q4_quantize")?,
            norm: get("q4_hc_norm")?,
            down: get("q4_hc_down")?,
            mix: get("q4_hc_mix")?,
            input: get("q4_gdn_input")?,
            rates: get("q4_gdn_rates")?,
            conv: get("q4_conv")?,
            qk: get("q4_gdn_qk")?,
            prepare: get("q4_scan_prepare")?,
            apply: get("q4_scan_apply")?,
            step: get("q4_gdn_step")?,
            gate: get("q4_gdn_gate")?,
            output: get("q4_gdn_output")?,
        })
    }
}

/// One fixed packed prefill shape, plus single-token decode. The mixed
/// rows and injection coefficients never leave the device between stages.
pub struct BlockZero<'a> {
    stream: Arc<CudaStream>,
    rows: usize,
    attention: Mixer<'a>,
    ffn: Mixer<'a>,
    gdn: Gdn<'a>,
    moe: Moe<'a>,
    k: Kernels,
    q: CudaSlice<u8>,
    normalized: CudaSlice<u16>,
    lo: CudaSlice<u16>,
    mixed: CudaSlice<u16>,
    inject: CudaSlice<f32>,
    qkv: CudaSlice<u16>,
    g: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv: CudaSlice<u16>,
    qk: CudaSlice<f32>,
    scan: CudaSlice<f32>,
    core: CudaSlice<u16>,
    heads: CudaSlice<u16>,
    projection: CudaSlice<u16>,
}

// Keep each signature beside its grid. Callers supply the unsafe block
// and establish the argument types, row bounds and stream ordering.
macro_rules! launch {
    ($this:ident, $kernel:ident, $x:expr, $y:expr, $threads:expr, $($arg:expr),+ $(,)?) => {
        $this.stream.launch_builder(&$this.k.$kernel)$(.arg($arg))+
            .launch(LaunchConfig {
                grid_dim: ($x as u32, $y as u32, 1),
                block_dim: ($threads, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(error)?
    };
}

impl<'a> BlockZero<'a> {
    /// Additional payload including the prepared `MoE`, excluding the caller's
    /// branch rows, immutable packed weights and per-sequence carry.
    pub fn device_bytes(rows: usize) -> Result<usize> {
        Ok(Moe::device_bytes(rows)? + SCAN * 4 + rows * ROW_BYTES)
    }

    pub fn new(weights: &'a PackedWeights, rows: usize, allowance: usize) -> Result<Self> {
        let bytes = Self::device_bytes(rows)?;
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "Qwen4 block zero needs {bytes} bytes"
            )));
        }
        let stream = weights.data.stream();
        let moe = Moe::new(weights, rows, Moe::device_bytes(rows)?)?;
        Ok(Self {
            stream: stream.clone(),
            rows,
            attention: Mixer::load(weights, "attn")?,
            ffn: Mixer::load(weights, "ffn")?,
            gdn: Gdn::load(weights)?,
            k: Kernels::load(&moe)?,
            moe,
            q: stream.alloc_zeros(rows * Q_BYTES).map_err(error)?,
            normalized: stream.alloc_zeros(rows * 8192).map_err(error)?,
            lo: stream.alloc_zeros(rows * 256).map_err(error)?,
            mixed: stream.alloc_zeros(rows * 2048).map_err(error)?,
            inject: stream.alloc_zeros(rows * 4).map_err(error)?,
            qkv: stream.alloc_zeros(rows * 12288).map_err(error)?,
            g: stream.alloc_zeros(rows * 32).map_err(error)?,
            beta: stream.alloc_zeros(rows * 32).map_err(error)?,
            conv: stream.alloc_zeros(rows * 8192).map_err(error)?,
            qk: stream.alloc_zeros(rows * 4096).map_err(error)?,
            scan: stream.alloc_zeros(SCAN).map_err(error)?,
            core: stream.alloc_zeros(rows * 4096).map_err(error)?,
            heads: stream.alloc_zeros(rows * 4096).map_err(error)?,
            projection: stream.alloc_zeros(rows * 2048).map_err(error)?,
        })
    }

    /// Allocate an empty history, independently of any prior use of this block.
    pub fn reset(&self, allowance: usize) -> Result<GdnCarry> {
        if allowance < GdnCarry::BYTES {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 GDN state allowance".into(),
            ));
        }
        Ok(GdnCarry {
            history: self.stream.alloc_zeros(HISTORY).map_err(error)?,
            matrix: self.stream.alloc_zeros(MATRIX).map_err(error)?,
        })
    }

    /// Advance a single sequence. One row is decode, otherwise the prepared
    /// prefill length is required. The caller owns unpublished branches and
    /// must check stream completion before committing either output. On error
    /// discard the candidate; the consumed history cannot be retried.
    pub fn enqueue(&mut self, mut carry: GdnCarry, state: &mut CudaSlice<u16>) -> Result<GdnCarry> {
        if !Arc::ptr_eq(state.stream(), &self.stream)
            || !Arc::ptr_eq(carry.matrix.stream(), &self.stream)
            || (state.len() != 8192 && state.len() != self.rows * 8192)
        {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 branch shape or stream".into(),
            ));
        }
        let rows = state.len() / 8192;
        let split = i32::from(matches!(DenseBatch::for_rows(rows), DenseBatch::Short));
        self.mix(state, rows, split, false)?;
        self.recurrent(state, &mut carry, rows, split)?;
        self.mix(state, rows, split, true)?;
        let phase = if rows == 1 {
            RoutedPhase::Decode
        } else {
            RoutedPhase::Prefill
        };
        self.moe.enqueue(
            0,
            phase,
            &self.mixed.slice(..rows * 2048),
            &self.inject.slice(..rows * 4),
            &mut state.slice_mut(..),
        )?;
        Ok(carry)
    }

    fn mix(&mut self, state: &CudaSlice<u16>, rows: usize, split: i32, ffn: bool) -> Result<()> {
        let w = if ffn { &self.ffn } else { &self.attention };
        // SAFETY: four 2048-channel branches per row, validated packed banks.
        // Each quantization writes at most 256 groups per row. Only 260
        // threads write down results: 256 BF16 channels and four FP32 logits.
        unsafe {
            launch!(
                self,
                norm,
                rows * 4,
                1,
                256,
                state,
                &w.norm,
                &i32::from(ffn),
                &mut self.normalized
            );
            launch!(
                self,
                quantize,
                rows * 256,
                1,
                32,
                &self.normalized,
                &mut self.q,
                &0i32
            );
            launch!(
                self,
                down,
                3,
                rows,
                128,
                &w.down,
                &self.q,
                &split,
                &mut self.lo,
                &mut self.inject
            );
            launch!(
                self,
                quantize,
                rows * 8,
                1,
                32,
                &self.lo,
                &mut self.q,
                &0i32
            );
            launch!(
                self,
                mix,
                16,
                rows,
                128,
                &w.up,
                &self.q,
                &self.normalized,
                &mut self.mixed
            );
        }
        Ok(())
    }

    fn advance(&mut self, carry: &mut GdnCarry, rows: usize) -> Result<()> {
        // SAFETY: one warp per carry row for decode or 16 rows per warp for
        // prefill. A tile has at most 32 rows and never crosses the batch.
        unsafe {
            if rows == 1 {
                launch!(
                    self,
                    step,
                    4096,
                    1,
                    32,
                    &self.qk,
                    &self.conv,
                    &self.g,
                    &self.beta,
                    &mut carry.matrix,
                    &mut self.core
                );
            } else {
                for start in (0..rows).step_by(32) {
                    let n = i32::try_from((rows - start).min(32)).unwrap();
                    let offset = i32::try_from(start).unwrap();
                    launch!(
                        self,
                        prepare,
                        32,
                        1,
                        32,
                        &self.qk,
                        &self.g,
                        &self.beta,
                        &offset,
                        &n,
                        &mut self.scan
                    );
                    launch!(
                        self,
                        apply,
                        256,
                        1,
                        32,
                        &self.scan,
                        &self.qk,
                        &self.conv,
                        &self.beta,
                        &offset,
                        &n,
                        &mut carry.matrix,
                        &mut self.core
                    );
                }
            }
        }
        Ok(())
    }

    fn recurrent(
        &mut self,
        state: &mut CudaSlice<u16>,
        carry: &mut GdnCarry,
        rows: usize,
        split: i32,
    ) -> Result<()> {
        let w = &self.gdn;
        // SAFETY: validated bank sizes and rows, all operands on one stream.
        // Each channel owns three history entries. Carry rows are partitioned
        // by value channel; each 32-token tile completes before the next one.
        unsafe {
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
            launch!(self, input, 96, rows, 128, &w.qkv, &self.q, &mut self.qkv);
            launch!(
                self,
                rates,
                rows,
                1,
                32,
                &w.ba,
                &self.q,
                &w.bias,
                &w.rate,
                &split,
                &mut self.g,
                &mut self.beta
            );
            launch!(
                self,
                conv,
                64,
                1,
                128,
                &self.qkv,
                &w.filter,
                &i32::try_from(rows).unwrap(),
                &mut carry.history,
                &mut self.conv
            );
            launch!(self, qk, 32, rows, 32, &self.conv, &mut self.qk);
        }
        self.advance(carry, rows)?;
        // SAFETY: 32 heads per row and four branches, all sized at construction.
        unsafe {
            launch!(
                self,
                gate,
                32,
                rows,
                32,
                &self.core,
                &self.qkv,
                &self.gdn.norm,
                &mut self.heads
            );
            launch!(
                self,
                quantize,
                rows * 128,
                1,
                32,
                &self.heads,
                &mut self.q,
                &0i32
            );
            launch!(
                self,
                output,
                16,
                rows,
                128,
                &self.gdn.output,
                &self.q,
                &split,
                &self.inject,
                &mut self.projection,
                state
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
