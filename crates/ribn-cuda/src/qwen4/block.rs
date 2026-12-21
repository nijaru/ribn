//! Packed hybrid decoder blocks. All temporaries are stream ordered and
//! reusable; convolution history and recurrent matrices belong to a sequence.
use super::{Moe, PackedWeights, RoutedPhase};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, DriverError, LaunchConfig, PushKernelArg,
};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::projections::DenseBatch;
use std::sync::Arc;

pub(super) const SHORT_KEYS: usize = 256;
const HISTORY: usize = 3 * 8192;
const MATRIX: usize = 32 * 128 * 128;
const SCAN_TILE: usize = 32 * (2 * 32 * 32 + 2 * 32);

const fn scan_elements(rows: usize) -> usize {
    rows.div_ceil(32) * SCAN_TILE
}

// Peak groups are the four normalized branches, quantized in blocks of 32.
const Q_BYTES: usize = 256 * 36;
const ROW_BYTES: usize = Q_BYTES
    + 2 * (8192 + 256 + 2048 + 12288 + 8192 + 4096 + 4096 + 2048)
    + 4 * (4 + 32 + 32 + 4096);

fn error(e: DriverError) -> RibnError {
    RibnError::Execution(format!("Qwen4 decoder block: {e}"))
}

/// A single sequence's continuation. Never share these buffers across
/// sequences, including sequences using the same block workspace.
struct GdnCarry {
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

fn tensor<'a>(
    w: &'a PackedWeights,
    layer: usize,
    name: &str,
    bytes: usize,
) -> Result<CudaView<'a, u8>> {
    let view = w.tensor(&format!("blk.{layer}.{name}"))?;
    if view.len() != bytes {
        return Err(RibnError::TensorFormat(format!(
            "wrong block {layer} {name} size"
        )));
    }
    Ok(view)
}

impl<'a> Mixer<'a> {
    fn load(w: &'a PackedWeights, layer: usize, part: &str) -> Result<Self> {
        let get = |key, bytes| tensor(w, layer, &format!("hc_{part}_{key}.weight"), bytes);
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
    fn load(w: &'a PackedWeights, layer: usize) -> Result<Self> {
        let tensor = |name, bytes| tensor(w, layer, name, bytes);
        Ok(Self {
            qkv: tensor("attn_qkv_gate.weight", PackedWeights::GDN_BYTES)?,
            ba: tensor("ssm_beta_alpha.weight", 64 * 64 * 34)?,
            filter: tensor("ssm_conv1d.weight", 8192 * 4 * 4)?,
            rate: tensor("ssm_a", 32 * 4)?,
            bias: tensor("ssm_dt.bias", 32 * 4)?,
            norm: tensor("ssm_norm.weight", 128 * 4)?,
            output: tensor("ssm_out.weight", 2048 * 128 * 34)?,
        })
    }
}

struct Kernels {
    quantize: CudaFunction,
    norm: CudaFunction,
    hc_prepare: CudaFunction,
    down: CudaFunction,
    down_split: CudaFunction,
    down_wide: CudaFunction,
    mix_one: CudaFunction,
    mix: CudaFunction,
    input: CudaFunction,
    input_single: CudaFunction,
    gdn_prepare: CudaFunction,
    rates: CudaFunction,
    conv: CudaFunction,
    qk: CudaFunction,
    prepare: CudaFunction,
    apply: CudaFunction,
    step: CudaFunction,
    gate: CudaFunction,
    output: CudaFunction,
    output_prefill: CudaFunction,
    qkv_prefill: CudaFunction,
    qkv_dense: CudaFunction,
    rotary: CudaFunction,
    decode: CudaFunction,
    split_decode: CudaFunction,
    merge_decode: CudaFunction,
    prefill: CudaFunction,
    head_mix: CudaFunction,
    vocab: CudaFunction,
}

impl Kernels {
    fn load(moe: &Moe<'_>) -> Result<Self> {
        let get = |name| moe.module().load_function(name).map_err(error);
        Ok(Self {
            quantize: get("q4_quantize")?,
            norm: get("q4_hc_norm")?,
            hc_prepare: get("q4_hc_prepare")?,
            down: get("q4_hc_down")?,
            down_split: get("q4_hc_down_split")?,
            down_wide: get("q4_hc_down_wide")?,
            mix_one: get("q4_mix_one")?,
            mix: get("q4_hc_mix")?,
            input: get("q4_gdn_input")?,
            input_single: get("q4_gdn_input_single")?,
            gdn_prepare: get("q4_gdn_prepare")?,
            rates: get("q4_gdn_rates")?,
            conv: get("q4_conv")?,
            qk: get("q4_gdn_qk")?,
            prepare: get("q4_scan_prepare")?,
            apply: get("q4_scan_apply")?,
            step: get("q4_gdn_step")?,
            gate: get("q4_gdn_gate")?,
            output: get("q4_gdn_output")?,
            output_prefill: get("q4_output_prefill")?,
            qkv_prefill: get("q4_attention_prefill_input")?,
            qkv_dense: get("q4_attention_input")?,
            rotary: get("q4_attention_prepare")?,
            decode: get("q4_attention_decode")?,
            split_decode: get("q4_attention_split")?,
            merge_decode: get("q4_attention_merge")?,
            prefill: get("q4_attention_prefill")?,
            head_mix: get("q4_head_mix")?,
            vocab: get("q4_vocab")?,
        })
    }
}

struct Layer<'a> {
    attention: Mixer<'a>,
    ffn: Mixer<'a>,
}

impl<'a> Layer<'a> {
    fn load(weights: &'a PackedWeights, layer: usize) -> Result<Self> {
        Ok(Self {
            attention: Mixer::load(weights, layer, "attn")?,
            ffn: Mixer::load(weights, layer, "ffn")?,
        })
    }
}

const GROUPS: usize = 10;
struct Banks<'a> {
    gdn: [Gdn<'a>; 3],
    dense: Attention<'a>,
}

impl<'a> Banks<'a> {
    fn load(weights: &'a PackedWeights, group: usize) -> Result<Self> {
        let base = 4 * group;
        Ok(Self {
            gdn: [
                Gdn::load(weights, base)?,
                Gdn::load(weights, base + 1)?,
                Gdn::load(weights, base + 2)?,
            ],
            dense: Attention::load(weights, base + 3)?,
        })
    }
}

struct Blocks<'a> {
    stream: Arc<CudaStream>,
    rows: usize,
    layers: Vec<Layer<'a>>,
    banks: Vec<Banks<'a>>,
    sparse: Option<sparse::Sparse<'a>>,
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
    decode_position: CudaSlice<i32>,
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

mod decoder;
pub use decoder::{Decoder, DecoderState};
mod attention;
use attention::Attention;
pub use attention::{GroupState, HybridGroup};
fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

mod prefix;
mod projection;
mod sparse;
pub use prefix::{GdnPrefix, PrefixState};

impl<'a> Blocks<'a> {
    /// Additional payload including the prepared `MoE`, excluding the caller's
    /// branch rows, immutable packed weights and per-sequence carry.
    pub fn device_bytes(rows: usize) -> Result<usize> {
        Ok(
            Moe::device_bytes(rows)?
                + size_of::<i32>()
                + scan_elements(rows) * 4
                + rows * ROW_BYTES,
        )
    }

    pub fn new(weights: &'a PackedWeights, rows: usize, allowance: usize) -> Result<Self> {
        let bytes = Self::device_bytes(rows)?;
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "Qwen4 decoder workspace needs {bytes} bytes"
            )));
        }
        let stream = weights.data.stream();
        let moe = Moe::new(weights, rows, Moe::device_bytes(rows)?)?;
        Ok(Self {
            stream: stream.clone(),
            rows,
            layers: (0..4 * GROUPS)
                .map(|i| Layer::load(weights, i))
                .collect::<Result<_>>()?,
            sparse: None,
            banks: (0..GROUPS)
                .map(|i| Banks::load(weights, i))
                .collect::<Result<_>>()?,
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
            decode_position: stream.alloc_zeros(1).map_err(error)?,
            scan: stream.alloc_zeros(scan_elements(rows)).map_err(error)?,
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

    // Mutate only candidate state. Prefix ownership prevents retry after errors.
    fn enqueue<const N: usize>(
        &mut self,
        layer: usize,
        carries: [&mut GdnCarry; N],
        state: &mut CudaSlice<u16>,
    ) -> Result<()> {
        if layer >= self.layers.len()
            || layer % 4 == 3
            || !Arc::ptr_eq(state.stream(), &self.stream)
            || carries
                .iter()
                .any(|c| !Arc::ptr_eq(c.matrix.stream(), &self.stream))
            || (N != 1 && state.len() != N * 8192)
            || !state.len().is_multiple_of(8192)
            || !(1..=self.rows).contains(&(state.len() / 8192))
        {
            return Err(RibnError::InvalidArgument(
                "wrong Qwen4 branch shape or stream".into(),
            ));
        }
        let rows = state.len() / 8192;
        let split = i32::from(matches!(DenseBatch::for_rows(rows), DenseBatch::Short));
        self.mix(layer, state, rows, split, false)?;
        self.recurrent(layer, carries, rows, split)?;
        self.finish::<N>(layer, state, rows, split)
    }

    fn finish<const N: usize>(
        &mut self,
        layer: usize,
        state: &mut CudaSlice<u16>,
        rows: usize,
        split: i32,
    ) -> Result<()> {
        let group = &self.banks[layer / 4];
        let bank = if layer % 4 == 3 {
            &group.dense.output
        } else {
            &group.gdn[layer % 4].output
        };
        // SAFETY: both mixers produce 4096 head channels per row and
        // bind a 4096 x 2048 Q8 output bank. Four branches per token.
        unsafe {
            if rows >= 64 {
                let wide = self.moe.wide.as_mut().expect("wide binding");
                wide.project(
                    crate::qwen4::wide::Projection::Output,
                    &[bank],
                    &self.heads.slice(..rows * 4096),
                    &mut self.projection,
                    &mut self.moe.workspace,
                )?;
                self.stream
                    .launch_builder(&wide.inject)
                    .arg(&self.projection)
                    .arg(&self.inject)
                    .arg(&mut *state)
                    .launch(grid(8, rows, 256))
                    .map_err(error)?;
            } else {
                // The recurrent gate already quantized its rounded heads.
                if layer % 4 == 3 {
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
                }
                if split == 0 {
                    // One warp per 16 channels × 8 tokens; tail stores are masked.
                    launch!(
                        self,
                        output_prefill,
                        128,
                        rows.div_ceil(8),
                        32,
                        bank,
                        &self.q,
                        &i32::try_from(rows).unwrap(),
                        &self.inject,
                        &mut self.projection,
                        &mut *state
                    );
                } else {
                    launch!(
                        self,
                        output,
                        512, // Four warps per block, one per output.
                        rows,
                        128,
                        bank,
                        &self.q,
                        &self.inject,
                        &mut self.projection,
                        &mut *state
                    );
                }
            }
        }
        self.mix(layer, state, rows, split, true)?;
        let phase = if rows == N {
            RoutedPhase::Decode
        } else {
            RoutedPhase::Prefill
        };
        self.moe.enqueue(
            layer,
            phase,
            &self.mixed.slice(..rows * 2048),
            &self.inject.slice(..rows * 4),
            &mut state.slice_mut(..),
        )?;
        Ok(())
    }

    fn mix(
        &mut self,
        layer: usize,
        state: &CudaSlice<u16>,
        rows: usize,
        split: i32,
        ffn: bool,
    ) -> Result<()> {
        let w = if ffn {
            &self.layers[layer].ffn
        } else {
            &self.layers[layer].attention
        };
        // SAFETY: four 2048-channel branches per row, validated packed banks.
        // Each quantization writes at most 256 groups per row. Only 260
        // outputs are written: 256 BF16 channels and four FP32 logits.
        // Single-row mix covers 2048 channels with four warps per CTA.
        unsafe {
            launch!(
                self,
                hc_prepare,
                rows * 4,
                1,
                256,
                state,
                &w.norm,
                &i32::from(ffn || layer > 1),
                &mut self.normalized,
                &mut self.q
            );
            if split != 0 {
                // One block per output: 256 branch values and four injection weights.
                launch!(
                    self,
                    down_split,
                    260,
                    rows,
                    256,
                    &w.down,
                    &self.q,
                    &mut self.lo,
                    &mut self.inject
                );
            } else if rows >= 64 {
                // Four warps per 16x16 tile, including a final four-channel tail.
                launch!(
                    self,
                    down_wide,
                    17,
                    rows.div_ceil(16),
                    128,
                    &w.down,
                    &self.q,
                    &mut self.lo,
                    &mut self.inject,
                    &i32::try_from(rows).unwrap()
                );
            } else {
                launch!(
                    self,
                    down,
                    33, // Eight outputs per block; the last two warps exit.
                    rows,
                    128,
                    &w.down,
                    &self.q,
                    &mut self.lo,
                    &mut self.inject
                );
            }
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
            if rows == 1 {
                launch!(
                    self,
                    mix_one,
                    512,
                    1,
                    128,
                    &w.up,
                    &self.q,
                    &self.normalized,
                    &mut self.mixed
                );
                return Ok(());
            }
            launch!(
                self,
                mix,
                512, // Two warps per block, two channels per warp.
                rows.div_ceil(16),
                64,
                &w.up,
                &self.q,
                &self.normalized,
                &mut self.mixed,
                &i32::try_from(rows).unwrap()
            );
        }
        Ok(())
    }

    fn advance(&mut self, carry: &mut GdnCarry, rows: usize, lane: usize) -> Result<()> {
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
                    &self.qk.slice(lane * 4096..),
                    &self.conv.slice(lane * 8192..),
                    &self.g.slice(lane * 32..),
                    &self.beta.slice(lane * 32..),
                    &mut carry.matrix,
                    &mut self.core.slice_mut(lane * 4096..)
                );
            } else {
                // Preparation depends only on this tile's inputs. Only apply
                // consumes the previous tile's carry, in stream order.
                launch!(
                    self,
                    prepare,
                    32,
                    rows.div_ceil(32),
                    32,
                    &self.qk,
                    &self.g,
                    &self.beta,
                    &i32::try_from(rows).unwrap(),
                    &mut self.scan
                );
                for (tile, start) in (0..rows).step_by(32).enumerate() {
                    let n = i32::try_from((rows - start).min(32)).unwrap();
                    let offset = i32::try_from(start).unwrap();
                    launch!(
                        self,
                        apply,
                        256,
                        1,
                        32,
                        &self.scan.slice(tile * SCAN_TILE..(tile + 1) * SCAN_TILE),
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

    fn gdn_inputs(&mut self, layer: usize, rows: usize, split: i32) -> Result<()> {
        let w = &self.banks[layer / 4].gdn[layer % 4];
        // SAFETY: the binding validates all input banks and reserves one
        // 12,288-channel output and 32 rate pairs per token.
        unsafe {
            if rows >= 64 {
                let wide = self.moe.wide.as_mut().expect("wide binding");
                let x = self.mixed.slice(..rows * 2048);
                wide.project(
                    crate::qwen4::wide::Projection::Gdn,
                    &[&w.qkv],
                    &x,
                    &mut self.qkv,
                    &mut self.moe.workspace,
                )?;
                // Reuse the idle output projection for beta/alpha.
                wide.project(
                    crate::qwen4::wide::Projection::Rates,
                    &[&w.ba],
                    &x,
                    &mut self.projection,
                    &mut self.moe.workspace,
                )?;
                self.stream
                    .launch_builder(&wide.rates)
                    .arg(&self.projection)
                    .arg(&w.bias)
                    .arg(&w.rate)
                    .arg(&mut self.g)
                    .arg(&mut self.beta)
                    .launch(grid(rows, 1, 32))
                    .map_err(error)?;
            } else {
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
                if rows == 1 {
                    // Four lanes per channel, one row.
                    launch!(
                        self,
                        input_single,
                        384,
                        1,
                        128,
                        &w.qkv,
                        &self.q,
                        &mut self.qkv
                    );
                    return Ok(());
                }
                // Two warps cover 16 of 12,288 channels. Tail stores are masked.
                launch!(
                    self,
                    input,
                    768,
                    rows.div_ceil(16),
                    64,
                    &w.qkv,
                    &self.q,
                    &mut self.qkv,
                    &i32::try_from(rows).unwrap()
                );
                launch!(
                    self,
                    rates,
                    if split != 0 { 32 } else { 8 }, // 64 outputs × 16 or 4 lanes
                    rows,
                    32,
                    &w.ba,
                    &self.q,
                    &w.bias,
                    &w.rate,
                    &split,
                    &mut self.g,
                    &mut self.beta
                );
            }
        }
        Ok(())
    }

    fn recurrent<const N: usize>(
        &mut self,
        layer: usize,
        mut carries: [&mut GdnCarry; N],
        rows: usize,
        split: i32,
    ) -> Result<()> {
        // With one token the Q8 input remains live for rate projection
        // alongside convolution. Larger batches project rates up front.
        self.gdn_inputs(layer, rows, split)?;
        let w = &self.banks[layer / 4].gdn[layer % 4];
        // SAFETY: validated bank sizes and rows, all operands on one stream.
        // Each channel owns three history entries. Carry rows are partitioned
        // by value channel; each 32-token tile completes before the next one.
        unsafe {
            if rows == 1 {
                // 32 rate warps, then 64 heads of 128 channels each.
                launch!(
                    self,
                    gdn_prepare,
                    96,
                    1,
                    32,
                    &w.ba,
                    &self.q,
                    &w.bias,
                    &w.rate,
                    &mut self.g,
                    &mut self.beta,
                    &self.qkv,
                    &w.filter,
                    &mut carries[0].history,
                    &mut self.conv,
                    &mut self.qk
                );
            } else {
                let per_sequence = rows / N;
                for (i, carry) in carries.iter_mut().enumerate() {
                    let offset = i * per_sequence;
                    launch!(
                        self,
                        conv,
                        64,
                        1,
                        128,
                        &self.qkv.slice(offset * 12288..),
                        &w.filter,
                        &i32::try_from(per_sequence).unwrap(),
                        &mut carry.history,
                        &mut self.conv.slice_mut(offset * 8192..)
                    );
                }
                launch!(self, qk, 32, rows, 32, &self.conv, &mut self.qk);
            }
        }
        for (i, carry) in carries.into_iter().enumerate() {
            self.advance(carry, rows / N, i)?;
        }
        // SAFETY: 32 heads per row. Below 64 rows the gate also writes
        // 128 Q8 groups per row into the 256-group branch workspace.
        unsafe {
            launch!(
                self,
                gate,
                32,
                rows,
                32,
                &self.core,
                &self.qkv,
                &self.banks[layer / 4].gdn[layer % 4].norm,
                &mut self.heads,
                &mut self.q
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
