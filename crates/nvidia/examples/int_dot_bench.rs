//! Kernel-level A/B for K-quant float warp GEMV vs experimental integer-dot.
//!
//! Compares the qualified float warp path against `quantize_q8_1` +
//! integer-dot GEMV on synthetic weights at representative Qwen shapes,
//! for each implemented (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) family. This measures kernel
//! time only; it does not establish model parity or serving throughput.
//! Float execution remains the default.
//!
//! ```text
//! cargo run --release -p engine-nvidia --features cuda \
//!   --example int_dot_bench -- --iters=100
//! ```

use std::io::Cursor;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaSlice};
use engine_nvidia::{
    CudaIq4XsGemv, CudaIq4XsQ8_1Gemv, CudaQ4KGemv, CudaQ4KQ8_1Gemv, CudaQ5KGemv, CudaQ5KQ8_1Gemv,
    CudaQ6KGemv, CudaQ6KQ8_1Gemv, CudaQ8_0Gemv, CudaQ8_0Q8_1Gemv, CudaQ8_1Quantizer,
    CudaQuantizedKernelError, CudaQuantizedWeight, CudaWeightStore,
};
use ribn_foundation::{ScalarType, WeightTensorSpec};
const SHAPES: [(usize, usize); 3] = [(5120, 5120), (5120, 17_408), (17_408, 5120)];
const WARMUP: usize = 10;
const BATCH_MEMBERS: usize = 8;

#[derive(Clone, Copy)]
enum Family {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Q8_0,
}

impl Family {
    const fn tag(self) -> &'static str {
        match self {
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq4Xs => "IQ4_XS",
            Self::Q8_0 => "Q8_0",
        }
    }

    const fn tensor_name(self) -> &'static str {
        match self {
            Self::Q4K => "q4",
            Self::Q5K => "q5",
            Self::Q6K => "q6",
            Self::Iq4Xs => "iq4xs",
            Self::Q8_0 => "q8",
        }
    }

    const fn value_type(self) -> u32 {
        match self {
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq4Xs => 23,
            Self::Q8_0 => 8,
        }
    }

    const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
            Self::Q8_0 => 34,
        }
    }

    fn encode(self, inputs: usize, rows: usize) -> Vec<u8> {
        match self {
            Self::Q4K => synthetic_q4_k(inputs, rows),
            Self::Q5K => synthetic_q5_k(inputs, rows),
            Self::Q6K => synthetic_q6_k(inputs, rows),
            Self::Iq4Xs => synthetic_iq4_xs(inputs, rows),
            Self::Q8_0 => synthetic_q8_0(inputs, rows),
        }
    }
}

enum FloatKernels {
    Q4K(CudaQ4KGemv),
    Q5K(CudaQ5KGemv),
    Q6K(CudaQ6KGemv),
    Iq4Xs(CudaIq4XsGemv),
    Q8_0(CudaQ8_0Gemv),
}

impl FloatKernels {
    fn execute_warp(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q4K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q5K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q6K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Iq4Xs(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q8_0(kernel) => kernel.execute_warp(weight, input, output),
        }
    }
}

enum IntKernels {
    Q4K(CudaQ4KQ8_1Gemv),
    Q5K(CudaQ5KQ8_1Gemv),
    Q6K(CudaQ6KQ8_1Gemv),
    Iq4Xs(CudaIq4XsQ8_1Gemv),
    Q8_0(CudaQ8_0Q8_1Gemv),
}
impl IntKernels {
    fn execute(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<u32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q4K(kernel) => kernel.execute(weight, input, output),
            Self::Q5K(kernel) => kernel.execute(weight, input, output),
            Self::Q6K(kernel) => kernel.execute(weight, input, output),
            Self::Iq4Xs(kernel) => kernel.execute(weight, input, output),
            Self::Q8_0(kernel) => kernel.execute(weight, input, output),
        }
    }
}

enum BatchFloat {
    Q4K(CudaQ4KGemv),
    Q5K(CudaQ5KGemv),
    Q6K(CudaQ6KGemv),
    Iq4Xs(CudaIq4XsGemv),
    Q8_0(CudaQ8_0Gemv),
}

impl BatchFloat {
    fn execute_warp_batch(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        members: usize,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q4K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q5K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q6K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Iq4Xs(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q8_0(kernel) => kernel.execute_warp_batch(weight, input, output, members),
        }
    }
}

enum BatchInt {
    Q4K(CudaQ4KQ8_1Gemv),
    Q5K(CudaQ5KQ8_1Gemv),
    Q6K(CudaQ6KQ8_1Gemv),
    Iq4Xs(CudaIq4XsQ8_1Gemv),
    Q8_0(CudaQ8_0Q8_1Gemv),
}

impl BatchInt {
    fn execute_batch(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<u32>,
        output: &mut CudaSlice<f32>,
        members: usize,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q4K(kernel) => kernel.execute_batch(weight, input, output, members),
            Self::Q5K(kernel) => kernel.execute_batch(weight, input, output, members),
            Self::Q6K(kernel) => kernel.execute_batch(weight, input, output, members),
            Self::Iq4Xs(kernel) => kernel.execute_batch(weight, input, output, members),
            Self::Q8_0(kernel) => kernel.execute_batch(weight, input, output, members),
        }
    }
}

#[allow(clippy::too_many_lines, reason = "one linear bench script")]
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let iters: usize = args
        .iter()
        .find_map(|argument| argument.strip_prefix("--iters="))
        .map_or(100, |value| {
            value.parse().expect("--iters expects a number")
        });

    let context = CudaContext::new(0).expect("CUDA context");
    let stream = context.default_stream();
    let quantizer = CudaQ8_1Quantizer::new(stream.clone()).expect("Q8_1 quantizer");

    println!(
        "family shape(KxN)  path            median      mean        min      weight-GB/s  max-rel-diff"
    );
    for family in [
        Family::Q4K,
        Family::Q5K,
        Family::Q6K,
        Family::Iq4Xs,
        Family::Q8_0,
    ] {
        let float_gemv = match family {
            Family::Q4K => FloatKernels::Q4K(
                CudaQ4KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q5K => FloatKernels::Q5K(
                CudaQ5KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q6K => FloatKernels::Q6K(
                CudaQ6KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Iq4Xs => FloatKernels::Iq4Xs(
                CudaIq4XsGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q8_0 => FloatKernels::Q8_0(
                CudaQ8_0Gemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
        };
        let int_gemv = match family {
            Family::Q4K => {
                IntKernels::Q4K(CudaQ4KQ8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
            Family::Q5K => {
                IntKernels::Q5K(CudaQ5KQ8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
            Family::Q6K => {
                IntKernels::Q6K(CudaQ6KQ8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
            Family::Iq4Xs => {
                IntKernels::Iq4Xs(CudaIq4XsQ8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
            Family::Q8_0 => {
                IntKernels::Q8_0(CudaQ8_0Q8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
        };
        for (inputs, rows) in SHAPES {
            let encoded = family.encode(inputs, rows);
            let spec = WeightTensorSpec::new(
                family.tensor_name(),
                vec![inputs as u64, rows as u64],
                ScalarType::F32,
            )
            .expect("weight spec");
            let mut store = CudaWeightStore::new(stream.clone());
            store
                .materialize_quantized(
                    spec,
                    family.value_type(),
                    encoded.len() as u64,
                    &mut Cursor::new(encoded),
                )
                .expect("stage weight");
            let weight = store
                .quantized_tensor(family.tensor_name())
                .expect("staged weight");

            let host_input = synthetic_activations(inputs);
            let input_f32 = stream.clone_htod(&host_input).expect("upload f32");
            let mut packed = stream
                .alloc_zeros::<u32>(inputs / 32 * 9)
                .expect("packed storage");
            let mut out_float = stream.alloc_zeros::<f32>(rows).expect("float output");
            let mut out_int = stream.alloc_zeros::<f32>(rows).expect("int output");

            // Warmup and numeric sanity.
            for _ in 0..WARMUP {
                float_gemv
                    .execute_warp(weight, &input_f32, &mut out_float)
                    .expect("float warmup");
                quantizer
                    .execute(&input_f32, &mut packed)
                    .expect("quant warmup");
                int_gemv
                    .execute(weight, &packed, &mut out_int)
                    .expect("int warmup");
            }
            stream.synchronize().expect("warmup sync");
            let reference = stream.clone_dtoh(&out_float).expect("read float");
            let candidate = stream.clone_dtoh(&out_int).expect("read int");
            let max_abs = reference
                .iter()
                .zip(candidate.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_ref = reference
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f32, f32::max);
            let max_diff = max_abs / max_ref.max(1.0e-6);

            let float_times = time_iters(iters, || {
                float_gemv
                    .execute_warp(weight, &input_f32, &mut out_float)
                    .expect("float bench");
                stream.synchronize().expect("float sync");
            });
            let int_times = time_iters(iters, || {
                quantizer
                    .execute(&input_f32, &mut packed)
                    .expect("quant bench");
                int_gemv
                    .execute(weight, &packed, &mut out_int)
                    .expect("int bench");
                stream.synchronize().expect("int sync");
            });
            let quant_times = time_iters(iters, || {
                quantizer
                    .execute(&input_f32, &mut packed)
                    .expect("quant-only bench");
                stream.synchronize().expect("quant sync");
            });

            let weight_bytes = rows * inputs / 256 * family.block_bytes();
            let int_label = format!("q8_1+{}-dp4a", family.tag().to_lowercase());
            report(
                family.tag(),
                inputs,
                rows,
                "float-warp",
                &float_times,
                weight_bytes,
                max_diff,
            );
            report(
                family.tag(),
                inputs,
                rows,
                &int_label,
                &int_times,
                weight_bytes,
                max_diff,
            );
            report(
                family.tag(),
                inputs,
                rows,
                "q8_1-only",
                &quant_times,
                weight_bytes,
                max_diff,
            );
        }
    }

    // Batched weights-read-once section: eight batch-major members per
    // launch for each family with a batch variant. Float uses the batched
    // warp path; integer-dot packs all members in one quantizer call, then
    // runs one batch launch.
    for family in [
        Family::Q4K,
        Family::Q5K,
        Family::Q6K,
        Family::Iq4Xs,
        Family::Q8_0,
    ] {
        let batch_float = match family {
            Family::Q4K => BatchFloat::Q4K(
                CudaQ4KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q5K => BatchFloat::Q5K(
                CudaQ5KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q6K => BatchFloat::Q6K(
                CudaQ6KGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Iq4Xs => BatchFloat::Iq4Xs(
                CudaIq4XsGemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
            Family::Q8_0 => BatchFloat::Q8_0(
                CudaQ8_0Gemv::from_context(&context, stream.clone()).expect("float kernels"),
            ),
        };
        let batch_int = match family {
            Family::Q4K => BatchInt::Q4K(CudaQ4KQ8_1Gemv::new(stream.clone()).expect("int kernel")),
            Family::Q5K => BatchInt::Q5K(CudaQ5KQ8_1Gemv::new(stream.clone()).expect("int kernel")),
            Family::Q6K => BatchInt::Q6K(CudaQ6KQ8_1Gemv::new(stream.clone()).expect("int kernel")),
            Family::Iq4Xs => {
                BatchInt::Iq4Xs(CudaIq4XsQ8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
            Family::Q8_0 => {
                BatchInt::Q8_0(CudaQ8_0Q8_1Gemv::new(stream.clone()).expect("int kernel"))
            }
        };
        for (inputs, rows) in SHAPES {
            let encoded = family.encode(inputs, rows);
            let spec = WeightTensorSpec::new(
                family.tensor_name(),
                vec![inputs as u64, rows as u64],
                ScalarType::F32,
            )
            .expect("weight spec");
            let mut store = CudaWeightStore::new(stream.clone());
            store
                .materialize_quantized(
                    spec,
                    family.value_type(),
                    encoded.len() as u64,
                    &mut Cursor::new(encoded),
                )
                .expect("stage weight");
            let weight = store
                .quantized_tensor(family.tensor_name())
                .expect("staged weight");
            let host_input = synthetic_activations(BATCH_MEMBERS * inputs);
            let input_f32 = stream.clone_htod(&host_input).expect("upload f32");
            let mut packed = stream
                .alloc_zeros::<u32>(BATCH_MEMBERS * inputs / 32 * 9)
                .expect("packed storage");
            let mut out_float = stream
                .alloc_zeros::<f32>(BATCH_MEMBERS * rows)
                .expect("float output");
            let mut out_int = stream
                .alloc_zeros::<f32>(BATCH_MEMBERS * rows)
                .expect("int output");
            for _ in 0..WARMUP {
                batch_float
                    .execute_warp_batch(weight, &input_f32, &mut out_float, BATCH_MEMBERS)
                    .expect("float warmup");
                quantizer
                    .execute(&input_f32, &mut packed)
                    .expect("quant warmup");
                batch_int
                    .execute_batch(weight, &packed, &mut out_int, BATCH_MEMBERS)
                    .expect("int warmup");
            }
            stream.synchronize().expect("warmup sync");
            let reference = stream.clone_dtoh(&out_float).expect("read float");
            let candidate = stream.clone_dtoh(&out_int).expect("read int");
            let max_abs = reference
                .iter()
                .zip(candidate.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_ref = reference
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f32, f32::max);
            let max_diff = max_abs / max_ref.max(1.0e-6);
            let float_times = time_iters(iters, || {
                batch_float
                    .execute_warp_batch(weight, &input_f32, &mut out_float, BATCH_MEMBERS)
                    .expect("float bench");
                stream.synchronize().expect("float sync");
            });
            let int_times = time_iters(iters, || {
                quantizer
                    .execute(&input_f32, &mut packed)
                    .expect("quant bench");
                batch_int
                    .execute_batch(weight, &packed, &mut out_int, BATCH_MEMBERS)
                    .expect("int bench");
                stream.synchronize().expect("int sync");
            });
            // Effective bandwidth counts weight bytes once: the batched layout
            // exists to avoid re-reading them per member.
            let weight_bytes = rows * inputs / 256 * family.block_bytes();
            let batch_tag = format!("{}x{BATCH_MEMBERS}", family.tag());
            report(
                &batch_tag,
                inputs,
                rows,
                "float-batch",
                &float_times,
                weight_bytes,
                max_diff,
            );
            let int_label = format!("q8_1+{}-batch", family.tag().to_lowercase());
            report(
                &batch_tag,
                inputs,
                rows,
                &int_label,
                &int_times,
                weight_bytes,
                max_diff,
            );
        }
    }
}

fn report(
    family: &str,
    inputs: usize,
    rows: usize,
    label: &str,
    times: &[Duration],
    weight_bytes: usize,
    max_diff: f32,
) {
    let mut sorted: Vec<Duration> = times.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let mean = sorted.iter().sum::<Duration>() / u32::try_from(sorted.len()).unwrap_or(1);
    let min = sorted[0];
    #[allow(
        clippy::cast_precision_loss,
        reason = "weight bytes fit exactly in f64 for bench shapes"
    )]
    let gbps = weight_bytes as f64 / median.as_secs_f64() / 1.0e9;
    println!(
        "{family:<6} {inputs:>5}x{rows:<5}  {label:<14} {median:>8.3?} {mean:>8.3?} {min:>8.3?}  {gbps:>10.1}  {max_diff:.4}",
    );
}

fn time_iters(iters: usize, mut step: impl FnMut()) -> Vec<Duration> {
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        step();
        times.push(start.elapsed());
    }
    times
}

/// Deterministic synthetic `Q4_K` weights: fixed scales/minima with a
/// repeating 4-bit quant pattern. Timing only; not a parity fixture.
fn synthetic_q4_k(inputs: usize, rows: usize) -> Vec<u8> {
    const D_BITS: u16 = 0x2C00;
    const MIN_BITS: u16 = 0x2800;
    let blocks_per_row = inputs / 256;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 144);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let seed = row * blocks_per_row + block;
            out.extend_from_slice(&D_BITS.to_le_bytes());
            out.extend_from_slice(&MIN_BITS.to_le_bytes());
            let scales = [32_u8, 40, 24, 48, 16, 56, 8, 60];
            let minima = [4_u8, 12, 20, 28, 36, 44, 52, 60];
            for group in 0..4 {
                out.push(scales[group] | ((scales[group + 4] >> 4) << 6));
            }
            for group in 0..4 {
                out.push(minima[group] | ((minima[group + 4] >> 4) << 6));
            }
            for group in 0..4 {
                out.push((scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4));
            }
            let mut payload = [0_u8; 128];
            for group in 0..8 {
                for index in 0..32 {
                    let q = u8::try_from((index * 7 + seed * 3 + index / 32) % 16).unwrap();
                    payload[(group / 2) * 32 + index] |= q << ((group % 2) * 4);
                }
            }
            out.extend_from_slice(&payload);
        }
    }
    out
}

/// Deterministic synthetic `Q5_K` weights: fixed scales/minima with a
/// repeating 5-bit quant pattern split across the low-nibble payload and
/// the high-bit plane. Timing only; not a parity fixture.
fn synthetic_q5_k(inputs: usize, rows: usize) -> Vec<u8> {
    const D_BITS: u16 = 0x2C00;
    const MIN_BITS: u16 = 0x2800;
    let blocks_per_row = inputs / 256;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 176);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let seed = row * blocks_per_row + block;
            out.extend_from_slice(&D_BITS.to_le_bytes());
            out.extend_from_slice(&MIN_BITS.to_le_bytes());
            let scales = [32_u8, 40, 24, 48, 16, 56, 8, 60];
            let minima = [4_u8, 12, 20, 28, 36, 44, 52, 60];
            for group in 0..4 {
                out.push(scales[group] | ((scales[group + 4] >> 4) << 6));
            }
            for group in 0..4 {
                out.push(minima[group] | ((minima[group + 4] >> 4) << 6));
            }
            for group in 0..4 {
                out.push((scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4));
            }
            let mut high = [0_u8; 32];
            let mut payload = [0_u8; 128];
            for group in 0..8 {
                for index in 0..32 {
                    let q = u8::try_from((index * 7 + seed * 3 + index / 32) % 32).unwrap();
                    payload[(group / 2) * 32 + index] |= (q & 15) << ((group % 2) * 4);
                    high[index] |= ((q >> 4) & 1) << group;
                }
            }
            out.extend_from_slice(&high);
            out.extend_from_slice(&payload);
        }
    }
    out
}

/// Deterministic synthetic `Q6_K` weights: fixed d, signed per-half scales,
/// and a repeating 6-bit quant pattern split across the low-nibble payload
/// and the high-bit plane. Timing only; not a parity fixture.
fn synthetic_q6_k(inputs: usize, rows: usize) -> Vec<u8> {
    const D_BITS: u16 = 0x2C00;
    const SCALES: [i8; 16] = [
        3, -5, 11, -13, 19, -23, 29, -31, 7, -9, 15, -17, 21, -25, 27, -2,
    ];
    let blocks_per_row = inputs / 256;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 210);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let seed = row * blocks_per_row + block;
            let mut encoded = [0_u8; 210];
            for group in 0..8 {
                let low_base = (group / 4) * 64 + (group % 2) * 32;
                let low_shift = if group % 4 < 2 { 0 } else { 4 };
                let high_base = 128 + (group / 4) * 32;
                let high_shift = (group % 4) * 2;
                for index in 0..32 {
                    let q = u8::try_from((index * 7 + seed * 3 + index / 32) % 64).unwrap();
                    encoded[low_base + index] |= (q & 15) << low_shift;
                    encoded[high_base + index] |= ((q >> 4) & 3) << high_shift;
                }
            }
            for (index, scale) in SCALES.iter().enumerate() {
                encoded[192 + index] = i8::to_ne_bytes(*scale)[0];
            }
            encoded[208..210].copy_from_slice(&D_BITS.to_le_bytes());
            out.extend_from_slice(&encoded);
        }
    }
    out
}

/// Deterministic synthetic `IQ4_XS` weights: fixed d, small integer group
/// scales, and a repeating codebook-index pattern. Timing only; not a
/// parity fixture.
fn synthetic_iq4_xs(inputs: usize, rows: usize) -> Vec<u8> {
    const D_BITS: u16 = 0x2C00;
    const SCALES: [i32; 8] = [3, -7, 12, -19, 25, -31, 8, -2];
    let blocks_per_row = inputs / 256;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 136);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let seed = row * blocks_per_row + block;
            let mut encoded = [0_u8; 136];
            encoded[..2].copy_from_slice(&D_BITS.to_le_bytes());
            let mut high_scales = 0_u16;
            for group in 0..8 {
                let biased = u16::try_from(SCALES[group] + 32).unwrap();
                encoded[4 + group / 2] |= u8::try_from(biased & 15).unwrap() << ((group & 1) * 4);
                high_scales |= (biased >> 4) << (group * 2);
            }
            encoded[2..4].copy_from_slice(&high_scales.to_le_bytes());
            for group in 0..8 {
                for position in 0..32 {
                    let nibble = u8::try_from((position * 5 + seed * 3 + group) % 16).unwrap();
                    let byte = 8 + group * 16 + (position % 16);
                    if position < 16 {
                        encoded[byte] |= nibble;
                    } else {
                        encoded[byte] |= nibble << 4;
                    }
                }
            }
            out.extend_from_slice(&encoded);
        }
    }
    out
}

fn synthetic_q8_0(inputs: usize, rows: usize) -> Vec<u8> {
    const D_BITS: u16 = 0x2C00;
    let blocks_per_row = inputs / 32;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 34);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let seed = row * blocks_per_row + block;
            let mut encoded = [0_u8; 34];
            encoded[..2].copy_from_slice(&D_BITS.to_le_bytes());
            for position in 0..32 {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "synthetic byte in 0..61 fits i8 by construction"
                )]
                let value = ((position * 11 + seed * 5) % 61) as i8 - 30;
                encoded[2 + position] = value.to_ne_bytes()[0];
            }
            out.extend_from_slice(&encoded);
        }
    }
    out
}

/// Deterministic pseudo-random activations in `[-1, 1]`.
fn synthetic_activations(len: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = (state >> 11) & 0xFFFF_FFFF;
            #[allow(
                clippy::cast_precision_loss,
                reason = "synthetic bench input; u32 fits in f32 with enough resolution"
            )]
            let unit = bits as f32 / u32::MAX as f32;
            unit * 2.0 - 1.0
        })
        .collect()
}
