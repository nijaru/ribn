//! Current W8 Warp projections on the same real inputs as the standalone GGML screen.
//! No model runtime, recurrence, attention, or serving executes here.

use std::error::Error;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use engine_gguf::GgufFile;
use engine_nvidia::{CudaIq4XsGemv, CudaQ4KGemv, CudaQ5KGemv, CudaQ8_0Gemv, CudaWeightStore};
use ribn_foundation::{ScalarType, WeightTensorSpec};

const TILE: usize = 8;

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [rows, samples, model, tensor, activations, output] = args.as_slice() else {
        return Err(
            "usage: prefill_warp_control ROWS SAMPLES GGUF TENSOR ACTIVATIONS.f32 OUTPUT.f32"
                .into(),
        );
    };
    let rows: usize = rows.to_str().ok_or("invalid rows")?.parse()?;
    let samples: usize = samples.to_str().ok_or("invalid samples")?.parse()?;
    if !(TILE..=256).contains(&rows) || !rows.is_multiple_of(TILE) || !(2..=1000).contains(&samples)
    {
        return Err("rows must be 8..=256 divisible by 8; samples must be 2..=1000".into());
    }
    let name = tensor.to_str().ok_or("invalid tensor name")?;
    let gguf = GgufFile::open(model)?;
    let weight = gguf.tensor(name).ok_or("GGUF tensor not found")?;
    let &[k, n] = weight.dimensions() else {
        return Err("expected a matrix tensor".into());
    };
    let elements = weight.element_count()?;
    if elements > 128 * 1024 * 1024 || !(1..=65536).contains(&k) || !(1..=65536).contains(&n) {
        return Err("projection exceeds component size limit".into());
    }
    let tile_inputs = usize::try_from(k)? * TILE;
    let tile_outputs = usize::try_from(n)? * TILE;
    let input_bytes = u64::try_from(tile_inputs * size_of::<f32>())?;
    let input = File::open(activations)?;
    let bytes = input.metadata()?.len();
    if bytes < input_bytes * u64::try_from(rows / TILE)?
        || !bytes.is_multiple_of(input_bytes / TILE as u64)
    {
        return Err("activation file needs complete little-endian F32 rows".into());
    }
    let mut input = BufReader::new(input);
    let kind = weight.value_type();
    if !matches!(kind, 8 | 12 | 13 | 23) {
        return Err("use Q4_K, Q5_K, Q8_0 or IQ4_XS weights".into());
    }
    let context = CudaContext::new(0)?;
    let stream = context.new_stream()?;
    let mut store = CudaWeightStore::new(stream.clone());
    let spec = WeightTensorSpec::new(name, vec![k, n], ScalarType::F32)?;
    store.materialize_quantized(spec, kind, weight.byte_len()?, &mut gguf.open_tensor(name)?)?;
    let device_weight = store.quantized_tensor(name).ok_or("weight not uploaded")?;
    let mut source = Vec::new();
    let mut dest = Vec::new();
    for _ in 0..rows / TILE {
        let mut raw = vec![0; usize::try_from(input_bytes)?];
        input.read_exact(&mut raw)?;
        let source_tile: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if source_tile.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite activation".into());
        }
        source.push(stream.clone_htod(&source_tile)?);
        dest.push(stream.alloc_zeros::<f32>(tile_outputs)?);
    }
    stream.synchronize()?;
    macro_rules! warp {
        ($kernel:ty) => {{
            let kernel = <$kernel>::from_context(&context, stream.clone())?;
            let mut times = Vec::with_capacity(samples);
            for i in 0..samples + 3 {
                let start = Instant::now();
                for (x, y) in source.iter().zip(&mut dest) {
                    kernel.execute_warp_batch(device_weight, x, y, TILE)?;
                }
                stream.synchronize()?;
                if i >= 3 {
                    times.push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            times
        }};
    }
    let mut times = match kind {
        8 => warp!(CudaQ8_0Gemv),
        12 => warp!(CudaQ4KGemv),
        13 => warp!(CudaQ5KGemv),
        23 => warp!(CudaIq4XsGemv),
        _ => unreachable!("encoding checked before CUDA setup"),
    };
    write_outputs(output, &stream, &dest)?;
    times.sort_by(f64::total_cmp);
    println!("# type_id={kind} tensor={name} k={k} n={n} m={rows} samples={samples}");
    println!("path,min_us,median_us,p95_us");
    println!(
        "ribn-warp-tiled8,{:.3},{:.3},{:.3}",
        times[0],
        f64::midpoint(times[(samples - 1) / 2], times[samples / 2]),
        times[(samples * 95).div_ceil(100) - 1]
    );
    Ok(())
}

fn write_outputs(
    path: &OsStr,
    stream: &Arc<CudaStream>,
    tiles: &[CudaSlice<f32>],
) -> Result<(), Box<dyn Error>> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::new(file);
    for tile in tiles {
        for x in stream.clone_dtoh(tile)? {
            if !x.is_finite() {
                return Err("nonfinite projection output".into());
            }
            writer.write_all(&x.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}
