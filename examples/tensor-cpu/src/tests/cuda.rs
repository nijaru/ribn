//! Device correctness control, not a general tensor backend.
use super::{EPS, EXTREMES, FIRST, PADDED, SECOND, WEIGHTS, reference};
use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig,
        sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
    },
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CAPACITY: usize = 4;
const D: usize = 3;
const H: usize = 4;
const N: usize = 5;

struct Device {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    norm: CudaFunction,
}

impl Device {
    fn normalize(
        &self,
        input: &CudaView<'_, f32>,
        output: &mut CudaSlice<f32>,
        width: usize,
    ) -> Result<()> {
        if width == 0
            || input.is_empty()
            || !input.len().is_multiple_of(width)
            || output.len() < input.len()
        {
            return Err("invalid normalization buffers".into());
        }
        let rows = u32::try_from(input.len() / width)?;
        let width = u32::try_from(width)?;
        // SAFETY: the compiled kernel takes two disjoint contiguous FP32 ranges
        // followed by (u32, u32, f32). One guarded thread writes each row.
        unsafe {
            self.stream
                .launch_builder(&self.norm)
                .arg(input)
                .arg(output)
                .arg(&rows)
                .arg(&width)
                .arg(&EPS)
                .launch(LaunchConfig::for_num_elems(rows))?;
        }
        Ok(())
    }

    fn submit(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        candidates: &CudaView<'_, f32>,
        projected: &mut CudaSlice<f32>,
        normalized: &mut CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let b = x.len() / D;
        if !(1..=CAPACITY).contains(&b) {
            return Err("batch outside 1..=4".into());
        }
        if x.len() != b * D
            || w.len() != D * H
            || candidates.len() != N * H
            || projected.len() < b * H
            || normalized.len() < b * H
            || scores.len() != b * N
        {
            return Err("invalid scoring buffers or batch".into());
        }
        // Row-major X W becomes Wᵀ Xᵀ in column-major storage. Candidates
        // already contain contiguous [N,H] rows starting at the view offset.
        let projection = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: H as i32,
            n: b as i32,
            k: D as i32,
            alpha: 1.,
            lda: H as i32,
            ldb: D as i32,
            beta: 0.,
            ldc: H as i32,
        };
        let scoring = GemmConfig {
            transa: CUBLAS_OP_T,
            m: N as i32,
            k: H as i32,
            ldb: H as i32,
            ldc: N as i32,
            ..projection
        };
        // SAFETY: the checked spans cover both dense products, destinations
        // are distinct and all work uses the same stream, including scratch reuse.
        unsafe {
            self.blas.gemm(projection, w, x, projected)?;
        }
        self.normalize(&projected.slice(..b * H), normalized, H)?;
        // SAFETY: Cᵀ (physical H×N, lda=H, transposed) times H×B writes N×B.
        unsafe {
            self.blas.gemm(scoring, candidates, normalized, scores)?;
        }
        Ok(())
    }
}

fn check(values: &[f32], expected: Vec<Vec<f64>>) {
    assert_eq!(values.len(), expected.len() * expected[0].len());
    for (i, (&actual, want)) in values
        .iter()
        .zip(expected.into_iter().flatten())
        .enumerate()
    {
        assert!(
            (f64::from(actual) - want).abs() < 1e-6,
            "element {i}: {actual} != {want}"
        );
    }
}

#[test]
#[ignore = "requires a compiled Rust normalization kernel and CUDA GPU"]
fn resident_scores() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(Ptx::from_binary(std::fs::read("target/normalize.cubin")?))?;
    let device = Device {
        stream: stream.clone(),
        blas: CudaBlas::new(stream.clone())?,
        norm: module.load_function("normalize_rows")?,
    };
    let extremes = stream.clone_htod(EXTREMES.as_flattened())?;
    let mut rows = stream.alloc_zeros::<f32>(extremes.len())?;
    device.normalize(&extremes.slice(..), &mut rows, 2)?;
    let identity = [[1., 0.], [0., 1.]];
    check(
        &stream.clone_dtoh(&rows)?,
        reference(&EXTREMES, &identity, &identity),
    );

    let third = [[0., 1., -1.], [3., 0., 0.]];
    let batches = [FIRST.as_slice(), SECOND.as_slice(), third.as_slice()];
    let w = stream.clone_htod(WEIGHTS.as_flattened())?;
    let padded = stream.clone_htod(PADDED.as_flattened())?;
    let c = padded.slice(H..(N + 1) * H);
    let mut scratch = stream.alloc_zeros::<f32>(CAPACITY * H)?;
    let mut normalized = stream.alloc_zeros::<f32>(CAPACITY * H)?;
    let mut slots = Vec::new();
    for batch in batches {
        slots.push((
            stream.clone_htod(batch.as_flattened())?,
            stream.alloc_zeros::<f32>(batch.len() * H)?,
            stream.alloc_zeros::<f32>(batch.len() * N)?,
        ));
    }
    let oversized = stream.alloc_zeros::<f32>((CAPACITY + 1) * D)?;
    let err = device
        .submit(
            &oversized,
            &w,
            &c,
            &mut scratch,
            &mut normalized,
            &mut slots[0].2,
        )
        .unwrap_err();
    assert_eq!(err.to_string(), "batch outside 1..=4");
    assert_eq!(stream.clone_dtoh(&slots[0].2)?, vec![0.; FIRST.len() * N]);
    for retain in [false, true] {
        for (x, raw, out) in &mut slots {
            let dest = if retain { raw } else { &mut scratch };
            device.submit(x, &w, &c, dest, &mut normalized, out)?;
        }
        stream.synchronize()?;
        for (batch, (_, raw, out)) in batches.iter().zip(&slots) {
            check(
                &stream.clone_dtoh(out)?,
                reference(batch, &WEIGHTS, &PADDED[1..=N]),
            );
            if retain {
                let expected: Vec<f32> = batch
                    .iter()
                    .flat_map(|row| {
                        (0..H).map(move |j| {
                            row.iter().zip(WEIGHTS).map(|(v, w)| v * w[j]).sum::<f32>()
                        })
                    })
                    .collect();
                assert_eq!(stream.clone_dtoh(raw)?, expected);
            }
        }
    }
    Ok(())
}
