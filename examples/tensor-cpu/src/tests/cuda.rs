//! Device correctness control, not a general tensor backend.
use super::{EPS, EXTREMES, FIRST, PADDED, SECOND, WEIGHTS, reference};
use crate::compose::{self, Ops};
use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig,
        sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
    },
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
        PushKernelArg,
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
        output: &mut CudaViewMut<'_, f32>,
        width: usize,
        eps: f32,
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
                .arg(&eps)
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
        compose::score(
            self,
            Matrix::dense(x.as_view(), b, D),
            Matrix::dense(w.as_view(), D, H),
            Matrix {
                data: candidates.slice(..),
                rows: H,
                cols: N,
                transposed: true,
            },
            [
                projected.slice_mut(..b * H),
                normalized.slice_mut(..b * H),
                scores.slice_mut(..),
            ],
        )?;
        Ok(())
    }
}

// Only a packed row-major matrix or its transpose, never arbitrary strides.
struct Matrix<'a> {
    data: CudaView<'a, f32>,
    rows: usize,
    cols: usize,
    transposed: bool,
}

impl<'a> Matrix<'a> {
    fn dense(data: CudaView<'a, f32>, rows: usize, cols: usize) -> Self {
        Self {
            data,
            rows,
            cols,
            transposed: false,
        }
    }
}

impl<'d> Ops for &'d Device {
    type View<'a> = Matrix<'a>;
    type Dest = CudaViewMut<'d, f32>;
    type Value = (Self::Dest, usize, usize);
    type Error = Box<dyn std::error::Error>;

    fn shape(view: &Matrix<'_>) -> (usize, usize) {
        (view.rows, view.cols)
    }

    fn view(value: &Self::Value) -> Matrix<'_> {
        Matrix::dense(value.0.as_view(), value.1, value.2)
    }

    fn mm(&self, left: Matrix<'_>, right: Matrix<'_>, mut dst: Self::Dest) -> Result<Self::Value> {
        let (m, k, n) = (left.rows, left.cols, right.cols);
        if left.transposed
            || right.rows != k
            || m == 0
            || n == 0
            || k == 0
            || m.checked_mul(k) != Some(left.data.len())
            || k.checked_mul(n) != Some(right.data.len())
            || m.checked_mul(n) != Some(dst.len())
        {
            return Err("invalid matrix product layout".into());
        }
        // cuBLAS sees the row-major product as rightᵀ × leftᵀ. For an
        // already transposed right operand, its physical row width is k.
        let config = GemmConfig {
            transa: if right.transposed {
                CUBLAS_OP_T
            } else {
                CUBLAS_OP_N
            },
            transb: CUBLAS_OP_N,
            m: n.try_into()?,
            n: m.try_into()?,
            k: k.try_into()?,
            alpha: 1.,
            lda: if right.transposed { k } else { n }.try_into()?,
            ldb: k.try_into()?,
            beta: 0.,
            ldc: n.try_into()?,
        };
        // SAFETY: validated dense spans, distinct mutable output and a
        // single stream for all operands, including successive scratch uses.
        unsafe {
            self.blas.gemm(config, &right.data, &left.data, &mut dst)?;
        }
        Ok((dst, m, n))
    }

    fn normalize_l2(
        &self,
        (p, rows, cols): Self::Value,
        eps: f32,
        mut dst: Self::Dest,
    ) -> Result<Self::Value> {
        self.normalize(&p.as_view(), &mut dst, cols, eps)?;
        Ok((dst, rows, cols))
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
    device.normalize(&extremes.slice(..), &mut rows.slice_mut(..), 2, EPS)?;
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
    // A bad final binding must fail before the first product touches scratch.
    let (first, rest) = slots.split_first_mut().unwrap();
    let err = device
        .submit(
            &first.0,
            &w,
            &c,
            &mut scratch,
            &mut normalized,
            &mut rest[0].2,
        )
        .unwrap_err();
    assert_eq!(err.to_string(), "invalid scoring buffers or batch");
    assert_eq!(stream.clone_dtoh(&scratch)?, vec![0.; CAPACITY * H]);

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
