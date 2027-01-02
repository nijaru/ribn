mod candle;
#[cfg(feature = "cuda")]
mod cuda;

const WEIGHTS: [[f32; 4]; 3] = [[1f32, 2., -1., 0.], [0., 1., 2., 1.], [-2., 0., 0., 3.]];
const PADDED: [[f32; 4]; 7] = [
    [99f32; 4],
    [1., 0., 0., 0.],
    [0., 1., 0., 0.],
    [0., 0., -1., 0.],
    [0., 0., 0., 1.],
    [0.5, -0.5, 0.5, -0.5],
    [-77.; 4],
];

const FIRST: [[f32; 3]; 2] = [[1f32, -2., 3.], [0.; 3]];
const SECOND: [[f32; 3]; 4] = [[2f32, 0., 0.], [1., 1., 0.], [0., 1., 3.], [-4., 2., 1.]];

const EXTREMES: [[f32; 2]; 5] = [
    [f32::MAX, f32::MAX],
    [1e20, 1e20],
    [EPS / 4., 0.],
    [0.8 * EPS, -0.8 * EPS],
    [0., 0.],
];

use super::{EPS, best_matches, scores};
use candle::scores as candle_scores;
use candle_core::{DType, Device, Result, Tensor};
use ndarray::{arr2, array, s};

// Use the original candidate rows, not a tensor readback or the view under test.
fn reference<const D: usize, const H: usize>(
    x: &[[f32; D]],
    w: &[[f32; H]; D],
    candidates: &[[f32; H]],
) -> Vec<Vec<f64>> {
    x.iter()
        .map(|row| {
            let projected = (0..H)
                .map(|j| {
                    row.iter()
                        .zip(w)
                        .map(|(&v, weights)| f64::from(v) * f64::from(weights[j]))
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let norm = projected
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(f64::from(EPS));
            candidates
                .iter()
                .map(|candidate| {
                    projected
                        .iter()
                        .zip(candidate)
                        .map(|(v, &c)| (v / norm) * f64::from(c))
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn check(actual: &ndarray::Array2<f32>, candle: &Tensor, expected: Vec<Vec<f64>>) -> Result<()> {
    assert_eq!(actual.shape(), &[expected.len(), expected[0].len()]);
    assert_eq!(candle.dims(), actual.shape());
    let candle = candle.to_vec2::<f32>()?;
    for (i, expected) in expected.iter().enumerate() {
        let row = actual.row(i);
        for (j, &want) in expected.iter().enumerate() {
            for (backend, value) in [("ndarray", row[j]), ("candle", candle[i][j])] {
                assert!(
                    (f64::from(value) - want).abs() < 1e-6,
                    "{backend} [{i},{j}]: {value} != {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn offset_transpose_and_retained_scores() -> Result<()> {
    let cpu = &Device::Cpu;
    let (w, padded) = (WEIGHTS, PADDED);
    let candidates_t = Tensor::new(&padded, cpu)?.narrow(0, 1, 5)?.t()?;
    assert_eq!(candidates_t.layout().start_offset(), 4);
    assert_eq!(candidates_t.stride(), &[1, 4]);
    let weights = Tensor::new(&w, cpu)?;
    let (first, second) = (FIRST, SECOND);
    let a = candle_scores(&Tensor::new(&first, cpu)?, &weights, &candidates_t)?;
    let b = candle_scores(&Tensor::new(&second, cpu)?, &weights, &candidates_t)?;
    let transposed = arr2(&padded).slice_move(s![1..6, ..]).reversed_axes();
    assert_eq!(transposed.strides(), &[1, 4]);
    let matrix = arr2(&w);
    let run = |x: &[[f32; 3]]| scores(arr2(x).view(), matrix.view(), transposed.view()).unwrap();
    let first_result = run(&first);
    let second_result = run(&second);
    check(&first_result, &a, reference(&first, &w, &padded[1..6]))?;
    check(&second_result, &b, reference(&second, &w, &padded[1..6]))
}

#[test]
fn normalization_preserves_tiny_rows_and_avoids_square_overflow() -> Result<()> {
    let x = EXTREMES;
    let identity = [[1f32, 0.], [0., 1.]];
    let w = Tensor::new(&identity, &Device::Cpu)?;
    let result = candle_scores(&Tensor::new(&x, &Device::Cpu)?, &w, &w.t()?)?;
    let matrix = arr2(&identity);
    let actual = scores(arr2(&x).view(), matrix.view(), matrix.t()).unwrap();
    check(&actual, &result, reference(&x, &identity, &identity))
}

#[test]
fn transpose_aliases_but_copy_is_a_snapshot() -> Result<()> {
    let base = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu)?;
    let view = base.t()?;
    let snapshot = base.copy()?.t()?;
    base.slice_set(&Tensor::new(&[[5f32, 6.]], &Device::Cpu)?, 0, 0)?;
    drop(base);
    assert_eq!(view.to_vec2::<f32>()?, [[5., 3.], [6., 4.]]);
    assert_eq!(snapshot.to_vec2::<f32>()?, [[1., 3.], [2., 4.]]);
    Ok(())
}

#[test]
fn tiled_search_matches_scalar_scores_across_batch_and_tile_sizes() {
    let candidates = arr2(&PADDED);
    let c = candidates.slice(s![1..6, ..]);
    let weights = arr2(&WEIGHTS);
    for x in [FIRST.as_slice(), SECOND.as_slice()] {
        let expected = reference(x, &WEIGHTS, &PADDED[1..6]);
        for width in [1, 2, 3, 5, usize::MAX] {
            let best = best_matches(arr2(x).view(), weights.view(), c.t(), width).unwrap();
            assert_eq!(best.len(), expected.len());
            for ((index, score), row) in best.into_iter().zip(&expected) {
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                assert_eq!(index, row.iter().position(|&s| s == max).unwrap());
                assert!((f64::from(score) - max).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn tiled_search_handles_negative_scores_ties_and_invalid_values() {
    let x = array![[1.]];
    let candidates = array![[-3., -2., -1., -1., -4.]];
    let best = |c: ndarray::ArrayView2<'_, f32>, width| best_matches(x.view(), x.view(), c, width);
    assert_eq!(best(candidates.view(), 3).unwrap(), [(2, -1.)]);
    assert!(best(candidates.view(), 0).is_err());
    assert!(best(candidates.slice(s![.., ..0]), 2).is_err());
    assert!(best(candidates.t(), 2).is_err());
    assert!(best(array![[1., f32::NAN]].view(), 1).is_err());
}

#[test]
fn invalid_inputs_are_recoverable() -> Result<()> {
    let matrix = array![[1., 2., 3.], [4., 5., 6.]];
    let v = matrix.view();
    assert!(scores(v, v, v).unwrap_err().contains("(2, 3)"));
    assert!(scores(v, matrix.t(), matrix.t()).is_err());
    assert!(scores(matrix.slice(s![..0, ..]), matrix.t(), v).is_err());

    let m = Tensor::zeros((2, 3), DType::F32, &Device::Cpu)?;
    assert!(m.transpose(0, 2).is_err());
    assert!(
        candle_scores(&m, &m, &m)
            .unwrap_err()
            .to_string()
            .contains("[2, 3]")
    );
    assert!(candle_scores(&m, &m.t()?, &m.t()?).is_err());
    for bad in [
        m.flatten_all()?,
        m.to_dtype(DType::F64)?,
        m.narrow(0, 0, 0)?,
    ] {
        assert!(
            candle_scores(&bad, &m.t()?, &m)
                .unwrap_err()
                .to_string()
                .contains("features")
        );
    }
    Ok(())
}
