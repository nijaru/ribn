//! Standalone authoring experiment. No model loader, scheduler or device runtime required.
mod compose;

use compose::Ops;
use ndarray::{Array2, ArrayView2};

const EPS: f32 = 1e-12;

/// Score projected features [B,D] against transposed unit candidates [H,N].
pub fn scores(
    x: ArrayView2<'_, f32>,
    weights: ArrayView2<'_, f32>,
    candidates_t: ArrayView2<'_, f32>,
) -> Result<Array2<f32>, String> {
    compose::score(Cpu, x, weights, candidates_t, [(); 3])
}

struct Cpu;

impl Ops for Cpu {
    type View<'a> = ArrayView2<'a, f32>;
    type Dest = ();
    type Value = Array2<f32>;
    type Error = String;

    fn shape(view: &Self::View<'_>) -> (usize, usize) {
        view.dim()
    }

    fn view(value: &Self::Value) -> Self::View<'_> {
        value.view()
    }

    fn mm(
        &self,
        left: Self::View<'_>,
        right: Self::View<'_>,
        (): (),
    ) -> Result<Self::Value, String> {
        Ok(left.dot(&right))
    }

    fn normalize_l2(
        &self,
        mut projected: Self::Value,
        eps: f32,
        (): (),
    ) -> Result<Self::Value, String> {
        for mut row in projected.rows_mut() {
            // Scale both sides of p / max(norm(p), eps). Neither p² nor norm(p)
            // needs to fit FP32, and no additional matrix is materialized.
            let scale = row.iter().fold(eps, |s, v| s.max(v.abs()));
            row /= scale;
            let denominator = row.dot(&row).sqrt().max(eps / scale);
            row /= denominator;
        }
        Ok(projected)
    }
}

/// Highest score per input row, with ties resolved by lowest candidate index.
/// Supply the same inputs as [`scores`]. Only the projection and one tile of
/// scores are materialized, regardless of the number of candidates. Reduction
/// order can vary with tile size; near ties need not be bitwise reproducible.
pub fn best_matches(
    x: ArrayView2<'_, f32>,
    weights: ArrayView2<'_, f32>,
    candidates_t: ArrayView2<'_, f32>,
    tile_width: usize,
) -> Result<Vec<(usize, f32)>, String> {
    use ndarray::{Axis, linalg::general_mat_mul, s};

    if tile_width == 0 {
        return Err("best_matches: tile width must be positive".into());
    }
    let projected = compose::project(&Cpu, x, weights, &candidates_t, [(); 2])?;
    let width = tile_width.min(candidates_t.ncols());
    let mut tile = Array2::zeros((projected.nrows(), width));
    let mut best = vec![(0, f32::NEG_INFINITY); projected.nrows()];
    for (chunk, candidates) in candidates_t.axis_chunks_iter(Axis(1), width).enumerate() {
        let mut out = tile.slice_mut(s![.., ..candidates.ncols()]);
        general_mat_mul(1., &projected, &candidates, 0., &mut out);
        for (row, winner) in out.rows().into_iter().zip(&mut best) {
            for (i, &score) in row.iter().enumerate() {
                if !score.is_finite() {
                    return Err("best_matches: non-finite score".into());
                }
                if score > winner.1 {
                    *winner = (chunk * width + i, score);
                }
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests;
