mod compose;

use compose::Ops;
use ndarray::{Array2, ArrayView2, array};

const EPS: f32 = 1e-12;

/// Score projected features [B,D] against transposed unit candidates [H,N].
fn scores(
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

fn main() -> Result<(), String> {
    let weights = array![[1., 0.], [0., 1.], [1., -1.]];
    let candidates_t = array![[1., 0.], [0., 1.], [-1., 0.]].reversed_axes();
    let first = array![[3., 4., 0.], [0., 0., 0.]];
    let second = array![[0., 0., 1.]];
    let a = scores(first.view(), weights.view(), candidates_t.view())?;
    let b = scores(second.view(), weights.view(), candidates_t.view())?;
    println!("{a}\n{b}");
    Ok(())
}

#[cfg(test)]
mod tests;
