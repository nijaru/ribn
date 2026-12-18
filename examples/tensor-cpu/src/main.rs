use ndarray::{Array2, ArrayView2, array};

const EPS: f32 = 1e-12;

/// Score projected features [B,D] against transposed unit candidates [H,N].
fn scores(
    x: ArrayView2<'_, f32>,
    weights: ArrayView2<'_, f32>,
    candidates_t: ArrayView2<'_, f32>,
) -> Result<Array2<f32>, String> {
    if x.is_empty()
        || weights.is_empty()
        || candidates_t.is_empty()
        || x.ncols() != weights.nrows()
        || weights.ncols() != candidates_t.nrows()
    {
        return Err(format!(
            "scores: expected nonempty [B,D] × [D,H] × [H,N], got {:?} × {:?} × {:?}",
            x.dim(),
            weights.dim(),
            candidates_t.dim()
        ));
    }
    let mut projected = x.dot(&weights);
    for mut row in projected.rows_mut() {
        // Scale both sides of p / max(norm(p), EPS). Neither p² nor norm(p)
        // needs to fit FP32, and no additional matrix is materialized.
        let scale = row.iter().fold(EPS, |s, v| s.max(v.abs()));
        row /= scale;
        let denominator = row.dot(&row).sqrt().max(EPS / scale);
        row /= denominator;
    }
    Ok(projected.dot(&candidates_t))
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
