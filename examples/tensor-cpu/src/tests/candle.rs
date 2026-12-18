use candle_core::{DType, Result, Tensor};

use crate::EPS;

/// Score projected features [B,D] against transposed unit candidates [H,N].
pub(super) fn scores(x: &Tensor, w: &Tensor, candidates_t: &Tensor) -> Result<Tensor> {
    for (name, tensor) in [
        ("features", x),
        ("weights", w),
        ("candidates_t", candidates_t),
    ] {
        if tensor.rank() != 2 || tensor.dtype() != DType::F32 || tensor.dims().contains(&0) {
            candle_core::bail!(
                "{name}: expected a nonempty FP32 matrix, got {:?} {:?}",
                tensor.dtype(),
                tensor.dims()
            );
        }
    }
    if x.dim(1)? != w.dim(0)? || w.dim(1)? != candidates_t.dim(0)? {
        candle_core::bail!(
            "scores: expected [B,D] × [D,H] × [H,N], got {:?} × {:?} × {:?}",
            x.dims(),
            w.dims(),
            candidates_t.dims()
        );
    }
    let p = x.matmul(w)?;
    // Divide numerator and denominator by the same row scale before squaring.
    // Even the norm of a finite FP32 row can exceed the FP32 range.
    let scale = p.abs()?.max_keepdim(1)?.maximum(EPS)?;
    let scaled = p.broadcast_div(&scale)?;
    let norm = scaled.sqr()?.sum_keepdim(1)?.sqrt()?;
    let floor = (EPS as f64 / &scale)?;
    scaled
        .broadcast_div(&norm.maximum(&floor)?)?
        .matmul(candidates_t)
}
