use ndarray::array;
use ribn_tensor_cpu_example::{best_matches, scores};

fn main() -> Result<(), String> {
    let weights = array![[1., 0.], [0., 1.], [1., -1.]];
    let candidates_t = array![[1., 0.], [0., 1.], [-1., 0.]].reversed_axes();
    let first = array![[3., 4., 0.], [0., 0., 0.]];
    let second = array![[0., 0., 1.]];
    let a = scores(first.view(), weights.view(), candidates_t.view())?;
    let b = scores(second.view(), weights.view(), candidates_t.view())?;
    let best = best_matches(first.view(), weights.view(), candidates_t.view(), 2)?;
    println!("{a}\n{b}\nbest in first batch: {best:?}");
    Ok(())
}
