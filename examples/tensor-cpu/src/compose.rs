//! Private experiment: destinations are chosen before the expression runs.
use super::EPS;

pub(crate) trait Ops {
    type View<'a>;
    type Dest;
    type Value;
    type Error: From<String>;

    fn shape(view: &Self::View<'_>) -> (usize, usize);

    fn view(value: &Self::Value) -> Self::View<'_>;
    fn mm(
        &self,
        left: Self::View<'_>,
        right: Self::View<'_>,
        dst: Self::Dest,
    ) -> Result<Self::Value, Self::Error>;
    fn normalize_l2(
        &self,
        x: Self::Value,
        eps: f32,
        dst: Self::Dest,
    ) -> Result<Self::Value, Self::Error>;
}

pub(crate) fn score<O: Ops>(
    ops: O,
    features: O::View<'_>,
    weights: O::View<'_>,
    candidates_t: O::View<'_>,
    [projection, rows, result]: [O::Dest; 3],
) -> Result<O::Value, O::Error> {
    let q = project(&ops, features, weights, &candidates_t, [projection, rows])?;
    ops.mm(O::view(&q), candidates_t, result)
}

pub(crate) fn project<O: Ops>(
    ops: &O,
    features: O::View<'_>,
    weights: O::View<'_>,
    candidates_t: &O::View<'_>,
    [projection, rows]: [O::Dest; 2],
) -> Result<O::Value, O::Error> {
    let x = O::shape(&features);
    let w = O::shape(&weights);
    let c = O::shape(candidates_t);
    if [x.0, x.1, w.1, c.1].contains(&0) || x.1 != w.0 || w.1 != c.0 {
        return Err(format!(
            "scores: expected nonempty [B,D] × [D,H] × [H,N], got {x:?} × {w:?} × {c:?}"
        )
        .into());
    }
    let p = ops.mm(features, weights, projection)?;
    ops.normalize_l2(p, EPS, rows)
}
