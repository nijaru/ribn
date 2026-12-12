//! Coupled replay from the first recurrent and first attention projection.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::{
    experts::{Branches, Hidden, Mixer, Router, combine, inject, route},
    projections::{AttentionProjections, GdnProjections},
    shard::Shard,
};
use std::path::PathBuf;

fn words<T, const N: usize>(bytes: &[u8], parse: fn([u8; N]) -> T) -> Vec<T> {
    let (words, rest) = bytes.as_chunks();
    assert!(rest.is_empty());
    words.iter().copied().map(parse).collect()
}
fn rows<T, const N: usize>(data: &[T]) -> &[[T; N]] {
    let (r, tail) = data.as_chunks();
    assert!(tail.is_empty());
    r
}
fn fixed<T, const N: usize>(data: &[T]) -> &[T; N] {
    data.try_into().unwrap()
}
fn relative(a: &[u16], b: &[u16]) -> f64 {
    relative_f32(a.iter().copied().map(bf), b.iter().copied().map(bf))
}
fn relative_f32(
    a: impl ExactSizeIterator<Item = f32>,
    b: impl ExactSizeIterator<Item = f32>,
) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff = 0.;
    let mut power = 0.;
    for (x, y) in a.zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        assert!(x.is_finite() && y.is_finite());
        diff += (x - y).powi(2);
        power += y * y;
    }
    (diff / power).sqrt()
}

#[test]
#[ignore = "requires Seppia two-pass capture and verified UD-IQ4_XS first shard"]
fn coupled_experts() {
    replay(false);
}

#[test]
#[ignore = "requires emitted Rust heads and verified UD-IQ4_XS first shard"]
fn native_output_to_experts() {
    replay(true);
}

#[test]
#[ignore = "requires Seppia decode capture and verified UD-IQ4_XS first shard"]
fn native_inputs() {
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let gdn = GdnProjections::load(&mut shard, 0).unwrap();
    let attention = AttentionProjections::load(&mut shard, 3).unwrap();
    for layer in [0, 3] {
        let mixer = Mixer::attention(&mut shard, layer).unwrap();
        for pos in 2050..=2053 {
            let read = |name: &str| {
                words(
                    &std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap(),
                    u16::from_le_bytes,
                )
            };
            let check = |name: &str, v: &[u16]| {
                let err = relative(v, &read(name));
                eprintln!("{layer}/{pos} {name} relative L2 {err:e}");
                assert!(err < 0.01);
            };
            let (x, _) = mixer
                .mix(fixed(rows(&read(&format!("{layer}-before")))))
                .unwrap();
            check(&format!("{layer}-attn-input"), &x);
            if layer == 0 {
                let rows = gdn.input(&x).unwrap();
                let input = rows.input();
                check("x", input.qkv);
                check("z", input.z.as_flattened());
                check("b", input.b);
                check("a", input.a);
            } else {
                let rows = attention.input(&x).unwrap();
                let input = rows.input();
                check("qg", input.query_gate.as_flattened());
                check("k", input.key.as_flattened());
                check("v", input.value.as_flattened());
                check("iq", input.index_query.as_flattened());
                check("ik", input.index_key);
            }
        }
    }
}

fn replay(native: bool) {
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut weights = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let projections = native.then(|| {
        (
            GdnProjections::load(&mut weights, 0).unwrap(),
            AttentionProjections::load(&mut weights, 3).unwrap(),
        )
    });
    let mut ok = true;
    for (layer, source) in [(0, "gated"), (3, "attention")] {
        let router = Router::load(&mut weights, layer).unwrap();
        let shared = weights.expert(layer, None).unwrap();
        let hc = Mixer::feed_forward(&mut weights, layer).unwrap();
        for pos in 2050..=2053 {
            let file = |name: &str| std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap();
            let capture = |name: &str| file(&format!("{layer}-{name}"));
            let read = |name: &str| words(&capture(name), u16::from_le_bytes);
            let floats = |name: &str| words(&capture(name), f32::from_le_bytes);
            let ids = words(&capture("ids"), u32::from_le_bytes);
            let reference = floats("weights");
            assert_eq!(reference.len(), 8);
            assert!(reference.iter().all(|v| v.is_finite()));
            let dispatch = |x: &Hidden| router.dispatch(x).unwrap();
            let check = |routes: &[(usize, f32); 8]| {
                assert!(routes.iter().all(|p| p.1.is_finite()));
                let same = routes.iter().map(|p| p.0 as u32).eq(ids.iter().copied());
                let err = routes
                    .iter()
                    .zip(&reference)
                    .map(|(p, w)| (p.1 - w).abs())
                    .fold(0f32, f32::max);
                (same, err)
            };
            let matched = dispatch(fixed(&read("mixed")));
            let (same, router_error) = check(matched.experts());
            assert_eq!(bits(matched.shared_logit()), read("shared-logit")[0]);
            let mut state: Branches = *fixed(rows(&read("before")));
            let projection = if let Some((gdn, attention)) = &projections {
                let heads = words(&file(&format!("rust-{source}")), u16::from_le_bytes);
                if layer == 0 {
                    gdn.output(fixed(rows(&heads))).unwrap()
                } else {
                    attention.output(fixed(rows(&heads))).unwrap()
                }
            } else {
                assert_eq!(capture("projection"), file(&format!("{source}-project")));
                *fixed(&words(
                    &file(&format!("{source}-project-rust")),
                    u16::from_le_bytes,
                ))
            };
            let output_error = relative(&projection, &read("projection"));
            eprintln!("{layer}/{pos} projection relative L2 {output_error:e}");
            ok &= output_error < 0.01;
            inject(&mut state, &projection, *fixed(&floats("attn-inject")));
            let residual = relative(state.as_flattened(), &read("residual"));
            let (mixed, add) = hc.mix(&state).unwrap();
            let mixing = relative(&mixed, &read("mixed"));
            let routing = dispatch(&mixed);
            let (ordered, delta) = check(routing.experts());
            if !ordered {
                eprintln!("expected {ids:?} got {:?}", routing.experts());
            }
            let update = combine(&mixed, &routing, &shared, |id| {
                weights.expert(layer, Some(id))
            })
            .unwrap();
            let shared_weight = 1. / (1. + (-bf(read("shared-logit")[0])).exp());
            let expected: Vec<_> = floats("routed")
                .iter()
                .zip(read("shared"))
                .map(|(&a, b)| bits(shared_weight.mul_add(bf(b), a)))
                .collect();
            let moe = relative(&update, &expected);
            inject(&mut state, &update, add);
            let after = relative(state.as_flattened(), &read("after"));
            eprintln!(
                "{layer}/{pos} control={same}:{router_error:.3e} residual={residual:.3e} mix={mixing:.3e} ranks={ordered}:{delta:.3e} update={moe:.3e} after={after:.3e}"
            );
            ok &= same
                && router_error < 1e-5
                && residual < 0.01
                && mixing < 0.01
                && ordered
                && delta < 0.01
                && moe < 0.02
                && after < 0.01;
        }
    }
    assert!(ok);
}

#[test]
fn tied_experts_are_stable_and_shared_gate_is_separate() {
    let mut router = vec![[0; 2048]; 256];
    let mut x = [0; 2048];
    x[0] = bits(1.);
    let result = route(&x, fixed(&router), &x).unwrap();
    assert_eq!(result.shared_logit().to_bits(), 1f32.to_bits());
    for (i, (id, w)) in result.experts().iter().copied().enumerate() {
        assert_eq!(id, i);
        assert_eq!(w.to_bits(), 0.125f32.to_bits());
    }
    router[255][0] = bits(f32::NAN);
    assert!(route(&x, fixed(&router), &x).is_err());
}

// Each position starts from the live block-3 branches. Both histories
// advance across positions, and block 4 sees only Rust's block-3 output.
#[test]
#[ignore = "requires consecutive block capture and pinned first shard"]
fn consecutive_blocks() {
    use ribn_models::arch::qwen4::decode::{AttentionHistory, Matrix, recurrent};
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let read = |pos: usize, name: &str| std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap();
    let floats = |name: &str| words(&read(2050, name), f32::from_le_bytes);
    let kv = |name: &str| rows::<_, 2>(rows::<_, 256>(&read(2050, name)))[..2050].to_vec();
    let mut cache = AttentionHistory::restore(
        kv("kc"),
        kv("vc"),
        rows(&read(2050, "pool")).to_vec(),
        &rows(&floats("tail"))[..2],
    )
    .unwrap();
    let mut history = rows::<_, 8192>(&floats("4-history")).to_vec();
    let mut carry: Vec<Matrix> = rows(rows::<_, 128>(&floats("4-state"))).to_vec();
    let attention = AttentionProjections::load(&mut shard, 3).unwrap();
    let gdn = GdnProjections::load(&mut shard, 4).unwrap();
    let blocks = [3, 4].map(|i| {
        (
            Mixer::attention(&mut shard, i).unwrap(),
            Mixer::feed_forward(&mut shard, i).unwrap(),
            Router::load(&mut shard, i).unwrap(),
            shard.expert(i, None).unwrap(),
        )
    });
    let mut ok = true;
    for pos in 2050..=2053 {
        let row = |n: &str| words(&read(pos, n), u16::from_le_bytes);
        assert_eq!(row("3-after"), row("4-before"));
        let mut state: Branches = *fixed(rows(&row("3-before")));
        for (layer, (attn, ffn, router, shared)) in [3, 4].into_iter().zip(&blocks) {
            let (x, coeff) = attn.mix(&state).unwrap();
            let input_err = relative(&x, &row(&format!("{layer}-attn-input")));
            let projected = if layer == 3 {
                let mut heads = [[0; 256]; 16];
                let selected = cache
                    .step(
                        &attention.weights(),
                        &attention.input(&x).unwrap().input(),
                        &mut heads,
                    )
                    .unwrap();
                let (key, value) = cache.last_kv().unwrap();
                assert_eq!(key.as_flattened(), &read(pos, "kc")[pos * 512..]);
                assert_eq!(value.as_flattened(), &read(pos, "vc")[pos * 512..]);
                assert_eq!(cache.pool().as_flattened(), read(pos, "pool"));
                let ids = words(&read(pos, "blocks"), u32::from_le_bytes);
                let diff = selected
                    .iter()
                    .map(|&v| v as u32)
                    .zip(&ids)
                    .filter(|(a, b)| a != *b)
                    .count();
                let missing = selected
                    .iter()
                    .filter(|&&i| !ids.contains(&(i as u32)))
                    .count();
                eprintln!("{pos} block ranks differ: {diff}, replacements: {missing}");
                ok &= diff == 0 && selected.len() == ids.len();
                attention.output(&heads).unwrap()
            } else {
                let mut heads = [[0; 128]; 32];
                recurrent(
                    &gdn.weights(),
                    &gdn.input(&x).unwrap().input(),
                    history.as_mut_slice().try_into().unwrap(),
                    carry.as_mut_slice().try_into().unwrap(),
                    &mut [[0; 128]; 64],
                    &mut heads,
                );
                let error = relative_f32(
                    carry.as_flattened().as_flattened().iter().copied(),
                    words(&read(pos, "4-carry"), f32::from_le_bytes).into_iter(),
                );
                eprintln!("{pos} carry relative L2 {error:e}");
                ok &= error < 1e-4;
                gdn.output(&heads).unwrap()
            };
            let proj_err = relative(&projected, &row(&format!("{layer}-projection")));
            inject(&mut state, &projected, coeff);
            let (mixed, add) = ffn.mix(&state).unwrap();
            let routing = router.dispatch(&mixed).unwrap();
            let expected = words(&read(pos, &format!("{layer}-ids")), u32::from_le_bytes);
            let same = routing.experts().iter().map(|p| p.0 as u32).eq(expected);
            let update =
                combine(&mixed, &routing, shared, |id| shard.expert(layer, Some(id))).unwrap();
            inject(&mut state, &update, add);
            let after = relative(state.as_flattened(), &row(&format!("{layer}-after")));
            eprintln!(
                "{layer}/{pos}: input {input_err:e}, projected {proj_err:e}, ids {same}, after {after:e}"
            );
            ok &= same && input_err < 0.01 && proj_err < 0.01 && after < 0.01;
            assert!(
                state.as_flattened() == row(&format!("{layer}-after")),
                "{layer}/{pos} residual bytes changed"
            );
        }
    }
    assert!(ok);
}
