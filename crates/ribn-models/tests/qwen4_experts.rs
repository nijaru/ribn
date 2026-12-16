//! Replay isolated projections and consecutive blocks against the same decode histories.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::{
    Math, Pointwise,
    experts::{Branches, Hidden, Mixer, OutputHead, Router, combine, inject, route},
    projections::{AttentionProjections, GdnProjections},
    shard::Shard,
};
use std::path::PathBuf;

fn words<T, const N: usize>(bytes: &[u8], parse: fn([u8; N]) -> T) -> Vec<T> {
    let (words, rest) = bytes.as_chunks();
    assert_eq!(rest.len(), 0);
    words.iter().copied().map(parse).collect()
}
fn rows<T, const N: usize>(data: &[T]) -> &[[T; N]] {
    let (r, tail) = data.as_chunks();
    assert_eq!(tail.len(), 0);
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
            let dispatch = |x: &Hidden| router.dispatch(x, &mut Pointwise::host).unwrap();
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
            let update = combine(&mixed, &routing, &shared, &mut Pointwise::host, |id| {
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
    let result = route(&x, fixed(&router), &x, &mut Pointwise::host).unwrap();
    assert_eq!(result.shared_logit().to_bits(), 1f32.to_bits());
    for (i, (id, w)) in result.experts().iter().copied().enumerate() {
        assert_eq!(id, i);
        assert_eq!(w.to_bits(), 0.125f32.to_bits());
    }
    router[255][0] = bits(f32::NAN);
    assert!(route(&x, fixed(&router), &x, &mut Pointwise::host).is_err());
}

// Each position starts from the live block-3 branches. Both histories
// advance across positions, and block 4 sees only Rust's block-3 output.
#[test]
#[ignore = "requires consecutive block capture and pinned first shard"]
fn consecutive_blocks() {
    replay_blocks(3, 5, Replay::Host, &mut Pointwise::host);
}
#[test]
#[ignore = "requires eight-block capture and both verified shards"]
fn from_tokens() {
    replay_blocks(0, 8, Replay::Host, &mut Pointwise::host);
}

#[test]
#[ignore = "requires RIBN_FULL capture and both verified shards"]
fn token_to_logits() {
    replay_blocks(0, 40, Replay::Host, &mut Pointwise::host);
}

// Keep the device control separate: the host gate must never pick it up
// from the environment. The helper receives only Rust-computed operands.
#[test]
#[ignore = "requires full capture, both shards and the CUDA pointwise probe"]
fn cuda_pointwise_token_to_logits() {
    cuda_replay(Replay::Restored);
}

#[test]
#[ignore = "requires --cold capture, both shards and the CUDA pointwise probe"]
fn cuda_cold_token_to_logits() {
    cuda_replay(Replay::Cold);
}

#[derive(Clone, Copy, PartialEq)]
enum Replay {
    Host,
    Restored,
    Cold,
}

fn cuda_replay(mode: Replay) {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    let mut child = Command::new(std::env::var_os("RIBN_QWEN4_POINTWISE").unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut bytes = Vec::new();
    replay_blocks(0, 40, mode, &mut |op, row| {
        let tag = match op {
            Pointwise::Sigmoid => 0u32,
            Pointwise::Silu => 1,
            Pointwise::Rsqrt => 2,
            Pointwise::Exp2 => 3,
            Pointwise::Exp => 4,
            Pointwise::Softplus => 5,
            Pointwise::Sin => 6,
            Pointwise::Cos => 7,
            Pointwise::FastRecip => 8,
        };
        bytes.clear();
        bytes.extend(tag.to_le_bytes());
        bytes.extend(u32::try_from(row.len()).unwrap().to_le_bytes());
        bytes.extend(row.iter().flat_map(|x| x.to_le_bytes()));
        input.write_all(&bytes).unwrap();
        let data = &mut bytes[8..];
        output.read_exact(data).unwrap();
        for (dst, chunk) in row.iter_mut().zip(data.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
            assert!(dst.is_finite());
        }
    });
    drop(input);
    assert!(child.wait().unwrap().success());
}

// Continue on the same teacher-forced tokens after numerical failures so
// the gate reports final drift. Never substitute a captured row.
#[derive(Default)]
struct Checks {
    exact: bool,
    failures: Vec<String>,
}
impl Checks {
    fn require(&mut self, ok: bool, location: impl std::fmt::Display) {
        if !ok {
            self.failures.push(location.to_string());
        }
    }
    fn routing(
        &mut self,
        layer: usize,
        pos: usize,
        experts: &[(usize, f32); 8],
        read: impl Fn(usize, &str) -> Vec<u8>,
    ) -> bool {
        if self.exact {
            let weights = words(&read(pos, &format!("{layer}-weights")), f32::from_le_bytes);
            self.require(
                experts.iter().map(|p| p.1).eq(weights),
                format_args!("{layer}/{pos} routing weights"),
            );
        }
        let expected = words(&read(pos, &format!("{layer}-ids")), u32::from_le_bytes);
        experts.iter().map(|p| p.0 as u32).eq(expected)
    }
    fn finish(self) {
        if let Some(first) = self.failures.first() {
            panic!(
                "{} replay checks failed; first: {first}",
                self.failures.len()
            );
        }
    }
}

fn top_eight(x: &[f32]) -> [usize; 8] {
    let mut ids: Vec<_> = (0..x.len()).collect();
    ids.select_nth_unstable_by(8, |&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    ids[..8].sort_unstable_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    ids[..8].try_into().unwrap()
}

// Independent dequantization and float64 products; see qwen4-qualification.md.
#[test]
#[ignore = "requires the pinned first shard"]
fn packed_output_head() {
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let head = OutputHead::load(&mut shard).unwrap();
    let mut state = [[0; 2048]; 4];
    for (i, v) in state.as_flattened_mut().iter_mut().enumerate() {
        *v = bits(((i * 17 % 253) as f32 - 126.) * ((i / 32 % 19 + 1) as f32) / 512.);
    }
    let logits = head.logits(&head.mix(&state).unwrap()).unwrap();
    assert_eq!(logits.len(), 248_320);
    assert_eq!(
        top_eight(&logits),
        [
            17_181, 40_712, 147_739, 48_746, 60_132, 146_383, 36_304, 44_413
        ]
    );
    for (i, want) in [
        (0, 0.051_144_35),
        (1, -0.741_423_6),
        (257, -0.865_569_1),
        (12345, -0.137_547_72),
        (248_319, 0.408_498_56),
    ] {
        assert_eq!(logits[i].to_bits(), bf(bits(want)).to_bits());
    }
}

#[test]
#[ignore = "requires RIBN_FULL capture and verified first shard"]
fn captured_output_head() {
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let head = OutputHead::load(&mut shard).unwrap();
    let read = |pos: usize, name: &str| std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap();
    for pos in 2050..=2053 {
        let branches = words(&read(pos, "39-after"), u16::from_le_bytes);
        let mut checks = Checks::default();
        check_head(
            &head,
            fixed(rows(&branches)),
            pos,
            read,
            &mut checks,
            &mut Pointwise::host,
        );
        checks.finish();
    }
}

fn check_head(
    head: &OutputHead,
    state: &Branches,
    pos: usize,
    read: impl Fn(usize, &str) -> Vec<u8>,
    checks: &mut Checks,
    math: &mut Math<'_>,
) {
    let hidden = head.mix_with(state, math).unwrap();
    let reference = words(&read(pos, "head-mixed"), u16::from_le_bytes);
    let mixed_error = relative(&hidden, &reference);
    let expected = words(&read(pos, "logits"), f32::from_le_bytes);
    assert_eq!(expected.len(), 248_320);
    for (label, x) in [("isolated", fixed(&reference)), ("propagated", &hidden)] {
        let logits = head.logits(x).unwrap();
        let error = relative_f32(logits.iter().copied(), expected.iter().copied());
        let max = logits
            .iter()
            .zip(&expected)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        eprintln!("{pos} {label}: mixed {mixed_error:e}, logits {error:e}, max {max:e}");
        let top = top_eight(&logits);
        let wanted = top_eight(&expected);
        eprintln!("{pos} {label}: {top:?} vs {wanted:?}");
        checks.require(
            error < 1e-3 && max < 0.01 && top == wanted && (!checks.exact || logits == expected),
            format_args!("{pos} {label} logits"),
        );
    }
    checks.require(
        mixed_error < 0.01 && (!checks.exact || hidden.as_slice() == reference),
        format_args!("{pos} output mixer"),
    );
}

fn load_attention(
    shard: &mut Shard,
    layer: usize,
    initial: Option<impl Fn(usize, &str) -> Vec<u8>>,
) -> (AttentionProjections, AttentionHistory) {
    let weights = AttentionProjections::load(shard, layer).unwrap();
    let Some(sparse_read) = initial else {
        return (weights, AttentionHistory::default());
    };
    let kv = |name: &str| rows::<_, 2>(rows::<_, 256>(&sparse_read(2050, name)))[..2050].to_vec();
    let cache = AttentionHistory::restore(
        kv("kc"),
        kv("vc"),
        rows(&sparse_read(2050, "pool")).to_vec(),
        &rows(&words(&sparse_read(2050, "tail"), f32::from_le_bytes))[..2],
    )
    .unwrap();
    (weights, cache)
}

fn sparse_step(
    cache: &mut ribn_models::arch::qwen4::decode::AttentionHistory,
    attention: &AttentionProjections,
    x: &Hidden,
    pos: usize,
    read: impl Fn(usize, &str) -> Vec<u8>,
    checks: &mut Checks,
    math: &mut Math<'_>,
) -> Hidden {
    let mut heads = [[0; 256]; 16];
    let selected = cache
        .step(
            &attention.weights(),
            &attention.input(x).unwrap().input(),
            &mut heads,
            math,
        )
        .unwrap();
    if checks.exact {
        checks.require(
            heads.as_flattened() == words(&read(pos, "attention"), u16::from_le_bytes),
            format_args!("{pos} sparse heads"),
        );
    }
    let (key, value) = cache.last_kv().unwrap();
    checks.require(
        key.as_flattened() == &read(pos, "kc")[pos * 512..]
            && value.as_flattened() == &read(pos, "vc")[pos * 512..]
            && if pos < 3 {
                cache.pool().is_empty()
            } else {
                cache.pool().as_flattened() == read(pos, "pool")
            },
        format_args!("{pos} sparse cache"),
    );
    // Dense decode doesn't run the sparse selector.
    if pos < 2048 {
        assert!(selected.into_iter().eq(0..(pos + 1) / 4));
        return attention.output(&heads).unwrap();
    }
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
    assert_eq!(selected.len(), ids.len());
    checks.require(diff == 0, format_args!("{pos} sparse ranks"));
    attention.output(&heads).unwrap()
}

fn token(i: usize) -> u32 {
    (100 + (i * 197 + i / 19) % 30000) as u32
}

use ribn_models::arch::qwen4::{
    PleHistory,
    ple::{Ple, PleState},
};
fn load_ple(shard: &mut Shard, history: Option<Vec<f32>>) -> (Ple, ribn_core::HostTable, PleState) {
    let table = ribn_core::HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
    .unwrap();
    let Some(history) = history else {
        return (Ple::load(shard).unwrap(), table, PleState::default());
    };
    let mut tokens = PleHistory::default();
    for i in 0..2050 {
        tokens.push(token(i)).unwrap();
    }
    let history = PleState::restore(tokens, rows(&history).to_vec()).unwrap();
    (Ple::load(shard).unwrap(), table, history)
}

use ribn_models::arch::qwen4::decode::{AttentionHistory, Matrix, recurrent};

struct GdnReplay {
    gdn: GdnProjections,
    history: Vec<[f32; 8192]>,
    carry: Vec<Matrix>,
    prefix: String,
}
impl GdnReplay {
    fn load(shard: &mut Shard, i: usize, initial: Option<impl Fn(&str) -> Vec<f32>>) -> Self {
        let prefix = if i == 0 {
            String::new()
        } else {
            format!("{i}-")
        };
        let (history, carry) = match initial {
            Some(floats) => (
                rows(&floats(&format!("{prefix}history"))).to_vec(),
                rows(rows::<_, 128>(&floats(&format!("{prefix}state")))).to_vec(),
            ),
            None => (
                (0..3).map(|_| std::array::from_fn(|_| 0.)).collect(),
                (0..32)
                    .map(|_| std::array::from_fn(|_| [0.; 128]))
                    .collect(),
            ),
        };
        Self {
            gdn: GdnProjections::load(shard, i).unwrap(),
            history,
            carry,
            prefix,
        }
    }
    fn step(
        &mut self,
        x: &Hidden,
        pos: usize,
        read: impl Fn(usize, &str) -> Vec<u8>,
        checks: &mut Checks,
        math: &mut Math<'_>,
    ) -> Hidden {
        let Self {
            gdn,
            history,
            carry,
            prefix,
        } = self;
        let mut heads = [[0; 128]; 32];
        recurrent(
            &gdn.weights(),
            &gdn.input(x).unwrap().input(),
            history.as_mut_slice().try_into().unwrap(),
            carry.as_mut_slice().try_into().unwrap(),
            &mut [[0; 128]; 64],
            &mut heads,
            math,
        );
        if checks.exact {
            checks.require(
                heads.as_flattened()
                    == words(&read(pos, &format!("{prefix}gated")), u16::from_le_bytes),
                format_args!("{prefix}{pos} recurrent heads"),
            );
        }
        let error = relative_f32(
            carry.as_flattened().as_flattened().iter().copied(),
            words(&read(pos, &format!("{prefix}carry")), f32::from_le_bytes).into_iter(),
        );
        eprintln!("{prefix}{pos} carry relative L2 {error:e}");
        checks.require(
            error < 1e-4 && (!checks.exact || error == 0.),
            format_args!("{prefix}{pos} carry"),
        );
        gdn.output(&heads).unwrap()
    }
}
fn check_ple(
    ple: &mut (Ple, ribn_core::HostTable, PleState),
    pos: usize,
    state: &mut Branches,
    read: impl Fn(usize, &str) -> Vec<u8>,
) {
    let (weights, table, hist) = ple;
    let row = |name: &str| words(&read(pos, name), u16::from_le_bytes);
    let prior = words(&read(pos, "ple-history"), f32::from_le_bytes);
    assert!(
        hist.history()
            .as_flattened()
            .iter()
            .map(|v| v.to_bits())
            .eq(prior.iter().map(|v| v.to_bits())),
        "PLE history mismatch at {pos}"
    );
    assert!(
        state.as_flattened() == row("ple-input"),
        "PLE input mismatch at {pos}"
    );
    weights.step(table, hist, token(pos), state).unwrap();
    let expected = row("ple-normalized");
    assert!(
        hist.history()[8].iter().copied().map(bits).eq(expected),
        "PLE normalized mismatch at {pos}"
    );
}

fn initial_states(
    positions: std::ops::Range<usize>,
    start: usize,
    shard: &mut Shard,
    read: impl Fn(usize, &str) -> Vec<u8>,
) -> Vec<Branches> {
    positions
        .map(|pos| {
            if start == 0 {
                [shard.embedding(token(pos)).unwrap(); 4]
            } else {
                *fixed(rows(&words(
                    &read(pos, &format!("{start}-before")),
                    u16::from_le_bytes,
                )))
            }
        })
        .collect()
}

fn replay_blocks(start: usize, end: usize, mode: Replay, math: &mut Math<'_>) {
    let exact = mode != Replay::Host;
    let cold = mode == Replay::Cold;
    let positions = if cold { 0..5 } else { 2050..2054 };
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let read = |pos: usize, name: &str| std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap();
    let floats = |name: &str| words(&read(2050, name), f32::from_le_bytes);
    let initial = (!cold).then_some(floats);
    let mut ple =
        (start == 0).then(|| load_ple(&mut shard, initial.map(|read| read("ple-history"))));
    // Process the positions in order within each layer. Only one block's
    // matrices and history are resident; branches are never reloaded mid-pass.
    let mut states = initial_states(positions.clone(), start, &mut shard, read);
    let mut checks = Checks {
        exact,
        ..Checks::default()
    };
    for layer in start..end {
        let attn = Mixer::attention(&mut shard, layer).unwrap();
        let ffn = Mixer::feed_forward(&mut shard, layer).unwrap();
        let router = Router::load(&mut shard, layer).unwrap();
        let shared_expert = shard.expert(layer, None).unwrap();
        let sparse_read = |pos: usize, name: &str| {
            if layer == 3 {
                read(pos, name)
            } else {
                read(pos, &format!("{layer}-{name}"))
            }
        };
        let mut attention = (layer % 4 == 3)
            .then(|| load_attention(&mut shard, layer, (!cold).then_some(sparse_read)));
        let mut gdn_state = attention
            .is_none()
            .then(|| GdnReplay::load(&mut shard, layer, initial));
        for (pos, state) in positions.clone().zip(&mut states) {
            let row = |n: &str| words(&read(pos, n), u16::from_le_bytes);
            if layer == 1 {
                check_ple(ple.as_mut().unwrap(), pos, state, read);
            }
            let before = row(&format!("{layer}-before"));
            eprintln!(
                "{layer}/{pos}: before {:e}",
                relative(state.as_flattened(), &before)
            );
            checks.require(
                state.as_flattened() == before,
                format_args!("{layer}/{pos} branch input"),
            );
            let (x, coeff) = attn.mix_with(state, math).unwrap();
            let input_err = relative(&x, &row(&format!("{layer}-attn-input")));
            let projected = if let Some((weights, cache)) = &mut attention {
                sparse_step(cache, weights, &x, pos, sparse_read, &mut checks, math)
            } else {
                gdn_state
                    .as_mut()
                    .unwrap()
                    .step(&x, pos, read, &mut checks, math)
            };
            let proj_err = relative(&projected, &row(&format!("{layer}-projection")));
            inject(state, &projected, coeff);
            let residual_err = relative(state.as_flattened(), &row(&format!("{layer}-residual")));
            let (mixed, add) = ffn.mix_with(state, math).unwrap();
            let mix_err = relative(&mixed, &row(&format!("{layer}-mixed")));
            let routing = router.dispatch(&mixed, math).unwrap();
            let same = checks.routing(layer, pos, routing.experts(), read);
            let update = combine(&mixed, &routing, &shared_expert, math, |id| {
                shard.expert(layer, Some(id))
            })
            .unwrap();
            inject(state, &update, add);
            let expected_after = row(&format!("{layer}-after"));
            let after = relative(state.as_flattened(), &expected_after);
            eprintln!(
                "{layer}/{pos}: input {input_err:e}, projected {proj_err:e}, residual {residual_err:e}, mixed {mix_err:e}, ids {same}, after {after:e}"
            );
            if exact {
                checks.require(
                    [input_err, proj_err, residual_err, mix_err]
                        .iter()
                        .all(|&e| e == 0.),
                    format_args!("{layer}/{pos} mixer or projection"),
                );
            }
            checks.require(
                same && input_err < 0.01 && proj_err < 0.01 && after < 0.01,
                format_args!("{layer}/{pos} routing or projection"),
            );
            checks.require(
                state.as_flattened() == expected_after,
                format_args!("{layer}/{pos} residual bytes"),
            );
        }
    }
    if end == 40 {
        let head = OutputHead::load(&mut shard).unwrap();
        for (pos, state) in positions.zip(&states) {
            check_head(&head, state, pos, read, &mut checks, math);
        }
    }
    checks.finish();
}
