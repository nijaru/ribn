//! Coupled replay from the first recurrent and first attention projection.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::experts::{Branches, Expert, Hidden, Mixer, combine, inject, route};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

struct Weights {
    file: File,
    entries: BTreeMap<String, (String, u64, usize)>,
    layer: usize,
}
impl Weights {
    fn read(&mut self, name: &str, format: &str, id: Option<usize>) -> Vec<u8> {
        let (kind, offset, len) = &self.entries[&format!("blk.{}.{name}.weight", self.layer)];
        assert_eq!(kind, format);
        let count = if id.is_some() { 256 } else { 1 };
        assert_eq!(len % count, 0);
        let size = len / count;
        let index = id.unwrap_or_default();
        assert!(index < count && size <= 3_000_000);
        self.file
            .seek(SeekFrom::Start(offset + (size * index) as u64))
            .unwrap();
        let mut data = vec![0; size];
        self.file.read_exact(&mut data).unwrap();
        data
    }
    fn floats(&mut self, name: &str) -> Vec<f32> {
        words(&self.read(name, "F32", None), f32::from_le_bytes)
    }
    fn expert(&mut self, id: Option<usize>) -> Expert {
        let (suffix, first, last) = if id.is_some() {
            ("exps", "IQ4_XS", "Q4_K")
        } else {
            ("shexp", "Q8_0", "Q8_0")
        };
        Expert {
            gate: self.read(&format!("ffn_gate_{suffix}"), first, id),
            up: self.read(&format!("ffn_up_{suffix}"), first, id),
            down: self.read(&format!("ffn_down_{suffix}"), last, id),
        }
    }
}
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
    assert_eq!(a.len(), b.len());
    let mut diff = 0.;
    let mut power = 0.;
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(bf(x)), f64::from(bf(y)));
        assert!(x.is_finite() && y.is_finite());
        diff += (x - y).powi(2);
        power += y * y;
    }
    (diff / power).sqrt()
}

#[test]
#[ignore = "requires Seppia two-pass capture and verified UD-IQ4_XS first shard"]
fn coupled_experts() {
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut weights = Weights {
        file: File::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap(),
        entries: serde_json::from_reader(File::open(dir.join("weights.json")).unwrap()).unwrap(),
        layer: 0,
    };
    let mut ok = true;
    for (layer, source) in [(0, "gated"), (3, "attention")] {
        weights.layer = layer;
        let router = weights
            .floats("ffn_gate_inp")
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>();
        let shared_gate = weights
            .floats("ffn_gate_inp_shexp")
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>();
        let shared = weights.expert(None);
        let norm = weights.floats("hc_ffn_norm");
        let hc = Mixer {
            norm: fixed(rows(&norm)),
            down_inject_q8: &weights.read("hc_ffn_down_inject", "Q8_0", None),
            up_q6: &weights.read("hc_ffn_up", "Q6_K", None),
        };
        for pos in 2050..=2053 {
            let file = |name: &str| std::fs::read(dir.join(format!("{pos}-{name}"))).unwrap();
            let capture = |name: &str| file(&format!("{layer}-{name}"));
            let read = |name: &str| words(&capture(name), u16::from_le_bytes);
            let floats = |name: &str| words(&capture(name), f32::from_le_bytes);
            let ids = words(&capture("ids"), u32::from_le_bytes);
            let reference = floats("weights");
            assert_eq!(reference.len(), 8);
            assert!(reference.iter().all(|v| v.is_finite()));
            let dispatch =
                |x: &Hidden| route(x, fixed(rows(&router)), fixed(&shared_gate)).unwrap();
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
            let projection = words(&file(&format!("{source}-project-rust")), u16::from_le_bytes);
            assert_eq!(capture("projection"), file(&format!("{source}-project")));
            inject(
                &mut state,
                fixed(&projection),
                *fixed(&floats("attn-inject")),
            );
            let residual = relative(state.as_flattened(), &read("residual"));
            let (mixed, add) = hc.mix(&state).unwrap();
            let mixing = relative(&mixed, &read("mixed"));
            let routing = dispatch(&mixed);
            let (ordered, delta) = check(routing.experts());
            if !ordered {
                eprintln!("expected {ids:?} got {:?}", routing.experts());
            }
            let update =
                combine(&mixed, &routing, &shared, |id| Ok(weights.expert(Some(id)))).unwrap();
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
