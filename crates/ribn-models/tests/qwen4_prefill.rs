//! CPU-only isolation of block zero in paired Seppia captures. The optional
//! shard-one check holds the activation fixed across down projections.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::{experts::prefill_routed, shard::Shard};
use std::path::PathBuf;

// Seppia route.cu combine_vec_top8_kernel accumulates in rank order. The
// decode Q4_K path accumulates even and odd slots separately. Keep the same
// BF16 down rows for both so only the weighting/reduction changes.
fn decode_sum(down: &[f32], weights: &[f32]) -> Vec<f32> {
    assert_eq!(weights.len(), 8);
    assert_eq!(down.len(), 8 * 2048);
    let mut sums = vec![[0f32; 2]; 2048];
    for (rank, (row, weight)) in down.as_chunks::<2048>().0.iter().zip(weights).enumerate() {
        for (acc, value) in sums.iter_mut().zip(row) {
            acc[rank % 2] += value * weight;
        }
    }
    sums.into_iter().map(|[a, b]| bf(bits(a + b))).collect()
}

#[test]
fn reduction_order_is_visible_after_bf16_rounding() {
    let mut down = vec![0.; 8 * 2048];
    down[0] = 1.;
    down[2048] = 2f32.powi(-25);
    down[4096] = -1.;
    let weights = [0.125; 8];
    let mut slots: Vec<_> = down.iter().copied().map(bits).collect();
    let prefill = |v: &[u16]| prefill_routed(v.as_chunks::<2048>().0.try_into().unwrap(), &weights);
    assert_eq!(prefill(&slots).unwrap()[0], 0);
    assert_eq!(bits(decode_sum(&down, &weights)[0]), bits(2f32.powi(-28)));
    // Four quarter-ULP contributions survive only with FP32 accumulation.
    slots[2047] = bits(8.);
    for rank in 1..=4 {
        slots[rank * 2048 + 2047] = bits(1. / 64.);
    }
    assert_eq!(prefill(&slots).unwrap()[2047], bits(1. + 1. / 128.));
    slots[7 * 2048 + 2047] = bits(f32::NAN);
    assert!(prefill(&slots).is_err());
}

struct Capture(PathBuf);
impl Capture {
    fn read<T, const N: usize>(&self, name: &str, n: usize, parse: fn([u8; N]) -> T) -> Vec<T> {
        let path = self.0.join(format!("0-{name}"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(bytes.len(), n * N, "{name}");
        bytes.as_chunks().0.iter().copied().map(parse).collect()
    }

    fn row(&self, name: &str, n: usize, fp32: bool) -> Vec<f32> {
        let row = if fp32 {
            self.read(name, n, f32::from_le_bytes)
        } else {
            self.read(name, n, |b| bf(u16::from_le_bytes(b)))
        };
        assert!(row.iter().all(|v| v.is_finite()), "{name}");
        row
    }
}

fn compare(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let changed = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max);
    eprintln!("{label}: {changed}/{} differ, max abs {max:e}", a.len());
}

struct DownControl {
    shard: Shard,
    on_prefill: Vec<f32>,
    on_decode: Vec<f32>,
    prefill_slots: Vec<[u16; 2048]>,
    prefill_exact: bool,
}

impl DownControl {
    fn open() -> Option<Self> {
        std::env::var_os("RIBN_QWEN4_SHARD").map(|path| Self {
            shard: Shard::open(path).unwrap(),
            on_prefill: Vec::new(),
            on_decode: Vec::new(),
            prefill_slots: vec![[0; 2048]; 8],
            prefill_exact: true,
        })
    }

    fn record(&mut self, id: u32, rank: usize, slot: &[f32], pre_act: &[f32], dec_act: &[f32]) {
        let expert = self.shard.expert(0, Some(id as usize)).unwrap();
        let to_bf16 = |x: &[f32]| -> [u16; 512] { std::array::from_fn(|k| bits(x[k])) };
        let pre_row = to_bf16(pre_act);
        let dec_row = to_bf16(dec_act);
        let p = expert.prefill_routed_down(&pre_row).unwrap();
        let a = expert.routed_down(&pre_row).unwrap();
        let b = expert.routed_down(&dec_row).unwrap();
        compare(&format!("expert {id} prefill Q8-Q4_K down"), slot, &p);
        compare(&format!("expert {id} decode Q4_K down only"), slot, &a);
        compare(&format!("expert {id} activation effect"), &a, &b);
        self.prefill_exact &= p == slot;
        self.prefill_slots[rank] = std::array::from_fn(|k| bits(p[k]));
        self.on_prefill.extend(a);
        self.on_decode.extend(b);
    }

    fn verify(
        self,
        weights: &[f32],
        decode_weights: &[f32],
        reweighted: &[f32],
        routed: &[f32],
        decoded: &[f32],
    ) {
        assert!(
            decode_sum(&self.on_decode, decode_weights) == decoded,
            "decode down control mismatch"
        );
        let projected = decode_sum(&self.on_prefill, decode_weights);
        compare("down projection only", reweighted, &projected);
        compare("activation effect on routed sum", &projected, decoded);
        let slots: &[[u16; 2048]; 8] = self.prefill_slots.as_slice().try_into().unwrap();
        let prefill_sum: Vec<_> = prefill_routed(slots, weights.try_into().unwrap())
            .unwrap()
            .into_iter()
            .map(bf)
            .collect();
        compare("prefill Q8-Q4_K routed sum", &prefill_sum, routed);
        assert!(self.prefill_exact, "prefill Q8-Q4_K down mismatch");
        assert!(prefill_sum == routed, "prefill Q8-Q4_K routed sum mismatch");
    }
}

#[test]
#[ignore = "requires paired --cold and RIBN_PREFILL=1 captures"]
fn first_block_moe() {
    let capture = Capture(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap().into());
    let pre = |key, n, fp32| capture.row(&format!("prefill-{key}"), n, fp32);
    let dec = |key, n, fp32| capture.row(&format!("0-{key}"), n, fp32);
    for (name, n, fp32) in [
        ("residual", 8192, false),
        ("mixed", 2048, false),
        ("inject", 4, true),
    ] {
        assert!(
            pre(name, n, fp32) == dec(name, n, fp32),
            "different MoE input: {name}"
        );
    }
    for (name, n) in [("shared-logit", 1), ("shared", 2048), ("after", 8192)] {
        compare(name, &pre(name, n, false), &dec(name, n, false));
    }
    let routed = pre("routed", 2048, false);
    let decoded = dec("routed", 2048, true);
    compare("routed", &routed, &decoded);
    let slots = capture.read("prefill-down", 8 * 2048, u16::from_le_bytes);
    let weights = pre("weights", 8, true);
    let sum = prefill_routed(
        slots.as_chunks::<2048>().0.try_into().unwrap(),
        weights.as_slice().try_into().unwrap(),
    )
    .unwrap();
    assert!(
        sum.map(bf).as_slice() == routed,
        "prefill slot reduction mismatch"
    );
    let down: Vec<_> = slots.into_iter().map(bf).collect();
    compare(
        "reduction order only",
        &decode_sum(&down, &weights),
        &routed,
    );

    let ids = capture.read("prefill-ids", 8, u32::from_le_bytes);
    let other = capture.read("0-ids", 8, u32::from_le_bytes);
    eprintln!("expert IDs: prefill {ids:?}, decode {other:?}");
    for order in [&ids, &other] {
        assert!(
            order
                .iter()
                .enumerate()
                .all(|(i, id)| *id < 256 && !order[..i].contains(id))
        );
    }
    let act = pre("activation", 8 * 512, false);
    let other_act = dec("activation", 8 * 512, false);
    let mut control = DownControl::open();
    let mut aligned = Vec::with_capacity(down.len());
    let mut aligned_weights = Vec::with_capacity(8);
    for (j, id) in other.into_iter().enumerate() {
        let Some(i) = ids.iter().position(|&v| v == id) else {
            eprintln!("different expert sets; cannot isolate down projection");
            return;
        };
        // For one token Seppia groups gate/up pairs by ascending expert
        // ID. Only the down kernel scatters back to the router's slots.
        let pair = ids.iter().filter(|&&other_id| other_id < id).count();
        aligned_weights.push(weights[i]);
        let pre_act = &act[pair * 512..][..512];
        let dec_act = &other_act[j * 512..][..512];
        let slot = &down[i * 2048..][..2048];
        compare(&format!("expert {id} activation"), pre_act, dec_act);
        aligned.extend_from_slice(slot);
        if let Some(control) = &mut control {
            control.record(id, i, slot, pre_act, dec_act);
        }
    }
    let decode_weights = dec("weights", 8, true);
    compare("weights by expert", &aligned_weights, &decode_weights);
    let reweighted = decode_sum(&aligned, &decode_weights);
    compare(
        "decode routing and reduction on prefill slots",
        &reweighted,
        &routed,
    );
    compare("remaining expert difference", &reweighted, &decoded);
    if let Some(control) = control {
        control.verify(&weights, &decode_weights, &reweighted, &routed, &decoded);
    }
}
