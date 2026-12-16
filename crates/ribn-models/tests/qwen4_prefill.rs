//! Paired Seppia stage controls and teacher-forced Qwen4 sequence parity.
#![allow(
    clippy::cast_lossless,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::prefill::GdnRow;
use ribn_models::arch::qwen4::projections::DenseBatch;
use ribn_models::arch::qwen4::{
    Pointwise,
    experts::{
        Hidden, Router, combine_prefill, inject, prefill_routed, prefill_routed_update,
        select_decode, select_prefill,
    },
    shard::Shard,
};
use std::path::PathBuf;
#[path = "qwen4_prefill/chunk.rs"]
mod chunk;
#[path = "qwen4_prefill/fp8.rs"]
mod fp8;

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
fn prefill_breaks_ties_after_rounding_probabilities() {
    let mut scores = [0.; 256];
    scores[255] = 1e-9; // exp(-1e-9) rounds to one in FP32.
    let decode = select_decode(scores, &mut Pointwise::host).unwrap();
    assert_eq!(decode[0].0, 255);
    let prefill = select_prefill(scores, &mut Pointwise::host).unwrap();
    assert_eq!(prefill.map(|(id, _)| id), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(
        prefill
            .iter()
            .all(|(_, w)| w.to_bits() == 0.125f32.to_bits())
    );
    scores[100] = f32::NAN;
    assert!(select_prefill(scores, &mut Pointwise::host).is_err());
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

#[test]
#[ignore = "requires multi-token prefill capture and verified first shard"]
fn multi_token_block_zero_moe() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let read = |name: &str| std::fs::read(root.join(format!("0-prefill-moe-0-{name}"))).unwrap();
    let u16s = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    let u32s = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    };
    let f32s = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let x = u16s(&read("x"));
    let ids = u32s(&read("ids"));
    let weights = f32s(&read("weights"));
    let down = u16s(&read("down"));
    let shared = u16s(&read("shared"));
    let out = u16s(&read("out"));
    let residual = u16s(&std::fs::read(root.join("0-prefill-0-residual")).unwrap());
    let inject_w = f32s(&std::fs::read(root.join("0-prefill-0-inject")).unwrap());
    let after = u16s(&std::fs::read(root.join("0-prefill-0-after")).unwrap());
    assert_eq!(x.len(), 4 * 2048);
    assert_eq!(ids.len(), 4 * 8);
    assert_eq!(weights.len(), 4 * 8);
    assert_eq!(down.len(), 4 * 8 * 2048);
    assert_eq!(shared.len(), 4 * 2048);
    assert_eq!(out.len(), 4 * 2048);
    let router = Router::load(&mut shard, 0).unwrap();
    let shared_expert = shard.expert(0, None).unwrap();
    let mut math = Pointwise::host;
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    for t in 0..4 {
        let xr: Hidden = x[t * 2048..(t + 1) * 2048].try_into().unwrap();
        let routing = router.dispatch(&xr, &mut math).unwrap();
        let got_ids: Vec<u32> = routing.experts().iter().map(|&(id, _)| id as u32).collect();
        assert_eq!(got_ids, ids[t * 8..(t + 1) * 8], "token {t} expert ids");
        let sh = shared_expert.shared_prefill(&xr, &mut math).unwrap();
        let want_sh: Vec<f32> = shared[t * 2048..(t + 1) * 2048]
            .iter()
            .map(|&v| bf(v))
            .collect();
        assert_eq!(bits(&sh), bits(&want_sh), "token {t} shared");
        let slots: &[[u16; 2048]; 8] = down[t * 8 * 2048..(t + 1) * 8 * 2048]
            .as_chunks::<2048>()
            .0
            .try_into()
            .unwrap();
        let weights_t: [f32; 8] = weights[t * 8..(t + 1) * 8].try_into().unwrap();
        let routed = prefill_routed(slots, &weights_t).unwrap();
        let want_out: Vec<f32> = out[t * 2048..(t + 1) * 2048]
            .iter()
            .map(|&v| bf(v))
            .collect();
        let routed_f32: Vec<f32> = routed.iter().map(|&v| bf(v)).collect();
        assert_eq!(
            bits(&routed_f32),
            bits(&want_out),
            "token {t} captured down sum"
        );
        let rust_update =
            prefill_routed_update(&xr, &routing, &mut math, |id| shard.expert(0, Some(id)))
                .unwrap();
        let rust_f32: Vec<f32> = rust_update.iter().map(|&v| bf(v)).collect();
        assert_eq!(
            bits(&rust_f32),
            bits(&want_out),
            "token {t} rust prefill update"
        );
        let combined = combine_prefill(
            &xr,
            DenseBatch::Short,
            &routing,
            &shared_expert,
            &mut math,
            |id| shard.expert(0, Some(id)),
        )
        .unwrap();
        let mut branches: [[u16; 2048]; 4] = residual[t * 8192..(t + 1) * 8192]
            .as_chunks::<2048>()
            .0
            .try_into()
            .unwrap();
        inject(
            &mut branches,
            &combined,
            inject_w[t * 4..(t + 1) * 4].try_into().unwrap(),
        );
        let got_after: Vec<f32> = branches.iter().flatten().map(|&v| bf(v)).collect();
        let want_after: Vec<f32> = after[t * 8192..(t + 1) * 8192]
            .iter()
            .map(|&v| bf(v))
            .collect();
        assert_eq!(
            bits(&got_after),
            bits(&want_after),
            "token {t} layer0 after"
        );
    }
}

#[test]
#[ignore = "requires multi-token prefill capture and verified first shard"]
fn multi_token_prefill_moe_layers() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let read =
        |layer: usize, name: &str| u16_file(root.join(format!("0-prefill-moe-{layer}-{name}")));
    let read_f32 = |layer: usize, name: &str| -> Vec<f32> {
        std::fs::read(root.join(format!("0-prefill-moe-{layer}-{name}")))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let mut math = Pointwise::host;
    let mut total_changed = 0usize;
    let mut max_route_weight_diff = 0f32;
    for layer in 0..40 {
        let x = read(layer, "x");
        let ids: Vec<u32> = std::fs::read(root.join(format!("0-prefill-moe-{layer}-ids")))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let weights = read_f32(layer, "weights");
        let down = read(layer, "down");
        let shared = read(layer, "shared");
        let out = read(layer, "out");
        assert_eq!(x.len(), 4 * 2048);
        assert_eq!(down.len(), 4 * 8 * 2048);
        assert_eq!(shared.len(), 4 * 2048);
        assert_eq!(out.len(), 4 * 2048);
        let router = Router::load(&mut shard, layer).unwrap();
        let shared_expert = shard.expert(layer, None).unwrap();
        for t in 0..4 {
            let xr: Hidden = x[t * 2048..(t + 1) * 2048].try_into().unwrap();
            let routing = router.dispatch(&xr, &mut math).unwrap();
            let got_ids: Vec<u32> = routing.experts().iter().map(|&(id, _)| id as u32).collect();
            let want_ids = ids[t * 8..(t + 1) * 8].to_vec();
            assert_eq!(got_ids, want_ids, "layer {layer} token {t} expert ids");
            for (rank, ((_, w), &want_w)) in routing
                .experts()
                .iter()
                .zip(&weights[t * 8..(t + 1) * 8])
                .enumerate()
            {
                assert!(w.is_finite(), "layer {layer} token {t} rank {rank} weight");
                max_route_weight_diff = max_route_weight_diff.max((w - want_w).abs());
            }
            let got_shared = shared_expert.shared_prefill(&xr, &mut math).unwrap();
            for (i, (&got, &want)) in got_shared
                .iter()
                .zip(&shared[t * 2048..(t + 1) * 2048])
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    bf(want).to_bits(),
                    "layer {layer} token {t} shared {i}"
                );
            }
            let mut slots = Vec::with_capacity(8);
            for (rank, &id) in want_ids.iter().enumerate() {
                let values = shard
                    .expert(layer, Some(id as usize))
                    .unwrap()
                    .routed_prefill(&xr, &mut math)
                    .unwrap();
                let slot = std::array::from_fn::<u16, 2048, _>(|i| bits(values[i]));
                assert_eq!(
                    slot.as_slice(),
                    &down[(t * 8 + rank) * 2048..(t * 8 + rank + 1) * 2048],
                    "layer {layer} token {t} rank {rank} expert {id} down"
                );
                slots.push(slot);
            }
            let got = prefill_routed(
                slots.as_slice().try_into().unwrap(),
                weights[t * 8..(t + 1) * 8].try_into().unwrap(),
            )
            .unwrap();
            let want = &out[t * 2048..(t + 1) * 2048];
            let mut changed = 0usize;
            let mut max = 0f32;
            for (a, b) in got.iter().zip(want) {
                if a != b {
                    changed += 1;
                    max = max.max((bf(*a) - bf(*b)).abs());
                }
            }
            if changed != 0 {
                println!("layer {layer} token {t} moe out: {changed}/2048 differ max {max:e}");
            }
            total_changed += changed;
        }
    }
    println!("max router prefill weight diff: {max_route_weight_diff:e}");
    assert!(max_route_weight_diff <= 1e-6, "router prefill weight drift");
    assert_eq!(total_changed, 0, "multi-token prefill MoE mismatch");
}

use ribn_core::HostTable;
use ribn_models::arch::qwen4::{
    Math,
    decode::{AttentionHistory, Heads, Matrix, gate_core, recurrent, recurrent_core},
    experts::{Branches, Mixer, OutputHead, combine},
    ple::{Ple, PleState},
    projections::{AttentionProjections, GdnProjections},
};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn seq_token(pos: usize) -> u32 {
    (100 + (pos * 197 + pos / 19) % 30000) as u32
}

fn u16_file(path: std::path::PathBuf) -> Vec<u16> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn compare_hidden(label: &str, got: &[u16], want: &[u16]) -> (usize, f32) {
    assert_eq!(got.len(), want.len(), "{label}");
    let changed = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let max = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| (bf(a) - bf(b)).abs())
        .fold(0f32, f32::max);
    if changed != 0 {
        println!("{label}: {changed}/{} differ, max abs {max:e}", got.len());
    }
    (changed, max)
}

fn compare_state(label: &str, got: &Branches, want: &[u16]) {
    compare_hidden(label, got.as_flattened(), want);
}

fn read_state(capture: &std::path::Path, layer: usize, pos: usize, name: &str) -> Vec<u16> {
    if pos < 4 {
        let bulk = u16_file(capture.join(format!("0-prefill-{layer}-{name}")));
        bulk[pos * 8192..(pos + 1) * 8192].to_vec()
    } else {
        u16_file(capture.join(format!("{pos}-{layer}-{name}")))
    }
}

fn compare_f32(label: &str, got: &[f32], want: &[f32]) -> (usize, f32) {
    assert_eq!(got.len(), want.len(), "{label}");
    let changed = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let max = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    if changed != 0 {
        println!("{label}: {changed}/{} differ, max abs {max:e}", got.len());
    }
    (changed, max)
}

fn read_hidden(capture: &std::path::Path, layer: usize, pos: usize, name: &str) -> Vec<u16> {
    if pos < 4 {
        let bulk = u16_file(capture.join(format!("0-prefill-{layer}-{name}")));
        bulk[pos * 2048..(pos + 1) * 2048].to_vec()
    } else {
        let file = match name {
            "attn-out" => "projection",
            other => other,
        };
        u16_file(capture.join(format!("{pos}-{layer}-{file}")))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Sequence {
    DecodeReset,
    FourTokenStages,
    RoutingControl(Replacement),
    Heads { prompt: usize, gemm: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Projections {
    Neither,
    Gdn,
    Attention,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Replacement {
    DecodeRouter(Projections),
    GemmRouter(Projections),
    MmaAttention,
    GdnCore,
    GdnCoreAndCarry,
    BothAndRoutedSum,
    RestoreBoundary,
    ProjectionsAndCarry,
}

impl Replacement {
    fn replaces_projection(self, sparse: bool) -> bool {
        match self {
            Self::MmaAttention | Self::GdnCore | Self::GdnCoreAndCarry => false,
            Self::DecodeRouter(which) | Self::GemmRouter(which) => match which {
                Projections::Neither => false,
                Projections::Gdn => !sparse,
                Projections::Attention => sparse,
                Projections::Both => true,
            },
            Self::BothAndRoutedSum | Self::RestoreBoundary | Self::ProjectionsAndCarry => true,
        }
    }
}

fn run_sequence(
    shard: &mut Shard,
    capture: &std::path::Path,
    math: &mut Math<'_>,
    sequence: Sequence,
) -> ribn_core::Result<f32> {
    let check_stages = sequence == Sequence::FourTokenStages;
    let prompt = match sequence {
        Sequence::DecodeReset => 0,
        Sequence::FourTokenStages | Sequence::RoutingControl(_) => 4,
        Sequence::Heads { prompt, .. } => prompt,
    };
    let restore_core = matches!(
        sequence,
        Sequence::RoutingControl(Replacement::GdnCore | Replacement::GdnCoreAndCarry)
    );
    let mma_attention =
        restore_core || sequence == Sequence::RoutingControl(Replacement::MmaAttention);
    let gemm_control = matches!(
        sequence,
        Sequence::RoutingControl(Replacement::GemmRouter(_) | Replacement::MmaAttention)
    );
    let mut gemm = (restore_core
        || gemm_control
        || matches!(
            sequence,
            Sequence::Heads { gemm: true, .. }
                | Sequence::RoutingControl(Replacement::ProjectionsAndCarry)
        ))
    .then(|| RouterGemm::new(prompt));
    let count = if prompt == 0 { 7 } else { prompt + 3 };
    let mut states: Vec<Branches> = Vec::with_capacity(count);
    for pos in 0..count {
        states.push([shard.embedding(seq_token(pos))?; 4]);
    }
    let ple = Ple::load(shard)?;
    let table = HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )?;
    let mut ple_state = PleState::default();
    let restore_carry = matches!(
        sequence,
        Sequence::RoutingControl(
            Replacement::RestoreBoundary
                | Replacement::ProjectionsAndCarry
                | Replacement::GdnCoreAndCarry
        )
    );
    let restore_routed = matches!(
        sequence,
        Sequence::RoutingControl(Replacement::RestoreBoundary | Replacement::BothAndRoutedSum)
    );
    let fixed_projections =
        sequence == Sequence::RoutingControl(Replacement::GemmRouter(Projections::Both));
    let trace = restore_carry || restore_core || restore_routed || gemm_control;
    let mut changed_rows = [0usize; 2];
    let mut changed_values = [0usize; 2];
    let mut branches_exact = [true; 7];
    let mut changed_sets = 0;
    for layer in 0..40 {
        let attn_mix = Mixer::attention(shard, layer)?;
        let ffn_mix = Mixer::feed_forward(shard, layer)?;
        let router = Router::load(shard, layer)?;
        let shared_expert = shard.expert(layer, None)?;
        let sparse = layer % 4 == 3;
        let mut gdn_proj = (!sparse)
            .then(|| GdnProjections::load(shard, layer))
            .transpose()?;
        let mut gdn_hist = vec![[0f32; 8192]; 3];
        let mut gdn_carry = vec![[[0f32; 128]; 128]; 32];
        let mut attn_state = sparse
            .then(|| {
                Ok::<_, ribn_core::RibnError>((
                    AttentionProjections::load(shard, layer).unwrap(),
                    ribn_models::arch::qwen4::decode::AttentionHistory::default(),
                ))
            })
            .transpose()?;
        let gdn_capture = (check_stages && layer == 1).then(|| {
            let read_u16 = |name: &str| u16_file(capture.join(format!("0-gdn-1-{name}")));
            let read_f32 = |name: &str| -> Vec<f32> {
                std::fs::read(capture.join(format!("0-gdn-1-{name}")))
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            };
            (
                read_u16("qkvz"),
                read_u16("ba"),
                read_u16("conv"),
                read_u16("normed"),
                read_f32("g"),
                read_f32("beta"),
            )
        });
        let mut inputs = Vec::with_capacity(count);
        let mut coefficients = Vec::with_capacity(count);
        let mut mixed_rows = Vec::with_capacity(count);
        for (pos, state) in states.iter_mut().enumerate() {
            if layer == 1 {
                ple.step_with(&table, &mut ple_state, seq_token(pos), state, math)?;
            }
            if check_stages && layer <= 3 {
                let want = read_state(capture, layer, pos, "before");
                compare_state(&format!("layer {layer} pos {pos} before"), state, &want);
            }
            mixed_rows.push(attn_mix.mix_batch(state, DenseBatch::Short, math)?);
        }
        for (pos, (x, coeff)) in mixed_rows.into_iter().enumerate() {
            let state = &mut states[pos];
            if trace && pos >= prompt && branches_exact[pos] {
                let want = read_hidden(capture, layer, pos, "attn-input");
                compare_hidden(&format!("layer {layer} pos {pos} input"), &x, &want);
            }
            let projected = if let Some((proj, hist)) = attn_state.as_mut() {
                let mut heads = [[0u16; 256]; 16];
                let rows = proj.input(&x)?;
                let input = rows.input();
                if check_stages && layer == 3 && pos < 4 {
                    let want_qkv = u16_file(capture.join("0-qsa-3-qkv"));
                    let mut got_qkv = Vec::with_capacity(9216);
                    got_qkv.extend_from_slice(input.query_gate.as_flattened());
                    got_qkv.extend_from_slice(input.key.as_flattened());
                    got_qkv.extend_from_slice(input.value.as_flattened());
                    let stats = compare_hidden(
                        &format!("qsa layer3 pos {pos} qkv"),
                        &got_qkv,
                        &want_qkv[pos * 9216..(pos + 1) * 9216],
                    );
                    if pos <= 1 {
                        assert_eq!(stats.0, 0, "qsa prefill input projection");
                    }
                }
                if mma_attention && pos < prompt {
                    hist.step_dense_prefill(&proj.weights(), &input, &mut heads, math)?;
                } else {
                    hist.step(&proj.weights(), &input, &mut heads, math)?;
                }
                if check_stages && layer == 3 && pos < 4 {
                    let want_attn = u16_file(capture.join("0-qsa-3-attn"));
                    let flat: Vec<u16> = heads.iter().flatten().copied().collect();
                    let stats = compare_hidden(
                        &format!("qsa layer3 pos {pos} attn"),
                        &flat,
                        &want_attn[pos * 4096..(pos + 1) * 4096],
                    );
                    if pos == 0 {
                        assert_eq!(stats.0, 0, "qsa single-token prefill attention");
                    } else if pos == 1 {
                        // Seppia's prefill GQA uses BF16 tensor-core online
                        // softmax instead of the decode short FP8 path.
                        assert!(stats.1 <= 4e-3, "qsa prefill attention deviation");
                    }
                }
                proj.output_batch(&heads, DenseBatch::Short)?
            } else {
                let proj = gdn_proj.as_mut().unwrap();
                let mut conv = [[0u16; 128]; 64];
                let mut heads = [[0u16; 128]; 32];
                let history: &mut [[f32; 8192]; 3] = gdn_hist.as_mut_slice().try_into().unwrap();
                let carry: &mut [ribn_models::arch::qwen4::decode::Matrix; 32] =
                    gdn_carry.as_mut_slice().try_into().unwrap();
                let rows = proj.input(&x)?;
                if let Some((qkvz, ba, _, _, g, beta)) = &gdn_capture
                    && pos < 4
                {
                    let input = rows.input();
                    let mut got_qkvz = Vec::with_capacity(12288);
                    got_qkvz.extend_from_slice(input.qkv);
                    got_qkvz.extend(input.z.iter().flatten().copied());
                    let stats = compare_hidden(
                        &format!("gdn layer1 pos {pos} qkvz"),
                        &got_qkvz,
                        &qkvz[pos * 12288..(pos + 1) * 12288],
                    );
                    assert_eq!(stats.0, 0, "gdn qkvz projection");
                    let mut got_ba = Vec::with_capacity(64);
                    got_ba.extend_from_slice(input.b);
                    got_ba.extend_from_slice(input.a);
                    let stats = compare_hidden(
                        &format!("gdn layer1 pos {pos} ba"),
                        &got_ba,
                        &ba[pos * 64..(pos + 1) * 64],
                    );
                    assert_eq!(stats.0, 0, "gdn beta/alpha projection");
                    let (got_g, got_beta) = proj.weights().gates(&input, math);
                    let stats = compare_f32(
                        &format!("gdn layer1 pos {pos} g"),
                        &got_g,
                        &g[pos * 32..(pos + 1) * 32],
                    );
                    assert_eq!(stats.0, 0, "gdn gate");
                    let stats = compare_f32(
                        &format!("gdn layer1 pos {pos} beta"),
                        &got_beta,
                        &beta[pos * 32..(pos + 1) * 32],
                    );
                    assert_eq!(stats.0, 0, "gdn beta");
                }
                if restore_carry && pos == prompt {
                    let name = if layer == 0 {
                        "4-state".to_owned()
                    } else {
                        format!("4-{layer}-state")
                    };
                    let bytes = std::fs::read(capture.join(name))?;
                    let flat = carry.as_flattened_mut().as_flattened_mut();
                    assert_eq!(bytes.len(), flat.len() * 4);
                    for (dst, &word) in flat.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(word);
                        assert!(dst.is_finite());
                    }
                }
                let weights = proj.weights();
                let input = rows.input();
                recurrent_core(
                    &weights, &input, history, carry, &mut conv, &mut heads, math,
                );
                if restore_core && pos < prompt {
                    let core = u16_file(capture.join(format!("0-prefill-{layer}-core")));
                    assert_eq!(core.len(), prompt * 4096);
                    heads
                        .as_flattened_mut()
                        .copy_from_slice(&core.as_chunks::<4096>().0[pos]);
                }
                gate_core(weights.norm, input.z, &mut heads, math);
                if let Some((_, _, want_conv, want_normed, _, _)) = &gdn_capture
                    && pos < 4
                {
                    let stats = compare_hidden(
                        &format!("gdn layer1 pos {pos} conv"),
                        conv.as_flattened(),
                        &want_conv[pos * 8192..(pos + 1) * 8192],
                    );
                    assert_eq!(stats.0, 0, "gdn prefill convolution");
                    let flat: Vec<u16> = heads.iter().flatten().copied().collect();
                    let stats = compare_hidden(
                        &format!("gdn layer1 pos {pos} normed"),
                        &flat,
                        &want_normed[pos * 4096..(pos + 1) * 4096],
                    );
                    // Seppia's chunked prefill GDN uses split-FP16 tensor-core
                    // products (22-bit) instead of exact FP32 recurrence.
                    assert!(stats.0 <= 4 && stats.1 <= 1e-4, "gdn prefill deviation");
                }
                proj.output(&heads)?
            };
            if (check_stages && layer <= 3) || (trace && pos >= prompt && branches_exact[pos]) {
                let want = read_hidden(capture, layer, pos, "attn-out");
                compare_hidden(
                    &format!("layer {layer} pos {pos} projected"),
                    &projected,
                    &want,
                );
            }
            // Replace the prefill residual contribution, not the injection
            // coefficients. GDN carry is handled at the decode boundary.
            let mut projected = projected;
            if let Sequence::RoutingControl(replace) = sequence
                && pos < prompt
                && replace.replaces_projection(sparse)
            {
                let rows = u16_file(capture.join(format!("0-prefill-{layer}-attn-out")));
                assert_eq!(rows.len(), prompt * 2048);
                let want = &rows[pos * 2048..(pos + 1) * 2048];
                if fixed_projections {
                    // With both branches restored, prior layers must be exact.
                    // Count differences before cutting off their propagation.
                    let kind = usize::from(sparse);
                    let n = projected.iter().zip(want).filter(|(a, b)| a != b).count();
                    changed_rows[kind] += usize::from(n != 0);
                    changed_values[kind] += n;
                }
                projected.copy_from_slice(want);
            }
            inject(state, &projected, coeff);
            if check_stages && layer <= 3 {
                let want = read_state(capture, layer, pos, "residual");
                compare_state(&format!("layer {layer} pos {pos} residual"), state, &want);
            }
            let (mixed, add) = ffn_mix.mix_batch(state, DenseBatch::Short, math)?;
            if check_stages && layer <= 3 {
                let want = read_hidden(capture, layer, pos, "mixed");
                compare_hidden(&format!("layer {layer} pos {pos} mixed"), &mixed, &want);
            }
            inputs.push(mixed);
            coefficients.push(add);
        }
        // Preserve the prompt GEMM shape. Continued tokens still use decode routing.
        let scores = gemm
            .as_mut()
            .map(|probe| probe.project(&router, &inputs[..prompt]));
        for pos in 0..count {
            let state = &mut states[pos];
            let mixed = inputs[pos];
            let add = coefficients[pos];
            let routing = if let Some(row) = scores.as_ref().and_then(|rows| rows.get(pos)) {
                router.dispatch_prefill(&mixed, *row, math)?
            } else {
                router.dispatch(&mixed, math)?
            };
            if matches!(sequence, Sequence::RoutingControl(_)) && pos < prompt {
                let ids = std::fs::read(capture.join(format!("0-prefill-moe-{layer}-ids")))?;
                assert_eq!(ids.len(), prompt * 8 * 4);
                let mut expected = ids.as_chunks::<32>().0[pos]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b) as usize)
                    .collect::<Vec<_>>();
                expected.sort_unstable();
                assert!(expected[7] < 256 && expected.windows(2).all(|p| p[0] != p[1]));
                let mut actual = routing.experts().map(|(id, _)| id);
                actual.sort_unstable();
                if actual != expected.as_slice() {
                    if changed_sets == 0 {
                        println!("first expert set change: layer {layer} pos {pos}");
                    }
                    changed_sets += 1;
                }
            }
            let update = if pos < prompt && restore_routed {
                let rows = u16_file(capture.join(format!("0-prefill-moe-{layer}-out")));
                assert_eq!(rows.len(), prompt * 2048);
                let shared = shared_expert.shared_prefill(&mixed, math)?;
                let mut gate = [routing.shared_logit()];
                math(Pointwise::Sigmoid, &mut gate);
                std::array::from_fn(|i| bits(gate[0].mul_add(shared[i], bf(rows[pos * 2048 + i]))))
            } else if pos < prompt {
                combine_prefill(
                    &mixed,
                    DenseBatch::Short,
                    &routing,
                    &shared_expert,
                    math,
                    |id| shard.expert(layer, Some(id)),
                )?
            } else {
                combine(&mixed, &routing, &shared_expert, math, |id| {
                    shard.expert(layer, Some(id))
                })?
            };
            inject(state, &update, add);
            if trace && branches_exact[pos] {
                let want = read_state(capture, layer, pos, "after");
                branches_exact[pos] = compare_hidden(
                    &format!("layer {layer} pos {pos} first branch drift"),
                    state.as_flattened(),
                    &want,
                )
                .0 == 0;
            }
        }
        // Compare branch states after this layer against the captured path.
        if check_stages {
            let pre_after = u16_file(capture.join(format!("0-prefill-{layer}-after")));
            for pos in 0..4 {
                let want = &pre_after[pos * 8192..(pos + 1) * 8192];
                compare_state(
                    &format!("layer {layer} prefill pos {pos} after"),
                    &states[pos],
                    want,
                );
            }
            for pos in 4..7 {
                let want = u16_file(capture.join(format!("{pos}-{layer}-after")));
                compare_state(
                    &format!("layer {layer} decode pos {pos} after"),
                    &states[pos],
                    &want,
                );
            }
        } else if sequence == Sequence::DecodeReset {
            for (pos, state) in states.iter().enumerate() {
                let want = u16_file(capture.join(format!("{pos}-{layer}-after")));
                assert_eq!(want.len(), state.as_flattened().len());
                for (i, (got, expected)) in state.as_flattened().iter().zip(&want).enumerate() {
                    assert_eq!(
                        got, expected,
                        "decode-from-reset layer {layer} pos {pos} state {i}"
                    );
                }
            }
        }
    }
    if fixed_projections || restore_core {
        assert!(branches_exact[..=prompt].iter().all(|&v| v));
        assert_eq!(changed_sets, 0);
    }
    if fixed_projections {
        println!(
            "fixed-input projection drift [GDN, attention]: rows {changed_rows:?}, BF16 values {changed_values:?}"
        );
    }
    if restore_carry {
        assert_eq!(
            branches_exact, [true; 7],
            "branch drift after carry restore"
        );
        assert_eq!(changed_sets, 0);
    }
    if matches!(sequence, Sequence::RoutingControl(_)) {
        println!("changed expert sets: {changed_sets}/160");
    }
    let head = OutputHead::load(shard)?;
    let mut worst_kl = 0f32;
    for pos in prompt.saturating_sub(1)..count {
        let mixed = head.mix_with(&states[pos], math)?;
        let logits = head.logits(&mixed)?;
        let require_exact = sequence == Sequence::DecodeReset
            || restore_carry
            || ((fixed_projections || restore_core) && pos <= prompt);
        worst_kl = worst_kl.max(check_head(
            capture,
            prompt,
            pos,
            &mixed,
            &logits,
            require_exact,
        )?);
    }
    if let Some(probe) = gemm {
        probe.finish();
    }
    Ok(worst_kl)
}

fn check_head(
    capture: &std::path::Path,
    prompt: usize,
    pos: usize,
    mixed: &Hidden,
    logits: &[f32],
    require_exact: bool,
) -> ribn_core::Result<f32> {
    let prefix = if pos + 1 == prompt {
        format!("{pos}-prefill")
    } else {
        pos.to_string()
    };
    let want_mixed = u16_file(capture.join(format!("{prefix}-head-mixed")));
    assert_eq!(want_mixed.len(), mixed.len());
    assert!(want_mixed.iter().chain(mixed).all(|&v| bf(v).is_finite()));
    let bytes = std::fs::read(capture.join(format!("{prefix}-logits"))).unwrap();
    assert_eq!(bytes.len(), logits.len() * 4);
    let want_logits: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    assert!(logits.iter().chain(&want_logits).all(|v| v.is_finite()));
    let kl = ribn_core::cpu_ref::kl_divergence(&want_logits, logits)?;
    assert!(kl.is_finite());

    let changed_mixed = mixed
        .iter()
        .zip(&want_mixed)
        .filter(|(a, b)| *a != *b)
        .count();
    let rel = relative_l2(logits, &want_logits);
    let max = logits
        .iter()
        .zip(&want_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let exact = logits
        .iter()
        .zip(&want_logits)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "pos {pos}: mixed {changed_mixed}/2048, logits rel {rel:e}, max {max:e}, exact {exact}, KL {kl:e}"
    );
    if require_exact {
        assert!(
            changed_mixed == 0 && exact,
            "expected bit-exact head at pos {pos}"
        );
    }

    Ok(kl)
}

fn ple_gemm(weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16> {
    let mut child = Command::new(std::env::var_os("RIBN_QWEN4_ROUTER_GEMM").unwrap())
        .arg(weights.len().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut writer = std::io::BufWriter::new(child.stdin.take().unwrap());
    writer
        .write_all(&u32::try_from(inputs.len()).unwrap().to_le_bytes())
        .unwrap();
    for value in weights.iter().chain(inputs).flatten() {
        writer.write_all(&value.to_le_bytes()).unwrap();
    }
    writer.flush().unwrap();
    drop(writer);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout.len(), 2 * weights.len() * inputs.len());
    output
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&x| u16::from_le_bytes(x))
        .collect()
}

struct RouterGemm {
    child: std::process::Child,
    prompt: usize,
}

impl RouterGemm {
    fn new(prompt: usize) -> Self {
        let mut child = Command::new(std::env::var_os("RIBN_QWEN4_ROUTER_GEMM").unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&u32::try_from(prompt).unwrap().to_le_bytes())
            .unwrap();
        Self { child, prompt }
    }

    fn project(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]> {
        assert_eq!(inputs.len(), self.prompt);
        let mut bytes: Vec<_> = router
            .weights()
            .iter()
            .chain(inputs)
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        bytes.truncate(self.prompt * 256 * 4);
        self.child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut bytes)
            .unwrap();
        bytes
            .as_chunks::<1024>()
            .0
            .iter()
            .map(|row| std::array::from_fn(|i| f32::from_le_bytes(row.as_chunks::<4>().0[i])))
            .collect()
    }

    fn finish(mut self) {
        assert!(self.child.wait().unwrap().success());
    }
}

fn with_probe<T>(run: impl FnOnce(&mut Math<'_>) -> T) -> T {
    let mut child = Command::new(std::env::var_os("RIBN_QWEN4_POINTWISE").unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut bytes = Vec::new();
    let result = {
        let mut math = |op: Pointwise, row: &mut [f32]| {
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
        };
        run(&mut math)
    };
    drop(input);
    assert!(child.wait().unwrap().success());
    result
}

#[test]
#[ignore = "four-token MoE capture, first shard and CUDA router GEMM probe"]
fn prefill_router_scores() {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let mut gemm = RouterGemm::new(4);
    for layer in 0..40 {
        let router = Router::load(&mut shard, layer).unwrap();
        let path = |name: &str| capture.join(format!("0-prefill-moe-{layer}-{name}"));
        let x = u16_file(path("x"));
        assert_eq!(x.len(), 8192);
        let got = gemm.project(&router, x.as_chunks::<2048>().0);
        let want = std::fs::read(path("scores")).unwrap();
        assert_eq!(want.len(), 4096);
        for (i, (&score, &bytes)) in got
            .as_flattened()
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
        {
            assert!(score.is_finite());
            assert_eq!(
                score.to_bits(),
                u32::from_le_bytes(bytes),
                "layer {layer} score {i}"
            );
        }
    }
    gemm.finish();
}

#[test]
#[ignore = "diagnostic only: four-token MoE capture, first shard and CUDA probe"]
fn fixed_input_routed_sums() {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    with_probe(|math| {
        let mut changed = [0usize; 4];
        let mut weights_changed = [0usize; 4];
        let mut scores_changed = 0;
        for layer in 0..40 {
            let router = Router::load(&mut shard, layer).unwrap();
            let path = |name: &str| capture.join(format!("0-prefill-moe-{layer}-{name}"));
            let x = u16_file(path("x"));
            let down = u16_file(path("down"));
            let out = u16_file(path("out"));
            let ids = std::fs::read(path("ids")).unwrap();
            let weights = std::fs::read(path("weights")).unwrap();
            assert_eq!(
                (x.len(), down.len(), out.len(), ids.len(), weights.len()),
                (8192, 65536, 8192, 128, 128)
            );
            let bytes = std::fs::read(path("scores")).unwrap();
            assert_eq!(bytes.len(), 4096);
            let scores: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            for pos in 0..4 {
                let native = router.scores(&x.as_chunks::<2048>().0[pos]);
                let reference = scores.as_chunks::<256>().0[pos];
                scores_changed += native
                    .iter()
                    .zip(reference)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let slots: &[Hidden; 8] = down.as_chunks::<2048>().0[pos * 8..pos * 8 + 8]
                    .try_into()
                    .unwrap();
                let expected = &out.as_chunks::<2048>().0[pos];
                let captured = std::array::from_fn(|i| {
                    f32::from_le_bytes(weights.as_chunks::<4>().0[pos * 8 + i])
                });
                assert_eq!(&prefill_routed(slots, &captured).unwrap(), expected);
                // Hold the shared branch out of this routed-only comparison.
                for (case, routing) in [
                    select_decode(native, math),
                    select_prefill(native, math),
                    select_decode(reference, math),
                    select_prefill(reference, math),
                ]
                .into_iter()
                .enumerate()
                {
                    let experts = routing.unwrap();
                    for (i, (id, w)) in experts.into_iter().enumerate() {
                        assert_eq!(
                            id,
                            u32::from_le_bytes(ids.as_chunks::<4>().0[pos * 8 + i]) as usize
                        );
                        weights_changed[case] += usize::from(w.to_bits() != captured[i].to_bits());
                    }
                    let got = prefill_routed(slots, &experts.map(|(_, w)| w)).unwrap();
                    changed[case] += got.iter().zip(expected).filter(|(a, b)| a != b).count();
                }
            }
        }
        println!("router scores changed {scores_changed}/40960");
        println!(
            "native then captured scores, each decode then prefill normalization: weights {weights_changed:?}/1280, routed {changed:?}/327680"
        );
        assert_eq!((weights_changed[3], changed[3]), (0, 0));
    });
}

#[test]
#[ignore = "four-token MoE capture with boundary carry, both shards and CUDA probe"]
fn prefill_restored_boundary() {
    check_boundary(Replacement::RestoreBoundary);
}

#[test]
#[ignore = "four-token MoE capture with boundary carry, both shards and both CUDA probes"]
fn prefill_gemm_restored_projections_and_carry() {
    check_boundary(Replacement::ProjectionsAndCarry);
}

fn check_boundary(replacement: Replacement) {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    run_sequence_with_probe(&capture, Sequence::RoutingControl(replacement));
}

#[test]
#[ignore = "diagnostic only: four-token MoE and head captures, both shards and CUDA probe"]
fn prefill_routing_controls() {
    routing_controls(&[
        Replacement::DecodeRouter(Projections::Neither),
        Replacement::DecodeRouter(Projections::Gdn),
        Replacement::DecodeRouter(Projections::Attention),
        Replacement::DecodeRouter(Projections::Both),
        Replacement::BothAndRoutedSum,
    ]);
}

#[test]
#[ignore = "four-token MoE capture, both shards and both CUDA probes"]
fn prefill_gemm_projection_controls() {
    routing_controls(&[
        Replacement::GemmRouter(Projections::Neither),
        Replacement::GemmRouter(Projections::Gdn),
        Replacement::GemmRouter(Projections::Attention),
        Replacement::GemmRouter(Projections::Both),
    ]);
}

#[test]
#[ignore = "four-token MoE capture, both shards and both CUDA probes"]
fn prefill_gdn_core_controls() {
    routing_controls(&[Replacement::MmaAttention, Replacement::GdnCore]);
}

#[test]
#[ignore = "four-token MoE capture with core and carry, both shards and both CUDA probes"]
fn prefill_restored_core_and_carry() {
    check_boundary(Replacement::GdnCoreAndCarry);
}

fn routing_controls(cases: &[Replacement]) {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    with_probe(|math| {
        for &replace in cases {
            println!("replaced prefill outputs: {replace:?}");
            run_sequence(
                &mut shard,
                &capture,
                math,
                Sequence::RoutingControl(replace),
            )
            .unwrap();
        }
    });
}

fn run_sequence_with_probe(capture: &std::path::Path, sequence: Sequence) {
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let worst_kl = with_probe(|math| run_sequence(&mut shard, capture, math, sequence)).unwrap();
    assert!(worst_kl < 0.001, "worst Seppia-to-Ribn KL {worst_kl:e}");
}

// Keep this independent of the dense projection dispatch: at 64 tokens
// the pinned reference can switch to FP8 before entering the recurrence.
#[test]
#[ignore = "--prefill-moe stage capture and CUDA pointwise probe"]
fn prefill_gdn_fixed_inputs() {
    use ribn_models::arch::qwen4::decode::recurrent_update;
    let (path, prompt) = prompt_capture();
    let capture = Capture(path);
    with_probe(|math| {
        let mut comparison = chunk::Comparison::default();
        for layer in (0..40).filter(|i| i % 4 != 3) {
            let name = |stage: &str| format!("prefill-{layer}-{stage}");
            let conv = capture.read(&name("conv"), prompt * 8192, u16::from_le_bytes);
            let g = capture.row(&name("g"), prompt * 32, true);
            let beta = capture.row(&name("beta"), prompt * 32, true);
            let mut rows = Vec::with_capacity(prompt);
            let mut carry = vec![[[0.; 128]; 128]; 32];
            let mut recurrent = vec![[[0; 128]; 32]; prompt];
            for (pos, core) in recurrent.iter_mut().enumerate() {
                let row = GdnRow {
                    conv: conv.as_chunks::<8192>().0[pos]
                        .as_chunks::<128>()
                        .0
                        .try_into()
                        .unwrap(),
                    log_decay: g.as_chunks::<32>().0[pos],
                    beta: beta.as_chunks::<32>().0[pos],
                };
                recurrent_update(
                    carry.as_mut_slice().try_into().unwrap(),
                    &row.conv,
                    &row.log_decay,
                    &row.beta,
                    core,
                    math,
                );
                rows.push(row);
            }
            comparison.check(layer, &capture, &rows, &recurrent, &carry, math);
        }
        comparison.verify();
    });
}

#[test]
#[ignore = "--prefill-moe stage capture, first shard and CUDA pointwise probe"]
fn prefill_projection_stages() {
    let (path, prompt) = prompt_capture();
    let capture = Capture(path);
    let batch = DenseBatch::for_rows(prompt);
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    with_probe(|math| {
        let mut comparison = chunk::Comparison::default();
        let mut fp8 = (prompt == 64).then(fp8::Probe::new);
        let mut core_changes = 0;
        let mut head_changes = [0usize; 2];
        let mut output_changes = [0usize; 2];
        for layer in 0..40 {
            let name = |stage: &str| format!("prefill-{layer}-{stage}");
            let read = |stage, width: usize| {
                capture.read(&name(stage), prompt * width, u16::from_le_bytes)
            };
            if let Some(probe) = &mut fp8 {
                let x = capture.read(
                    &format!("prefill-moe-{layer}-x"),
                    prompt * 2048,
                    u16::from_le_bytes,
                );
                let expected = capture.read(
                    &format!("prefill-moe-{layer}-shared"),
                    prompt * 2048,
                    u16::from_le_bytes,
                );
                let shared = shard.expert(layer, None).unwrap().fp8_shared(
                    probe,
                    x.as_chunks::<2048>().0,
                    math,
                );
                assert_eq!(
                    compare_hidden(
                        &format!("layer {layer} shared"),
                        shared.as_flattened(),
                        &expected
                    )
                    .0,
                    0
                );
            }
            let inputs = read("attn-input", 2048);
            let heads = read("heads", 4096);
            let outputs = read("attn-out", 2048);
            let attention = layer % 4 == 3;
            let kind = usize::from(attention);
            let mut actual_heads = Vec::with_capacity(heads.len());
            let mut check = |actual_heads: &[u16], actual: &[Hidden], restored: &[Hidden]| {
                assert_eq!(restored.len(), prompt);
                assert_eq!(actual.len(), prompt);
                for pos in 0..prompt {
                    let expected = &outputs.as_chunks::<2048>().0[pos];
                    assert_eq!(
                        compare_hidden(
                            &format!("layer {layer} pos {pos} output from captured heads"),
                            &restored[pos],
                            expected
                        )
                        .0,
                        0
                    );
                    head_changes[kind] += compare_hidden(
                        &format!("layer {layer} pos {pos} heads"),
                        &actual_heads.as_chunks::<4096>().0[pos],
                        &heads.as_chunks::<4096>().0[pos],
                    )
                    .0;
                    output_changes[kind] += compare_hidden(
                        &format!("layer {layer} pos {pos} output"),
                        &actual[pos],
                        expected,
                    )
                    .0;
                }
            };
            let inputs = inputs.as_chunks::<2048>().0;
            if attention {
                let proj = AttentionProjections::load(&mut shard, layer).unwrap();
                let mut cache = AttentionHistory::default();
                let projected = if let Some(probe) = &mut fp8 {
                    proj.fp8_inputs(probe, inputs).unwrap()
                } else {
                    inputs.iter().map(|x| proj.input(x).unwrap()).collect()
                };
                for rows in projected {
                    let mut got = [[0; 256]; 16];
                    cache
                        .step_dense_prefill(&proj.weights(), &rows.input(), &mut got, math)
                        .unwrap();
                    actual_heads.extend_from_slice(got.as_flattened());
                }
                let mut output = |rows: &[u16]| -> Vec<Hidden> {
                    if let Some(probe) = &mut fp8 {
                        return proj.fp8_outputs(probe, rows);
                    }
                    rows.as_chunks::<4096>()
                        .0
                        .iter()
                        .map(|row| {
                            proj.output_batch(row.as_chunks::<256>().0.try_into().unwrap(), batch)
                                .unwrap()
                        })
                        .collect()
                };
                check(&actual_heads, &output(&actual_heads), &output(&heads));
                for pos in prompt..prompt + 3 {
                    let x = read_hidden(&capture.0, layer, pos, "attn-input");
                    let rows = proj.input(x.as_slice().try_into().unwrap()).unwrap();
                    let mut got = [[0; 256]; 16];
                    cache
                        .step(&proj.weights(), &rows.input(), &mut got, math)
                        .unwrap();
                    let expected = read_hidden(&capture.0, layer, pos, "attn-out");
                    let actual = proj.output(&got).unwrap();
                    assert_eq!(
                        compare_hidden(
                            &format!("layer {layer} pos {pos} continued attention"),
                            &actual,
                            &expected
                        )
                        .0,
                        0
                    );
                }
            } else {
                let proj = GdnProjections::load(&mut shard, layer).unwrap();
                let weights = proj.weights();
                let mut history = vec![[0.; 8192]; 3];
                let mut carry = vec![[[0.; 128]; 128]; 32];
                let mut chunk_rows = Vec::with_capacity(prompt);
                let mut recurrent = vec![[[0; 128]; 32]; prompt];
                let conv = read("conv", 8192);
                let core = read("core", 4096);
                let g = capture.row(&name("g"), prompt * 32, true);
                let beta = capture.row(&name("beta"), prompt * 32, true);
                let projected = if let Some(probe) = &mut fp8 {
                    proj.fp8_inputs(probe, inputs)
                } else {
                    inputs
                        .iter()
                        .map(|x| proj.input_batch(x, batch).unwrap())
                        .collect()
                };
                for (pos, rows) in projected.into_iter().enumerate() {
                    let input = rows.input();
                    let (actual_g, actual_beta) = weights.gates(&input, math);
                    for (label, got, want) in [("g", actual_g, &g), ("beta", actual_beta, &beta)] {
                        assert_eq!(
                            got.map(f32::to_bits),
                            want.as_chunks::<32>().0[pos].map(f32::to_bits),
                            "layer {layer} pos {pos} {label}"
                        );
                    }
                    let mut actual_conv = [[0; 128]; 64];
                    let mut got = [[0; 128]; 32];
                    recurrent_core(
                        &weights,
                        &input,
                        history.as_mut_slice().try_into().unwrap(),
                        carry.as_mut_slice().try_into().unwrap(),
                        &mut actual_conv,
                        &mut got,
                        math,
                    );
                    assert_eq!(
                        actual_conv.as_flattened(),
                        &conv.as_chunks::<8192>().0[pos],
                        "layer {layer} pos {pos} conv"
                    );
                    chunk_rows.push(GdnRow {
                        conv: actual_conv,
                        log_decay: actual_g,
                        beta: actual_beta,
                    });
                    recurrent[pos] = got;
                    let mut restored: Heads = core.as_chunks::<4096>().0[pos]
                        .as_chunks::<128>()
                        .0
                        .try_into()
                        .unwrap();
                    core_changes += compare_hidden(
                        &format!("layer {layer} pos {pos} core"),
                        got.as_flattened(),
                        restored.as_flattened(),
                    )
                    .0;
                    gate_core(weights.norm, input.z, &mut got, math);
                    gate_core(weights.norm, input.z, &mut restored, math);
                    assert_eq!(
                        restored.as_flattened(),
                        &heads.as_chunks::<4096>().0[pos],
                        "layer {layer} pos {pos} gated from captured core"
                    );
                    actual_heads.extend_from_slice(got.as_flattened());
                }
                let mut output = |rows: &[u16]| -> Vec<Hidden> {
                    if let Some(probe) = &mut fp8 {
                        return proj.fp8_outputs(probe, rows);
                    }
                    rows.as_chunks::<4096>()
                        .0
                        .iter()
                        .map(|row| {
                            proj.output_batch(row.as_chunks::<128>().0.try_into().unwrap(), batch)
                                .unwrap()
                        })
                        .collect()
                };
                check(&actual_heads, &output(&actual_heads), &output(&heads));
                comparison.check(layer, &capture, &chunk_rows, &recurrent, &carry, math);
            }
        }
        println!(
            "GDN core changes {core_changes}; [GDN, attention] heads {head_changes:?}, outputs {output_changes:?}"
        );
        comparison.verify();
        assert_eq!((head_changes[1], output_changes[1]), (0, 0));
    });
}

fn relative_l2(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let mut diff = 0.;
    let mut power = 0.;
    for (&a, &b) in actual.iter().zip(reference) {
        diff += (f64::from(a) - f64::from(b)).powi(2);
        power += f64::from(b).powi(2);
    }
    let rel = (diff / power).sqrt();
    assert!(rel.is_finite());
    rel
}

// Hold each layer's input fixed, but carry its history forward without resets.
// This is a state diagnostic, not an alternative to the full sequence gate.
#[test]
#[ignore = "requires four-token stage capture, first shard and CUDA pointwise probe"]
fn prefill_boundary_state() {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let mut worst = 0f64;
    let mut gated_differences = 0;
    with_probe(|math| {
        for layer in 0..40 {
            let mixer = Mixer::attention(&mut shard, layer).unwrap();
            let mut inputs = Vec::new();
            for pos in 0..7 {
                let row = read_state(&capture, layer, pos, "before");
                let (branches, tail) = row.as_chunks::<2048>();
                assert_eq!(tail.len(), 0);
                inputs.push(
                    mixer
                        .mix_with(branches.try_into().unwrap(), math)
                        .unwrap()
                        .0,
                );
            }
            // Seppia omits the layer number for the first of each kind.
            let prefix = if matches!(layer, 0 | 3) {
                String::new()
            } else {
                format!("{layer}-")
            };
            let path = |pos, name: &str| capture.join(format!("{pos}-{prefix}{name}"));
            if layer % 4 == 3 {
                let proj = AttentionProjections::load(&mut shard, layer).unwrap();
                let mut cache = AttentionHistory::default();
                let mut heads = [[0; 256]; 16];
                for (pos, x) in inputs.iter().enumerate() {
                    let rows = proj.input(x).unwrap();
                    cache
                        .step(&proj.weights(), &rows.input(), &mut heads, math)
                        .unwrap();
                    let (k, v) = cache.last_kv().unwrap();
                    for (name, got) in [("kc", k), ("vc", v)] {
                        let bytes = std::fs::read(path(pos.max(4), name)).unwrap();
                        assert_eq!(bytes.len(), (pos.max(4) + 1) * 512);
                        let want = &bytes[pos * 512..(pos + 1) * 512];
                        assert_eq!(got.as_flattened(), want, "layer {layer} pos {pos} {name}");
                    }
                    if pos >= 4 {
                        let pool = std::fs::read(path(pos, "pool")).unwrap();
                        assert_eq!(
                            cache.pool().as_flattened(),
                            pool,
                            "layer {layer} pos {pos} pool"
                        );
                        let label = format!("layer {layer} pos {pos} attention");
                        let want = u16_file(path(pos, "attention"));
                        assert_eq!(
                            compare_hidden(&label, heads.as_flattened(), &want).0,
                            0,
                            "{label}"
                        );
                    }
                }
            } else {
                let proj = GdnProjections::load(&mut shard, layer).unwrap();
                let mut history = vec![[0f32; 8192]; 3];
                let mut carry: Vec<Matrix> = vec![[[0.; 128]; 128]; 32];
                let mut conv = [[0; 128]; 64];
                let mut heads = [[0; 128]; 32];
                for (pos, x) in inputs.iter().enumerate() {
                    let floats = |at, name: &str| {
                        let bytes = std::fs::read(path(at, name)).unwrap();
                        let (words, tail) = bytes.as_chunks::<4>();
                        assert_eq!(tail.len(), 0);
                        words
                            .iter()
                            .copied()
                            .map(f32::from_le_bytes)
                            .collect::<Vec<_>>()
                    };
                    if pos >= 4 {
                        let label = format!("layer {layer} pos {pos} history");
                        assert_eq!(
                            compare_f32(&label, history.as_flattened(), &floats(pos, "history")).0,
                            0,
                            "{label}"
                        );
                    }
                    let rows = proj.input(x).unwrap();
                    recurrent(
                        &proj.weights(),
                        &rows.input(),
                        history.as_mut_slice().try_into().unwrap(),
                        carry.as_mut_slice().try_into().unwrap(),
                        &mut conv,
                        &mut heads,
                        math,
                    );
                    if pos >= 3 {
                        let expected = if pos == 3 {
                            floats(4, "state")
                        } else {
                            floats(pos, "carry")
                        };
                        let got = carry.as_flattened().as_flattened();
                        let rel = relative_l2(got, &expected);
                        println!("layer {layer} pos {pos} carry rel {rel:e}");
                        worst = worst.max(rel);
                    }
                    if pos >= 4 {
                        let label = format!("layer {layer} pos {pos} gated");
                        let want = u16_file(path(pos, "gated"));
                        let got = heads.as_flattened();
                        gated_differences += compare_hidden(&label, got, &want).0;
                        let unpack = |v: &[u16]| v.iter().copied().map(bf).collect::<Vec<_>>();
                        assert!(relative_l2(&unpack(got), &unpack(&want)) <= 0.01, "{label}");
                    }
                }
            }
        }
    });
    println!("gated differences {gated_differences}, worst carry rel {worst:e}");
    assert!(worst <= 1e-4, "GDN carry relative L2");
}

#[test]
#[ignore = "requires multi-token prefill capture, both shards and the CUDA pointwise probe"]
fn prefill_then_decode() {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    run_sequence_with_probe(&capture, Sequence::FourTokenStages);
}

#[test]
#[ignore = "requires --prompt-tokens capture, both shards and the CUDA pointwise probe"]
fn prompt_then_decode_heads() {
    check_prompt_heads(false);
}

#[test]
#[ignore = "requires --prompt-tokens capture, both shards, CUDA pointwise and router GEMM probes"]
fn prompt_gemm_then_decode_heads() {
    check_prompt_heads(true);
}

#[test]
#[ignore = "4-, 33- or 64-token head capture, both shards and both CUDA probes"]
fn chunk_then_decode() {
    let (capture, prompt) = prompt_capture();
    assert!(matches!(prompt, 4 | 33 | 64));
    check_model(&capture, &[prompt]);
}

#[test]
#[ignore = "split prefill head capture, both shards and CUDA probes"]
fn split_then_decode() {
    let (capture, prompt) = prompt_capture();
    assert_eq!(prompt, 64);
    assert_eq!(
        std::fs::read_to_string(capture.join("prefill.tsv")).unwrap(),
        "0\t32\n32\t32\n"
    );
    check_model(&capture, &[32, 32]);
}

struct Kernels {
    router: RouterGemm,
    fp8: Option<fp8::Probe>,
}

impl ribn_models::arch::qwen4::sequence::PrefillKernels for Kernels {
    fn router(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]> {
        self.router.project(router, inputs)
    }
    fn ple(&mut self, weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16> {
        ple_gemm(weights, inputs)
    }
    fn fp8(&mut self) -> &mut dyn ribn_models::arch::qwen4::projections::fp8::Gemm {
        self.fp8.get_or_insert_with(fp8::Probe::new)
    }
}

#[test]
#[ignore = "both packed shards; host math only"]
fn failed_prefill_discards_partial_history() {
    use ribn_models::arch::qwen4::sequence::{PrefillKernels, Sequence};
    struct MissingScores;
    impl PrefillKernels for MissingScores {
        fn router(&mut self, _: &Router, _: &[Hidden]) -> Vec<[f32; 256]> {
            // Layer zero has already written its convolution and GDN state.
            vec![]
        }
        fn ple(&mut self, _: &[Hidden], _: &[Hidden]) -> Vec<u16> {
            unreachable!()
        }
        fn fp8(&mut self) -> &mut dyn ribn_models::arch::qwen4::projections::fp8::Gemm {
            unreachable!()
        }
    }
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let table = ple_table();
    let model = Sequence::new(&mut shard, &table).unwrap();
    let err = model
        .prefill(&[100, 297], &mut MissingScores, &mut Pointwise::host)
        .err()
        .unwrap();
    assert!(
        matches!(err, ribn_core::RibnError::InvalidArgument(ref msg) if msg.contains("router row count"))
    );
    let reset = Sequence::new(&mut shard, &table).unwrap();
    assert_eq!(reset.position(), 0);
}

fn ple_table() -> HostTable {
    HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
    .unwrap()
}

fn check_model(capture: &std::path::Path, schedule: &[usize]) {
    use ribn_models::arch::qwen4::sequence::Sequence;
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let table = ple_table();
    let prompt: usize = schedule.iter().sum();
    with_probe(|math| {
        let mut model = Sequence::new(&mut shard, &table).unwrap();
        let mut pos = 0;
        for &n in schedule {
            let tokens: Vec<_> = (pos..pos + n).map(seq_token).collect();
            let mut kernels = Kernels {
                router: RouterGemm::new(n),
                fp8: None,
            };
            let (next, head) = model.prefill(&tokens, &mut kernels, math).unwrap();
            kernels.router.finish();
            model = next;
            pos += n;
            assert_eq!(model.position(), pos);
            println!("prefill {n} -> {pos}");
            if pos == prompt {
                assert!(
                    check_head(capture, prompt, pos - 1, &head.mixed, &head.logits, true).unwrap()
                        < 0.001
                );
            }
        }
        for pos in prompt..prompt + 3 {
            let (next, head) = model.decode(seq_token(pos), math).unwrap();
            model = next;
            assert_eq!(model.position(), pos + 1);
            assert!(
                check_head(capture, prompt, pos, &head.mixed, &head.logits, true).unwrap() < 0.001
            );
        }
    });
}

fn prompt_capture() -> (PathBuf, usize) {
    let capture = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let corpus: serde_json::Value =
        serde_json::from_slice(&std::fs::read(capture.join("input.json")).unwrap()).unwrap();
    let ids = corpus[0]["token_ids"].as_array().unwrap();
    assert!((6..=516).contains(&ids.len()));
    for (pos, token) in ids.iter().enumerate() {
        assert_eq!(token, seq_token(pos), "capture token {pos}");
    }
    (capture, ids.len() - 4)
}

fn check_prompt_heads(gemm: bool) {
    let (capture, prompt) = prompt_capture();
    run_sequence_with_probe(&capture, Sequence::Heads { prompt, gemm });
}

#[test]
#[ignore = "requires decode-from-reset capture, both shards and the CUDA pointwise probe"]
fn decode_from_reset_sequence() {
    let capture = PathBuf::from(
        std::env::var_os("RIBN_QWEN4_DECODE_CAPTURE")
            .or_else(|| std::env::var_os("RIBN_QWEN4_CAPTURE"))
            .unwrap(),
    );
    run_sequence_with_probe(&capture, Sequence::DecodeReset);
}
