//! Component comparisons only. No model registration or generation.
use ribn_core::{HostTable, dtype::f32_to_bf16};
use ribn_models::arch::qwen4::{IndexTail, PleHistory, delta_step, select_blocks};

const IDS: [u32; 7] = [42, 101, 248_046, 7, 248_044, 7, 101];

#[test]
fn ple_boundaries_match_seppia_hash_tokens() {
    let mut history = PleHistory::default();
    let rows = IDS.map(|id| history.push(id).unwrap());
    assert_eq!(
        rows[3],
        [
            2_008_931,
            18_023_364,
            26_981_715,
            33_907_302,
            43_152_858,
            56_175_361,
            60_383_757,
            78_413_616,
            88_309_670,
            90_225_016,
            107_520_101,
            113_801_384,
            127_763_260,
            134_193_903,
            145_811_437,
            158_488_263
        ]
    );
    assert_eq!(rows[5], PleHistory::default().push(7).unwrap());
    assert_eq!(
        rows[6],
        [
            3_144_853,
            13_286_380,
            25_388_510,
            39_482_223,
            43_590_431,
            52_936_813,
            63_803_425,
            77_301_333,
            89_994_990,
            98_648_577,
            103_227_627,
            117_627_216,
            129_060_967,
            139_444_190,
            143_483_322,
            151_866_138
        ]
    );
    let mut saved = history;
    assert!(history.push(248_320).is_err());
    assert_eq!(saved.push(1).unwrap(), history.push(1).unwrap());
}

#[test]
#[ignore = "requires the pinned UD-IQ4_XS second shard"]
fn ple_payload() {
    let path = std::env::var_os("RIBN_PLE_SHARD").unwrap();
    let table = HostTable::open_iq4_nl_shard(
        path.as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
    .unwrap();
    let mut history = PleHistory::default();
    let mut out = [[0.; 128]; 16];
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for id in IDS {
        history.gather(id, &table, &mut out).unwrap();
        for byte in out.iter().flatten().flat_map(|v| v.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    // FNV-1a of independent FP32 decode of the 112 upstream-selected rows.
    assert_eq!(hash, 0x41c6_ab09_d0c8_5c48);
}

fn input(t: usize, seed: usize) -> [u16; 128] {
    std::array::from_fn(|j| {
        let i = t * 128 + j;
        f32_to_bf16((((i * seed + i / 37) % 127) as f32 - 63.) / 64.)
    })
}

#[test]
fn complete_blocks_only_and_stable_ties() {
    let mut tail = IndexTail::default();
    let mut keys = Vec::new();
    for t in 0..2052 {
        if let Some(key) = tail.push(&input(t, 29), &[1.; 128]) {
            keys.push(key);
        }
        assert_eq!(keys.len(), (t + 1) / 4);
    }
    let q = [[0; 128]; 4];
    for n in [2048, 2049, 2052] {
        let selected = select_blocks(&q, &keys, n).unwrap();
        assert!(selected.iter().map(|x| x.0).eq(0..512));
    }
    assert!(select_blocks(&q, &keys[..512], 2052).is_err());
    keys[0][0] = 127;
    assert!(select_blocks(&q, &keys, 2052).is_err());
}

#[test]
fn sparse_cutoff_keeps_earliest_ids_among_equal_scores() {
    let mut q = [[0; 128]; 4];
    q[0][0] = f32_to_bf16(1.);
    let mut keys = vec![[0; 128]; 4096];
    for (i, key) in keys.iter_mut().enumerate() {
        // Interleave 256 high scores, 768 tied candidates, and zeros.
        key[0] = match i % 16 {
            15 => 0x40,         // 2
            3 | 7 | 11 => 0x38, // 1
            _ => 0,
        };
    }
    let selected = select_blocks(&q, &keys, keys.len() * 4).unwrap();
    let scale = 1. / 128f32.sqrt();
    let high = (15..4096).step_by(16).map(|i| (i, 2. * scale));
    let tied = (3..4096)
        .step_by(4)
        .filter(|i| i % 16 != 15)
        .take(256)
        .map(|i| (i, scale));
    assert!(selected.into_iter().eq(high.chain(tied)));
}

#[test]
fn one_head_carries_the_delta_across_steps() {
    let mut state: Box<[[f32; 128]; 128]> =
        vec![[0.; 128]; 128].into_boxed_slice().try_into().unwrap();
    let mut key = [0; 128];
    key[3] = f32_to_bf16(1.);
    let mut value = [0; 128];
    value[7] = f32_to_bf16(2.);
    let _ = delta_step(&mut state, &key, &key, &value, 0., 0.5);
    let out = delta_step(
        &mut state,
        &key,
        &key,
        &[0; 128],
        -std::f32::consts::LN_2,
        0.5,
    );
    let norm = (1. + 1e-6f64).sqrt();
    let expected = (1. / norm) * 0.5 * (1. - 0.5 / norm.powi(2));
    assert!((f64::from(state[7][3]) - expected).abs() < 1e-6);
    assert!((f64::from(out[7]) - expected / norm / 128f64.sqrt()).abs() < 1e-6);
}

fn word(data: &mut &[u8]) -> u32 {
    u32::from_le_bytes(data.split_off(..4).unwrap().try_into().unwrap())
}

fn error(data: &mut &[u8], values: impl Iterator<Item = f32>) -> f32 {
    values
        .map(|x| {
            let y = f32::from_bits(word(data));
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires benchmarks/qwen4_reference.cu output"]
fn seppia_components() {
    let bytes = std::fs::read(std::env::var_os("RIBN_QWEN4_ORACLE").unwrap()).unwrap();
    let mut data = bytes.as_slice();
    let mut state: Box<[[f32; 128]; 128]> =
        vec![[0.; 128]; 128].into_boxed_slice().try_into().unwrap();
    let out = (0..17).flat_map(|t| {
        delta_step(
            &mut state,
            &input(t, 7),
            &input(t, 13),
            &input(t, 23),
            -((t % 5) as f32) / 16.,
            (t % 7 + 1) as f32 / 8.,
        )
    });
    let output_error = error(&mut data, out);
    let state_error = error(&mut data, state.iter().flatten().copied());
    eprintln!("GDN max absolute error: output {output_error:e}, state {state_error:e}");
    assert!(output_error < 1e-5 && state_error < 1e-5);
    let mut tail = IndexTail::default();
    let mut keys = Vec::new();
    let weights = std::array::from_fn(|i| 0.5 + (i % 11) as f32 / 16.);
    let q = std::array::from_fn(|i| input(i, 31));
    let mut start = 0;
    for end in [2047, 2048, 2049, 2052] {
        keys.extend((start..end).filter_map(|t| tail.push(&input(t, 29), &weights)));
        start = end;
        if end <= 2048 {
            continue;
        }
        let reference = data.split_off(..keys.len() * 128).unwrap();
        let mismatches = keys
            .iter()
            .flatten()
            .zip(reference)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("{end}: {mismatches} mismatched FP8 bytes");
        let scores: Vec<_> = (0..keys.len())
            .map(|_| f32::from_bits(word(&mut data)))
            .collect();
        let count = word(&mut data) as usize;
        assert_eq!(count, 512);
        let ids: Vec<_> = (0..count).map(|_| word(&mut data) as usize).collect();
        let selected = select_blocks(&q, &keys, end).unwrap();
        let mut max = 0f32;
        for &(i, score) in &selected {
            assert!(scores[i].is_finite());
            max = max.max((score - scores[i]).abs());
        }
        eprintln!(
            "{end}: max score error {max:e}; rank differences {}",
            selected
                .iter()
                .zip(&ids)
                .filter(|(a, b)| a.0 != **b)
                .count()
        );
        for (i, (x, y)) in keys
            .iter()
            .flatten()
            .zip(reference)
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .take(8)
        {
            eprintln!("block {} col {} {x} vs {y}", i / 128, i % 128);
        }
        assert_eq!(mismatches, 0);
        assert!(max < 1e-5);
        assert!(selected.iter().map(|x| x.0).eq(ids));
    }
    assert_eq!(data.len(), 0);
}
