//! Replay real, teacher-forced projected rows. Never check captures into git.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_models::arch::qwen4::decode::{
    AttentionHistory, AttentionInput, AttentionWeights, GdnInput, GdnWeights, Matrix, recurrent,
};
use std::path::PathBuf;

struct Capture(PathBuf, usize);
impl Capture {
    fn read(&self, name: &str) -> Vec<u8> {
        let path = self.0.join(format!("{}-{name}", self.1));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }
    fn values<T, const N: usize>(&self, name: &str, parse: fn([u8; N]) -> T) -> Vec<T> {
        let bytes = self.read(name);
        let (words, tail) = bytes.as_chunks::<N>();
        assert_eq!(tail.len(), 0);
        words.iter().copied().map(parse).collect()
    }
    fn floats(&self, name: &str) -> Vec<f32> {
        self.values(name, f32::from_le_bytes)
    }
    fn bf16(&self, name: &str) -> Vec<u16> {
        self.values(name, u16::from_le_bytes)
    }
    fn emit(&self, name: &str, row: &[u16]) {
        let bytes: Vec<_> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = self.0.join(format!("{}-rust-{name}", self.1));
        if std::env::var_os("RIBN_EMIT_ROWS").is_some() {
            std::fs::write(path, bytes).unwrap();
        } else if path.try_exists().unwrap() {
            assert!(
                std::fs::read(path).unwrap() == bytes,
                "stale projection input: {name}"
            );
        }
    }
    fn check(&self, name: &str, actual: impl Iterator<Item = f32>, limit: f64) {
        let expected = if name == "carry" {
            self.floats(name)
        } else {
            self.bf16(name).into_iter().map(bf).collect()
        };
        let got: Vec<_> = actual.collect();
        assert_eq!(got.len(), expected.len());
        let mut diff = 0.;
        let mut power = 0.;
        let mut peak = 0f64;
        for (a, b) in got.into_iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            let err = f64::from(a) - f64::from(b);
            diff += err * err;
            peak = peak.max(err.abs());
            power += f64::from(b).powi(2);
        }
        let rel = (diff / power).sqrt();
        eprintln!("{} {name}: relative L2 {rel:e}, max abs {peak:e}", self.1);
        assert!(rel <= limit, "{} {name}: {rel:e}", self.1);
    }
}

fn fixed<T, const N: usize>(v: &[T]) -> &[T; N] {
    v.try_into().unwrap()
}
fn rows<T, const N: usize>(v: &[T]) -> &[[T; N]] {
    let (rows, tail) = v.as_chunks();
    assert_eq!(tail.len(), 0);
    rows
}
fn prefix<T: Copy, const N: usize>(v: &[T], count: usize) -> Vec<[[T; N]; 2]> {
    rows(rows(v))[..count].to_vec()
}

#[test]
#[ignore = "requires pinned Seppia decode capture"]
fn recurrent_continuation() {
    let mut c = Capture(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap().into(), 2050);
    let mut state: Vec<Matrix> = rows(rows::<_, 128>(&c.floats("state"))).to_vec();
    let mut history = rows::<_, 8192>(&c.floats("history")).to_vec();
    let mut conv = [[0; 128]; 64];
    let mut gated = [[0; 128]; 32];
    for pos in 2050..=2053 {
        c.1 = pos;
        assert_eq!(history.as_slice().as_flattened(), c.floats("history"));
        recurrent(
            &GdnWeights {
                filter: fixed(rows(&c.floats("filter"))),
                negative_rate: fixed(&c.floats("neg")),
                bias: fixed(&c.floats("bias")),
                norm: fixed(&c.floats("norm")),
            },
            &GdnInput {
                qkv: fixed(&c.bf16("x")),
                z: fixed(rows(&c.bf16("z"))),
                a: fixed(&c.bf16("a")),
                b: fixed(&c.bf16("b")),
            },
            history.as_mut_slice().try_into().unwrap(),
            state.as_mut_slice().try_into().unwrap(),
            &mut conv,
            &mut gated,
            &mut ribn_models::arch::qwen4::Pointwise::host,
        );
        c.check("conv", conv.iter().flatten().copied().map(bf), 0.001);
        c.check("carry", state.iter().flatten().flatten().copied(), 0.0001);
        c.check("gated", gated.iter().flatten().copied().map(bf), 0.01);
        c.emit("gated", gated.as_flattened());
    }
}

#[test]
#[ignore = "requires pinned Seppia decode capture"]
fn sparse_continuation() {
    let mut c = Capture(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap().into(), 2050);
    let mut cache = AttentionHistory::restore(
        prefix(&c.read("kc"), 2050),
        prefix(&c.read("vc"), 2050),
        rows(&c.read("pool")).to_vec(),
        &rows(&c.floats("tail"))[..2],
    )
    .unwrap();
    let mut out = [[0; 256]; 16];
    for pos in 2050..=2053 {
        c.1 = pos;
        let blocks = cache
            .step(
                &AttentionWeights {
                    query: fixed(&c.floats("qw")),
                    key: fixed(&c.floats("kw")),
                    index_query: fixed(&c.floats("iqw")),
                    index_key: fixed(&c.floats("ikw")),
                },
                &AttentionInput {
                    query_gate: fixed(rows(&c.bf16("qg"))),
                    key: fixed(rows(&c.bf16("k"))),
                    value: fixed(rows(&c.bf16("v"))),
                    index_query: fixed(rows(&c.bf16("iq"))),
                    index_key: fixed(&c.bf16("ik")),
                },
                &mut out,
                &mut ribn_models::arch::qwen4::Pointwise::host,
            )
            .unwrap();
        let (k, v) = cache.last_kv().unwrap();
        assert_eq!(k.as_flattened(), &c.read("kc")[pos * 512..]);
        assert_eq!(v.as_flattened(), &c.read("vc")[pos * 512..]);
        assert_eq!(cache.pool().as_flattened(), c.read("pool"));
        let expected = c.values("blocks", u32::from_le_bytes);
        let different = blocks
            .iter()
            .zip(&expected)
            .filter(|(a, b)| **a != **b as usize)
            .count();
        eprintln!("{pos}: {different} rank differences");
        assert!(
            blocks
                .iter()
                .copied()
                .eq(expected.into_iter().map(|i| i as usize))
        );
        c.check("attention", out.iter().flatten().copied().map(bf), 0.01);
        c.emit("attention", out.as_flattened());
    }
}

#[test]
#[ignore = "requires the second pass through the pinned output projections"]
fn projected_outputs() {
    let dir = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    for pos in 2050..=2053 {
        let c = Capture(dir.clone(), pos);
        for name in ["gated-project", "attention-project"] {
            let trial = c.bf16(&format!("{name}-rust"));
            assert_eq!(trial.len(), 2048);
            c.check(name, trial.into_iter().map(bf), 0.01);
        }
    }
}

#[test]
fn recurrent_uses_tiled_keys_and_shifts_raw_history() {
    let zero = vec![0f32; 32 * 128 * 128];
    let mut state: Vec<Matrix> = rows(rows::<_, 128>(&zero)).to_vec();
    let mut filters = vec![[0., 0., 0., 1.]; 8192];
    filters[128][2] = 1.;
    let weights = GdnWeights {
        filter: fixed(&filters),
        negative_rate: &[-1.; 32],
        bias: &[0.; 32],
        norm: &[1.; 128],
    };
    let mut history = rows::<_, 8192>(&zero[..3 * 8192]).to_vec();
    let mut conv = [[0; 128]; 64];
    let mut out = [[0; 128]; 32];
    let mut x = [0; 8192];
    // Only Q/K head 1 is active. Heads 1 and 17 must both see it.
    for slot in [1, 17, 33, 34, 49] {
        x[slot * 128] = bits(1.);
    }
    recurrent(
        &weights,
        &GdnInput {
            qkv: &x,
            z: &[[0; 128]; 32],
            a: &[0; 32],
            b: &[0; 32],
        },
        history.as_mut_slice().try_into().unwrap(),
        state.as_mut_slice().try_into().unwrap(),
        &mut conv,
        &mut out,
        &mut ribn_models::arch::qwen4::Pointwise::host,
    );
    assert_eq!(history[2][128].to_bits(), 1f32.to_bits());
    assert_ne!(conv[1][0], bits(1.));
    assert!(bf(out[1][0]) > 0.);
    assert_eq!(out[1], out[17]);
    assert_eq!(out[2], [0; 128]);

    // Resume from the raw convolution rows and carry. Read the previous Q
    // through the lag-one tap, with no new K/V, so only decay can change S.
    let mut resumed = state.clone();
    let mut prior = history.clone();
    recurrent(
        &weights,
        &GdnInput {
            qkv: &[0; 8192],
            z: &[[0; 128]; 32],
            a: &[0; 32],
            b: &[0; 32],
        },
        prior.as_mut_slice().try_into().unwrap(),
        resumed.as_mut_slice().try_into().unwrap(),
        &mut conv,
        &mut out,
        &mut ribn_models::arch::qwen4::Pointwise::host,
    );
    assert_eq!(prior[1][128].to_bits(), 1f32.to_bits());
    assert_eq!(prior[2][128].to_bits(), 0);
    assert!(bf(out[1][0]) > 0.);
    assert_eq!(out[1], out[17]);
    assert!(state[1][0][0] > 0.);
    for (before, after) in state
        .as_flattened()
        .as_flattened()
        .iter()
        .zip(resumed.as_flattened().as_flattened())
    {
        assert_eq!((before * 0.5).to_bits(), after.to_bits());
    }
}

// All-zero queries make the result an independently checkable mean. Only
// the appended rows carry values. The index query uses a non-rotary channel.
fn append(cache: &mut AttentionHistory, index_query: f32) -> ribn_core::Result<(Vec<usize>, u16)> {
    let mut query = [0; 128];
    query[127] = bits(index_query);
    let mut out = [[0; 256]; 16];
    let blocks = cache.step(
        &AttentionWeights {
            query: &[1.; 256],
            key: &[1.; 256],
            index_query: &[1.; 128],
            index_key: &[1.; 128],
        },
        &AttentionInput {
            query_gate: &[[0; 512]; 16],
            key: &[[0; 256]; 2],
            value: &[[bits(2.); 256]; 2],
            index_query: &[query; 4],
            index_key: &[0; 128],
        },
        &mut out,
        &mut ribn_models::arch::qwen4::Pointwise::host,
    )?;
    Ok((blocks, out[0][0]))
}

fn marked_prefix(n: usize) -> AttentionHistory {
    let kv = vec![[[0; 256]; 2]; n];
    let mut suffix = vec![[0.; 128]; n % 4];
    suffix[0][127] = 1.;
    AttentionHistory::restore(kv.clone(), kv, vec![[0; 128]; n / 4], &suffix).unwrap()
}

#[test]
fn restored_tail_crosses_direct_and_sparse_thresholds() {
    for boundary in [256, 2048] {
        let mut cache = marked_prefix(boundary - 2);
        for added in 1..=3 {
            let n = boundary - 2 + added;
            let (blocks, value) = append(&mut cache, 1.).unwrap();
            assert_eq!(value, bits(added as f32 / n as f32), "visible: {n}");
            assert_eq!(cache.pool().len(), n / 4);
            if n <= 2048 {
                assert!(blocks.into_iter().eq(0..n / 4));
            } else {
                // The block completed at 2048 includes the restored raw key.
                // Rank it first, with the last unpooled token still visible.
                assert_eq!(blocks[0], 511);
                assert!(blocks[1..].iter().copied().eq(0..511));
            }
        }
    }
}

#[test]
fn failed_sparse_selection_can_retry_the_same_block_completion() {
    let mut cache = marked_prefix(2051);
    assert!(append(&mut cache, f32::NAN).is_err());
    assert_eq!(cache.pool().len(), 512);
    assert_eq!(cache.last_kv().unwrap().1[0][0], 0);
    let (blocks, value) = append(&mut cache, 1.).unwrap();
    assert_eq!(cache.pool().len(), 513);
    assert_eq!(blocks[0], 512);
    assert!(blocks[1..].iter().copied().eq(0..511));
    // One old block was evicted from the selection, not from the cache.
    assert_eq!(value, bits(1. / 2048.));
}

#[test]
fn unpooled_tokens_contribute_without_a_complete_block() {
    assert!(AttentionHistory::restore(vec![], vec![], vec![], &[[0.; 128]]).is_err());
    let mut cache = AttentionHistory::restore(vec![], vec![], vec![], &[]).unwrap();
    let mut out = [[0; 256]; 16];
    let w = AttentionWeights {
        query: &[1.; 256],
        key: &[1.; 256],
        index_query: &[1.; 128],
        index_key: &[1.; 128],
    };
    let x = AttentionInput {
        query_gate: &[[0; 512]; 16],
        key: &[[0; 256]; 2],
        value: &[[0; 256]; 2],
        index_query: &[[0; 128]; 4],
        index_key: &[0; 128],
    };
    for step in 1..=5 {
        let values = [[bits(step as f32); 256], [bits(2. * step as f32); 256]];
        let x = AttentionInput {
            value: &values,
            ..x
        };
        let blocks = cache
            .step(
                &w,
                &x,
                &mut out,
                &mut ribn_models::arch::qwen4::Pointwise::host,
            )
            .unwrap();
        assert_eq!(blocks.len(), step / 4);
        assert_eq!(out[0][0], bits((step + 1) as f32 / 4.));
        assert_eq!(out[15][0], bits((step + 1) as f32 / 2.));
    }
}
