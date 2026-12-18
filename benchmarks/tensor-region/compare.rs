use std::{hint::black_box, time::Instant};

// LLVM 23 ranked, contiguous, zero-offset memref descriptor on a 64-bit host.
#[repr(C)]
struct Vector(*const f32, *const f32, i64, i64, i64);

impl Vector {
    fn new(p: *const f32, n: usize) -> Self {
        Self(p, p, 0, n as i64, 1)
    }
}

unsafe extern "C" {
    fn _mlir_ciface_swiglu(g: &Vector, u: &Vector, y: &Vector);
    fn _mlir_ciface_retain(a: &Vector, g: &Vector, u: &Vector, y: &Vector);
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(never)]
fn split(g: &[f32], u: &[f32], y: &mut [f32], a: &mut [f32]) {
    for (v, &x) in a.iter_mut().zip(g) {
        *v = silu(x);
    }
    for ((z, &v), &w) in y.iter_mut().zip(a.iter()).zip(u) {
        *z = v * w;
    }
}

#[inline(never)]
fn fused<const KEEP: bool>(g: &[f32], u: &[f32], y: &mut [f32], a: &mut [f32]) {
    for i in 0..g.len() {
        let v = silu(g[i]);
        if KEEP {
            a[i] = v;
        }
        y[i] = v * u[i];
    }
}

// Keep the two operators separate in source. Rust monomorphizes the lazy
// iterator chain, including the optional second output, before LLVM sees it.
#[inline(never)]
fn composed<const KEEP: bool>(g: &[f32], u: &[f32], y: &mut [f32], a: &mut [f32]) {
    let activated = g.iter().copied().map(silu);
    let observed = activated.enumerate().map(|(i, v)| {
        if KEEP {
            a[i] = v;
        }
        v
    });
    let product = observed.zip(u).map(|(v, w)| v * w);
    for (dst, value) in y.iter_mut().zip(product) {
        *dst = value;
    }
}

#[derive(Clone, Copy, Debug)]
enum Plan {
    Split,
    Fused,
    Composed,
    Mlir,
}

impl Plan {
    fn run<const KEEP: bool>(self, g: &[f32], u: &[f32], y: &mut [f32], a: &mut [f32]) {
        let n = g.len();
        assert_eq!((u.len(), y.len()), (n, n));
        if KEEP || matches!(self, Self::Split) {
            assert_eq!(a.len(), n);
        }
        match self {
            Self::Split => split(g, u, y, a),
            Self::Fused => fused::<KEEP>(g, u, y, a),
            Self::Composed => composed::<KEEP>(g, u, y, a),
            Self::Mlir => {
                let gate = Vector::new(g.as_ptr(), n);
                let up = Vector::new(u.as_ptr(), n);
                let out = Vector::new(y.as_mut_ptr(), n);
                // SAFETY: separate, live contiguous buffers of equal length; this
                // synchronous region reads only gate/up and writes only out/saved.
                unsafe {
                    if KEEP {
                        let saved = Vector::new(a.as_mut_ptr(), n);
                        _mlir_ciface_retain(&saved, &gate, &up, &out);
                    } else {
                        _mlir_ciface_swiglu(&gate, &up, &out);
                    }
                }
            }
        }
    }
}

fn compare<const KEEP: bool>(n: usize) {
    let g: Vec<_> = (0..n).map(|i| (i % 2053) as f32 / 64.0 - 16.0).collect();
    let u: Vec<_> = (0..n).map(|i| (i % 103) as f32 / 17.0 - 3.0).collect();
    let expected: Vec<_> = g.iter().map(|&x| silu(x)).collect();
    let mut a = vec![0.; n];
    let mut y = vec![0.; n];
    let plans = [Plan::Split, Plan::Fused, Plan::Composed, Plan::Mlir];
    let mut times = plans.map(|_| Vec::new());
    let reps = (524288 / n).max(1);
    for round in 0..=12 {
        for j in 0..plans.len() {
            let i = (round + j) % plans.len();
            let plan = plans[i];
            let saved = if KEEP || i == 0 { &mut a[..] } else { &mut [] };
            y.fill(f32::NAN);
            saved.fill(f32::NAN);
            plan.run::<KEEP>(&g, &u, &mut y, saved);
            for k in 0..n {
                assert_eq!(
                    y[k].to_bits(),
                    (expected[k] * u[k]).to_bits(),
                    "{plan:?} at {k}"
                );
                if KEEP {
                    assert_eq!(saved[k].to_bits(), expected[k].to_bits());
                }
            }
            let start = Instant::now();
            for _ in 0..reps {
                plan.run::<KEEP>(
                    black_box(&g),
                    black_box(&u),
                    black_box(&mut y),
                    black_box(&mut *saved),
                );
            }
            if round != 0 {
                times[i].push(start.elapsed().as_nanos() as f64 / (n * reps) as f64);
            }
        }
    }
    print!("n={n} retained={KEEP}");
    for (plan, mut samples) in plans.into_iter().zip(times) {
        samples.sort_by(f64::total_cmp);
        let median = (samples[5] + samples[6]) / 2.0;
        print!(" {plan:?}={median:.3} ns/element");
    }
    println!();
}

fn main() {
    for n in [512, 16384, 32769, 1048576] {
        compare::<false>(n);
        compare::<true>(n);
    }
}
