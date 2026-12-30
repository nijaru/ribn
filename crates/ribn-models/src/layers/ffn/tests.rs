use super::*;
use crate::layers::WeightBindings;
use ribn_core::{CpuRefBackend, GpuOps, StateLayout, WeightFormat, WeightView};

const X: [f32; 4] = [1., -2., 0.5, 1.];
const G: [f32; 6] = [1., 0., 0., 1., 1., -1.];
const U: [f32; 6] = [0., 1., 1., 0., -1., -1.];
const D: [f32; 6] = [1., -1., 0.5, 0., 2., 1.];

fn fixture() -> Result<(CpuRefBackend, WeightBindings, TensorView, TensorViewMut)> {
    let mut cpu = CpuRefBackend::new(StateLayout::new(vec![], 1)?, 512)?;
    let mut weights = WeightBindings::new();
    for (name, data, shape) in [("g", G, [3, 2]), ("u", U, [3, 2]), ("d", D, [2, 3])] {
        weights.insert(
            name.into(),
            WeightView {
                buffer: cpu.register_f32(&data),
                scales: None,
                format: WeightFormat::Dense(ACTIVATION_DTYPE),
                shape: shape.to_vec(),
            },
        );
    }
    let x = cpu.scratch().alloc_range(16)?;
    for (dst, v) in cpu
        .scratch()
        .bytes_mut(x)?
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(X)
    {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    let out = cpu.scratch().alloc_range(16)?;
    Ok((
        cpu,
        weights,
        view(x, ACTIVATION_DTYPE, vec![2, 2]),
        view_mut(out, ACTIVATION_DTYPE, vec![2, 2]),
    ))
}

// Expand the fixture's three projections by hand, independently of linear and its layout.
fn reference(activation: GatedActivation) -> Vec<f64> {
    X.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|row| {
            let (a, b) = (f64::from(row[0]), f64::from(row[1]));
            let f = |x: f64| match activation {
                GatedActivation::GeGlu => {
                    x * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3))).tanh())
                        / 2.
                }
                GatedActivation::SwiGl => x / (1. + (-x).exp()),
            };
            let (first, second, third) = (f(a) * b, f(b) * a, f(a - b) * (-a - b));
            [first - second + third / 2., 2. * second + third]
        })
        .collect()
}

#[test]
fn ordinary_prepared_and_retained_gate_agree() -> Result<()> {
    for activation in [GatedActivation::GeGlu, GatedActivation::SwiGl] {
        let (mut cpu, weights, x, out) = fixture()?;
        let result = TensorView {
            buffer: out.buffer,
            ..x.clone()
        };
        let mut ctx = LayerCtx::new(&weights, &mut cpu);
        match activation {
            GatedActivation::GeGlu => GeGluFfn::new("g", "u", "d").forward(&mut ctx, &x, &out)?,
            GatedActivation::SwiGl => SwiGluFfn::new("g", "u", "d").forward(&mut ctx, &x, &out)?,
        }
        let ordinary = cpu.read_tensor_f32(&result)?;
        for (&actual, expected) in ordinary.iter().zip(reference(activation)) {
            assert!(
                (f64::from(actual) - expected).abs() < 1e-6,
                "{actual} vs {expected}"
            );
        }
        let gate = cpu.scratch().alloc_range(24)?;
        let up = cpu.scratch().alloc_range(24)?;
        let extra = cpu.scratch().alloc_range(24)?;
        let used = cpu.scratch().used();
        for activated in [None, Some(extra)] {
            let BufferRef::Scratch(dst) = out.buffer else {
                unreachable!()
            };
            cpu.scratch().bytes_mut(dst)?.fill(0xff);
            gated_forward(
                &mut LayerCtx::new(&weights, &mut cpu),
                activation,
                "g",
                "u",
                "d",
                &x,
                &out,
                Some(Workspace {
                    gate,
                    up,
                    activated,
                    merge: None,
                }),
            )?;
            assert_eq!(cpu.read_tensor_f32(&result)?, ordinary);
            assert_eq!(cpu.read_tensor_f32(&x)?, X);
            // The residual is a later consumer of x, not part of the FFN.
            cpu.residual_add(&out, &x, 1.0)?;
            for ((actual, expected), input) in cpu
                .read_tensor_f32(&result)?
                .into_iter()
                .zip(reference(activation))
                .zip(X)
            {
                assert!((f64::from(actual) - (expected + f64::from(input))).abs() < 1e-6);
            }
            assert_eq!(cpu.scratch().used(), used);
            if activated.is_some() {
                assert_eq!(
                    cpu.read_tensor_f32(&view(gate, ACTIVATION_DTYPE, vec![2, 3]))?,
                    [1., -2., 3., 0.5, 1., -0.5]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_bindings_fail_before_any_write() -> Result<()> {
    let (mut cpu, weights, x, out) = fixture()?;
    let gate = cpu.scratch().alloc_range(24)?;
    let up = cpu.scratch().alloc_range(24)?;
    let all = ScratchSlice {
        offset: 0,
        len: cpu.scratch().used(),
    };
    let before = cpu.scratch().bytes(all)?.to_vec();
    let mut reject =
        |weights: &WeightBindings, x: &TensorView, out: &TensorViewMut, up, activated| {
            let result = gated_forward(
                &mut LayerCtx::new(weights, &mut cpu),
                GatedActivation::GeGlu,
                "g",
                "u",
                "d",
                x,
                out,
                Some(Workspace {
                    gate,
                    up,
                    activated,
                    merge: None,
                }),
            );
            assert!(matches!(
                result,
                Err(RibnError::InvalidArgument(_) | RibnError::InvalidConfig(_))
            ));
            assert_eq!(cpu.scratch().bytes(all).unwrap(), before);
        };
    for offset in [
        0,
        64,
        gate.offset,
        gate.offset + 20,
        up.offset - 1,
        up.offset + 4,
        usize::MAX - 3,
    ] {
        reject(&weights, &x, &out, ScratchSlice { offset, ..up }, None);
    }
    reject(&weights, &x, &out, ScratchSlice { len: 23, ..up }, None);
    reject(&weights, &x, &out, up, Some(gate));
    reject(
        &weights,
        &x,
        &TensorViewMut {
            buffer: x.buffer,
            ..out.clone()
        },
        up,
        None,
    );
    reject(
        &weights,
        &x,
        &TensorViewMut {
            shape: vec![4],
            ..out.clone()
        },
        up,
        None,
    );
    for shape in [vec![4], vec![0, 2], vec![usize::MAX, 2]] {
        reject(
            &weights,
            &TensorView {
                shape: shape.clone(),
                ..x.clone()
            },
            &TensorViewMut {
                shape,
                ..out.clone()
            },
            up,
            None,
        );
    }
    for (name, shape) in [("g", vec![3, 1]), ("u", vec![3]), ("d", vec![3, 2])] {
        let mut malformed = weights.clone();
        malformed.insert(
            name.into(),
            WeightView {
                shape,
                ..weights.get(name)?.clone()
            },
        );
        reject(&malformed, &x, &out, up, None);
    }
    Ok(())
}
