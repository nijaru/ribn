use super::*;
use crate::layers::WeightBindings;
use ribn_core::{CpuRefBackend, GpuOps, StateLayout, WeightView};

#[test]
fn scratch_accounts_for_every_routed_row() -> Result<()> {
    let block = MoeBlock::new("router", "gu", "down", 4, 2, GatedActivation::GeGlu)?;
    let mut arena = ribn_core::ScratchArena::new(1024, 64)?;
    let [_, _, _, _, gate_up, act] =
        block.alloc_buffers(3, 5, ACTIVATION_DTYPE, |n| arena.alloc_range(n))?;
    assert_eq!(gate_up.len, 3 * 2 * 10 * 4);
    assert_eq!(act.len, 3 * 2 * 5 * 4);
    assert!(
        block
            .alloc_buffers(3, usize::MAX, ACTIVATION_DTYPE, |_| unreachable!())
            .is_err()
    );
    Ok(())
}

#[test]
fn routes_mix_only_after_expert_down_projection() -> Result<()> {
    for activation in [GatedActivation::SwiGl, GatedActivation::GeGlu] {
        let mut cpu = CpuRefBackend::new(StateLayout::new(vec![], 1)?, 2048)?;
        let mut weights = WeightBindings::new();
        for (name, shape, data) in [
            ("router", vec![2, 2], &[0., 1., 0., 0.][..]),
            ("gu", vec![2, 2, 2], &[1., 0., 0., 1., 0., 1., 1., 0.]),
            ("down", vec![2, 2, 1], &[1., 2., 1., -1.]),
        ] {
            weights.insert(
                name.into(),
                WeightView {
                    buffer: cpu.register_f32(data),
                    scales: None,
                    format: WeightFormat::Dense(ACTIVATION_DTYPE),
                    shape,
                },
            );
        }
        let input = [1., 0., 2., 1., 0.5, -1.];
        let x = TensorView {
            buffer: cpu.register_f32(&input),
            dtype: ACTIVATION_DTYPE,
            shape: vec![3, 2],
        };
        let dst = cpu.scratch().alloc_range(24)?;
        let block = MoeBlock::new("router", "gu", "down", 2, 2, activation)?;
        block.forward(
            &mut LayerCtx::new(&weights, &mut cpu),
            &x,
            &view_mut(dst, ACTIVATION_DTYPE, vec![3, 2]),
        )?;
        let output = cpu.read_tensor_f32(&view(dst, ACTIVATION_DTYPE, vec![3, 2]))?;
        // Equal routes: (gate, up) are (1,0) and (0,1). Neither can contribute.
        assert_eq!(&output[..2], &[0., 0.]);
        let activate = |v: f64| match activation {
            GatedActivation::SwiGl => v / (1. + (-v).exp()),
            GatedActivation::GeGlu => {
                0.5 * v
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v.powi(3))).tanh())
            }
        };
        for (&[a, b], actual) in input
            .as_chunks::<2>()
            .0
            .iter()
            .zip(output.as_chunks::<2>().0)
        {
            let (a, b) = (f64::from(a), f64::from(b));
            let prob = 1. / (1. + (-b).exp());
            let first = prob * activate(a) * b;
            let second = (1. - prob) * activate(b) * a;
            for (&value, expected) in actual.iter().zip([first + second, 2. * first - second]) {
                assert!(
                    (f64::from(value) - expected).abs() < 1e-6,
                    "{activation:?}: {value} vs {expected}"
                );
            }
        }
    }
    Ok(())
}
