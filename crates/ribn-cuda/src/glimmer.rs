//! Differential test only. Stream one projection at a time through the GPU;
//! the host reference owns the remaining operations and attention history.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use ribn_models::arch::glimmer::reference;

fn projection() -> impl Fn(&[u8], &[Vec<f32>]) -> Vec<Vec<f32>> {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let module = ctx.load_module(crate::kernels().unwrap()).unwrap();
    let kernel = module.load_function("glimmer_q4k").unwrap();
    move |packed, rows| {
        let width = rows[0].len();
        assert!(matches!(width, 4096 | 6656 | 19968));
        assert!(matches!(rows.len(), 1 | 4));
        assert!(rows.iter().all(|row| row.len() == width));
        let blocks = width / 256;
        let stride = blocks * 144;
        assert!(packed.len().is_multiple_of(stride));
        let cols = packed.len() / stride;
        assert!((1..=202_048).contains(&cols));
        let weights = stream.clone_htod(packed).unwrap();
        let input = rows.concat();
        let x = stream.clone_htod(&input).unwrap();
        let mut y = stream.alloc_zeros::<f32>(rows.len() * cols).unwrap();
        let cfg = LaunchConfig {
            grid_dim: (cols as u32, rows.len() as u32, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one warp per output element, complete 144-byte blocks and
        // 256 input floats per block. Checked dimensions fit kernel indexing.
        // Copies, launch and readback share a stream and all slices live through it.
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&weights)
                .arg(&x)
                .arg(&mut y)
                .arg(&(blocks as u32))
                .launch(cfg)
                .unwrap();
        }
        stream
            .clone_dtoh(&y)
            .unwrap()
            .chunks_exact(cols)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full"]
fn short_prompt() {
    reference::check_short_prompt(&projection());
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --window"]
fn cached_window() {
    reference::check_cached_window(&projection());
}
