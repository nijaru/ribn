//! FP32 correctness control. Compile separately for nvptx64, not the host.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx, core_float_math)]

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

/// # Safety
/// Launch a one-dimensional grid. Both device ranges must contain `rows * width`
/// floats. They must either coincide exactly or be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn normalize_rows(
    src: *const f32,
    dst: *mut f32,
    rows: u32,
    width: u32,
    eps: f32,
) {
    // A single writer owns each row. Finish both reductions before storing.
    unsafe {
        let row = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
        if row >= rows {
            return;
        }
        let base = row as usize * width as usize;
        let mut scale = eps;
        for i in 0..width as usize {
            scale = scale.max((*src.add(base + i)).abs());
        }
        let mut sum = 0.0;
        for i in 0..width as usize {
            let q = *src.add(base + i) / scale;
            sum += q * q;
        }
        let denom = core::f32::math::sqrt(sum).max(eps / scale);
        for i in 0..width as usize {
            *dst.add(base + i) = (*src.add(base + i) / scale) / denom;
        }
    }
}
