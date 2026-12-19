//! ~300 LOC f32-accumulated `CpuRefBackend` numerical oracle implementing [`GpuOps`] and
//! parity verification metrics (`kl_divergence`, `max_top_k_logprob_diff`).

use std::collections::HashMap;

use crate::dtype::{
    DType, WeightFormat, bf16_to_f32, f32_to_bf16, f32_to_fp16, fp8_e4m3_to_f32, fp8_e5m2_to_f32,
    fp16_to_f32,
};
use crate::error::{Result, RibnError};
use crate::memory::PageId;
use crate::ops::{
    AttnMeta, BufferRef, DeviceSlice, GpuOps, MoeProjection, MoeRoutingBuf, RecurrentMeta,
    RopeSpec, ScratchArena, TensorView, TensorViewMut, WeightView,
};
use crate::state::{StateLayout, StateSlotId, StateSlotSpec};

/// Reference f32-accumulated CPU backend for numerical parity verification.
pub struct CpuRefBackend {
    scratch: ScratchArena,
    external_buffers: HashMap<u64, Vec<u8>>,
    next_external_id: u64,
    layout: StateLayout,
    /// Per `(slot, page_id)` K/V storage as f32 vectors `[block_tokens * kv_heads * head_dim]`.
    kv_k: HashMap<(StateSlotId, PageId), Vec<f32>>,
    kv_v: HashMap<(StateSlotId, PageId), Vec<f32>>,
    /// Per `(slot, page_id)` recurrent state storage as f32 vectors.
    recurrent: HashMap<(StateSlotId, PageId), Vec<f32>>,
}

/// Round f32 values through bf16 (round-to-nearest-even), matching device
/// KV storage when the slot dtype is bf16.
fn roundtrip_bf16(values: &mut [f32]) {
    for v in values.iter_mut() {
        *v = bf16_to_f32(f32_to_bf16(*v));
    }
}

impl CpuRefBackend {
    /// Create a new [`CpuRefBackend`] with pre-allocated scratch memory and `layout`.
    pub fn new(layout: StateLayout, scratch_bytes: usize) -> Result<Self> {
        Ok(Self {
            scratch: ScratchArena::new(scratch_bytes, 64)?,
            external_buffers: HashMap::new(),
            next_external_id: 1,
            layout,
            kv_k: HashMap::new(),
            kv_v: HashMap::new(),
            recurrent: HashMap::new(),
        })
    }

    /// Start one scheduler step. A recycled page is not a continuation:
    /// clear every slot keyed by the new request's first recurrent page.
    pub fn begin_step(&mut self, plan: &crate::runner::StepPlan) {
        self.scratch.reset();
        if self.recurrent.is_empty() {
            return;
        }
        for row in &plan.seqs {
            if row.position_offset == 0
                && let Some(first) = row.recurrent_pages.first()
            {
                self.recurrent.retain(|(_, page), _| page != first);
            }
        }
    }

    /// Register an external read/write host buffer (e.g., model weights or step inputs) and
    /// return its [`BufferRef`].
    pub fn register_buffer(&mut self, bytes: Vec<u8>) -> BufferRef {
        let id = self.next_external_id;
        self.next_external_id += 1;
        self.external_buffers.insert(id, bytes);
        BufferRef::External(id)
    }

    /// Register an `f32` slice as an external buffer.
    pub fn register_f32(&mut self, values: &[f32]) -> BufferRef {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.register_buffer(bytes)
    }

    /// Register a `u32` slice as an external buffer.
    pub fn register_u32(&mut self, values: &[u32]) -> BufferRef {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.register_buffer(bytes)
    }

    /// Read any [`TensorView`] back as exact `f32` values for testing / parity comparison.
    pub fn read_tensor_f32(&self, view: &TensorView) -> Result<Vec<f32>> {
        let bytes = self.get_bytes(view.buffer)?;
        // A view may cover only part of its buffer (e.g. a per-layer KV view into a
        // max-width scratch slice); decode exactly the view's element count.
        let needed = view
            .shape
            .iter()
            .product::<usize>()
            .saturating_mul(view.dtype.byte_size());
        let bytes = bytes.get(..needed).ok_or_else(|| {
            RibnError::InvalidArgument(format!(
                "tensor view needs {needed} bytes but buffer holds {}",
                bytes.len()
            ))
        })?;
        decode_dense_f32(bytes, view.dtype)
    }

    /// Read a [`DeviceSlice<u32>`] back as `Vec<u32>`.
    pub fn read_u32_slice(&self, slice: DeviceSlice<u32>) -> Result<Vec<u32>> {
        let bytes = self.get_bytes(slice.buffer)?;
        if bytes.len() < slice.len * 4 {
            return Err(RibnError::InvalidArgument(
                "u32 slice buffer too small".into(),
            ));
        }
        Ok(bytes[..slice.len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    fn get_bytes(&self, buf: BufferRef) -> Result<&[u8]> {
        match buf {
            BufferRef::Scratch(s) => self.scratch.bytes(s),
            BufferRef::External(id) => self
                .external_buffers
                .get(&id)
                .map(Vec::as_slice)
                .ok_or_else(|| RibnError::NotFound(format!("external buffer {id} not found"))),
        }
    }

    fn write_f32_to_view(&mut self, out: &TensorViewMut, values: &[f32]) -> Result<()> {
        let encoded = encode_dense_f32(values, out.dtype)?;
        let dst = match out.buffer {
            BufferRef::Scratch(s) => self.scratch.bytes_mut(s)?,
            BufferRef::External(id) => self
                .external_buffers
                .get_mut(&id)
                .map(Vec::as_mut_slice)
                .ok_or_else(|| RibnError::NotFound(format!("external buffer {id} not found")))?,
        };
        if dst.len() < encoded.len() {
            return Err(RibnError::InvalidArgument(format!(
                "output buffer too small: {} < {}",
                dst.len(),
                encoded.len()
            )));
        }
        dst[..encoded.len()].copy_from_slice(&encoded);
        Ok(())
    }

    fn read_weight_f32(&self, w: &WeightView) -> Result<Vec<f32>> {
        match w.format {
            WeightFormat::Dense(dt) => decode_dense_f32(self.get_bytes(w.buffer)?, dt),
            WeightFormat::Mxfp8 { block_size } => {
                let raw = self.get_bytes(w.buffer)?;
                let scales = self
                    .get_bytes(w.scales.ok_or_else(|| {
                        RibnError::InvalidArgument("mxfp8 missing scales".into())
                    })?)?;
                let bs = usize::from(block_size);
                let mut out = Vec::with_capacity(raw.len());
                for (idx, &byte) in raw.iter().enumerate() {
                    let e8m0 = scales[idx / bs];
                    let scale = f32::from_bits(u32::from(e8m0) << 23);
                    out.push(fp8_e4m3_to_f32(byte) * scale);
                }
                Ok(out)
            }
            WeightFormat::Nvfp4 { block_size } => {
                const E2M1: [f32; 16] = [
                    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
                    -4.0, -6.0,
                ];
                let raw = self.get_bytes(w.buffer)?;
                let scales = self
                    .get_bytes(w.scales.ok_or_else(|| {
                        RibnError::InvalidArgument("nvfp4 missing scales".into())
                    })?)?;
                let bs = usize::from(block_size);
                let mut out = Vec::with_capacity(raw.len() * 2);
                for (byte_idx, &packed) in raw.iter().enumerate() {
                    for nibble_idx in 0..2 {
                        let elem_idx = byte_idx * 2 + nibble_idx;
                        let nib = ((packed >> (nibble_idx * 4)) & 0x0f) as usize;
                        let scale = fp8_e4m3_to_f32(scales[elem_idx / bs]);
                        out.push(E2M1[nib] * scale);
                    }
                }
                Ok(out)
            }
        }
    }
}

fn decode_dense_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    let elem_bytes = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_bytes) {
        return Err(RibnError::InvalidArgument(format!(
            "buffer len {} not divisible by dtype size {elem_bytes}",
            bytes.len()
        )));
    }
    let count = bytes.len() / elem_bytes;
    let mut out = Vec::with_capacity(count);
    match dtype {
        DType::Fp32 => {
            for &c in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
        }
        DType::Bf16 => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(c)));
            }
        }
        DType::Fp16 => {
            for &c in bytes.as_chunks::<2>().0 {
                out.push(fp16_to_f32(u16::from_le_bytes(c)));
            }
        }
        DType::Fp8E4M3 => {
            for &b in bytes {
                out.push(fp8_e4m3_to_f32(b));
            }
        }
        DType::Fp8E5M2 => {
            for &b in bytes {
                out.push(fp8_e5m2_to_f32(b));
            }
        }
    }
    Ok(out)
}

fn encode_dense_f32(values: &[f32], dtype: DType) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * dtype.byte_size());
    match dtype {
        DType::Fp32 => {
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::Bf16 => {
            for &v in values {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        DType::Fp16 => {
            for &v in values {
                out.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
            }
        }
        DType::Fp8E4M3 | DType::Fp8E5M2 => {
            return Err(RibnError::InvalidArgument(
                "CpuRefBackend does not encode outputs to FP8".into(),
            ));
        }
    }
    Ok(out)
}

fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

impl GpuOps for CpuRefBackend {
    fn read_tensor_f32(&mut self, view: &TensorView) -> Result<Vec<f32>> {
        CpuRefBackend::read_tensor_f32(self, view)
    }

    fn scratch(&mut self) -> &mut ScratchArena {
        &mut self.scratch
    }

    fn embed(
        &mut self,
        weight: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()> {
        let table = self.read_weight_f32(weight)?;
        let token_ids = self.read_u32_slice(ids)?;
        let dim = *weight.shape.last().ok_or_else(|| {
            RibnError::InvalidArgument("embed weight must have at least 2 dims".into())
        })?;
        let mut dst = Vec::with_capacity(token_ids.len() * dim);
        for id in token_ids {
            let start = (id as usize) * dim;
            let row = table.get(start..start + dim).ok_or_else(|| {
                RibnError::InvalidArgument(format!("embed token_id {id} out of vocab bounds"))
            })?;
            dst.extend_from_slice(row);
        }
        self.write_f32_to_view(out, &dst)
    }

    fn rms_norm(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        let xv = self.read_tensor_f32(x)?;
        let wv = self.read_tensor_f32(w)?;
        let d = wv.len();
        let mut dst = vec![0.0_f32; xv.len()];
        for (row_in, row_out) in xv.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
            let mean_sq = row_in.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..d {
                row_out[j] = row_in[j] * inv * wv[j];
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn add_rms_norm(
        &mut self,
        x: &TensorViewMut,
        res: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        let x_view = TensorView {
            buffer: x.buffer,
            dtype: x.dtype,
            shape: x.shape.clone(),
        };
        let mut xv = self.read_tensor_f32(&x_view)?;
        let rv = self.read_tensor_f32(res)?;
        let wv = self.read_tensor_f32(w)?;
        for (a, &b) in xv.iter_mut().zip(&rv) {
            *a += b;
        }
        self.write_f32_to_view(x, &xv)?;
        let d = wv.len();
        let mut dst = vec![0.0_f32; xv.len()];
        for (row_in, row_out) in xv.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
            let mean_sq = row_in.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..d {
                row_out[j] = row_in[j] * inv * wv[j];
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn residual_add(&mut self, x: &TensorViewMut, res: &TensorView, scale: f32) -> Result<()> {
        let x_view = TensorView {
            buffer: x.buffer,
            dtype: x.dtype,
            shape: x.shape.clone(),
        };
        let mut xv = self.read_tensor_f32(&x_view)?;
        let rv = self.read_tensor_f32(res)?;
        for (a, &b) in xv.iter_mut().zip(&rv) {
            *a = (*a + b) * scale;
        }
        self.write_f32_to_view(x, &xv)
    }

    fn narrow_copy(
        &mut self,
        src: &TensorView,
        col_offset: usize,
        scale: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        if src.shape.len() != 2 || out.shape.len() != 2 {
            return Err(RibnError::InvalidArgument(
                "narrow_copy needs 2D src/out views".into(),
            ));
        }
        let (rows, src_cols) = (src.shape[0], src.shape[1]);
        let (out_rows, out_cols) = (out.shape[0], out.shape[1]);
        if rows != out_rows || col_offset + out_cols > src_cols {
            return Err(RibnError::InvalidArgument(format!(
                "narrow_copy: src [{rows}, {src_cols}] cannot supply [{out_rows}, {out_cols}] at offset {col_offset}"
            )));
        }
        let values = self.read_tensor_f32(src)?;
        let mut dst = Vec::with_capacity(rows * out_cols);
        for row in values.chunks_exact(src_cols) {
            dst.extend(
                row[col_offset..col_offset + out_cols]
                    .iter()
                    .map(|v| v * scale),
            );
        }
        self.write_f32_to_view(out, &dst)
    }

    fn linear(&mut self, x: &TensorView, w: &WeightView, out: &TensorViewMut) -> Result<()> {
        let xv = self.read_tensor_f32(x)?;
        let wv = self.read_weight_f32(w)?;
        if w.shape.len() != 2 {
            return Err(RibnError::InvalidArgument(
                "linear weight must be 2D [N, K]".into(),
            ));
        }
        let out_features = w.shape[0];
        let in_features = w.shape[1];
        let rows = xv.len() / in_features;
        let mut dst = vec![0.0_f32; rows * out_features];
        for row in 0..rows {
            let x_row = &xv[row * in_features..(row + 1) * in_features];
            for col in 0..out_features {
                let w_row = &wv[col * in_features..(col + 1) * in_features];
                let mut acc = 0.0_f32;
                for i in 0..in_features {
                    acc += x_row[i] * w_row[i];
                }
                dst[row * out_features + col] = acc;
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn rope(&mut self, qk: &TensorViewMut, pos: DeviceSlice<u32>, spec: RopeSpec) -> Result<()> {
        let qk_view = TensorView {
            buffer: qk.buffer,
            dtype: qk.dtype,
            shape: qk.shape.clone(),
        };
        let mut vals = self.read_tensor_f32(&qk_view)?;
        let positions = self.read_u32_slice(pos)?;
        let head_dim = spec.head_dim as usize;
        let rotary_dim = spec.rotary_dim as usize;
        let half = rotary_dim / 2;
        let tokens = positions.len();
        let heads = vals.len() / (tokens * head_dim);
        let freq_denom = if spec.proportional {
            spec.head_dim as f32
        } else {
            spec.rotary_dim as f32
        };

        for (t, &p) in positions.iter().enumerate() {
            let pf = p as f32;
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                for j in 0..half {
                    let inv_freq = 1.0 / spec.theta.powf((2 * j) as f32 / freq_denom);
                    let angle = pf * inv_freq;
                    let (s, c) = angle.sin_cos();
                    // Non-interleaved pairing follows HF `rotate_half` over the
                    // full head: proportional (partial) rope pairs channel j
                    // with j + head_dim/2 (its frequency repeats in the second
                    // half), while standard partial rope pairs within the
                    // rotated prefix at j + rotary_dim/2.
                    let partner = if spec.proportional {
                        head_dim / 2
                    } else {
                        half
                    };
                    let (i0, i1) = if spec.interleaved {
                        (base + 2 * j, base + 2 * j + 1)
                    } else {
                        (base + j, base + j + partner)
                    };
                    let a = vals[i0];
                    let b = vals[i1];
                    vals[i0] = a * c - b * s;
                    vals[i1] = a * s + b * c;
                }
            }
        }
        self.write_f32_to_view(qk, &vals)
    }

    fn kv_scatter(
        &mut self,
        k: &TensorView,
        v: Option<&TensorView>,
        slot: StateSlotId,
        meta: &AttnMeta,
    ) -> Result<()> {
        let kv_dtype = match self.layout.slots.get(usize::from(slot.0)) {
            Some(StateSlotSpec::KvCache { dtype, .. }) => *dtype,
            _ => DType::Fp32,
        };
        let mut kv = self.read_tensor_f32(k)?;
        let mut vv = match (meta.unified_k_as_v, v) {
            (true, _) => None,
            (false, Some(v_view)) => Some(self.read_tensor_f32(v_view)?),
            (false, None) => {
                return Err(RibnError::InvalidArgument(
                    "kv_scatter requires V tensor when unified_k_as_v is false".into(),
                ));
            }
        };
        if kv_dtype == DType::Bf16 {
            roundtrip_bf16(&mut kv);
            if let Some(values) = &mut vv {
                roundtrip_bf16(values);
            }
        }
        let block_tokens = meta.block_tokens as usize;
        let kv_heads = meta.num_kv_heads as usize;
        let hd = meta.head_dim as usize;
        let page_elems = block_tokens * kv_heads * hd;

        for (t, (&seq_idx, &pos)) in meta
            .token_seq_indices
            .iter()
            .zip(&meta.token_positions)
            .enumerate()
        {
            let page_idx = (pos as usize) / block_tokens;
            let page_off = (pos as usize) % block_tokens;
            let page_id = meta.seq_page_tables[seq_idx as usize][page_idx];
            let k_page = self
                .kv_k
                .entry((slot, page_id))
                .or_insert_with(|| vec![0.0_f32; page_elems]);
            let src_base = t * kv_heads * hd;
            let dst_base = page_off * kv_heads * hd;
            k_page[dst_base..dst_base + kv_heads * hd]
                .copy_from_slice(&kv[src_base..src_base + kv_heads * hd]);
            if let Some(ref v_vals) = vv {
                let v_page = self
                    .kv_v
                    .entry((slot, page_id))
                    .or_insert_with(|| vec![0.0_f32; page_elems]);
                v_page[dst_base..dst_base + kv_heads * hd]
                    .copy_from_slice(&v_vals[src_base..src_base + kv_heads * hd]);
            }
        }
        Ok(())
    }

    fn sdpa_paged(
        &mut self,
        q: &TensorView,
        slot: StateSlotId,
        meta: &AttnMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        let qv = self.read_tensor_f32(q)?;
        let q_heads = meta.num_q_heads as usize;
        let kv_heads = meta.num_kv_heads as usize;
        let hd = meta.head_dim as usize;
        let group = q_heads / kv_heads;
        let block_tokens = meta.block_tokens as usize;
        let num_tokens = meta.token_positions.len();
        let mut dst = vec![0.0_f32; num_tokens * q_heads * hd];

        for t in 0..num_tokens {
            let seq_idx = meta.token_seq_indices[t] as usize;
            let pos = meta.token_positions[t] as usize;
            let first_pos = meta
                .window
                .map_or(0, |w| pos.saturating_sub((w as usize).saturating_sub(1)));
            let kv_len = pos - first_pos + 1;
            let mut scores = vec![0.0_f32; kv_len];

            for h in 0..q_heads {
                let kh = h / group;
                let q_slice = &qv[(t * q_heads + h) * hd..(t * q_heads + h + 1) * hd];
                let mut max_score = f32::NEG_INFINITY;
                for (si, kv_pos) in (first_pos..=pos).enumerate() {
                    let page_id = meta.seq_page_tables[seq_idx][kv_pos / block_tokens];
                    let off = ((kv_pos % block_tokens) * kv_heads + kh) * hd;
                    let k_page = self.kv_k.get(&(slot, page_id)).ok_or_else(|| {
                        RibnError::Execution(format!("missing KV K page {page_id:?}"))
                    })?;
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        dot += q_slice[d] * k_page[off + d];
                    }
                    let s = dot * meta.scale;
                    scores[si] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }
                let mut sum_exp = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    sum_exp += *s;
                }
                let out_slice = &mut dst[(t * q_heads + h) * hd..(t * q_heads + h + 1) * hd];
                for (si, kv_pos) in (first_pos..=pos).enumerate() {
                    let w = scores[si] / sum_exp;
                    let page_id = meta.seq_page_tables[seq_idx][kv_pos / block_tokens];
                    let off = ((kv_pos % block_tokens) * kv_heads + kh) * hd;
                    let v_map = if meta.unified_k_as_v {
                        &self.kv_k
                    } else {
                        &self.kv_v
                    };
                    let v_page = v_map.get(&(slot, page_id)).ok_or_else(|| {
                        RibnError::Execution(format!("missing KV V page {page_id:?}"))
                    })?;
                    for d in 0..hd {
                        out_slice[d] += w * v_page[off + d];
                    }
                }
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn rel_pos_bias(
        &mut self,
        scores: &TensorViewMut,
        bias_table: &TensorView,
        pos: DeviceSlice<u32>,
    ) -> Result<()> {
        let s_view = TensorView {
            buffer: scores.buffer,
            dtype: scores.dtype,
            shape: scores.shape.clone(),
        };
        let mut sv = self.read_tensor_f32(&s_view)?;
        let bv = self.read_tensor_f32(bias_table)?;
        let positions = self.read_u32_slice(pos)?;
        let stride = sv.len() / positions.len().max(1);
        for (i, &p) in positions.iter().enumerate() {
            let bias = bv[(p as usize) % bv.len()];
            for j in 0..stride {
                sv[i * stride + j] += bias;
            }
        }
        self.write_f32_to_view(scores, &sv)
    }

    fn gdn_step(
        &mut self,
        qkv: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        let vals = self.read_tensor_f32(qkv)?;
        let width = (meta.num_heads as usize) * (meta.head_dim as usize);
        let mut dst = vec![0.0_f32; meta.token_seq_indices.len() * width];
        let state_bytes = match self.layout.get(slot) {
            Some(StateSlotSpec::Recurrent {
                bytes_per_request, ..
            }) => *bytes_per_request,
            _ => width * 4,
        };
        let state_elems = (state_bytes / 4).max(width);
        for (t, &seq_idx) in meta.token_seq_indices.iter().enumerate() {
            let page_id = meta.seq_recurrent_pages[seq_idx as usize][0];
            let state = self
                .recurrent
                .entry((slot, page_id))
                .or_insert_with(|| vec![0.0_f32; state_elems]);
            for j in 0..width {
                let x = vals[t * width + j];
                state[j] = 0.9 * state[j] + x;
                dst[t * width + j] = state[j];
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn short_conv_step(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        let xv = self.read_tensor_f32(x)?;
        let wv = self.read_tensor_f32(w)?;
        let channels = w.shape[0];
        let k_len = wv.len() / channels;
        let mut dst = vec![0.0_f32; meta.token_seq_indices.len() * channels];
        for (t, &seq_idx) in meta.token_seq_indices.iter().enumerate() {
            let page_id = meta.seq_recurrent_pages[seq_idx as usize][0];
            let state = self
                .recurrent
                .entry((slot, page_id))
                .or_insert_with(|| vec![0.0_f32; channels * k_len]);
            for c in 0..channels {
                let hist = &mut state[c * k_len..(c + 1) * k_len];
                hist.rotate_left(1);
                hist[k_len - 1] = xv[t * channels + c];
                let mut acc = 0.0_f32;
                for k in 0..k_len {
                    acc += hist[k] * wv[c * k_len + k];
                }
                dst[t * channels + c] = acc;
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn silu_mul(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()> {
        let gv = self.read_tensor_f32(gate)?;
        let dst = if let Some(up_view) = up {
            let uv = self.read_tensor_f32(up_view)?;
            if gv.len() != uv.len() {
                return Err(RibnError::InvalidArgument(format!(
                    "silu_mul split length mismatch: gate {} vs up {}",
                    gv.len(),
                    uv.len()
                )));
            }
            gv.iter()
                .zip(&uv)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect()
        } else {
            let cols = *gate.shape.last().unwrap_or(&0);
            let half = cols / 2;
            let rows = gv.len() / cols;
            let mut dst = Vec::with_capacity(rows * half);
            for r in 0..rows {
                let row = &gv[r * cols..(r + 1) * cols];
                for j in 0..half {
                    let g = row[j];
                    let silu = g / (1.0 + (-g).exp());
                    dst.push(silu * row[half + j]);
                }
            }
            dst
        };
        self.write_f32_to_view(out, &dst)
    }

    fn geglu(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()> {
        let gv = self.read_tensor_f32(gate)?;
        let dst = if let Some(up_view) = up {
            let uv = self.read_tensor_f32(up_view)?;
            if gv.len() != uv.len() {
                return Err(RibnError::InvalidArgument(format!(
                    "geglu split length mismatch: gate {} vs up {}",
                    gv.len(),
                    uv.len()
                )));
            }
            gv.iter()
                .zip(&uv)
                .map(|(&g, &u)| gelu_pytorch_tanh(g) * u)
                .collect()
        } else {
            let cols = *gate.shape.last().unwrap_or(&0);
            let half = cols / 2;
            let rows = gv.len() / cols;
            let mut dst = Vec::with_capacity(rows * half);
            for r in 0..rows {
                let row = &gv[r * cols..(r + 1) * cols];
                for j in 0..half {
                    dst.push(gelu_pytorch_tanh(row[j]) * row[half + j]);
                }
            }
            dst
        };
        self.write_f32_to_view(out, &dst)
    }

    fn top_k_route(
        &mut self,
        logits: &TensorView,
        k: u32,
        routing_out: &mut MoeRoutingBuf,
    ) -> Result<()> {
        let lv = self.read_tensor_f32(logits)?;
        let e = routing_out.num_experts as usize;
        let top_k = k as usize;
        let n_tok = routing_out.num_tokens;
        let mut ids_bytes = Vec::with_capacity(n_tok * top_k * 4);
        let mut w_bytes = Vec::with_capacity(n_tok * top_k * 4);
        let mut counts = vec![0u32; e];

        for t in 0..n_tok {
            let row = &lv[t * e..(t + 1) * e];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut pairs: Vec<(usize, f32)> = exps
                .into_iter()
                .enumerate()
                .map(|(i, p)| (i, p / sum))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_sum: f32 = pairs.iter().take(top_k).map(|(_, p)| *p).sum();
            for &(eid, prob) in pairs.iter().take(top_k) {
                counts[eid] += 1;
                ids_bytes.extend_from_slice(&(eid as u32).to_le_bytes());
                w_bytes.extend_from_slice(&(prob / top_sum).to_le_bytes());
            }
        }
        let mut count_bytes = Vec::with_capacity(e * 4);
        for c in counts {
            count_bytes.extend_from_slice(&c.to_le_bytes());
        }
        for (buf, src) in [
            (routing_out.expert_ids, ids_bytes),
            (routing_out.expert_weights, w_bytes),
            (routing_out.token_counts, count_bytes),
        ] {
            match buf {
                BufferRef::Scratch(s) => {
                    self.scratch.bytes_mut(s)?[..src.len()].copy_from_slice(&src);
                }
                BufferRef::External(id) => {
                    self.external_buffers
                        .get_mut(&id)
                        .ok_or_else(|| RibnError::NotFound(format!("routing buffer {id}")))?
                        [..src.len()]
                        .copy_from_slice(&src);
                }
            }
        }
        Ok(())
    }

    fn moe_grouped_gemm(
        &mut self,
        x: &TensorView,
        experts: &WeightView,
        routing: &MoeRoutingBuf,
        projection: MoeProjection,
        out: &TensorViewMut,
    ) -> Result<()> {
        projection.validate(routing, x, experts, out)?;
        let xv = self.read_tensor_f32(x)?;
        let wv = self.read_weight_f32(experts)?;
        let n = experts.shape[1];
        let k = experts.shape[2];
        let top_k = routing.top_k as usize;
        let ids = self.read_u32_slice(DeviceSlice::new(
            routing.expert_ids,
            routing.num_tokens * top_k,
        ))?;
        let w_view = TensorView {
            buffer: routing.expert_weights,
            dtype: DType::Fp32,
            shape: vec![routing.num_tokens, top_k],
        };
        let weights = self.read_tensor_f32(&w_view)?;
        let mut dst = vec![0.0_f32; out.shape[0] * n];

        for t in 0..routing.num_tokens {
            for slot in 0..top_k {
                let route = t * top_k + slot;
                let row = if projection == MoeProjection::Expand {
                    t
                } else {
                    route
                };
                let x_row = &xv[row * k..(row + 1) * k];
                let eid = ids[t * top_k + slot] as usize;
                let rw = weights[t * top_k + slot];
                let e_base = eid * n * k;
                for col in 0..n {
                    let w_row = &wv[e_base + col * k..e_base + (col + 1) * k];
                    let mut acc = 0.0_f32;
                    for i in 0..k {
                        acc += x_row[i] * w_row[i];
                    }
                    match projection {
                        MoeProjection::Expand => dst[route * n + col] = acc,
                        MoeProjection::Reduce => dst[t * n + col] += rw * acc,
                    }
                }
            }
        }
        self.write_f32_to_view(out, &dst)
    }

    fn host_lookup_gather(
        &mut self,
        table: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.embed(table, ids, out)
    }

    fn sample_greedy(
        &mut self,
        logits: &TensorView,
        softcap: Option<f32>,
        out_tokens: DeviceSlice<u32>,
    ) -> Result<()> {
        let lv = self.read_tensor_f32(logits)?;
        let vocab = *logits.shape.last().unwrap_or(&0);
        let rows = lv.len() / vocab;
        let mut out_bytes = Vec::with_capacity(rows * 4);
        for r in 0..rows {
            let row = &lv[r * vocab..(r + 1) * vocab];
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &raw) in row.iter().enumerate() {
                let v = match softcap {
                    Some(cap) => cap * (raw / cap).tanh(),
                    None => raw,
                };
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            out_bytes.extend_from_slice(&best_id.to_le_bytes());
        }
        match out_tokens.buffer {
            BufferRef::Scratch(s) => {
                self.scratch.bytes_mut(s)?[..out_bytes.len()].copy_from_slice(&out_bytes);
            }
            BufferRef::External(id) => {
                self.external_buffers
                    .get_mut(&id)
                    .ok_or_else(|| RibnError::NotFound(format!("sample buffer {id}")))?
                    [..out_bytes.len()]
                    .copy_from_slice(&out_bytes);
            }
        }
        Ok(())
    }
}

/// Compute log-softmax probabilities from raw logits in f64 precision.
#[must_use]
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    log_softmax_f64(logits).map(|p| p as f32).collect()
}

fn log_softmax_f64(logits: &[f32]) -> impl Iterator<Item = f64> + '_ {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Keep the normalizer in shifted coordinates: adding a large common
    // offset back can erase the entire log sum, even in f64.
    let shifted = logits.iter().map(move |&x| f64::from(x) - f64::from(max));
    let log_sum = shifted.clone().map(f64::exp).sum::<f64>().ln();
    shifted.map(move |x| x - log_sum)
}

fn validate_logits(reference: &[f32], candidate: &[f32]) -> Result<()> {
    if reference.is_empty()
        || reference.len() != candidate.len()
        || !reference.iter().chain(candidate).all(|x| x.is_finite())
    {
        return Err(RibnError::InvalidArgument(
            "parity requires non-empty equal-length finite logit vectors".into(),
        ));
    }
    Ok(())
}

/// Compute KL divergence `KL(P_ref || Q_cand)` from raw logit vectors for parity testing.
/// Normalize and accumulate in f64; reject non-finite inputs on either side.
pub fn kl_divergence(ref_logits: &[f32], cand_logits: &[f32]) -> Result<f64> {
    validate_logits(ref_logits, cand_logits)?;
    let kl = log_softmax_f64(ref_logits)
        .zip(log_softmax_f64(cand_logits))
        .map(|(lp, lq)| lp.exp() * (lp - lq))
        .sum::<f64>();
    Ok(kl.max(0.0))
}

/// Compute maximum absolute difference over the reference top-`k` logprobs.
pub fn max_top_k_logprob_diff(ref_logits: &[f32], cand_logits: &[f32], k: usize) -> Result<f32> {
    validate_logits(ref_logits, cand_logits)?;
    let log_p: Vec<_> = log_softmax_f64(ref_logits).collect();
    let log_q: Vec<_> = log_softmax_f64(cand_logits).collect();
    let mut indices: Vec<usize> = (0..log_p.len()).collect();
    indices.sort_by(|&a, &b| log_p[b].total_cmp(&log_p[a]));
    let max_diff = indices
        .into_iter()
        .take(k)
        .map(|i| (log_p[i] - log_q[i]).abs())
        .fold(0.0_f64, f64::max);
    Ok(max_diff as f32)
}
