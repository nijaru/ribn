// Ribn v2 Metal compute kernels (Apple Silicon).
//
// Conventions:
// - Every operand is bound as its own `device` buffer at a fixed index; the host supplies a
//   uchar offset via `setBuffer:offset:atIndex:`.
// - Scalar metadata and host-built index arrays live in a per-dispatch meta region passed as a
//   `device const uchar*`; each kernel casts it to its `#[repr(C)]`-mirroring struct.
// - Activations are f32. Weights and KV elements are f32 or bfloat16, selected by a dtype tag
//   (0 = f32, 1 = bf16). BF16 uses Metal's native `bfloat` type: widening is exact and the
//   `bfloat(float)` conversion is IEEE round-to-nearest-even, matching `ribn_core::f32_to_bf16`.

#include <metal_stdlib>
using namespace metal;

constant uint DT_F32 = 0u;
constant uint DT_BF16 = 1u;

inline uint elem_size(uint dtype) {
    return dtype == DT_F32 ? 4u : 2u;
}

inline float load_elem(device const uchar* p, uint dtype) {
    if (dtype == DT_F32) {
        return *(device const float*)p;
    }
    return float(*(device const bfloat*)p);
}

inline void store_elem(device uchar* p, float v, uint dtype) {
    if (dtype == DT_BF16) {
        *(device bfloat*)p = bfloat(v);
    } else {
        *(device float*)p = v;
    }
}

// ---------------------------------------------------------------------------
// Metadata structs (mirror the `#[repr(C)]` Rust definitions in runner.rs)
// ---------------------------------------------------------------------------

struct EmbedMeta {
    uint n;
    uint hidden;
    uint w_dtype;
};

struct RmsNormMeta {
    uint rows;
    uint d;
    float eps;
    uint w_dtype;
};

struct AddRmsNormMeta {
    uint rows;
    uint d;
    float eps;
    uint w_dtype;
};

struct ResidualAddMeta {
    uint n;
    float scale;
};

struct NarrowCopyMeta {
    uint rows;
    uint src_cols;
    uint col_offset;
    uint out_cols;
    float scale;
};

struct LinearMeta {
    uint rows;
    uint out_features;
    uint in_features;
    uint w_dtype;
};

struct RopeMeta {
    uint tokens;
    uint heads;
    uint head_dim;
    uint rotary_dim;
    float theta;
    uint proportional;
    uint interleaved;
};

struct KvScatterMeta {
    uint tokens;
    uint kv_width;
    uint kv_heads;
    uint head_dim;
    uint block_tokens;
    uint num_seqs;
    uint page_stride;
    uint bytes_per_token;
    uint kv_dtype;
    uint unified;
    uint page_size;
    uint slot_off;
};

struct SdpaMeta {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint window;
    uint unified;
    uint kv_dtype;
    uint block_tokens;
    uint num_seqs;
    uint page_stride;
    uint bytes_per_token;
    uint page_size;
    uint table_off;
    uint slot_off;
};

struct ActMeta {
    uint rows;
    uint cols;
    uint split;
};

struct TopKRouteMeta {
    uint num_tokens;
    uint num_experts;
    uint top_k;
};

struct ClearMeta {
    uint n;
};

struct MoeGemmMeta {
    uint expand;
    uint num_tokens;
    uint out_features;
    uint in_features;
    uint top_k;
    uint w_dtype;
};

struct GdnMeta {
    uint num_tokens;
    uint num_seqs;
    uint width;
    uint state_base;
    uint page_size;
    uint pages_off;
    uint offs_off;
    uint tokidx_off;
};

struct ShortConvMeta {
    uint num_tokens;
    uint num_seqs;
    uint channels;
    uint k_len;
    uint w_dtype;
    uint state_base;
    uint page_size;
    uint pages_off;
    uint offs_off;
    uint tokidx_off;
};

struct RelPosBiasMeta {
    uint rows;
    uint stride;
    uint blen;
};

struct SampleMeta {
    uint rows;
    uint vocab;
    float softcap;
    uint has_softcap;
};

// ---------------------------------------------------------------------------
// Block reductions (threadgroup <= 256 threads)
// ---------------------------------------------------------------------------

inline float block_max(float v, threadgroup float* red, uint tid, uint n) {
    red[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = n >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] = max(red[tid], red[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return red[0];
}

inline float block_sum(float v, threadgroup float* red, uint tid, uint n) {
    red[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = n >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return red[0];
}

// ---------------------------------------------------------------------------
// embed_gather / host_lookup_gather
//   weight [vocab, hidden] (f32|bf16), ids [n] u32 -> out [n, hidden] f32
// ---------------------------------------------------------------------------

kernel void embed_gather(
    device const uchar* weight [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    device const EmbedMeta* m = (device const EmbedMeta*)meta_ptr;
    uint total = m->n * m->hidden;
    if (tid >= total) {
        return;
    }
    uint row = tid / m->hidden;
    uint col = tid - row * m->hidden;
    uint id = ids[row];
    uint esize = elem_size(m->w_dtype);
    device const uchar* src = weight + size_t(id) * m->hidden * esize + size_t(col) * esize;
    store_elem(out + size_t(row) * m->hidden * 4u + size_t(col) * 4u,
               load_elem(src, m->w_dtype), DT_F32);
}

// ---------------------------------------------------------------------------
// rms_norm: x [rows, d] f32, w [d] -> out [rows, d] f32
// ---------------------------------------------------------------------------

kernel void rms_norm(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tg_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const RmsNormMeta* m = (device const RmsNormMeta*)meta_ptr;
    threadgroup float red[256];
    if (tg_row >= m->rows) {
        return;
    }
    device const float* xr = (device const float*)(x + size_t(tg_row) * m->d * 4u);
    device float* orow = (device float*)(out + size_t(tg_row) * m->d * 4u);

    float partial = 0.0f;
    for (uint j = tid; j < m->d; j += 256u) {
        float v = xr[j];
        partial += v * v;
    }
    float mean_sq = block_sum(partial, red, tid, 256u) / float(m->d);
    float inv = rsqrt(mean_sq + m->eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < m->d; j += 256u) {
        float wv = load_elem(w + size_t(j) * elem_size(m->w_dtype), m->w_dtype);
        orow[j] = xr[j] * inv * wv;
    }
}

// ---------------------------------------------------------------------------
// add_rms_norm: x (in/out) += res, then normalize into out
// ---------------------------------------------------------------------------

kernel void add_rms_norm(
    device uchar* x [[buffer(0)]],
    device const uchar* res [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device uchar* out [[buffer(3)]],
    device const uchar* meta_ptr [[buffer(4)]],
    uint tg_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const AddRmsNormMeta* m = (device const AddRmsNormMeta*)meta_ptr;
    threadgroup float red[256];
    if (tg_row >= m->rows) {
        return;
    }
    device float* xr = (device float*)(x + size_t(tg_row) * m->d * 4u);
    device const float* rr = (device const float*)(res + size_t(tg_row) * m->d * 4u);
    device float* orow = (device float*)(out + size_t(tg_row) * m->d * 4u);

    float partial = 0.0f;
    for (uint j = tid; j < m->d; j += 256u) {
        float v = xr[j] + rr[j];
        xr[j] = v;
        partial += v * v;
    }
    float mean_sq = block_sum(partial, red, tid, 256u) / float(m->d);
    float inv = rsqrt(mean_sq + m->eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < m->d; j += 256u) {
        float wv = load_elem(w + size_t(j) * elem_size(m->w_dtype), m->w_dtype);
        orow[j] = xr[j] * inv * wv;
    }
}

// ---------------------------------------------------------------------------
// residual_add: x = (x + res) * scale
// ---------------------------------------------------------------------------

kernel void residual_add(
    device uchar* x [[buffer(0)]],
    device const uchar* res [[buffer(1)]],
    device const uchar* meta_ptr [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    device const ResidualAddMeta* m = (device const ResidualAddMeta*)meta_ptr;
    if (tid >= m->n) {
        return;
    }
    device float* xp = (device float*)(x + size_t(tid) * 4u);
    device const float* rp = (device const float*)(res + size_t(tid) * 4u);
    xp[0] = (xp[0] + rp[0]) * m->scale;
}

// narrow_copy: out [rows, out_cols] f32 = src[row, col_offset..] * scale
kernel void narrow_copy(
    device const uchar* src [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    device const uchar* meta_ptr [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    device const NarrowCopyMeta* m = (device const NarrowCopyMeta*)meta_ptr;
    if (tid >= m->rows * m->out_cols) {
        return;
    }
    uint row = tid / m->out_cols;
    uint col = tid % m->out_cols;
    device const float* sp = (device const float*)(src + (size_t(row) * m->src_cols + (m->col_offset + col)) * 4u);
    device float* op = (device float*)(out + size_t(tid) * 4u);
    op[0] = sp[0] * m->scale;
}

// ---------------------------------------------------------------------------
// linear GEMV (coalesced SIMD-group reduction): x [rows, K] f32, w [N, K] -> out [rows, N]
//   one 32-thread threadgroup per (row, col)
// ---------------------------------------------------------------------------

kernel void linear_gemv(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    device const LinearMeta* m = (device const LinearMeta*)meta_ptr;
    uint row = tg.x;
    uint col = tg.y;
    if (row >= m->rows || col >= m->out_features) {
        return;
    }
    threadgroup float red[32];
    device const float* xr = (device const float*)(x + size_t(row) * m->in_features * 4u);
    uint esize = elem_size(m->w_dtype);
    device const uchar* wr = w + size_t(col) * m->in_features * esize;

    float acc = 0.0f;
    for (uint k = lane; k < m->in_features; k += 32u) {
        acc += xr[k] * load_elem(wr + size_t(k) * esize, m->w_dtype);
    }
    float total = block_sum(acc, red, lane, 32u);
    if (lane == 0) {
        ((device float*)(out + (size_t(row) * m->out_features + col) * 4u))[0] = total;
    }
}

// ---------------------------------------------------------------------------
// linear tiled GEMM (prefill path): 16x16 threadgroup, K tiled by 64
// ---------------------------------------------------------------------------

kernel void linear_gemm(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    device const LinearMeta* m = (device const LinearMeta*)meta_ptr;
    uint row0 = tg.x * 16u;
    uint col0 = tg.y * 16u;
    uint K = m->in_features;
    uint esize = elem_size(m->w_dtype);
    threadgroup float xs[16][64];
    threadgroup float ws[16][64];

    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += 64u) {
        // Cooperative tile loads: 256 threads load 16x64 elements each side.
        uint lin = tid.y * 16u + tid.x;
        for (uint e = lin; e < 16u * 64u; e += 256u) {
            uint r = e / 64u;
            uint k = e - r * 64u;
            uint rk = k0 + k;
            uint gr = row0 + r;
            uint gc = col0 + r; // reuse r for the w side below
            xs[r][k] = (gr < m->rows && rk < K)
                           ? ((device const float*)(x + size_t(gr) * K * 4u))[rk]
                           : 0.0f;
            ws[r][k] = (gc < m->out_features && rk < K)
                           ? load_elem(w + size_t(gc) * K * esize + size_t(rk) * esize, m->w_dtype)
                           : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = tid.y;
        uint c = tid.x;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m->rows && gc < m->out_features) {
            uint kmax = min(64u, K - k0);
            for (uint k = 0; k < kmax; k++) {
                acc += xs[r][k] * ws[c][k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint gr = row0 + tid.y;
    uint gc = col0 + tid.x;
    if (gr < m->rows && gc < m->out_features) {
        ((device float*)(out + (size_t(gr) * m->out_features + gc) * 4u))[0] = acc;
    }
}

// ---------------------------------------------------------------------------
// rope: in-place rotation of packed [tokens, heads * head_dim] f32
// ---------------------------------------------------------------------------

kernel void rope(
    device uchar* qk [[buffer(0)]],
    device const uint* pos [[buffer(1)]],
    device const uchar* meta_ptr [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    device const RopeMeta* m = (device const RopeMeta*)meta_ptr;
    uint n_half = m->rotary_dim / 2u;
    uint total = m->tokens * m->heads * n_half;
    if (tid >= total) {
        return;
    }
    uint j = tid % n_half;
    uint h = (tid / n_half) % m->heads;
    uint t = tid / (n_half * m->heads);
    float p = float(pos[t]);
    float denom = m->proportional != 0u ? float(m->head_dim) : float(m->rotary_dim);
    float inv_freq = 1.0f / pow(m->theta, (2.0f * float(j)) / denom);
    float angle = p * inv_freq;
    float s, c;
    s = sin(angle); c = cos(angle);
    uint base = (t * m->heads + h) * m->head_dim;
    uint i0, i1;
    if (m->interleaved != 0u) {
        i0 = base + 2u * j;
        i1 = base + 2u * j + 1u;
    } else {
        uint partner = m->proportional != 0u ? m->head_dim / 2u : n_half;
        i0 = base + j;
        i1 = base + j + partner;
    }
    device float* qp = (device float*)qk;
    float a = qp[i0];
    float b = qp[i1];
    qp[i0] = a * c - b * s;
    qp[i1] = a * s + b * c;
}

// ---------------------------------------------------------------------------
// kv_scatter: write K (and V unless unified) into the contiguous page arena
//   k [tokens, kv_width] f32; page layout per token: [kv_heads, head_dim] per array
// ---------------------------------------------------------------------------

kernel void kv_scatter(
    device const uchar* k [[buffer(0)]],
    device const uchar* v [[buffer(1)]],
    device const uint* seq_idx [[buffer(2)]],
    device const uint* pos [[buffer(3)]],
    device uchar* kv [[buffer(4)]],
    device const uchar* meta_ptr [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    device const KvScatterMeta* m = (device const KvScatterMeta*)meta_ptr;
    // page table immediately follows the struct: table[seq * page_stride + page_idx]
    device const uint* table = (device const uint*)(m + 1);
    uint esize = elem_size(m->kv_dtype);
    uint head_elems = m->kv_heads * m->head_dim;
    uint total = m->tokens * head_elems;
    if (tid >= total) {
        return;
    }
    uint t = tid / head_elems;
    uint within = tid - t * head_elems;
    uint kh = within / m->head_dim;
    uint d = within - kh * m->head_dim;

    uint seq = seq_idx[t];
    uint p = pos[t];
    uint page_idx = p / m->block_tokens;
    uint page_off = p - page_idx * m->block_tokens;
    uint page_id = table[seq * m->page_stride + page_idx];
    size_t tok_base = size_t(page_id) * m->page_size + size_t(page_off) * m->bytes_per_token
                      + size_t(m->slot_off);
    size_t k_off = tok_base + size_t(kh) * m->head_dim * esize + size_t(d) * esize;
    float kv_val = ((device const float*)(k + size_t(t) * m->kv_width * 4u))[within];
    store_elem(kv + k_off, kv_val, m->kv_dtype);
    if (m->unified == 0u) {
        size_t v_off = tok_base + size_t(m->kv_heads + kh) * m->head_dim * esize + size_t(d) * esize;
        float v_val = ((device const float*)(v + size_t(t) * m->kv_width * 4u))[within];
        store_elem(kv + v_off, v_val, m->kv_dtype);
    }
}

// ---------------------------------------------------------------------------
// sdpa_paged: batched online-softmax paged FlashAttention over one threadgroup
//   per (token, query head). Supports GQA, sliding window, and unified V = K.
// ---------------------------------------------------------------------------

kernel void sdpa_paged(
    device const uchar* q [[buffer(0)]],
    device const uint* seq_idx [[buffer(1)]],
    device const uint* pos [[buffer(2)]],
    device uchar* kv [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    device const uchar* meta_ptr [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const SdpaMeta* m = (device const SdpaMeta*)meta_ptr;
    device const uint* table = (device const uint*)(meta_ptr + m->table_off);
    uint token = tg.x;
    uint qh = tg.y;
    if (token >= m->num_tokens || qh >= m->num_q_heads) {
        return;
    }
    uint hd = m->head_dim;
    uint esize = elem_size(m->kv_dtype);
    uint group = m->num_q_heads / m->num_kv_heads;
    uint kh = qh / group;
    uint p = pos[token];
    uint first = (m->window > 0u) ? (p + 1u > m->window ? p + 1u - m->window : 0u) : 0u;
    uint seq = seq_idx[token];

    threadgroup float qsh[1024];
    threadgroup float wsh[128];
    threadgroup float red[128];
    for (uint d = tid; d < hd; d += 128u) {
        qsh[d] = ((device const float*)(q + size_t(token) * m->num_q_heads * hd * 4u
                                         + size_t(qh) * hd * 4u))[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[8];
    for (uint j = 0; j < 8u; j++) {
        acc[j] = 0.0f;
    }
    float running_max = -1e38f;
    float running_sum = 0.0f;

    uint kv_len = p - first + 1u;
    for (uint chunk0 = 0u; chunk0 < kv_len; chunk0 += 128u) {
        uint local = chunk0 + tid;
        float score = -1e38f;
        uint kvpos = first + local;
        bool valid = local < kv_len;
        if (valid) {
            uint page_idx = kvpos / m->block_tokens;
            uint page_off = kvpos - page_idx * m->block_tokens;
            uint page_id = table[seq * m->page_stride + page_idx];
            size_t tok_base = size_t(page_id) * m->page_size + size_t(page_off) * m->bytes_per_token
                              + size_t(m->slot_off);
            device const uchar* krow = kv + tok_base + size_t(kh) * hd * esize;
            float dot = 0.0f;
            for (uint d = 0; d < hd; d++) {
                dot += qsh[d] * load_elem(krow + size_t(d) * esize, m->kv_dtype);
            }
            score = dot * m->scale;
        }
        // Keep the max separate: the sum can start writing red before all
        // threads read the max. Its barriers precede reuse of wsh for weights.
        float chunk_max = block_max(score, wsh, tid, 128u);
        float new_max = max(running_max, chunk_max);
        float rescale = exp(running_max - new_max);
        float w = valid ? exp(score - new_max) : 0.0f;
        float chunk_sum = block_sum(w, red, tid, 128u);
        running_sum = running_sum * rescale + chunk_sum;
        running_max = new_max;
        wsh[tid] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale accumulated outputs and add this chunk's contribution.
        for (uint j = 0; j < 8u; j++) {
            uint d = tid + j * 128u;
            if (d < hd) {
                float contrib = 0.0f;
                for (uint i = 0; i < 128u; i++) {
                    float wi = wsh[i];
                    if (wi != 0.0f) {
                        uint kvpos_i = first + chunk0 + i;
                        uint page_idx = kvpos_i / m->block_tokens;
                        uint page_off = kvpos_i - page_idx * m->block_tokens;
                        uint page_id = table[seq * m->page_stride + page_idx];
                        size_t tok_base = size_t(page_id) * m->page_size
                                          + size_t(page_off) * m->bytes_per_token
                                          + size_t(m->slot_off);
                        uint v_head = (m->unified != 0u) ? kh : (m->num_kv_heads + kh);
                        device const uchar* vrow = kv + tok_base + size_t(v_head) * hd * esize;
                        contrib += wi * load_elem(vrow + size_t(d) * esize, m->kv_dtype);
                    }
                }
                acc[j] = acc[j] * rescale + contrib;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_sum = 1.0f / running_sum;
    device float* op = (device float*)(out + size_t(token) * m->num_q_heads * hd * 4u
                                       + size_t(qh) * hd * 4u);
    for (uint j = 0; j < 8u; j++) {
        uint d = tid + j * 128u;
        if (d < hd) {
            op[d] = acc[j] * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// silu_mul:
//   split == 0: out[r, j] = silu(gate[r, j]) * gate[r, n_half + j] (cols = 2*n_half)
//   split != 0: out[i] = silu(gate[i]) * up[i]                     (cols = n_half)
// ---------------------------------------------------------------------------

kernel void silu_mul(
    device const uchar* gate [[buffer(0)]],
    device const uchar* up [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    device const ActMeta* m = (device const ActMeta*)meta_ptr;
    uint n_half = (m->split != 0u) ? m->cols : (m->cols / 2u);
    uint total = m->rows * n_half;
    if (tid >= total) {
        return;
    }
    float g;
    float u;
    if (m->split != 0u) {
        g = ((device const float*)gate)[tid];
        u = ((device const float*)up)[tid];
    } else {
        uint r = tid / n_half;
        uint j = tid - r * n_half;
        device const float* row = (device const float*)(gate + size_t(r) * m->cols * 4u);
        g = row[j];
        u = row[n_half + j];
    }
    float silu = g / (1.0f + exp(-g));
    ((device float*)out)[tid] = silu * u;
}

// ---------------------------------------------------------------------------
// geglu:
//   split == 0: out[r, j] = gelu_pytorch_tanh(gate[r, j]) * gate[r, n_half + j]
//   split != 0: out[i] = gelu_pytorch_tanh(gate[i]) * up[i]
// ---------------------------------------------------------------------------

kernel void geglu(
    device const uchar* gate [[buffer(0)]],
    device const uchar* up [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    device const ActMeta* m = (device const ActMeta*)meta_ptr;
    uint n_half = (m->split != 0u) ? m->cols : (m->cols / 2u);
    uint total = m->rows * n_half;
    if (tid >= total) {
        return;
    }
    float x;
    float u;
    if (m->split != 0u) {
        x = ((device const float*)gate)[tid];
        u = ((device const float*)up)[tid];
    } else {
        uint r = tid / n_half;
        uint j = tid - r * n_half;
        device const float* row = (device const float*)(gate + size_t(r) * m->cols * 4u);
        x = row[j];
        u = row[n_half + j];
    }
    const float SQRT_2_OVER_PI = 0.7978846f;
    float inner = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
    // Clamp before tanh: tanh(±20) == ±1 exactly in f32, and unclamped large
    // arguments overflow Metal's tanh implementation (exp(2x) -> inf/inf = NaN)
    // for |x| >~ 10, which the CPU oracle saturates correctly.
    float gelu = 0.5f * x * (1.0f + tanh(clamp(inner, -20.0f, 20.0f)));
    ((device float*)out)[tid] = gelu * u;
}

// ---------------------------------------------------------------------------
// top_k_route: softmax over experts, select top-k (ties -> lower index), renormalize
//   one threadgroup per token row; tid 0 performs the serial selection
// ---------------------------------------------------------------------------

kernel void top_k_route(
    device const uchar* logits [[buffer(0)]],
    device uint* expert_ids [[buffer(1)]],
    device float* expert_weights [[buffer(2)]],
    device atomic_uint* token_counts [[buffer(3)]],
    device const uchar* meta_ptr [[buffer(4)]],
    uint tg_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const TopKRouteMeta* m = (device const TopKRouteMeta*)meta_ptr;
    if (tg_row >= m->num_tokens) {
        return;
    }
    uint E = m->num_experts;
    device const float* row = (device const float*)(logits + size_t(tg_row) * E * 4u);

    // Softmax over experts (f32), matching CpuRefBackend exactly.
    float max_v = -1e38f;
    for (uint e = 0; e < E; e++) {
        max_v = max(max_v, row[e]);
    }
    float sum = 0.0f;
    for (uint e = 0; e < E; e++) {
        sum += exp(row[e] - max_v);
    }
    if (tid == 0u) {
        float top_sum = 0.0f;
        uint selected[256];
        float selected_p[256];
        uint k = min(m->top_k, E);
        for (uint e = 0; e < E; e++) {
            selected_p[e] = exp(row[e] - max_v) / sum;
        }
        for (uint slot = 0u; slot < k; slot++) {
            float best_p = -1.0f;
            uint best_e = 0u;
            for (uint e = 0; e < E; e++) {
                if (selected_p[e] > best_p) {
                    best_p = selected_p[e];
                    best_e = e;
                }
            }
            // Mask the selected expert so the next slot picks the next largest (ties -> lower id).
            selected_p[best_e] = -2.0f;
            selected[slot] = best_e;
            top_sum += best_p;
        }
        for (uint slot = 0u; slot < k; slot++) {
            uint e = selected[slot];
            float prob = exp(row[e] - max_v) / sum;
            size_t out_idx = size_t(tg_row) * m->top_k + slot;
            expert_ids[out_idx] = e;
            expert_weights[out_idx] = prob / top_sum;
            atomic_fetch_add_explicit(&token_counts[e], 1u, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// clear_u32: zero a u32 range in the arena (counts buffer pre-pass)
// ---------------------------------------------------------------------------

kernel void clear_u32(
    device uint* dst [[buffer(0)]],
    device const uchar* meta_ptr [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    device const ClearMeta* m = (device const ClearMeta*)meta_ptr;
    if (tid < m->n) {
        dst[tid] = 0u;
    }
}

// ---------------------------------------------------------------------------
// One thread per (token, column): expand to route rows or reduce projected routes.
// ---------------------------------------------------------------------------

kernel void moe_grouped_gemm(
    device const uchar* x [[buffer(0)]],
    device const uchar* experts [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device const float* expert_weights [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    device const uchar* meta_ptr [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    device const MoeGemmMeta* m = (device const MoeGemmMeta*)meta_ptr;
    uint total = m->num_tokens * m->out_features;
    if (tid >= total) {
        return;
    }
    uint row = tid / m->out_features;
    uint col = tid - row * m->out_features;
    uint K = m->in_features;
    uint esize = elem_size(m->w_dtype);
    float acc = 0.0f;
    for (uint slot = 0u; slot < m->top_k; slot++) {
        size_t ridx = size_t(row) * m->top_k + slot;
        uint eid = expert_ids[ridx];
        size_t input_row = m->expand ? row : ridx;
        device const float* xr = (device const float*)(x + input_row * K * 4u);
        device const uchar* er = experts + size_t(eid) * m->out_features * K * esize
                               + size_t(col) * K * esize;
        float dot = 0.0f;
        for (uint k = 0; k < K; k++) {
            dot += xr[k] * load_elem(er + size_t(k) * esize, m->w_dtype);
        }
        if (m->expand) {
            ((device float*)out)[ridx * m->out_features + col] = dot;
        } else {
            acc += expert_weights[ridx] * dot;
        }
    }
    if (!m->expand) {
        ((device float*)(out + size_t(row) * m->out_features * 4u))[col] = acc;
    }
}

// ---------------------------------------------------------------------------
// gdn_step: recurrent gated-delta style state update, sequential per sequence
//   state[j] = 0.9 * state[j] + x[t, j];  out[t, j] = state[j]
//   one thread per (sequence, channel j)
// ---------------------------------------------------------------------------

kernel void gdn_step(
    device const uchar* qkv [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    device uchar* state_buf [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    device const GdnMeta* m = (device const GdnMeta*)meta_ptr;
    device const uint* pages = (device const uint*)(meta_ptr + m->pages_off);
    device const uint* offs = (device const uint*)(meta_ptr + m->offs_off);
    device const uint* tokidx = (device const uint*)(meta_ptr + m->tokidx_off);
    uint total = m->num_seqs * m->width;
    if (tid >= total) {
        return;
    }
    uint seq = tid / m->width;
    uint j = tid - seq * m->width;
    uint page_id = pages[seq];
    device float* state = (device float*)(state_buf + size_t(page_id) * m->page_size + m->state_base);
    for (uint i = offs[seq]; i < offs[seq + 1]; i++) {
        uint t = tokidx[i];
        float x = ((device const float*)(qkv + size_t(t) * m->width * 4u))[j];
        state[j] = 0.9f * state[j] + x;
        ((device float*)(out + size_t(t) * m->width * 4u))[j] = state[j];
    }
}

// ---------------------------------------------------------------------------
// short_conv_step: causal depthwise convolution over a rotating per-sequence window
//   one thread per (sequence, channel)
// ---------------------------------------------------------------------------

kernel void short_conv_step(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    device uchar* state_buf [[buffer(3)]],
    device const uchar* meta_ptr [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    device const ShortConvMeta* m = (device const ShortConvMeta*)meta_ptr;
    device const uint* pages = (device const uint*)(meta_ptr + m->pages_off);
    device const uint* offs = (device const uint*)(meta_ptr + m->offs_off);
    device const uint* tokidx = (device const uint*)(meta_ptr + m->tokidx_off);
    uint total = m->num_seqs * m->channels;
    if (tid >= total) {
        return;
    }
    uint seq = tid / m->channels;
    uint c = tid - seq * m->channels;
    uint page_id = pages[seq];
    device float* hist = (device float*)(state_buf + size_t(page_id) * m->page_size + m->state_base);
    uint esize = elem_size(m->w_dtype);
    device const uchar* wr = w + size_t(c) * m->k_len * esize;

    for (uint i = offs[seq]; i < offs[seq + 1]; i++) {
        uint t = tokidx[i];
        // Rotate the history window left by one, then push the new input.
        for (uint k = 0; k + 1u < m->k_len; k++) {
            hist[k] = hist[k + 1u];
        }
        hist[m->k_len - 1u] = ((device const float*)(x + size_t(t) * m->channels * 4u))[c];
        float acc = 0.0f;
        for (uint k = 0; k < m->k_len; k++) {
            acc += hist[k] * load_elem(wr + size_t(k) * esize, m->w_dtype);
        }
        ((device float*)(out + size_t(t) * m->channels * 4u))[c] = acc;
    }
}

// ---------------------------------------------------------------------------
// rel_pos_bias: scores[i, :] += bias_table[pos[i] % blen]
// ---------------------------------------------------------------------------

kernel void rel_pos_bias(
    device uchar* scores [[buffer(0)]],
    device const uchar* bias_table [[buffer(1)]],
    device const uint* pos [[buffer(2)]],
    device const uchar* meta_ptr [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    device const RelPosBiasMeta* m = (device const RelPosBiasMeta*)meta_ptr;
    uint total = m->rows * m->stride;
    if (tid >= total) {
        return;
    }
    uint row = tid / m->stride;
    uint col = tid - row * m->stride;
    uint bias_idx = pos[row] % m->blen;
    float bias = ((device const float*)bias_table)[bias_idx];
    device float* sp = (device float*)(scores + size_t(row) * m->stride * 4u);
    sp[col] += bias;
}

// ---------------------------------------------------------------------------
// sample_greedy: softcapped argmax per row (ties -> lowest token id)
//   one 256-thread threadgroup per row
// ---------------------------------------------------------------------------

kernel void sample_greedy(
    device const uchar* logits [[buffer(0)]],
    device uint* out [[buffer(1)]],
    device const uchar* meta_ptr [[buffer(2)]],
    uint tg_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const SampleMeta* m = (device const SampleMeta*)meta_ptr;
    if (tg_row >= m->rows) {
        return;
    }
    threadgroup float val_red[256];
    threadgroup uint idx_red[256];
    device const float* row = (device const float*)(logits + size_t(tg_row) * m->vocab * 4u);

    float best_val = -1e38f;
    uint best_idx = 0xffffffffu;
    for (uint i = tid; i < m->vocab; i += 256u) {
        float v = row[i];
        if (m->has_softcap != 0u) {
            v = m->softcap * tanh(v / m->softcap);
        }
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    val_red[tid] = best_val;
    idx_red[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = val_red[tid];
            uint oi = idx_red[tid];
            float nv = val_red[tid + s];
            uint ni = idx_red[tid + s];
            if (nv > ov || (nv == ov && ni < oi)) {
                val_red[tid] = nv;
                idx_red[tid] = ni;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out[tg_row] = idx_red[0];
    }
}