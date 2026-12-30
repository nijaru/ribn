// Ribn CUDA compute kernels (Stage 2a: port of ribn-metal `shaders/ops.metal`).
//
// Built for sm_89 (RTX 4090); sm_80 is the supported floor. No fast-math flags:
// math uses expf/tanhf/sinf/cosf/powf/rsqrtf/fmaxf/fminf, mirroring Metal's
// exp/tanh/sin/cos/pow/rsqrt/max/clamp.
//
// Conventions (identical to the Metal shaders):
// - Every operand is a separate kernel argument (`const unsigned char*` for
//   device uchar buffers, `float*`/`unsigned int*` for typed buffers).
// - Scalar metadata lives in a per-launch meta region passed as
//   `const unsigned char*`; each kernel casts it to a struct below. The structs
//   mirror the `#[repr(C)]` Rust definitions in ribn-metal `runner.rs`
//   field-for-field (all fields are 4-byte, in the same order, no padding).
// - Activations are f32. Weights and KV elements are f32 or bfloat16, selected
//   by a dtype tag (0 = f32, 1 = bf16) via load_elem/store_elem. BF16 widening
//   is exact; narrowing uses __float2bfloat16_rn (round-to-nearest-even),
//   matching Metal's `bfloat(float)` conversion and `ribn_core::f32_to_bf16`.
//
// Launch geometry (mirrors the Metal dispatch sizes in runner.rs):
// - "1D" kernels: blockDim.x = 256, gridDim.x = ceil(total / 256); the global
//   thread id is blockIdx.x * blockDim.x + threadIdx.x (Metal
//   thread_position_in_grid). embed_gather, residual_add, narrow_copy, rope,
//   kv_scatter, silu_mul, geglu, clear_u32, moe_grouped_gemm, gdn_step,
//   short_conv_step, rel_pos_bias.
// - rms_norm / add_rms_norm / sample_greedy: one block per row
//   (blockIdx.x = row), blockDim.x = 256.
// - linear_gemv: one 32-thread block per (row, col): blockIdx.x = col,
//   blockIdx.y = row, blockDim.x = 32. Axes swapped vs Metal because
//   gridDim.y is capped at 65535 while out_features can reach vocab size
//   (262144 for Gemma 4); gridDim.x allows up to 2^31-1 blocks.
// - linear_gemm: FP16 tensor-core WMMA (see kernel); blockDim(256, 1, 1),
//   blockIdx.x tiles rows by 64, blockIdx.y tiles cols by 64.
// - sdpa_paged: one 128-thread block per (token, query head):
//   blockIdx.x = token, blockIdx.y = qh, blockDim.x = 128.
// - top_k_route: one block per token (blockIdx.x = token), blockDim.x = 32;
//   thread 0 performs the serial selection, as in Metal.

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include "glimmer.cuh"
#include "glimmer_verify.cuh"
#include "qwen4_scan.cuh"
#include "qwen4_fp8.cuh"
#include "qwen4_ple.cuh"
#include "qwen4_attention.cuh"
#include "qwen4_sparse.cuh"

namespace {

constexpr uint32_t DT_F32 = 0u;
constexpr uint32_t DT_BF16 = 1u;

__device__ __forceinline__ uint32_t elem_size(uint32_t dtype) {
  return dtype == DT_F32 ? 4u : 2u;
}

__device__ __forceinline__ float load_elem(const unsigned char* p, uint32_t dtype) {
  if (dtype == DT_F32) {
    return *reinterpret_cast<const float*>(p);
  }
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

__device__ __forceinline__ void store_elem(unsigned char* p, float v, uint32_t dtype) {
  if (dtype == DT_BF16) {
    *reinterpret_cast<__nv_bfloat16*>(p) = __float2bfloat16_rn(v);
  } else {
    *reinterpret_cast<float*>(p) = v;
  }
}

// Flattened global thread id (Metal thread_position_in_grid for 1D launches).
__device__ __forceinline__ size_t global_tid() {
  return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

}  // namespace

// ---------------------------------------------------------------------------
// Metadata structs (mirror ops.metal / ribn-metal runner.rs `#[repr(C)]`)
// ---------------------------------------------------------------------------

struct EmbedMeta {
  uint32_t n;
  uint32_t hidden;
  uint32_t w_dtype;
};

struct RmsNormMeta {
  uint32_t rows;
  uint32_t d;
  float eps;
  uint32_t w_dtype;
};

struct AddRmsNormMeta {
  uint32_t rows;
  uint32_t d;
  float eps;
  uint32_t w_dtype;
};

struct ResidualAddMeta {
  uint32_t n;
  float scale;
};

struct NarrowCopyMeta {
  uint32_t rows;
  uint32_t src_cols;
  uint32_t col_offset;
  uint32_t out_cols;
  float scale;
};

struct LinearMeta {
  uint32_t rows;
  uint32_t out_features;
  uint32_t in_features;
  uint32_t w_dtype;
};

struct RopeMeta {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  float theta;
  uint32_t proportional;
  uint32_t interleaved;
};

struct KvScatterMeta {
  uint32_t tokens;
  uint32_t kv_width;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t block_tokens;
  uint32_t num_seqs;
  uint32_t page_stride;
  uint32_t bytes_per_token;
  uint32_t kv_dtype;
  uint32_t unified;
  uint32_t page_size;
  uint32_t slot_off;
};

struct SdpaMeta {
  uint32_t num_tokens;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  float scale;
  uint32_t window;
  uint32_t unified;
  uint32_t kv_dtype;
  uint32_t block_tokens;
  uint32_t num_seqs;
  uint32_t page_stride;
  uint32_t bytes_per_token;
  uint32_t page_size;
  uint32_t table_off;
  uint32_t slot_off;
  uint32_t splits;
};

struct ActMeta {
  uint32_t rows;
  uint32_t cols;
  uint32_t split;
};

struct TopKRouteMeta {
  uint32_t num_tokens;
  uint32_t num_experts;
  uint32_t top_k;
};

struct ClearMeta {
  uint32_t n;
};

struct CastMeta {
  uint32_t n;
};

struct QuantMeta {
  uint32_t rows;
  uint32_t k;
};

struct PostScaleMeta {
  uint32_t rows;
  uint32_t n;
};

struct MoeGemmMeta {
  uint32_t expand;
  uint32_t num_tokens;
  uint32_t out_features;
  uint32_t in_features;
  uint32_t top_k;
  uint32_t w_dtype;
};

struct GdnMeta {
  uint32_t num_tokens;
  uint32_t num_seqs;
  uint32_t width;
  uint32_t state_base;
  uint32_t page_size;
  uint32_t pages_off;
  uint32_t offs_off;
  uint32_t tokidx_off;
};

struct ShortConvMeta {
  uint32_t num_tokens;
  uint32_t num_seqs;
  uint32_t channels;
  uint32_t k_len;
  uint32_t w_dtype;
  uint32_t state_base;
  uint32_t page_size;
  uint32_t pages_off;
  uint32_t offs_off;
  uint32_t tokidx_off;
};

struct RelPosBiasMeta {
  uint32_t rows;
  uint32_t stride;
  uint32_t blen;
};

struct SampleMeta {
  uint32_t rows;
  uint32_t vocab;
  float softcap;
  uint32_t has_softcap;
  uint32_t splits;
};

__device__ __forceinline__ float4 f4_mul(float4 a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// One argmax candidate step: optional softcap, then keep the larger value
// (ties resolve to the lowest token id). Shared by sample_greedy's scan.
__device__ __forceinline__ void argmax_consider(float v, uint32_t i, bool has_cap, float cap,
                                                float& best_val, uint32_t& best_idx) {
  if (has_cap) {
    v = cap * tanhf(v / cap);
  }
  if (v > best_val || (v == best_val && i < best_idx)) {
    best_val = v;
    best_idx = i;
  }
}

// ---------------------------------------------------------------------------
// Block reductions (shared memory, block size <= 256; n must be a power of
// two, as on Metal). Same halving tree as Metal's block_max/block_sum, so the
// floating-point reduction order is preserved exactly. Every thread in the
// block must call these (no divergent early-out before the call).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float block_max(float v, float* red, uint32_t tid, uint32_t n) {
  red[tid] = v;
  __syncthreads();
  for (uint32_t s = n >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      red[tid] = fmaxf(red[tid], red[tid + s]);
    }
    __syncthreads();
  }
  return red[0];
}

__device__ __forceinline__ float block_sum(float v, float* red, uint32_t tid, uint32_t n) {
  red[tid] = v;
  __syncthreads();
  for (uint32_t s = n >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      red[tid] += red[tid + s];
    }
    __syncthreads();
  }
  return red[0];
}

// ---------------------------------------------------------------------------
// embed_gather: weight [vocab, hidden] (f32|bf16), ids [n] u32 -> out [n, hidden] f32
// ---------------------------------------------------------------------------

extern "C" __global__ void embed_gather(const unsigned char* weight,
                                        const unsigned int* ids,
                                        unsigned char* out,
                                        const unsigned char* meta_ptr) {
  const EmbedMeta* m = reinterpret_cast<const EmbedMeta*>(meta_ptr);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->n) * m->hidden;
  if (tid >= total) {
    return;
  }
  uint32_t row = static_cast<uint32_t>(tid / m->hidden);
  uint32_t col = static_cast<uint32_t>(tid - static_cast<size_t>(row) * m->hidden);
  uint32_t id = ids[row];
  uint32_t esize = elem_size(m->w_dtype);
  const unsigned char* src =
      weight + static_cast<size_t>(id) * m->hidden * esize + static_cast<size_t>(col) * esize;
  store_elem(out + static_cast<size_t>(row) * m->hidden * 4u + static_cast<size_t>(col) * 4u,
             load_elem(src, m->w_dtype), DT_F32);
}

// ---------------------------------------------------------------------------
// rms_norm: x [rows, d] f32, w [d] -> out [rows, d] f32
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void rms_norm_impl(
    const unsigned char* x, const unsigned char* w, unsigned char* out, const RmsNormMeta* m) {
  __shared__ float red[256];
  uint32_t tg_row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  if (tg_row >= m->rows) {
    return;
  }
  const float* xr = reinterpret_cast<const float*>(x + static_cast<size_t>(tg_row) * m->d * 4u);
  float* orow = reinterpret_cast<float*>(out + static_cast<size_t>(tg_row) * m->d * 4u);
  const unsigned char* wrow = w;
  const bool xvec = ((reinterpret_cast<size_t>(xr) & 15u) == 0u) && (m->d % 4u == 0u);
  const bool wvec_f32 =
      xvec && m->w_dtype == DT_F32 && ((reinterpret_cast<size_t>(wrow) & 15u) == 0u);
  const bool wvec_bf16 =
      xvec && m->w_dtype == DT_BF16 && (m->d % 8u == 0u) &&
      ((reinterpret_cast<size_t>(wrow) & 15u) == 0u);

  float partial = 0.0f;
  if (xvec) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const uint32_t n4 = m->d / 4u;
    for (uint32_t j = tid; j < n4; j += 256u) {
      const float4 v = x4[j];
      partial += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (uint32_t j = tid; j < m->d; j += 256u) {
      const float v = xr[j];
      partial += v * v;
    }
  }
  float mean_sq = block_sum(partial, red, tid, 256u) / static_cast<float>(m->d);
  float inv = rsqrtf(mean_sq + m->eps);
  __syncthreads();
  if (wvec_f32) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(wrow);
    float4* o4 = reinterpret_cast<float4*>(orow);
    const uint32_t n4 = m->d / 4u;
    for (uint32_t j = tid; j < n4; j += 256u) {
      const float4 xv = x4[j];
      const float4 wv = w4[j];
      o4[j] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z,
                          xv.w * inv * wv.w);
    }
  } else if (wvec_bf16) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const uint32_t n8 = m->d / 8u;
    for (uint32_t j = tid; j < n8; j += 256u) {
      const uint4 packed = w4[j];
      const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
      float4 out_lo;
      float4 out_hi;
#pragma unroll
      for (uint32_t k = 0; k < 4u; ++k) {
        const float2 f =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[k]));
        const uint32_t d0 = j * 8u + 2u * k;
        if (k < 2u) {
          (&out_lo.x)[2u * k] = xr[d0] * inv * f.x;
          (&out_lo.x)[2u * k + 1u] = xr[d0 + 1u] * inv * f.y;
        } else {
          (&out_hi.x)[2u * (k - 2u)] = xr[d0] * inv * f.x;
          (&out_hi.x)[2u * (k - 2u) + 1u] = xr[d0 + 1u] * inv * f.y;
        }
      }
      reinterpret_cast<float4*>(orow)[2u * j] = out_lo;
      reinterpret_cast<float4*>(orow)[2u * j + 1u] = out_hi;
    }
  } else {
    for (uint32_t j = tid; j < m->d; j += 256u) {
      float wv = load_elem(wrow + static_cast<size_t>(j) * elem_size(m->w_dtype), m->w_dtype);
      orow[j] = xr[j] * inv * wv;
    }
  }
}

extern "C" __global__ void rms_norm(const unsigned char* x,
                                    const unsigned char* w,
                                    unsigned char* out,
                                    const unsigned char* meta_ptr) {
  rms_norm_impl(x, w, out, reinterpret_cast<const RmsNormMeta*>(meta_ptr));
}

extern "C" __global__ void glimmer_rms_norm(
    const unsigned char* x, const unsigned char* w, unsigned char* out, uint32_t width, float eps) {
  const RmsNormMeta meta{gridDim.x, width, eps, DT_F32};
  rms_norm_impl(x, w, out, &meta);
}

// ---------------------------------------------------------------------------
// Residual merge with optional normalization of the updated stream.
// All dimensions in metadata count scalar elements, not float4s.
struct RmsMergeMeta {
  uint32_t width, stride, offset, weight, next_weight;
  float eps, x_scale, skip_scale, scale;
};

__device__ __forceinline__ void store_bf16x4(void* dst, unsigned j, float4 v) {
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(dst) + 2 * j;
  pairs[0] = __floats2bfloat162_rn(v.x, v.y);
  pairs[1] = __floats2bfloat162_rn(v.z, v.w);
}

// Normalize straight into the cuBLAS input. The host checks width 2560.
// Keep the float4 grouping and reduction order of rms_norm_impl.
extern "C" __global__ void rms_stage(const float4* x, const unsigned char* weight,
                                     void* dst, const RmsNormMeta* m) {
  __shared__ float red[256];
  unsigned tid = threadIdx.x;
  float4 values[3];
  float sum = 0.f;
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    unsigned j = tid + i * 256;
    if (j < 640) {
      float4 v = x[blockIdx.x * 640 + j];
      values[i] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  float inv = rsqrtf(block_sum(sum, red, tid, 256u) / 2560.f + m->eps);
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    unsigned j = tid + i * 256;
    if (j < 640) {
      float4 v = values[i];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) {
        float gain = load_elem(weight + (4 * j + k) * elem_size(m->w_dtype), m->w_dtype);
        (&v.x)[k] = (&v.x)[k] * inv * gain;
      }
      store_bf16x4(dst, blockIdx.x * 640 + j, v);
    }
  }
}

template<bool Stage>
__device__ __forceinline__ void merge_impl(const float4* x, const unsigned char* weight,
                                     const float4* skip, float4* out,
                                     const unsigned char* next_weight, float4* next,
                                     const RmsMergeMeta* m) {
  __shared__ float red[256];
  const unsigned tid = threadIdx.x;
  const unsigned width = m->width / 4;
  const unsigned src = (blockIdx.x * m->stride + m->offset) / 4;
  const unsigned dst = blockIdx.x * width;
  // Match rms_norm_impl's per-thread grouping and block reduction exactly.
  float4 values[3];
  float sum = 0.f;
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    unsigned j = tid + i * 256;
    if (j < width) {
      float4 v = x[src + j];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k)
        (&v.x)[k] = __fmul_rn((&v.x)[k], m->x_scale);
      values[i] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  float inv = rsqrtf(block_sum(sum, red, tid, 256u) / float(m->width) + m->eps);
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    unsigned j = tid + i * 256;
    if (j < width) {
      float4 v = values[i], r = skip[src + j];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) {
        float gain = load_elem(weight + (4 * j + k) * elem_size(m->weight), m->weight);
        // The separate normalization and narrow copies round before addition.
        float y = __fmul_rn((&v.x)[k] * inv, gain);
        (&r.x)[k] = (__fmul_rn((&r.x)[k], m->skip_scale) + y) * m->scale;
      }
      out[dst + j] = r;
      values[i] = r;
    }
  }
  if (!next_weight) {
    if constexpr (Stage) {
#pragma unroll
      for (unsigned i = 0; i < 3; ++i) {
        unsigned j = tid + i * 256;
        if (j < width) store_bf16x4(next, dst + j, values[i]);
      }
    }
    return;
  }
  __syncthreads();  // All readers of the first reduction must finish before reuse.
  sum = 0.f;
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    if (tid + i * 256 < width) {
      float4 v = values[i];
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  inv = rsqrtf(block_sum(sum, red, tid, 256u) / float(m->width) + m->eps);
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    unsigned j = tid + i * 256;
    if (j < width) {
      float4 v = values[i];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) {
        float gain = load_elem(next_weight + (4 * j + k) * elem_size(m->next_weight),
                               m->next_weight);
        (&v.x)[k] = (&v.x)[k] * inv * gain;
      }
      if constexpr (Stage) store_bf16x4(next, dst + j, v);
      else next[dst + j] = v;
    }
  }
}

extern "C" __global__ void rms_merge(const float4* x, const unsigned char* weight,
                                     const float4* skip, float4* out,
                                     const unsigned char* next_weight, float4* next,
                                     const RmsMergeMeta* m) {
  merge_impl<false>(x, weight, skip, out, next_weight, next, m);
}

extern "C" __global__ void merge_stage(const float4* x, const unsigned char* weight,
                                       const float4* skip, float4* out,
                                       const unsigned char* next_weight, float4* stage,
                                       const RmsMergeMeta* m) {
  merge_impl<true>(x, weight, skip, out, next_weight, stage, m);
}

// ---------------------------------------------------------------------------
// add_rms_norm: x (in/out) += res, then normalize into out
// ---------------------------------------------------------------------------

extern "C" __global__ void add_rms_norm(unsigned char* x,
                                        const unsigned char* res,
                                        const unsigned char* w,
                                        unsigned char* out,
                                        const unsigned char* meta_ptr) {
  __shared__ float red[256];
  const AddRmsNormMeta* m = reinterpret_cast<const AddRmsNormMeta*>(meta_ptr);
  uint32_t tg_row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  if (tg_row >= m->rows) {
    return;
  }
  float* xr = reinterpret_cast<float*>(x + static_cast<size_t>(tg_row) * m->d * 4u);
  const float* rr = reinterpret_cast<const float*>(res + static_cast<size_t>(tg_row) * m->d * 4u);
  float* orow = reinterpret_cast<float*>(out + static_cast<size_t>(tg_row) * m->d * 4u);

  const bool xvec = ((reinterpret_cast<size_t>(xr) & 15u) == 0u) && (m->d % 4u == 0u);
  const bool wvec_f32 =
      xvec && m->w_dtype == DT_F32 && ((reinterpret_cast<size_t>(w) & 15u) == 0u);
  const bool wvec_bf16 =
      xvec && m->w_dtype == DT_BF16 && (m->d % 8u == 0u) &&
      ((reinterpret_cast<size_t>(w) & 15u) == 0u);

  float partial = 0.0f;
  if (xvec) {
    float4* x4 = reinterpret_cast<float4*>(xr);
    const float4* r4 = reinterpret_cast<const float4*>(rr);
    const uint32_t n4 = m->d / 4u;
    for (uint32_t j = tid; j < n4; j += 256u) {
      const float4 xv = x4[j];
      const float4 rv = r4[j];
      const float4 s = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
      x4[j] = s;
      partial += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
  } else {
    for (uint32_t j = tid; j < m->d; j += 256u) {
      float v = xr[j] + rr[j];
      xr[j] = v;
      partial += v * v;
    }
  }
  float mean_sq = block_sum(partial, red, tid, 256u) / static_cast<float>(m->d);
  float inv = rsqrtf(mean_sq + m->eps);
  __syncthreads();
  if (wvec_f32) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(tg_row) * m->d * 4u);
    const uint32_t n4 = m->d / 4u;
    for (uint32_t j = tid; j < n4; j += 256u) {
      const float4 xv = x4[j];
      const float4 wv = w4[j];
      o4[j] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z,
                          xv.w * inv * wv.w);
    }
  } else if (wvec_bf16) {
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint32_t n8 = m->d / 8u;
    for (uint32_t j = tid; j < n8; j += 256u) {
      const uint4 packed = w4[j];
      const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
      float4 out_lo;
      float4 out_hi;
#pragma unroll
      for (uint32_t k = 0; k < 4u; ++k) {
        const float2 f =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[k]));
        const uint32_t d0 = j * 8u + 2u * k;
        if (k < 2u) {
          (&out_lo.x)[2u * k] = xr[d0] * inv * f.x;
          (&out_lo.x)[2u * k + 1u] = xr[d0 + 1u] * inv * f.y;
        } else {
          (&out_hi.x)[2u * (k - 2u)] = xr[d0] * inv * f.x;
          (&out_hi.x)[2u * (k - 2u) + 1u] = xr[d0 + 1u] * inv * f.y;
        }
      }
      reinterpret_cast<float4*>(orow)[2u * j] = out_lo;
      reinterpret_cast<float4*>(orow)[2u * j + 1u] = out_hi;
    }
  } else {
    for (uint32_t j = tid; j < m->d; j += 256u) {
      float wv = load_elem(w + static_cast<size_t>(j) * elem_size(m->w_dtype), m->w_dtype);
      orow[j] = xr[j] * inv * wv;
    }
  }
}

// ---------------------------------------------------------------------------
// residual_add: x = (x + res) * scale
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void residual_add_impl(
    unsigned char* x, const unsigned char* res, const ResidualAddMeta* m) {
  size_t tid = global_tid();
  if (tid >= m->n) {
    return;
  }
  float* xp = reinterpret_cast<float*>(x + tid * 4u);
  const float* rp = reinterpret_cast<const float*>(res + tid * 4u);
  xp[0] = (xp[0] + rp[0]) * m->scale;
}

extern "C" __global__ void residual_add(unsigned char* x,
                                        const unsigned char* res,
                                        const unsigned char* meta_ptr) {
  residual_add_impl(x, res, reinterpret_cast<const ResidualAddMeta*>(meta_ptr));
}

extern "C" __global__ void glimmer_residual_add(
    unsigned char* x, const unsigned char* res, uint32_t n) {
  const ResidualAddMeta meta{n, 1.f};
  residual_add_impl(x, res, &meta);
}

// ---------------------------------------------------------------------------
// narrow_copy: out [rows, out_cols] f32 = src[row, col_offset..] * scale
// ---------------------------------------------------------------------------

extern "C" __global__ void narrow_copy(const unsigned char* src,
                                       unsigned char* out,
                                       const unsigned char* meta_ptr) {
  const NarrowCopyMeta* m = reinterpret_cast<const NarrowCopyMeta*>(meta_ptr);
  size_t tid = global_tid();
  if (tid >= static_cast<size_t>(m->rows) * m->out_cols) {
    return;
  }
  uint32_t row = static_cast<uint32_t>(tid / m->out_cols);
  uint32_t col = static_cast<uint32_t>(tid % m->out_cols);
  const float* sp = reinterpret_cast<const float*>(
      src + (static_cast<size_t>(row) * m->src_cols + (m->col_offset + col)) * 4u);
  float* op = reinterpret_cast<float*>(out + tid * 4u);
  op[0] = sp[0] * m->scale;
}

// ---------------------------------------------------------------------------
// linear_gemv: x [rows, K] f32, w [N, K] (f32|bf16) -> out [rows, N] f32
//   one 32-thread block per (row, col); shared-memory reduction identical to
//   Metal's block_sum tree (no warp shuffle, per the port instructions).
//   Fast paths load uint4 (8xbf16) / float4 chunks per lane when K and the
//   weight-row alignment allow; the k-partition differs from a serial dot but
//   stays within the parity tolerance. Scalar fallback covers odd shapes.
// ---------------------------------------------------------------------------

extern "C" __global__ void linear_gemv(const unsigned char* x,
                                       const unsigned char* w,
                                       unsigned char* out,
                                       const unsigned char* meta_ptr) {
  const LinearMeta* m = reinterpret_cast<const LinearMeta*>(meta_ptr);
  __shared__ float red[32];
  uint32_t row = blockIdx.y;
  uint32_t col = blockIdx.x;
  uint32_t lane = threadIdx.x;
  if (row >= m->rows || col >= m->out_features) {
    return;
  }
  const float* xr =
      reinterpret_cast<const float*>(x + static_cast<size_t>(row) * m->in_features * 4u);
  uint32_t esize = elem_size(m->w_dtype);
  const unsigned char* wr = w + static_cast<size_t>(col) * m->in_features * esize;

  float acc = 0.0f;
  const uint32_t K = m->in_features;
  const bool aligned16 = (reinterpret_cast<size_t>(wr) & 15u) == 0u;
  if (m->w_dtype == DT_BF16 && aligned16 && K % 8u == 0u) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const uint32_t blocks = K / 8u;
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const uint4 packed = w4[b];
      const float* xv = xr + static_cast<size_t>(b) * 8u;
      const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const float2 f =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[j]));
        acc += xv[2u * j] * f.x + xv[2u * j + 1u] * f.y;
      }
    }
  } else if (m->w_dtype == DT_F32 && aligned16 && K % 4u == 0u) {
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    const uint32_t blocks = K / 4u;
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const float4 wv = w4[b];
      const float* xv = xr + static_cast<size_t>(b) * 4u;
      acc += xv[0] * wv.x + xv[1] * wv.y + xv[2] * wv.z + xv[3] * wv.w;
    }
  } else {
    for (uint32_t k = lane; k < K; k += 32u) {
      acc += xr[k] * load_elem(wr + static_cast<size_t>(k) * esize, m->w_dtype);
    }
  }
  float total = block_sum(acc, red, lane, 32u);
  if (lane == 0) {
    reinterpret_cast<float*>(out + (static_cast<size_t>(row) * m->out_features + col) * 4u)[0] =
        total;
  }
}

// ---------------------------------------------------------------------------
// linear_gemv_b<N>: weight-stationary batched GEMV for small row counts
// (decode batches, 2..=32 rows). One 32-thread block per output column;
// each weight element is loaded once and applied to all rows held in
// registers (template arity = row-bucket bound; rows below the bound run
// guarded lanes). Weights are thus read once per step regardless of row
// count, unlike linear_gemv (weight re-read per row) and linear_gemm
// (full 64-row tiles even for 4 rows). Accumulation is f32 (bf16 weights
// widen exactly), matching linear_gemv numerics. Activations are read per
// (row, chunk) slice directly from global memory: [rows, K] is small and
// L2-resident, and slices are coalesced across lanes.
// ---------------------------------------------------------------------------

// Fold the lane tree (16, 8, 4, 2, 1) while splitting row ownership.
// At each split, partners exchange only the half they won't keep. Both
// compute lower-lane + upper-lane, but for disjoint rows. Once each lane
// owns one row, finish the tree within its contiguous group of lanes.
template <uint32_t N, uint32_t D>
__device__ __forceinline__ float gemv_reduce_scatter(float* acc, uint32_t lane) {
  if constexpr (N > 1u) {
    const bool upper = (lane & D) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < N / 2u; ++i) {
      const float a = acc[i], b = acc[i + N / 2u];
      const float peer = __shfl_xor_sync(0xffffffffu, upper ? a : b, D);
      acc[i] = (upper ? peer : a) + (upper ? b : peer);
    }
    return gemv_reduce_scatter<N / 2u, D / 2u>(acc, lane);
  } else {
    float sum = acc[0];
#pragma unroll
    for (uint32_t d = D; d > 0u; d >>= 1u) {
      sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
  }
}

template <uint32_t R>
__device__ __forceinline__ void linear_gemv_b_impl(const unsigned char* x,
                                                   const unsigned char* w,
                                                   unsigned char* out,
                                                   const unsigned char* meta_ptr) {
  const LinearMeta* m = reinterpret_cast<const LinearMeta*>(meta_ptr);
  __shared__ float red[32];
  uint32_t col = blockIdx.x;
  uint32_t lane = threadIdx.x;
  uint32_t rows = m->rows;
  if (col >= m->out_features) {
    return;
  }
  const uint32_t K = m->in_features;
  uint32_t esize = elem_size(m->w_dtype);
  const unsigned char* wr = w + static_cast<size_t>(col) * K * esize;
  const float* xbase = reinterpret_cast<const float*>(x);

  float acc[R];
#pragma unroll
  for (uint32_t r = 0; r < R; r++) {
    acc[r] = 0.0f;
  }

  const bool w_aligned16 = (reinterpret_cast<size_t>(wr) & 15u) == 0u;
  const bool bf16_fast = m->w_dtype == DT_BF16 && w_aligned16 && (K % 8u) == 0u;
  const bool f32_fast = m->w_dtype == DT_F32 && w_aligned16 && (K % 4u) == 0u;
  // Activation slices are 8-wide (bf16 path) at offsets multiple of 32B when
  // K % 8 == 0, so float4 loads are safe whenever the base is 16B aligned.
  const bool xvec = ((reinterpret_cast<size_t>(xbase) & 15u) == 0u) && (K % 4u) == 0u;

  if (bf16_fast) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const uint32_t blocks8 = K / 8u;
    for (uint32_t b = lane; b < blocks8; b += 32u) {
      uint4 packed = w4[b];
      const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
      float wf[8];
#pragma unroll
      for (uint32_t j = 0; j < 4u; j++) {
        const float2 f =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[j]));
        wf[2u * j] = f.x;
        wf[2u * j + 1u] = f.y;
      }
      const float* xv = xbase + static_cast<size_t>(b) * 8u;
#pragma unroll
      for (uint32_t r = 0; r < R; r++) {
        if (r < rows) {
          const float* xr = xv + static_cast<size_t>(r) * K;
          float s = 0.0f;
          if (xvec) {
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            float4 xa = xr4[0];
            float4 xb = xr4[1];
            s = xa.x * wf[0] + xa.y * wf[1] + xa.z * wf[2] + xa.w * wf[3] + xb.x * wf[4] +
                xb.y * wf[5] + xb.z * wf[6] + xb.w * wf[7];
          } else {
#pragma unroll
            for (uint32_t j = 0; j < 8u; j++) {
              s += xr[j] * wf[j];
            }
          }
          acc[r] += s;
        }
      }
    }
  } else if (f32_fast) {
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    const uint32_t blocks4 = K / 4u;
    for (uint32_t b = lane; b < blocks4; b += 32u) {
      float4 wv = w4[b];
      const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
      const float* xv = xbase + static_cast<size_t>(b) * 4u;
#pragma unroll
      for (uint32_t r = 0; r < R; r++) {
        if (r < rows) {
          const float* xr = xv + static_cast<size_t>(r) * K;
          float s = 0.0f;
          if (xvec) {
            float4 xa = reinterpret_cast<const float4*>(xr)[0];
            s = xa.x * wf[0] + xa.y * wf[1] + xa.z * wf[2] + xa.w * wf[3];
          } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) {
              s += xr[j] * wf[j];
            }
          }
          acc[r] += s;
        }
      }
    }
  } else {
    for (uint32_t k = lane; k < K; k += 32u) {
      float wv = load_elem(wr + static_cast<size_t>(k) * esize, m->w_dtype);
#pragma unroll
      for (uint32_t r = 0; r < R; r++) {
        if (r < rows) {
          acc[r] += xbase[static_cast<size_t>(r) * K + k] * wv;
        }
      }
    }
  }

  if constexpr (R <= 16u) {
    if (bf16_fast && xvec) {
      // All lanes participate, including zero-filled bucket padding.
      constexpr uint32_t group = 32u / R;
      const uint32_t r = lane / group;
      const float total = gemv_reduce_scatter<R, 16u>(acc, lane);
      if (lane % group == 0u && r < rows) {
        reinterpret_cast<float*>(out)[static_cast<size_t>(r) * m->out_features + col] = total;
      }
      return;
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < R; r++) {
    if (r < rows) {
      float total = block_sum(acc[r], red, lane, 32u);
      if (lane == 0) {
        reinterpret_cast<float*>(
            out + (static_cast<size_t>(r) * m->out_features + col) * 4u)[0] = total;
      }
    }
  }
}

#define LINEAR_GEMV_B(NAME, R)                                                     \
  extern "C" __global__ void NAME(const unsigned char* x, const unsigned char* w, \
                                  unsigned char* out, const unsigned char* meta_ptr) { \
    linear_gemv_b_impl<R>(x, w, out, meta_ptr);                                    \
  }

LINEAR_GEMV_B(linear_gemv_b2, 2u)
LINEAR_GEMV_B(linear_gemv_b4, 4u)
LINEAR_GEMV_B(linear_gemv_b8, 8u)
LINEAR_GEMV_B(linear_gemv_b16, 16u)
LINEAR_GEMV_B(linear_gemv_b32, 32u)

// ---------------------------------------------------------------------------
// linear_gemm (prefill path): FP16 tensor-core WMMA (CUDA 13 wmma has no
// TF32 fragments; FP16 has the same 10-bit mantissa).
//   Block tile 64x64, K tiled by 32 through shared memory; 8 warps in a
//   2x4 grid each own a 32x16 micro-tile (two m16n16k16 accumulator
//   fragments). blockIdx.x tiles rows, blockIdx.y tiles cols.
//   Activations (f32) round to FP16 on the shared-memory load (clamped
//   to FP16 range first); bf16 weights convert to FP16 exactly for
//   normal-range values, f32 weights round like the activations.
//   Accumulation over k is ascending in 16-wide MMA steps within and
//   across K tiles, so results are identical for a given output
//   regardless of the step's row count (chunked == single-step).
//   Out-of-range tile lanes are zero-filled and stores are staged
//   through shared memory with per-element bounds checks.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float clampf(float v) {
  return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ __half act_to_half(float v) {
  return __float2half_rn(clampf(v));
}

__device__ __forceinline__ __half weight_to_half(const unsigned char* p, uint32_t dtype) {
  return __float2half_rn(load_elem(p, dtype));
}

__device__ __forceinline__ __half2 bf16x2_to_half2(uint32_t packed) {
  __nv_bfloat162 p = *reinterpret_cast<__nv_bfloat162*>(&packed);
  return __float22half2_rn(__bfloat1622float2(p));
}

extern "C" __global__ void linear_gemm(const unsigned char* x,
                                       const unsigned char* w,
                                       unsigned char* out,
                                       const unsigned char* meta_ptr) {
  constexpr uint32_t BM = 64u;
  constexpr uint32_t BN = 64u;
  constexpr uint32_t BK = 32u;
  const LinearMeta* m = reinterpret_cast<const LinearMeta*>(meta_ptr);
  uint32_t row0 = blockIdx.x * BM;
  uint32_t col0 = blockIdx.y * BN;
  uint32_t K = m->in_features;
  uint32_t esize = elem_size(m->w_dtype);
  __shared__ __half xs[BM][BK];
  __shared__ __half ws[BN][BK];
  __shared__ float os[BM][BN];

  uint32_t tid = threadIdx.x;
  uint32_t warp = tid >> 5;
  uint32_t warp_row = (warp >> 2) * 32u;  // 2 warp rows
  uint32_t warp_col = (warp & 3u) * 16u;  // 4 warp cols
  bool x_aligned = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
  bool w_aligned = (reinterpret_cast<uintptr_t>(w) & 15u) == 0u;

  using namespace nvcuda;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  for (uint32_t k0 = 0; k0 < K; k0 += BK) {
    // Cooperative operand loads: 256 threads load 64x32 elements each side.
    // Vectorized fast paths (float4 activations; uint4 bf16 or float4 f32
    // weights) with per-chunk scalar fallback for edge tiles and
    // misaligned rows. Packed conversions round identically to the
    // scalar act_to_half/weight_to_half helpers.
    const __half zero_h = __float2half_rn(0.0f);
    for (uint32_t c = tid; c < BM * (BK / 4u); c += 256u) {
      uint32_t r = c / (BK / 4u);
      uint32_t k = (c - r * (BK / 4u)) * 4u;
      uint32_t rk = k0 + k;
      uint32_t gr = row0 + r;
      if (x_aligned && gr < m->rows && rk + 4u <= K && (((gr * K + rk) & 3u) == 0u)) {
        float4 v = *reinterpret_cast<const float4*>(
            x + static_cast<size_t>(gr) * K * 4u + static_cast<size_t>(rk) * 4u);
        *reinterpret_cast<__half2*>(&xs[r][k]) =
            __float22half2_rn(make_float2(clampf(v.x), clampf(v.y)));
        *reinterpret_cast<__half2*>(&xs[r][k + 2u]) =
            __float22half2_rn(make_float2(clampf(v.z), clampf(v.w)));
      } else {
        const float* xrow = reinterpret_cast<const float*>(
            x + static_cast<size_t>(gr) * K * 4u);
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
          xs[r][k + j] = (gr < m->rows && rk + j < K) ? act_to_half(xrow[rk + j]) : zero_h;
        }
      }
    }
    if (m->w_dtype == DT_BF16) {
      for (uint32_t c = tid; c < BN * (BK / 8u); c += 256u) {
        uint32_t r = c / (BK / 8u);
        uint32_t k = (c - r * (BK / 8u)) * 8u;
        uint32_t rk = k0 + k;
        uint32_t gc = col0 + r;
        if (w_aligned && gc < m->out_features && rk + 8u <= K && (((gc * K + rk) & 7u) == 0u)) {
          uint4 u = *reinterpret_cast<const uint4*>(
              w + static_cast<size_t>(gc) * K * 2u + static_cast<size_t>(rk) * 2u);
          *reinterpret_cast<__half2*>(&ws[r][k]) = bf16x2_to_half2(u.x);
          *reinterpret_cast<__half2*>(&ws[r][k + 2u]) = bf16x2_to_half2(u.y);
          *reinterpret_cast<__half2*>(&ws[r][k + 4u]) = bf16x2_to_half2(u.z);
          *reinterpret_cast<__half2*>(&ws[r][k + 6u]) = bf16x2_to_half2(u.w);
        } else {
          #pragma unroll
          for (uint32_t j = 0; j < 8u; j++) {
            ws[r][k + j] = (gc < m->out_features && rk + j < K)
                               ? weight_to_half(w + static_cast<size_t>(gc) * K * esize +
                                                    static_cast<size_t>(rk + j) * esize,
                                                m->w_dtype)
                               : zero_h;
          }
        }
      }
    } else {
      for (uint32_t c = tid; c < BN * (BK / 4u); c += 256u) {
        uint32_t r = c / (BK / 4u);
        uint32_t k = (c - r * (BK / 4u)) * 4u;
        uint32_t rk = k0 + k;
        uint32_t gc = col0 + r;
        if (w_aligned && gc < m->out_features && rk + 4u <= K && (((gc * K + rk) & 3u) == 0u)) {
          float4 v = *reinterpret_cast<const float4*>(
              w + static_cast<size_t>(gc) * K * 4u + static_cast<size_t>(rk) * 4u);
          *reinterpret_cast<__half2*>(&ws[r][k]) =
              __float22half2_rn(make_float2(v.x, v.y));
          *reinterpret_cast<__half2*>(&ws[r][k + 2u]) =
              __float22half2_rn(make_float2(v.z, v.w));
        } else {
          const float* wrow = reinterpret_cast<const float*>(
              w + static_cast<size_t>(gc) * K * 4u);
          #pragma unroll
          for (uint32_t j = 0; j < 4u; j++) {
            ws[r][k + j] = (gc < m->out_features && rk + j < K)
                               ? __float2half_rn(wrow[rk + j])
                               : zero_h;
          }
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t kk = 0; kk < BK; kk += 16u) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0;
      wmma::load_matrix_sync(a0, &xs[warp_row][kk], BK);
      wmma::load_matrix_sync(a1, &xs[warp_row + 16u][kk], BK);
      wmma::load_matrix_sync(b0, &ws[warp_col][kk], BK);
      wmma::mma_sync(acc0, a0, b0, acc0);
      wmma::mma_sync(acc1, a1, b0, acc1);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(&os[warp_row][warp_col], acc0, BN, wmma::mem_row_major);
  wmma::store_matrix_sync(&os[warp_row + 16u][warp_col], acc1, BN, wmma::mem_row_major);
  __syncthreads();
  // Guarded cooperative store of the staged tile.
  for (uint32_t e = tid; e < BM * BN; e += 256u) {
    uint32_t r = e / BN;
    uint32_t c = e - r * BN;
    uint32_t gr = row0 + r;
    uint32_t gc = col0 + c;
    if (gr < m->rows && gc < m->out_features) {
      reinterpret_cast<float*>(out +
                               (static_cast<size_t>(gr) * m->out_features + gc) * 4u)[0] = os[r][c];
    }
  }
}

// ---------------------------------------------------------------------------
// rope: in-place rotation of packed [tokens, heads * head_dim] f32
//   proportional != 0: inv_freq exponent denominator is head_dim, else
//   rotary_dim. interleaved != 0: (2j, 2j+1) pairs, else split-half (j, j+half).
// ---------------------------------------------------------------------------

extern "C" __global__ void rope(unsigned char* qk,
                                const unsigned int* pos,
                                const unsigned char* meta_ptr) {
  const RopeMeta* m = reinterpret_cast<const RopeMeta*>(meta_ptr);
  uint32_t n_half = m->rotary_dim / 2u;
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->tokens) * m->heads * n_half;
  if (tid >= total) {
    return;
  }
  uint32_t j = static_cast<uint32_t>(tid % n_half);
  uint32_t h = static_cast<uint32_t>((tid / n_half) % m->heads);
  uint32_t t = static_cast<uint32_t>(tid / (static_cast<size_t>(n_half) * m->heads));
  float p = static_cast<float>(pos[t]);
  float denom = (m->proportional != 0u) ? static_cast<float>(m->head_dim)
                                        : static_cast<float>(m->rotary_dim);
  float inv_freq = 1.0f / powf(m->theta, (2.0f * static_cast<float>(j)) / denom);
  float angle = p * inv_freq;
  float s = sinf(angle);
  float c = cosf(angle);
  size_t base = (static_cast<size_t>(t) * m->heads + h) * m->head_dim;
  size_t i0, i1;
  if (m->interleaved != 0u) {
    i0 = base + 2u * j;
    i1 = base + 2u * j + 1u;
  } else {
    // rotate_half over the full head: proportional rope pairs j with
    // j + head_dim/2; standard partial rope pairs within the rotated prefix.
    uint32_t partner = (m->proportional != 0u) ? (m->head_dim / 2u) : n_half;
    i0 = base + j;
    i1 = base + j + partner;
  }
  float* qp = reinterpret_cast<float*>(qk);
  float a = qp[i0];
  float b = qp[i1];
  qp[i0] = a * c - b * s;
  qp[i1] = a * s + b * c;
}

// ---------------------------------------------------------------------------
// kv_scatter: write K (and V unless unified) into the contiguous page arena
//   k [tokens, kv_width] f32; page layout per token: [kv_heads, head_dim] per array.
//   The page table immediately follows the KvScatterMeta struct.
// ---------------------------------------------------------------------------

extern "C" __global__ void kv_scatter(const unsigned char* k,
                                      const unsigned char* v,
                                      const unsigned int* seq_idx,
                                      const unsigned int* pos,
                                      unsigned char* kv,
                                      const unsigned char* meta_ptr) {
  const KvScatterMeta* m = reinterpret_cast<const KvScatterMeta*>(meta_ptr);
  // Page table immediately follows the struct: table[seq * page_stride + page_idx].
  const unsigned int* table = reinterpret_cast<const unsigned int*>(m + 1);
  uint32_t esize = elem_size(m->kv_dtype);
  uint32_t head_elems = m->kv_heads * m->head_dim;
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->tokens) * head_elems;
  if (tid >= total) {
    return;
  }
  uint32_t t = static_cast<uint32_t>(tid / head_elems);
  uint32_t within = static_cast<uint32_t>(tid - static_cast<size_t>(t) * head_elems);
  uint32_t kh = within / m->head_dim;
  uint32_t d = within - kh * m->head_dim;

  uint32_t seq = seq_idx[t];
  uint32_t p = pos[t];
  uint32_t page_idx = p / m->block_tokens;
  uint32_t page_off = p - page_idx * m->block_tokens;
  uint32_t page_id = table[seq * m->page_stride + page_idx];
  size_t tok_base = static_cast<size_t>(page_id) * m->page_size +
                    static_cast<size_t>(page_off) * m->bytes_per_token +
                    static_cast<size_t>(m->slot_off);
  size_t k_off = tok_base + static_cast<size_t>(kh) * m->head_dim * esize +
                 static_cast<size_t>(d) * esize;
  float kv_val =
      reinterpret_cast<const float*>(k + static_cast<size_t>(t) * m->kv_width * 4u)[within];
  store_elem(kv + k_off, kv_val, m->kv_dtype);
  if (m->unified == 0u) {
    size_t v_off = tok_base +
                   static_cast<size_t>(m->kv_heads + kh) * m->head_dim * esize +
                   static_cast<size_t>(d) * esize;
    float v_val =
        reinterpret_cast<const float*>(v + static_cast<size_t>(t) * m->kv_width * 4u)[within];
    store_elem(kv + v_off, v_val, m->kv_dtype);
  }
}

// ---------------------------------------------------------------------------
#include "paired.cuh"

// sdpa_paged: batched online-softmax paged FlashAttention over one block
//   per (token, query head, split): blockIdx.x = token, blockIdx.y = qh,
//   blockIdx.z = split-K index, 128 threads. Splits>1 write unnormalized
//   partials ([token][qh][split][hd] f32 + [token][qh][split] float2 max/sum)
//   merged by sdpa_reduce; splits==1 writes the normalized output directly.
//   Supports GQA, sliding window, and unified V = K. Softmax exponentials
//   use __expf (MUFU-based, ~2 ulp): far inside the parity gates, and the
//   dominant cost of the online-softmax rescoring loop at long context.
// ---------------------------------------------------------------------------

extern "C" __global__ void sdpa_paged(const unsigned char* q,
                                      const unsigned int* seq_idx,
                                      const unsigned int* pos,
                                      unsigned char* kv,
                                      unsigned char* out,
                                      float* partials,
                                      float2* maxsums,
                                      const unsigned char* meta_ptr) {
  __shared__ float qsh[1024];
  __shared__ float wsh[128];
  __shared__ float red[128];
  __shared__ size_t tokb[128];  // per-position KV token bases, filled in QK phase
  const SdpaMeta* m = reinterpret_cast<const SdpaMeta*>(meta_ptr);
  const unsigned int* table = reinterpret_cast<const unsigned int*>(meta_ptr + m->table_off);
  uint32_t token = blockIdx.x;
  uint32_t qh = blockIdx.y;
  uint32_t tid = threadIdx.x;
  if (token >= m->num_tokens || qh >= m->num_q_heads) {
    return;
  }
  uint32_t hd = m->head_dim;
  uint32_t esize = elem_size(m->kv_dtype);
  uint32_t group = m->num_q_heads / m->num_kv_heads;
  uint32_t kh = qh / group;
  uint32_t p = pos[token];
  uint32_t first = (m->window > 0u) ? (p + 1u > m->window ? p + 1u - m->window : 0u) : 0u;
  uint32_t seq = seq_idx[token];

  // Vectorized KV loads need 16B-aligned K/V rows. Every loop-invariant part is
  // checkable once: kv base, page multiples (page_size, bytes_per_token,
  // slot_off), and head offsets (hd-multiples of the element size).
  const bool kv_align16 = ((reinterpret_cast<size_t>(kv) & 15u) == 0u) &&
                          (m->bytes_per_token % 16u == 0u) && (m->slot_off % 16u == 0u) &&
                          (m->page_size % 16u == 0u);
  const bool qvec_bf16 = kv_align16 && m->kv_dtype == DT_BF16 && hd % 8u == 0u;
  const bool qvec_f32 = kv_align16 && m->kv_dtype == DT_F32 && hd % 4u == 0u;
  const size_t out_off = (static_cast<size_t>(token) * m->num_q_heads + qh) * hd * 4u;
  const bool vvec = (qvec_bf16 || qvec_f32) &&
                    (((reinterpret_cast<size_t>(out) + out_off) & 15u) == 0u);

  // Keep the generic grid for all layouts. Both heads in a pair use
  // the same sequence, split and KV head, so the odd block can return.
  if (qvec_bf16 && vvec && (hd == 256u || hd == 512u) && group % 2u == 0u &&
      m->num_q_heads % m->num_kv_heads == 0u) {
    if (qh % 2u != 0u) return;
    auto query = reinterpret_cast<const float*>(q);
    auto dest = reinterpret_cast<float*>(out);
    if (hd == 256u) {
      paired_sdpa<256>(query, seq, p, kv, dest, partials, maxsums, m);
    } else {
      paired_sdpa<512>(query, seq, p, kv, dest, partials, maxsums, m);
    }
    return;
  }

  for (uint32_t d = tid; d < hd; d += 128u) {
    qsh[d] = reinterpret_cast<const float*>(q + static_cast<size_t>(token) * m->num_q_heads * hd *
                                                 4u +
                                             static_cast<size_t>(qh) * hd * 4u)[d];
  }
  __syncthreads();

  float acc[8];
  for (uint32_t j = 0; j < 8u; j++) {
    acc[j] = 0.0f;
  }
  float4 vacc[4];
  for (uint32_t j = 0; j < 4u; j++) {
    vacc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  float running_max = -1e38f;
  float running_sum = 0.0f;

  uint32_t kv_len = p - first + 1u;
  // This split's slice of the KV range (empty when splits > kv_len chunks).
  uint32_t splits = m->splits;
  uint32_t per = (kv_len + splits - 1u) / splits;
  uint32_t begin = blockIdx.z * per;
  uint32_t end = begin + per < kv_len ? begin + per : kv_len;
  if (begin > end) {
    begin = end;
  }
  for (uint32_t chunk0 = begin; chunk0 < end; chunk0 += 128u) {
    uint32_t local = chunk0 + tid;
    float score = -1e38f;
    uint32_t kvpos = first + local;
    bool valid = local < end;
    if (valid) {
      uint32_t page_idx = kvpos / m->block_tokens;
      uint32_t page_off = kvpos - page_idx * m->block_tokens;
      uint32_t page_id = table[seq * m->page_stride + page_idx];
      size_t tok_base = static_cast<size_t>(page_id) * m->page_size +
                        static_cast<size_t>(page_off) * m->bytes_per_token +
                        static_cast<size_t>(m->slot_off);
      tokb[tid] = tok_base;
      const unsigned char* krow = kv + tok_base + static_cast<size_t>(kh) * hd * esize;
      float dot = 0.0f;
      if (qvec_bf16) {
        const uint4* k4 = reinterpret_cast<const uint4*>(krow);
        const uint32_t n8 = hd / 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t b = 0; b < n8; b++) {
          const uint4 packed = k4[b];
          const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
          const float* qs = qsh + b * 8u;
#pragma unroll
          for (uint32_t k = 0; k < 4u; ++k) {
            const float2 f =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[k]));
            if (k == 0u) {
              d0 += qs[0] * f.x + qs[1] * f.y;
            } else if (k == 1u) {
              d1 += qs[2] * f.x + qs[3] * f.y;
            } else if (k == 2u) {
              d2 += qs[4] * f.x + qs[5] * f.y;
            } else {
              d3 += qs[6] * f.x + qs[7] * f.y;
            }
          }
        }
        dot = (d0 + d1) + (d2 + d3);
      } else if (qvec_f32) {
        const float4* k4 = reinterpret_cast<const float4*>(krow);
        const uint32_t n4 = hd / 4u;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint32_t b = 0; b < n4; b++) {
          const float4 v = k4[b];
          const float* qs = qsh + b * 4u;
          const float part = qs[0] * v.x + qs[1] * v.y + qs[2] * v.z + qs[3] * v.w;
          if ((b & 1u) == 0u) {
            d0 += part;
          } else {
            d1 += part;
          }
        }
        dot = d0 + d1;
      } else {
        for (uint32_t d = 0; d < hd; d++) {
          dot += qsh[d] * load_elem(krow + static_cast<size_t>(d) * esize, m->kv_dtype);
        }
      }
      score = dot * m->scale;
    }
    // Keep the max separate: the sum can start writing red before all
    // threads read the max. Its barriers precede reuse of wsh for weights.
    float chunk_max = block_max(score, wsh, tid, 128u);
    float new_max = fmaxf(running_max, chunk_max);
    float rescale = __expf(running_max - new_max);
    float w = valid ? __expf(score - new_max) : 0.0f;
    float chunk_sum = block_sum(w, red, tid, 128u);
    running_sum = running_sum * rescale + chunk_sum;
    running_max = new_max;
    wsh[tid] = w;
    __syncthreads();

    // Rescale accumulated outputs and add this chunk's contribution.
    if (vvec) {
      if (qvec_bf16) {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c8 = tid + j * 128u;
          if (c8 * 8u < hd) {
            vacc[2u * j] = f4_mul(vacc[2u * j], rescale);
            vacc[2u * j + 1u] = f4_mul(vacc[2u * j + 1u], rescale);
            for (uint32_t i = 0; i < 128u; i++) {
              const float wi = wsh[i];
              if (wi != 0.0f) {
                const size_t tok_base = tokb[i];
                const uint32_t v_head = (m->unified != 0u) ? kh : (m->num_kv_heads + kh);
                const unsigned char* vrow =
                    kv + tok_base + static_cast<size_t>(v_head) * hd * esize;
                const uint4 packed =
                    reinterpret_cast<const uint4*>(vrow)[c8];
                const uint32_t comps[4] = {packed.x, packed.y, packed.z, packed.w};
                const float2 f0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[0]));
                const float2 f1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[1]));
                const float2 f2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[2]));
                const float2 f3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&comps[3]));
                vacc[2u * j] =
                    f4_add(vacc[2u * j], f4_mul(make_float4(f0.x, f0.y, f1.x, f1.y), wi));
                vacc[2u * j + 1u] =
                    f4_add(vacc[2u * j + 1u], f4_mul(make_float4(f2.x, f2.y, f3.x, f3.y), wi));
              }
            }
          }
        }
      } else {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c4 = tid + j * 128u;
          if (c4 * 4u < hd) {
            vacc[j] = f4_mul(vacc[j], rescale);
            for (uint32_t i = 0; i < 128u; i++) {
              const float wi = wsh[i];
              if (wi != 0.0f) {
                const size_t tok_base = tokb[i];
                const uint32_t v_head = (m->unified != 0u) ? kh : (m->num_kv_heads + kh);
                const unsigned char* vrow =
                    kv + tok_base + static_cast<size_t>(v_head) * hd * esize;
                vacc[j] = f4_add(
                    vacc[j],
                    f4_mul(reinterpret_cast<const float4*>(vrow)[c4], wi));
              }
            }
          }
        }
      }
    } else {
      for (uint32_t j = 0; j < 8u; j++) {
        uint32_t d = tid + j * 128u;
        if (d < hd) {
          float contrib = 0.0f;
          for (uint32_t i = 0; i < 128u; i++) {
            float wi = wsh[i];
            if (wi != 0.0f) {
              size_t tok_base = tokb[i];
              uint32_t v_head = (m->unified != 0u) ? kh : (m->num_kv_heads + kh);
              const unsigned char* vrow = kv + tok_base + static_cast<size_t>(v_head) * hd * esize;
              contrib += wi * load_elem(vrow + static_cast<size_t>(d) * esize, m->kv_dtype);
            }
          }
          acc[j] = acc[j] * rescale + contrib;
        }
      }
    }
    __syncthreads();
  }

  if (vvec) {
    if (splits <= 1u) {
      const float inv = 1.0f / running_sum;
      float4* op4 = reinterpret_cast<float4*>(
          out + static_cast<size_t>(token) * m->num_q_heads * hd * 4u +
          static_cast<size_t>(qh) * hd * 4u);
      if (qvec_bf16) {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c8 = tid + j * 128u;
          if (c8 * 8u < hd) {
            op4[2u * c8] = f4_mul(vacc[2u * j], inv);
            op4[2u * c8 + 1u] = f4_mul(vacc[2u * j + 1u], inv);
          }
        }
      } else {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c4 = tid + j * 128u;
          if (c4 * 4u < hd) {
            op4[c4] = f4_mul(vacc[j], inv);
          }
        }
      }
    } else {
      const size_t pidx =
          (static_cast<size_t>(token) * m->num_q_heads + qh) * splits + blockIdx.z;
      float4* pp4 = reinterpret_cast<float4*>(partials + pidx * hd);
      if (qvec_bf16) {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c8 = tid + j * 128u;
          if (c8 * 8u < hd) {
            pp4[2u * c8] = vacc[2u * j];
            pp4[2u * c8 + 1u] = vacc[2u * j + 1u];
          }
        }
      } else {
        for (uint32_t j = 0; j < 2u; j++) {
          const uint32_t c4 = tid + j * 128u;
          if (c4 * 4u < hd) {
            pp4[c4] = vacc[j];
          }
        }
      }
      if (tid == 0u) {
        maxsums[pidx] = make_float2(running_max, running_sum);
      }
    }
    return;
  }

  if (splits <= 1u) {
    float inv_sum = 1.0f / running_sum;
    float* op = reinterpret_cast<float*>(out + static_cast<size_t>(token) * m->num_q_heads * hd * 4u +
                                         static_cast<size_t>(qh) * hd * 4u);
    for (uint32_t j = 0; j < 8u; j++) {
      uint32_t d = tid + j * 128u;
      if (d < hd) {
        op[d] = acc[j] * inv_sum;
      }
    }
    return;
  }
  size_t pidx =
      (static_cast<size_t>(token) * m->num_q_heads + qh) * splits + blockIdx.z;
  float* pp = partials + pidx * hd;
  for (uint32_t j = 0; j < 8u; j++) {
    uint32_t d = tid + j * 128u;
    if (d < hd) {
      pp[d] = acc[j];
    }
  }
  if (tid == 0u) {
    maxsums[pidx] = make_float2(running_max, running_sum);
  }
}

// ---------------------------------------------------------------------------
// sdpa_reduce: merge sdpa_paged split-K partials with exact rescaling.
//   one 128-thread block per (token, qhead). Thread 0 folds the (max, sum)
//   pairs into per-split weights in shared memory; all threads then combine.
// ---------------------------------------------------------------------------

extern "C" __global__ void sdpa_reduce(const float2* maxsums,
                                       const float* partials,
                                       unsigned char* out,
                                       const unsigned char* meta_ptr) {
  __shared__ float wgt[16];
  __shared__ float inv_denom;
  const SdpaMeta* m = reinterpret_cast<const SdpaMeta*>(meta_ptr);
  uint32_t token = blockIdx.x;
  uint32_t qh = blockIdx.y;
  uint32_t tid = threadIdx.x;
  if (token >= m->num_tokens || qh >= m->num_q_heads) {
    return;
  }
  const uint32_t splits = m->splits;
  const uint32_t hd = m->head_dim;
  const size_t base = (static_cast<size_t>(token) * m->num_q_heads + qh) * splits;
  if (tid == 0u) {
    float gmax = -1e38f;
    for (uint32_t s = 0; s < splits; s++) {
      gmax = fmaxf(gmax, maxsums[base + s].x);
    }
    float denom = 0.0f;
    for (uint32_t s = 0; s < splits; s++) {
      // Partials are unnormalized sums already scaled by exp(score - max_s),
      // so the merge weight is only the max shift; the local sums belong
      // solely in the denominator. (Weighting by exp(shift) * local_sum
      // would square each split's contribution.)
      float w = __expf(maxsums[base + s].x - gmax);
      wgt[s] = w;
      denom += w * maxsums[base + s].y;
    }
    inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;
  }
  __syncthreads();
  float* op = reinterpret_cast<float*>(out + static_cast<size_t>(token) * m->num_q_heads * hd * 4u +
                                       static_cast<size_t>(qh) * hd * 4u);
  for (uint32_t j = 0; j < 8u; j++) {
    uint32_t d = tid + j * 128u;
    if (d < hd) {
      float v = 0.0f;
      for (uint32_t s = 0; s < splits; s++) {
        v += partials[(base + s) * hd + d] * wgt[s];
      }
      op[d] = v * inv_denom;
    }
  }
}

// ---------------------------------------------------------------------------
// silu_mul:
//   split == 0: out[r, j] = silu(gate[r, j]) * gate[r, n_half + j] (cols = 2*n_half)
//   split != 0: out[i] = silu(gate[i]) * up[i]                     (cols = n_half)
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void silu_mul_impl(
    const unsigned char* gate, const unsigned char* up, unsigned char* out, const ActMeta* m) {
  uint32_t n_half = (m->split != 0u) ? m->cols : (m->cols / 2u);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->rows) * n_half;
  if (tid >= total) {
    return;
  }
  float g;
  float u;
  if (m->split != 0u) {
    g = reinterpret_cast<const float*>(gate)[tid];
    u = reinterpret_cast<const float*>(up)[tid];
  } else {
    uint32_t r = static_cast<uint32_t>(tid / n_half);
    uint32_t j = static_cast<uint32_t>(tid - static_cast<size_t>(r) * n_half);
    const float* row = reinterpret_cast<const float*>(gate + static_cast<size_t>(r) * m->cols * 4u);
    g = row[j];
    u = row[n_half + j];
  }
  float silu = g / (1.0f + expf(-g));
  reinterpret_cast<float*>(out)[tid] = silu * u;
}

extern "C" __global__ void silu_mul(const unsigned char* gate,
                                    const unsigned char* up,
                                    unsigned char* out,
                                    const unsigned char* meta_ptr) {
  silu_mul_impl(gate, up, out, reinterpret_cast<const ActMeta*>(meta_ptr));
}

extern "C" __global__ void glimmer_silu_mul(
    const unsigned char* gate, const unsigned char* up, unsigned char* out, uint32_t n) {
  const ActMeta meta{1, n, 1};
  silu_mul_impl(gate, up, out, &meta);
}

// ---------------------------------------------------------------------------
// geglu:
//   split == 0: out[r, j] = gelu_pytorch_tanh(gate[r, j]) * gate[r, n_half + j]
//   split != 0: out[i] = gelu_pytorch_tanh(gate[i]) * up[i]
//   The tanh argument is clamped to [-20, 20] before tanhf (CRITICAL: unclamped
//   large arguments overflow tanh's exp(2x) -> inf/inf = NaN; tanh(+-20) == +-1
//   exactly in f32, matching the Metal NaN fix).
// ---------------------------------------------------------------------------

template<bool Stage>
__device__ __forceinline__ void geglu_impl(const unsigned char* gate,
                                 const unsigned char* up,
                                 unsigned char* out,
                                 const unsigned char* meta_ptr) {
  const ActMeta* m = reinterpret_cast<const ActMeta*>(meta_ptr);
  uint32_t n_half = (m->split != 0u) ? m->cols : (m->cols / 2u);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->rows) * n_half;
  if (tid >= total) {
    return;
  }
  float x;
  float u;
  if (m->split != 0u) {
    x = reinterpret_cast<const float*>(gate)[tid];
    u = reinterpret_cast<const float*>(up)[tid];
  } else {
    uint32_t r = static_cast<uint32_t>(tid / n_half);
    uint32_t j = static_cast<uint32_t>(tid - static_cast<size_t>(r) * n_half);
    const float* row = reinterpret_cast<const float*>(gate + static_cast<size_t>(r) * m->cols * 4u);
    x = row[j];
    u = row[n_half + j];
  }
  const float SQRT_2_OVER_PI = 0.7978846f;
  float inner = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
  float gelu = 0.5f * x * (1.0f + tanhf(fminf(fmaxf(inner, -20.0f), 20.0f)));
  if constexpr (Stage) reinterpret_cast<__nv_bfloat16*>(out)[tid] = __float2bfloat16_rn(gelu * u);
  else reinterpret_cast<float*>(out)[tid] = gelu * u;
}

extern "C" __global__ void geglu(const unsigned char* gate, const unsigned char* up,
                                 unsigned char* out, const unsigned char* meta_ptr) {
  geglu_impl<false>(gate, up, out, meta_ptr);
}

extern "C" __global__ void geglu_stage(const unsigned char* gate, const unsigned char* up,
                                       unsigned char* out, const unsigned char* meta_ptr) {
  geglu_impl<true>(gate, up, out, meta_ptr);
}

// ---------------------------------------------------------------------------
// top_k_route: softmax over experts, select top-k (ties -> lower index), renormalize
//   one block per token row; thread 0 performs the serial selection (Metal
//   computes the softmax redundantly on all threads; only thread 0's results
//   are used, so computing them on thread 0 alone is value-identical).
// ---------------------------------------------------------------------------

extern "C" __global__ void top_k_route(const unsigned char* logits,
                                       unsigned int* expert_ids,
                                       float* expert_weights,
                                       unsigned int* token_counts,
                                       const unsigned char* meta_ptr) {
  const TopKRouteMeta* m = reinterpret_cast<const TopKRouteMeta*>(meta_ptr);
  uint32_t tg_row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  if (tg_row >= m->num_tokens) {
    return;
  }
  if (tid != 0u) {
    return;
  }
  uint32_t E = m->num_experts;
  const float* row = reinterpret_cast<const float*>(logits + static_cast<size_t>(tg_row) * E * 4u);

  // Softmax over experts (f32), matching CpuRefBackend exactly.
  float max_v = -1e38f;
  for (uint32_t e = 0; e < E; e++) {
    max_v = fmaxf(max_v, row[e]);
  }
  float sum = 0.0f;
  for (uint32_t e = 0; e < E; e++) {
    sum += expf(row[e] - max_v);
  }
  float top_sum = 0.0f;
  uint32_t selected[256];
  float selected_p[256];
  uint32_t k = (m->top_k < E) ? m->top_k : E;
  for (uint32_t e = 0; e < E; e++) {
    selected_p[e] = expf(row[e] - max_v) / sum;
  }
  for (uint32_t slot = 0u; slot < k; slot++) {
    float best_p = -1.0f;
    uint32_t best_e = 0u;
    for (uint32_t e = 0; e < E; e++) {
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
  for (uint32_t slot = 0u; slot < k; slot++) {
    uint32_t e = selected[slot];
    float prob = expf(row[e] - max_v) / sum;
    size_t out_idx = static_cast<size_t>(tg_row) * m->top_k + slot;
    expert_ids[out_idx] = e;
    expert_weights[out_idx] = prob / top_sum;
    atomicAdd(&token_counts[e], 1u);
  }
}

// ---------------------------------------------------------------------------
// clear_u32: zero a u32 range in the arena (counts buffer pre-pass)
// ---------------------------------------------------------------------------

extern "C" __global__ void clear_u32(unsigned int* dst, const unsigned char* meta_ptr) {
  const ClearMeta* m = reinterpret_cast<const ClearMeta*>(meta_ptr);
  size_t tid = global_tid();
  if (tid < m->n) {
    dst[tid] = 0u;
  }
}

// ---------------------------------------------------------------------------
// cast_f32_bf16: elementwise f32 -> bf16 (round-to-nearest-even), used to
// stage f32 activations for the cuBLAS bf16 GEMM path (mixed bf16 x f32
// GemmEx is unsupported on sm_89).
// ---------------------------------------------------------------------------

extern "C" __global__ void cast_f32_bf16(const float* x, unsigned char* out,
                                         const unsigned char* meta_ptr) {
  const CastMeta* m = reinterpret_cast<const CastMeta*>(meta_ptr);
  size_t tid = global_tid();
  if (tid < m->n) {
    reinterpret_cast<__nv_bfloat16*>(out)[tid] = __float2bfloat16_rn(x[tid]);
  }
}

// ---------------------------------------------------------------------------
// FP8 (e4m3) quantization for the cuBLASLt scaled-matmul path. One block
// (256 threads) per row/channel: amax over the row, scale = amax / 448
// (e4m3 finite max; zero rows use scale 1 with all-zero codes), then cast
// x / scale with round-to-nearest-even. The companion GEMM multiplies the
// codes back by the per-row/per-channel scales (OUTER_VEC_32F modes).
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ float block_amax_reduce(float v) {
  __shared__ float red[256];
  red[threadIdx.x] = v;
  __syncthreads();
  for (uint32_t s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  return red[0];
}

__device__ __forceinline__ unsigned char quantize_e4m3(float v, float inv_scale) {
  __nv_fp8_e4m3 code = __nv_fp8_e4m3(v * inv_scale);
  return code.__x;
}

}  // namespace

extern "C" __global__ void quantize_act_fp8(const float* x, unsigned char* out,
                                            float* scales,
                                            const unsigned char* meta_ptr) {
  const QuantMeta* m = reinterpret_cast<const QuantMeta*>(meta_ptr);
  const uint32_t row = blockIdx.x;
  if (row >= m->rows) return;
  const float* xr = x + static_cast<size_t>(row) * m->k;
  float amax = 0.0f;
  for (uint32_t k = threadIdx.x; k < m->k; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(xr[k]));
  }
  amax = block_amax_reduce(amax);
  __shared__ float scale_s;
  if (threadIdx.x == 0) {
    const float scale = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    scale_s = scale;
    scales[row] = scale;
  }
  __syncthreads();
  const float inv = 1.0f / scale_s;
  unsigned char* orow = out + static_cast<size_t>(row) * m->k;
  for (uint32_t k = threadIdx.x; k < m->k; k += blockDim.x) {
    orow[k] = quantize_e4m3(xr[k], inv);
  }
}

extern "C" __global__ void quantize_w_fp8(const unsigned char* w, unsigned char* out,
                                          float* scales,
                                          const unsigned char* meta_ptr) {
  const QuantMeta* m = reinterpret_cast<const QuantMeta*>(meta_ptr);
  const uint32_t ch = blockIdx.x;
  if (ch >= m->rows) return;
  const unsigned char* wr = w + static_cast<size_t>(ch) * m->k * 2u;
  float amax = 0.0f;
  for (uint32_t k = threadIdx.x; k < m->k; k += blockDim.x) {
    const float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(wr)[k]);
    amax = fmaxf(amax, fabsf(v));
  }
  amax = block_amax_reduce(amax);
  __shared__ float scale_s;
  if (threadIdx.x == 0) {
    const float scale = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    scale_s = scale;
    scales[ch] = scale;
  }
  __syncthreads();
  const float inv = 1.0f / scale_s;
  unsigned char* orow = out + static_cast<size_t>(ch) * m->k;
  for (uint32_t k = threadIdx.x; k < m->k; k += blockDim.x) {
    const float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(wr)[k]);
    orow[k] = quantize_e4m3(v, inv);
  }
}

// ---------------------------------------------------------------------------
// fp8_post_scale: out[r][c] *= w_scales[c] * act_scales[r]. Epilogue for
// the scalar-scaled cuBLASLt FP8 matmul, which proved ~8x faster than
// OUTER_VEC_32F scale modes on sm_89 (and the vec modes return
// INVALID_VALUE for these layouts in the standalone bench).
// ---------------------------------------------------------------------------

extern "C" __global__ void fp8_post_scale(float* out, const float* w_scales,
                                          const float* act_scales,
                                          const unsigned char* meta_ptr) {
  const PostScaleMeta* m = reinterpret_cast<const PostScaleMeta*>(meta_ptr);
  const size_t total = static_cast<size_t>(m->rows) * m->n;
  const size_t tid = global_tid();
  if (tid >= total) return;
  const uint32_t col = static_cast<uint32_t>(tid % m->n);
  const uint32_t row = static_cast<uint32_t>(tid / m->n);
  out[tid] *= w_scales[col] * act_scales[row];
}

// ---------------------------------------------------------------------------
// One thread per (token, column): expand to route rows or reduce projected routes.
// ---------------------------------------------------------------------------

extern "C" __global__ void moe_grouped_gemm(const unsigned char* x,
                                            const unsigned char* experts,
                                            const unsigned int* expert_ids,
                                            const float* expert_weights,
                                            unsigned char* out,
                                            const unsigned char* meta_ptr) {
  const MoeGemmMeta* m = reinterpret_cast<const MoeGemmMeta*>(meta_ptr);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->num_tokens) * m->out_features;
  if (tid >= total) {
    return;
  }
  uint32_t row = static_cast<uint32_t>(tid / m->out_features);
  uint32_t col = static_cast<uint32_t>(tid - static_cast<size_t>(row) * m->out_features);
  uint32_t K = m->in_features;
  uint32_t esize = elem_size(m->w_dtype);
  float acc = 0.0f;
  for (uint32_t slot = 0u; slot < m->top_k; slot++) {
    size_t ridx = static_cast<size_t>(row) * m->top_k + slot;
    uint32_t eid = expert_ids[ridx];
    size_t input_row = m->expand ? row : ridx;
    const float* xr = reinterpret_cast<const float*>(x + input_row * K * 4u);
    const unsigned char* er = experts + static_cast<size_t>(eid) * m->out_features * K * esize +
                              static_cast<size_t>(col) * K * esize;
    float dot = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
      dot += xr[k] * load_elem(er + static_cast<size_t>(k) * esize, m->w_dtype);
    }
    if (m->expand) {
      reinterpret_cast<float*>(out)[ridx * m->out_features + col] = dot;
    } else {
      acc += expert_weights[ridx] * dot;
    }
  }
  if (!m->expand) {
    reinterpret_cast<float*>(out + static_cast<size_t>(row) * m->out_features * 4u)[col] = acc;
  }
}

// ---------------------------------------------------------------------------
// gdn_step: recurrent gated-delta style state update, sequential per sequence
//   state[j] = 0.9 * state[j] + x[t, j];  out[t, j] = state[j]
//   one thread per (sequence, channel j)
// ---------------------------------------------------------------------------

extern "C" __global__ void gdn_step(const unsigned char* qkv,
                                    unsigned char* out,
                                    unsigned char* state_buf,
                                    const unsigned char* meta_ptr) {
  const GdnMeta* m = reinterpret_cast<const GdnMeta*>(meta_ptr);
  const unsigned int* pages = reinterpret_cast<const unsigned int*>(meta_ptr + m->pages_off);
  const unsigned int* offs = reinterpret_cast<const unsigned int*>(meta_ptr + m->offs_off);
  const unsigned int* tokidx = reinterpret_cast<const unsigned int*>(meta_ptr + m->tokidx_off);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->num_seqs) * m->width;
  if (tid >= total) {
    return;
  }
  uint32_t seq = static_cast<uint32_t>(tid / m->width);
  uint32_t j = static_cast<uint32_t>(tid - static_cast<size_t>(seq) * m->width);
  uint32_t page_id = pages[seq];
  float* state = reinterpret_cast<float*>(state_buf +
                                          static_cast<size_t>(page_id) * m->page_size +
                                          m->state_base);
  for (uint32_t i = offs[seq]; i < offs[seq + 1]; i++) {
    uint32_t t = tokidx[i];
    float x_val = reinterpret_cast<const float*>(qkv + static_cast<size_t>(t) * m->width * 4u)[j];
    state[j] = 0.9f * state[j] + x_val;
    reinterpret_cast<float*>(out + static_cast<size_t>(t) * m->width * 4u)[j] = state[j];
  }
}

// ---------------------------------------------------------------------------
// short_conv_step: causal depthwise convolution over a rotating per-sequence window
//   one thread per (sequence, channel)
// ---------------------------------------------------------------------------

extern "C" __global__ void short_conv_step(const unsigned char* x,
                                           const unsigned char* w,
                                           unsigned char* out,
                                           unsigned char* state_buf,
                                           const unsigned char* meta_ptr) {
  const ShortConvMeta* m = reinterpret_cast<const ShortConvMeta*>(meta_ptr);
  const unsigned int* pages = reinterpret_cast<const unsigned int*>(meta_ptr + m->pages_off);
  const unsigned int* offs = reinterpret_cast<const unsigned int*>(meta_ptr + m->offs_off);
  const unsigned int* tokidx = reinterpret_cast<const unsigned int*>(meta_ptr + m->tokidx_off);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->num_seqs) * m->channels;
  if (tid >= total) {
    return;
  }
  uint32_t seq = static_cast<uint32_t>(tid / m->channels);
  uint32_t c = static_cast<uint32_t>(tid - static_cast<size_t>(seq) * m->channels);
  uint32_t page_id = pages[seq];
  float* hist = reinterpret_cast<float*>(state_buf +
                                         static_cast<size_t>(page_id) * m->page_size +
                                         m->state_base);
  uint32_t esize = elem_size(m->w_dtype);
  const unsigned char* wr = w + static_cast<size_t>(c) * m->k_len * esize;

  for (uint32_t i = offs[seq]; i < offs[seq + 1]; i++) {
    uint32_t t = tokidx[i];
    // Rotate the history window left by one, then push the new input.
    for (uint32_t k = 0; k + 1u < m->k_len; k++) {
      hist[k] = hist[k + 1u];
    }
    hist[m->k_len - 1u] =
        reinterpret_cast<const float*>(x + static_cast<size_t>(t) * m->channels * 4u)[c];
    float acc = 0.0f;
    for (uint32_t k = 0; k < m->k_len; k++) {
      acc += hist[k] * load_elem(wr + static_cast<size_t>(k) * esize, m->w_dtype);
    }
    reinterpret_cast<float*>(out + static_cast<size_t>(t) * m->channels * 4u)[c] = acc;
  }
}

// ---------------------------------------------------------------------------
// rel_pos_bias: scores[i, :] += bias_table[pos[i] % blen]
// ---------------------------------------------------------------------------

extern "C" __global__ void rel_pos_bias(unsigned char* scores,
                                       const unsigned char* bias_table,
                                       const unsigned int* pos,
                                       const unsigned char* meta_ptr) {
  const RelPosBiasMeta* m = reinterpret_cast<const RelPosBiasMeta*>(meta_ptr);
  size_t tid = global_tid();
  size_t total = static_cast<size_t>(m->rows) * m->stride;
  if (tid >= total) {
    return;
  }
  uint32_t row = static_cast<uint32_t>(tid / m->stride);
  uint32_t col = static_cast<uint32_t>(tid - static_cast<size_t>(row) * m->stride);
  uint32_t bias_idx = pos[row] % m->blen;
  float bias = reinterpret_cast<const float*>(bias_table)[bias_idx];
  float* sp = reinterpret_cast<float*>(scores + static_cast<size_t>(row) * m->stride * 4u);
  sp[col] += bias;
}

// ---------------------------------------------------------------------------
// sample_greedy: softcapped argmax per row (ties -> lowest token id)
//   one 256-thread block per (row, split): blockIdx.x = row, blockIdx.y =
//   vocab split. Splits>1 write (value-bits, idx) partials merged by
//   argmax_reduce; splits==1 writes the token directly. A single block per
//   row needed ~300us of latency-bound scanning at vocab 262144; splitting
//   across blocks plus float4 loads brings it to microseconds.
// ---------------------------------------------------------------------------

extern "C" __global__ void sample_greedy(const unsigned char* logits,
                                         unsigned int* out,
                                         uint2* partials,
                                         const unsigned char* meta_ptr) {
  __shared__ float val_red[256];
  __shared__ unsigned int idx_red[256];
  const SampleMeta* m = reinterpret_cast<const SampleMeta*>(meta_ptr);
  uint32_t tg_row = blockIdx.x;
  uint32_t split = blockIdx.y;
  uint32_t tid = threadIdx.x;
  if (tg_row >= m->rows || split >= m->splits) {
    return;
  }
  const float* row = reinterpret_cast<const float*>(logits +
                                                    static_cast<size_t>(tg_row) * m->vocab * 4u);
  const bool has_cap = m->has_softcap != 0u;
  const float cap = m->softcap;

  float best_val = -1e38f;
  uint32_t best_idx = 0xffffffffu;
  if (m->vocab % 4u == 0u) {
    const uint32_t total4 = m->vocab / 4u;
    const uint32_t per4 = (total4 + m->splits - 1u) / m->splits;
    uint32_t beg4 = split * per4;
    uint32_t end4 = beg4 + per4 < total4 ? beg4 + per4 : total4;
    if (beg4 < end4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      for (uint32_t f4 = beg4 + tid; f4 < end4; f4 += 256u) {
        const float4 v = row4[f4];
        const uint32_t base = f4 * 4u;
        argmax_consider(v.x, base, has_cap, cap, best_val, best_idx);
        argmax_consider(v.y, base + 1u, has_cap, cap, best_val, best_idx);
        argmax_consider(v.z, base + 2u, has_cap, cap, best_val, best_idx);
        argmax_consider(v.w, base + 3u, has_cap, cap, best_val, best_idx);
      }
    }
  } else {
    const uint32_t per = (m->vocab + m->splits - 1u) / m->splits;
    uint32_t beg = split * per;
    uint32_t end = beg + per < m->vocab ? beg + per : m->vocab;
    for (uint32_t i = beg + tid; i < end; i += 256u) {
      argmax_consider(row[i], i, has_cap, cap, best_val, best_idx);
    }
  }
  val_red[tid] = best_val;
  idx_red[tid] = best_idx;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) {
      float ov = val_red[tid];
      uint32_t oi = idx_red[tid];
      float nv = val_red[tid + s];
      uint32_t ni = idx_red[tid + s];
      if (nv > ov || (nv == ov && ni < oi)) {
        val_red[tid] = nv;
        idx_red[tid] = ni;
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
    if (m->splits <= 1u) {
      out[tg_row] = idx_red[0];
    } else {
      partials[static_cast<size_t>(tg_row) * m->splits + split] =
          make_uint2(__float_as_uint(val_red[0]), idx_red[0]);
    }
  }
}

// ---------------------------------------------------------------------------
// argmax_reduce: merge sample_greedy split partials, one warp per row
//   (ties -> lowest token id; lanes past `splits` carry losing dummies)
// ---------------------------------------------------------------------------

extern "C" __global__ void argmax_reduce(const uint2* partials,
                                         unsigned int* out,
                                         const unsigned char* meta_ptr) {
  const SampleMeta* m = reinterpret_cast<const SampleMeta*>(meta_ptr);
  uint32_t row = blockIdx.x;
  uint32_t lane = threadIdx.x;
  if (row >= m->rows) {
    return;
  }
  const uint2* p = partials + static_cast<size_t>(row) * m->splits;
  float best_val = -1e38f;
  uint32_t best_idx = 0xffffffffu;
  if (lane < m->splits) {
    best_val = __uint_as_float(p[lane].x);
    best_idx = p[lane].y;
  }
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_val, off);
    const uint32_t oi = __shfl_down_sync(0xffffffffu, best_idx, off);
    if (ov > best_val || (ov == best_val && oi < best_idx)) {
      best_val = ov;
      best_idx = oi;
    }
  }
  if (lane == 0u) {
    out[row] = best_idx;
  }
}

// ---------------------------------------------------------------------------
// ribn_probe (Stage 1 bring-up probe, preserved): writes 1 to *p from the
// first thread of the first block.
// ---------------------------------------------------------------------------

extern "C" __global__ void ribn_probe(unsigned int* p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *p = 1u;
  }
}
