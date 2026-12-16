#pragma once
#include "qwen4_block.cuh"

namespace qwen4 {
// The three packed banks share the same quantized input. Q and its
// sigmoid gate are interleaved in 512-channel heads.
extern "C" __global__ void q4_attention_input(const Byte *q, const Byte *k, const Byte *v,
                                              const Q8 *input, BF *out) {
    int i = blockIdx.x * 128 + threadIdx.x;
    const Byte *bank = i < 8192   ? q + i * 2176
                       : i < 8704 ? k + (i - 8192) * 2176
                                  : v + (i - 8704) * 2176;
    out[blockIdx.y * 9216 + i] =
        __float2bfloat16_rn(shared_dot<64, 1>(bank, input + blockIdx.y * 64));
}

// One CTA per Q or K head. RoPE rotates the first 64 normalized
// channels in two halves, after the intermediate BF16 rounding.
extern "C" __global__ void q4_attention_prepare(const BF *raw, const float *qw, const float *kw,
                                                int start, BF *queries, __nv_fp8_e4m3 *keys,
                                                __nv_fp8_e4m3 *values) {
    __shared__ float sums[8], rotary[64];
    int h = blockIdx.x, r = blockIdx.y, j = threadIdx.x, pos = start + r;
    raw += r * 9216;
    bool key = h >= 16;
    int offset = key ? 8192 + (h - 16) * 256 : h * 512;
    float x = __bfloat162float(raw[offset + j]);
    float sum = warp_sum(x * x);
    if (!(j % 32))
        sums[j / 32] = sum;
    __syncthreads();
    if (!j) {
        for (int d = 4; d; d /= 2)
            for (int i = 0; i < d; ++i) sums[i] += sums[i + d];
        sums[0] = rsqrtf(sums[0] / 256.f + 1e-6f);
    }
    __syncthreads();
    BF norm = __float2bfloat16_rn(x * sums[0] * (key ? kw : qw)[j]);
    if (j < 64)
        rotary[j] = __bfloat162float(norm);
    __syncthreads();
    if (j < 64) {
        int i = j % 32;
        // Frequency step = -ln(10,000,000)/32. Reduce turns with split tau.
        float angle = pos * expf(i * (-0.5036904890924475f));
        float turns = -nearbyintf(angle * 0.15915494309189535f);
        float s, c;
        __sincosf(fmaf(turns, 3.019916e-7f, fmaf(turns, __int_as_float(0x40c90fda), angle)), &s,
                  &c);
        float a = rotary[i], b = rotary[i + 32];
        norm = __float2bfloat16_rn(j < 32 ? fmaf(a, c, -b * s) : fmaf(a, s, b * c));
    }
    if (key) {
        int dest = pos * 512 + (h - 16) * 256 + j;
        keys[dest] = __nv_fp8_e4m3(__bfloat162float(norm));
        values[dest] = __nv_fp8_e4m3(__bfloat162float(raw[offset + 512 + j]));
    } else
        queries[(r * 16 + h) * 256 + j] = norm;
}

__device__ float attn_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
constexpr float Log2E = 1.4426950408889634f;
__device__ BF attn_gate(float sum, float mass, BF gate) {
    float inv = __fdividef(1.f, mass);
    float sigmoid = 1.f / (1.f + attn_exp(-__bfloat162float(gate) * Log2E));
    return __float2bfloat16_rn(sum * inv * sigmoid);
}

// Four independent online softmax accumulators, merged in warp order.
extern "C" __global__ void q4_attention_decode(const BF *queries, const BF *raw,
                                               const __nv_fp8_e4m3 *keys,
                                               const __nv_fp8_e4m3 *values, int count, BF *out) {
    __shared__ float partial[4][256], peaks[4], masses[4];
    int h = blockIdx.x, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    float peak = -INFINITY, mass = 0, sums[8] = {}, q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        q[i] = __bfloat162float(queries[h * 256 + lane * 4 + i / 4 * 128 + i % 4]);
    for (int t = w; t < count; t += 4) {
        int base = t * 512 + h / 8 * 256;
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int j = i ^ 3;
            dot = fmaf(q[j], float(keys[base + lane * 4 + j / 4 * 128 + j % 4]), dot);
        }
        float score = __shfl_sync(0xffffffff, warp_sum(dot), 0) * (Log2E / 16);
        float next = fmaxf(peak, score), scale = attn_exp(peak - next), p = attn_exp(score - next);
        peak = next;
        mass = fmaf(scale, mass, p);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sums[i] = fmaf(scale, sums[i], p * float(values[base + i * 32 + lane]));
    }
    for (int i = 0; i < 8; ++i) partial[w][i * 32 + lane] = sums[i];
    if (!lane) {
        peaks[w] = peak;
        masses[w] = mass;
    }
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    for (int j = tid; j < 256; j += 128) {
        float sum = 0, denom = 0;
        for (int i = 0; i < 4; ++i) {
            float factor = attn_exp(peaks[i] - peak);
            sum = fmaf(factor, partial[i][j], sum);
            denom = fmaf(factor, masses[i], denom);
        }
        out[h * 256 + j] = attn_gate(sum, denom, raw[h * 512 + 256 + j]);
    }
}

// One block computes sixteen causal queries of one head. Reuse the
// 32-row shared tile for K then V. Only P in the P*V product rounds to BF16.
extern "C" __global__ void q4_attention_prefill(const BF *queries, const BF *raw,
                                                const __nv_fp8_e4m3 *keys,
                                                const __nv_fp8_e4m3 *values, int start, int rows,
                                                BF *out) {
    using namespace nvcuda::wmma;
    __shared__ __align__(32) BF q[16 * 256], tile[32 * 256], p[16 * 32];
    __shared__ __align__(32) float sums[16 * 256], scores[16 * 32];
    __shared__ float alpha[16], denom[16];
    int h = blockIdx.x, first = blockIdx.y * 16, tid = threadIdx.x, warp = tid / 32;
    int count = start + min(first + 16, rows);
    for (int i = tid; i < 16 * 256; i += 256) {
        int r = first + i / 256;
        q[i] = r < rows ? queries[(r * 16 + h) * 256 + i % 256] : BF(0.f);
        sums[i] = 0;
    }
    float peak = -INFINITY, mass[4] = {};
    for (int base = 0; base < count; base += 32) {
        for (int i = tid; i < 32 * 256; i += 256) {
            int t = base + i / 256;
            tile[i] = BF(t < count ? float(keys[t * 512 + h / 8 * 256 + tid]) : 0.f);
        }
        __syncthreads();
        if (warp < 2) {
            fragment<accumulator, 16, 16, 16, float> dot;
            fill_fragment(dot, 0.f);
            for (int j = 0; j < 256; j += 16) {
                fragment<matrix_a, 16, 16, 16, BF, row_major> a;
                fragment<matrix_b, 16, 16, 16, BF, col_major> b;
                load_matrix_sync(a, q + j, 256);
                load_matrix_sync(b, tile + warp * 4096 + j, 256);
                mma_sync(dot, a, b, dot);
            }
            store_matrix_sync(scores + warp * 16, dot, 32, mem_row_major);
        }
        __syncthreads();
        if (tid < 16) {
            int n = min(32, start + first + tid + 1 - base);
            float *s = scores + tid * 32, next = peak;
            for (int i = 0; i < n; ++i) {
                s[i] *= Log2E / 16;
                next = fmaxf(next, s[i]);
            }
            float a = n > 0 ? attn_exp(peak - next) : 1.f;
            peak = next;
            alpha[tid] = a;
            for (int i = 0; i < 32; ++i) {
                s[i] = i < n ? attn_exp(s[i] - peak) : 0.f;
                p[tid * 32 + i] = BF(s[i]);
            }
            for (int i = 0; i < 4; ++i) {
                float *v = s + 2 * i;
                float lo = v[0] + v[1] + v[8] + v[9], hi = v[16] + v[17] + v[24] + v[25];
                mass[i] = fmaf(a, mass[i], lo) + hi;
            }
            denom[tid] = (mass[0] + mass[1]) + (mass[2] + mass[3]);
        }
        for (int i = tid; i < 32 * 256; i += 256) {
            int t = base + i / 256;
            tile[i] = BF(t < count ? float(values[t * 512 + h / 8 * 256 + tid]) : 0.f);
        }
        __syncthreads();
        for (int i = tid; i < 16 * 256; i += 256) sums[i] *= alpha[i / 256];
        __syncthreads();
        for (int col = warp * 16; col < 256; col += 128) {
            fragment<accumulator, 16, 16, 16, float> sum;
            load_matrix_sync(sum, sums + col, 256, mem_row_major);
            for (int j = 0; j < 32; j += 16) {
                fragment<matrix_a, 16, 16, 16, BF, row_major> a;
                fragment<matrix_b, 16, 16, 16, BF, row_major> b;
                load_matrix_sync(a, p + j, 32);
                load_matrix_sync(b, tile + j * 256 + col, 256);
                mma_sync(sum, a, b, sum);
            }
            store_matrix_sync(sums + col, sum, 256, mem_row_major);
        }
        __syncthreads();
    }
    for (int i = tid; i < 16 * 256 && first + i / 256 < rows; i += 256) {
        int r = first + i / 256;
        out[(r * 16 + h) * 256 + tid] =
            attn_gate(sums[i], denom[i / 256], raw[r * 9216 + h * 512 + 256 + tid]);
    }
}
} // namespace qwen4
