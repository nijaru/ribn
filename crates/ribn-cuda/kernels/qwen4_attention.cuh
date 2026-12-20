#pragma once
#include "qwen4_block.cuh"

namespace qwen4 {
// The three packed banks share the same quantized input. Q and its
// sigmoid gate are interleaved in 512-channel heads.
__device__ const Byte *attention_bank(const Byte *q, const Byte *k, const Byte *v, int i) {
    return i < 8192 ? q + i * 2176 : i < 8704 ? k + (i - 8192) * 2176 : v + (i - 8704) * 2176;
}

extern "C" __global__ void q4_attention_input(const Byte *q, const Byte *k, const Byte *v,
                                              const Q8 *input, BF *out) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    const Byte *bank = attention_bank(q, k, v, i);
    float dot = quartet_dot<64>(bank, input + blockIdx.y * 64);
    if (threadIdx.x % 4 == 0) out[blockIdx.y * 9216 + i] = __float2bfloat16_rn(dot);
}

extern "C" __global__ void q4_attention_prefill_input(const Byte *q, const Byte *k, const Byte *v,
                                                      const Q8 *input, int rows, BF *out) {
    // Both bank boundaries are multiples of 16 channels.
    int first = blockIdx.x * 16;
    float dots[4];
    q8_prefill_tile<64>(attention_bank(q, k, v, first), input, rows, dots);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = blockIdx.y * 8 + threadIdx.x % 4 * 2 + j % 2;
        int i = first + threadIdx.x / 4 + j / 2 * 8;
        if (row < rows) out[row * 9216 + i] = __float2bfloat16_rn(dots[j]);
    }
}

// One CTA per head. Round to BF16 between normalization and rotation.
template <int Width>
__device__ BF prepare_head(float x, const float *weight, int pos) {
    __shared__ float sums[Width / 32], rotary[64];
    int j = threadIdx.x;
    float sum = warp_sum(x * x);
    if (!(j % 32))
        sums[j / 32] = sum;
    __syncthreads();
    if (!j) {
        for (int d = Width / 64; d; d /= 2)
            for (int i = 0; i < d; ++i) sums[i] += sums[i + d];
        sums[0] = rsqrtf(sums[0] / float(Width) + 1e-6f);
    }
    __syncthreads();
    BF norm = __float2bfloat16_rn(x * sums[0] * weight[j]);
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
    return norm;
}

extern "C" __global__ void q4_attention_prepare(const BF *raw, const float *qw, const float *kw,
                                                int start, int *position, BF *queries, __nv_fp8_e4m3 *keys,
                                                __nv_fp8_e4m3 *values) {
    // A negative start consumes the position published by the eager group.
    // Paired steps publish each lane immediately before its own attention.
    if (start < 0) start = *position;
    else if (gridDim.y == 1 && !blockIdx.x && !threadIdx.x) *position = start;
    int h = blockIdx.x, r = blockIdx.y, j = threadIdx.x, pos = start + r;
    raw += r * 9216;
    bool key = h >= 16;
    int offset = key ? 8192 + (h - 16) * 256 : h * 512;
    float x = __bfloat162float(raw[offset + j]);
    BF norm = prepare_head<256>(x, key ? kw : qw, pos);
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

// Dense decode above 256 visible keys. Multiply 16 rows by one vector:
// replicate the vector across the eight MMA columns and keep column zero.
// Each four-lane group owns two rows, eight apart. K and V are exact in
// half; the probability rounds only on entry to the value product.
__device__ unsigned attn_pair(float a, float b) {
    return unsigned(__half_as_ushort(__float2half_rn(a))) |
           (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
}

__device__ float2 attn_mv(float2 sum, unsigned a, unsigned b, unsigned c, unsigned d, unsigned x,
                          unsigned y) {
    float unused0 = 0, unused1 = 0;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.x), "+f"(unused0), "+f"(sum.y), "+f"(unused1)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
    return sum;
}

__device__ void merge_attention(const float partial[][256], const float *peaks, const float *masses,
                                int splits, const BF *raw, BF *out) {
    int h = blockIdx.x, tid = threadIdx.x;
    __syncthreads();
    float peak = peaks[0];
    for (int s = 1; s < splits; ++s) peak = fmaxf(peak, peaks[s]);
    float sum = 0, mass = 0;
    for (int s = 0; s < splits; ++s) {
        float weight = attn_exp(peaks[s] - peak);
        sum = fmaf(weight, partial[s][tid], sum);
        mass = fmaf(weight, masses[s], mass);
    }
    out[h * 256 + tid] = attn_gate(sum, mass, raw[h * 512 + 256 + tid]);
}

struct AttentionPartials {
    float values[32][256], peaks[32], masses[32];
};

__device__ int split_span(int count) { return ((count + 511) / 512) * 16; }

// Sparse reads the raw suffix after 512 ranked blocks, adding up to
// three keys and requiring at most five tiles per split.
template <bool Sparse>
__device__ int split_attention(const BF *queries, const __nv_fp8_e4m3 *keys,
                               const __nv_fp8_e4m3 *values, int visible, const int *blocks,
                               AttentionPartials &partial) {
    int count = Sparse ? 2048 + visible % 4 : visible;
    auto offset = [&](int t) {
        if constexpr (Sparse) return t < 2048 ? 4 * blocks[t / 4] + t % 4 : visible - count + t;
        return t;
    };
    int h = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    int row = lane / 4, k = (lane % 4) * 2;
    int span = split_span(count);
    int splits = (count + span - 1) / span;
    const BF *q = queries + h * 256;
    int warp = (blockIdx.y * blockDim.x + tid) / 32;
    for (int s = warp; s < splits; s += gridDim.y * blockDim.x / 32) {
        constexpr int capacity = Sparse ? 5 : 4;
        float tile_peak[capacity], tile_mass[capacity], peak = -INFINITY;
        unsigned px[capacity], py[capacity];
        int tiles = (min(span, count - s * span) + 15) / 16;
        for (int tile = 0; tile < tiles; ++tile) {
            int t = s * span + 16 * tile;
            auto key = [&](int r, int j) {
                if (t + r >= count) return 0u;
                int i = offset(t + r) * 512 + h / 8 * 256 + j;
                return attn_pair(float(keys[i]), float(keys[i + 1]));
            };
            // Sparse dots merge four independent 64-channel accumulators.
            float2 dot = {}, parts[4] = {};
#pragma unroll 4
            for (int j = k; j < 256; j += 16) {
                float2 &acc = Sparse ? parts[j / 64] : dot;
                acc = attn_mv(acc, key(row, j), key(row + 8, j), key(row, j + 8),
                              key(row + 8, j + 8), attn_pair(float(q[j]), float(q[j + 1])),
                              attn_pair(float(q[j + 8]), float(q[j + 9])));
            }
            if constexpr (Sparse) {
                dot.x = (parts[0].x + parts[1].x) + (parts[2].x + parts[3].x);
                dot.y = (parts[0].y + parts[1].y) + (parts[2].y + parts[3].y);
            }
            float u = t + row < count ? dot.x * (Log2E / 16) : -INFINITY;
            float v = t + row + 8 < count ? dot.y * (Log2E / 16) : -INFINITY;
            float next = fmaxf(u, v);
            for (int mask = 4; mask <= 16; mask *= 2)
                next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, mask));
            if constexpr (Sparse) next = fmaxf(peak, next);
            tile_peak[tile] = Sparse ? peak - next : next;
            peak = fmaxf(peak, next);
            u = attn_exp(u - next);
            v = attn_exp(v - next);
            float subtotal = u + v;
            for (int d = 0; d < 3; ++d)
                subtotal += __shfl_xor_sync(0xffffffff, subtotal, Sparse ? (16 >> d) : (4 << d));
            tile_mass[tile] = subtotal;
            px[tile] =
                attn_pair(__shfl_sync(0xffffffff, u, 4 * k), __shfl_sync(0xffffffff, u, 4 * k + 4));
            py[tile] =
                attn_pair(__shfl_sync(0xffffffff, v, 4 * k), __shfl_sync(0xffffffff, v, 4 * k + 4));
        }
        float2 acc[16] = {};
        float mass = 0;
        for (int tile = 0; tile < tiles; ++tile) {
            int t = s * span + 16 * tile;
            float scale = attn_exp(Sparse ? tile_peak[tile] : tile_peak[tile] - peak);
            mass = Sparse ? fmaf(scale, mass, tile_mass[tile]) : fmaf(scale, tile_mass[tile], mass);
            auto value = [&](int r, int j) {
                if (t + r >= count) return 0u;
                int i = offset(t + r) * 512 + h / 8 * 256 + j;
                return attn_pair(float(values[i]),
                                 t + r + 1 < count ? float(values[i + 512]) : 0.f);
            };
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int j = i * 16 + row;
                // Sparse rescales before MMA, dense after each independent tile.
                float2 initial =
                    Sparse ? make_float2(scale * acc[i].x, scale * acc[i].y) : float2{};
                float2 local = attn_mv(initial, value(k, j), value(k, j + 8), value(k + 8, j),
                                       value(k + 8, j + 8), px[tile], py[tile]);
                if constexpr (Sparse) acc[i] = local;
                else {
                    acc[i].x = fmaf(scale, local.x, acc[i].x);
                    acc[i].y = fmaf(scale, local.y, acc[i].y);
                }
            }
        }
        if (!lane) {
            partial.peaks[s] = peak;
            partial.masses[s] = mass;
        }
        if (!k) {
            for (int i = 0; i < 16; ++i) {
                partial.values[s][16 * i + row] = acc[i].x;
                partial.values[s][16 * i + row + 8] = acc[i].y;
            }
        }
    }
    return splits;
}

// Dense: distribute the same 32 ordered splits across eight CTAs per head.
// The following launch is the grid-wide barrier before the ordered merge.
extern "C" __global__ void q4_attention_split(const BF *queries, const __nv_fp8_e4m3 *keys,
                                              const __nv_fp8_e4m3 *values, const int *position,
                                              AttentionPartials *scratch) {
    split_attention<false>(queries, keys, values, *position + 1, nullptr, scratch[blockIdx.x]);
}

extern "C" __global__ void q4_attention_merge(const AttentionPartials *scratch, const BF *raw,
                                              const int *position, BF *out) {
    int count = *position + 1, span = split_span(count);
    const auto &p = scratch[blockIdx.x];
    merge_attention(p.values, p.peaks, p.masses, (count + span - 1) / span, raw, out);
}

extern "C" __global__ void q4_attention_sparse(const BF *queries, const BF *raw,
                                              const __nv_fp8_e4m3 *keys,
                                              const __nv_fp8_e4m3 *values, int count, const int *blocks, BF *out) {
    __shared__ AttentionPartials p;
    int splits = split_attention<true>(queries, keys, values, count, blocks, p);
    merge_attention(p.values, p.peaks, p.masses, splits, raw, out);
}

// Four independent online softmax accumulators, merged in warp order.
extern "C" __global__ void q4_attention_decode(const BF *queries, const BF *raw,
                                               const __nv_fp8_e4m3 *keys,
                                               const __nv_fp8_e4m3 *values, const int *position, BF *out) {
    int count = *position + 1;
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
