#pragma once
#include "qwen4_attention.cuh"

namespace qwen4 {
// One warp consumes consecutive projected index keys. Only the partial
// sum crosses calls; a block becomes readable on its fourth token.
extern "C" __global__ void q4_index_append(const BF *keys, const float *weight, int start, int rows,
                                           float *tail, __nv_fp8_e4m3 *pool) {
    int lane = threadIdx.x;
    float sum[4] = {};
    if (start % 4)
        for (int i = 0; i < 4; ++i) sum[i] = tail[lane * 4 + i];
    for (int r = 0; r < rows; ++r) {
        int pos = start + r;
        for (int i = 0; i < 4; ++i) sum[i] += float(keys[r * 128 + lane * 4 + i]);
        if (pos % 4 != 3) continue;
        float square = 0;
        for (int i = 3; i >= 0; --i) {
            sum[i] *= 0.25f;
            square = fmaf(sum[i], sum[i], square);
        }
        float norm = rsqrtf(__shfl_sync(0xffffffff, warp_sum(square), 0) / 128.f + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            int j = lane * 4 + i;
            float x = sum[i] * (norm * weight[j]);
            // The two rotary halves are eight lanes apart. All lanes shuffle.
            float y = __shfl_xor_sync(0xffffffff, x, 8);
            if (j < 64) {
                float angle = (pos - 3) * __expf((j % 32) * -0.5036904890924475f);
                float turns = -nearbyintf(angle * 0.15915494309189535f);
                float s, c;
                __sincosf(fmaf(turns, 3.019916e-7f, fmaf(turns, __int_as_float(0x40c90fda), angle)),
                          &s, &c);
                x = j < 32 ? fmaf(x, c, -y * s) : fmaf(y, s, x * c);
            }
            pool[(pos / 4) * 128 + j] = __nv_fp8_e4m3(x);
            sum[i] = 0;
        }
    }
    for (int i = 0; i < 4; ++i) tail[lane * 4 + i] = sum[i];
}

extern "C" __global__ void q4_index_query(BF *query, const float *weight, int pos) {
    int j = blockIdx.x * 128 + threadIdx.x;
    query[j] = prepare_head<128>(float(query[j]), weight, pos + int(blockIdx.x / 4));
}

__device__ unsigned bf_pair(float x, float y) {
    return unsigned(__bfloat16_as_ushort(BF(x))) | (unsigned(__bfloat16_as_ushort(BF(y))) << 16);
}

// One warp multiplies 16 rows by a replicated column. Keep the first
// column; each four-lane group owns two rows eight apart.
__device__ float2 sparse_mv(float2 acc, unsigned a, unsigned b, unsigned c, unsigned d, unsigned x,
                            unsigned y) {
    float u = 0, v = 0;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(u), "+f"(acc.y), "+f"(v)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
    return acc;
}

__device__ unsigned pool_pair(const __nv_fp8_e4m3 *pool, int row, int j, int count) {
    if (row >= count) return 0;
    return bf_pair(float(pool[row * 128 + j]), float(pool[row * 128 + j + 1]));
}

__device__ unsigned long long rank_key(int b, int complete, float score) {
    unsigned long long bits = __float_as_uint(score * 0.088388346f);
    return b < complete ? (bits << 32) | ~unsigned(b) : 0;
}

// One CTA ranks 512..1024 complete blocks. Nonnegative scores have the
// same unsigned and floating order. Invert the ID to prefer earlier ties.
extern "C" __global__ void q4_index_select(const BF *query, const __nv_fp8_e4m3 *pool, int start,
                                           int rows, int *selected) {
    int complete = (start + int(blockIdx.x) + 1) / 4;
    query += blockIdx.x * 512;
    selected += blockIdx.x * 512;
    __shared__ unsigned long long rank[1024];
    int tid = threadIdx.x, lane = tid % 32;
    // Seven or more input rows use BF16 tensor-core accumulation.
    if (rows >= 7) {
        int j = lane % 4 * 2;
        for (int b = tid / 32 * 16 + lane / 4; b < 1024; b += 256) {
            float2 total = {};
            for (int h = 0; h < 4; ++h) {
                float2 sum = {};
                for (int k = j; k < 128; k += 16) {
                    auto q = query + h * 128 + k;
                    sum = sparse_mv(
                        sum, pool_pair(pool, b, k, complete), pool_pair(pool, b + 8, k, complete),
                        pool_pair(pool, b, k + 8, complete),
                        pool_pair(pool, b + 8, k + 8, complete), bf_pair(float(q[0]), float(q[1])),
                        bf_pair(float(q[8]), float(q[9])));
                }
                total.x += fmaxf(0.f, sum.x);
                total.y += fmaxf(0.f, sum.y);
            }
            if (!j) {
                rank[b] = rank_key(b, complete, total.x);
                rank[b + 8] = rank_key(b + 8, complete, total.y);
            }
        }
    } else
        for (int b = tid / 32; b < 1024; b += 16) {
            float score = 0;
            if (b < complete) {
                for (int h = 0; h < 4; ++h) {
                    float dot = 0;
                    for (int j = lane * 4 + 3; j >= lane * 4; --j)
                        dot = fmaf(float(query[h * 128 + j]), float(pool[b * 128 + j]), dot);
                    score += fmaxf(0.f, warp_sum(dot));
                }
            }
            if (!lane) rank[b] = rank_key(b, complete, score);
        }
    __syncthreads();
    for (int size = 2; size <= 1024; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            int left = tid + (tid & -stride), right = left + stride;
            auto a = rank[left], b = rank[right];
            if ((a < b) != bool(left & size)) {
                rank[left] = b;
                rank[right] = a;
            }
            __syncthreads();
        }
    }
    selected[tid] = int(~unsigned(rank[tid]));
}
// Each (query, head) has its own gather. Four warps stripe the visible
// sequence by 16-key tiles. Keep FP32 mass per pair of rows, but round
// probabilities to BF16 for the value product.
extern "C" __global__ void q4_sparse_prefill(const BF *queries, const BF *raw,
                                             const __nv_fp8_e4m3 *keys, const __nv_fp8_e4m3 *values,
                                             int start, int dense, const int *selected, BF *out) {
    __shared__ float partial[4][256], peaks[4], masses[4];
    __shared__ int map[4][16];
    __shared__ BF probabilities[4][16];
    int row = dense + blockIdx.y, head = blockIdx.x, visible = start + row + 1;
    int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, j = lane % 4 * 2;
    const BF *q = queries + row * 4096 + head * 256;
    selected += blockIdx.y * 512;
    int slots = 2048 + visible % 4;
    float peak = -INFINITY, mass = 0;
    float2 sum[16] = {};
    for (int base = w * 16; base < slots; base += 64) {
        if (lane < 16) {
            int i = base + lane;
            int token = i < 2048 ? selected[i / 4] * 4 + i % 4 : visible - visible % 4 + i - 2048;
            map[w][lane] = i < slots ? token * 512 + head / 8 * 256 : -1;
        }
        __syncwarp();
        auto key = [&](int t, int c) {
            int at = map[w][t];
            return at < 0 ? 0u : bf_pair(float(keys[at + c]), float(keys[at + c + 1]));
        };
        float2 dot = {};
        for (int k = j; k < 256; k += 16)
            dot = sparse_mv(dot, key(r, k), key(r + 8, k), key(r, k + 8), key(r + 8, k + 8),
                            bf_pair(float(q[k]), float(q[k + 1])),
                            bf_pair(float(q[k + 8]), float(q[k + 9])));
        float x = map[w][r] < 0 ? -INFINITY : dot.x * (Log2E / 16);
        float y = map[w][r + 8] < 0 ? -INFINITY : dot.y * (Log2E / 16);
        float next = fmaxf(peak, fmaxf(x, y));
        for (int mask = 4; mask <= 16; mask *= 2)
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, mask));
        float scale = attn_exp(peak - next);
        peak = next;
        float a = attn_exp(x - peak), b = attn_exp(y - peak);
        // Round the rescaled mass before adding this pair. Contracting
        // the multiply changes BF16 outputs and later routing decisions.
        mass = __fmul_rn(mass, scale) + (a + b);
        if (!j) {
            probabilities[w][r] = BF(a);
            probabilities[w][r + 8] = BF(b);
        }
        __syncwarp();
        auto p = probabilities[w] + j;
        auto value = [&](int t, int c) {
            int i = map[w][t], l = map[w][t + 1];
            return bf_pair(i < 0 ? 0.f : float(values[i + c]), l < 0 ? 0.f : float(values[l + c]));
        };
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int c = k * 16 + r;
            float2 prev = {sum[k].x * scale, sum[k].y * scale};
            sum[k] =
                sparse_mv(prev, value(j, c), value(j, c + 8), value(j + 8, c), value(j + 8, c + 8),
                          bf_pair(float(p[0]), float(p[1])), bf_pair(float(p[8]), float(p[9])));
        }
        __syncwarp();
    }
    for (int mask = 4; mask <= 16; mask *= 2) mass += __shfl_xor_sync(0xffffffff, mass, mask);
    if (!lane) {
        peaks[w] = peak;
        masses[w] = mass;
    }
    if (!j) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            partial[w][k * 16 + r] = sum[k].x;
            partial[w][k * 16 + r + 8] = sum[k].y;
        }
    }
    __syncthreads();
    float top = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    for (int c = threadIdx.x; c < 256; c += 128) {
        float num = 0, den = 0;
        for (int s = 0; s < 4; ++s) {
            float weight = attn_exp(peaks[s] - top);
            num = fmaf(weight, partial[s][c], num);
            den = fmaf(weight, masses[s], den);
        }
        out[row * 4096 + head * 256 + c] =
            attn_gate(num, den, raw[row * 9216 + head * 512 + 256 + c]);
    }
}
} // namespace qwen4
