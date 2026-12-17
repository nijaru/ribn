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
    query[j] = prepare_head<128>(float(query[j]), weight, pos);
}

// One CTA ranks 512..1024 complete blocks. Nonnegative scores have the
// same unsigned and floating order. Invert the ID to prefer earlier ties.
extern "C" __global__ void q4_index_select(const BF *query, const __nv_fp8_e4m3 *pool, int complete,
                                           int *selected) {
    __shared__ unsigned long long rank[1024];
    int tid = threadIdx.x, lane = tid % 32;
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
        if (!lane) {
            unsigned long long bits = __float_as_uint(score * 0.088388346f);
            rank[b] = b < complete ? (bits << 32) | ~unsigned(b) : 0;
        }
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
} // namespace qwen4
