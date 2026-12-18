#pragma once
#include "qwen4.cuh"

namespace qwen4 {
// Router matrices are F32 in the GGUF, but both phases consume BF16.
extern "C" __global__ void q4_router_pack(const float *src, BF *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = __float2bfloat16_rn(src[i]);
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// A single grid column means prefill: only the shared gate remains after GEMM.
// Decode appends the gate to the 256 router scores.
extern "C" __global__ void q4_router_dot(const BF *matrix, const BF *input, float *scores,
                                         BF *logits) {
    bool prefill = gridDim.x == 1;
    int row = blockIdx.y, expert = prefill ? 256 : blockIdx.x;
    int lane = threadIdx.x;
    float total = 0;
    for (int tile = 0; tile < Hidden; tile += 256) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // The standalone gate folds the high half of each BF16 pair first.
            int i = tile + lane * 8 + (j ^ int(prefill));
            sum = fmaf(__bfloat162float(input[row * Hidden + i]),
                       __bfloat162float(matrix[expert * Hidden + i]), sum);
        }
        float partial = warp_sum(sum);
        if (prefill) {
            // Keep one tile per lane for the final eight-way tree.
            float value = __shfl_sync(0xffffffff, partial, 0);
            if (lane == tile / 256) total = value;
        } else {
            total += partial;
        }
    }
    if (prefill) total = warp_sum(total);
    if (!lane) {
        if (expert == 256) logits[row] = __float2bfloat16_rn(total);
        else scores[row * 256 + expert] = total;
    }
}

// A warp owns a row. Normalize before top-k only on prefill: rounding
// probabilities can turn distinct scores into a tie. Lower IDs win ties.
extern "C" __global__ void q4_select(const float *scores, int prefill, Byte *ids, float *weights) {
    int lane = threadIdx.x, row = blockIdx.x;
    float v[8], best = -INFINITY;
    bool valid = true;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        v[g] = scores[row * 256 + 32 * g + lane];
        valid &= isfinite(v[g]);
        best = fmaxf(best, v[g]);
    }
    if (!__all_sync(0xffffffff, valid)) {
        if (lane < 8) {
            ids[row * 8 + lane] = 0;
            weights[row * 8 + lane] = NAN;
        }
        return;
    }
    if (prefill) {
        for (int d = 16; d; d >>= 1)
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, d));
        float group = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            v[g] = expf(v[g] - best);
            float sum = warp_sum(v[g]);
            float broadcast = __shfl_sync(0xffffffff, sum, 0);
            if (lane == g) group = broadcast;
        }
        float total = warp_sum(group);
        float inv = 1.f / __shfl_sync(0xffffffff, total, 0);
        for (float &x : v) x *= inv;
    }
    float chosen = 0;
    for (int rank = 0; rank < 8; ++rank) {
        float score = v[0];
        int id = lane;
#pragma unroll
        for (int g = 1; g < 8; ++g) {
            if (v[g] > score) { score = v[g]; id = 32 * g + lane; }
        }
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(0xffffffff, score, d);
            int index = __shfl_xor_sync(0xffffffff, id, d);
            if (other > score || (other == score && index < id)) { score = other; id = index; }
        }
        if (lane == rank) {
            ids[row * 8 + rank] = id;
            chosen = score;
        }
#pragma unroll
        for (int g = 0; g < 8; ++g)
            if (32 * g + lane == id) v[g] = -INFINITY;
    }
    float total = 0;
    if (prefill) {
        for (int i = 0; i < 8; ++i) total += __shfl_sync(0xffffffff, chosen, i);
    } else {
        float peak = __shfl_sync(0xffffffff, chosen, 0);
        chosen = lane < 8 ? expf(chosen - peak) : 0;
        total = warp_sum(chosen);
    }
    float inv = 1.f / __shfl_sync(0xffffffff, total, 0);
    if (lane < 8) weights[row * 8 + lane] = chosen * inv;
}

// Q8_0 rows: four interleaved accumulators within each split. Short
// gate/up uses eight splits, while down and longer prefill use one.
__device__ float q8_accumulate(const Byte *b, const Q8 &q, float acc) {
    int dot = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        dot += int8_t(b[2 + j]) * q.values[j];
    return fmaf(fp16(b) * q.scale, float(dot), acc);
}

__device__ float packed_q8_accumulate(const Byte *b, const Q8 &q, float acc) {
    int dot = 0;
#pragma unroll
    for (int j = 0; j < 32; j += 4) {
        // Q8_0 blocks have a two-byte scale and a 34-byte stride.
        // Do not assume four-byte alignment for the packed weights.
        int weights, values;
        memcpy(&weights, b + 2 + j, 4);
        memcpy(&values, q.values + j, 4);
        dot = __dp4a(weights, values, dot);
    }
    return fmaf(fp16(b) * q.scale, float(dot), acc);
}

template<int groups, int splits>
__device__ float shared_dot(const Byte *row, const Q8 *q) {
    float partial[4] = {};
#pragma unroll
    for (int s = 0; s < splits; ++s) {
        float lanes[4] = {};
#pragma unroll 4
        for (int i = 0; i < groups / splits; ++i) {
            int t = s * (groups / splits) + i;
            lanes[i % 4] = q8_accumulate(row + t * 34, q[t], lanes[i % 4]);
        }
        if (splits == 1) return rounded(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
        partial[s % 4] += (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    }
    return rounded((partial[0] + partial[1]) + (partial[2] + partial[3]));
}

// Each quartet owns the four original FMA chains. Short batches give
// one warp to an output and fold eight quartet totals in split order.
template<bool Split>
__device__ float gate_dot(const Byte *bank, const Q8 *q) {
    constexpr int width = Split ? 32 : 4;
    int start = (threadIdx.x % width / 4) * 8;
    float acc = 0;
#pragma unroll 2
    for (int j = threadIdx.x % 4; j < (Split ? 8 : 64); j += 4) {
        int t = start + j;
        acc = packed_q8_accumulate(bank + t * 34, q[t], acc);
    }
    float b = __shfl_sync(0xffffffff, acc, 1, 4);
    float c = __shfl_sync(0xffffffff, acc, 2, 4);
    float d = __shfl_sync(0xffffffff, acc, 3, 4);
    if constexpr (!Split) return rounded(acc + b + c + d);
    float part = (acc + b) + (c + d);
    float total = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
        total += __shfl_sync(0xffffffff, part, 4 * s);
    return rounded(total);
}

extern "C" __global__ void q4_shared_gate(const Byte *gate, const Byte *up, const Q8 *q,
                                          int split, BF *act) {
    int width = split ? 32 : 4, row = blockIdx.y;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    gate += i * 64 * 34;
    up += i * 64 * 34;
    q += row * 64;
    float g = split ? gate_dot<true>(gate, q) : gate_dot<false>(gate, q);
    float u = split ? gate_dot<true>(up, q) : gate_dot<false>(up, q);
    if (threadIdx.x % width != 0) return;
    act[row * Inner + i] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
}

extern "C" __global__ void q4_shared_down(const Byte *down, const Q8 *q, BF *shared) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    shared[row * Hidden + i] = __float2bfloat16_rn(shared_dot<16, 1>(down + i * 16 * 34, q + row * 16));
}

extern "C" __global__ void q4_moe_inject(const BF *routed, const BF *shared, const BF *logits,
                                         const float *inject, BF *state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y, idx = row * Hidden + i;
    float gate = 1.f / (1.f + expf(-__bfloat162float(logits[row])));
    float update = rounded(fmaf(gate, __bfloat162float(shared[idx]), __bfloat162float(routed[idx])));
    for (int branch = 0; branch < 4; ++branch) {
        int b = row * 4 + branch, j = b * Hidden + i;
        state[j] = __float2bfloat16_rn(fmaf(inject[b], update, __bfloat162float(state[j])));
    }
}
} // namespace qwen4
