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
extern "C" __global__ void q4_select(const float *scores, int prefill, Byte *ids, float *weights,
                                     const BF *input, Q8 *q, int joint) {
    // One-row decode: block zero selects ranks while independent warps
    // quantize the input for routed and shared projections. Direct division
    // and rounded reciprocal can produce different Q8 codes.
    if (joint && blockIdx.x != 0) {
        int group = blockIdx.x - 1;
        quantize(input, q + (group / 64) * 64, group < 64, group % 64);
        return;
    }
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

// Packed Q8 weights have a two-byte scale and a 34-byte stride, so
// only halfword alignment survives every group. Q8 activations have
// a four-byte scale and a 36-byte stride. Lane offsets are whole words.
__device__ int quartet_q8_dot(const Byte *b, const Q8 &q) {
    int dot = 0;
#pragma unroll
    for (int j = 4 * (threadIdx.x % 4); j < 32; j += 16) {
        int w, x;
        memcpy(&w, __builtin_assume_aligned(b + 2 + j, 2), 4);
        memcpy(&x, __builtin_assume_aligned(q.values + j, 4), 4);
        dot = __dp4a(w, x, dot);
    }
    dot += __shfl_xor_sync(0xffffffff, dot, 2, 4);
    return dot + __shfl_xor_sync(0xffffffff, dot, 1, 4);
}

// One half-warp per output. Each quartet shares an integer dot;
// the four ordered FP32 chains are added left to right by lane zero.
template<int Groups>
__device__ float unsplit_q8_dot(const Byte *bank, const Q8 *q) {
    int lane = threadIdx.x % 16;
    float acc = 0;
#pragma unroll 4
    for (int t = lane / 4; t < Groups; t += 4) {
        const Byte *b = bank + t * 34;
        int dot = quartet_q8_dot(b, q[t]);
        unsigned short scale;
        memcpy(&scale, __builtin_assume_aligned(b, 2), 2);
        acc = fmaf(__half2float(__ushort_as_half(scale)) * q[t].scale, float(dot), acc);
    }
    float sum = acc;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        sum += __shfl_sync(0xffffffff, acc, j * 4, 16);
    return rounded(sum);
}

// Each quartet owns the four interleaved FMA chains of one output.
// Only the shared gate uses eight ordered, pairwise-folded splits.
template<int Groups, bool SplitGate = false>
__device__ float quartet_dot(const Byte *bank, const Q8 *q) {
    static_assert(!SplitGate || Groups == 64);
    constexpr int width = SplitGate ? 32 : 4;
    int start = (threadIdx.x % width / 4) * 8;
    float acc = 0;
#pragma unroll 2
    for (int j = threadIdx.x % 4; j < (SplitGate ? 8 : Groups); j += 4) {
        int t = start + j;
        acc = packed_q8_accumulate(bank + t * 34, q[t], acc);
    }
    float b = __shfl_sync(0xffffffff, acc, 1, 4);
    float c = __shfl_sync(0xffffffff, acc, 2, 4);
    float d = __shfl_sync(0xffffffff, acc, 3, 4);
    if constexpr (!SplitGate) return rounded(acc + b + c + d);
    float part = (acc + b) + (c + d);
    float total = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
        total += __shfl_sync(0xffffffff, part, 4 * s);
    return rounded(total);
}

__device__ __forceinline__ void shared_gate(const Byte *gate, const Byte *up, const Q8 *q,
                                          int split, BF *act, int row) {
    int width = split ? 32 : 16;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    gate += i * 64 * 34;
    up += i * 64 * 34;
    q += row * 64;
    float g = split ? quartet_dot<64, true>(gate, q) : unsplit_q8_dot<64>(gate, q);
    float u = split ? quartet_dot<64, true>(up, q) : unsplit_q8_dot<64>(up, q);
    if (threadIdx.x % width != 0) return;
    act[row * Inner + i] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
}

extern "C" __global__ void q4_shared_gate(const Byte *gate, const Byte *up, const Q8 *q,
                                          int split, BF *act) {
    shared_gate(gate, up, q, split, act, blockIdx.y);
}

__device__ __forceinline__ void shared_down(const Byte *down, const Q8 *q, BF *shared, int row) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    float dot = unsplit_q8_dot<16>(down + i * 16 * 34, q + row * 16);
    if (threadIdx.x % 16 == 0) shared[row * Hidden + i] = __float2bfloat16_rn(dot);
}

extern "C" __global__ void q4_shared_down(const Byte *down, const Q8 *q, BF *shared) {
    shared_down(down, q, shared, blockIdx.y);
}

// Single-token decode appends the shared expert as grid plane eight.
// The two Q8 encodings differ at rounding boundaries, even for BF16 input.
extern "C" __global__ void q4_joint_gate(const Byte *gate, const Byte *up, const Byte *ids,
                                         const Q8 *q, BF *act, const Byte *shared_gate_bank,
                                         const Byte *shared_up, BF *shared) {
    if (blockIdx.y == 8)
        shared_gate(shared_gate_bank, shared_up, q + 64, 1, shared, 0);
    else
        decode_gate(gate, up, ids, q, act);
}

extern "C" __global__ void q4_joint_down(const Byte *bank, const Byte *ids, const BF *act,
                                         BF *slots, const Byte *down, const Q8 *q, BF *shared) {
    if (blockIdx.y == 8)
        shared_down(down, q, shared, 0);
    else
        decode_down(bank, ids, act, slots);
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
