#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen4 {
using Byte = uint8_t;
using BF = __nv_bfloat16;
constexpr int Hidden = 2048, Inner = 512;
constexpr int Matrix = Inner * 8 * 136;
struct Q8 {
    float scale;
    int8_t values[32];
};

// IQ4_XS codes are indices, not signed nibbles. Each byte permutation
// selects from eight levels; bit 3 selects which half of the table to use.
__device__ constexpr unsigned level_word(int i) {
    constexpr int8_t levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113};
    unsigned word = 0;
    for (int j = 0; j < 4; ++j)
        word |= unsigned(Byte(levels[i + j])) << (8 * j);
    return word;
}

__device__ int iq4_values(unsigned codes) {
    unsigned nibbles = codes & 0x0f0f0f0fu;
    unsigned pairs = nibbles | (nibbles >> 4);
    unsigned selectors = (pairs & 0xff) | ((pairs >> 8) & 0xff00);
    unsigned low = __byte_perm(level_word(0), level_word(4), selectors);
    unsigned high = __byte_perm(level_word(8), level_word(12), selectors);
    unsigned mask = ((nibbles >> 3) & 0x01010101u) * 255u;
    return (low & ~mask) | (high & mask);
}

// Packed banks and Q8 groups start on word boundaries. IQ4_XS has
// an eight-byte header and 16-byte code groups; both callers slice
// codes and activations at multiples of eight bytes.
template<int Count>
__device__ int iq4_dot(const Byte *codes, const int8_t *values) {
    int dot = 0;
#pragma unroll
    for (int j = 0; j < Count; j += 4) {
        unsigned packed;
        int lo, hi;
        memcpy(&packed, __builtin_assume_aligned(codes + j, 4), 4);
        memcpy(&lo, __builtin_assume_aligned(values + j, 4), 4);
        memcpy(&hi, __builtin_assume_aligned(values + 16 + j, 4), 4);
        dot = __dp4a(iq4_values(packed), lo, dot);
        dot = __dp4a(iq4_values(packed >> 4), hi, dot);
    }
    return dot;
}

__device__ float fp16(const Byte *b) { return __half2float(__ushort_as_half(b[0] | (b[1] << 8))); }
__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

static_assert(sizeof(Q8) == 36);

__device__ int8_t quantized_byte(float x, float m, float inv) {
    float v = isfinite(inv) ? x * inv : (x / m) * 127.f;
    return max(-127, min(127, __float2int_rn(v)));
}

__device__ __forceinline__ void quantize(const BF *input, Q8 *q, int decode, int group) {
    int lane = threadIdx.x;
    float x = __bfloat162float(input[group * 32 + lane]);
    float m = fabsf(x);
    for (int d = 16; d; d >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!lane)
        q[group].scale = m * (1.f / 127.f);
    float inv = m == 0 ? 0 : (decode ? 127.f * __frcp_rn(m) : 127.f / m);
    q[group].values[lane] = quantized_byte(x, m, inv);
}

extern "C" __global__ void q4_quantize(const BF *input, Q8 *q, int decode) {
    quantize(input, q, decode, blockIdx.x);
}

// An eight-channel tile has 64 original IQ4_XS headers, then 32
// pairs of 16-byte code groups, each pair striped across the channels.
// Stage the entire tile before overwriting any word of the source.
constexpr int IqTile = 8 * 1088;
extern "C" __global__ void q4_pack_iq(unsigned *bank) {
    __shared__ unsigned raw[IqTile / 4];
    bank += blockIdx.x * (IqTile / 4);
    for (int i = threadIdx.x; i < IqTile / 4; i += blockDim.x) raw[i] = bank[i];
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x)
        bank[i] = raw[i / 2 * 34 + i % 2];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        int row = i / 8 % 8;
        int word = i / 64 * 8 + i % 8;
        bank[128 + i] = raw[row * 272 + word / 32 * 34 + 2 + word % 32];
    }
}

__device__ const Byte *iq4_codes(const Byte *tile, int channel, int t) {
    return tile + 512 + (t / 2 * 8 + channel) * 32 + t % 2 * 16;
}

// One warp per output row. Each block uses four accumulators, split by
// sub-block parity and by the two halves of its packed nibbles.
__device__ float project(const Byte *tile, const Q8 *q, int lane, int channel) {
    int block = lane / 4;
    const Byte *b = tile + channel * 64 + block * 8;
    float acc = 0;
    for (int g = (lane / 2) % 2; g < 8; g += 2) {
        int lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
        int hi = (b[2 + g / 4] >> (2 * (g % 4))) & 3;
        float scale = fp16(b) * ((lo | (hi << 4)) - 32);
        const Q8 &a = q[block * 8 + g];
        int start = (lane % 2) * 8;
        int dot = iq4_dot<8>(iq4_codes(tile, channel, block * 8 + g) + start, a.values + start);
        acc = fmaf(scale * a.scale, float(dot), acc);
    }
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    return rounded(acc);
}

// The y coordinate is token * 8 + router rank. The byte ID selects
// one of 256 matrices, never the destination slot.
__device__ __forceinline__ void decode_gate(const Byte *gate_bank, const Byte *up_bank,
                                          const Byte *ids, const Q8 *q, BF *act) {
    int i = blockIdx.x, lane = threadIdx.x, slot = blockIdx.y;
    int offset = (ids ? ids[slot] : 0) * Matrix + i / 8 * IqTile;
    q += (slot / 8) * 64;
    float gate = project(gate_bank + offset, q, lane, i % 8);
    float up = project(up_bank + offset, q, lane, i % 8);
    if (!lane) {
        float sig = 1.f / (1.f + expf(-gate));
        act[slot * Inner + i] = __float2bfloat16_rn((gate * sig) * up);
    }
}

extern "C" __global__ void q4_decode_gate(const Byte *gate_bank, const Byte *up_bank,
                                          const Byte *ids, const Q8 *q, BF *act) {
    decode_gate(gate_bank, up_bank, ids, q, act);
}

// Eight rows of two Q4_K blocks. Keep each 16-byte header intact,
// then interleave the eight rows by 32-byte low/high code pair.
// The tile fits in 2,304 bytes and preserves every expert boundary.
extern "C" __global__ void q4_pack_down(unsigned *bank) {
    __shared__ unsigned raw[576];
    bank += blockIdx.x * 576;
    for (int i = threadIdx.x; i < 576; i += blockDim.x) raw[i] = bank[i];
    __syncthreads();
    for (int i = threadIdx.x; i < 64; i += blockDim.x)
        bank[i] = raw[(i / 4 % 8 * 2 + i / 32) * 36 + i % 4];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        constexpr int words = 8;
        int row = i / words % 8;
        int word = i / (8 * words) * words + i % words;
        bank[64 + i] = raw[row * 72 + word / 32 * 36 + 4 + word % 32];
    }
}

__device__ const Byte *down_header(const Byte *bank, int row, int block) {
    return bank + row / 8 * 2304 + (block * 8 + row % 8) * 16;
}

__device__ const Byte *down_codes(const Byte *bank, int row, int pair, int half) {
    return bank + row / 8 * 2304 + 256 + (pair * 8 + row % 8) * 32 + half * 16;
}

// Q4_K down consumes BF16 directly. The partial sums and products round
// after each BF16 operation, then the scales and reduction use FP32.
__device__ __forceinline__ void decode_down(const Byte *bank, const Byte *ids,
                                          const BF *act, BF *result) {
    int slot = blockIdx.y;
    bank += (ids ? ids[slot] : 0) * Hidden * 288;
    act += slot * Inner;
    result += slot * Hidden;
    // Each half-warp owns one output row; both halves participate.
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 16, lane = threadIdx.x % 16;
    int block = lane / 8, pair = (lane / 2) % 4, start = (lane % 2) * 16;
    const Byte *b = down_header(bank, row, block);
    float acc = 0;
    for (int k = 0; k < 2; ++k) {
        int g = pair * 2 + k;
        int sc = g < 4 ? b[4 + g] & 63 : (b[8 + g] & 15) | ((b[g] >> 6) << 4);
        int mn = g < 4 ? b[8 + g] & 63 : (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4);
        using Pair = __nv_bfloat162;
        Pair dot = __float2bfloat162_rn(0.f), sum = dot;
        const BF *x = act + block * 256 + g * 32 + start;
        const Byte *codes = down_codes(bank, row, block * 4 + pair, start / 16);
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            Pair a, c;
            memcpy(&a, __builtin_assume_aligned(x + j, 4), 4);
            memcpy(&c, __builtin_assume_aligned(x + j + 2, 4), 4);
            // Preserve both independent BF16 chains, including midpoint ties.
            sum = __hadd2(sum, __hadd2(a, c));
            unsigned packed;
            memcpy(&packed, __builtin_assume_aligned(codes + j, 4), 4);
            unsigned v = (packed >> (4 * k)) & 0x0f0f0f0f;
            // BF16 has unit spacing at 128. Insert each code as the
            // mantissa, then subtract the bias exactly in both lanes.
            Pair bias = __float2bfloat162_rn(128.f);
            unsigned lo = __byte_perm(v, 0x43, 0x4140);
            unsigned hi = __byte_perm(v, 0x43, 0x4342);
            Pair p, q;
            memcpy(&p, &lo, 4);
            memcpy(&q, &hi, 4);
            dot = __hfma2(__hsub2(p, bias), a, dot);
            dot = __hfma2(__hsub2(q, bias), c, dot);
        }
        float offset = fp16(b + 2) * mn;
        acc += fmaf(fp16(b) * sc, float(dot.x) + float(dot.y),
                    -offset * (float(sum.x) + float(sum.y)));
    }
    for (int d = 8; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d, 16);
    if (!lane)
        result[row] = __float2bfloat16_rn(acc);
}

extern "C" __global__ void q4_decode_down(const Byte *bank, const Byte *ids,
                                          const BF *act, BF *result) {
    decode_down(bank, ids, act, result);
}

// Eight lanes unpack one IQ4_XS block together. Broadcast the integer
// dots and scales, not partial sums: prefill requires 64 ordered FMAs.
__device__ float prefill_project(const Byte *tile, const Q8 *q, int channel) {
    int g = threadIdx.x % 8;
    float acc = 0;
    for (int t = g; t < 64; t += 8) {
        const Byte *b = tile + channel * 64 + (t / 8) * 8;
        int lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
        int hi = (b[2 + g / 4] >> (2 * (g % 4))) & 3;
        float scale = fp16(b) * ((lo | (hi << 4)) - 32) * q[t].scale;
        int dot = iq4_dot<16>(iq4_codes(tile, channel, t), q[t].values);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            acc = fmaf(__shfl_sync(0xffffffff, scale, i, 8),
                       float(__shfl_sync(0xffffffff, dot, i, 8)), acc);
    }
    return rounded(acc);
}

// A slot is token * 8 + rank. Sorting changes work assignment, never
// the destination or the reduction. Each tile consumes at least three slots.
constexpr int MaxRouteSlots = 256 * 8;
struct RoutePlan {
    int slots[MaxRouteSlots], singles[MaxRouteSlots];
    int single_count, tile_count;
    struct Tile { int start, count; } tiles[MaxRouteSlots / 3];
};
static_assert(sizeof(RoutePlan) <= 32 * Hidden * sizeof(BF));

// One thread per expert. Atomic ranks can vary, but each route computes
// independently and scatters back to its original slot before reduction.
__device__ void histogram_plan(const Byte *ids, RoutePlan *plan, int n) {
    __shared__ int count[256], start[256], singles, tiles;
    int e = threadIdx.x;
    count[e] = 0;
    if (!e) singles = tiles = 0;
    __syncthreads();
    int rank[MaxRouteSlots / 256];
    for (int slot = e; slot < n; slot += 256)
        rank[slot / 256] = atomicAdd(&count[ids[slot]], 1);
    __syncthreads();
    int first = 0;
    for (int i = 0; i < e; ++i) first += count[i];
    start[e] = first;
    for (int i = 0; i + 3 <= count[e]; i += 8)
        plan->tiles[atomicAdd(&tiles, 1)] = {first + i, min(8, count[e] - i)};
    __syncthreads();
    for (int slot = e; slot < n; slot += 256) {
        int id = ids[slot], r = rank[slot / 256];
        plan->slots[start[id] + r] = slot;
        if (count[id] - r / 8 * 8 < 3)
            plan->singles[atomicAdd(&singles, 1)] = slot;
    }
    __syncthreads();
    if (!e) {
        plan->single_count = singles;
        plan->tile_count = tiles;
    }
}

extern "C" __global__ void q4_route_plan(const Byte *ids, RoutePlan *plan, int n) {
    if (n > 512) return histogram_plan(ids, plan, n);
    // Preserve independent 32-token groups for the two narrow schedules.
    int slot = threadIdx.x;
    __shared__ int keys[512], tiles, singles;
    keys[slot] = ids[slot];
    if (!slot) tiles = singles = 0;
    __syncthreads();
    int base = slot / 256 * 256;
    int first = base, rank = 0, size = 0;
    for (int i = base; i < base + 256; ++i) {
        first += keys[i] < keys[slot];
        bool same = keys[i] == keys[slot];
        rank += same && i < slot;
        size += same;
    }
    plan->slots[first + rank] = slot;
    // A final group of one or two routes is cheaper on the direct path.
    int start = rank / 8 * 8;
    if (size - start < 3)
        plan->singles[atomicAdd(&singles, 1)] = slot;
    else if (rank == start)
        plan->tiles[atomicAdd(&tiles, 1)] = {first + start, min(8, size - start)};
    __syncthreads();
    if (!slot) {
        plan->single_count = singles;
        plan->tile_count = tiles;
    }
}

__device__ void direct_gate(const Byte *gate_bank, const Byte *up_bank,
                            const Byte *ids, const Q8 *q, BF *act, int slot) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    int offset = ids[slot] * Matrix + i / 8 * IqTile;
    q += (slot / 8) * 64;
    float gate = prefill_project(gate_bank + offset, q, i % 8);
    float up = prefill_project(up_bank + offset, q, i % 8);
    if (threadIdx.x % 8 != 0) return;
    float sig = 1.f / (1.f + expf(-gate));
    act[slot * Inner + i] = __float2bfloat16_rn((gate * sig) * up);
}

extern "C" __global__ void q4_prefill_gate(const Byte *gate, const Byte *up, const Byte *ids,
                                           const Q8 *q, BF *act) {
    direct_gate(gate, up, ids, q, act, blockIdx.y);
}

extern "C" __global__ void q4_gate_singles(const Byte *gate, const Byte *up, const Byte *ids,
                                           const Q8 *q, BF *act, const RoutePlan *plan) {
    if (blockIdx.y < plan->single_count)
        direct_gate(gate, up, ids, q, act, plan->singles[blockIdx.y]);
}

__device__ void mma_s8_16x8x32(int (&dot)[4], const int (&a)[4], const int (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One warp covers 16 channels of one expert and eight routed tokens.
// MMA replaces only the integer dot, retaining all 64 ordered scale FMAs.
__device__ void grouped_project(const Byte *bank, const Q8 *q, float (&out)[4]) {
    int group = threadIdx.x % 32 / 4, p = threadIdx.x % 4;
    float acc[4] = {};
    // Eight groups share one IQ4_XS header. Both 136-byte blocks and
    // 36-byte Q8 groups preserve word alignment at every lane offset.
#pragma unroll 8
    for (int t = 0; t < 64; ++t) {
        int g = t % 8, a[4], b[2], dot[4];
        float scales[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Byte *w = bank + i * IqTile + group * 64 + t / 8 * 8;
            int lo = (w[4 + g / 2] >> (4 * (g % 2))) & 15;
            int hi = (w[2 + g / 4] >> (2 * (g % 4))) & 3;
            scales[i] = fp16(w) * ((lo | (hi << 4)) - 32);
            unsigned bytes;
            const Byte *v = iq4_codes(bank + i * IqTile, group, t);
            memcpy(&bytes, __builtin_assume_aligned(v + p * 4, 4), 4);
            a[i] = iq4_values(bytes);
            a[i + 2] = iq4_values(bytes >> 4);
            memcpy(&b[i], __builtin_assume_aligned(q[t].values + 16 * i + p * 4, 4), 4);
        }
        mma_s8_16x8x32(dot, a, b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __shfl_sync(0xffffffff, q[t].scale, (2 * p + j % 2) * 4);
            acc[j] = fmaf(scales[j / 2] * x, float(dot[j]), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = rounded(acc[j]);
}

extern "C" __global__ void q4_gate_tiles(const Byte *gate, const Byte *up, const Byte *ids,
                                         const Q8 *q, BF *act, const RoutePlan *plan) {
    if (blockIdx.y >= plan->tile_count) return;
    auto tile = plan->tiles[blockIdx.y];
    const int *slots = plan->slots + tile.start;
    int group = threadIdx.x % 32 / 4, p = threadIdx.x % 4;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    int offset = ids[slots[0]] * Matrix + first * 1088;
    q += slots[min(group, tile.count - 1)] / 8 * 64;
    float g[4], u[4];
    grouped_project(gate + offset, q, g);
    grouped_project(up + offset, q, u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = 2 * p + j % 2;
        if (row < tile.count) {
            float sig = 1.f / (1.f + expf(-g[j]));
            int channel = first + group + (j / 2) * 8;
            act[slots[row] * Inner + channel] = __float2bfloat16_rn((g[j] * sig) * u[j]);
        }
    }
}

// Adjacent Q4_K groups share the low and high nibbles of 32 bytes.
// A quartet reduces their integer dots and sums, then lane zero stores
// the result of the original ordered scale/minimum FMAs.
// Direct and tiled loads start at word-aligned bank and Q8 bases.
// The 16-byte headers, 32-byte code pairs and 36-byte Q8 stride preserve it.
__device__ void direct_down(const Byte *bank, const Byte *ids,
                            const Q8 *q, BF *result, int slot) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    bank += ids[slot] * Hidden * 288;
    q += slot * 16;
    float acc = 0;
    for (int t = 0; t < 16; t += 2) {
        const Byte *b = down_header(bank, row, t / 8);
        int sums[2] = {}, dots[2] = {};
#pragma unroll
        for (int i = (threadIdx.x % 4) * 4; i < 32; i += 16) {
            unsigned packed;
            const Byte *codes = down_codes(bank, row, t / 2, i / 16) + i % 16;
            memcpy(&packed, __builtin_assume_aligned(codes, 4), 4);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int values;
                memcpy(&values, __builtin_assume_aligned(q[t + j].values + i, 4), 4);
                int codes = (packed >> (4 * j)) & 0x0f0f0f0f;
                sums[j] = __dp4a(0x01010101, values, sums[j]);
                dots[j] = __dp4a(codes, values, dots[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int g = t % 8 + j;
            int sc = g < 4 ? b[4 + g] & 63 : (b[8 + g] & 15) | ((b[g] >> 6) << 4);
            int mn = g < 4 ? b[8 + g] & 63 : (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4);
            int sum = sums[j], dot = dots[j];
#pragma unroll
            for (int delta = 2; delta; delta /= 2) {
                sum += __shfl_down_sync(0xffffffff, sum, delta, 4);
                dot += __shfl_down_sync(0xffffffff, dot, delta, 4);
            }
            acc = fmaf(-q[t + j].scale * sum, fp16(b + 2) * mn, acc);
            acc = fmaf(float(dot), (fp16(b) * sc) * q[t + j].scale, acc);
        }
    }
    if (threadIdx.x % 4 == 0) result[slot * Hidden + row] = __float2bfloat16_rn(acc);
}

extern "C" __global__ void q4_prefill_down(const Byte *bank, const Byte *ids,
                                           const Q8 *q, BF *result) {
    direct_down(bank, ids, q, result, blockIdx.y);
}

extern "C" __global__ void q4_down_singles(const Byte *bank, const Byte *ids, const Q8 *q,
                                          BF *out, const RoutePlan *plan) {
    if (blockIdx.y < plan->single_count)
        direct_down(bank, ids, q, out, plan->singles[blockIdx.y]);
}

extern "C" __global__ void q4_down_tiles(const Byte *bank, const Byte *ids, const Q8 *q,
                                        BF *out, const RoutePlan *plan) {
    if (blockIdx.y >= plan->tile_count) return;
    auto tile = plan->tiles[blockIdx.y];
    const int *slots = plan->slots + tile.start;
    int group = threadIdx.x % 32 / 4, p = threadIdx.x % 4;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    bank += (ids[slots[0]] * Hidden + first) * 288;
    // Unlike gate/up, each rank has its own quantized activation row.
    q += slots[min(group, tile.count - 1)] * 16;
    float acc[4] = {};
    // Unroll the eight groups sharing one Q4_K header.
#pragma unroll 8
    for (int t = 0; t < 16; ++t) {
        int g = t % 8, a[4], b[2], dot[4], sum[4];
        float scale[2], offset[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Byte *w = down_header(bank, group + i * 8, t / 8);
            int sc = g < 4 ? w[4 + g] & 63 : (w[8 + g] & 15) | ((w[g] >> 6) << 4);
            int mn = g < 4 ? w[8 + g] & 63 : (w[8 + g] >> 4) | ((w[4 + g] >> 6) << 4);
            scale[i] = fp16(w) * sc;
            offset[i] = fp16(w + 2) * mn;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned packed;
                const Byte *codes = down_codes(bank, group + i * 8, t / 2, h) + p * 4;
                memcpy(&packed, __builtin_assume_aligned(codes, 4), 4);
                a[i + 2 * h] = (packed >> (4 * (g % 2))) & 0x0f0f0f0f;
            }
            memcpy(&b[i], __builtin_assume_aligned(q[t].values + 16 * i + p * 4, 4), 4);
        }
        constexpr int ones[4] = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
        mma_s8_16x8x32(dot, a, b);
        mma_s8_16x8x32(sum, ones, b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __shfl_sync(0xffffffff, q[t].scale, (2 * p + j % 2) * 4);
            acc[j] = fmaf(-x * sum[j], offset[j / 2], acc[j]);
            acc[j] = fmaf(float(dot[j]), scale[j / 2] * x, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = 2 * p + j % 2;
        int channel = first + group + (j / 2) * 8;
        if (row < tile.count) out[slots[row] * Hidden + channel] = __float2bfloat16_rn(acc[j]);
    }
}

extern "C" __global__ void q4_reduce(const BF *slots, const float *weights, int decode, BF *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    float sums[2] = {};
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        int slot = row * 8 + rank, part = decode ? rank % 2 : 0;
        float v = __bfloat162float(slots[slot * Hidden + i]);
        sums[part] += __fmul_rn(weights[slot], v);
    }
    out[row * Hidden + i] = __float2bfloat16_rn(sums[0] + sums[1]);
}
} // namespace qwen4
