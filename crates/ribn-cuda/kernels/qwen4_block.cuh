#pragma once
#include "qwen4_moe.cuh"

namespace qwen4 {
// A warp splits into groups of 32 / Width lanes, one per Q8 block.
template<int Width>
__device__ void quantize_group(float (&x)[Width], int index, Q8 *q) {
    static_assert(Width == 4 || Width == 8);
    float m = 0;
#pragma unroll
    for (int j = 0; j < Width; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    if constexpr (Width == 4) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
    if (!(index % 32)) q[index / 32].scale = m * (1.f / 127.f);
    float inv = m == 0 ? 0 : 127.f / m;
    int8_t bytes[Width];
#pragma unroll
    for (int j = 0; j < Width; ++j) bytes[j] = quantized_byte(x[j], m, inv);
    memcpy(q[index / 32].values + index % 32, bytes, Width);
}

// One CTA per branch. The standalone embedding normalization and fused
// residual normalization have different cross-warp reduction orders.
__device__ __forceinline__ void hc_norm(const BF *state, const float *weight, int fused, BF *out, Q8 *q) {
    __shared__ float sums[8];
    int tid = threadIdx.x, index = blockIdx.x * Hidden + tid * 8;
    float x[8], sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = __bfloat162float(state[index + j]);
        sum = fmaf(x[j], x[j], sum);
    }
    sum = warp_sum(sum);
    if (!(tid % 32)) sums[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        float total = 0;
        if (fused) {
            for (int j = 0; j < 8; j += 2) total += sums[j] + sums[j+1];
        } else {
            for (int d = 4; d; d >>= 1)
                for (int j = 0; j < d; ++j) sums[j] += sums[j+d];
            total = sums[0];
        }
        sums[0] = rsqrtf(total / Hidden + 1e-6f);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        BF y = __float2bfloat16_rn(x[j] * sums[0] * weight[index % 8192 + j]);
        out[index+j] = y;
        x[j] = float(y);
    }
    // PLE needs only BF16. For branch projections, each quartet
    // quantizes its 32 rounded values before they leave registers.
    if (!q) return;
    quantize_group(x, index, q);
}

extern "C" __global__ void q4_hc_norm(const BF *state, const float *weight, int fused, BF *out) {
    hc_norm(state, weight, fused, out, nullptr);
}

extern "C" __global__ void q4_hc_prepare(const BF *state, const float *weight, int fused, BF *out, Q8 *q) {
    hc_norm(state, weight, fused, out, q);
}

__device__ void hc_store(int i, float dot, BF *lo, float *inject) {
    float x = 0.25f * dot;
    float denom = 1.f + expf(-x);
    if (i < 256) lo[i] = __float2bfloat16_rn(x / denom);
    else inject[i - 256] = 2.f / denom;
}

// GDN rates: one half-warp per output, four groups per split.
__device__ float rate_split_dot(const Byte *bank, const Q8 *q) {
    int split = threadIdx.x % 16;
    float lanes[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int t = split * 4 + j;
        lanes[j] = packed_q8_accumulate(bank + t * 34, q[t], 0.f);
    }
    float sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    float partial = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        partial += __shfl_sync(0xffffffff, sum, split % 4 + 4 * k, 16);
    float p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        p[k] = __shfl_sync(0xffffffff, partial, k, 16);
    return rounded((p[0] + p[1]) + (p[2] + p[3]));
}

// One block per output. The 16 splits each have four ordered FMA
// chains. Parallelize the integer dot within a chain, not its FP32 sum.
extern "C" __global__ void q4_hc_down_split(const Byte *bank, const Q8 *q, BF *lo, float *inject) {
    int i = blockIdx.x, row = blockIdx.y;
    bank += i * 256 * 34;
    q += row * 256;
    int split = threadIdx.x / 16;
    float acc = 0;
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        int t = split * 16 + (threadIdx.x / 4) % 4 + j;
        const Byte *b = bank + t * 34;
        int dot = quartet_q8_dot(b, q[t]);
        acc = fmaf(fp16(b) * q[t].scale, float(dot), acc);
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    __shared__ float parts[16];
    if (!(threadIdx.x % 16)) parts[split] = acc;
    __syncthreads();
    if (!threadIdx.x) {
        float p[4] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j % 4] += parts[j];
        hc_store(i, rounded((p[0] + p[1]) + (p[2] + p[3])), lo + row * 256, inject + row * 4);
    }
}

// Unsplit rows use four ordered FP32 chains per output. Each quartet
// reduces only the integer dot, so the original FMA order is unchanged.
extern "C" __global__ void q4_hc_down(const Byte *bank, const Q8 *q, BF *lo, float *inject) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 16, row = blockIdx.y;
    if (i >= 260) return; // Two outputs per warp: only whole warps exit.
    int lane = threadIdx.x % 16;
    bank += i * 256 * 34;
    q += row * 256;
    float dot = unsplit_q8_dot<256>(bank, q);
    if (lane == 0) hc_store(i, dot, lo + row * 256, inject + row * 4);
}

// Four warps share a 16-row tile. Warp c preserves the ordered FP32
// chain for groups c, c+4, ... . Only the 32-byte integer dot uses MMA.
extern "C" __global__ void q4_hc_down_wide(const Byte *bank, const Q8 *q, BF *lo, float *inject,
                                          int rows) {
    constexpr int tiles = 2; // Two 16x8 products reuse the same activation fragment.
    __shared__ float parts[4][tiles][4][32];
    int chain = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, p = lane % 4;
    int base = blockIdx.y * 16, first = blockIdx.x * tiles * 8;
    // Clamp partial tiles for warp-wide MMA and shuffles. Only valid
    // coordinates reach the stores after the block barrier.
    float acc[tiles][4] = {};
#pragma unroll 4
    for (int t = chain; t < 256; t += 4) {
        int a[4];
        float scale[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q8 &x = q[min(base + group + 8 * i, rows - 1) * 256 + t];
            scale[i] = x.scale;
            memcpy(&a[i], x.values + p * 4, 4);
            memcpy(&a[i + 2], x.values + 16 + p * 4, 4);
        }
#pragma unroll
        for (int n = 0; n < tiles; ++n) {
            int channel = min(first + n * 8 + group, 259);
            const Byte *w = bank + (channel * 256 + t) * 34;
            int b[2], dot[4];
            memcpy(&b[0], __builtin_assume_aligned(w + 2 + p * 4, 2), 4);
            memcpy(&b[1], __builtin_assume_aligned(w + 18 + p * 4, 2), 4);
            mma_s8_16x8x32(dot, a, b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float ws = __shfl_sync(0xffffffff, fp16(w), (2 * p + j % 2) * 4);
                acc[n][j] = fmaf(ws * scale[j / 2], float(dot[j]), acc[n][j]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < tiles; ++n)
        for (int j = 0; j < 4; ++j) parts[chain][n][j][lane] = acc[n][j];
    __syncthreads();
    // Each warp now owns one accumulator index across all four chains.
    int j = chain, row = base + group + 8 * (j / 2);
#pragma unroll
    for (int n = 0; n < tiles; ++n) {
        int channel = first + n * 8 + 2 * p + j % 2;
        if (row < rows && channel < 260) {
            float sum = parts[0][n][j][lane];
#pragma unroll
            for (int c = 1; c < 4; ++c) sum += parts[c][n][j][lane];
            hc_store(channel, rounded(sum), lo + row * 256, inject + row * 4);
        }
    }
}

__device__ float half_round(float x) { return __half2float(__float2half_rn(x)); }

__device__ int q6_codes(const Byte *b, int g, int j) {
    // Q6_K blocks have a 210-byte stride, so even word offsets only
    // guarantee halfword alignment. Q8 activations retain word alignment.
    unsigned low, high;
    memcpy(&low, __builtin_assume_aligned(b + g / 4 * 64 + g % 2 * 32 + j, 2), 4);
    memcpy(&high, __builtin_assume_aligned(b + 128 + g / 4 * 32 + j, 2), 4);
    unsigned lo = (low >> (g / 2 % 2 * 4)) & 0x0f0f0f0fu;
    unsigned hi = (high >> (g % 4 * 2)) & 0x03030303u;
    // Subtract the bias per byte, without borrowing across codes.
    return __vsub4(lo | (hi << 4), 0x20202020u);
}

// Eight lanes per Q8 group. Reduce each 16-value half separately before
// applying its binary16-rounded scale in the original FP32 order.
__device__ float q6_accumulate(const Byte *b, const Q8 *q, int g, float acc) {
    int j = 4 * (threadIdx.x % 8), values;
    memcpy(&values, __builtin_assume_aligned(q[g].values + j, 4), 4);
    int dot = __dp4a(q6_codes(b, g, j), values, 0);
    dot += __shfl_xor_sync(0xffffffff, dot, 2);
    dot += __shfl_xor_sync(0xffffffff, dot, 1);
    int lo = __shfl_sync(0xffffffff, dot, 0, 8);
    int hi = __shfl_sync(0xffffffff, dot, 4, 8);
    float a = half_round(fp16(b + 208) * int8_t(b[192 + 2*g]));
    float c = half_round(fp16(b + 208) * int8_t(b[193 + 2*g]));
    return fmaf(q[g].scale, fmaf(a, float(lo), c * hi), acc);
}

// One warp per channel, eight lanes per branch. Keep the same
// (0 + 1) + (2 + 3) order as the multi-row MMA path.
extern "C" __global__ void q4_mix_one(const Byte *up, const Q8 *q, const BF *norm, BF *out) {
    int channel = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int index = (threadIdx.x % 32 / 8) * Hidden + channel;
    float acc = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) acc = q6_accumulate(up + index * 210, q, g, acc);
    float gate = 1.f / (1.f + expf(-rounded(acc)));
    float v = __fmul_rn(float(norm[index]), gate);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (!(threadIdx.x % 32)) out[channel] = __float2bfloat16_rn(v * 0.25f);
}

// A warp multiplies 16 tokens by the four branches of two channels.
// Each half-group has its own rounded scale, so use two independent
// integer MMAs and combine their dots in the original FP32 order.
extern "C" __global__ void q4_hc_mix(const Byte *up, const Q8 *q, const BF *norm, BF *out,
                                     int rows) {
    int group = threadIdx.x % 32 / 4, p = threadIdx.x % 4;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 2;
    int base = blockIdx.y * 16;
    // Each four-lane group loads one branch; adjacent lanes own
    // branches (0,1) and (2,3) of the same channel after MMA.
    const Byte *b = up + ((group % 4) * Hidden + first + group / 4) * 210;
    float acc[4] = {};
#pragma unroll 8
    for (int g = 0; g < 8; ++g) {
        int dots[2][4];
        float sc[2], xs[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int a[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Q8 &x = q[min(base + group + 8 * i, rows - 1) * 8 + g];
                memcpy(&a[i], __builtin_assume_aligned(x.values + h * 16 + p * 4, 4), 4);
                xs[i] = x.scale;
            }
            int codes = q6_codes(b, g, h * 16 + p * 4);
            sc[h] = half_round(fp16(b + 208) * int8_t(b[192 + 2 * g + h]));
            asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
                : "=r"(dots[h][0]), "=r"(dots[h][1]), "=r"(dots[h][2]), "=r"(dots[h][3])
                : "r"(a[0]), "r"(a[1]), "r"(codes));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int src = (2 * p + j % 2) * 4;
            float a = __shfl_sync(0xffffffff, sc[0], src);
            float c = __shfl_sync(0xffffffff, sc[1], src);
            acc[j] = fmaf(xs[j / 2], fmaf(a, float(dots[0][j]), c * dots[1][j]), acc[j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int row = base + group + 8 * i;
        // Whole four-lane groups share a row. Name both lanes of each pair.
        unsigned active = __ballot_sync(0xffffffff, row < rows);
        if (row >= rows) continue;
        int channel = first + p / 2;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int index = (row * 4 + p % 2 * 2 + j) * Hidden + channel;
            float gate = 1.f / (1.f + expf(-rounded(acc[2 * i + j])));
            v[j] = __fmul_rn(__bfloat162float(norm[index]), gate);
        }
        float pair = v[0] + v[1];
        float sum = pair + __shfl_xor_sync(active, pair, 1, 2);
        if (!(p % 2)) out[row * Hidden + channel] = __float2bfloat16_rn(sum * 0.25f);
    }
}

__device__ int q5_codes(const Byte *b, int g, int j) {
    unsigned low, high;
    memcpy(&low, b + 48 + 32 * (g / 2) + j, 4);
    memcpy(&high, b + 16 + j, 4);
    return ((low >> (4 * (g % 2))) & 0x0f0f0f0fu) | (((high >> g) & 0x01010101u) << 4);
}

__device__ void q5_scales(const Byte *w, int g, float &offset, float &scale) {
    int sc = g < 4 ? w[4 + g] & 63 : (w[8 + g] & 15) | ((w[g] >> 6) << 4);
    int mn = g < 4 ? w[8 + g] & 63 : (w[8 + g] >> 4) | ((w[4 + g] >> 6) << 4);
    offset = -half_round(fp16(w + 2) * mn);
    scale = half_round(fp16(w) * sc);
}

// A warp reads eight channels by four groups of 32 codes. Keep the
// low nibbles, fifth bits and rounded (offset, scale) pairs in separate
// planes so all four decode lanes can load their groups contiguously.
struct Q5Tile {
    uint4 low[32];
    unsigned high[32];
    __half2 coeff[32];
};
static_assert(sizeof(Q5Tile) == 768);

extern "C" __global__ void q4_pack_gdn(const Byte *src, Q5Tile *dst) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int row = k / 64, t = k % 64;
    const Byte *w = src + row * 1408 + (t / 8) * 176;
    Q5Tile &tile = dst[(row / 8) * 16 + t / 4];
    int lane = (row % 8) * 4 + t % 4;
    float offset, scale;
    q5_scales(w, t % 8, offset, scale);
    tile.coeff[lane] = __floats2half2_rn(offset, scale);
    unsigned low[4], high = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned a = q5_codes(w, t % 8, j * 4);
        unsigned b = q5_codes(w, t % 8, 16 + j * 4);
        low[j] = (a & 0x0f0f0f0f) | ((b & 0x0f0f0f0f) << 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            high |= ((a >> (8 * u + 4)) & 1) << (j * 4 + u);
            high |= ((b >> (8 * u + 4)) & 1) << (16 + j * 4 + u);
        }
    }
    tile.low[lane] = make_uint4(low[0], low[1], low[2], low[3]);
    tile.high[lane] = high;
}

// Spread four successive bits to bit 4 of four signed DP4A/MMA bytes.
__device__ unsigned q5_high(unsigned h) {
    return (((h & 15) * 0x00204081u) & 0x01010101u) << 4;
}

// For one token, four lanes own the four independent FMA chains.
// Avoid issuing a mostly empty tensor-core tile on every decode step.
extern "C" __global__ void q4_gdn_input_single(const Q5Tile *weights, const Q8 *q, BF *out) {
    int lane = threadIdx.x % 4;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    weights += (i / 8) * 16;
    int index = (i % 8) * 4 + lane;
    float acc = 0;
    for (int t = lane; t < 64; t += 4) {
        const Q5Tile &tile = weights[t / 4];
        uint4 v = tile.low[index];
        unsigned low[] = {v.x, v.y, v.z, v.w}, high = tile.high[index];
        float2 coeff = __half22float2(tile.coeff[index]);
        int dot = 0, sum = 0;
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            int values;
            memcpy(&values, q[t].values + j, 4);
            int codes = ((low[j / 4 % 4] >> (j / 16 * 4)) & 0x0f0f0f0f) | q5_high(high >> j);
            dot = __dp4a(codes, values, dot);
            sum = __dp4a(0x01010101, values, sum);
        }
        float offset = coeff.x, scale = coeff.y;
        float y = fmaf(offset, q[t].scale * sum, acc);
        acc = fmaf(scale * q[t].scale, float(dot), y);
    }
    float total = acc;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        total += __shfl_sync(0xffffffff, acc, j, 4);
    if (lane == 0) out[i] = __float2bfloat16_rn(total);
}

// One warp computes 16 tokens × 8 channels. A second MMA against ones
// supplies the activation sum for the Q5_K minimum correction.
extern "C" __global__ void q4_gdn_input(const Q5Tile *weights, const Q8 *q, BF *out, int rows) {
    int group = threadIdx.x % 32 / 4, p = threadIdx.x % 4;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 8;
    int base = blockIdx.y * 16;
    weights += (first / 8) * 16;
    float acc[4][4] = {};
#pragma unroll 4
    for (int t = 0; t < 64; ++t) {
        const Q5Tile &tile = weights[t / 4];
        int index = group * 4 + t % 4;
        unsigned low;
        memcpy(&low, reinterpret_cast<const Byte *>(&tile.low[index]) + 4 * p, 4);
        unsigned high = tile.high[index] >> (4 * p);
        int b[2] = {int((low & 0x0f0f0f0f) | q5_high(high)),
                    int(((low >> 4) & 0x0f0f0f0f) | q5_high(high >> 16))};
        float2 coeff = __half22float2(tile.coeff[index]);
        float offset = coeff.x, scale = coeff.y;
        int a[4], dot[4], sum[4];
        float xs[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // All lanes participate in MMA, including a partial last tile.
            const Q8 &x = q[min(base + group + 8 * i, rows - 1) * 64 + t];
            xs[i] = x.scale;
            memcpy(&a[i], x.values + 4 * p, 4);
            memcpy(&a[i + 2], x.values + 16 + 4 * p, 4);
        }
        constexpr int ones[2] = {0x01010101, 0x01010101};
        mma_s8_16x8x32(dot, a, b);
        mma_s8_16x8x32(sum, a, ones);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Each lane owns two adjacent channels in two rows eight apart.
            int src = (2 * p + j % 2) * 4;
            float off = __shfl_sync(0xffffffff, offset, src);
            float mul = __shfl_sync(0xffffffff, scale, src);
            float x = xs[j / 2];
            float y = fmaf(off, x * sum[j], acc[j][t % 4]);
            acc[j][t % 4] = fmaf(mul * x, float(dot[j]), y);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = base + group + 8 * (j / 2);
        int channel = first + 2 * p + j % 2;
        if (row < rows)
            out[row * 12288 + channel] = __float2bfloat16_rn(
                acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]);
    }
}

__device__ void gdn_rates(const Byte *bank, const Q8 *q, const float *bias,
                                        const float *rate, int split, float *g, float *beta) {
    // A half-warp per split projection, a quartet otherwise.
    int width = split ? 16 : 4, row = blockIdx.y;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    bank += i * 64 * 34;
    q += row * 64;
    float dot = split ? rate_split_dot(bank, q) : quartet_dot<64>(bank, q);
    if (threadIdx.x % width != 0) return;
    if (i < 32) {
        beta[row * 32 + i] = 1.f / (1.f + expf(-dot));
        return;
    }
    int h = i - 32;
    float a = dot + bias[h];
    g[row * 32 + h] = rate[h] * (a > 20.f ? a : log1pf(expf(a)));
}

extern "C" __global__ void q4_gdn_rates(const Byte *bank, const Q8 *q, const float *bias,
                                        const float *rate, int split, float *g, float *beta) {
    gdn_rates(bank, q, bias, rate, split, g, beta);
}

__device__ BF convolve(const float *filter, float a, float b, float c, float x) {
    float y = fmaf(filter[1], b, filter[0] * a);
    y = fmaf(filter[2], c, y);
    y = fmaf(filter[3], x, y);
    return __float2bfloat16_rn(y / (1.f + expf(-y)));
}

// Each thread owns the complete causal history of one raw QKV channel.
extern "C" __global__ void q4_conv(const BF *input, const float *filter, int rows,
                                   float *history, BF *conv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = history[i], b = history[8192+i], c = history[16384+i];
    filter += 4 * i;
    for (int t = 0; t < rows; ++t) {
        float x = __bfloat162float(input[t * 12288 + i]);
        conv[t * 8192 + i] = convolve(filter, a, b, c, x);
        a = b; b = c; c = x;
    }
    history[i] = a; history[8192+i] = b; history[16384+i] = c;
}

__device__ float dot128(const float *x, const float *y) {
    float v = 0;
#pragma unroll
    for (int j = 3; j >= 0; --j) v = fmaf(x[j], y[j], v);
    return __shfl_sync(0xffffffff, warp_sum(v), 0);
}

__device__ void normalize_qk(float (&x)[4], int head, float *qk) {
    float scale = rsqrtf(dot128(x,x) + 1e-6f) * (head < 16 ? 0.088388346f : 1.f);
    for (int j = 0; j < 4; ++j) qk[j] = x[j] * scale;
}

// One-row decode has no time loop. The first 32 warps project rates;
// each remaining warp convolves one head and normalizes Q/K in registers.
extern "C" __global__ void q4_gdn_prepare(const Byte *bank, const Q8 *q, const float *bias,
                                          const float *rate, float *g, float *beta,
                                          const BF *input, const float *filter, float *history,
                                          BF *conv, float *qk) {
    if (blockIdx.x < 32) {
        gdn_rates(bank, q, bias, rate, 1, g, beta);
        return;
    }
    int head = blockIdx.x - 32, base = head * 128 + threadIdx.x * 4;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = base + j;
        float a = history[i], b = history[8192+i], c = history[16384+i];
        float v = float(input[i]);
        BF y = convolve(filter + 4*i, a, b, c, v);
        conv[i] = y;
        x[j] = float(y);
        history[i] = b; history[8192+i] = c; history[16384+i] = v;
    }
    if (head < 32) normalize_qk(x, head, qk + base);
}

extern "C" __global__ void q4_gdn_qk(const BF *conv, float *qk) {
    int head = blockIdx.x, base = blockIdx.y * 8192 + head * 128 + threadIdx.x * 4;
    float x[4];
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(conv[base + j]);
    normalize_qk(x, head, qk + blockIdx.y * 4096 + head * 128 + threadIdx.x * 4);
}

// One warp per value channel owns a full row of the FP32 [value,key] carry.
extern "C" __global__ void q4_gdn_step(const float *qk, const BF *conv, const float *g,
                                       const float *beta, float *carry, BF *core) {
    int h = blockIdx.x / 128, offset = threadIdx.x * 4;
    float *dst = carry + blockIdx.x * 128 + offset;
    const float *query = qk + (h % 16) * 128 + offset, *key = query + 2048;
    float decay = expf(g[h]), x[4];
    for (int j = 0; j < 4; ++j) x[j] = dst[j] * decay;
    float delta = beta[h] * (__bfloat162float(conv[4096 + blockIdx.x]) - dot128(x,key));
    for (int j = 0; j < 4; ++j) dst[j] = x[j] = fmaf(key[j], delta, x[j]);
    float y = dot128(x,query);
    if (!threadIdx.x) core[blockIdx.x] = __float2bfloat16_rn(y);
}

extern "C" __global__ void q4_gdn_gate(const BF *core, const BF *input, const float *norm, BF *heads, Q8 *q) {
    int i = blockIdx.x * 128 + threadIdx.x * 4, index = blockIdx.y * 4096 + i;
    float x[4];
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(core[index + j]);
    float inv = rsqrtf(dot128(x,x) / 128.f + 1e-6f);
    for (int j = 0; j < 4; ++j) {
        float z = __bfloat162float(input[blockIdx.y * 12288 + 8192 + i + j]);
        float gate = 1.f / (1.f + expf(-z));
        heads[index+j] = __float2bfloat16_rn(x[j] * inv * norm[i % 128 + j] * gate);
        x[j] = float(heads[index+j]);
    }
    if (gridDim.y < 64) quantize_group(x, index, q);
}

// One warp computes 16 output channels by eight tokens. Each signed
// MMA covers exactly one Q8 group; never combine groups before scaling.
// Lane 4*g+p owns channels g and g+8, tokens 2*p and 2*p+1.
template<int Groups>
__device__ void q8_prefill_tile(const Byte *bank, const Q8 *input, int rows, float (&out)[4]) {
    int g = threadIdx.x / 4, p = threadIdx.x % 4;
    // Replicate a valid row for tail lanes: every lane must execute MMA.
    const Q8 *q = input + min(int(blockIdx.y) * 8 + g, rows - 1) * Groups;
    float acc[4][4] = {};
#pragma unroll 4
    for (int t = 0; t < Groups; ++t) {
        int a[4], b[2], dot[4];
        float scales[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Byte *w = bank + ((g + 8 * i) * Groups + t) * 34;
            scales[i] = fp16(w);
            // The two-byte weight scale leaves alternate blocks unaligned.
            memcpy(&a[i], w + 2 + p * 4, 4);
            memcpy(&a[i + 2], w + 18 + p * 4, 4);
            memcpy(&b[i], q[t].values + i * 16 + p * 4, 4);
        }
        mma_s8_16x8x32(dot, a, b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __shfl_sync(0xffffffff, q[t].scale, (2 * p + j % 2) * 4);
            acc[j][t % 4] = fmaf(scales[j / 2] * x, float(dot[j]), acc[j][t % 4]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = rounded(acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]);
}

__device__ void store_output(int row, int i, float v, const float *inject, BF *projection,
                             BF *state) {
    projection[row * Hidden + i] = __float2bfloat16_rn(v);
    for (int b = 0; b < 4; ++b) {
        int j = (row * 4 + b) * Hidden + i;
        state[j] = __float2bfloat16_rn(fmaf(inject[row * 4 + b], v, __bfloat162float(state[j])));
    }
}

extern "C" __global__ void q4_output_prefill(const Byte *bank, const Q8 *q, int rows,
                                             const float *inject, BF *projection, BF *state) {
    int first = blockIdx.x * 16;
    float v[4];
    q8_prefill_tile<128>(bank + first * 128 * 34, q, rows, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = blockIdx.y * 8 + threadIdx.x % 4 * 2 + j % 2;
        int i = first + threadIdx.x / 4 + j / 2 * 8;
        if (row < rows) store_output(row, i, v[j], inject, projection, state);
    }
}

extern "C" __global__ void q4_gdn_output(const Byte *bank, const Q8 *q,
                                         const float *inject, BF *projection, BF *state) {
    // One warp per output. Each half-warp computes four ordered chains
    // of 16 Q8 groups, sharing each integer dot across four lanes.
    int row = blockIdx.y, lane = threadIdx.x % 32;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    bank += i * 128 * 34;
    q += row * 128;
    float acc = 0;
#pragma unroll 4
    for (int j = 0; j < 64; j += 4) {
        int t = (lane / 16) * 64 + (lane / 4) % 4 + j;
        const Byte *b = bank + t * 34;
        acc = fmaf(fp16(b) * q[t].scale, float(quartet_q8_dot(b, q[t])), acc);
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    if (!lane) store_output(row, i, rounded(acc), inject, projection, state);
}
// The final mixer has no injection logits and its Q8 up projection
// accumulates eight groups in order, unlike split Q8 block projections.
extern "C" __global__ void q4_head_mix(const Byte *up, const Q8 *q, const BF *norm, BF *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v[4];
    for (int b = 0; b < 4; ++b) {
        int j = b * Hidden + i;
        float acc = 0;
        for (int g = 0; g < 8; ++g) {
            const Byte *w = up + (j * 8 + g) * 34;
            int dot = 0;
#pragma unroll
            for (int t = 0; t < 32; ++t)
                dot += int8_t(w[2 + t]) * q[g].values[t];
            acc = fmaf(q[g].scale * fp16(w), float(dot), acc);
        }
        float gate = 1.f / (1.f + expf(-rounded(acc)));
        v[b] = __fmul_rn(__bfloat162float(norm[j]), gate);
    }
    out[i] = __float2bfloat16_rn(((v[0] + v[1]) + (v[2] + v[3])) * 0.25f);
}

// Four interleaved partials per vocabulary row. Add in lane order before
// rounding to BF16 and widening to the public FP32 score representation.
extern "C" __global__ void q4_vocab(const Byte *weights, const Q8 *q, float *out) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32, chain = lane / 8;
    float acc = 0;
    for (int k = 0; k < 8; ++k) {
        const Byte *w = weights + (row * 8 + k) * 210;
        acc = q6_accumulate(w, q + 8*k, chain, acc);
        acc = q6_accumulate(w, q + 8*k, chain + 4, acc);
    }
    float total = acc;
    for (int i = 1; i < 4; ++i)
        total += __shfl_sync(0xffffffff, acc, i * 8);
    if (!lane) out[row] = rounded(total);
}
// One block per emitting lane. Reject the whole row on any nonfinite
// score, even one that could not win. Ascending scans keep the first tie.
extern "C" __global__ void __launch_bounds__(1024)
q4_greedy(const float *scores, unsigned n, unsigned *out) {
    __shared__ float maxima[1024];
    __shared__ unsigned ids[1024];
    unsigned lane = threadIdx.x;
    float best = -INFINITY;
    unsigned id = n;
    bool invalid = false;
#pragma unroll 4
    for (unsigned i = lane; i < n; i += blockDim.x) {
        float v = scores[i];
        invalid |= !isfinite(v);
        if (v > best) { best = v; id = i; }
    }
    if (__syncthreads_or(invalid)) {
        if (!lane) *out = n;
        return;
    }
    maxima[lane] = best;
    ids[lane] = id;
    __syncthreads();
    for (unsigned d = blockDim.x / 2; d; d >>= 1) {
        if (lane < d) {
            float v = maxima[lane + d];
            unsigned other = ids[lane + d];
            if (v > best || (v == best && other < id)) {
                maxima[lane] = best = v;
                ids[lane] = id = other;
            }
        }
        __syncthreads();
    }
    if (!lane) *out = id;
}
} // namespace qwen4
