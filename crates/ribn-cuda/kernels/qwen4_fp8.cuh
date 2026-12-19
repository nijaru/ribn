#pragma once
#include "qwen4_block.cuh"

namespace qwen4 {
// One CTA per row. Keep the expanded row in registers through the peak
// reduction, not a full-sized dequantized copy of each projection.
enum class Source { Activation, Q8Block, GdnTile };

template<int K, Source Kind>
__device__ void encode_row(const Byte *src, Byte *dst, float *scales) {
    int i = blockIdx.x, lane = threadIdx.x;
    float values[K / 256];
    if constexpr (Kind == Source::GdnTile) {
        static_assert(K == 2048);
        int t = lane / 4, p = lane % 4;
        const Q5Tile &tile = reinterpret_cast<const Q5Tile *>(src)[i / 8 * 16 + t / 4];
        int index = i % 8 * 4 + t % 4;
        unsigned low;
        memcpy(&low, reinterpret_cast<const Byte *>(&tile.low[index]) + 4 * p, 4);
        unsigned high = tile.high[index] >> (4 * p);
        float2 coeff = __half22float2(tile.coeff[index]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int bit = (high >> (j % 4 + 16 * (j / 4))) & 1;
            int code = ((low >> (8 * (j % 4) + 4 * (j / 4))) & 15) | (bit << 4);
            values[j] = fmaf(coeff.y, float(code), coeff.x);
        }
    } else {
#pragma unroll
        for (int j = 0; j < K / 256; ++j) {
            int idx = i * K + j * 256 + lane;
            if constexpr (Kind == Source::Q8Block) {
                const Byte *w = src + idx / 32 * 34;
                values[j] = fp16(w) * float(static_cast<signed char>(w[2 + idx % 32]));
            } else {
                values[j] = __bfloat162float(reinterpret_cast<const BF *>(src)[idx]);
            }
        }
    }
    float peak = 0;
#pragma unroll
    for (float x : values) peak = fmaxf(peak, fabsf(x));
    __shared__ float parts[8];
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (lane % 32 == 0) parts[lane / 32] = peak;
    __syncthreads();
    peak = parts[lane % 8];
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!lane) scales[i] = peak * (1.f / 448.f);
    float inv = peak ? 448.f / peak : 0.f;
#pragma unroll
    for (int j = 0; j < K / 256; ++j) {
        int col = Kind == Source::GdnTile ? lane / 4 * 32 + 4 * (lane % 4) + j % 4 + 16 * (j / 4)
                                         : j * 256 + lane;
        dst[i * K + col] = __nv_cvt_float_to_fp8(values[j] * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

template<Source Kind>
__device__ void encode_dense(const Byte *src, Byte *dst, float *scales, int k) {
    if (k == 512) encode_row<512, Kind>(src, dst, scales);
    else if (k == 2048) encode_row<2048, Kind>(src, dst, scales);
    else encode_row<4096, Kind>(src, dst, scales);
}

extern "C" __global__ void q4_fp8_input(const Byte *x, Byte *dst, float *scales, int k) {
    encode_dense<Source::Activation>(x, dst, scales, k);
}
extern "C" __global__ void q4_fp8_weight(const Byte *w, Byte *dst, float *scales, int k) {
    encode_dense<Source::Q8Block>(w, dst, scales, k);
}
extern "C" __global__ void q4_fp8_gdn(const Byte *w, Byte *dst, float *scales, int) {
    encode_row<2048, Source::GdnTile>(w, dst, scales);
}
extern "C" __global__ void q4_fp8_scale(BF *out, const float *cols, const float *rows, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    out[j] = __float2bfloat16_rn(__bfloat162float(out[j]) * (cols[j % n] * rows[j / n]));
}
extern "C" __global__ void q4_fp8_rates(const BF *ba, const float *bias, const float *rate,
                                       float *g, float *beta) {
    int i = threadIdx.x, row = blockIdx.x;
    float b = __bfloat162float(ba[row * 64 + i]);
    float a = __bfloat162float(ba[row * 64 + i + 32]) + bias[i];
    beta[row * 32 + i] = 1.f / (1.f + expf(-b));
    g[row * 32 + i] = rate[i] * (a > 20.f ? a : log1pf(expf(a)));
}
extern "C" __global__ void q4_fp8_gate(BF *gate, const BF *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float g = __bfloat162float(gate[i]);
    gate[i] = __float2bfloat16_rn((g / (1.f + expf(-g))) * __bfloat162float(up[i]));
}
extern "C" __global__ void q4_fp8_inject(const BF *projection, const float *inject, BF *state) {
    int i = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    float v = __bfloat162float(projection[row * Hidden + i]);
    for (int b = row * 4; b < row * 4 + 4; ++b) {
        int j = b * Hidden + i;
        state[j] = __float2bfloat16_rn(fmaf(inject[b], v, __bfloat162float(state[j])));
    }
}
} // namespace qwen4
