#pragma once
#include "qwen4_block.cuh"

namespace qwen4 {
// A warp computes a 16x16 product. Each input is split into a rounded
// half plus its rounded residual. Keep the MMA order across K tiles.
struct Product {
    float out[256];
};

__device__ unsigned scan_pair(half a, half b) {
    return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b)) << 16);
}

__device__ void split_pair(float a, float b, unsigned &hi, unsigned &lo) {
    half x = __float2half_rn(a), y = __float2half_rn(b);
    hi = scan_pair(x, y);
    lo = scan_pair(__float2half_rn(a - __half2float(x)), __float2half_rn(b - __half2float(y)));
}

__device__ void scan_mma(float *acc, const unsigned *a, const unsigned *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template<int width, class Left, class Right>
__device__ void product(Product &p, Left left, Right right) {
    // Each lane supplies a K pair for rows (or columns) r and r+8.
    // A registers are K-major; each B pair serves one eight-column MMA.
    int row = threadIdx.x / 4, pair = threadIdx.x % 4 * 2;
    float acc[2][4] = {};
    for (int start = 0; start < width; start += 16) {
        unsigned ah[4], al[4], bh[2][2], bl[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int r = row + i * 8, k = start + pair + j * 8;
                split_pair(left(r, k), left(r, k + 1), ah[j * 2 + i], al[j * 2 + i]);
                split_pair(right(r, k), right(r, k + 1), bh[i][j], bl[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            scan_mma(acc[i], al, bh[i]);
            scan_mma(acc[i], ah, bl[i]);
            scan_mma(acc[i], ah, bh[i]);
        }
    }
    // The previous product may still be read by other lanes.
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            p.out[(row + j / 2 * 8) * 16 + i * 8 + pair + j % 2] = acc[i][j];
    __syncwarp();
}

constexpr float KeyScale = 16384.f, QueryScale = 131072.f;
// Two time matrices, the inclusive prefix decay and the final-row decay.
struct Scan {
    float inverse[1024], readout[1024], prefix[32], tail[32];
};
static_assert(sizeof(Scan) == 2112 * sizeof(float));

// One warp per head. The normalized Q/K have already been scaled for
// decode; powers of two change only their exponent before FP16 splitting.
extern "C" __global__ void q4_scan_prepare(const float *qk, const float *g, const float *beta,
                                           int rows, Scan *scratch) {
    int start = blockIdx.y * 32;
    int n = min(32, rows - start);
    __shared__ Product p;
    __shared__ float prefix[32], factors[1024];
    int h = blockIdx.x, lane = threadIdx.x;
    Scan &s = scratch[blockIdx.y * 32 + h];
    qk += start * 4096 + (h % 16) * 128;
    float sum = lane < n ? g[(start + lane) * 32 + h] : 0.f;
    for (int d = 1; d < 32; d *= 2) {
        float prev = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += prev;
    }
    prefix[lane] = sum;
    __syncwarp();
    s.prefix[lane] = lane < n ? expf(sum) : 0.f;
    s.tail[lane] = lane < n ? expf(prefix[n-1] - sum) : 0.f;
    for (int r = 0; r < 32; r += 16) {
        for (int c = 0; c < 32; c += 16) {
            for (int which = 0; which < 2; ++which) {
                product<128>(p, [=](int i, int k) {
                    return r+i < n ? qk[(r+i)*4096 + which*2048 + k] * (which ? KeyScale : QueryScale) : 0.f;
                }, [=](int j, int k) {
                    return c+j < n ? qk[(c+j)*4096 + 2048 + k] * KeyScale : 0.f;
                });
                for (int i = lane; i < 256; i += 32) {
                    int t = r + i/16, j = c + i%16, idx = t*32+j;
                    float decay = t < n && j <= t ? expf(prefix[t] - prefix[j]) : 0.f;
                    if (which) {
                        factors[idx] = t < n && j < t ? beta[(start+t)*32+h] * decay *
                            (p.out[i] / (KeyScale * KeyScale)) : 0.f;
                    } else s.readout[idx] = decay * (p.out[i] / (QueryScale * KeyScale));
                }
            }
        }
    }
    __syncwarp();
    // Each lane solves one column of the unit lower triangular system.
    for (int t = 0; t < 32; ++t) {
        float v = t == lane && t < n ? 1.f : 0.f;
        for (int j = lane; j < t && t < n; ++j)
            v = fmaf(-factors[t*32+j], s.inverse[j*32+lane], v);
        s.inverse[t*32+lane] = v;
    }
}

__device__ float tile_scale(const float *data, int width, int stride, int rows) {
    float peak = 0;
    for (int i = threadIdx.x; i < rows * width; i += 32)
        peak = fmaxf(peak, fabsf(data[(i / width)*stride + i%width]));
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    int shift = 14 - ((__float_as_int(peak) >> 23) - 127);
    return peak <= 1e-30f ? 1.f : __int_as_float((127 + max(-110, min(110, shift))) << 23);
}

__device__ void time_mix(Product &p, const float *x, const float *matrix, float *dst) {
    float a = tile_scale(x,32,32,16), b = tile_scale(matrix,32,32,32);
    for (int c = 0; c < 32; c += 16) {
        product<32>(p, [=](int i, int k) { return x[i*32+k]*a; },
                       [=](int j, int k) { return matrix[(c+j)*32+k]*b; });
        for (int i = threadIdx.x; i < 256; i += 32)
            dst[(i/16)*32+c+i%16] = p.out[i] * ((1.f/a)*(1.f/b));
    }
    __syncwarp();
}

// One warp per 16 value channels. Each warp reads and updates only its own
// carry rows, including when the tile is a tail or starts a subsequent call.
__device__ void apply_tile(const Scan *scratch, const float *qk, const BF *conv,
                           const float *beta, int start, int n, float *carry, BF *core) {
    __shared__ Product p;
    __shared__ float values[512], prior[512], updates[512];
    int h = blockIdx.x / 8, base = blockIdx.x * 16, lane = threadIdx.x;
    const Scan &s = scratch[h];
    qk += start * 4096 + (h % 16) * 128;
    for (int i = lane; i < 512; i += 32) values[i] = prior[i] = 0.f;
    __syncwarp();
    for (int k0 = 0; k0 < 128; k0 += 64) {
        float factor = tile_scale(carry+k0,64,128,16);
        for (int which = 0; which < 2; ++which) {
            float gain = which ? QueryScale : KeyScale;
            float *dst = which ? prior : values;
            for (int c = 0; c < n; c += 16) {
                product<64>(p, [=](int i, int k) { return carry[i*128+k0+k]*factor; },
                    [=](int j, int k) { return c+j < n ? qk[(c+j)*4096 + (which ? 0 : 2048) + k0+k]*gain : 0.f; });
                for (int i = lane; i < 256; i += 32)
                    dst[(i/16)*32+c+i%16] += p.out[i] * ((1.f/factor)/gain);
            }
        }
    }
    __syncwarp();
    if (lane < n) {
        int t = start + lane;
        for (int i = 0; i < 16; ++i) {
            float v = __bfloat162float(conv[t*8192 + 4096 + base + i]);
            values[i*32+lane] = beta[t*32+h] * fmaf(-s.prefix[lane], values[i*32+lane], v);
        }
    }
    __syncwarp();
    time_mix(p,values,s.inverse,updates);
    time_mix(p,updates,s.readout,values);
    for (int i = 0; i < 16; ++i) {
        int j = i*32+lane;
        if (lane < n) core[(start+lane)*4096 + base+i] = __float2bfloat16_rn(
            values[j] + __fmul_rn(s.prefix[lane],prior[j]));
        updates[j] *= s.tail[lane];
    }
    __syncwarp();
    float factor = tile_scale(updates,32,32,16);
    float *delta = updates;
    for (int c = 0; c < 128; c += 16) {
        product<32>(p, [=](int i, int t) { return delta[i*32+t]*factor; },
            [=](int j, int t) { return t < n ? qk[t*4096+2048+c+j]*KeyScale : 0.f; });
        for (int i = lane; i < 256; i += 32) {
            int j = (i/16)*128+c+i%16;
            carry[j] = fmaf(p.out[i], (1.f/factor)/KeyScale, carry[j] * s.prefix[n-1]);
        }
    }
}

extern "C" __global__ void q4_scan_apply(const Scan *scratch, const float *qk, const BF *conv,
                                         const float *beta, int rows, float *carry, BF *core) {
    // This warp owns the same 16 value channels for all time tiles.
    carry += blockIdx.x * 16 * 128;
    __shared__ float state[16 * 128];
    for (int i = threadIdx.x; i < 16 * 128; i += 32) state[i] = carry[i];
    __syncwarp();
    for (int start = 0; start < rows; start += 32) {
        // Each 32-row tile has 32 head records, so its offset equals start.
        apply_tile(scratch + start, qk, conv, beta, start, min(rows - start, 32), state, core);
        __syncwarp();
    }
    for (int i = threadIdx.x; i < 16 * 128; i += 32) carry[i] = state[i];
}
} // namespace qwen4
