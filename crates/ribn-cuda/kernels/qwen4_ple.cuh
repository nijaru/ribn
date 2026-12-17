#pragma once
#include "qwen4_block.cuh"

namespace qwen4 {
// The host transfers one token row, not four identical branch copies.
extern "C" __global__ void q4_embed(const BF *input, BF *state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    BF x = input[blockIdx.y * Hidden + i];
    for (int b = 0; b < 4; ++b) state[(blockIdx.y * 4 + b) * Hidden + i] = x;
}

// Row-scaled signed codes for short projections. Long prefill multiplies
// BF16-rounded expansions of the same codes, not the original GGUF rows.
extern "C" __global__ void q4_int8_pack(const BF *source, int8_t *codes, float *scales, BF *expanded) {
    int row = blockIdx.x, lane = threadIdx.x, base = row * Hidden;
    float peak = 0;
    for (int i = lane; i < Hidden; i += 32)
        peak = fmaxf(peak, fabsf(__bfloat162float(source[base+i])));
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float scale = peak / 127.f;
    if (!lane) scales[row] = scale;
    for (int i = lane; i < Hidden; i += 32) {
        float x = __bfloat162float(source[base+i]);
        int code = scale > 0 ? __float2int_rn(x / scale) : 0;
        codes[base+i] = code;
        if (expanded) expanded[base+i] = __float2bfloat16_rn(code * scale);
    }
}

// Short prefill accumulates four contiguous 512-channel dot products.
// Within each 64-channel stripe, four lanes contribute four values each
// from their own 16-channel slice to each BF16 tensor-core instruction.
__device__ void int8_prefill(const int8_t *codes, const float *scales, const BF *input, BF *output,
                             int rows) {
    __shared__ float partial[4][8][16];
    int split = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, col = lane % 4;
    int first = blockIdx.x * 16;
    float acc[4] = {};
    for (int stripe = 0; stripe < 512; stripe += 64) {
#pragma unroll
        for (int step = 0; step < 16; step += 4) {
            int k = split * 512 + stripe + col * 16 + step;
            auto pack = [](BF a, BF b) {
                return unsigned(__bfloat16_as_ushort(a)) |
                       (unsigned(__bfloat16_as_ushort(b)) << 16);
            };
            auto weight = [&](int c, int i) {
                const auto *p = codes + (first + c) * Hidden + k + i;
                return pack(BF(float(p[0])), BF(float(p[1])));
            };
            const BF *x = input + (r < rows ? r : 0) * Hidden + k;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(weight(r, 0)), "r"(weight(r + 8, 0)), "r"(weight(r, 2)),
                  "r"(weight(r + 8, 2)), "r"(pack(x[0], x[1])), "r"(pack(x[2], x[3])));
        }
    }
    for (int i = 0; i < 4; ++i) partial[split][col * 2 + i % 2][r + i / 2 * 8] = acc[i];
    __syncthreads();
    int row = threadIdx.x / 16, c = threadIdx.x % 16;
    if (row < rows) {
        float total = 0;
        for (int i = 0; i < 4; ++i) total += partial[i][row][c];
        output[row * gridDim.x * 16 + first + c] = BF(total * scales[first + c]);
    }
}

extern "C" __global__ void q4_int8_project(const int8_t *codes, const float *scales,
                                           const BF *input, BF *output, int rows) {
    if (blockDim.x == 128) return int8_prefill(codes, scales, input, output, rows);
    int channel = blockIdx.x, row = blockIdx.y;
    float sum = 0;
    for (int base = threadIdx.x * 16; base < Hidden; base += 256) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = base + j;
            sum = fmaf(float(codes[channel * Hidden + i]),
                       __bfloat162float(input[row * Hidden + i]), sum);
            sum = fmaf(float(codes[channel * Hidden + i + 8]),
                       __bfloat162float(input[row * Hidden + i + 8]), sum);
        }
    }
    for (int d = 8; d; d >>= 1) sum += __shfl_down_sync(0xffff, sum, d, 16);
    if (!threadIdx.x)
        output[row * gridDim.x + channel] = __float2bfloat16_rn(sum * scales[channel]);
}

extern "C" __global__ void q4_ple_gate(const BF *key, const BF *query, const BF *value, BF *gated) {
    __shared__ float sums[8];
    int tid = threadIdx.x, base = blockIdx.x * Hidden;
    float dot = 0;
    for (int i = tid; i < Hidden; i += 256)
        dot = fmaf(__bfloat162float(key[base+i]), __bfloat162float(query[base+i]), dot);
    dot = warp_sum(dot);
    if (!(tid % 32)) sums[tid/32] = dot;
    __syncthreads();
    if (!tid) {
        for (int d = 4; d; d >>= 1)
            for (int j = 0; j < d; ++j) sums[j] += sums[j+d];
        float score = sums[0] * (1.f / sqrtf(float(Hidden)));
        float logit = score == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
        sums[0] = 1.f / (1.f + expf(-logit));
    }
    __syncthreads();
    for (int i = tid; i < Hidden; i += 256)
        gated[base+i] = __float2bfloat16_rn(sums[0] * __bfloat162float(value[(blockIdx.x/4)*Hidden+i]));
}

// Four taps, dilation three. The n-gram boundary resets only the host
// suffix, never this convolution. Persist the nine newest normalized rows.
extern "C" __global__ void q4_ple_update(const half *filter, const BF *gated, const BF *norm,
                                         int rows, float *history, BF *state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float prior[9], w[4];
    for (int j = 0; j < 4; ++j) w[j] = __half2float(filter[4*i+j]);
    for (int j = 0; j < 9; ++j) prior[j] = history[8192*j+i];
    for (int t = 0; t < rows; ++t) {
        int j = t*8192+i;
        float x = __bfloat162float(norm[j]);
        float y = fmaf(w[1],prior[3],w[0]*prior[0]);
        y = fmaf(w[3],x,fmaf(w[2],prior[6],y));
        float v = __bfloat162float(state[j]) + __bfloat162float(gated[j]);
        state[j] = __float2bfloat16_rn(v + y / (1.f + expf(-y)));
        for (int k = 0; k < 8; ++k) prior[k] = prior[k+1];
        prior[8] = x;
    }
    for (int j = 0; j < 9; ++j) history[8192*j+i] = prior[j];
}
} // namespace qwen4
