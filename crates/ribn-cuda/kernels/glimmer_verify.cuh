// Experimental resident layout for DFlash verification. Four neighboring
// Q4_K blocks across output columns still occupy exactly 4 * 144 bytes.
// The header plane holds four 16-byte records per quartet. Record h holds
// column h's original d/m, then groups 2h and 2h+1 for ALL four columns
// (four 6-bit factors per column). Payload words are interleaved by column.
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>

extern "C" __global__ void glimmer_pack4(const unsigned char *src, unsigned char *dst,
                                         unsigned blocks, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned col = i / blocks, c = col % 4;
    const unsigned quartet = (col / 4) * blocks + i % blocks;
    const unsigned char *b = src + i * 144;
    unsigned char *header = dst + quartet * 64;
    *reinterpret_cast<unsigned *>(header + 16*c) = *reinterpret_cast<const unsigned *>(b);
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
        unsigned v = 0;
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const float2 f = glimmer_factors(b, 2*h+j, 1.f, 1.f);
            v |= (unsigned(f.x) | (unsigned(f.y) << 6)) << (12*j);
        }
        unsigned char *p = header + 16*h + 4 + 3*c;
        p[0] = v;
        p[1] = v >> 8;
        p[2] = v >> 16;
    }
    unsigned *payload = reinterpret_cast<unsigned *>(dst + count * 16);
    for (unsigned j = 0; j < 32; ++j)
        payload[(quartet*32+j)*4+c] = reinterpret_cast<const unsigned *>(b+16)[j];
}

static __device__ __forceinline__ unsigned glimmer_codes(uint4 h, unsigned c) {
    if (c == 0) return h.y;
    if (c == 1) return __funnelshift_r(h.y, h.z, 24);
    if (c == 2) return __funnelshift_r(h.z, h.w, 16);
    return h.w >> 8;
}

static __device__ __forceinline__ float2 glimmer_factors4(unsigned dm, unsigned codes, unsigned j) {
    const float d = __half2float(__ushort_as_half(dm & 65535));
    const float m = __half2float(__ushort_as_half(dm >> 16));
    return make_float2(d * ((codes >> (12 * j)) & 63), m * ((codes >> (12 * j + 6)) & 63));
}

static __device__ __forceinline__ float4 glimmer_values(unsigned dm, unsigned codes,
                                                         unsigned bytes, unsigned j) {
    const float2 f = glimmer_factors4(dm, codes, j);
    const float a = f.x, b = f.y;
    const unsigned q = bytes >> (4*j);
    return make_float4(a*(q&15)-b, a*((q>>8)&15)-b, a*((q>>16)&15)-b, a*((q>>24)&15)-b);
}

// Preserve the single-row eight-warp FMA and reduction order. One warp
// loads all four columns for each block, one aligned uint4 per lane.
extern "C" __global__ __launch_bounds__(256, 3)
void glimmer_verify4(const uint4 *__restrict__ weights, const float4 *__restrict__ input,
                      float *__restrict__ output, unsigned blocks) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint4 *payload = weights + gridDim.x * 4 * blocks;
    __shared__ float partial[4][4][8];
    float sum[4][4] = {};
    #pragma unroll 1
    for (unsigned i = warp; i < blocks; i += 8) {
        const unsigned quartet = blockIdx.x * blocks + i;
        const uint4 v = payload[quartet * 32 + lane];
        const unsigned bytes[4] = {v.x,v.y,v.z,v.w};
        const uint4 h = weights[quartet * 4 + lane/8];
        float4 x[2][4];
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            #pragma unroll
            for (unsigned r = 0; r < 4; ++r)
                x[j][r] = input[(r * blocks + i)*64 + (lane/8*2+j)*8 + lane%8];
        }
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned dm = __shfl_sync(0xffffffff, h.x, c * 8);
            #pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const float4 w = glimmer_values(dm, glimmer_codes(h,c), bytes[c], j);
                #pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    float &z = sum[c][r];
                    z = fmaf(w.x, x[j][r].x, z);
                    z = fmaf(w.y, x[j][r].y, z);
                    z = fmaf(w.z, x[j][r].z, z);
                    z = fmaf(w.w, x[j][r].w, z);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            float z = sum[c][r];
            for (int delta = 16; delta; delta >>= 1)
                z += __shfl_down_sync(0xffffffff, z, delta);
            if (!lane) partial[c][r][warp] = z;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const unsigned c = threadIdx.x / 4, r = threadIdx.x % 4;
        float z = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) z += partial[c][r][i];
        output[(r * gridDim.x + blockIdx.x) * 4 + c] = z;
    }
}

// Expand one quartet per warp directly into the existing cuBLAS workspace.
// first is the first output column of the F32 tile, aligned to a quartet.
extern "C" __global__ void glimmer_expand4(const uint4 *weights, float4 *out,
                                           unsigned blocks, unsigned cols, unsigned first) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned local = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned quartet = first/4 * blocks + local;
    const uint4 v = weights[blocks * cols + quartet * 32 + lane];
    const unsigned bytes[4] = {v.x,v.y,v.z,v.w};
    const uint4 h = weights[quartet * 4 + lane/8];
    #pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        const unsigned dm = __shfl_sync(0xffffffff, h.x, c*8);
        const unsigned row = local/blocks*4+c;
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const float4 w = glimmer_values(dm, glimmer_codes(h,c), bytes[c], j);
            const unsigned offset = (row * blocks + local%blocks)*64 + (lane/8*2+j)*8 + lane%8;
            out[offset] = w;
        }
    }
}

// Same launch and output as g255_unpack: 256 threads cover two quartets.
// Each warp reads the eight interleaved payload words per column for a
// group pair. Half-warps select low/high nibbles of the same words.
extern "C" __global__ void g255_unpack4(const unsigned char *weights, uint2 *packed,
                                         float2 *factors, int k, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned quartet = i / 128, pair = i / 32 % 4;
    const unsigned j = i / 16 % 2, c = i / 4 % 4, t = i % 4;
    const unsigned blocks = k / 256;
    const unsigned col = quartet / blocks * 4 + c;
    const unsigned group = (quartet % blocks) * 8 + pair * 2 + j;
    const unsigned index = group * n + col;

    const uint4 *headers = reinterpret_cast<const uint4 *>(weights);
    const unsigned *payload = reinterpret_cast<const unsigned *>(headers + blocks * n);
    const unsigned word = ((quartet * 4 + pair) * 8 + t) * 4 + c;
    packed[index * 4 + t] = glimmer_fragment(payload[word], payload[word + 16], j);
    if (!t) {
        const unsigned dm = headers[quartet * 4 + c].x;
        const unsigned codes = glimmer_codes(headers[quartet * 4 + pair], c);
        factors[index] = glimmer_center(glimmer_factors4(dm, codes, j));
    }
}

// Stable block-local selection leaves at most 16 candidates per 1024
// scores for the host merge. Nonfinite inputs must reach the validator,
// including negative infinity and NaNs that cannot win a normal sort.
extern "C" __global__ void glimmer_shortlist(const float *input, float *out, unsigned vocab) {
    using Sort = cub::BlockRadixSort<float, 256, 4, unsigned>;
    __shared__ typename Sort::TempStorage temp;
    unsigned ids[4];
    float values[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned idx = blockIdx.x * 1024 + threadIdx.x * 4 + j;
        ids[j] = idx;
        float v = -CUDART_INF_F;
        if (idx < vocab) {
            v = input[blockIdx.y * vocab + idx];
            if (!isfinite(v)) v = CUDART_INF_F;
        }
        values[j] = v;
    }
    Sort(temp).SortDescendingBlockedToStriped(values, ids);
    if (threadIdx.x < 16) {
        const unsigned dest = (blockIdx.y * gridDim.x + blockIdx.x) * 32 + threadIdx.x;
        out[dest] = values[0];
        out[dest+16] = ids[0];
    }
}
