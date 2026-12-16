// One routed UD-IQ4_XS decode expert. No router, shard or capture access.
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using Byte = uint8_t;
using BF = __nv_bfloat16;
constexpr int Hidden = 2048, Inner = 512;
constexpr int Matrix = Inner * 8 * 136;
struct Request {
    BF x[Hidden];
    Byte gate[Matrix], up[Matrix], down[Hidden * 288];
};
static_assert(sizeof(Request) == 4096 + 1703936);
struct Q8 {
    float scale;
    int8_t values[32];
};
__device__ __constant__ int8_t levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,  38,  53,  69,  89,  113};

__device__ float fp16(const Byte *b) { return __half2float(__ushort_as_half(b[0] | (b[1] << 8))); }
__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__global__ void quantize(const Request *r, Q8 *q) {
    int lane = threadIdx.x, group = blockIdx.x;
    float x = __bfloat162float(r->x[group * 32 + lane]);
    float m = fabsf(x);
    for (int d = 16; d; d >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!lane)
        q[group].scale = m * (1.f / 127.f);
    float inv = m == 0 ? 0 : 127.f * __frcp_rn(m);
    float v = isfinite(inv) ? x * inv : (x / m) * 127.f;
    q[group].values[lane] = max(-127, min(127, __float2int_rn(v)));
}

// One warp per output row. Each block uses four accumulators, split by
// sub-block parity and by the two halves of its packed nibbles.
__device__ float project(const Byte *row, const Q8 *q, int lane) {
    int block = lane / 4;
    const Byte *b = row + block * 136;
    float acc = 0;
    for (int g = (lane / 2) % 2; g < 8; g += 2) {
        int lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
        int hi = (b[2 + g / 4] >> (2 * (g % 4))) & 3;
        float scale = fp16(b) * ((lo | (hi << 4)) - 32);
        const Q8 &a = q[block * 8 + g];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = (lane % 2) * 8 + j;
            Byte pair = b[8 + g * 16 + i];
            dot += a.values[i] * levels[pair & 15] + a.values[i + 16] * levels[pair >> 4];
        }
        acc = fmaf(scale * a.scale, float(dot), acc);
    }
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    return rounded(acc);
}

__global__ void swiglu(const Request *r, const Q8 *q, BF *act) {
    int i = blockIdx.x, lane = threadIdx.x;
    float gate = project(r->gate + i * 1088, q, lane);
    float up = project(r->up + i * 1088, q, lane);
    if (!lane) {
        float sig = 1.f / (1.f + expf(-gate));
        act[i] = __float2bfloat16_rn((gate * sig) * up);
    }
}

// Q4_K down consumes BF16 directly. The partial sums and products round
// after each BF16 operation, then the scales and reduction use FP32.
__global__ void down(const Request *r, const BF *act, BF *result) {
    int row = blockIdx.x, lane = threadIdx.x;
    int block = lane / 8, pair = (lane / 2) % 4, start = (lane % 2) * 16;
    const Byte *b = r->down + row * 288 + block * 144;
    float acc = 0;
    for (int k = 0; k < 2; ++k) {
        int g = pair * 2 + k;
        int sc = g < 4 ? b[4 + g] & 63 : (b[8 + g] & 15) | ((b[g] >> 6) << 4);
        int mn = g < 4 ? b[8 + g] & 63 : (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4);
        float dot[2] = {}, sum[2] = {};
        const BF *x = act + block * 256 + g * 32 + start;
        const Byte *codes = b + 16 + pair * 32 + start;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                int i = j + l;
                float a = __bfloat162float(x[i]), c = __bfloat162float(x[i + 2]);
                sum[l] = rounded(sum[l] + rounded(a + c));
                dot[l] = rounded(fmaf(float((codes[i] >> (4 * k)) & 15), a, dot[l]));
                dot[l] = rounded(fmaf(float((codes[i + 2] >> (4 * k)) & 15), c, dot[l]));
            }
        }
        float offset = fp16(b + 2) * mn;
        acc += fmaf(fp16(b) * sc, dot[0] + dot[1], -offset * (sum[0] + sum[1]));
    }
    for (int d = 8; d; d >>= 1)
        acc += __shfl_down_sync(0xffff, acc, d, 16);
    if (!lane)
        result[row] = __float2bfloat16_rn(acc);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        cudaError_t e = (expr);                                                                    \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e));                             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

// Each fixed-size request returns 2048 BF16 values and three CUDA event
// intervals (H2D, kernels, D2H) in milliseconds, all little-endian.
int main() {
    Request *host, *device;
    BF *act, *result, *out;
    Q8 *q;
    CHECK(cudaMallocHost(&host, sizeof(Request)));
    CHECK(cudaMallocHost(&out, Hidden * sizeof(BF)));
    CHECK(cudaMalloc(&device, sizeof(Request)));
    CHECK(cudaMalloc(&act, Inner * sizeof(BF)));
    CHECK(cudaMalloc(&result, Hidden * sizeof(BF)));
    CHECK(cudaMalloc(&q, 64 * sizeof(Q8)));
    cudaEvent_t events[4];
    for (auto &ev : events)
        CHECK(cudaEventCreate(&ev));
    for (;;) {
        size_t n = fread(host, 1, sizeof(Request), stdin);
        if (!n && feof(stdin))
            break;
        if (n != sizeof(Request))
            return 1;
        CHECK(cudaEventRecord(events[0]));
        CHECK(cudaMemcpyAsync(device, host, sizeof(Request), cudaMemcpyHostToDevice));
        CHECK(cudaEventRecord(events[1]));
        quantize<<<64, 32>>>(device, q);
        swiglu<<<Inner, 32>>>(device, q, act);
        down<<<Hidden, 16>>>(device, act, result);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(events[2]));
        CHECK(cudaMemcpyAsync(out, result, Hidden * sizeof(BF), cudaMemcpyDeviceToHost));
        CHECK(cudaEventRecord(events[3]));
        CHECK(cudaEventSynchronize(events[3]));
        float ms[3];
        for (int i = 0; i < 3; ++i)
            CHECK(cudaEventElapsedTime(ms + i, events[i], events[i + 1]));
        if (fwrite(out, sizeof(BF), Hidden, stdout) != Hidden ||
            fwrite(ms, sizeof(float), 3, stdout) != 3 || fflush(stdout))
            return 1;
    }
    for (auto ev : events)
        CHECK(cudaEventDestroy(ev));
    CHECK(cudaFree(q));
    CHECK(cudaFree(result));
    CHECK(cudaFree(act));
    CHECK(cudaFree(device));
    CHECK(cudaFreeHost(out));
    CHECK(cudaFreeHost(host));
}
