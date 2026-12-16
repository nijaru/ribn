// One routed UD-IQ4_XS decode expert. No router, shard or capture access.
#include <cstdint>
#include <cstdio>
#include "../crates/ribn-cuda/kernels/qwen4.cuh"

using namespace qwen4;
struct Request {
    BF x[Hidden];
    Byte gate[Matrix], up[Matrix], down[Hidden * 288];
};
static_assert(sizeof(Request) == 4096 + 1703936);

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
        q4_quantize<<<64, 32>>>(device->x, q, 1);
        q4_decode_gate<<<Inner, 32>>>(device->gate, device->up, nullptr, q, act);
        q4_decode_down<<<Hidden, 16>>>(device->down, nullptr, act, result);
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
