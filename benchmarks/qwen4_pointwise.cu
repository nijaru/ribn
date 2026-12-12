// Differential replay only. No model weights, capture files or expected rows.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

__global__ void activate(float* row, uint32_t op, uint32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = row[i];
    row[i] = (op == 0 ? 1.f : x) / (1.f + expf(-x));
}

// Little-endian [operation, count] followed by count FP32 operands. Reply
// with exactly count FP32 results before reading the next dependent batch.
int main() {
    float* row;
    if (cudaMallocManaged(&row, 8192 * sizeof(float)) != cudaSuccess) return 1;
    for (;;) {
        uint32_t header[2];
        const auto bytes = std::fread(header, 1, sizeof(header), stdin);
        if (!bytes && std::feof(stdin)) break;
        if (bytes != sizeof(header)) return 1;
        const auto [op, n] = header;
        if (op > 1 || !n || n > 8192) return 1;
        if (std::fread(row, sizeof(float), n, stdin) != n) return 1;
        activate<<<(n + 255) / 256, 256>>>(row, op, n);
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
        if (std::fwrite(row, sizeof(float), n, stdout) != n || std::fflush(stdout)) return 1;
    }
    return cudaFree(row) == cudaSuccess ? 0 : 1;
}
