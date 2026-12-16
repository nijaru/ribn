// Differential probe: E4M3 weights [n,k] and activations [m,k] in,
// BF16 [m,n] out. The caller owns all quantization and rescaling.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(call) do { auto status = (call); if (status != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(status)); return 1; \
} } while (0)

int main() {
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t op;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtCreate(&handle));
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const auto trans = CUBLAS_OP_T;
    const int8_t fast = 0;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const size_t capacity = 32u << 20;
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                              &reduction, sizeof(reduction)));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &capacity, sizeof(capacity)));
    void* workspace;
    CHECK(cudaMalloc(&workspace, capacity));
    for (;;) {
        uint32_t shape[3];
        const size_t bytes = std::fread(shape, 1, sizeof(shape), stdin);
        if (!bytes && std::feof(stdin)) break;
        if (bytes != sizeof(shape)) return 1;
        const auto [m, n, k] = shape;
        if (m != 64 || !n || n > 12288 || n % 16 || !k || k > 4096 || k % 16) return 1;
        cublasLtMatrixLayout_t w, x, y;
        CHECK(cublasLtMatrixLayoutCreate(&w, CUDA_R_8F_E4M3, k, n, k));
        CHECK(cublasLtMatrixLayoutCreate(&x, CUDA_R_8F_E4M3, k, m, k));
        CHECK(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, n, m, n));
        cublasLtMatmulHeuristicResult_t choice{};
        int count = 0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(handle, op, w, x, y, y, pref, 1, &choice, &count));
        if (count != 1 || choice.state != CUBLAS_STATUS_SUCCESS) return 1;
        std::vector<uint8_t> data((n + m) * k);
        std::vector<uint16_t> result(m * n);
        if (std::fread(data.data(), 1, data.size(), stdin) != data.size()) return 1;
        uint8_t* in;
        uint16_t* out;
        CHECK(cudaMalloc(&in, data.size()));
        CHECK(cudaMalloc(&out, result.size() * 2));
        CHECK(cudaMemcpy(in, data.data(), data.size(), cudaMemcpyHostToDevice));
        const float alpha = 1, beta = 0;
        CHECK(cublasLtMatmul(handle, op, &alpha, in, w, in + n * k, x, &beta, out, y,
                             out, y, &choice.algo, workspace, capacity, nullptr));
        CHECK(cudaMemcpy(result.data(), out, result.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(cudaFree(out));
        CHECK(cudaFree(in));
        CHECK(cublasLtMatrixLayoutDestroy(y));
        CHECK(cublasLtMatrixLayoutDestroy(x));
        CHECK(cublasLtMatrixLayoutDestroy(w));
        if (std::fwrite(result.data(), 2, result.size(), stdout) != result.size() || std::fflush(stdout)) return 1;
    }
    CHECK(cudaFree(workspace));
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatmulDescDestroy(op));
    CHECK(cublasLtDestroy(handle));
}
