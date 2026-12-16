// Differential replay only. One prompt length per process. Each request is
// 256 x 2048 BF16 weights followed by M x 2048 BF16 inputs, both row-major.
// Return M x 256 FP32 scores. No checkpoint or reference files are read here.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(call) do { auto status = (call); if (status != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(status)); return 1; \
} } while (0)

int main() {
    uint32_t m;
    if (std::fread(&m, sizeof(m), 1, stdin) != 1 || m < 2 || m > 512) return 1;
    constexpr size_t k = 2048, n = 256, capacity = 32u << 20;
    // Column-major W^T X uses the row-major buffers without copying.
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t w, x, y;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtCreate(&handle));
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const auto trans = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, k, n, k));
    CHECK(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&y, CUDA_R_32F, n, m, n));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                              &reduction, sizeof(reduction)));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &capacity, sizeof(capacity)));
    cublasLtMatmulHeuristicResult_t choice{};
    int count = 0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(handle, op, w, x, y, y, pref, 1, &choice, &count));
    if (count != 1 || choice.state != CUBLAS_STATUS_SUCCESS) return 1;
    std::vector<uint16_t> inputs((n + m) * k);
    std::vector<float> scores(m * n);
    uint16_t* data;
    float* out;
    void* workspace;
    CHECK(cudaMalloc(&data, inputs.size() * sizeof(uint16_t)));
    CHECK(cudaMalloc(&out, scores.size() * sizeof(float)));
    CHECK(cudaMalloc(&workspace, capacity));
    const float alpha = 1, beta = 0;
    for (;;) {
        const size_t bytes = inputs.size() * sizeof(uint16_t);
        const size_t got = std::fread(inputs.data(), 1, bytes, stdin);
        if (!got && std::feof(stdin)) break;
        if (got != bytes) return 1;
        CHECK(cudaMemcpy(data, inputs.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cublasLtMatmul(handle, op, &alpha, data, w, data + n * k, x, &beta, out, y,
                             out, y, &choice.algo, workspace, capacity, nullptr));
        CHECK(cudaMemcpy(scores.data(), out, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::fwrite(scores.data(), sizeof(float), scores.size(), stdout) != scores.size()
            || std::fflush(stdout)) return 1;
    }
    CHECK(cudaFree(workspace));
    CHECK(cudaFree(out));
    CHECK(cudaFree(data));
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(y));
    CHECK(cublasLtMatrixLayoutDestroy(x));
    CHECK(cublasLtMatrixLayoutDestroy(w));
    CHECK(cublasLtMatmulDescDestroy(op));
    CHECK(cublasLtDestroy(handle));
}
