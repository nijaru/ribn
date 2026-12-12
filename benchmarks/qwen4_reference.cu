// Standalone fixture generator. Link against the pinned Seppia sources, not Ribn.
#include "kernels/attn/gqa_qsa.h"
#include "kernels/gdn/gdn.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

using namespace seppia::kernels;
using B = __nv_bfloat16;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> T* alloc(int n) {
    T* p;
    check(cudaMallocManaged(&p, sizeof(T) * n));
    for (int i = 0; i < n; ++i) p[i] = T(0.f);
    return p;
}

template<class T> void emit(T* p, int n) {
    if (std::fwrite(p, sizeof(T), n, stdout) != size_t(n)) std::exit(1);
}

static B* inputs(int n, int seed) {
    B* x = alloc<B>(n);
    for (int i = 0; i < n; ++i) x[i] = float((i * seed + i / 37) % 127 - 63) / 64;
    return x;
}

int main() {
    constexpr int steps = 17, d = 128;
    auto q = inputs(d * steps, 7), k = inputs(d * steps, 13), v = inputs(d * steps, 23);
    auto g = alloc<float>(steps), beta = alloc<float>(steps);
    for (int i = 0; i < steps; ++i) {
        g[i] = -float(i % 5) / 16;
        beta[i] = float(i % 7 + 1) / 8;
    }
    auto state = alloc<float>(d*d), out = alloc<float>(steps*d);
    gdn::Shape shape;
    shape.k_heads = shape.v_heads = 1;
    gdn::recurrent_step(shape, q, k, v, d, d, d, g, beta, state, state, out, steps, nullptr);
    check(cudaDeviceSynchronize());
    emit(out, steps*d);
    emit(state, d*d);

    constexpr int blocks = 513;
    auto raw = inputs(blocks*4*d, 29);
    auto weights = alloc<float>(d);
    for (int i = 0; i < d; ++i) weights[i] = 0.5f + float(i % 11) / 16;
    attn::QsaIndexAppend append;
    append.k_norm_weight = weights;
    append.k_raw_tail = alloc<float>(4*d);
    append.k_pool_fp8 = alloc<uint8_t>(blocks*d);
    attn::QsaIndexSelect sel;
    sel.q_idx = inputs(4*d, 31);
    sel.k_pool_fp8 = append.k_pool_fp8;
    sel.max_blocks = blocks;
    sel.scratch_bytes = attn::qsa_index_select_scratch_bytes(1, blocks);
    sel.scratch = alloc<uint8_t>(sel.scratch_bytes);
    sel.selected_blocks = alloc<int32_t>(512);
    sel.selected_counts = alloc<int32_t>(1);
    for (int end : {2047, 2048, 2049, 2052}) {
        append.k_raw = raw + append.pos0*d;
        append.tokens = end - append.pos0;
        attn::qsa_index_append(append, nullptr);
        append.pos0 = end;
        if (end <= 2048) continue;
        sel.pos0 = end - 1;
        attn::qsa_index_select(sel, nullptr);
        check(cudaDeviceSynchronize());
        emit(append.k_pool_fp8, (end/4)*d);
        emit(static_cast<float*>(sel.scratch), end/4);
        emit(sel.selected_counts, 1);
        emit(sel.selected_blocks, 512);
    }
    return std::fflush(stdout) != 0;
}
