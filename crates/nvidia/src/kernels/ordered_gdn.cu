// Same Qwen column-oriented state update and successive F32 accumulation order.
// Only the physical state reads/writes move outside the time loop. No scan.
extern "C" __global__ void ordered_gdn_128(
    float* matrix, const float* q_batch, const float* k_batch,
    const float* conv_batch, const float* decay_batch, const float* beta_batch,
    float* output, int tokens, int head_dim
) {
    const int columns = 128;
    const int v_heads = 48;
    const int k_heads = 16;
    const int qk_stride = k_heads * columns;
    const int v_stride = v_heads * columns;
    const int conv_stride = qk_stride * 2 + v_stride;
    const int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= v_stride) return;
    const int vh = index / columns;
    const int col = index % columns;
    const int kh = vh % k_heads;
    float* state = matrix + vh * columns * columns + col;
    float carried[128];
    #define CARRIED(row) carried[(row)]
    #pragma unroll
    for (int row = 0; row < columns; ++row) {
        CARRIED(row) = state[row * columns];
    }
    #pragma unroll 1
    for (int t = 0; t < tokens; ++t) {
        const float* q = q_batch + t * qk_stride + kh * columns;
        const float* k = k_batch + t * qk_stride + kh * columns;
        const float dscale = decay_batch[t * v_heads + vh];
        float sk = 0.0f;
        #pragma unroll
        for (int row = 0; row < columns; ++row) {
            const float decayed = __fmul_rn(CARRIED(row), dscale);
            CARRIED(row) = decayed;
            sk = __fmaf_rn(decayed, k[row], sk);
        }
        const float v = conv_batch[t * conv_stride + 2 * qk_stride + index];
        const float d = __fmul_rn(__fsub_rn(v, sk), beta_batch[t * v_heads + vh]);
        float out = 0.0f;
        #pragma unroll
        for (int row = 0; row < columns; ++row) {
            const float updated = __fmaf_rn(k[row], d, CARRIED(row));
            CARRIED(row) = updated;
            out = __fmaf_rn(updated, q[row], out);
        }
        output[t * v_stride + index] = out * rsqrtf((float)head_dim);
    }
    #pragma unroll
    for (int row = 0; row < columns; ++row) {
        state[row * columns] = CARRIED(row);
    }
    #undef CARRIED
}
