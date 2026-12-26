// Numerical bring-up: ordinary GGUF Q4_K rows, no Qwen-specific repacking
// or activation quantization. A warp computes one (token, output) dot.
extern "C" __global__ void glimmer_q4k(const unsigned char *weights,
                                       const float *input, float *output,
                                       unsigned blocks) {
    const unsigned lane = threadIdx.x;
    weights += size_t(blockIdx.x) * blocks * 144;
    input += blockIdx.y * blocks * 256;
    float sum = 0.f;
    for (unsigned i = 0; i < blocks; ++i) {
        const unsigned char *b = weights + i * 144;
        const float d = __half2float(__ushort_as_half(b[0] | (b[1] << 8)));
        const float m = __half2float(__ushort_as_half(b[2] | (b[3] << 8)));
        #pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const int scale = g < 4 ? b[4+g] & 63 : (b[8+g] & 15) | ((b[g] >> 6) << 4);
            const int min_q = g < 4 ? b[8+g] & 63 : (b[8+g] >> 4) | ((b[4+g] >> 6) << 4);
            const int q = (b[16 + (g/2)*32 + lane] >> (4*(g%2))) & 15;
            const float w = (d * scale) * q - m * min_q;
            sum = fmaf(w, input[i*256 + g*32 + lane], sum);
        }
    }
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (!lane) output[blockIdx.y * gridDim.x + blockIdx.x] = sum;
}
