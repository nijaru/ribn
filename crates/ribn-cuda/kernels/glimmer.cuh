// One lane decodes the same eight elements for both projection paths.
static __device__ __forceinline__ void glimmer_unpack(const unsigned char *b,
                                                       unsigned lane, float *values) {
    const float d = __half2float(__ushort_as_half(b[0] | (b[1] << 8)));
    const float m = __half2float(__ushort_as_half(b[2] | (b[3] << 8)));
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g) {
        const int scale = g < 4 ? b[4+g] & 63 : (b[8+g] & 15) | ((b[g] >> 6) << 4);
        const int min_q = g < 4 ? b[8+g] & 63 : (b[8+g] >> 4) | ((b[4+g] >> 6) << 4);
        const int q = (b[16 + (g/2)*32 + lane] >> (4*(g%2))) & 15;
        const float w = (d * scale) * q - m * min_q;
        values[g] = w;
    }
}

// One warp per GGUF block, in the same row-major order as the packed matrix.
extern "C" __global__ void glimmer_q4k_expand(const unsigned char *weights, float *out) {
    const unsigned i = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    float values[8];
    glimmer_unpack(weights + i * 144, lane, values);
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g)
        out[i * 256 + g * 32 + lane] = values[g];
}

// A warp computes one (token, output) dot.
extern "C" __global__ void glimmer_q4k(const unsigned char *weights,
                                       const float *input, float *output,
                                       unsigned blocks) {
    const unsigned lane = threadIdx.x;
    weights += size_t(blockIdx.x) * blocks * 144;
    input += blockIdx.y * blocks * 256;
    float sum = 0.f;
    for (unsigned i = 0; i < blocks; ++i) {
        const unsigned char *b = weights + i * 144;
        float values[8];
        glimmer_unpack(b, lane, values);
        #pragma unroll
        for (unsigned g = 0; g < 8; ++g)
            sum = fmaf(values[g], input[i*256 + g*32 + lane], sum);
    }
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (!lane) output[blockIdx.y * gridDim.x + blockIdx.x] = sum;
}

// Adjacent rotary pairs. Position is absolute even when the KV slot wraps.
static __device__ float2 glimmer_rotate(float2 x, unsigned pos, unsigned pair) {
    float s, c;
    sincosf(pos * powf(500000.f, -float(pair) / 64.f), &s, &c);
    return make_float2(c*x.x - s*x.y, s*x.x + c*x.y);
}

// Four distinct input rows can represent a constant prefix followed by three
// tokens. Expand the first projection before applying position-specific RoPE.
extern "C" __global__ void glimmer_append(const float2 *k, const float2 *v,
                                          float2 *cache, unsigned base,
                                          unsigned extra, unsigned capacity) {
    const unsigned pos = base + blockIdx.x;
    const unsigned row = blockIdx.x > extra ? blockIdx.x - extra : 0;
    const unsigned src = row * 128 + threadIdx.x;
    const unsigned dst = (pos % capacity) * 256 + threadIdx.x;
    cache[dst] = glimmer_rotate(k[src], pos, threadIdx.x % 64);
    cache[dst + 128] = v[src];
}

// One block per query head. Eight warps score independent keys, then each
// thread accumulates a value component in chronological order.
extern "C" __global__ void glimmer_attention(const float2 *q, const float *cache,
                                             const float *gate, float *out,
                                             unsigned base, unsigned extra,
                                             unsigned capacity) {
    __shared__ float scores[2050];
    __shared__ float2 query[64];
    __shared__ float denom;
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const unsigned pos = base + blockIdx.y + (blockIdx.y ? extra : 0);
    const unsigned count = min(pos + 1, capacity);
    const unsigned first = pos + 1 - count;
    const unsigned offset = (blockIdx.y * 32 + blockIdx.x) * 128;
    const unsigned group = (blockIdx.x / 16) * 128;
    if (tid < 64) query[tid] = glimmer_rotate(q[offset/2 + tid], pos, tid);
    __syncthreads();
    for (unsigned i = tid/32; i < count; i += 8) {
        const float2 *key = reinterpret_cast<const float2 *>(cache + ((first+i)%capacity)*512 + group);
        float dot = 0.f;
        for (unsigned j = lane; j < 64; j += 32)
            dot += query[j].x * key[j].x + query[j].y * key[j].y;
        for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d);
        if (!lane) scores[i] = dot * rsqrtf(128.f);
    }
    __syncthreads();
    if (!tid) {
        float peak = scores[0], total = 0.f;
        for (unsigned i = 1; i < count; ++i) peak = fmaxf(peak, scores[i]);
        for (unsigned i = 0; i < count; ++i) {
            scores[i] = expf(scores[i] - peak);
            total += scores[i];
        }
        denom = total;
    }
    __syncthreads();
    if (tid < 128) {
        float value = 0.f;
        for (unsigned i = 0; i < count; ++i)
            value += scores[i] * cache[((first+i)%capacity)*512 + 256 + group + tid];
        out[offset+tid] = (value / denom) / (1.f + expf(-gate[offset+tid]));
    }
}
