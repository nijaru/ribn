// Eight 32-value groups share a 12-byte scale/minimum header.
static __device__ __forceinline__ float2 glimmer_factors(const unsigned char *b,
                                                         unsigned g, float d, float m) {
    const int scale = g < 4 ? b[4+g] & 63 : (b[8+g] & 15) | ((b[g] >> 6) << 4);
    const int min_q = g < 4 ? b[8+g] & 63 : (b[8+g] >> 4) | ((b[4+g] >> 6) << 4);
    return make_float2(d * scale, m * min_q);
}

// One lane decodes the same eight elements for both expansion paths.
static __device__ __forceinline__ void glimmer_unpack(const unsigned char *b,
                                                       unsigned lane, float *values) {
    const float d = __half2float(__ushort_as_half(b[0] | (b[1] << 8)));
    const float m = __half2float(__ushort_as_half(b[2] | (b[3] << 8)));
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g) {
        const float2 f = glimmer_factors(b, g, d, m);
        const int q = (b[16 + (g/2)*32 + lane] >> (4*(g%2))) & 15;
        values[g] = f.x * q - f.y;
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

// Split a float into two half components. Scale the rounding residual to
// retain small values; the cross-product GEMM removes this exact power of two.
static __device__ __forceinline__ void glimmer_split(float x, half &hi, half &lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn((x - __half2float(hi)) * 2048.f);
}

// Concatenate [high, low] within each weight row.
extern "C" __global__ void glimmer_q4k_split(const unsigned char *weights,
                                             half *out, unsigned width) {
    const unsigned i = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    float values[8];
    glimmer_unpack(weights + i * 144, lane, values);
    out += i * 256 + (i * 256 / width) * width + lane;
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g)
        glimmer_split(values[g], out[g * 32], out[width + g * 32]);
}

// Reverse the component order for activations so one dot computes both
// cross terms. Each block covers exactly 256 elements of a single row.
extern "C" __global__ void glimmer_split_input(const float *input, half *out, unsigned width) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    out += i + (i / width) * width;
    // Give unnormalized FFN intermediates five additional exponent bits
    // of headroom. Both GEMM epilogues undo this power-of-two scaling.
    glimmer_split(input[i] * (1.f / 32.f), out[width], out[0]);
}

// Eight warps share an output dot. A warp reads one block's 128 payload
// bytes in one pass. Each lane owns four adjacent bytes, hence two float4
// activation vectors (low and high nibbles belong to neighboring groups).
extern "C" __global__ void glimmer_q4k(const unsigned char *weights,
                                       const float *input, float *output,
                                       unsigned blocks) {
    __shared__ float partial[8];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    weights += size_t(blockIdx.x) * blocks * 144;
    input += blockIdx.y * blocks * 256;
    float sum = 0.f;
    #pragma unroll 2
    for (unsigned i = warp; i < blocks; i += 8) {
        const unsigned char *b = weights + i * 144;
        const float d = __half2float(__ushort_as_half(b[0] | (b[1] << 8)));
        const float m = __half2float(__ushort_as_half(b[2] | (b[3] << 8)));
        const unsigned bytes = reinterpret_cast<const unsigned *>(b + 16)[lane];
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const unsigned g = (lane / 8) * 2 + h;
            const float2 f = glimmer_factors(b, g, d, m);
            const float4 x = reinterpret_cast<const float4 *>(input + i*256 + g*32)[lane % 8];
            const unsigned q = bytes >> (4 * h);
            sum = fmaf(f.x * (q & 15) - f.y, x.x, sum);
            sum = fmaf(f.x * ((q >> 8) & 15) - f.y, x.y, sum);
            sum = fmaf(f.x * ((q >> 16) & 15) - f.y, x.z, sum);
            sum = fmaf(f.x * ((q >> 24) & 15) - f.y, x.w, sum);
        }
    }
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        float result = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) result += partial[i];
        output[blockIdx.y * gridDim.x + blockIdx.x] = result;
    }
}

// Two adjacent output columns share the activation loads. Each packed
// weight serves a small tile of rows, with the same eight partial sums
// and reduction order as glimmer_q4k. The last tile repeats its last
// input row for inactive accumulators but never writes those outputs.
template<unsigned rows>
static __device__ __forceinline__ void glimmer_tile(
    const unsigned char *weights, const float *input, float *output,
    unsigned blocks, unsigned tokens) {
    __shared__ float partial[2][rows][8];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned first = blockIdx.y * rows;
    float sum[2][rows] = {};
    #pragma unroll 2
    for (unsigned i = warp; i < blocks; i += 8) {
        #pragma unroll
        for (unsigned c = 0; c < 2; ++c) {
            const unsigned col = 2 * blockIdx.x + c;
            const unsigned char *b = weights + (size_t(col) * blocks + i) * 144;
            const unsigned bytes = reinterpret_cast<const unsigned *>(b + 16)[lane];
            const uint4 header = *reinterpret_cast<const uint4 *>(b);
            const float d = __half2float(__ushort_as_half(header.x & 65535));
            const float m = __half2float(__ushort_as_half(header.x >> 16));
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned g = (lane / 8) * 2 + h;
                // Bytes 4..11 contain the first four scale/min pairs plus
                // the high two bits of pairs 4..7. Bytes 12..15 hold low nibbles.
                const unsigned shift = (g % 4) * 8;
                const unsigned a = header.y >> shift, t = header.z >> shift;
                const unsigned u = header.w >> shift;
                const float scale = d * (g < 4 ? a & 63 : (u & 15) | ((a >> 2) & 48));
                const float bias = m * (g < 4 ? t & 63 : ((u >> 4) & 15) | ((t >> 2) & 48));
                const unsigned q = bytes >> (4 * h);
                #pragma unroll
                for (unsigned r = 0; r < rows; ++r) {
                    const unsigned row = min(first + r, tokens - 1);
                    const float *p = input + (row * blocks + i) * 256 + g * 32;
                    const float4 x = reinterpret_cast<const float4 *>(p)[lane % 8];
                    float &z = sum[c][r];
                    z = fmaf(scale * (q & 15) - bias, x.x, z);
                    z = fmaf(scale * ((q >> 8) & 15) - bias, x.y, z);
                    z = fmaf(scale * ((q >> 16) & 15) - bias, x.z, z);
                    z = fmaf(scale * ((q >> 24) & 15) - bias, x.w, z);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
        #pragma unroll
        for (unsigned r = 0; r < rows; ++r) {
            float z = sum[c][r];
            for (int delta = 16; delta; delta >>= 1)
                z += __shfl_down_sync(0xffffffff, z, delta);
            if (!lane) partial[c][r][warp] = z;
        }
    }
    __syncthreads();
    const unsigned c = threadIdx.x / rows, r = threadIdx.x % rows;
    if (c < 2 && first + r < tokens) {
        float z = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) z += partial[c][r][i];
        output[((first + r) * gridDim.x + blockIdx.x) * 2 + c] = z;
    }
}

extern "C" __global__ void glimmer_q4k_pair(const unsigned char *w, const float *x,
                                            float *y, unsigned blocks, unsigned tokens) {
    glimmer_tile<2>(w, x, y, blocks, tokens);
}

extern "C" __global__ void glimmer_q4k_quad(const unsigned char *w, const float *x,
                                            float *y, unsigned blocks, unsigned tokens) {
    glimmer_tile<4>(w, x, y, blocks, tokens);
}

// DFlash2: two taps, with zero left padding at the block boundary.
// Both sides use coefficients predicted from the normalized branch input
// at the destination row, shared by each contiguous group of 16 channels.
extern "C" __global__ void glimmer_draft_conv(const float *x, const float *base,
                                               const float *dynamic, float *out,
                                               unsigned side) {
    constexpr unsigned width = 6656, groups = width / 16;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = blockIdx.y * width + c;
    const float *b = base + side * 2 * width + c;
    const float *d = dynamic + (blockIdx.y * 4 + side * 2) * groups + c / 16;
    float value = (b[0] + d[0]) * x[i];
    if (blockIdx.y) value += (b[width] + d[groups]) * x[i - width];
    out[i] = value;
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

// Prefill shares each KV load across four adjacent heads. For decode,
// divide a single head's chronological span among independent blocks.
template<unsigned heads, unsigned splits>
static __device__ __forceinline__ void glimmer_attend(
    const float2 *q, const float *cache, const float *gate, float *out,
    unsigned base, unsigned extra, unsigned capacity) {
    static_assert((heads == 4 && splits == 1) || (heads == 1 && splits == 8));
    union Workspace {
        float2 query[64];
        float scores[(2050 + splits - 1) / splits];
        float4 partial[8][32];
    };
    __shared__ Workspace work[heads];
    __shared__ float denom[heads];
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned pos = base + blockIdx.y + (blockIdx.y ? extra : 0);
    const unsigned valid = min(pos + 1, capacity);
    const unsigned begin = valid * blockIdx.z / splits;
    const unsigned count = valid * (blockIdx.z + 1) / splits - begin;
    const unsigned first = pos + 1 - valid + begin;
    const unsigned offset = (blockIdx.y * 32 + blockIdx.x * heads) * 128;
    const unsigned group = (blockIdx.x * heads / 16) * 128;
    if (tid < heads * 64)
        work[tid / 64].query[tid % 64] = glimmer_rotate(q[offset/2 + tid], pos, tid % 64);
    __syncthreads();
    float4 rotated[heads];
    #pragma unroll
    for (unsigned h = 0; h < heads; ++h) {
        const float2 lo = work[h].query[2 * lane], hi = work[h].query[2 * lane + 1];
        rotated[h] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    __syncthreads(); // All warps must copy the queries before scores overwrite them.
    for (unsigned i = warp; i < count; i += 8) {
        const unsigned slot = first + i < capacity ? first + i : first + i - capacity;
        const float4 key = reinterpret_cast<const float4 *>(cache + slot * 512 + group)[lane];
        #pragma unroll
        for (unsigned h = 0; h < heads; ++h) {
            const float4 r = rotated[h];
            float dot = r.x * key.x + r.y * key.y + r.z * key.z + r.w * key.w;
            for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d);
            if (!lane) work[h].scores[i] = dot * rsqrtf(128.f);
        }
    }
    __syncthreads();
    if (warp < heads) {
        float *scores = work[warp].scores;
        float peak = scores[0];
        for (unsigned i = lane; i < count; i += 32) peak = fmaxf(peak, scores[i]);
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        float total = 0.f;
        for (unsigned i = lane; i < count; i += 32) {
            scores[i] = expf(scores[i] - peak);
            total += scores[i];
        }
        for (int d = 16; d; d >>= 1) total += __shfl_down_sync(0xffffffff, total, d);
        if (!lane) {
            if constexpr (splits == 1) {
                denom[warp] = total;
            } else {
                out[(blockIdx.x * splits + blockIdx.z) * 130 + 128] = peak;
                out[(blockIdx.x * splits + blockIdx.z) * 130 + 129] = total;
            }
        }
    }
    __syncthreads();
    float4 acc[heads] = {};
    for (unsigned i = warp; i < count; i += 8) {
        const unsigned slot = first + i < capacity ? first + i : first + i - capacity;
        const float4 v = reinterpret_cast<const float4 *>(cache + slot * 512 + 256 + group)[lane];
        #pragma unroll
        for (unsigned h = 0; h < heads; ++h) {
            const float p = work[h].scores[i];
            acc[h].x += p * v.x;
            acc[h].y += p * v.y;
            acc[h].z += p * v.z;
            acc[h].w += p * v.w;
        }
    }
    __syncthreads(); // All score reads must finish before reusing the workspace.
    #pragma unroll
    for (unsigned h = 0; h < heads; ++h) work[h].partial[warp][lane] = acc[h];
    __syncthreads();
    for (unsigned j = tid; j < heads * 128; j += 256) {
        float value = 0.f;
        #pragma unroll
        for (unsigned w = 0; w < 8; ++w)
            value += reinterpret_cast<const float *>(work[j / 128].partial[w])[j % 128];
        if constexpr (splits == 1)
            out[offset+j] = (value / denom[j / 128]) / (1.f + expf(-gate[offset+j]));
        else
            out[(blockIdx.x * splits + blockIdx.z) * 130 + j] = value;
    }
}

extern "C" __global__ void glimmer_attention(const float2 *q, const float *cache,
                                             const float *gate, float *out,
                                             unsigned base, unsigned extra,
                                             unsigned capacity) {
    glimmer_attend<4, 1>(q, cache, gate, out, base, extra, capacity);
}

extern "C" __global__ void glimmer_attention_parts(const float2 *q, const float *cache,
                                                   float *parts, unsigned base,
                                                   unsigned capacity) {
    // One contiguous set of 32 heads per query. The merge flattens
    // [row, head] in its x dimension, including for a single row.
    parts += blockIdx.y * 32 * 8 * 130;
    glimmer_attend<1, 8>(q, cache, nullptr, parts, base, 0, capacity);
}

// Each partial contains 128 unnormalized value sums, a peak, and a mass.
// Shift both sums to the global peak and gate only the completed result.
extern "C" __global__ void glimmer_attention_merge(const float *parts, const float *gate,
                                                   float *out) {
    parts += blockIdx.x * 8 * 130;
    const unsigned j = threadIdx.x;
    float peak = parts[128];
    #pragma unroll
    for (unsigned s = 1; s < 8; ++s) peak = fmaxf(peak, parts[s * 130 + 128]);
    float value = 0.f, mass = 0.f;
    #pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
        const float weight = expf(parts[s * 130 + 128] - peak);
        value += parts[s * 130 + j] * weight;
        mass += parts[s * 130 + 129] * weight;
    }
    const unsigned i = blockIdx.x * 128 + j;
    out[i] = (value / mass) / (1.f + expf(-gate[i]));
}
