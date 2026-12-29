// Eight 32-value groups share a 12-byte scale/minimum header.
static __device__ __forceinline__ float2 glimmer_factors(const unsigned char *b,
                                                         unsigned g, float d, float m) {
    const int scale = g < 4 ? b[4+g] & 63 : (b[8+g] & 15) | ((b[g] >> 6) << 4);
    const int min_q = g < 4 ? b[8+g] & 63 : (b[8+g] >> 4) | ((b[4+g] >> 6) << 4);
    return make_float2(d * scale, m * min_q);
}

// Decode all eight values before storing the F32 tile.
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

// Evaluate the absolute position in double, even when the KV slot wraps.
// Round only the sine and cosine before the F32 pair rotation.
static __device__ __forceinline__ float2 glimmer_phase(unsigned pos, unsigned pair) {
    double s, c;
    sincos(double(pos) * pow(500000., -double(pair) / 64.), &s, &c);
    return make_float2(float(s), float(c));
}

static __device__ __forceinline__ float2 glimmer_rotate(float2 x, float2 sc) {
    return make_float2(sc.y * x.x - sc.x * x.y, sc.x * x.x + sc.y * x.y);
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
    cache[dst] = glimmer_rotate(k[src], glimmer_phase(pos, threadIdx.x % 64));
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
    if (tid < heads * 64) {
        const float2 phase = glimmer_phase(pos, tid % 64);
        work[tid / 64].query[tid % 64] = glimmer_rotate(q[offset / 2 + tid], phase);
    }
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

// Long prefill: X[m,k] times W[n,k]^T. Both operands use group-major
// [k/32, row, 4] uint2 fragments. Each lane in a quartet holds four bytes
// from each half of a 32-element group, in the order consumed by MMA.
// The host supplies complete 256-element K blocks and 128-column tiles.
static __device__ __forceinline__ uint2 glimmer_fragment(unsigned lo, unsigned hi, unsigned j) {
    const unsigned shift = 4 * j;
    const unsigned a = (lo >> shift) & 0x0f0f0f0fu;
    const unsigned b = (hi >> shift) & 0x0f0f0f0fu;
    return make_uint2(__vsub4(a, 0x08080808u), __vsub4(b, 0x08080808u));
}

// Center each nibble independently: d*q - m = d*(q-8) - (m-8*d).
static __device__ __forceinline__ float2 glimmer_center(float2 f) {
    return make_float2(f.x, f.y - 8.f * f.x);
}

extern "C" __global__ void g255_unpack(const unsigned char *weights, uint2 *packed,
                                        float2 *factors, int k, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = i % 4, group = i / 4 % (k / 32), col = i / (k / 8);
    const int index = group * n + col;
    const unsigned char *block = weights + (i / 32) * 144;
    const unsigned *payload = reinterpret_cast<const unsigned *>(block + 16) + (group % 8 / 2) * 8;
    packed[index * 4 + t] = glimmer_fragment(payload[t], payload[t + 4], group % 2);
    if (!t) {
        const half *header = reinterpret_cast<const half *>(block);
        const float d = __half2float(header[0]), m = __half2float(header[1]);
        factors[index] = glimmer_center(glimmer_factors(block, group % 8, d, m));
    }
}

// Odd divisors have no integer ties. C++ division truncates toward zero.
template<int divisor>
static __device__ __forceinline__ int glimmer_nearest(int x) {
    return (x + (x >= 0 ? divisor / 2 : -(divisor / 2))) / divisor;
}

// One warp quantizes a group into three balanced radix-255 signed bytes.
// The middle and low planes share an allocation. The second factor stores
// the scaled group sum for the weight minimum correction.
extern "C" __global__ void g255_quant(const float *x, const float *up, int fuse,
                                       uint2 *high, uint2 *lower, float2 *factors, int k, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i % 32, group = i / 32 % (k / 32), row = i / k;
    const int index = group * m + row;
    float v = x[i];
    if (fuse) v = (v / (1.f + expf(-v))) * up[i];
    // Avoid non-finite integer conversions but propagate invalid groups to the output.
    const bool bad = __any_sync(~0u, !isfinite(v));
    if (bad) v = 0.f;
    float peak = fabsf(v);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    const float scale = peak == 0.f ? 0.f : fmaxf(0x1p-126f, peak / (127.f * 255 * 255));
    const int q = scale ? __float2int_rn(v / scale) : 0;
    const int hi = glimmer_nearest<255 * 255>(q);
    const int sum = __reduce_add_sync(~0u, q);
    if (!lane) factors[index] = make_float2(bad ? __int_as_float(0x7fc00000) : scale, scale * sum);

    const int offset = index * 32 + lane % 4 + (lane / 4 % 4) * 8 + (lane / 16) * 4;
    const int remainder = q - hi * 255 * 255;
    const int mid = glimmer_nearest<255>(remainder);
    reinterpret_cast<signed char *>(high)[offset] = hi;
    reinterpret_cast<signed char *>(lower)[offset] = mid;
    reinterpret_cast<signed char *>(lower)[offset + k * m] = remainder - mid * 255;
}

static __device__ __forceinline__ int4 glimmer_mma(uint2 top, uint2 bottom, uint2 w) {
    int4 result;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
        : "r"(top.x), "r"(bottom.x), "r"(top.y), "r"(bottom.y), "r"(w.x), "r"(w.y));
    return result;
}

// Four horizontal 32x32 warp tiles per CTA. The host stripes columns
// across grid.x and grid.z; only the final row tile can be incomplete.
extern "C" __global__ __launch_bounds__(128, 3) void g255_product(
    const uint2 *__restrict__ high, const uint2 *__restrict__ lower,
    const float2 *__restrict__ xf, const uint2 *__restrict__ weights,
    const float2 *__restrict__ wf, float *y, int k, int m, int n) {
    const int lane = threadIdx.x % 32, t = lane % 4, s = lane / 4;
    const int first_row = blockIdx.y * 32;
    const int first_col = ((blockIdx.z * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32) * 32;
    float out[4][4][2] = {};
    #pragma unroll 1
    for (int g = 0; g < k / 32; ++g) {
        uint2 hi[4], mid[4], lo[4], w[4];
        float2 x[4], b[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = g * m + min(first_row + i * 8 + s, m - 1);
            hi[i] = high[p * 4 + t];
            mid[i] = lower[p * 4 + t];
            lo[i] = lower[p * 4 + t + k * m / 8];
            x[i] = xf[p];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = g * n + first_col + j * 8;
            w[j] = weights[(p + s) * 4 + t];
            b[j][0] = wf[p + t * 2];
            b[j][1] = wf[p + t * 2 + 1];
        }
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 h = glimmer_mma(hi[i], hi[i + 1], w[j]);
                const int4 a = glimmer_mma(mid[i], mid[i + 1], w[j]);
                const int4 l = glimmer_mma(lo[i], lo[i + 1], w[j]);
                const int upper[] = {h.x, h.y, h.z, h.w};
                const int middle[] = {a.x, a.y, a.z, a.w};
                const int tail[] = {l.x, l.y, l.z, l.w};
                // Even the sum of absolute terms fits int32: centered weights
                // are in [-8,7]. Recombine before converting to float.
                static_assert(32LL * 8 * 127 * (255 * 255 + 255 + 1) < (1LL << 31));
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int row = i + z / 2, col = z % 2;
                    const int dot = upper[z] * 255 * 255 + middle[z] * 255 + tail[z];
                    out[row][j][col] += x[row].x * b[j][col].x * dot - x[row].y * b[j][col].y;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = first_row + i * 8 + s;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row < m) {
                float *dst = y + row * n + first_col + j * 8 + 2 * t;
                *reinterpret_cast<float2 *>(dst) = make_float2(out[i][j][0], out[i][j][1]);
            }
        }
    }
}

// Zero-based prefill only. Share one phase per position and adjacent pair
// across all 32 query heads, then group 16 heads per KV head for SGEMM.
extern "C" __global__ void phases(float2 *phase) {
    phase[blockIdx.x * 64 + threadIdx.x] = glimmer_phase(blockIdx.x, threadIdx.x);
}

extern "C" __global__ void rotate_queries(const float2 *q, float2 *out, int m, const float2 *phase) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int row = i / 2048, group = i / 1024 % 2;
    const int dst = (group * m + row) * 1024 + i % 1024;
    out[dst] = glimmer_rotate(q[i], phase[row * 64 + i % 64]);
}

// One CTA per (query, head) in a tile of up to 128 queries. Each score
// row spans the entire prefix through the tile end (keys <= 2048).
extern "C" __global__ void causal(float *scores, int first, int keys) {
    const int head = blockIdx.x, tid = threadIdx.x;
    const int valid = first + head / 16 + 1;
    float *row = scores + head * keys;
    float x[8], peak = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = j * 256 + tid;
        x[j] = i < valid ? row[i] : -INFINITY;
        peak = fmaxf(peak, x[j]);
    }
    __shared__ float partial[8];
    const int warp = tid / 32, lane = tid % 32;
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    if (!lane) partial[warp] = peak;
    __syncthreads();
    peak = partial[lane % 8];
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = expf(x[j] - peak);
        sum += x[j];
    }
    __syncthreads(); // Finish reading all warp maxima before reusing partial.
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(~0u, sum, d);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    sum = partial[lane % 8];
    for (int d = 4; d; d /= 2) sum += __shfl_xor_sync(~0u, sum, d);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = j * 256 + tid;
        if (i < keys) row[i] = x[j] / sum;
    }
}

// Undo the KV grouping in scalar units and gate in original token order.
extern "C" __global__ void reassemble(const float *x, const float *gate, float *out, int m) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int row = i / 4096, group = i / 2048 % 2;
    const int src = (group * m + row) * 2048 + i % 2048;
    out[i] = x[src] / (1.f + expf(-gate[i]));
}

__device__ __forceinline__ float block_sum(float, float *, uint32_t, uint32_t);

// One 256-thread block per hidden row. Round the weighted RMSNorm result
// before the residual add, as in the separate normalization and add kernels.
extern "C" __global__ void post_norm_add(const float4 *x, const float4 *w, float4 *out) {
    constexpr int width = 6656, vectors = width / 4;
    __shared__ float red[256];
    const int tid = threadIdx.x, base = blockIdx.x * vectors;
    float partial = 0.f;
    for (int j = tid; j < vectors; j += 256) {
        const float4 v = x[base + j];
        partial += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = rsqrtf(block_sum(partial, red, tid, 256u) / float(width) + 1e-8f);
    __syncthreads();
    for (int j = tid; j < vectors; j += 256) {
        const float4 v = x[base + j], a = w[j], r = out[base + j];
        out[base + j] = make_float4(r.x + __fmul_rn(v.x * inv, a.x),
                                    r.y + __fmul_rn(v.y * inv, a.y),
                                    r.z + __fmul_rn(v.z * inv, a.z),
                                    r.w + __fmul_rn(v.w * inv, a.w));
    }
}
