// Paired grouped-query attention. Each block handles two query heads
// at the same position, sharing one KV head and one causal window.
// Retain the scalar path's FP32 dot order, halving reductions, split
// boundaries, online rescaling and position order for each value channel.
template <int D>
__device__ __forceinline__ void paired_sdpa(const float* q, unsigned seq, unsigned p,
                                            const unsigned char* kv, float* out, float* partials,
                                            float2* maxsums, const SdpaMeta* m) {
  constexpr int H = 2, C = D / 128;
  const unsigned tid = threadIdx.x, token = blockIdx.x, qh = blockIdx.y;
  const unsigned kh = qh / (m->num_q_heads / m->num_kv_heads);
  const auto table =
      reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(m) + m->table_off) +
      seq * m->page_stride;
  const unsigned first = m->window && p + 1 > m->window ? p + 1 - m->window : 0;
  const unsigned len = p - first + 1, per = (len + m->splits - 1) / m->splits;
  const unsigned begin = blockIdx.z * per, end = min(begin + per, len);
  const size_t row = static_cast<size_t>(token) * m->num_q_heads + qh;
  // Head offsets fit u32: KV heads cannot outnumber query heads
  // (grid.y <= 65535), and D <= 512. Page offsets below need size_t.
  const size_t vh = (m->unified ? kh : m->num_kv_heads + kh) * D * 2u;
  __shared__ float query[H][D];
  // Separate the max (weights) and sum workspaces: no barrier orders
  // the last max read against the first write of the sum reduction.
  __shared__ float weights[H][128], reduction[H][128];
  __shared__ size_t base[128];
  float acc[H][C] = {}, sum[H] = {}, high[H];
#pragma unroll
  for (int h = 0; h < H; h++) {
    high[h] = -1e38f;
#pragma unroll
    for (int i = 0; i < C; i++) query[h][tid + i * 128] = q[(row + h) * D + tid + i * 128];
  }
  __syncthreads();
  for (unsigned chunk = begin; chunk < end; chunk += 128) {
    const bool valid = chunk + tid < end;
    float score[H];
#pragma unroll
    for (int h = 0; h < H; h++) score[h] = -1e38f;
    if (valid) {
      unsigned at = first + chunk + tid;
      size_t off = static_cast<size_t>(table[at / m->block_tokens]) * m->page_size +
                   static_cast<size_t>(at % m->block_tokens) * m->bytes_per_token + m->slot_off;
      base[tid] = off + vh;
      auto k = reinterpret_cast<const uint4*>(kv + off + kh * D * 2u);
      float dot[H][4] = {};
#pragma unroll 4
      for (int b = 0; b < D / 8; b++) {
        uint4 packed = k[b];
        unsigned parts[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&parts[j]));
#pragma unroll
          for (int h = 0; h < H; h++) {
            const float* qs = &query[h][8 * b + 2 * j];
            dot[h][j] += qs[0] * f.x + qs[1] * f.y;
          }
        }
      }
#pragma unroll
      for (int h = 0; h < H; h++)
        score[h] = ((dot[h][0] + dot[h][1]) + (dot[h][2] + dot[h][3])) * m->scale;
    }
#pragma unroll
    for (int h = 0; h < H; h++) weights[h][tid] = score[h];
    __syncthreads();
#pragma unroll
    for (int stride = 64; stride; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (int h = 0; h < H; h++)
          weights[h][tid] = fmaxf(weights[h][tid], weights[h][tid + stride]);
      }
      __syncthreads();
    }
    float scale[H], w[H];
#pragma unroll
    for (int h = 0; h < H; h++) {
      float next = fmaxf(high[h], weights[h][0]);
      scale[h] = __expf(high[h] - next);
      high[h] = next;
      w[h] = valid ? __expf(score[h] - next) : 0.0f;
      reduction[h][tid] = w[h];
    }
    __syncthreads();
#pragma unroll
    for (int stride = 64; stride; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (int h = 0; h < H; h++) reduction[h][tid] += reduction[h][tid + stride];
      }
      __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < H; h++) {
      sum[h] = sum[h] * scale[h] + reduction[h][0];
      weights[h][tid] = w[h];
#pragma unroll
      for (int j = 0; j < C; j++) acc[h][j] *= scale[h];
    }
    __syncthreads();
    // All 128 threads own adjacent pairs (D=256) or quads (D=512).
    unsigned count = min(128u, end - chunk);
#pragma unroll 4
    for (unsigned i = 0; i < count; i++) {
      const auto v = reinterpret_cast<const __nv_bfloat162*>(kv + base[i]) + tid * (C / 2);
#pragma unroll
      for (int j = 0; j < C / 2; j++) {
        float2 val = __bfloat1622float2(v[j]);
#pragma unroll
        for (int h = 0; h < H; h++) {
          float wi = weights[h][i];
          if (wi != 0.0f) {
            acc[h][2 * j] += wi * val.x;
            acc[h][2 * j + 1] += wi * val.y;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int h = 0; h < H; h++) {
    size_t index = (row + h) * m->splits + blockIdx.z;
    float* dst = m->splits == 1 ? out + (row + h) * D : partials + index * D;
    float factor = m->splits == 1 ? 1.0f / sum[h] : 1.0f;
#pragma unroll
    for (int j = 0; j < C; j++) dst[tid * C + j] = acc[h][j] * factor;
    if (tid == 0 && m->splits > 1) maxsums[index] = make_float2(high[h], sum[h]);
  }
}
