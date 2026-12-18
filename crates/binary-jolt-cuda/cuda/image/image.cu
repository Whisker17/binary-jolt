#include <cstdint>
#include <cuda_runtime.h>
#include "f128.cuh"
#include "reduce.cuh"
#include "preload.cuh"

using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

struct ImageArgs {
  uint64_t source, source_len, factors, factors_len;
  uint64_t h, r, bank_len, next_h, next_r, next_len;
  uint64_t partials, partials_len, out, out_len, entries, offset;
  uint32_t split, blocks, lanes, bind, kind, reserved;
  F128 challenge;
};
static_assert(sizeof(ImageArgs) == 168, "Rust image launch ABI");

__device__ __forceinline__ F128 interpolate(F128 a, F128 b, F128 x) {
  return f128_add(a, f128_mul(x, f128_add(a,b)));
}

__device__ __forceinline__ F128 split_weight(const F128* factors, uint64_t index, uint32_t split) {
  const uint64_t low = 1ull << split;
  return f128_mul(factors[index & (low - 1)], factors[low + (index >> split)]);
}

__global__ void image_prepare(ImageArgs a) {
  const auto* words = reinterpret_cast<const uint64_t*>(a.source);
  const auto* factors = reinterpret_cast<const F128*>(a.factors);
  auto* h = reinterpret_cast<F128*>(a.h);
  auto* r = reinterpret_cast<F128*>(a.r);
  const uint64_t half_entries = (1ull << a.split) + (a.entries >> a.split);
  F128 sums[3] = {{0,0}, {0,0}, {0,0}};
  for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < a.entries;
       j += uint64_t(gridDim.x) * blockDim.x) {
    F128 address = split_weight(factors, (j + a.offset) & (a.entries - 1), a.split);
    address = f128_mul(address, factors[half_entries + (j >= a.entries - a.offset)]);
    F128 word = {0,0};
    const uint64_t raw = words[j];
#pragma unroll
    for (unsigned byte = 0; byte < 8; ++byte) {
      word = f128_add(word, factors[half_entries + 2 + 256 * byte + ((raw >> (8 * byte)) & 255)]);
    }
    h[j] = address;
    r[j] = word;
    sums[0] = f128_add(sums[0], f128_mul(address, word));
  }
  bjc::block_reduce<3>(sums, reinterpret_cast<F128*>(a.partials) + 3 * blockIdx.x);
}

__global__ void image_pair_round(ImageArgs a) {
  const auto* h = reinterpret_cast<const F128*>(a.h);
  const auto* r = reinterpret_cast<const F128*>(a.r);
  auto* next_h = reinterpret_cast<F128*>(a.next_h);
  auto* next_r = reinterpret_cast<F128*>(a.next_r);
  F128 sums[3] = {{0,0}, {0,0}, {0,0}};
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < a.entries / 2;
       p += uint64_t(gridDim.x) * blockDim.x) {
    F128 h0, h1, r0, r1;
    if (a.bind) {
      h0 = interpolate(h[4*p],h[4*p+1],a.challenge);
      h1 = interpolate(h[4*p+2],h[4*p+3],a.challenge);
      r0 = interpolate(r[4*p],r[4*p+1],a.challenge);
      r1 = interpolate(r[4*p+2],r[4*p+3],a.challenge);
      next_h[2*p] = h0; next_h[2*p+1] = h1;
      next_r[2*p] = r0; next_r[2*p+1] = r1;
    } else {
      h0 = h[2*p]; h1 = h[2*p+1]; r0 = r[2*p]; r1 = r[2*p+1];
    }
    sums[0] = f128_add(sums[0],f128_mul(h0,r0));
    sums[1] = f128_add(sums[1],f128_mul(f128_add(h0,h1),f128_add(r0,r1)));
    sums[2] = f128_add(sums[2],f128_mul(h1,r1));
  }
  bjc::block_reduce<3>(sums,reinterpret_cast<F128*>(a.partials)+3*blockIdx.x);
}

__global__ void image_pair_finish(ImageArgs a) {
  const auto* h = reinterpret_cast<const F128*>(a.h);
  const auto* r = reinterpret_cast<const F128*>(a.r);
  auto* out = reinterpret_cast<F128*>(a.out);
  out[0] = interpolate(h[0],h[1],a.challenge);
  out[1] = interpolate(r[0],r[1],a.challenge);
}

// The same raw packed-face extractor is used irrespective of the relation that
// owns the rows; no word-lift weight can discard an unopened packed lane.
// One pass per CTA: loads each 256-bit row once into shared memory, computes
// each row's split weight once, and accumulates all 256 lanes in parallel.
__global__ void columns_kernel(ImageArgs a) {
  __shared__ F128 s_weight[256];
  __shared__ uint32_t s_words[8][257];
  const auto* words = reinterpret_cast<const uint64_t*>(a.source);
  const auto* factors = reinterpret_cast<const F128*>(a.factors);
  const unsigned y = threadIdx.x;
  const unsigned word = y >> 5;
  const unsigned lane = y & 31;
  const bool vec_aligned = (a.source & 15) == 0;
  F128 sum = {0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * 256; tile < a.entries;
       tile += uint64_t(gridDim.x) * 256) {
    const uint64_t remain = a.entries - tile;
    const unsigned tile_rows = remain < 256 ? unsigned(remain) : 256u;
    if (y < tile_rows) s_weight[y] = split_weight(factors, tile + y, a.split);
    if (vec_aligned) {
      const auto* vecs = reinterpret_cast<const uint4*>(words + 4 * tile);
      const unsigned total_vecs = 2 * tile_rows;
#pragma unroll
      for (unsigned c = 0; c < 2; ++c) {
        const unsigned idx = c * 256 + y;
        if (idx < total_vecs) {
          const uint4 v = vecs[idx];
          const unsigned r = idx >> 1;
          const unsigned half = (idx & 1) << 2;
          s_words[half][r] = v.x;
          s_words[half + 1][r] = v.y;
          s_words[half + 2][r] = v.z;
          s_words[half + 3][r] = v.w;
        }
      }
    } else {
      const auto* tile_words = words + 4 * tile;
      const unsigned total_words = 4 * tile_rows;
#pragma unroll
      for (unsigned c = 0; c < 4; ++c) {
        const unsigned idx = c * 256 + y;
        if (idx < total_words) {
          const uint64_t v = tile_words[idx];
          const unsigned r = idx >> 2;
          const unsigned w2 = (idx & 3) << 1;
          s_words[w2][r] = uint32_t(v);
          s_words[w2 + 1][r] = uint32_t(v >> 32);
        }
      }
    }
    __syncthreads();
    for (unsigned j = 0; j < tile_rows; ++j) {
      // Uniform across the warp: each warp reads one 32-bit lane word.
      const uint32_t bits = s_words[word][j];
      if (bits) {
        const uint64_t mask = -uint64_t((bits >> lane) & 1u);
        sum.lo ^= s_weight[j].lo & mask;
        sum.hi ^= s_weight[j].hi & mask;
      }
    }
    __syncthreads();
  }
  reinterpret_cast<F128*>(a.partials)[256ull * blockIdx.x + y] = sum;
}

__global__ void image_reduce(ImageArgs a) {
  const unsigned lane = threadIdx.x;
  if (lane >= a.lanes) return;
  const auto* partials = reinterpret_cast<const F128*>(a.partials);
  F128 sum = {0,0};
  for (unsigned b = 0; b < a.blocks; ++b) sum = f128_add(sum,partials[a.lanes*b+lane]);
  reinterpret_cast<F128*>(a.out)[lane] = sum;
}

extern "C" int binary_jolt_launch_image(cudaStream_t stream, const ImageArgs* ptr) {
  if (!ptr) return int(cudaErrorInvalidValue);
  const ImageArgs a = *ptr;
  if (!a.entries || (a.entries & (a.entries - 1)) || a.entries > (1ull << 26) || !a.blocks || a.blocks > 4096)
    return int(cudaErrorInvalidValue);
  switch (a.kind) {
    case 0:
      if (!a.source || !a.factors || !a.h || !a.r || !a.partials || a.entries > a.source_len || a.entries > a.bank_len ||
          a.offset >= a.entries || a.split > 13 || (1ull << a.split)+(a.entries >> a.split)+2050 > a.factors_len ||
          3ull*a.blocks > a.partials_len) return int(cudaErrorInvalidValue);
      image_prepare<<<a.blocks,256,0,stream>>>(a); break;
    case 1:
      if (!a.h || !a.r || !a.partials || a.entries < 2 || a.entries*(a.bind ? 2 : 1) > a.bank_len ||
          (a.bind && (!a.next_h || !a.next_r || a.entries > a.next_len)) || 3ull*a.blocks > a.partials_len)
        return int(cudaErrorInvalidValue);
      image_pair_round<<<a.blocks,256,0,stream>>>(a); break;
    case 2:
      if (!a.h || !a.r || !a.out || a.bank_len < 2 || a.out_len < 2) return int(cudaErrorInvalidValue);
      image_pair_finish<<<1,1,0,stream>>>(a); break;
    case 3:
      if (!a.source || !a.factors || !a.partials || 4*a.entries > a.source_len || a.entries > (1ull << 24) || a.split > 12 || (1ull << a.split) > a.entries ||
          (1ull << a.split)+(a.entries >> a.split) > a.factors_len || 256ull*a.blocks > a.partials_len)
        return int(cudaErrorInvalidValue);
      columns_kernel<<<a.blocks,256,0,stream>>>(a); break;
    case 4:
      if (!a.partials || !a.out || !a.lanes || a.lanes > 256 || a.lanes > a.out_len || uint64_t(a.lanes)*a.blocks > a.partials_len)
        return int(cudaErrorInvalidValue);
      image_reduce<<<1,256,0,stream>>>(a); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_image() {
  return binary_jolt_preload(image_prepare, image_pair_round, image_pair_finish,
                             columns_kernel, image_reduce);
}
