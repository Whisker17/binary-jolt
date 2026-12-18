// Warp-level and block-wide XOR reductions of F128 lanes. Under Blackwell
// (`__CUDA_ARCH__ >= 1000`), warp reductions use `__reduce_xor_sync` (four
// 32-bit ops) with exact participant masks; older architectures use a
// butterfly of `__shfl_xor_sync`.

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "f128.cuh"

namespace bjc {

// Threads per block of every reducing launch.
constexpr unsigned REDUCE_THREADS = 256;
constexpr unsigned REDUCE_WARPS = REDUCE_THREADS / 32;
constexpr unsigned REDUCE_WARP_MASK = (1u << REDUCE_WARPS) - 1u;

// XOR-reduces `v` across a power-of-two aligned subgroup of `Width` lanes
// named by its exact participant `mask`, broadcasting the result to every
// participating lane. Every lane in `mask` must call it with the same `mask`.
template <unsigned Width, typename Field = F128>
__device__ __forceinline__ Field warp_reduce_xor_subgroup(Field v, unsigned mask) {
  static_assert(Width >= 1 && Width <= 32 && (Width & (Width - 1)) == 0,
                "subgroup width must be a power of two in [1, 32]");
  if constexpr (Width == 1) {
    (void)mask;
    return v;
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned a = __reduce_xor_sync(mask, unsigned(v.lo));
    unsigned b = __reduce_xor_sync(mask, unsigned(v.lo >> 32));
    unsigned c = __reduce_xor_sync(mask, unsigned(v.hi));
    unsigned d = __reduce_xor_sync(mask, unsigned(v.hi >> 32));
    return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
#else
#pragma unroll
    for (int offset = int(Width >> 1); offset; offset >>= 1) {
      unsigned a = __shfl_xor_sync(mask, unsigned(v.lo), offset, int(Width));
      unsigned b = __shfl_xor_sync(mask, unsigned(v.lo >> 32), offset, int(Width));
      unsigned c = __shfl_xor_sync(mask, unsigned(v.hi), offset, int(Width));
      unsigned d = __shfl_xor_sync(mask, unsigned(v.hi >> 32), offset, int(Width));
      v = f128_add(v, Field{uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)});
    }
    return v;
#endif
  }
}

// XOR-reduces `v` across all 32 lanes of the warp, broadcasting the result to
// every lane. Every lane of the warp must call it.
template <typename Field = F128>
__device__ __forceinline__ Field warp_reduce_xor(Field v) {
  return warp_reduce_xor_subgroup<32>(v, 0xffffffffu);
}

// XOR-reduces `N` values across a full 256-thread block into `out[0..N]`. Every
// thread must call it: the warp reductions name exact participant masks and
// the barrier is unconditional.
template <int N>
__device__ __forceinline__ void block_reduce(F128 (&values)[N], F128* out) {
  __shared__ F128 warps[N][REDUCE_WARPS];
#pragma unroll
  for (int lane = 0; lane < N; ++lane) {
    values[lane] = warp_reduce_xor(values[lane]);
    if ((threadIdx.x & 31) == 0) warps[lane][threadIdx.x / 32] = values[lane];
  }
  __syncthreads();
  if (threadIdx.x < REDUCE_WARPS) {
#pragma unroll
    for (int lane = 0; lane < N; ++lane) {
      F128 value =
          warp_reduce_xor_subgroup<REDUCE_WARPS>(warps[lane][threadIdx.x], REDUCE_WARP_MASK);
      if (threadIdx.x == 0) out[lane] = value;
    }
  }
}

}  // namespace bjc
