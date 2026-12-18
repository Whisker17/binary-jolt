// Launch geometry, scalar operands and the single-kernel grid reduction shared by
// every kernel.
//
// Launchers are `extern "C"` host functions that take the stream as an opaque
// pointer and return `cudaGetLastError()` after their one launch; `src/device/ffi.rs`
// declares them. Kernels walk their range with a grid-stride loop, so the grid is
// capped and every thread reaches the block reduction.

#pragma once
#include <cstdint>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include "f128.cuh"

namespace bjg {

using F128 = bjc::F128Lanes<16>;
using F128Accumulator = bjc::F128ProductSum<F128>;
static_assert(sizeof(F128) == 16);

// ptxas 13.4 can only fold clmad operands it knows. The kernel argument zero
// masks each multiplicand, including the Karatsuba cross terms.
struct F128Mul {
  uint64_t zero;

  __device__ __forceinline__ F128 operator()(F128 a, F128 b) const {
    return bjc::f128_mul(a, b, zero);
  }
};

constexpr unsigned kBlockThreads = 256;
constexpr unsigned kWarps = kBlockThreads / 32;
constexpr uint64_t kMaxBlocks = 4096;

inline unsigned grid_for(uint64_t work) {
  uint64_t blocks = (work + kBlockThreads - 1) / kBlockThreads;
  if (blocks == 0) blocks = 1;
  return unsigned(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

// A grid for a kernel that ends in `grid_xor<N>`: at most one partial per
// block and output fits in the `partials` F128 entries of the scratch region.
inline unsigned reduction_grid(uint64_t work, uint64_t partials, unsigned n) {
  uint64_t cap = partials / n;
  unsigned grid = grid_for(work);
  return unsigned(grid < cap ? grid : (cap == 0 ? 1 : cap));
}

__host__ __device__ inline F128 f128_from(uint64_t lo, uint64_t hi) { return {lo, hi}; }

// The multiplier every launcher passes; the zero is a kernel argument by design.
inline F128Mul multiplier() { return F128Mul{0}; }

// A scalar operand: one entry of a device table written by earlier stream work
// (a transcript challenge), or, when `entry` is null, a value fixed at launch.
__device__ __forceinline__ F128 scalar(const F128* entry, F128 value) {
  return entry != nullptr ? *entry : value;
}

__device__ __forceinline__ uint64_t global_thread() {
  return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ uint64_t grid_stride() { return uint64_t(gridDim.x) * blockDim.x; }

// Sums each `v[k]` over the block; warp 0 holds the totals afterwards. Every
// thread of the block must call it. The leading barrier lets a kernel call it twice.
template <int N>
__device__ __forceinline__ void block_reduce(F128 (&v)[N]) {
  __shared__ F128 warp_sums[N][kWarps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < N; ++k) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v[k] = f128_add(v[k], shuffle_xor(v[k], offset));
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) warp_sums[k][warp] = v[k];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    F128 s = lane < kWarps ? warp_sums[k][lane] : F128{0, 0};
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) s = f128_add(s, shuffle_xor(s, offset));
    v[k] = s;
  }
}

// The per-context reduction scratch: one F128 partial per block and output, then
// a block counter. The host zeroes the counter once when the context is created,
// and the last block of every reduction resets it, so no launch clears it.
struct Scratch {
  F128* partials;
  unsigned* counter;
};

__host__ __device__ inline Scratch scratch_at(void* base, uint64_t partials) {
  F128* p = static_cast<F128*>(base);
  return {p, reinterpret_cast<unsigned*>(p + partials)};
}

// Every thread participates. Returns true only on the last block's first
// thread, with the grid totals stored in its `v`.
template <int N>
__device__ __forceinline__ bool grid_xor(F128 (&v)[N], Scratch scratch) {
  __shared__ bool last;
  block_reduce<N>(v);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) scratch.partials[blockIdx.x * N + k] = v[k];
    // The last arrival acquires every preceding block's partials.
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*scratch.counter);
    last = counter.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return false;
  F128 s[N];
#pragma unroll
  for (int k = 0; k < N; ++k) s[k] = {0, 0};
  for (unsigned b = threadIdx.x; b < gridDim.x; b += blockDim.x) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      // L2 loads: the other blocks' partials are not in this SM's L1.
      ulonglong2 partial = __ldcg(reinterpret_cast<const ulonglong2*>(&scratch.partials[b * N + k]));
      s[k] = f128_add(s[k], F128{partial.x, partial.y});
    }
  }
  block_reduce<N>(s);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) v[k] = s[k];
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*scratch.counter);
    counter.store(0, cuda::memory_order_relaxed);
    return true;
  }
  return false;
}

}  // namespace bjg
