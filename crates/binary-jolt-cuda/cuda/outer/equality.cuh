#pragma once

#include <cstdint>

#include "f128.cuh"
#include "reduce.cuh"

namespace bjc {

using AlignedF128 = F128Lanes<16>;

struct PackedEq {
  const F128* eq;
  uint64_t eq_len;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint64_t hi_len;
  uint32_t lo_bits;
  uint32_t reserved;
};

constexpr unsigned WARP = 0xffffffffu;
constexpr unsigned MOMENT_TILE = 256;

__device__ __forceinline__ bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ uint64_t ldg_u64(const uint64_t* p) {
  return uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(p)));
}

__device__ __forceinline__ F128 load_f128_nc(const F128* p, bool aligned16) {
  if (aligned16) {
    const ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(p));
    return {uint64_t(v.x), uint64_t(v.y)};
  }
  return {ldg_u64(&p->lo), ldg_u64(&p->hi)};
}

__device__ __forceinline__ F128 load_f128(const F128* p, bool aligned16) {
  if (aligned16) {
    const AlignedF128 v = *reinterpret_cast<const AlignedF128*>(p);
    return {v.lo, v.hi};
  }
  return *p;
}

__device__ __forceinline__ void store_f128(F128* p, F128 v, bool aligned16) {
  if (aligned16) {
    *reinterpret_cast<AlignedF128*>(p) = {v.lo, v.hi};
  } else {
    *p = v;
  }
}

__device__ __forceinline__ F128 shfl_f128(F128 v, int src_lane) {
  const unsigned a = __shfl_sync(WARP, unsigned(v.lo), src_lane);
  const unsigned b = __shfl_sync(WARP, unsigned(v.lo >> 32), src_lane);
  const unsigned c = __shfl_sync(WARP, unsigned(v.hi), src_lane);
  const unsigned d = __shfl_sync(WARP, unsigned(v.hi >> 32), src_lane);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ F128 cycle_weight(const PackedEq& eq, uint64_t c) {
  const bool aligned = is_aligned16(eq.eq);
  const uint64_t mask = (uint64_t(1) << eq.lo_bits) - 1;
  return f128_mul(load_f128_nc(eq.eq + eq.lo_offset + (c & mask), aligned),
                  load_f128_nc(eq.eq + eq.hi_offset + (c >> eq.lo_bits), aligned));
}

// Single-moment contraction (leading coefficient only) for checked round 0.
template <class Evaluate>
__device__ __forceinline__ void split_weighted_leading(const PackedEq& eq, uint64_t work,
                                                       F128& leading, Evaluate evaluate) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  const uint64_t low_len = uint64_t(1) << eq.lo_bits;
  if (low_len < MOMENT_TILE || work < MOMENT_TILE) {
    F128Accumulator sum;
    for (uint64_t index = i; index < work; index += stride) {
      evaluate(index, cycle_weight(eq, index), sum);
    }
    leading = f128_add(leading, sum.reduce());
    return;
  }
  const F128* low = eq.eq + eq.lo_offset;
  const F128* high = eq.eq + eq.hi_offset;
  const bool eq_aligned = is_aligned16(eq.eq);
  const unsigned lane = threadIdx.x & 31;
  for (uint64_t base = (i / 32) * MOMENT_TILE; base < work; base += (stride / 32) * MOMENT_TILE) {
    const F128* low_tile = low + (base & (low_len - 1));
    F128Accumulator sum;
    for (unsigned local = lane; local < MOMENT_TILE; local += 32) {
      const uint64_t index = base + local;
      if (index < work) evaluate(index, load_f128_nc(low_tile + local, eq_aligned), sum);
    }
    const F128 hi = load_f128_nc(high + (base >> eq.lo_bits), eq_aligned);
    const F128 moment = warp_reduce_xor(sum.reduce());
    if (lane == 0) leading = f128_add(leading, f128_mul(hi, moment));
  }
}

// Aligned tiles share a high equality factor. Contract the low weights
// before multiplying by the high factor, then reduce each block's triples.
template <class Evaluate>
__device__ __forceinline__ void split_weighted_moments(const PackedEq& eq, uint64_t work,
                                                       bool at_one, F128 (&values)[3],
                                                       Evaluate evaluate) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  const uint64_t low_len = uint64_t(1) << eq.lo_bits;
  if (low_len < MOMENT_TILE || work < MOMENT_TILE) {
    F128Accumulator sums[3];
    for (uint64_t index = i; index < work; index += stride) {
      evaluate(index, cycle_weight(eq, index), sums);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) values[k] = f128_add(values[k], sums[k].reduce());
    return;
  }
  const F128* low = eq.eq + eq.lo_offset;
  const F128* high = eq.eq + eq.hi_offset;
  const bool eq_aligned = is_aligned16(eq.eq);
  const unsigned lane = threadIdx.x & 31;
  for (uint64_t base = (i / 32) * MOMENT_TILE; base < work; base += (stride / 32) * MOMENT_TILE) {
    const F128* low_tile = low + (base & (low_len - 1));
    F128Accumulator sums[3];
    for (unsigned local = lane; local < MOMENT_TILE; local += 32) {
      const uint64_t index = base + local;
      if (index < work) evaluate(index, load_f128_nc(low_tile + local, eq_aligned), sums);
    }
    const F128 hi = load_f128_nc(high + (base >> eq.lo_bits), eq_aligned);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (k == 2 && !at_one) continue;
      const F128 moment = warp_reduce_xor(sums[k].reduce());
      if (lane == 0) values[k] = f128_add(values[k], f128_mul(hi, moment));
    }
  }
}

// Warp-coalesced variant: invokes `evaluate_warp` uniformly across all 32 lanes
// on every full 32-element group inside a tile, and `evaluate_scalar` on tails.
template <class EvaluateWarp, class EvaluateScalar>
__device__ __forceinline__ void split_weighted_moments_warp(const PackedEq& eq, uint64_t work,
                                                            bool at_one, F128 (&values)[3],
                                                            EvaluateWarp evaluate_warp,
                                                            EvaluateScalar evaluate_scalar) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  const uint64_t low_len = uint64_t(1) << eq.lo_bits;
  if (low_len < MOMENT_TILE || work < MOMENT_TILE) {
    F128Accumulator sums[3];
    for (uint64_t index = i; index < work; index += stride) {
      evaluate_scalar(index, cycle_weight(eq, index), sums);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) values[k] = f128_add(values[k], sums[k].reduce());
    return;
  }
  const F128* low = eq.eq + eq.lo_offset;
  const F128* high = eq.eq + eq.hi_offset;
  const bool eq_aligned = is_aligned16(eq.eq);
  const unsigned lane = threadIdx.x & 31;
  for (uint64_t base = (i / 32) * MOMENT_TILE; base < work; base += (stride / 32) * MOMENT_TILE) {
    const F128* low_tile = low + (base & (low_len - 1));
    F128Accumulator sums[3];
    for (unsigned chunk = 0; chunk < MOMENT_TILE; chunk += 32) {
      const uint64_t group_base = base + chunk;
      if (group_base + 32 <= work) {
        evaluate_warp(group_base, low_tile + chunk, eq_aligned, lane, sums);
      } else if (group_base < work) {
        const uint64_t index = group_base + lane;
        if (index < work) {
          evaluate_scalar(index, load_f128_nc(low_tile + chunk + lane, eq_aligned), sums);
        }
      }
    }
    const F128 hi = load_f128_nc(high + (base >> eq.lo_bits), eq_aligned);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (k == 2 && !at_one) continue;
      const F128 moment = warp_reduce_xor(sums[k].reduce());
      if (lane == 0) values[k] = f128_add(values[k], f128_mul(hi, moment));
    }
  }
}

}  // namespace bjc
