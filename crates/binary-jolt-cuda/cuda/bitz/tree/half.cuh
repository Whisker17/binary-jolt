#pragma once

#include "tree.cuh"
#include "reduce.cuh"

namespace bjc_tree {

constexpr unsigned HALF_BUCKET_PATTERNS = 256;
static_assert(HALF_BUCKET_PATTERNS == bjc::REDUCE_THREADS);
static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit atomicXor limb");
using HalfBucketWords = uint64_t[4][2][HALF_BUCKET_PATTERNS];

struct HalfBucketScratch {
  HalfBucketWords upper, lower;
  uint64_t upper0[2][HALF_BUCKET_PATTERNS];
};

__host__ __device__ __forceinline__ bool uses_half_buckets(const BitzTreeStep& s) {
  const BitzTreeArgs& a = s.a;
  // Each tile amortizes evaluating both halves for all 256 patterns.
  return a.arity == 4 && s.round == ROUND_PACKED && s.bind == BIND_NONE && a.n[3] == 0 &&
         a.n[4] == 1 && a.n[6] >= 1024 && (a.n[2] >> 2) >= 1024;
}

__device__ __forceinline__ F128 half_bucket_load(const HalfBucketWords& words,
                                                unsigned node, unsigned pattern) {
  return {words[node][0][pattern], words[node][1][pattern]};
}

__device__ __forceinline__ void half_bucket_evals(bool at_one, const F128* table,
                                                  unsigned pattern, F128 (&e)[4]) {
  const F128 lo[]{table[pattern & 3], table[4 + ((pattern >> 4) & 3)]};
  const F128 hi[]{table[(pattern >> 2) & 3], table[4 + (pattern >> 6)]};
  evals<2>(at_one, lo, hi, e);
}

// Each child has two bound bits on each side of the pair. Cache the upper
// two children's product by their eight-bit pattern and accumulate its
// inner-weighted evaluations by the lower two children's pattern. The
// lower product then needs one evaluation per bucket under one outer weight.
__device__ void half_bucket_sums(const BitzTreeStep& s, uint64_t block, bjc::BitzBitReader& reader,
                                 HalfBucketScratch& scratch, F128 (&sums)[4]) {
  const BitzTreeArgs& a = s.a;
  const uint64_t columns = a.n[2] >> 2, groups = a.n[1] >> 2, inner = a.n[6];
  const uint64_t span = inner < columns ? inner : columns;
  const uint64_t units = groups * (columns >> log2_exact(span));
  const unsigned group_log = log2_exact(groups), inner_log = log2_exact(inner);
  const F128* eq = fields(a.p[2]) + s.equality;
  const bool at_one = round_at_one(s);
  const unsigned pattern = threadIdx.x;
  for (uint64_t unit = block; unit < units; unit += a.n[7]) {
    const uint64_t group = unit & (groups - 1);
    const uint64_t first = (unit >> group_log) * span;
    const uint64_t first_pair = group * columns + first;
    const F128* table = fields(a.p[0]) + 16 * group;
    F128 e[4];
    half_bucket_evals(at_one, table + 8, pattern, e);
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
      scratch.upper[k][0][pattern] = e[k].lo;
      scratch.upper[k][1][pattern] = e[k].hi;
      scratch.lower[k][0][pattern] = 0;
      scratch.lower[k][1][pattern] = 0;
    }
    scratch.upper0[0][pattern] = 0;
    scratch.upper0[1][pattern] = 0;
    __syncthreads();
    F128 unit_weight{};
    F128 zero_lower[4]{};
    for (uint64_t offset = threadIdx.x; offset < span; offset += HALF_BUCKET_PATTERNS) {
      const uint64_t column = first + offset;
      uint64_t lo[4], hi[4];
      paired_patterns<4>(a, group, 4 * column, 2, reader, lo, hi);
      const unsigned lower = unsigned(lo[0] | (hi[0] << 2) | (lo[1] << 4) | (hi[1] << 6));
      const unsigned upper = unsigned(lo[2] | (hi[2] << 2) | (lo[3] << 4) | (hi[3] << 6));
      const F128 weight = eq[(first_pair + offset) & (inner - 1)];
      if (!(lower | upper)) {
        unit_weight = f128_add(unit_weight, weight);
        continue;
      }
      if (!lower) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
          zero_lower[k] = f128_add(zero_lower[k],
                                   f128_mul(weight, half_bucket_load(scratch.upper, k, upper)));
        continue;
      }
      if (!upper) {
        atomicXor(reinterpret_cast<unsigned long long*>(&scratch.upper0[0][lower]), weight.lo);
        atomicXor(reinterpret_cast<unsigned long long*>(&scratch.upper0[1][lower]), weight.hi);
        continue;
      }
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) {
        const F128 value = f128_mul(weight, half_bucket_load(scratch.upper, k, upper));
        atomicXor(reinterpret_cast<unsigned long long*>(&scratch.lower[k][0][lower]), value.lo);
        atomicXor(reinterpret_cast<unsigned long long*>(&scratch.lower[k][1][lower]), value.hi);
      }
    }
    __syncthreads();
    half_bucket_evals(at_one, table, pattern, e);
    const F128 u0{scratch.upper0[0][pattern], scratch.upper0[1][pattern]};
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
      const F128 acc = f128_add(half_bucket_load(scratch.lower, k, pattern), u0);
      e[k] = f128_add(f128_add(unit_weight, zero_lower[k]), f128_mul(acc, e[k]));
    }
    // Only lane zero writes the reduction and consumes it below.
    F128 reduced[4];
    bjc::block_reduce<4>(e, reduced);
    if (!threadIdx.x) {
      const F128 outer = eq[inner + (first_pair >> inner_log)];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) sums[k] = f128_add(sums[k], f128_mul(outer, reduced[k]));
    }
  }
  // Each next tile has a barrier before it reduces. Order the caller's reduction too.
  __syncthreads();
}

}  // namespace bjc_tree
