#pragma once

#include "f128.cuh"

#ifdef __CUDACC__
#define BJC_RECORD_INLINE __device__ __forceinline__
#else
#define BJC_RECORD_INLINE inline
#endif

namespace bjc_record_weights {
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

BJC_RECORD_INLINE F128 equality(const F128* values, const uint64_t* plan, uint64_t index) {
  const uint64_t offset = plan[0], mask = plan[1], shift = plan[2];
  return f128_mul(values[offset + (index & mask)], values[offset + mask + 1 + (index >> shift)]);
}

// Shared with the Rust packer in bitz/certificate/projection.rs.
BJC_RECORD_INLINE F128 weight_at(const uint64_t*& group, const F128* values, uint64_t record) {
  const uint64_t windows = group[3];
  const bool shifted = group[4] != 0;
  const uint64_t* entries = group + 7;
  const uint64_t* factors = group;
  group = entries + (shifted ? 3 : 2) * windows;

  if (shifted) {
    F128 coefficient{};
    bool active = false;
    for (; entries < group; entries += 3) {
      if (record < entries[0]) {
        coefficient = f128_add(coefficient, values[entries[2] + (record & entries[1])]);
        active = true;
      }
    }
    if (!active) return {};
    const uint64_t high = (factors[5] + record) >> factors[6];
    return f128_mul(coefficient, equality(values, factors, high));
  }

  const uint64_t low = factors[5], span = factors[6];
  const uint64_t begin = record & ~(span - 1);
  const uint64_t local = record - begin;
  uint64_t first = 0, last = windows;
  while (first < last) {
    const uint64_t middle = first + (last - first) / 2;
    if (entries[2 * middle] < begin) first = middle + 1;
    else last = middle;
  }
  if (first == windows || entries[2 * first] != begin) return {};

  F128 coefficient{};
  const uint64_t bucket = local & (low - 1);
  do {
    coefficient = f128_add(coefficient, values[entries[2 * first + 1] + bucket]);
    ++first;
  } while (first < windows && entries[2 * first] == begin);
  return f128_mul(coefficient, equality(values, factors, local / low));
}

BJC_RECORD_INLINE F128 weight_sum(const uint64_t* group, const F128* values, uint64_t record,
                                  uint64_t count) {
  F128 total{};
  for (uint64_t i = 0; i < count; ++i)
    total = f128_add(total, weight_at(group, values, record));
  return total;
}
}  // namespace bjc_record_weights

#undef BJC_RECORD_INLINE
