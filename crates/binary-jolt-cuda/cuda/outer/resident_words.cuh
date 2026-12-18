#pragma once

#include <cstdint>

constexpr uint8_t LANE_RIGHT_KEY_BIT = 1;
constexpr uint8_t LANE_LESS_THAN = 2;
constexpr uint8_t LANE_IRREGULAR = 4;
constexpr uint8_t LANE_ZERO = 8;
constexpr uint8_t LANE_CONSTANT_A = 16;
constexpr uint8_t LANE_CONSTANT_B = 32;

#ifdef __CUDACC__
#define BJC_RESIDENT_FN __host__ __device__ __forceinline__
#else
#define BJC_RESIDENT_FN inline
#endif

// Call after checking C = A & B and cancelling the two theta corrections.
BJC_RESIDENT_FN uint8_t resident_flags(uint64_t a, uint64_t b, bool right_key, bool less_than) {
  if (!(a | b | right_key | less_than)) return LANE_ZERO;
  return (right_key ? LANE_RIGHT_KEY_BIT : 0) | (less_than ? LANE_LESS_THAN : 0) |
         (!a || a == ~uint64_t(0) ? LANE_CONSTANT_A : 0) |
         (!right_key && (!b || b == ~uint64_t(0)) ? LANE_CONSTANT_B : 0);
}

#undef BJC_RESIDENT_FN
