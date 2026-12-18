#pragma once
#include "f128.cuh"
#include "prime/prime.cuh"
#include "round_recipes.cuh"

#ifdef __CUDACC__
#define BJC_RECIPE_FIELD_INLINE __host__ __device__ __forceinline__
#else
#define BJC_RECIPE_FIELD_INLINE inline
#endif

namespace bjc_recipe {
struct ParentIndexOps {
  using Value = uint64_t;
  BJC_RECIPE_FIELD_INLINE Value add(Value a, Value b) const { return a + b; }
  BJC_RECIPE_FIELD_INLINE Value mul(Value a, Value b) const { return a * b; }
  BJC_RECIPE_FIELD_INLINE Value div(Value a, Value b) const { return a / b; }
  BJC_RECIPE_FIELD_INLINE Value rem(Value a, Value b) const { return a % b; }
};

struct BinaryOps {
  using Value = bjc::F128;
  BJC_RECIPE_FIELD_INLINE Value one() const { return {1, 0}; }
  BJC_RECIPE_FIELD_INLINE Value add(Value a, Value b) const { return bjc::f128_add(a, b); }
  BJC_RECIPE_FIELD_INLINE Value sub(Value a, Value b) const { return bjc::f128_add(a, b); }
  BJC_RECIPE_FIELD_INLINE Value mul(Value a, Value b) const { return bjc::f128_mul(a, b); }
  BJC_RECIPE_FIELD_INLINE Value mul_x(Value a) const {
    return {(a.lo << 1) ^ ((a.hi >> 63) * 0x87), (a.hi << 1) | (a.lo >> 63)};
  }
};

struct PrimeOps {
  using Value = bjc::PrimeWord;
  const bjc::PrimeConstants& constants;
  BJC_RECIPE_FIELD_INLINE Value one() const { return constants.r; }
  BJC_RECIPE_FIELD_INLINE Value add(Value a, Value b) const {
    return bjc::prime_add(a, b, constants);
  }
  BJC_RECIPE_FIELD_INLINE Value sub(Value a, Value b) const {
    return bjc::prime_sub(a, b, constants);
  }
  BJC_RECIPE_FIELD_INLINE Value mul(Value a, Value b) const {
    return bjc::prime_mul(a, b, constants);
  }
};
}
#undef BJC_RECIPE_FIELD_INLINE
