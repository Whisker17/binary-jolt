#include "f128.cuh"
#include "prime.cuh"

extern "C" void binary_jolt_prime_host(const bjc::PrimeLaunch* request) {
  const auto* a = reinterpret_cast<const bjc::PrimeWord*>(request->a);
  const auto* b = reinterpret_cast<const bjc::PrimeWord*>(request->b);
  auto* out = reinterpret_cast<bjc::PrimeWord*>(request->out);
  out[0] = bjc::prime_accumulate(*request, a, b);
}

extern "C" void binary_jolt_prime_mul_unreduced_host(const bjc::PrimeConstants* constants,
                                                     const bjc::PrimeWord* a,
                                                     const bjc::PrimeWord* b,
                                                     bjc::PrimeWord* out,
                                                     uint64_t* top,
                                                     uint64_t len) {
  for (uint64_t i = 0; i < len; ++i)
    out[i] = bjc::prime_mul_unreduced(a[i], b[i], *constants, top[i]);
}

extern "C" void binary_jolt_f128_product_sum_host(const bjc::F128* a,
                                                  const bjc::F128* b,
                                                  uint64_t len,
                                                  bjc::F128* out) {
  bjc::F128Accumulator acc;
  for (uint64_t i = 0; i < len; ++i) acc.add(a[i], b[i]);
  *out = acc.reduce();
}
