#pragma once
#include "prime/prime.cuh"

#ifdef __CUDACC__
#define BJC_BIGINT_INLINE __host__ __device__ __forceinline__
#else
#define BJC_BIGINT_INLINE inline
#endif

namespace bjc_bigint {
BJC_BIGINT_INLINE bool wide(const uint64_t* c) { return uint32_t(c[5]) == 0; }
// The high half counts the class rows outside this span.
BJC_BIGINT_INLINE uint64_t column_stride(const uint64_t* c) { return c[2] + (c[5] >> 32); }

struct Limbs {
  const uint64_t* words;
  uint64_t stride;
  // Adjacent unaligned quotient slices share the preceding slice's high word.
  bool cached = false;
  uint64_t index = 0, high = 0;

  BJC_BIGINT_INLINE uint64_t read(uint64_t bit, unsigned width) {
    const unsigned shift = unsigned(bit % 64);
    const uint64_t word = bit / 64;
    uint64_t value = (cached && index == word ? high : words[word * stride]) >> shift;
    cached = width > 64 - shift;
    if (cached) {
      index = word + 1;
      high = words[index * stride];
      value |= high << (64 - shift);
    }
    return value & (~uint64_t(0) >> (64 - width));
  }
};

BJC_BIGINT_INLINE uint64_t slice_words(const uint64_t* words, uint64_t stride, uint64_t bit,
                                       unsigned width) {
  return Limbs{words, stride}.read(bit, width);
}

BJC_BIGINT_INLINE Limbs limbs(uint64_t payload, uint64_t metadata, const uint64_t* c,
                              uint64_t row) {
  const bool live = row < c[2];
  const uint64_t base = live ? payload + c[0] : metadata + c[6];
  return {reinterpret_cast<const uint64_t*>(base) + (live ? row : 0), live ? column_stride(c) : 1};
}

BJC_BIGINT_INLINE uint64_t slice(uint64_t payload, uint64_t metadata, const uint64_t* c,
                                 uint64_t row, uint64_t bit, unsigned width) {
  return limbs(payload, metadata, c, row).read(bit, width);
}

// Nonconstant form words use c*R². The sum of the u64 products fits in 256 bits,
// so two Montgomery products return the form in the fold banks' c*R encoding.
BJC_BIGINT_INLINE bjc::PrimeWord form(const bjc::PrimeConstants& p, Limbs& row,
                                      const uint64_t* term, const uint64_t* form) {
  if (!form[3]) return {form[0], form[1]};
  bjc::PrimeColumns sum;
  sum.add({form[0], form[1]});
  for (uint64_t k = 0; k < form[3]; ++k) {
    const auto* t = term + 4 * (form[2] + k);
    sum.add_product_u64({t[2], t[3]}, row.read(t[0], unsigned(t[1])));
  }
  const auto columns = sum.normalize();
  return bjc::prime_add(bjc::prime_decode(columns.low, p),
                        bjc::prime_mul(columns.high, p.r, p), p);
}
} // namespace bjc_bigint

#undef BJC_BIGINT_INLINE
