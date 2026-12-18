#pragma once
#include "round/recipe_fields.cuh"
#include "family/integer/record_weights.cuh"

#ifdef __CUDACC__
#define BJC_CERT_INLINE __device__ __forceinline__
#else
#define BJC_CERT_INLINE inline
#endif

enum class CertificateOperation : uint32_t { Project, Round = 2 };
struct CertificateArgs {
  uint64_t p[4], n[4], challenge[2];
  CertificateOperation operation;
  uint32_t columns;
};
static_assert(sizeof(CertificateArgs) == 88, "CertificateArgs layout");

namespace bjc_certificate {
using bjc::F128;
using bjc::F128Accumulator;
using bjc::f128_add;
using bjc::f128_mul;
using bjc_record_weights::equality;
constexpr unsigned COEFFICIENTS = bjc_recipe::certificate_coefficients;
constexpr unsigned ROW_WORDS = bjc_recipe::certificate_row_words;

BJC_CERT_INLINE const F128* fields(uint64_t address) {
  return reinterpret_cast<const F128*>(address);
}
BJC_CERT_INLINE const uint64_t* words(uint64_t address) {
  return reinterpret_cast<const uint64_t*>(address);
}
BJC_CERT_INLINE unsigned trailing(uint64_t word) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll(word) - 1);
#else
  return unsigned(__builtin_ctzll(word));
#endif
}

BJC_CERT_INLINE uint64_t indicator_run(const uint64_t* packed, const uint64_t* block,
    uint64_t index, uint64_t end, uint64_t& set) {
  const uint64_t width = uint64_t(1) << block[2];
  const uint64_t rect_col = index & (width - 1);
  const uint64_t column = block[1] + rect_col;
  const uint64_t row = block[0] + (index >> block[2]);
  const unsigned shift = unsigned(column & 63);
  uint64_t take = end - index;
  if (take > width - rect_col) take = width - rect_col;
  if (take > 64 - shift) take = 64 - shift;
  set = (packed[row * ROW_WORDS + column / 64] >> shift) & (uint64_t(-1) >> (64 - take));
  return take;
}

BJC_CERT_INLINE uint64_t project_reads(const uint64_t* packed, const uint64_t* plan,
    const F128* values, uint64_t record, uint64_t rows, unsigned reads, uint64_t offset, F128* out) {
  out[0] = equality(values, plan + 3, record);
  for (unsigned j = 0; j < reads; ++j) out[rows * (j + 1)] = values[j];
  out[rows * (reads + 1)] = {uint64_t(record < plan[0]), 0};
  for (uint64_t j = 0; j < plan[1]; ++j) {
    const uint64_t* block = plan + offset;
    offset = block[4];
    if (record < block[5] || record >= block[6]) continue;
    const uint64_t indicators = uint64_t(1) << block[3];
    const uint64_t* supports = block + 7;
    const uint64_t value_start = supports[indicators + 1];
    const uint64_t* reads_by_support = supports + indicators + 2;
    uint64_t index = (record - block[5]) * indicators;
    const uint64_t end = index + indicators;
    while (index < end) {
      uint64_t set;
      const uint64_t take = indicator_run(packed, block, index, end, set);
      while (set != 0) {
        const uint64_t local = (index + trailing(set)) & (indicators - 1);
        for (uint64_t term = supports[local]; term < supports[local + 1]; ++term) {
          F128& read = out[rows * (reads_by_support[term] + 1)];
          read = f128_add(read, values[value_start + term]);
        }
        set &= set - 1;
      }
      index += take;
    }
  }
  return offset;
}

BJC_CERT_INLINE void project_to(const CertificateArgs& a, uint64_t record, uint64_t stride,
    F128* out, bool mask_weight) {
  const uint64_t* plan = words(a.p[1]);
  const F128* values = fields(a.p[2]);
  const unsigned reads = a.columns - 3;
  const uint64_t offset = project_reads(words(a.p[0]), plan, values, record, stride, reads, 6, out);
  out[stride * (reads + 2)] = mask_weight && record >= plan[0] ? F128{} : f128_add(
      record < plan[0] ? values[reads] : F128{},
      bjc_record_weights::weight_sum(plan + offset, values, record, plan[2]));
}

BJC_CERT_INLINE void linear(const CertificateArgs& a, uint64_t pair, uint64_t column, F128 (&out)[2]) {
  const F128* table = fields(a.p[0]) + column * a.n[0];
  out[0] = table[2 * pair];
  out[1] = f128_add(out[0], table[2 * pair + 1]);
}

BJC_CERT_INLINE void multiply_linear(F128* coefficients, unsigned degree, const F128 (&factor)[2]) {
  coefficients[degree] = f128_mul(coefficients[degree - 1], factor[1]);
  for (unsigned k = degree - 1; k > 0; --k)
    bjc_recipe::certificate_coefficient(bjc_recipe::BinaryOps{}, coefficients + k - 1, factor,
                                        coefficients + k);
  coefficients[0] = f128_mul(coefficients[0], factor[0]);
}

template <class Load>
BJC_CERT_INLINE void accumulate_pair(const CertificateArgs& a, Load load,
    F128 (&sum)[COEFFICIENTS]) {
  const uint64_t* plan = words(a.p[1]);
  const F128* scale = fields(a.p[2]);
  const unsigned count = unsigned(plan[1]);
  const uint64_t* factors = plan + 3;
  const uint64_t* residual = factors + count;
  F128Accumulator mirror[3]{};
  for (uint64_t j = 0; j < plan[2]; ++j) {
    const uint64_t* term = residual + 3 * j;
    F128 left[2];
    load(term[1], left);
    if (term[0] == 1) {
      mirror[0].add(scale[j + 1], left[0]);
      mirror[1].add(scale[j + 1], left[1]);
    } else {
      F128 right[2], quadratic[3];
      load(term[2], right);
      bjc_recipe::quadratic(bjc_recipe::BinaryOps{}, left, right, quadratic);
      for (unsigned k = 0; k < 3; ++k) mirror[k].add(scale[j + 1], quadratic[k]);
    }
  }
  F128 product[COEFFICIENTS];
  product[0] = f128_add(scale[0], mirror[0].reduce());
  product[1] = mirror[1].reduce();
  product[2] = mirror[2].reduce();
  F128 factor[2];
  load(plan[0], factor);
  multiply_linear(product, 3, factor);
  for (unsigned k = 0; k <= 3; ++k) sum[k] = f128_add(sum[k], product[k]);

  load(factors[0], factor);
  if (((factor[0].lo | factor[0].hi) | (factor[1].lo | factor[1].hi)) == 0) return;
  product[0] = factor[0];
  product[1] = factor[1];
  for (unsigned j = 1; j < count; ++j) {
    load(factors[j], factor);
    multiply_linear(product, j + 1, factor);
  }
  for (unsigned k = 0; k <= count; ++k) sum[k] = f128_add(sum[k], product[k]);
}

BJC_CERT_INLINE void accumulate(const CertificateArgs& a, uint64_t pair, F128 (&sum)[COEFFICIENTS]) {
  accumulate_pair(a, [&](uint64_t column, F128 (&out)[2]) { linear(a, pair, column, out); }, sum);
}
}
#undef BJC_CERT_INLINE
