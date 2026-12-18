#pragma once
#include "certificate.cuh"

#ifdef __CUDACC__
#define BJC_CHECK_INLINE __device__ __forceinline__
#else
#define BJC_CHECK_INLINE inline
#endif

namespace bjc_certificate {
constexpr unsigned FACTORS = 2 * (COEFFICIENTS - 3) + 4;
enum class ScheduledOp : uint32_t { Bind, Round, Outputs };

struct ScheduledCertificate {
  CertificateArgs projection, expression;
  const F128* source;
  F128* target;
  const F128* challenge;
  const F128* coefficient;
  F128* out;
  F128* partials;
  uint32_t blocks, degree, first, count;
};
static_assert(sizeof(ScheduledCertificate) == 240, "ScheduledCertificate layout");

BJC_CHECK_INLINE void projected_pair(const ScheduledCertificate& a, uint64_t pair,
    F128 (&lo)[FACTORS], F128 (&hi)[FACTORS]) {
  project_to(a.projection, 2 * pair, 1, lo, true);
  project_to(a.projection, 2 * pair + 1, 1, hi, true);
}

BJC_CHECK_INLINE void scheduled_bind(const ScheduledCertificate& a, uint64_t pair) {
  const uint64_t rows = a.expression.n[0];
  if (a.source == nullptr) {
    F128 lo[FACTORS], hi[FACTORS];
    projected_pair(a, pair, lo, hi);
    for (unsigned column = 0; column < a.expression.columns; ++column)
      bjc_recipe::affine(bjc_recipe::BinaryOps{}, lo + column, hi + column,
                        a.challenge, a.target + pair + column * (rows / 2));
  } else {
    for (unsigned column = 0; column < a.expression.columns; ++column) {
      const F128* lo = a.source + 2 * pair + column * rows;
      bjc_recipe::affine(bjc_recipe::BinaryOps{}, lo, lo + 1, a.challenge,
                        a.target + pair + column * (rows / 2));
    }
  }
}

BJC_CHECK_INLINE void scheduled_add(const ScheduledCertificate& a, uint64_t pair,
    F128 (&sum)[COEFFICIENTS]) {
  if (a.source == nullptr) {
    F128 lo[FACTORS], hi[FACTORS];
    projected_pair(a, pair, lo, hi);
    accumulate_pair(a.expression, [&](uint64_t column, F128 (&line)[2]) {
      line[0] = lo[column];
      line[1] = f128_add(lo[column], hi[column]);
    }, sum);
  } else {
    accumulate(a.expression, pair, sum);
  }
}

BJC_CHECK_INLINE void scheduled_outputs(const ScheduledCertificate& a) {
  const uint64_t rows = a.expression.n[0];
  F128 lo[FACTORS], hi[FACTORS];
  if (a.source == nullptr) {
    if (rows == 1)
      project_to(a.projection, 0, 1, lo, true);
    else
      projected_pair(a, 0, lo, hi);
  }
  for (unsigned i = 0; i < a.count; ++i) {
    const unsigned column = a.first + i + 1;
    if (rows == 1)
      a.out[i] = lo[column];
    else {
      const F128* left = a.source == nullptr ? lo + column : a.source + 2 * column;
      const F128* right = a.source == nullptr ? hi + column : left + 1;
      bjc_recipe::affine(bjc_recipe::BinaryOps{}, left, right, a.challenge, a.out + i);
    }
  }
}

BJC_CHECK_INLINE void scheduled_reply(const ScheduledCertificate& a, unsigned k, F128 sum) {
  // The interpreter takes c0, c2 through cd, then the omitted linear term.
  const unsigned slot = k == 0 ? 0 : (k == 1 ? a.degree : k - 1);
  a.out[slot] = f128_mul(*a.coefficient, sum);
}
}
#undef BJC_CHECK_INLINE
