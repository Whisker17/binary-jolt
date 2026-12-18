#pragma once
#include "../launch.cuh"

namespace bjg::wire {
template <class Field>
__device__ inline void first_port_bit(const Field* m, Field* out) {
  using bjc::f128_add;
  out[0] = f128_add(m[0], m[2]);
  out[1] = f128_add(m[3], m[4]);
  out[2] = f128_add(out[0], f128_add(m[1], m[8]));
}

template <class Field, class Mul>
__device__ inline void second_port_bit(const Field* m, Field r, Mul mul, Field* out) {
  using bjc::f128_add;
  const Field sq = mul(r, r);
  const auto bind = [&](Field lo, Field hi, Field cross) {
    const Field top = f128_add(f128_add(lo, hi), cross);
    return f128_add(lo, f128_add(mul(r, cross), mul(sq, top)));
  };
  out[0] = bind(m[0], m[1], m[3]);
  out[1] = bind(m[5], m[6], m[7]);
  out[2] = f128_add(out[0], bind(m[2], m[8], m[4]));
}

// First bit of a 3-bit packed port scan from 27 trilinear moments `m[t0 + 3*t1 + 9*t2]`.
template <class Field>
__device__ inline void first_port_bit_3(const Field* m, Field* out) {
  using bjc::f128_add;
  const Field even = f128_add(f128_add(m[0], m[3]), f128_add(m[9], m[12]));
  const Field odd = f128_add(f128_add(m[1], m[4]), f128_add(m[10], m[13]));
  out[0] = even;
  out[1] = f128_add(f128_add(m[2], m[5]), f128_add(m[11], m[14]));
  out[2] = f128_add(even, odd);
}

// Contracts axis 0 of 27 trilinear moments by challenge `r` into the 9-moment layout
// `[D00, D10, D01, EX0, EX1, EY0, EY1, CROSS, D11]` of `first_port_bit`/`second_port_bit`.
template <class Field, class Mul>
__device__ inline void contract_port_bit_3(const Field* m, Field r, Mul mul, Field* out9) {
  using bjc::f128_add;
  const Field sq = mul(r, r);
  const auto bind = [&](unsigned base) {
    const Field lo = m[base], hi = m[base + 1], cross = m[base + 2];
    const Field top = f128_add(f128_add(lo, hi), cross);
    return f128_add(lo, f128_add(mul(r, cross), mul(sq, top)));
  };
  out9[0] = bind(0);
  out9[1] = bind(3);
  out9[2] = bind(9);
  out9[3] = bind(6);
  out9[4] = bind(15);
  out9[5] = bind(18);
  out9[6] = bind(21);
  out9[7] = bind(24);
  out9[8] = bind(12);
}

// Compressed monomials followed by the omitted linear coefficient.
__device__ inline unsigned slot(unsigned power, unsigned degree) {
  return power < 2 ? power * degree : power - 1;
}

template<int N>
__device__ inline void stage(F128* out, const F128 (&sums)[N], unsigned degree) {
#pragma unroll
  for (unsigned k = 0; k < N; ++k)
    if (k <= degree) out[slot(k, degree)] = sums[k];
}

__device__ inline F128 bind(const F128Mul& mul, const F128* terms, unsigned degree, F128 r) {
  F128 value{};
  for (unsigned k = degree; k; --k) value = f128_add(mul(value, r), terms[slot(k, degree)]);
  return f128_add(mul(value, r), terms[0]);
}

__device__ inline void accumulate(F128* out, unsigned joint, const F128* terms,
                                  unsigned degree, unsigned k) {
  const unsigned dst = k == degree ? joint : k;
  out[dst] = f128_add(out[dst], terms[k]);
}

__device__ inline F128 pad(const F128Mul& mul, F128 weight, F128 challenge) {
  return mul(weight, f128_add(F128{1, 0}, challenge));
}
}  // namespace bjg::wire
