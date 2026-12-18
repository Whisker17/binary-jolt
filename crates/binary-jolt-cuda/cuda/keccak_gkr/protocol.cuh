#pragma once

#include "protocol/state.cuh"
#include "suffix.cuh"

namespace bjk {

BJK_LOCAL Groups folded_groups(Groups g) {
  if (g.blocks <= 2) return {1, 1, 0, 1};
  const uint32_t a = (g.first + 1) / 2, b = (g.second + 1) / 2;
  return {g.blocks / 2, a, b, a + b + (a + b < g.blocks / 2)};
}

BJK_LOCAL uint32_t suffix_offset(uint32_t y, uint32_t start) {
  return (1u << (y - 3)) - (1u << (y + 1 - start));
}

namespace local {

using bjc::f128_add;
using bjc::f128_mul;

BJK_LOCAL F128 one() { return {1, 0}; }

// Share the two block barriers across the entire polynomial. Only thread
// zero consumes the result. The host reference is a single thread.
template <unsigned N>
BJK_LOCAL void sum_many(F128 (&v)[N]) {
#ifdef __CUDACC__
  __shared__ F128 partial[N][32];
#pragma unroll
  for (unsigned k = 0; k < N; ++k) {
    const F128 total = warp_sum(v[k]);
    if (tid() % 32 == 0) partial[k][tid() / 32] = total;
  }
  sync();
  if (tid() < 32) {
#pragma unroll
    for (unsigned k = 0; k < N; ++k)
      v[k] = warp_sum(tid() < width() / 32 ? partial[k][tid()] : zero());
  }
  sync();
#else
  (void)v;
#endif
}

BJK_LOCAL F128 sum(F128 v) {
  F128 term[1] = {v};
  sum_many(term);
  return term[0];
}

BJK_LOCAL void check_sum(Resident r, F128 actual, F128 expected) {
  if (!*r.status && (actual.lo != expected.lo || actual.hi != expected.hi))
    *r.status = 0x4b000001;
}

BJK_LOCAL F128 evaluate(const F128* coefficients, uint32_t degree, F128 x) {
  F128 value = coefficients[degree];
  while (degree != 0) value = f128_add(coefficients[--degree], f128_mul(x, value));
  return value;
}

// Word opening coordinates X^(2^k)/(1 + X^(2^k)) and inverse product
// of their denominators, in the same basis as claims.rs::WORD_TAIL.
BJK_LOCAL F128 word_tail(uint32_t k) {
  switch (k) {
    case 0: return {0xffffffffffffff83ull, 0xffffffffffffffffull};
    case 1: return {0x555555555555557full, 0x5555555555555555ull};
    case 2: return {0xeeeeeeeeeeeeee9aull, 0xeeeeeeeeeeeeeeeeull};
    case 3: return {0xd3d3d3d3d3d3d3b9ull, 0xd3d3d3d3d3d3d3d3ull};
    case 4: return {0x64b764b764b76485ull, 0x64b764b764b764b7ull};
    default: return {0x704314f4704314ccull, 0x704314f4704314f4ull};
  }
}

BJK_LOCAL F128 word_scale(F128 value) {
  return f128_mul(value, F128{0x0218a7a392dd9abeull, 0x0218a7a392dd9abfull});
}

}  // namespace local

BJK_LOCAL void head(Resident r) {
  State& s = *r.state;
  const uint32_t n = r.y_vars + 3;
  draw(r, s.initial, 6);
  sync();
  if (*r.status) return;
  for (uint32_t i = tid(); i < n; i += width()) {
    s.output_point[i] = s.middle_point[i] = r.instance[i];
    if (i >= 4) r.point[i - 4] = r.instance[i];
  }
  if (!tid()) r.point[r.y_vars - 1] = s.initial[0];
  for (uint32_t i = tid(); i < 5; i += width()) s.output_point[n + i] = s.initial[1 + i];
  for (uint32_t i = tid(); i < 6; i += width())
    s.output_point[n + 5 + i] = s.middle_point[n + 6 + i] = local::word_tail(i);
  for (uint32_t i = tid(); i < 16; i += width()) s.mu[i] = eq_entry(r.instance, 0, 4, i);
  for (uint32_t i = tid(); i < 64; i += width()) {
    const uint32_t lane = i % 32;
    s.middle_words[i] = lane < LANES ? r.opening[LANES * (i / 32) + lane] : zero();
    s.middle_weights[i] = i >= 32 && lane < LANES
        ? bjc::f128_mul(bjc::f128_add(local::one(), s.initial[0]), eq_entry(s.initial, 1, 5, lane))
        : zero();
  }
  for (uint32_t j = tid(); j < BITS; j += width()) {
    const F128 basis{uint64_t(1) << (j % 64), 0};
    r.weights[j] = bjc::f128_mul(eq_entry(s.initial, 1, 5, j / 64), basis);
  }
  sync();
  F128Accumulator first, output;
  for (uint32_t lane = tid(); lane < LANES; lane += width()) {
    first.add(s.middle_weights[32 + lane], s.middle_words[32 + lane]);
    output.add(r.weights[64 * lane], r.lanes[lane]);
  }
  F128 totals[] = {first.reduce(), output.reduce()};
  local::sum_many(totals);
  const F128 scalar = totals[0], value = totals[1];
  if (!tid()) {
    s.first_scalar = scalar;
    s.output_value = local::word_scale(value);
    s.claim = bjc::f128_add(scalar, bjc::f128_mul(value, s.initial[0]));
    send(r, scalar);
  }
  sync();
  draw(r, nullptr, 0);
}

BJK_LOCAL void product(Resident r, uint32_t layer) {
  State& s = *r.state;
  send_span<PRODUCT_BITS>(r, r.out);
  draw(r, &s.rho, 1);
  sync();
  if (*r.status) return;
  // The lookup table already needs all 48 powers. Form them in parallel
  // and reduce the coefficient products instead of running a second chain.
  F128 value = zero();
  for (unsigned k = tid(); k < 48; k += width()) {
    F128 power = local::one(), square = s.rho;
#pragma unroll
    for (unsigned bit = 0; bit < 6; ++bit) {
      if ((k >> bit) & 1) power = bjc::f128_mul(power, square);
      if (bit < 5) square = bjc::f128_mul(square, square);
    }
    s.powers[k] = power;
    if (k < PRODUCT_BITS) value = bjc::f128_add(value, bjc::f128_mul(power, r.out[k]));
  }
  const F128 product_value = local::sum(value);
  if (!tid()) {
    s.prefix = local::one();
    s.pack_value = product_value;
    if (r.progress) ++r.progress->products[layer];
  }
  sync();
  if ((r.ticked >> layer) & 1) draw(r, s.alpha, 2);
  sync();
  if (*r.status) return;
  for (uint32_t i = tid(); i < POWER_TABLE; i += width()) r.powers[i] = byte_subset(s.powers, i);
  sync();
  if (!tid()) s.kappa = lookup_bytes(r.powers, r.ones, 3);
  for (uint32_t i = tid(); i < 16; i += width())
    s.mu[i] = lookup_bytes(r.powers, embed(r.embed, 1u << i), 3);
  sync();
  for (uint32_t j = tid(); j < BITS; j += width())
    r.constants[j] = bjc::f128_mul(s.kappa, bjc::f128_add(r.weights[j], r.weights[along(j, 2)]));
}

namespace local {

// The three direct values avoid division even at a zero incoming coordinate.
// T consumes the cofactor and the two equality endpoints separately.
BJK_LOCAL void pack(Resident r, uint32_t layer, uint32_t round, F128 lo, F128 inf, F128 hi) {
  State& s = *r.state;
  const bool shared = (r.ticked >> layer) & 1;
  const F128 tau = r.point[round];
  const F128 linear_term = f128_add(f128_add(lo, hi), inf);
  if (!tid()) {
    if (shared) {
      s.coefficients[0] = lo;
      s.coefficients[1] = linear_term;
      s.coefficients[2] = inf;
      s.coefficients[3] = zero();
      s.factor[1] = f128_mul(s.prefix, tau);
      s.factor[0] = f128_add(s.prefix, s.factor[1]);
    } else {
      check_sum(r, fold_pair(lo, hi, tau), s.pack_value);
      if (round >= 4) table_mark(r, layer, round, false);
      send(r, linear_term);
      send(r, inf);
    }
  }
  if (shared)
    common_round(r, layer, round, s.coefficients, &s.rho);
  else
    draw(r, &s.rho, 1);
  if (*r.status) return;
  if (!tid()) {
    if (r.progress) ++r.progress->binds[layer];
    s.next[round] = s.rho;
    s.pack_value = f128_add(lo, f128_mul(s.rho, f128_add(linear_term, f128_mul(s.rho, inf))));
    if (shared) s.prefix = f128_mul(s.prefix, f128_add(one(), f128_add(tau, s.rho)));
  }
  sync();
}

BJK_LOCAL uint32_t ternary(uint32_t b) {
  return (b & 1) + 3 * ((b >> 1) & 1) + 9 * ((b >> 2) & 1);
}

}  // namespace local

BJK_LOCAL void skip_rounds(Resident r, uint32_t layer) {
  State& s = *r.state;
  F128* src = r.out;
  F128* dst = s.skip_bind;
  uint32_t points = POINTS;
  for (uint32_t round = 0; round < 4; ++round) {
    const uint32_t later = 3 - round;
    F128 v[3] = {};
    for (uint32_t b = tid(); b < (1u << later); b += width()) {
      const F128 weight = eq_entry(r.point, round + 1, later, b);
      for (uint32_t k = 0; k < 3; ++k)
        v[k] = bjc::f128_add(v[k], bjc::f128_mul(weight, src[3 * local::ternary(b) + k]));
    }
    local::sum_many(v);
    local::pack(r, layer, round, v[0], v[2], v[1]);
    if (*r.status) return;
    points /= 3;
    const F128 curvature = bjc::f128_add(s.rho, bjc::f128_mul(s.rho, s.rho));
    for (uint32_t j = tid(); j < points; j += width()) {
      dst[j] = bjc::f128_add(fold_pair(src[3 * j], src[3 * j + 1], s.rho),
                             bjc::f128_mul(curvature, src[3 * j + 2]));
    }
    sync();
    F128* tmp = src;
    src = dst;
    dst = tmp;
  }
  for (uint32_t i = tid(); i < 256; i += width())
    r.opening[i] = bjc::f128_mul(eq_entry(s.next, 0, 4, i / 16), s.mu[i % 16]);
  sync();
  for (uint32_t e = tid(); e < NIBBLE_TABLE; e += width()) {
    F128 v = zero();
    for (uint32_t b = 0; b < 4; ++b)
      if ((e >> b) & 1) v = bjc::f128_add(v, r.opening[4 * (e / 16) + b]);
    r.nibbles[e] = v;
  }
}

BJK_LOCAL void table_round(Resident r, uint32_t layer, uint32_t round) {
  local::pack(r, layer, round, r.sums[0], r.sums[1], r.sums[2]);
}

}  // namespace bjk

#include "protocol/position.cuh"
#include "protocol/open.cuh"
