#pragma once

namespace bjk {
namespace local {

constexpr uint32_t CUBE = 2048;

constexpr uint32_t COMPACT = CUBE / 4;

struct PositionPair {
  F128 low[4], delta[4];
};

// On the first pass gather w, T and both shifts directly. Adjacent bits
// never straddle a lane. Zero extension follows the shifts within 1600 bits.
BJK_LOCAL PositionPair load_pair(Resident r, const F128* src, uint32_t stride, uint32_t pair) {
  const uint32_t j = 2 * pair;
  PositionPair p;
  if (!src && j >= BITS) return {};
#pragma unroll
  for (unsigned k = 0; k < 4; ++k) {
    const F128* values;
    if (!src) {
      const F128* t = r.rows[(r.y_vars - 4) % 2];
      values = k ? t + along(j, k - 1) : r.weights + j;
    } else {
      values = src + k * stride + j;
    }
    p.low[k] = values[0];
    p.delta[k] = f128_add(values[0], values[1]);
  }
  return p;
}

BJK_LOCAL void position_terms(const PositionPair& p, F128 kappa, F128 h[4]) {
  const F128 w = p.low[0], dw = p.delta[0];
  const F128 t0 = p.low[1], dt0 = p.delta[1];
  const F128 t1 = p.low[2], dt1 = p.delta[2];
  const F128 t2 = p.low[3], dt2 = p.delta[3];
  const F128 u = f128_add(kappa, t1);
  F128Accumulator constant, linear, first, second;
  constant.add(kappa, t0);
  constant.add(u, t2);
  linear.add(kappa, dt0);
  linear.add(u, dt2);
  linear.add(dt1, t2);
  const F128 a = constant.reduce(), b = linear.reduce();
  const F128 c = f128_mul(dt1, dt2);
  h[0] = f128_add(h[0], f128_mul(w, a));
  first.add(w, b);
  first.add(dw, a);
  second.add(w, c);
  second.add(dw, b);
  h[1] = f128_add(h[1], first.reduce());
  h[2] = f128_add(h[2], second.reduce());
  h[3] = f128_add(h[3], f128_mul(dw, c));
}

BJK_LOCAL void bind_position(Resident r, uint32_t layer, unsigned round,
                             F128 h[4], F128 claim, F128* bind) {
  State& s = *r.state;
  const bool shared = (r.ticked >> layer) & 1;
  if (!tid()) {
    if (shared) {
      for (unsigned k = 0; k < 4; ++k) s.coefficients[k] = f128_mul(s.prefix, h[k]);
    } else {
      check_sum(r, f128_add(h[1], f128_add(h[2], h[3])), claim);
      send(r, h[0]);
      send(r, h[2]);
      send(r, h[3]);
    }
  }
  if (shared)
    common_round(r, layer, r.y_vars + round, s.coefficients, bind);
  else
    draw(r, bind, 1);
}

}  // namespace local

BJK_LOCAL void position(Resident r, uint32_t layer, uint32_t* published) {
  using namespace local;
  State& s = *r.state;
  const F128 kappa = s.kappa;
  F128 claim = s.pack_value;
#ifdef __CUDACC__
  __shared__ F128 compact[4 * COMPACT], challenge;
  const unsigned block = blockIdx.x, blocks = gridDim.x;
  auto grid = cooperative_groups::this_grid();
#else
  F128* const compact = r.opening + 12 * COMPACT;
  F128 challenge{};
  const unsigned block = 0, blocks = 1;
  (void)published;
#endif
  // The first three rounds cover 7/8 of the pairs. Spread their products
  // over the grid, then retire the helpers before the 128-pair suffix.
  for (uint32_t round = 0; round < 11; ++round) {
    const bool wide = round < 3 && blocks > 1;
    // With eight CTAs each owns a contiguous subtree of 256 leaves.
    // Its first two folds stay in shared memory. Only the 32 survivors
    // per CTA must cross the grid before the single-CTA suffix.
    const bool tile = wide && blocks == 8;
    const unsigned start = tile ? tid() : block * width() + tid();
    const unsigned step = wide && !tile ? blocks * width() : width();
    const uint32_t pairs = (tile ? CUBE / 8 : CUBE) >> (round + 1);
    F128* const other = r.opening + 8 * COMPACT;
    const F128* src = round >= 4 || tile ? compact : (round == 2 ? other : r.opening);
    F128* dst = round >= 3 || (tile && round < 2) ? compact : (round == 1 ? other : r.opening);
    const unsigned input_stride = !tile && round == 1 ? 2 * COMPACT : COMPACT;
    const unsigned output_stride = !tile && !round ? 2 * COMPACT : COMPACT;
    const unsigned start_in = tile && !round ? block * pairs : 0;
    const unsigned start_out = tile && round == 2 ? block * pairs : 0;
    F128 h[4] = {};
    PositionPair p;
    for (uint32_t j = start; j < pairs; j += step) {
      p = load_pair(r, round ? src : nullptr, input_stride, start_in + j);
      position_terms(p, kappa, h);
    }
#ifdef __CUDACC__
    if (pairs <= 32) {
      if (tid() < 32) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) h[k] = warp_sum(h[k]);
      }
    } else
#endif
    sum_many(h);
#ifdef __CUDACC__
    if (wide) {
      if (!tid())
        for (unsigned k = 0; k < 4; ++k) r.partials[4 * block + k] = h[k];
      grid.sync();
      if (!block && tid() < 32) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
          h[k] = warp_sum(tid() < blocks ? r.partials[4 * tid() + k] : zero());
      }
    }
#endif
    F128* bind = wide || ((r.ticked >> layer) & 1) ? &s.rho : &challenge;
    if (!block) bind_position(r, layer, round, h, claim, bind);
#ifdef __CUDACC__
    if (wide) {
      if (!block && !tid()) *published = *r.status;
      grid.sync();
      if (*published) return;
    } else
#endif
    if (*r.status) return;
    const F128 rho = *bind;
    if (!block && !tid()) {
      if (r.progress) ++r.progress->binds[layer];
      s.local[round] = rho;
      const F128 low = f128_add(h[0], f128_mul(rho, h[1]));
      const F128 high = f128_add(h[2], f128_mul(rho, h[3]));
      claim = f128_add(low, f128_mul(f128_mul(rho, rho), high));
    }
    // In-place folds have at most one pair per device thread and all
    // reads precede the bind. The host folds in increasing order.
    for (uint32_t j = start; j < pairs; j += step) {
      if (pairs > step) p = load_pair(r, round ? src : nullptr, input_stride, start_in + j);
#pragma unroll
      for (unsigned k = 0; k < 4; ++k)
        dst[k * output_stride + start_out + j] =
            f128_add(p.low[k], f128_mul(p.delta[k], rho));
    }
#ifdef __CUDACC__
    if (wide && (!tile || round == 2)) {
      grid.sync();
      if (round == 2 && block) return;
    } else
#endif
    sync();
  }
  if (!tid()) {
    s.pack_value = claim;
    s.rho = s.local[10];
    for (uint32_t k = 0; k < 3; ++k) s.terminal[k] = compact[(k + 1) * COMPACT];
  }
  sync();
}

BJK_LOCAL void terminals(Resident r, uint32_t layer) {
  if (!tid())
    for (uint32_t k = 0; k < 3; ++k) send(r, r.state->terminal[k]);
  sync();
  draw(r, nullptr, 0);
  if (!tid() && r.progress && !*r.status) ++r.progress->triples[layer];
}

BJK_LOCAL void beta(Resident r, uint32_t) {
  using bjc::f128_add;
  using bjc::f128_mul;
  State& s = *r.state;
  draw(r, &s.rho, 1);
  sync();
  if (*r.status) return;
  const F128 b = s.rho;
  if (!tid()) s.claim = local::evaluate(s.terminal, 2, b);
  for (uint32_t j = tid(); j < r.y_vars; j += width()) r.point[j] = s.next[j];

  // The chi transpose acts on the lane factor only. Pull it through
  // pi and rho, then add theta's two column parities.
  F128* bits = r.opening;
  F128* lanes = bits + 64;
  F128* g = lanes + LANES;
  F128* columns = g + BITS;
  for (uint32_t j = tid(); j < 64; j += width()) bits[j] = eq_entry(s.local, 0, 6, j);
  for (uint32_t j = tid(); j < LANES; j += width()) {
    const F128 x = eq_entry(s.local, 6, 5, j);
    const F128 y = eq_entry(s.local, 6, 5, along(64 * j, 4) / 64);
    const F128 z = eq_entry(s.local, 6, 5, along(64 * j, 3) / 64);
    lanes[j] = f128_add(x, f128_mul(b, f128_add(y, f128_mul(b, z))));
  }
  sync();
  for (uint32_t j = tid(); j < BITS; j += width()) {
    const uint32_t lane = j / 64;
    g[j] = f128_mul(lanes[pi_lane(lane)], bits[(j + rho_offset(lane)) % 64]);
  }
  sync();
  for (uint32_t j = tid(); j < ROW; j += width()) {
    F128 v = g[j];
    for (uint32_t k = 1; k < 5; ++k) v = f128_add(v, g[k * ROW + j]);
    columns[j] = v;
  }
  sync();
  for (uint32_t j = tid(); j < BITS; j += width()) {
    const uint32_t x = (j / 64) % 5, z = j % 64;
    const F128 left = columns[64 * ((x + 1) % 5) + z];
    const F128 right = columns[64 * ((x + 4) % 5) + (z + 1) % 64];
    r.weights[j] = f128_add(g[j], f128_add(left, right));
  }
}

}  // namespace bjk
