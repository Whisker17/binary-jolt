#pragma once

struct Line {
  F128 a, b;
};

struct Quadratic {
  F128 a, b, c;
};

struct Quartic {
  F128 a, b, c, d, e;
};

__device__ __forceinline__ F128 cross_term(F128 a, F128 b, F128 c, F128 d, F128 ac, F128 bd,
                                           F128Mul mul) {
  return f128_add(mul(f128_add(a, b), f128_add(c, d)), f128_add(ac, bd));
}

__device__ __forceinline__ Quadratic product(Line x, Line y, F128Mul mul) {
  const F128 a = mul(x.a, y.a), c = mul(x.b, y.b);
  return {a, cross_term(x.a, x.b, y.a, y.b, a, c, mul), c};
}

__device__ __forceinline__ Quadratic initial_product(const Args& a, unsigned c, uint64_t i,
                                                      bool paired, F128Mul mul, F128 (&mirror)[3]) {
  const InitialDigits l = initial_digits<true>(a, c, i);
  InitialDigits r{};
  if (paired) {
    r = initial_digits<true>(a, c + 1, i);
    if (l.canonical() && r.canonical() && has_mirror_pairs<false>(a)) {
      l.add_slope(a, c, mirror[2]);
      r.add_slope(a, c + 1, mirror[2]);
      const F128* table = a.scratch + kAdjacent + source(a).adjacent[c / 2];
      const unsigned x = l.x << a.widths[c + 1], y = l.y << a.widths[c + 1];
      const F128 first = table[x + r.x];
      if (x == y && r.x == r.y) return {first, zero(), zero()};
      const F128 delta = f128_add(first, table[y + r.y]);
      if (x == y || r.x == r.y) return {first, delta, zero()};
      // In characteristic two the linear coefficient is the sum of the off-diagonal corners.
      const F128 linear = f128_add(table[x + r.y], table[y + r.x]);
      return {first, linear, f128_add(delta, linear)};
    }
  }
  F128 x0, x1;
  initial_values(a, c, l, mul, mirror, x0, x1);
  const Line left{x0, f128_add(x0, x1)};
  if (!paired) return {left.a, left.b, zero()};
  F128 y0, y1;
  initial_values(a, c + 1, r, mul, mirror, y0, y1);
  return product(left, Line{y0, f128_add(y0, y1)}, mul);
}

__device__ __forceinline__ Quartic product(Quadratic x, Quadratic y, F128 e, F128Mul mul) {
  const F128 a = mul(x.a, y.a), m = mul(x.b, y.b);
  return {a, cross_term(x.a, x.b, y.a, y.b, a, m, mul),
          f128_add(m, cross_term(x.a, x.c, y.a, y.c, a, e, mul)),
          cross_term(x.b, x.c, y.b, y.c, m, e, mul), e};
}

// Split at X^3. The low and middle products are quadratic by quadratic,
// and the high product is linear by linear.
__device__ __forceinline__ void multiply_quartics(Quartic x, Quartic y, F128Mul mul,
                                                  F128 (&p)[9]) {
  const F128 common = mul(x.c, y.c);
  const Quartic l = product(Quadratic{x.a, x.b, x.c}, Quadratic{y.a, y.b, y.c}, common, mul);
  const Quartic m = product(Quadratic{f128_add(x.a, x.d), f128_add(x.b, x.e), x.c},
                            Quadratic{f128_add(y.a, y.d), f128_add(y.b, y.e), y.c}, common, mul);
  const Quadratic h = product(Line{x.d, x.e}, Line{y.d, y.e}, mul);
  p[0] = l.a;
  p[1] = l.b;
  p[2] = l.c;
  p[3] = f128_add(f128_add(l.d, m.a), f128_add(l.a, h.a));
  p[4] = f128_add(f128_add(l.e, m.b), f128_add(l.b, h.b));
  p[5] = f128_add(f128_add(l.c, m.c), h.c);
  p[6] = f128_add(f128_add(l.d, m.d), h.a);
  p[7] = h.b;
  p[8] = h.c;
}

// The low two bits of degree identify a pending line and quadratic.
// Four varying chunks complete a quartic. Constant chunks scale the weight.
struct ChunkProduct {
  unsigned degree = 0;
  F128 scale{1, 0};
  Quartic first{};
  Quadratic pair{};
  Line line{};

  __device__ __forceinline__ void push(Quadratic q, F128Mul mul) {
    if (!nonzero(q.c)) {
      if (!nonzero(q.b)) {
        if (nonzero(one_plus(q.a))) scale = nonzero(one_plus(scale)) ? mul(scale, q.a) : q.a;
        return;
      }
      if (!(degree & 1)) {
        ++degree;
        line = {q.a, q.b};
        return;
      }
      q = product(line, Line{q.a, q.b}, mul);
      --degree;
    }
    // An incoming quadratic can complete the first quartic with a line still pending.
    degree += 2;
    if (degree & 2) {
      pair = q;
    } else {
      const Quartic v = product(pair, q, mul(pair.c, q.c), mul);
      if (degree < 8) {
        first = v;
      } else {
        pair = {v.a, v.b, v.c};
        line = {v.d, v.e};
      }
    }
  }

  __device__ __forceinline__ void push(F128 x, F128 y, F128Mul mul) {
    push(Quadratic{x, f128_add(x, y), zero()}, mul);
  }

  __device__ __forceinline__ void finish(F128 (&p)[9], F128Mul mul) const {
    Quartic tail{};
    if (degree == 8) {
      tail = {pair.a, pair.b, pair.c, line.a, line.b};
    } else if ((degree & 3) == 3) {
      const Quadratic q = product(Line{pair.a, pair.b}, line, mul);
      tail = {q.a, q.b, f128_add(q.c, mul(pair.c, line.a)), mul(pair.c, line.b), zero()};
    } else if (degree & 2) {
      tail = {pair.a, pair.b, pair.c, zero(), zero()};
    } else if (degree & 1) {
      tail = {line.a, line.b, zero(), zero(), zero()};
    } else {
      tail = degree == 4 ? first : Quartic{scale, zero(), zero(), zero(), zero()};
    }
    if (degree > 4) {
      multiply_quartics(first, tail, mul, p);
    } else {
      p[0] = tail.a;
      p[1] = tail.b;
      p[2] = tail.c;
      p[3] = tail.d;
      p[4] = tail.e;
#pragma unroll
      for (int k = 5; k < 9; ++k) p[k] = zero();
    }
  }
};

// Weight two coefficients at a time. The quadratic's top coefficient
// overlaps the next pair's constant term.
template <int J>
__device__ __forceinline__ void weight_pairs(const F128 (&p)[9], unsigned degree, Line w,
                                              F128 carry, F128Mul mul, F128 (&acc)[kLow],
                                              F128 (&high)[10 - kLow][kBlockThreads]) {
  if (J > degree) {
    accumulate_coeff<J, 10>(carry, acc, high);
    return;
  }
  const F128 low = mul(p[J], w.a);
  accumulate_coeff<J, 10>(f128_add(carry, low), acc, high);
  if constexpr (J < 8) {
    const F128 top = degree > J ? mul(p[J + 1], w.b) : zero();
    const F128 middle = cross_term(p[J], p[J + 1], w.a, w.b, low, top, mul);
    accumulate_coeff<J + 1, 10>(middle, acc, high);
    if (degree > J) weight_pairs<J + 2>(p, degree, w, top, mul, acc, high);
  } else {
    accumulate_coeff<9, 10>(mul(p[8], w.b), acc, high);
  }
}

template <>
struct SideState<10, true> {
  ChunkProduct address;

  __device__ __forceinline__ void finish(const Args& a, unsigned f, uint64_t i, F128Mul mul,
                                         F128 (&acc)[kLow],
                                         F128 (&high)[10 - kLow][kBlockThreads]) const {
    F128 p[9];
    address.finish(p, mul);
    F128 x, y;
    equality_pair(a, f, i, mul, x, y);
    Line w{x, f128_add(x, y)};
    if (address.degree != 0 && nonzero(one_plus(address.scale))) {
      w = {mul(w.a, address.scale), mul(w.b, address.scale)};
    }
    weight_pairs<0>(p, address.degree, w, zero(), mul, acc, high);
  }
};
