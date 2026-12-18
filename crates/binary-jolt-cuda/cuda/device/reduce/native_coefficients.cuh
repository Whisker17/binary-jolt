#pragma once

template <int Cap>
__device__ __forceinline__ void times_linear(F128 (&p)[Cap + 1], int deg, F128 c0, F128 delta,
                                             F128Mul mul) {
  if (deg == 0) {
    p[0] = c0;
    p[1] = delta;
    return;
  }
  if constexpr (Cap >= 2) {
    if (deg == 1) {
      const F128 p0 = mul(c0, p[0]);
      const F128 p2 = mul(delta, p[1]);
      p[1] = f128_add(mul(f128_add(p[0], p[1]), f128_add(c0, delta)), f128_add(p0, p2));
      p[0] = p0;
      p[2] = p2;
      return;
    }
  }
  if constexpr (Cap == 3) {
    p[3] = mul(delta, p[2]);
    F128Accumulator s2;
    s2.add(delta, p[1], mul.zero);
    s2.add(c0, p[2], mul.zero);
    p[2] = s2.reduce();
    F128Accumulator s1;
    s1.add(delta, p[0], mul.zero);
    s1.add(c0, p[1], mul.zero);
    p[1] = s1.reduce();
    p[0] = mul(c0, p[0]);
  } else if constexpr (Cap > 3) {
#pragma unroll
    for (int k = Cap; k >= 1; --k) {
      if (k == deg + 1) {
        p[k] = mul(delta, p[k - 1]);
      } else if (k <= deg) {
        F128Accumulator sum;
        sum.add(delta, p[k - 1], mul.zero);
        sum.add(c0, p[k], mul.zero);
        p[k] = sum.reduce();
      }
    }
    p[0] = mul(c0, p[0]);
  }
}

template <int J, int N>
__device__ __forceinline__ void accumulate_coeff(
    F128 coeff, F128 (&acc)[kLow], F128 (&high)[(N > kLow ? N - kLow : 1)][kBlockThreads]) {
  if constexpr (J < kLow) {
    acc[J] = f128_add(acc[J], coeff);
  } else {
    high[J - kLow][threadIdx.x] = f128_add(high[J - kLow][threadIdx.x], coeff);
  }
}

template <int J, int N, int HalfA>
__device__ __forceinline__ void stream_single(
    const F128 (&a)[HalfA + 1], int deg_a, bool has_scale, F128 scale, F128Mul mul,
    F128 (&acc)[kLow], F128 (&high)[(N > kLow ? N - kLow : 1)][kBlockThreads]) {
  if (J <= deg_a) {
    accumulate_coeff<J, N>(has_scale ? mul(a[J], scale) : a[J], acc, high);
  }
  if constexpr (J + 1 <= HalfA)
    stream_single<J + 1, N, HalfA>(a, deg_a, has_scale, scale, mul, acc, high);
}

template <int J, int N, int HalfA, int HalfB>
__device__ __forceinline__ void stream_product(
    const F128 (&a)[HalfA + 1], const F128 (&b)[HalfB + 1], int deg_b, int total, F128Mul mul,
    F128 (&acc)[kLow], F128 (&high)[(N > kLow ? N - kLow : 1)][kBlockThreads]) {
  if (J <= total) {
    F128Accumulator sum;
    constexpr int i_lo = J > HalfB ? J - HalfB : 0;
    constexpr int i_hi = J < HalfA ? J : HalfA;
#pragma unroll
    for (int i = i_lo; i <= i_hi; ++i) {
      if (J - i <= deg_b) sum.add(a[i], b[J - i], mul.zero);
    }
    accumulate_coeff<J, N>(sum.reduce(), acc, high);
  }
  if constexpr (J + 1 < N)
    stream_product<J + 1, N, HalfA, HalfB>(a, b, deg_b, total, mul, acc, high);
}

// Holds a side's linear factors as two half-degree register polynomials A and B
// (for N = 10: degree-4 A and degree-5 B) and streams each coefficient
// j = sum_i A[i] B[j - i] directly into the round accumulators.
template <int N>
struct Address {
  static constexpr int kHalfA = (N - 1) / 2;
  static constexpr int kHalfB = (N - 1) - kHalfA;
  F128 a[kHalfA + 1];
  F128 b[kHalfB + 1];
  F128 scale;
  int deg_a;
  int deg_b;

  __device__ __forceinline__ void start(F128 w0, F128 w1) {
    deg_a = 0;
    deg_b = 0;
    const F128 delta = f128_add(w0, w1);
    if (nonzero(delta)) {
      a[0] = w0;
      a[1] = delta;
      deg_a = 1;
      scale = {1, 0};
    } else {
      scale = w0;
    }
  }

  __device__ __forceinline__ void push(F128 c0, F128 c1, F128Mul mul) {
    if (!nonzero(scale)) return;
    const F128 delta = f128_add(c0, c1);
    if (nonzero(delta)) {
      if (deg_a < kHalfA) {
        times_linear<kHalfA>(a, deg_a, c0, delta, mul);
        ++deg_a;
      } else {
        times_linear<kHalfB>(b, deg_b, c0, delta, mul);
        ++deg_b;
      }
    } else if (!nonzero(c0)) {
      scale = zero();
    } else if (nonzero(one_plus(c0))) {
      scale = nonzero(one_plus(scale)) ? mul(scale, c0) : c0;
    }
  }

  __device__ __forceinline__ void finish(F128 (&acc)[kLow],
                                         F128 (&high)[(N > kLow ? N - kLow : 1)][kBlockThreads],
                                         F128Mul mul) {
    if (!nonzero(scale)) return;
    if (deg_a == 0) {
      acc[0] = f128_add(acc[0], scale);
      return;
    }
    if (deg_b == 0) {
      stream_single<0, N, kHalfA>(a, deg_a, nonzero(one_plus(scale)), scale, mul, acc, high);
      return;
    }
    // B only receives factors once A has reached kHalfA.
    if (nonzero(one_plus(scale))) {
      if (deg_b < kHalfA) {
#pragma unroll
        for (int k = 0; k <= kHalfB; ++k)
          if (k <= deg_b) b[k] = mul(b[k], scale);
      } else {
#pragma unroll
        for (int k = 0; k <= kHalfA; ++k) a[k] = mul(a[k], scale);
      }
    }
    stream_product<0, N, kHalfA, kHalfB>(a, b, deg_b, kHalfA + deg_b, mul, acc, high);
  }
};

template <int N, bool Balanced>
struct SideState {
  Address<N> address;
};

template <>
struct SideState<kLow, false> {
  F128 p[kLow];
};
