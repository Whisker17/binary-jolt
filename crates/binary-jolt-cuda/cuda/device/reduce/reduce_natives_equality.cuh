#pragma once

struct EqualityLow {
  F128 bits3[2], bits5[2], bytecode3[2], bytecode4[2], bytecode5[2], ram4[2], ram5[2];
};
static_assert(sizeof(EqualityLow) == 14 * sizeof(F128));

struct EqualityCarry {
  F128 previous;
  F128 entry;
};
static_assert(sizeof(EqualityCarry) == 2 * sizeof(F128));

__device__ __forceinline__ unsigned equality_low_bits(const Args& a) {
  return a.round + 1 < a.lo_bits ? a.lo_bits - (a.round + 1) : 0;
}

__host__ __device__ inline uint64_t equality_entries(const Args& a) {
  const unsigned next = a.round + 1;
  return next <= a.lo_bits ? uint64_t(1) << (a.lo_bits - next)
                           : uint64_t(3) << (a.log_t - next);
}

__device__ __forceinline__ F128* equality_scratch(const Args& a) {
  return a.scratch + kPoint + (1u << a.lo_bits) + (1u << (a.log_t - a.lo_bits));
}

__device__ __forceinline__ EqualityLow* equality_low(const Args& a) {
  return reinterpret_cast<EqualityLow*>(equality_scratch(a) + 2);
}

__device__ __forceinline__ F128* equality_high(const Args& a) {
  return equality_scratch(a) + 2 + 14 * (1u << (a.lo_bits == 0 ? 0 : a.lo_bits - 1));
}

__device__ __forceinline__ F128 equality_tail(const F128* point, unsigned start, unsigned end,
                                               unsigned index, F128Mul mul) {
  F128 weight{1, 0};
  if (start < end) {
    weight = eq_factor(point[start], index & 1);
    for (unsigned k = start + 1; k < end; ++k)
      weight = mul(weight, eq_factor(point[k], (index >> (k - start)) & 1));
  }
  return weight;
}

__device__ __forceinline__ void equality_scale(F128 (&out)[2], F128 coefficient,
                                                F128 coordinate, F128Mul mul) {
  out[1] = mul(coefficient, coordinate);
  out[0] = f128_add(coefficient, out[1]);
}

// The predecessor term has an ordinary component for nonzero bound digits and a carry for
// digit zero. For bound challenges r and equality point q, J sums eq(r,j) eq(q,j-1) over j>0;
// K = eq(r,0) eq(q,max). Adding the next low coordinate maps J to J(1+q+r)+Kr(1+q).
__device__ __forceinline__ void prepare_equality(const Args& a, F128Mul mul) {
  const unsigned bound = a.round, low_bits = equality_low_bits(a);
  const unsigned width = 1u << low_bits;
  const F128* const points = a.consts + a.offsets.chunks + chunk_tables(a) * kChunkTable;
  const F128* const scaled = a.scratch + kScaled;
  __shared__ EqualityLow coefficients;
  __shared__ F128 previous[2];
  if (threadIdx.x < 3) {
    const unsigned q = threadIdx.x;
    const F128* const point = points + q * a.log_t;
    F128 bound_eq{1, 0};
    F128 nonzero = zero(), carry{1, 0}, entry{1, 0};
    for (unsigned k = 0; k < bound; ++k) {
      const F128 r = *a.draws[k], coordinate = point[k];
      const F128 factor = one_plus(f128_add(coordinate, r));
      bound_eq = mul(bound_eq, factor);
      if (q == 0) {
        nonzero = f128_add(mul(nonzero, factor), mul(carry, mul(r, one_plus(coordinate))));
        carry = mul(carry, mul(one_plus(r), coordinate));
        entry = mul(entry, one_plus(r));
      }
    }
    const F128 coordinate = point[bound];
    const F128 bytecode = mul(scaled[kScaledFolds + q], bound_eq);
    if (q == 0) {
      const F128 shift = scaled[kScaledFolds + 4];
      equality_scale(coefficients.bits3, bound_eq, coordinate, mul);
      equality_scale(coefficients.bytecode3, f128_add(bytecode, mul(shift, nonzero)),
                     coordinate, mul);
      equality_scale(previous, mul(shift, carry), coordinate, mul);
      if (blockIdx.x == 0) {
        auto* const out = reinterpret_cast<EqualityCarry*>(equality_scratch(a));
        out->previous = mul(previous[1], equality_tail(point, bound + 1, bound + 1 + low_bits,
                                                       width - 1, mul));
        out->entry = mul(entry, scaled[kScaledFolds + 3]);
      }
    } else if (q == 1) {
      equality_scale(coefficients.bytecode4, bytecode, coordinate, mul);
      equality_scale(coefficients.ram4, mul(scaled[kScaledRam], bound_eq), coordinate, mul);
    } else {
      equality_scale(coefficients.bits5, bound_eq, coordinate, mul);
      equality_scale(coefficients.bytecode5, bytecode, coordinate, mul);
      equality_scale(coefficients.ram5, mul(scaled[kScaledRam + 1], bound_eq), coordinate, mul);
    }
  }
  __syncthreads();
  for (unsigned i = global_thread(); i < width; i += grid_stride()) {
    const unsigned start = bound + 1, end = start + low_bits;
    const F128 q3 = equality_tail(points, start, end, i, mul);
    const F128 q4 = equality_tail(points + a.log_t, start, end, i, mul);
    const F128 q5 = equality_tail(points + 2 * a.log_t, start, end, i, mul);
    EqualityLow& out = equality_low(a)[i];
#pragma unroll
    for (unsigned side = 0; side < 2; ++side) {
      out.bits3[side] = mul(q3, coefficients.bits3[side]);
      out.bits5[side] = mul(q5, coefficients.bits5[side]);
      out.bytecode3[side] = mul(q3, coefficients.bytecode3[side]);
      out.bytecode4[side] = mul(q4, coefficients.bytecode4[side]);
      out.bytecode5[side] = mul(q5, coefficients.bytecode5[side]);
      out.ram4[side] = mul(q4, coefficients.ram4[side]);
      out.ram5[side] = mul(q5, coefficients.ram5[side]);
    }
    // The predecessor of the odd endpoint remains in this low tile. The predecessor of its
    // first even endpoint uses the preceding high tile, handled when reading the pair.
    out.bytecode3[1] = f128_add(out.bytecode3[1], mul(q3, previous[0]));
    if (i != 0) {
      const F128 q3_previous = equality_tail(points, start, end, i - 1, mul);
      out.bytecode3[0] = f128_add(out.bytecode3[0], mul(q3_previous, previous[1]));
    }
  }
  if (bound >= a.lo_bits) {
    const unsigned high_width = 1u << (a.log_t - bound - 1);
    for (unsigned i = global_thread(); i < 3 * high_width; i += grid_stride()) {
      const unsigned q = i / high_width;
      equality_high(a)[i] = equality_tail(points + q * a.log_t, bound + 1, a.log_t,
                                           i % high_width, mul);
    }
  }
}

__device__ __forceinline__ F128 equality_high_at(const Args& a, unsigned q, uint64_t index) {
  if (a.round < a.lo_bits) return a.consts[a.offsets.eq[q] + (1u << a.lo_bits) + index];
  return equality_high(a)[(q << (a.log_t - a.round - 1)) + index];
}

__device__ __forceinline__ void equality_pair(const Args& a, unsigned f, uint64_t i, F128Mul mul,
                                               F128& v0, F128& v1) {
  const unsigned bits = equality_low_bits(a);
  const unsigned low = i & ((1u << bits) - 1);
  const uint64_t high = i >> bits;
  const EqualityLow& eq = equality_low(a)[low];
  if (f == 0 || f == 2) {
    const unsigned q = f == 0 ? 0 : 2;
    const F128 upper = equality_high_at(a, q, high);
    const F128* const lower = f == 0 ? eq.bits3 : eq.bits5;
    v0 = mul(lower[0], upper);
    v1 = mul(lower[1], upper);
  } else {
    const F128 q4 = equality_high_at(a, 1, high), q5 = equality_high_at(a, 2, high);
    const F128* const lower4 = f == 4 ? eq.bytecode4 : eq.ram4;
    const F128* const lower5 = f == 4 ? eq.bytecode5 : eq.ram5;
    const F128 q3 = f == 4 ? equality_high_at(a, 0, high) : zero();
    F128Accumulator s0;
    s0.add(lower4[0], q4, mul.zero);
    s0.add(lower5[0], q5, mul.zero);
    if (f == 4) s0.add(eq.bytecode3[0], q3, mul.zero);
    v0 = s0.reduce();
    F128Accumulator s1;
    s1.add(lower4[1], q4, mul.zero);
    s1.add(lower5[1], q5, mul.zero);
    if (f == 4) s1.add(eq.bytecode3[1], q3, mul.zero);
    v1 = s1.reduce();
    if (f == 4 && low == 0) {
      const auto* const carry = reinterpret_cast<const EqualityCarry*>(equality_scratch(a));
      const F128 shifted =
          high == 0 ? carry->entry : mul(carry->previous, equality_high_at(a, 0, high - 1));
      v0 = f128_add(v0, shifted);
    }
  }
}
