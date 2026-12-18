#pragma once

struct BoundPair {
  F128 direct, flipped, correction;
};

template <bool Bound>
__host__ __device__ inline bool mirror_pairs_fit(unsigned pairs, uint64_t capacity) {
  constexpr unsigned fields = Bound ? sizeof(BoundPair) / sizeof(F128) : 1;
  return uint64_t(pairs) * fields <= capacity;
}

template <bool Bound>
__device__ __forceinline__ bool has_mirror_pairs(const Args& a) {
  return a.degree > 4 && mirror_pairs_fit<Bound>(4u * source(a).pairs4[a.chunks], mirror_capacity(a));
}

__device__ __forceinline__ F128 digit_delta(const F128* table, unsigned x, unsigned y) {
  return f128_add(x ? table[x] : zero(), y ? table[y] : zero());
}

__device__ __forceinline__ F128 bind_digits(const F128* table, unsigned x, unsigned y,
                                            F128 r, F128Mul mul) {
  const F128 first = x ? f128_add(table[0], table[x]) : table[0];
  return f128_add(first, mul(r, digit_delta(table, x, y)));
}

// Round one replaces the slope table in A. Only slot zero is stable while
// decode_tables writes the weights for the new draw.
template <bool Bound>
__device__ __forceinline__ void prepare_mirror_pairs(const Args& a, F128Mul mul) {
  if (!has_mirror_pairs<Bound>(a)) return;
  const Source& s = source(a);
  for (unsigned c = 0; c < a.chunks; ++c) {
    if (!certified(a, c)) continue;
    const unsigned bits = a.widths[c], digits = 1u << bits;
    const F128* table = chunk_decode(a, 0) + s.chunk[c];
    for (unsigned k = global_thread(); k < digits * digits; k += grid_stride()) {
      const unsigned x = k >> bits, y = k & (digits - 1);
      const unsigned index = 4u * s.pairs4[c] + k;
      if constexpr (Bound) {
        const F128 r = *a.draws[0];
        const F128 v = bind_digits(table, x, y, r, mul);
        const F128 f = bind_digits(table + digits, x, y, r, mul);
        const F128 correction = f128_add(mul(v, f), a.scratch[kMirrorEndpoints + c]);
        reinterpret_cast<BoundPair*>(a.dst)[index] = {v, f, correction};
      } else {
        a.dst[index] = mul(digit_delta(table, x, y), digit_delta(table + digits, x, y));
      }
    }
  }
}
