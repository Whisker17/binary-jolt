// Subset-sum lookups of the folded `spartan.outer` row and decode rounds
// (`first.cuh`). A lane word holds one bit per row, and every round needs
// `sum_row bit(word, row) table[row]` over some row range: these helpers read that
// sum from shared tables of precomputed subset sums instead of looping over the
// set bits and multiplying per row. Each table entry is the XOR of the
// field values that its index bits select, so a lookup equals the bit loop
// exactly.
//
// The file compiles for the host as well, so a host harness can compare it with
// the bit loops it replaces. It expects `bjc::F128`, `bjc::F128Lanes`, and
// `bjc::F128Accumulator` from `f128.cuh` in scope.

#pragma once
#include <cstdint>
#include "resident_words.cuh"

#ifdef __CUDACC__
#define BJC_LOOKUP_FN __host__ __device__ __forceinline__
#else
#define BJC_LOOKUP_FN inline
#endif

// Round 0's four byte tables of `high`.
constexpr uint32_t ROW_LOOKUP_FIELDS = 1024;

// Loads one F128 from a table with alignment `A` (16-byte aligned in shared memory
// so device code emits a single `LDS.128`).
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 load_table(const bjc::F128Lanes<A>* table, uint32_t idx) {
  const auto v = table[idx];
  return {v.lo, v.hi};
}

// The chunking of row round `ROUND >= 1`: rows `x + 2^ROUND (2y + b)` form group
// `2y + b` of `WIDTH` rows; a chunk of `BITS` rows lies inside one group, and
// each chunk has `ENTRIES` subset sums. Round 5 has `ABOVE == 1`, so `scaled`
// is omitted and all lanes read the single unscaled table.
template <uint32_t ROUND>
struct RowChunks {
  static constexpr uint32_t WIDTH = 1u << ROUND;
  static constexpr uint32_t BITS = ROUND >= 4 ? 8 : (WIDTH < 4 ? WIDTH : 4);
  static constexpr uint32_t ENTRIES = 1u << BITS;
  static constexpr uint32_t PER_GROUP = WIDTH / BITS;
  static constexpr uint32_t ABOVE = 32 / WIDTH;
  static constexpr uint32_t SCALED = ROUND == 5 ? 0 : ABOVE * PER_GROUP * ENTRIES;
  static constexpr uint32_t FIELDS = SCALED + PER_GROUP * ENTRIES;
};

// Bits 0, 2, 4, ... of `x` as bits 0, 1, 2, ... of the result.
BJC_LOOKUP_FN uint32_t even_bits(uint64_t x) {
  x &= 0x5555555555555555ull;
  x = (x | (x >> 1)) & 0x3333333333333333ull;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
  x = (x | (x >> 16)) & 0x00000000FFFFFFFFull;
  return uint32_t(x);
}

// Entry `e < 1024` of round 0's byte tables: table `e >> 8` sums `high[8 (e >> 8) + i]`
// over the set bits `i` of `e & 255`.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 high_byte_entry(const bjc::F128Lanes<A>* high, uint32_t e) {
  const uint32_t base = 8 * (e >> 8), bits = e & 255;
  bjc::F128 value = {0, 0};
  for (uint32_t i = 0; i < 8; ++i)
    if ((bits >> i) & 1) value = bjc::f128_add(value, load_table(high, base + i));
  return value;
}

// `sum_y bit(m, y) high[y]` over 32 bits, from the byte tables above.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 lift32(const bjc::F128Lanes<A>* tables, uint32_t m) {
  bjc::F128 value = load_table(tables, m & 255);
  value = bjc::f128_add(value, load_table(tables, 256 + ((m >> 8) & 255)));
  value = bjc::f128_add(value, load_table(tables, 512 + ((m >> 16) & 255)));
  return bjc::f128_add(value, load_table(tables, 768 + (m >> 24)));
}

// Row round 0 of one regular cycle with words `a`, `b`, `c` from the byte tables of
// `high`. At round 0 every endpoint is a bit, so each moment is `high` lifted over a
// 32-bit mask. The flags add `theta` to row 0 of B (`right_key`) and C
// (`less_than`); `high_theta` is `high[0] theta`.
template <unsigned A>
BJC_LOOKUP_FN void row_cycle_first(const bjc::F128Lanes<A>* tables, bjc::F128 high_theta,
                                   uint64_t a, uint64_t b, uint64_t c, bool right_key,
                                   bool less_than, bjc::F128 (&out)[3]) {
  const uint32_t a0 = even_bits(a), a1 = even_bits(a >> 1);
  const uint32_t b0 = even_bits(b), b1 = even_bits(b >> 1);
  const uint32_t c0 = even_bits(c), c1 = even_bits(c >> 1);
  out[0] = lift32(tables, (a0 & b0) ^ c0);
  out[1] = lift32(tables, (a0 ^ a1) & (b0 ^ b1));
  out[2] = lift32(tables, (a1 & b1) ^ c1);
  // At y = 0: `A0 (B0 + theta) + C0 + theta` and `(A0 + A1)(B0 + B1 + theta)`.
  if (((right_key && (a0 & 1)) != less_than)) out[0] = bjc::f128_add(out[0], high_theta);
  if (right_key && ((a0 ^ a1) & 1)) out[1] = bjc::f128_add(out[1], high_theta);
}

// The resident packer checked that both endpoint moments of each row pair are zero.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 checked_row_leading(const bjc::F128Lanes<A>* tables, bjc::F128 high_theta,
                                            uint64_t a, uint64_t b, bool right_key) {
  const uint64_t a_diff = a ^ (a >> 1);
  const uint64_t b_diff = b ^ (b >> 1);
  bjc::F128 leading = lift32(tables, even_bits(a_diff & b_diff));
  if (right_key && (a_diff & 1)) leading = bjc::f128_add(leading, high_theta);
  return leading;
}

// In the scaled table, chunk `q` sums weights `high[y] low[x]` for one y.
// After the scaled table, chunk `q` sums the same rows with `low[x]` alone.
template <uint32_t ROUND, unsigned AL, unsigned AS>
BJC_LOOKUP_FN bjc::F128 chunk_entry(const bjc::F128Lanes<AL>* low, const bjc::F128Lanes<AS>* scaled,
                                    uint32_t e) {
  using C = RowChunks<ROUND>;
  if constexpr (ROUND == 5) {
    (void)scaled;
    const uint32_t base = (e / C::ENTRIES) * C::BITS, bits = e % C::ENTRIES;
    bjc::F128 sum = {0, 0};
    for (uint32_t i = 0; i < C::BITS; ++i)
      if ((bits >> i) & 1) sum = bjc::f128_add(sum, load_table(low, base + i));
    return sum;
  } else {
    const bool in_scaled = e < C::SCALED;
    const uint32_t at = in_scaled ? e : e - C::SCALED;
    const uint32_t base = (at / C::ENTRIES) * C::BITS, bits = at % C::ENTRIES;
    bjc::F128 sum = {0, 0};
    for (uint32_t i = 0; i < C::BITS; ++i) {
      if ((bits >> i) & 1)
        sum = bjc::f128_add(sum, in_scaled ? load_table(scaled, base + i)
                                           : load_table(low, base + i));
    }
    return sum;
  }
}

// Chunk `word_chunk` of `word` from the entry for `table_chunk`.
template <uint32_t ROUND, unsigned A>
BJC_LOOKUP_FN bjc::F128 chunk_at(const bjc::F128Lanes<A>* table, uint64_t word, uint32_t word_chunk,
                                 uint32_t table_chunk) {
  using C = RowChunks<ROUND>;
  return load_table(table,
                    table_chunk * C::ENTRIES + uint32_t((word >> (word_chunk * C::BITS)) & (C::ENTRIES - 1)));
}

// Row round `ROUND >= 1` of one regular cycle. For `ROUND < 5`, `scaled` holds
// `low[x] high[y]` and `unscaled` holds `low[x]`. For `ROUND == 5` (`ABOVE == 1`),
// `unscaled` serves all three lanes without an extra accumulator, and `high0`
// scales the final moments when `!UNIT_HIGH`.
template <uint32_t ROUND, bool UNIT_HIGH = false, unsigned A>
BJC_LOOKUP_FN void row_cycle(const bjc::F128Lanes<A>* scaled, const bjc::F128Lanes<A>* unscaled,
                             bjc::F128 theta, bjc::F128 high_theta, uint64_t a, uint64_t b,
                             uint64_t c, bool right_key, bool less_than, bjc::F128 (&out)[3],
                             bjc::F128 high0 = {1, 0}) {
  using C = RowChunks<ROUND>;
  if constexpr (ROUND == 5) {
    (void)scaled;
    bjc::F128 a_zero = {0, 0}, a_one = {0, 0}, b_zero = {0, 0}, b_one = {0, 0};
    bjc::F128 c_zero = {0, 0}, c_one = {0, 0};
#pragma unroll
    for (uint32_t p = 0; p < C::PER_GROUP; ++p) {
      const uint32_t q0 = p, q1 = p + C::PER_GROUP;
      a_zero = bjc::f128_add(a_zero, chunk_at<ROUND>(unscaled, a, q0, p));
      a_one = bjc::f128_add(a_one, chunk_at<ROUND>(unscaled, a, q1, p));
      b_zero = bjc::f128_add(b_zero, chunk_at<ROUND>(unscaled, b, q0, p));
      b_one = bjc::f128_add(b_one, chunk_at<ROUND>(unscaled, b, q1, p));
      c_zero = bjc::f128_add(c_zero, chunk_at<ROUND>(unscaled, c, q0, p));
      c_one = bjc::f128_add(c_one, chunk_at<ROUND>(unscaled, c, q1, p));
    }
    if (right_key) b_zero = bjc::f128_add(b_zero, theta);
    bjc::F128 m0 = bjc::f128_add(bjc::f128_mul(a_zero, b_zero), c_zero);
    bjc::F128 m1 = bjc::f128_mul(bjc::f128_add(a_zero, a_one), bjc::f128_add(b_zero, b_one));
    bjc::F128 m2 = bjc::f128_add(bjc::f128_mul(a_one, b_one), c_one);
    if constexpr (!UNIT_HIGH) {
      m0 = bjc::f128_mul(high0, m0);
      m1 = bjc::f128_mul(high0, m1);
      m2 = bjc::f128_mul(high0, m2);
    }
    out[0] = less_than ? bjc::f128_add(m0, high_theta) : m0;
    out[1] = m1;
    out[2] = m2;
    return;
  }
  (void)high0;
  bjc::F128Accumulator products[3];
  bjc::F128 c_zero = {0, 0}, c_one = {0, 0};
#pragma unroll 2
  for (uint32_t y = 0; y < C::ABOVE; ++y) {
    bjc::F128 a_zero = {0, 0}, a_one = {0, 0}, b_zero = {0, 0}, b_one = {0, 0};
#pragma unroll
    for (uint32_t p = 0; p < C::PER_GROUP; ++p) {
      const uint32_t q0 = 2 * y * C::PER_GROUP + p, q1 = q0 + C::PER_GROUP;
      const uint32_t table_chunk = y * C::PER_GROUP + p;
      a_zero = bjc::f128_add(a_zero, chunk_at<ROUND>(scaled, a, q0, table_chunk));
      a_one = bjc::f128_add(a_one, chunk_at<ROUND>(scaled, a, q1, table_chunk));
      b_zero = bjc::f128_add(b_zero, chunk_at<ROUND>(unscaled, b, q0, p));
      b_one = bjc::f128_add(b_one, chunk_at<ROUND>(unscaled, b, q1, p));
      c_zero = bjc::f128_add(c_zero, chunk_at<ROUND>(scaled, c, q0, table_chunk));
      c_one = bjc::f128_add(c_one, chunk_at<ROUND>(scaled, c, q1, table_chunk));
    }
    if (y == 0 && right_key) b_zero = bjc::f128_add(b_zero, theta);
    products[0].add(a_zero, b_zero);
    products[1].add(bjc::f128_add(a_zero, a_one), bjc::f128_add(b_zero, b_one));
    products[2].add(a_one, b_one);
  }
  out[0] = bjc::f128_add(products[0].reduce(), c_zero);
  if (less_than) out[0] = bjc::f128_add(out[0], high_theta);
  out[1] = products[1].reduce();
  out[2] = bjc::f128_add(products[2].reduce(), c_one);
}

// Shared fields of the decode rounds' byte tables of `low`.
constexpr uint32_t DECODE_LOOKUP_FIELDS = 8 * 256;

// Entry `e < 2048` of the decode byte tables: table `e >> 8` sums `low[8 (e >> 8) + i]`
// over the set bits `i` of `e & 255`.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 byte_entry(const bjc::F128Lanes<A>* low, uint32_t e) {
  const uint32_t base = 8 * (e >> 8), bits = e & 255;
  bjc::F128 value = {0, 0};
  for (uint32_t i = 0; i < 8; ++i)
    if ((bits >> i) & 1) value = bjc::f128_add(value, load_table(low, base + i));
  return value;
}

// `sum_x bit(word, x) low[x]` over 64 rows, from the byte tables above.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 lift64(const bjc::F128Lanes<A>* tables, uint64_t word) {
  bjc::F128 value = {0, 0};
#pragma unroll
  for (uint32_t q = 0; q < 8; ++q)
    value = bjc::f128_add(value, load_table(tables, 256 * q + uint32_t((word >> (8 * q)) & 255)));
  return value;
}

// Multilinear binding preserves 0 and 1. A constant operand lets us recover
// the entire bound C lane from the other operand, including its theta term.
template <unsigned A>
BJC_LOOKUP_FN void lift_resident(const bjc::F128Lanes<A>* tables, bjc::F128 theta, uint64_t a,
                                 uint64_t b, uint8_t flag, bjc::F128 (&out)[3]) {
  const bool constant_a = flag & LANE_CONSTANT_A, constant_b = flag & LANE_CONSTANT_B;
  out[0] = constant_a ? bjc::F128{a & 1, 0} : lift64(tables, a);
  out[1] = constant_b ? bjc::F128{b & 1, 0} : lift64(tables, b);
  if (flag & LANE_RIGHT_KEY_BIT) out[1] = bjc::f128_add(out[1], theta);
  if (constant_a) {
    out[2] = a & 1 ? out[1] : bjc::F128{};
  } else if (constant_b) {
    out[2] = b & 1 ? out[0] : bjc::F128{};
  } else {
    out[2] = lift64(tables, a & b);
  }
}

// Pair tables of row rounds 1 to 3. Round `ROUND` with `W = 2^ROUND` reads group
// `2y + b` of `W` rows of a word, so it packs groups `b, b + 2, b + 4, ...` of each word
// into 32 bits, where bit `x + W y` is row `x + W (2y + b)`. A moment's product sum
// `sum_y high[y] X_b(y) Y_b'(y)` is then bilinear in the packed bits of two words,
// and the tables hold it for every pair of packed nibbles (rounds 1 and 2: 256
// entries per nibble, over `4 / W` values of `y`) or for the low and high nibble
// pairs of each packed byte (round 3: one triangular table each for low-low and
// high-high, which are symmetric, and one square table for low-high, per `y`).
// Nibble tables of `high[y] low[x]` give the C sums, and nibble tables of
// `high[0] theta low[x]` give the `theta` that `right_key` adds to row 0 of B.

// Bits `x + W y` of the result are bits `x + W (2y)` of `x`, for `W = 2^ROUND`.
BJC_LOOKUP_FN constexpr uint64_t alternate_mask(uint32_t k) {
  return ~0ull / ((1ull << (1u << k)) + 1);
}

template <uint32_t ROUND>
BJC_LOOKUP_FN uint32_t alternate_groups(uint64_t x) {
  x &= alternate_mask(ROUND);
#pragma unroll
  for (uint32_t k = ROUND; k < 5; ++k) x = (x | (x >> (1u << k))) & alternate_mask(k + 1);
  return uint32_t(x);
}

template <uint32_t ROUND>
struct RowPairs {
  static_assert(ROUND >= 1 && ROUND <= 3, "pair tables serve row rounds 1 to 3");
  static constexpr uint32_t WIDTH = 1u << ROUND;
  static constexpr uint32_t ABOVE = 32 / WIDTH;
  // Round 3's tables per `y`: low-low and high-high (triangular), then low-high.
  static constexpr uint32_t TRIANGLE = 16 * 17 / 2;
  static constexpr uint32_t PER_Y = 2 * TRIANGLE + 256;
  static constexpr uint32_t MOMENT = ROUND < 3 ? 8 * 256 : ABOVE * PER_Y;
  static constexpr uint32_t C = MOMENT;
  static constexpr uint32_t THETA = C + 8 * 16;
  static constexpr uint32_t FIELDS = THETA + 2 * 16;
  // Scratch of `high[y] L(n)` that the moment tables are built from: rounds 1 and
  // 2 index it by `y 2^W + n` over `W`-bit `n`; round 3 by `y 16 + n` over the low
  // nibble and `64 + y 16 + n` over the high nibble.
  static constexpr uint32_t SCRATCH = 128;
  static_assert(ROUND == 3 || ABOVE << WIDTH <= SCRATCH, "the scratch holds high[y] L(n)");
};

// The shared fields of row round `round`'s tables and scratch.
BJC_LOOKUP_FN constexpr uint32_t row_table_fields(uint32_t round) {
  return round == 0   ? ROW_LOOKUP_FIELDS
         : round == 1 ? RowPairs<1>::FIELDS
         : round == 2 ? RowPairs<2>::FIELDS
         : round == 3 ? RowPairs<3>::FIELDS
         : round == 4 ? RowChunks<4>::FIELDS
                      : RowChunks<5>::FIELDS;
}

BJC_LOOKUP_FN constexpr uint32_t row_scratch_fields(uint32_t round) {
  return round >= 1 && round <= 3 ? RowPairs<1>::SCRATCH : 32;
}

// `sum_i bit(n, i) low[base + i]` over `i < 4` with `base + i < limit`.
template <unsigned A>
BJC_LOOKUP_FN bjc::F128 nibble_lift(const bjc::F128Lanes<A>* low, uint32_t base, uint32_t limit,
                                    uint32_t n) {
  bjc::F128 value = {0, 0};
  for (uint32_t i = 0; i < 4; ++i)
    if (((n >> i) & 1) && base + i < limit) value = bjc::f128_add(value, load_table(low, base + i));
  return value;
}

// Scratch entry `k < SCRATCH` of round `ROUND`.
template <uint32_t ROUND, unsigned AL, unsigned AH>
BJC_LOOKUP_FN bjc::F128 pair_scratch_entry(const bjc::F128Lanes<AL>* low,
                                           const bjc::F128Lanes<AH>* high, uint32_t k) {
  using P = RowPairs<ROUND>;
  if constexpr (ROUND < 3) {
    const uint32_t y = k >> P::WIDTH, n = k & ((1u << P::WIDTH) - 1);
    if (y >= P::ABOVE) return {0, 0};
    return bjc::f128_mul(load_table(high, y), nibble_lift(low, 0, P::WIDTH, n));
  } else {
    const uint32_t half = k >> 6, y = (k >> 4) & 3, n = k & 15;
    return bjc::f128_mul(load_table(high, y), nibble_lift(low, 4 * half, P::WIDTH, n));
  }
}

// `high[y] low[x]` from the scratch.
template <uint32_t ROUND, unsigned AS>
BJC_LOOKUP_FN bjc::F128 scaled_row(const bjc::F128Lanes<AS>* scratch, uint32_t y, uint32_t x) {
  using P = RowPairs<ROUND>;
  if constexpr (ROUND < 3) return load_table(scratch, (y << P::WIDTH) + (1u << x));
  else return load_table(scratch, 64 * (x >> 2) + 16 * y + (1u << (x & 3)));
}

// The packed row index `t (t + 1) / 2 + s` of `{s, t}`, `s <= t`, in a triangle.
BJC_LOOKUP_FN uint32_t triangle_index(uint32_t s, uint32_t t) {
  const uint32_t lo = s < t ? s : t, hi = s < t ? t : s;
  return hi * (hi + 1) / 2 + lo;
}

// Entry `e < FIELDS` of round `ROUND`'s tables, from the scratch above.
template <uint32_t ROUND, unsigned AL, unsigned AS>
BJC_LOOKUP_FN bjc::F128 pair_entry(const bjc::F128Lanes<AL>* low, const bjc::F128Lanes<AS>* scratch,
                                   bjc::F128 high_theta, uint32_t e, bool resident = false) {
  using P = RowPairs<ROUND>;
  constexpr uint32_t W = P::WIDTH;
  bjc::F128 value = {0, 0};
  if (e < P::MOMENT) {
    if constexpr (ROUND < 3) {
      // Nibble `p` covers `4 / W` values of `y`, each with `W` bits of both words.
      constexpr uint32_t mask = (1u << W) - 1, per = 4 / W;
      const uint32_t p = e >> 8, u = e & 15, v = (e >> 4) & 15;
      for (uint32_t h = 0; h < per; ++h) {
        const uint32_t y = per * p + h;
        const bjc::F128 left = load_table(scratch, (y << W) + ((u >> (W * h)) & mask));
        value = bjc::f128_add(value,
                              bjc::f128_mul(left, nibble_lift(low, 0, W, (v >> (W * h)) & mask)));
        if (resident)
          value =
              bjc::f128_add(value, load_table(scratch, (y << W) + (((u & v) >> (W * h)) & mask)));
      }
    } else {
      const uint32_t y = e / P::PER_Y, r = e % P::PER_Y;
      if (r < 2 * P::TRIANGLE) {
        const uint32_t half = r / P::TRIANGLE;
        uint32_t t = 0, at = r % P::TRIANGLE;
        while ((t + 1) * (t + 2) / 2 <= at) ++t;
        const uint32_t s = at - t * (t + 1) / 2;
        value = bjc::f128_mul(load_table(scratch, 64 * half + 16 * y + s),
                              nibble_lift(low, 4 * half, W, t));
        if (resident) value = bjc::f128_add(value, load_table(scratch, 64 * half + 16 * y + (s & t)));
      } else {
        const uint32_t s = (r - 2 * P::TRIANGLE) & 15, t = (r - 2 * P::TRIANGLE) >> 4;
        value = bjc::f128_mul(load_table(scratch, 16 * y + s), nibble_lift(low, 4, W, t));
      }
    }
  } else if (e < P::THETA) {
    // Nibble `p` of a packed C word covers rows `x + W y` for `4p <= x + W y < 4p + 4`.
    const uint32_t p = (e - P::C) >> 4, n = (e - P::C) & 15;
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t k = 4 * p + i;
      if ((n >> i) & 1) value = bjc::f128_add(value, scaled_row<ROUND>(scratch, k / W, k % W));
    }
  } else if (e < P::FIELDS) {
    const uint32_t half = (e - P::THETA) >> 4, n = (e - P::THETA) & 15;
    value = bjc::f128_mul(high_theta, nibble_lift(low, 4 * half, W, n));
  }
  return value;
}

// `sum_y high[y] X(y) Y(y)` over packed words `u` of X and `v` of Y.
template <uint32_t ROUND, unsigned A>
BJC_LOOKUP_FN bjc::F128 pair_moment(const bjc::F128Lanes<A>* tables, uint32_t u, uint32_t v) {
  using P = RowPairs<ROUND>;
  bjc::F128 value = {0, 0};
  if constexpr (ROUND < 3) {
#pragma unroll
    for (uint32_t p = 0; p < 8; ++p)
      value = bjc::f128_add(
          value,
          load_table(tables, 256 * p + (((u >> (4 * p)) & 15) | (((v >> (4 * p)) & 15) << 4))));
  } else {
#pragma unroll
    for (uint32_t y = 0; y < P::ABOVE; ++y) {
      const auto* table = tables + y * P::PER_Y;
      const uint32_t ul = (u >> (8 * y)) & 15, uh = (u >> (8 * y + 4)) & 15;
      const uint32_t vl = (v >> (8 * y)) & 15, vh = (v >> (8 * y + 4)) & 15;
      value = bjc::f128_add(value, load_table(table, triangle_index(ul, vl)));
      value = bjc::f128_add(value, load_table(table, P::TRIANGLE + triangle_index(uh, vh)));
      value = bjc::f128_add(value, load_table(table, 2 * P::TRIANGLE + (ul | (vh << 4))));
      value = bjc::f128_add(value, load_table(table, 2 * P::TRIANGLE + (vl | (uh << 4))));
    }
  }
  return value;
}

// `sum_k bit(c, k) high[k / W] low[k % W]` over a packed word `c`.
template <uint32_t ROUND, unsigned A>
BJC_LOOKUP_FN bjc::F128 pair_c(const bjc::F128Lanes<A>* tables, uint32_t c) {
  const auto* table = tables + RowPairs<ROUND>::C;
  bjc::F128 value = {0, 0};
#pragma unroll
  for (uint32_t p = 0; p < 8; ++p)
    value = bjc::f128_add(value, load_table(table, 16 * p + ((c >> (4 * p)) & 15)));
  return value;
}

// `high[0] theta X(0)` over a packed word `u` of X.
template <uint32_t ROUND, unsigned A>
BJC_LOOKUP_FN bjc::F128 pair_theta(const bjc::F128Lanes<A>* tables, uint32_t u) {
  using P = RowPairs<ROUND>;
  const auto* table = tables + P::THETA;
  if constexpr (P::WIDTH < 8) return load_table(table, u & ((1u << P::WIDTH) - 1));
  else return bjc::f128_add(load_table(table, u & 15), load_table(table, 16 + ((u >> 4) & 15)));
}

// Row round `ROUND` in 1..3 of one regular cycle from the pair tables, as
// `row_cycle<ROUND>` gives it from the chunk tables.
template <uint32_t ROUND, unsigned A>
BJC_LOOKUP_FN void row_cycle_pairs(const bjc::F128Lanes<A>* tables, bjc::F128 high_theta,
                                   uint64_t a, uint64_t b, uint64_t c, bool right_key,
                                   bool less_than, bjc::F128 (&out)[3], bool resident = false) {
  constexpr uint32_t W = RowPairs<ROUND>::WIDTH;
  const uint32_t a0 = alternate_groups<ROUND>(a), a1 = alternate_groups<ROUND>(a >> W);
  const uint32_t b0 = alternate_groups<ROUND>(b), b1 = alternate_groups<ROUND>(b >> W);
  const uint32_t da = a0 ^ a1, db = b0 ^ b1;
  out[0] = pair_moment<ROUND>(tables, a0, b0);
  out[1] = pair_moment<ROUND>(tables, da, db);
  out[2] = pair_moment<ROUND>(tables, a1, b1);
  if (resident) {
    // The tables include C = A & B at each endpoint. Cancel that extra
    // linear term in the leading coefficient, where C does not contribute.
    out[1] = bjc::f128_add(out[1], pair_c<ROUND>(tables, da & db));
  } else {
    out[0] = bjc::f128_add(out[0], pair_c<ROUND>(tables, alternate_groups<ROUND>(c)));
    out[2] = bjc::f128_add(out[2], pair_c<ROUND>(tables, alternate_groups<ROUND>(c >> W)));
  }
  // At y = 0: `A0 (B0 + theta)` and `(A0 + A1)(B0 + B1 + theta)`.
  if (right_key) {
    out[0] = bjc::f128_add(out[0], pair_theta<ROUND>(tables, a0));
    out[1] = bjc::f128_add(out[1], pair_theta<ROUND>(tables, da));
  }
  if (less_than) out[0] = bjc::f128_add(out[0], high_theta);
}

#undef BJC_LOOKUP_FN
