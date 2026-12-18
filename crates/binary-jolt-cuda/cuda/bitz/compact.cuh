#pragma once
#include "bigint.cuh"
#include "round/recipe_fields.cuh"

#ifdef __CUDACC__
#define BJC_COMPACT_INLINE __host__ __device__ __forceinline__
#else
#define BJC_COMPACT_INLINE inline
#endif

enum class CompactOperation : uint32_t { Equality, FirstRound, Bind, Round, Reduce = 5, Terminal, WideForms };

struct BitzCompactArgs {
  bjc::PrimeConstants constants;
  uint64_t p[12], n[8];
  bjc::PrimeWord challenge;
  CompactOperation operation;
  uint32_t endpoint_one;
  uint64_t challenge_slot;
};
static_assert(sizeof(BitzCompactArgs) == 248, "compact zerocheck launch ABI");

namespace bjc_compact {
using bjc::prime_add;
using bjc::prime_mul;
using bjc::prime_sub;
using bjc::PrimeWord;
constexpr unsigned CLASS_WORDS = 10;
BJC_COMPACT_INLINE const uint64_t* words(uint64_t p) {
  return reinterpret_cast<const uint64_t*>(p);
}
BJC_COMPACT_INLINE const PrimeWord* fields(uint64_t p) {
  return reinterpret_cast<const PrimeWord*>(p);
}
BJC_COMPACT_INLINE bool slot_valid(const BitzCompactArgs& a) {
  if (a.operation == CompactOperation::WideForms) {
    if (!a.n[0] || !a.p[1] || !a.p[2] || !a.p[3] || !a.p[4] || a.challenge_slot) return false;
    if (!a.endpoint_one)
      return a.p[0] && a.p[11] && a.n[1] && a.n[2] && a.n[3] && !a.n[4] && a.n[6] && a.n[7];
    // Only the coefficient prepass reads jobs from p[4] and writes p[2] and p[3].
    if (a.endpoint_one != 1 || a.p[0] || a.challenge.lo || a.challenge.hi) return false;
    for (unsigned i = 5; i < 12; ++i)
      if (a.p[i]) return false;
    for (unsigned i = 1; i < 8; ++i)
      if (a.n[i]) return false;
    return true;
  }
  return !a.challenge_slot ||
         (a.operation == CompactOperation::Bind && a.challenge_slot % alignof(PrimeWord) == 0 &&
          a.challenge_slot <= ~uint64_t(0) - sizeof(PrimeWord));
}
BJC_COMPACT_INLINE const PrimeWord& challenge(const BitzCompactArgs& a) {
  return a.challenge_slot ? *fields(a.challenge_slot) : a.challenge;
}
BJC_COMPACT_INLINE PrimeWord* writable(uint64_t p) { return reinterpret_cast<PrimeWord*>(p); }
BJC_COMPACT_INLINE const uint64_t* cls(const BitzCompactArgs& a, uint64_t c) {
  return words(a.p[1]) + CLASS_WORDS * c;
}
BJC_COMPACT_INLINE const uint64_t* equation(const BitzCompactArgs& a, uint64_t e) {
  return words(a.p[2]) + 15 * e;
}
BJC_COMPACT_INLINE uint64_t prefix(const uint64_t* c, uint64_t round) {
  const uint64_t mask = (uint64_t(1) << round) - 1;
  return (c[2] >> round) + uint64_t((c[2] & mask) != 0);
}
BJC_COMPACT_INLINE uint64_t bank_prefix(const uint64_t* c, unsigned bank) {
  return prefix(c, 2 - bank);
}
BJC_COMPACT_INLINE uint64_t capacity(const uint64_t* c, uint64_t round) {
  const uint64_t n = c[3] >> round;
  return n ? n : 1;
}
BJC_COMPACT_INLINE uint64_t next_prefix(const uint64_t* c, uint64_t round) {
  return capacity(c, round) > 1 ? (prefix(c, round) + 1) / 2 : 1;
}
// The metadata trailer stores catalogue constants. The allocation contains live rows only.
// Bits `bit .. bit + width` of the byte row at `row`.
BJC_COMPACT_INLINE uint64_t slice_bytes(const uint8_t* row, uint64_t bit, unsigned width) {
  const unsigned shift = unsigned(bit % 8);
  const unsigned bytes = (width + shift + 7) / 8;
  uint64_t value = 0;
  for (unsigned k = 0; k < 8 && k < bytes; ++k) value |= uint64_t(row[bit / 8 + k]) << (8 * k);
  value >>= shift;
  if (bytes > 8) value |= uint64_t(row[bit / 8 + 8]) << (64 - shift);
  return width == 64 ? value : value & ((uint64_t(1) << width) - 1);
}
BJC_COMPACT_INLINE uint64_t slice(const BitzCompactArgs& a, const uint64_t* c, uint64_t row,
                                  uint64_t bit, unsigned width) {
  const auto* base = reinterpret_cast<const uint8_t*>(row < c[2] ? a.p[0] : a.p[1]);
  return slice_bytes(base + (row < c[2] ? c[0] + row * c[5] : c[6]), bit, width);
}
// Two's-complement limbs use unsigned operations throughout. Host descriptor admission
// bounds each A/B form below 2^126, and each neighbouring difference below 2^127.
BJC_COMPACT_INLINE PrimeWord signed_scale(PrimeWord coefficient, uint64_t scalar) {
  const auto low = bjc::prime_mul64(coefficient.lo, scalar);
  return {low.lo, low.hi + coefficient.hi * scalar};
}
BJC_COMPACT_INLINE PrimeWord signed_field(PrimeWord value, const BitzCompactArgs& a) {
  const bool negative = (value.hi >> 63) != 0;
  if (negative) value = bjc::prime_sub_raw({}, value);
  const auto encoded = bjc::prime_encode(value, a.constants);
  return negative ? bjc::prime_neg(encoded, a.constants) : encoded;
}
BJC_COMPACT_INLINE PrimeWord exact(const BitzCompactArgs& a, const uint64_t* c,
                                   const uint64_t* form, uint64_t row) {
  PrimeWord value{form[0], form[1]};
  for (uint64_t k = 0; k < form[3]; ++k) {
    const auto* t = words(a.p[3]) + 4 * (form[2] + k);
    value = bjc::prime_add_raw(value,
                               signed_scale({t[2], t[3]}, slice(a, c, row, t[0], unsigned(t[1]))));
  }
  return value;
}
BJC_COMPACT_INLINE PrimeWord output_form(const BitzCompactArgs& a, const uint64_t* c,
                                         const uint64_t* form, uint64_t row) {
  PrimeWord value{form[0], form[1]};
  for (uint64_t k = 0; k < form[3]; ++k) {
    const auto* t = words(a.p[3]) + 4 * (form[2] + k);
    const auto scalar = bjc::prime_encode({slice(a, c, row, t[0], unsigned(t[1])), 0}, a.constants);
    value = prime_add(value, prime_mul({t[2], t[3]}, scalar, a.constants), a.constants);
  }
  return value;
}
BJC_COMPACT_INLINE PrimeWord compact(const BitzCompactArgs& a, const uint64_t* c, const uint64_t* e,
                                     uint64_t row, unsigned side) {
  const auto* form = e + 3 + 4 * side;
  return side < 2 ? signed_field(exact(a, c, form, row), a) : output_form(a, c, form, row);
}
BJC_COMPACT_INLINE PrimeWord entry(const BitzCompactArgs& a, const uint64_t* c, const uint64_t* e,
                                   uint64_t row, unsigned side) {
  if (a.n[4] == 0) {
    if (!bjc_bigint::wide(c)) return compact(a, c, e, row, side);
    const uint64_t at = row < c[2] ? row : c[2];
    return fields(a.p[11])[e[0] + 3 * at + side];
  }
  const unsigned bank = unsigned(a.n[4] % 2);
  const uint64_t at = row < prefix(c, a.n[4]) ? row : bank_prefix(c, bank);
  return fields(a.p[5])[e[1 + bank] + 3 * at + side];
}
BJC_COMPACT_INLINE PrimeWord weight(const BitzCompactArgs& a, uint64_t pair) {
  return prime_mul(fields(a.p[7])[pair % a.n[6]], fields(a.p[7])[a.n[6] + pair / a.n[6]],
                   a.constants);
}
BJC_COMPACT_INLINE void endpoint(const BitzCompactArgs& a, const PrimeWord lo[3],
                                 const PrimeWord hi[3], PrimeWord& out) {
  const bjc_recipe::PrimeOps ops{a.constants};
  PrimeWord aa[2]{lo[0], hi[0]}, bb[2]{lo[1], hi[1]}, cc[2]{lo[2], hi[2]};
  if (a.endpoint_one)
    bjc_recipe::rank_one_endpoint_one(ops, aa, bb, cc, &out);
  else
    bjc_recipe::rank_one_endpoint_zero(ops, aa, bb, cc, &out);
}
BJC_COMPACT_INLINE void regular_terms(const BitzCompactArgs& a, const uint64_t* c,
                                      const uint64_t* e, uint64_t pair, PrimeWord out[2]) {
  const bjc_recipe::PrimeOps ops{a.constants};
  if (a.operation == CompactOperation::FirstRound && !bjc_bigint::wide(c)) {
    PrimeWord differences[2];
    for (unsigned side = 0; side < 2; ++side) {
      const auto* form = e + 3 + 4 * side;
      differences[side] = signed_field(
          bjc::prime_sub_raw(exact(a, c, form, 2 * pair + 1), exact(a, c, form, 2 * pair)), a);
    }
    const PrimeWord aa[2]{{}, differences[0]}, bb[2]{{}, differences[1]};
    bjc_recipe::rank_one_leading(ops, aa, bb, &out[1]);
    out[0] = {};
  } else {
    PrimeWord lo[3], hi[3];
    for (unsigned s = 0; s < 3; ++s) {
      lo[s] = entry(a, c, e, 2 * pair, s);
      hi[s] = entry(a, c, e, 2 * pair + 1, s);
    }
    endpoint(a, lo, hi, out[0]);
    const PrimeWord aa[2]{lo[0], hi[0]}, bb[2]{lo[1], hi[1]};
    bjc_recipe::rank_one_leading(ops, aa, bb, &out[1]);
  }
}
// Retaining each class's scalar separately lets this bounded scan reproduce the
// sum at a collapsed point while bind writes remain disjoint between classes.
BJC_COMPACT_INLINE bool point_terms(const BitzCompactArgs& a, uint64_t cindex, uint64_t eindex,
                                    PrimeWord out[2], uint64_t& pair) {
  const auto* c = cls(a, cindex);
  if (capacity(c, a.n[4]) > 1) return false;
  pair = c[9] >> (a.n[4] + 1);
  for (uint64_t k = 0; k < cindex; ++k) {
    const auto* other = cls(a, k);
    if (capacity(other, a.n[4]) == 1 && (other[9] >> (a.n[4] + 1)) == pair) return false;
  }
  PrimeWord values[2][3]{};
  for (uint64_t k = 0; k < a.n[1]; ++k) {
    const auto* other = cls(a, k);
    if (capacity(other, a.n[4]) > 1 || (other[9] >> (a.n[4] + 1)) != pair || eindex >= other[8])
      continue;
    const auto* e = equation(a, other[7] + eindex);
    const unsigned side = unsigned((other[9] >> a.n[4]) & 1);
    for (unsigned s = 0; s < 3; ++s)
      values[side][s] = prime_add(values[side][s], entry(a, other, e, 0, s), a.constants);
  }
  endpoint(a, values[0], values[1], out[0]);
  const bjc_recipe::PrimeOps ops{a.constants};
  const PrimeWord aa[2]{values[0][0], values[1][0]}, bb[2]{values[0][1], values[1][1]};
  bjc_recipe::rank_one_leading(ops, aa, bb, &out[1]);
  return true;
}
BJC_COMPACT_INLINE void round_task(const BitzCompactArgs& a, uint64_t task, PrimeWord out[2]) {
  out[0] = {};
  out[1] = {};
  uint64_t pair = 0, eindex = 0;
  bool found = false;
  for (uint64_t k = 0; k < a.n[1]; ++k) {
    const auto* c = cls(a, k);
    const uint64_t pairs = capacity(c, a.n[4]) > 1 ? (prefix(c, a.n[4]) + 1) / 2 : 0;
    const uint64_t count = pairs * c[8];
    if (task < count) {
      eindex = task / pairs;
      const uint64_t local = task % pairs;
      regular_terms(a, c, equation(a, c[7] + eindex), local, out);
      pair = (c[9] >> (a.n[4] + 1)) + local;
      found = true;
      break;
    }
    task -= count;
  }
  if (!found) {
    eindex = task % a.n[3];
    if (!point_terms(a, task / a.n[3], eindex, out, pair)) return;
  }
  const auto scale = prime_mul(weight(a, pair), fields(a.p[4])[a.n[5] + eindex], a.constants);
  for (unsigned k = 0; k < 2; ++k) out[k] = prime_mul(scale, out[k], a.constants);
}
BJC_COMPACT_INLINE PrimeWord fold(PrimeWord lo, PrimeWord hi, const BitzCompactArgs& a) {
  PrimeWord out;
  bjc_recipe::affine(bjc_recipe::PrimeOps{a.constants}, &lo, &hi, &challenge(a), &out);
  return out;
}
BJC_COMPACT_INLINE void bind_task(const BitzCompactArgs& a, uint64_t task) {
  for (uint64_t k = 0; k < a.n[1]; ++k) {
    const auto* c = cls(a, k);
    const uint64_t next = next_prefix(c, a.n[4]), count = c[8] * (next + 1);
    if (task >= count) {
      task -= count;
      continue;
    }
    const auto* e = equation(a, c[7] + task / (next + 1));
    const unsigned bank = unsigned((a.n[4] + 1) % 2);
    const uint64_t row = task % (next + 1), tail = bank_prefix(c, bank);
    for (unsigned s = 0; s < 3; ++s) {
      PrimeWord value{};
      if (row == next)
        value = entry(a, c, e, c[2], s);
      else if (capacity(c, a.n[4]) > 1)
        value = fold(entry(a, c, e, 2 * row, s), entry(a, c, e, 2 * row + 1, s), a);
      else {
        const auto scale =
            (c[9] >> a.n[4]) & 1 ? challenge(a) : prime_sub(a.constants.r, challenge(a), a.constants);
        value = prime_mul(entry(a, c, e, 0, s), scale, a.constants);
      }
      writable(a.p[6])[e[1 + bank] + 3 * (row == next ? tail : row) + s] = value;
    }
    return;
  }
}
BJC_COMPACT_INLINE unsigned log2_power(uint64_t value) {
  unsigned log = 0;
  while (value > 1) {
    value >>= 1;
    ++log;
  }
  return log;
}
// One thread per nonzero coefficient. p[4] holds four words per job and
// then (signed scale, binary shift) pairs, independent of the proof prime.
BJC_COMPACT_INLINE void lower_coefficient(const BitzCompactArgs& a, uint64_t task) {
  const auto* job = words(a.p[4]) + 4 * task;
  const auto* digits = words(a.p[4]) + 4 * a.n[0] + job[2];
  PrimeWord sum{};
  for (uint64_t i = 0; i < job[3]; ++i) {
    const uint64_t scale = digits[2 * i];
    const bool negative = (scale >> 63) != 0;
    PrimeWord term{negative ? uint64_t(0) - scale : scale, 0};
    for (uint64_t j = 0; j < digits[2 * i + 1]; ++j)
      term = prime_add(term, term, a.constants);
    sum = negative ? prime_sub(sum, term, a.constants) : prime_add(sum, term, a.constants);
  }
  sum = bjc::prime_encode(sum, a.constants);
  if (job[1] & 2) sum = bjc::prime_encode(sum, a.constants);
  auto* dst = reinterpret_cast<uint64_t*>(a.p[job[1] & 1 ? 2 : 3]) + job[0];
  dst[0] = sum.lo;
  dst[1] = sum.hi;
}
BJC_COMPACT_INLINE void initialize_form(const BitzCompactArgs& a, uint64_t task) {
  for (uint64_t k = 0; k < a.n[1]; ++k) {
    const auto* c = cls(a, k);
    if (!bjc_bigint::wide(c)) continue;
    const uint64_t slots = c[2] + 1, count = c[8] * slots;
    if (task >= count) {
      task -= count;
      continue;
    }
    const uint64_t row = task % slots;
    const auto* e = equation(a, c[7] + task / slots);
    auto limbs = bjc_bigint::limbs(a.p[10] ? a.p[10] : a.p[0], a.p[1], c, row);
    for (unsigned side = 0; side < 3; ++side)
      writable(a.p[11])[e[0] + 3 * row + side] =
          bjc_bigint::form(a.constants, limbs, words(a.p[3]), e + 3 + 4 * side);
    return;
  }
}
BJC_COMPACT_INLINE void task(const BitzCompactArgs& a, uint64_t i) {
  if (a.operation == CompactOperation::WideForms && a.endpoint_one)
    lower_coefficient(a, i);
  else if (a.operation == CompactOperation::WideForms)
    initialize_form(a, i);
  else if (a.operation == CompactOperation::Equality) {
    const uint64_t inner = a.n[6], outer = uint64_t(1) << (a.n[5] - a.n[4] - 1 - log2_power(inner));
    const bool high = i >= inner;
    uint64_t index = high ? i - inner : i;
    const uint64_t first = a.n[4] + 1 + (high ? uint64_t(log2_power(inner)) : 0);
    const uint64_t count = high ? uint64_t(log2_power(outer)) : uint64_t(log2_power(inner));
    PrimeWord value = a.constants.r;
    for (uint64_t bit = 0; bit < count; ++bit) {
      const auto tau = fields(a.p[4])[first + bit];
      value =
          prime_mul(value, (index >> bit) & 1 ? tau : prime_sub(a.constants.r, tau, a.constants),
                    a.constants);
    }
    writable(a.p[7])[i] = value;
  } else if (a.operation == CompactOperation::Bind)
    bind_task(a, i);
  else if (a.operation == CompactOperation::Terminal) {
    const uint64_t eindex = i / 3;
    const unsigned side = unsigned(i % 3);
    PrimeWord value{};
    for (uint64_t k = 0; k < a.n[1]; ++k) {
      const auto* c = cls(a, k);
      if (eindex < c[8])
        value = prime_add(value, entry(a, c, equation(a, c[7] + eindex), 0, side), a.constants);
    }
    writable(a.p[9])[i] = bjc::prime_decode(value, a.constants);
  }
}
}  // namespace bjc_compact
#undef BJC_COMPACT_INLINE
