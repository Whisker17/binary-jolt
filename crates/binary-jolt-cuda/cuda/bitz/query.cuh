#pragma once
#include "compact.cuh"

#ifdef __CUDACC__
#define BJC_QUERY_INLINE __host__ __device__ __forceinline__
#else
#define BJC_QUERY_INLINE inline
#endif

struct BitzQueryArgs {
  bjc::PrimeConstants constants;
  uint64_t p[12];
  uint64_t classes, rectangles, log_slots, log_bits, tiles, columns, max_width;
  bjc::PrimeWord challenge;
  uint64_t bound;
  uint32_t operation, reserved;
  uint64_t challenge_slot;
};
static_assert(sizeof(BitzQueryArgs) == 248, "resident query launch ABI");

namespace bjc_query {
using bjc::PrimeWord;
using bjc::prime_add;
using bjc::prime_mul;
using bjc::prime_sub;

BJC_QUERY_INLINE const uint64_t* words(uint64_t p) {
  return reinterpret_cast<const uint64_t*>(p);
}
BJC_QUERY_INLINE const PrimeWord* fields(uint64_t p) {
  return reinterpret_cast<const PrimeWord*>(p);
}
BJC_QUERY_INLINE bool slot_valid(const BitzQueryArgs& a) {
  // PrepareBind's task grid has a one-time coefficient prepass with no challenge.
  if (a.reserved)
    return a.reserved == 1 && a.operation == 3 && !a.bound && !a.challenge_slot &&
           a.p[2] && a.p[3] && a.p[11];
  return !a.challenge_slot ||
         ((a.operation == 3 || a.operation == 4) && a.challenge_slot % alignof(PrimeWord) == 0 &&
          a.challenge_slot <= ~uint64_t(0) - sizeof(PrimeWord));
}
BJC_QUERY_INLINE const PrimeWord& challenge(const BitzQueryArgs& a) {
  return a.challenge_slot ? *fields(a.challenge_slot) : a.challenge;
}
BJC_QUERY_INLINE PrimeWord* writable(uint64_t p) { return reinterpret_cast<PrimeWord*>(p); }
BJC_QUERY_INLINE PrimeWord* scratch(const BitzQueryArgs& a) {
  return writable(a.p[8]) + a.log_bits + a.max_width;
}
BJC_QUERY_INLINE const uint64_t* cls(const BitzQueryArgs& a, uint64_t c) {
  return words(a.p[1]) + bjc_compact::CLASS_WORDS * c;
}
BJC_QUERY_INLINE const uint64_t* rectangle(const BitzQueryArgs& a, uint64_t k) {
  return words(a.p[4]) + 5 * k;
}
BJC_QUERY_INLINE uint64_t log_capacity(const uint64_t* c) {
  uint64_t bits = 0;
  for (uint64_t capacity = c[3]; capacity > 1; capacity >>= 1) ++bits;
  return bits;
}
BJC_QUERY_INLINE uint64_t cache_offset(const BitzQueryArgs& a, uint64_t c) {
  uint64_t offset = 0;
  for (uint64_t i = 0; i < c; ++i) offset += cls(a, i)[2] + 2;
  return offset;
}
BJC_QUERY_INLINE uint64_t column_offset(const BitzQueryArgs& a, uint64_t k) {
  uint64_t offset = 0;
  for (uint64_t i = 0; i < k; ++i) offset += uint64_t(1) << rectangle(a, i)[2];
  return offset;
}
enum class QueryPhase { Packed, Dense, Point };

struct QueryIndexOps {
  using Value = uint64_t;
  BJC_QUERY_INLINE uint64_t one() const { return 1; }
  BJC_QUERY_INLINE uint64_t add(uint64_t a, uint64_t b) const { return a + b; }
  BJC_QUERY_INLINE uint64_t sub(uint64_t a, uint64_t b) const { return a - b; }
  BJC_QUERY_INLINE uint64_t shr(uint64_t a, uint64_t b) const { return b < 64 ? a >> b : 0; }
  BJC_QUERY_INLINE uint64_t select_less(uint64_t a, uint64_t b, uint64_t yes, uint64_t no) const {
    return a < b ? yes : no;
  }
};
BJC_QUERY_INLINE uint64_t state_offset(const BitzQueryArgs& a, uint64_t k) {
  uint64_t offset = 0;
  for (uint64_t i = 0; i < k; ++i) {
    const auto* r = rectangle(a, i);
    const uint64_t width = uint64_t(1) << r[2];
    uint64_t size;
    bjc_recipe::query_bank_words(QueryIndexOps{}, &width, cls(a, r[0]) + 2, &size);
    offset += size;
  }
  return offset;
}
BJC_QUERY_INLINE QueryPhase phase(const uint64_t* r, uint64_t bound) {
  uint64_t tag;
  bjc_recipe::query_phase(QueryIndexOps{}, &bound, r + 2, r + 3, &tag);
  return static_cast<QueryPhase>(tag);
}
BJC_QUERY_INLINE uint64_t point_index(const uint64_t* r, uint64_t bound) {
  uint64_t index;
  bjc_recipe::query_point(QueryIndexOps{}, r + 4, &bound, &index);
  return index;
}

struct QueryPiece {
  uint64_t index;
  const uint64_t* rectangle;
  const uint64_t* records;
  uint64_t state, cache, column;
};

BJC_QUERY_INLINE QueryPiece piece(const BitzQueryArgs& a, uint64_t k) {
  const auto* r = rectangle(a, k);
  return {k, r, cls(a, r[0]), state_offset(a, k), cache_offset(a, r[0]), column_offset(a, k)};
}
BJC_QUERY_INLINE uint64_t prefix(uint64_t live, uint64_t bound) {
  uint64_t size;
  bjc_recipe::query_prefix(QueryIndexOps{}, &live, &bound, &size);
  return size;
}
// Split the first generation's even and odd parents into contiguous halves.
// The first bind overwrites each lane's own low parent. The shrinking later
// generations alternate contiguous slices in these same halves.
struct FoldSlice {
  uint64_t bound, half, alternate;

  BJC_QUERY_INLINE FoldSlice(uint64_t len, uint64_t bound)
      : bound(bound), half(prefix(len, 1)), alternate(len > 1 ? half : 0) {}

  BJC_QUERY_INLINE uint64_t initialize(uint64_t row) const {
    return (row >> 1) + (row & 1) * half;
  }

  BJC_QUERY_INLINE uint64_t low(uint64_t pair) const {
    return bound ? 2 * pair + ((bound & 1) ? 0 : alternate) : pair;
  }

  BJC_QUERY_INLINE uint64_t high_delta() const {
    return bound ? 1 : half;
  }

  BJC_QUERY_INLINE uint64_t next(uint64_t pair) const {
    return pair + ((bound & 1) ? alternate : 0);
  }
};

BJC_QUERY_INLINE uint64_t ctz64(uint64_t x) {
#ifdef __CUDA_ARCH__
  return uint64_t(__ffsll(static_cast<long long>(x)) - 1);
#else
  return uint64_t(__builtin_ctzll(x));
#endif
}

// 192-bit sum of canonical Montgomery elements (< q < 2^128). At most 2^63 terms
// (including block-wide merges) keep the exact sum below 2^191 < 2^192.
// Kept trivially default-constructible for __shared__ staging.
struct PrimeBitSum {
  uint64_t lo, hi, top;

  BJC_QUERY_INLINE void add_masked(PrimeWord a, bool bit) {
    const uint64_t mask = -uint64_t(bit);
    const uint64_t a_lo = a.lo & mask;
    const uint64_t a_hi = a.hi & mask;
#ifdef __CUDA_ARCH__
    asm("add.cc.u64  %0, %0, %3;\n\t"
        "addc.cc.u64 %1, %1, %4;\n\t"
        "addc.u64    %2, %2, 0;"
        : "+l"(lo), "+l"(hi), "+l"(top)
        : "l"(a_lo), "l"(a_hi));
#else
    uint64_t carry;
    const PrimeWord sum = bjc::prime_add_raw({lo, hi}, {a_lo, a_hi}, carry);
    lo = sum.lo;
    hi = sum.hi;
    top += carry;
#endif
  }

  BJC_QUERY_INLINE void merge(const PrimeBitSum& other) {
#ifdef __CUDA_ARCH__
    asm("add.cc.u64  %0, %0, %3;\n\t"
        "addc.cc.u64 %1, %1, %4;\n\t"
        "addc.u64    %2, %2, %5;"
        : "+l"(lo), "+l"(hi), "+l"(top)
        : "l"(other.lo), "l"(other.hi), "l"(other.top));
#else
    uint64_t carry;
    const PrimeWord sum = bjc::prime_add_raw({lo, hi}, {other.lo, other.hi}, carry);
    lo = sum.lo;
    hi = sum.hi;
    top += other.top + carry;
#endif
  }

  BJC_QUERY_INLINE PrimeWord reduce(const bjc::PrimeConstants& p) const {
    const PrimeWord low_mod = prime_mul(PrimeWord{lo, hi}, p.r, p);
    if (!top) return low_mod;
    return prime_add(low_mod, prime_mul(PrimeWord{top, 0}, p.r2, p), p);
  }
};

BJC_QUERY_INLINE PrimeWord eq_index(const BitzQueryArgs& a, const PrimeWord* point,
                                    uint64_t bits, uint64_t index) {
  if (bits == 0) return a.constants.r;
  PrimeWord value = (index & 1) ? point[0] : prime_sub(a.constants.r, point[0], a.constants);
  for (uint64_t bit = 1; bit < bits; ++bit)
    value = prime_mul(value, (index >> bit) & 1 ? point[bit] : prime_sub(a.constants.r, point[bit], a.constants),
                      a.constants);
  return value;
}
BJC_QUERY_INLINE PrimeWord dummy_mass(const BitzQueryArgs& a, const PrimeWord* point,
                                      uint64_t bits, uint64_t live) {
  if (live == (uint64_t(1) << bits)) return {};
  const bjc_recipe::PrimeOps ops{a.constants};
  PrimeWord prefix[2] = {{}, a.constants.r};
  for (uint64_t bit = bits; bit-- > 0;) {
    if ((live >> bit) & 1)
      bjc_recipe::record_prefix_high(ops, prefix, point + bit, prefix);
    else
      bjc_recipe::record_prefix_low(ops, prefix, point + bit, prefix);
  }
  PrimeWord mass;
  bjc_recipe::record_mass_complement(ops, prefix, &mass);
  return mass;
}
BJC_QUERY_INLINE PrimeWord block_weight(const BitzQueryArgs& a, const uint64_t* c) {
  const uint64_t bits = log_capacity(c);
  return eq_index(a, fields(a.p[5]) + bits, a.log_slots - bits, c[9] >> bits);
}
BJC_QUERY_INLINE PrimeWord affine(const BitzQueryArgs& a, PrimeWord low, PrimeWord high) {
  PrimeWord out;
  bjc_recipe::affine(bjc_recipe::PrimeOps{a.constants}, &low, &high, &challenge(a), &out);
  return out;
}
BJC_QUERY_INLINE PrimeWord eq_coordinate(const BitzQueryArgs& a, PrimeWord rho) {
  PrimeWord out;
  bjc_recipe::fq_query_equality(bjc_recipe::PrimeOps{a.constants}, &rho, &challenge(a), &out);
  return out;
}
BJC_QUERY_INLINE BitzCompactArgs compact_args(const BitzQueryArgs& a) {
  BitzCompactArgs out{};
  out.constants = a.constants;
  for (unsigned i = 0; i < 4; ++i) out.p[i] = a.p[i];
  return out;
}
BJC_QUERY_INLINE uint64_t row_byte_slice(const BitzQueryArgs& a, const uint64_t* c, uint64_t row,
                                         uint64_t bit, unsigned count, bool is_wide) {
  if (is_wide)
    return bjc_bigint::slice(a.p[10] ? a.p[10] : a.p[0], a.p[1], c, row, bit, count);
  return bjc_compact::slice(compact_args(a), c, row, bit, count);
}
BJC_QUERY_INLINE uint64_t row_byte(const BitzQueryArgs& a, const uint64_t* c,
                                  const uint64_t* r, uint64_t row, uint64_t byte) {
  const uint64_t width = uint64_t(1) << r[2], bit = r[1] + 8 * byte;
  if (8 * byte >= width || bit >= c[4]) return 0;
  uint64_t count = width - 8 * byte;
  if (count > 8) count = 8;
  if (count > c[4] - bit) count = c[4] - bit;
  return row_byte_slice(a, c, row, bit, unsigned(count), bjc_bigint::wide(c));
}
BJC_QUERY_INLINE PrimeWord coefficient(const BitzQueryArgs& a, const uint64_t* r, uint64_t bit) {
  const auto* c = cls(a, r[0]);
  const uint64_t position = r[1] + bit;
  if (position >= c[4]) return {};
  const auto* lambdas = fields(a.p[5]) + a.log_slots;
  PrimeWord sum{};
  for (uint64_t equation = 0; equation < c[8]; ++equation) {
    const auto* e = words(a.p[2]) + 15 * (c[7] + equation);
    for (unsigned side = 0; side < 3; ++side) {
      const auto* form = e + 3 + 4 * side;
      for (uint64_t j = 0; j < form[3]; ++j) {
        const auto* term = words(a.p[3]) + 4 * (form[2] + j);
        if (position < term[0] || position - term[0] >= term[1]) continue;
        PrimeWord value{term[2], term[3]};
        // Wide forms multiply canonical slices by c R^2. Query weights need c R.
        if (bjc_bigint::wide(c)) value = bjc::prime_decode(value, a.constants);
        else if (side < 2) value = bjc_compact::signed_field(value, compact_args(a));
        const bjc_recipe::PrimeOps ops{a.constants};
        bjc_recipe::fq_query_slice_weight(ops, &value, lambdas + 3 * equation + side, &value);
        for (uint64_t shift = 0; shift < position - term[0]; ++shift)
          bjc_recipe::fq_query_slice_double(ops, &value, &value);
        sum = prime_add(sum, value, a.constants);
      }
    }
  }
  return sum;
}
BJC_QUERY_INLINE PrimeWord piece_coefficient(const BitzQueryArgs& a, const QueryPiece& piece,
                                             uint64_t bit) {
  return a.p[11] ? fields(a.p[11])[piece.column + bit] : coefficient(a, piece.rectangle, bit);
}
BJC_QUERY_INLINE PrimeWord row_projection(const BitzQueryArgs& a, const uint64_t* c,
                                          const uint64_t* r, uint64_t row) {
  const uint64_t width = uint64_t(1) << r[2];
  const uint64_t start = r[1];
  if (start >= c[4]) return {};
  uint64_t live = c[4] - start;
  if (live > width) live = width;
  const bool is_wide = bjc_bigint::wide(c);
  if (width == 1)
    return (row_byte_slice(a, c, row, start, 1, is_wide) & 1) ? a.constants.r : PrimeWord{};
  const auto* eq = fields(a.p[8]) + a.log_bits;
  PrimeBitSum sum{};
  if (is_wide) {
    auto limb = bjc_bigint::limbs(a.p[10] ? a.p[10] : a.p[0], a.p[1], c, row);
    for (uint64_t offset = 0; offset < live; offset += 64) {
      const unsigned take = unsigned(live - offset < 64 ? live - offset : 64);
      uint64_t word = limb.read(start + offset, take);
      while (word) {
        const unsigned bit = unsigned(ctz64(word));
        word &= word - 1;
        sum.add_masked(eq[offset + bit], true);
      }
    }
  } else {
    const auto* base = reinterpret_cast<const uint8_t*>(row < c[2] ? a.p[0] : a.p[1]) +
        (row < c[2] ? c[0] + row * c[5] : c[6]);
    for (uint64_t offset = 0; offset < live; offset += 64) {
      const unsigned take = unsigned(live - offset < 64 ? live - offset : 64);
      uint64_t word = bjc_compact::slice_bytes(base, start + offset, take);
      while (word) {
        const unsigned bit = unsigned(ctz64(word));
        word &= word - 1;
        sum.add_masked(eq[offset + bit], true);
      }
    }
  }
  return sum.reduce(a.constants);
}
BJC_QUERY_INLINE bool completed(const BitzQueryArgs& a, uint64_t k, uint64_t bound) {
  return phase(rectangle(a, k), bound) == QueryPhase::Point;
}
BJC_QUERY_INLINE bool representative(const BitzQueryArgs& a, uint64_t k, uint64_t bound) {
  if (!completed(a, k, bound)) return false;
  const uint64_t index = point_index(rectangle(a, k), bound);
  for (uint64_t j = 0; j < k; ++j)
    if (completed(a, j, bound) && (point_index(rectangle(a, j), bound)) == index) return false;
  return true;
}
BJC_QUERY_INLINE void point_pair(const BitzQueryArgs& a, uint64_t index,
                                 PrimeWord (&low)[2], PrimeWord (&high)[2]) {
  low[0] = low[1] = high[0] = high[1] = {};
  bool found[2]{};
  for (uint64_t k = 0; k < a.rectangles; ++k) {
    const auto* r = rectangle(a, k);
    if (phase(r, a.bound) != QueryPhase::Point || point_index(r, a.bound + 1) != index) continue;
    const uint64_t side = point_index(r, a.bound) & 1;
    if (found[side]) continue;
    const auto* source = fields(a.p[7]) + state_offset(a, k);
    auto* output = side ? high : low;
    output[0] = source[0];
    output[1] = source[1];
    found[side] = true;
    if (found[0] && found[1]) break;
  }
}
BJC_QUERY_INLINE uint64_t piece_tasks(const BitzQueryArgs& a, const QueryPiece& piece) {
  const auto* r = piece.rectangle;
  const bool initialize = a.operation == 2;
  const uint64_t bound = initialize ? 0 : a.bound + 1;
  const auto current = phase(r, a.bound);
  switch (phase(r, bound)) {
    case QueryPhase::Packed: return (uint64_t(2) << r[2]) >> bound;
    case QueryPhase::Dense:
      return prefix(piece.records[2], bound - r[2]) + (current == QueryPhase::Dense && !initialize ? 1 : 2);
    case QueryPhase::Point: return current == QueryPhase::Point && !initialize ? 1 : 2;
  }
  return 0;
}
BJC_QUERY_INLINE PrimeWord weight_scale(const BitzQueryArgs& a, uint64_t k, const uint64_t* c) {
  return a.p[11] ? fields(a.p[11])[a.columns + k] : block_weight(a, c);
}
BJC_QUERY_INLINE void weight_task(const BitzQueryArgs& a, uint64_t k, const uint64_t* c,
                                  uint64_t cache, uint64_t i) {
  const auto scale = weight_scale(a, k, c);
  PrimeWord value = scale;
  if (i < c[2]) value = prime_mul(scale, eq_index(a, fields(a.p[5]), log_capacity(c), i), a.constants);
  if (i == c[2] + 1)
    value = prime_mul(scale, dummy_mass(a, fields(a.p[5]), log_capacity(c), c[2]), a.constants);
  writable(a.p[6])[cache + i] = value;
}
BJC_QUERY_INLINE uint64_t prepare_tasks(const BitzQueryArgs& a) {
  if (a.reserved) return a.columns + a.classes;
  return 1 + (uint64_t(1) << (a.bound + 1)) + a.rectangles;
}
BJC_QUERY_INLINE void prepare_task(const BitzQueryArgs& a, uint64_t i) {
  if (a.reserved) {
    auto* out = writable(a.p[11]) + i;
    if (i >= a.columns) {
      *out = block_weight(a, cls(a, i - a.columns));
      return;
    }
    for (uint64_t k = 0; k < a.rectangles; ++k) {
      const auto* r = rectangle(a, k);
      const uint64_t width = uint64_t(1) << r[2];
      if (i < width) {
        *out = coefficient(a, r, i);
        return;
      }
      i -= width;
    }
    return;
  }
  if (i == 0) { writable(a.p[8])[a.bound] = challenge(a); return; }
  --i;
  const uint64_t width = uint64_t(1) << (a.bound + 1);
  if (i >= width) {
    const uint64_t k = i - width;
    if (rectangle(a, k)[2] == a.bound + 1) {
      // All projection workers can overwrite their slots after the coefficient
      // pair is consumed. The previous reply no longer needs reduction scratch.
      const auto* state = fields(a.p[7]) + state_offset(a, k);
      const FoldSlice packed(width, a.bound);
      const auto at = packed.low(0);
      scratch(a)[k] = affine(a, state[at], state[at + packed.high_delta()]);
    }
    return;
  }
  const PrimeWord c0 = a.bound == 0 ? challenge(a) : fields(a.p[8])[0];
  PrimeWord value = (i & 1) ? c0 : prime_sub(a.constants.r, c0, a.constants);
  for (uint64_t bit = 1; bit <= a.bound; ++bit) {
    const PrimeWord coordinate = bit == a.bound ? challenge(a) : fields(a.p[8])[bit];
    value = prime_mul(value, (i >> bit) & 1 ? coordinate : prime_sub(a.constants.r, coordinate, a.constants),
                      a.constants);
  }
  writable(a.p[8])[a.log_bits + i] = value;
}
BJC_QUERY_INLINE void terminal(const BitzQueryArgs& a) {
  for (uint64_t k = 0; k < a.rectangles; ++k)
    if (representative(a, k, a.bound)) {
      writable(a.p[9])[0] = bjc::prime_decode(fields(a.p[7])[state_offset(a, k) + 1], a.constants);
      return;
    }
  writable(a.p[9])[0] = {};
}
BJC_QUERY_INLINE void project_value(const BitzQueryArgs& a, const QueryPiece& piece,
                                         PrimeWord* state, uint64_t i, QueryPhase phase) {
  const auto* c = piece.records;
  const auto* r = piece.rectangle;
  if (phase == QueryPhase::Point) {
    state[1] = row_projection(a, c, r, 0);
  } else if (i == 1) {
    state[1] = row_projection(a, c, r, c[2]);
  } else {
    const uint64_t row = i - 2;
    state[2 + FoldSlice(c[2], 0).initialize(row)] = row_projection(a, c, r, row);
  }
}
BJC_QUERY_INLINE void piece_task(const BitzQueryArgs& a, const QueryPiece& piece, uint64_t i) {
  const auto* r = piece.rectangle;
  const auto* c = piece.records;
  const uint64_t width = uint64_t(1) << r[2];
  auto* state = writable(a.p[7]) + piece.state;
  const auto current = phase(r, a.bound);
  if (a.operation == 2) {
    if (current == QueryPhase::Packed) {
      const FoldSlice packed(width, 0);
      if (i < width) {
        state[packed.initialize(i)] = piece_coefficient(a, piece, i);
      } else {
        const uint64_t column = i - width;
        PrimeWord sum{};
        for (uint64_t tile = 0; tile < a.tiles; ++tile)
          sum = prime_add(sum, scratch(a)[tile * a.columns + piece.column + column], a.constants);
        state[width + packed.initialize(column)] = sum;
      }
    } else if (i == 0) {
      state[0] = prime_mul(piece_coefficient(a, piece, 0), fields(a.p[6])[piece.cache + c[2]], a.constants);
    } else {
      project_value(a, piece, state, i, current);
    }
    return;
  }

  const uint64_t next_bound = a.bound + 1;
  const auto next_phase = phase(r, next_bound);
  if (current == QueryPhase::Packed) {
    if (next_phase == QueryPhase::Packed) {
      const FoldSlice packed(width, a.bound);
      const uint64_t next = width >> next_bound;
      const uint64_t pair = i < next ? i : i - next;
      auto* vector = state + (i < next ? 0 : width);
      const auto at = packed.low(pair);
      vector[packed.next(pair)] = affine(a, vector[at], vector[at + packed.high_delta()]);
    } else if (i == 0) {
      state[0] = prime_mul(scratch(a)[piece.index], fields(a.p[6])[piece.cache + c[2]], a.constants);
    } else {
      project_value(a, piece, state, i, next_phase);
    }
  } else if (current == QueryPhase::Dense) {
    const uint64_t record_bound = a.bound - r[2], live = prefix(c[2], record_bound);
    if (i == 0) {
      state[0] = prime_mul(state[0], eq_coordinate(a, fields(a.p[5])[record_bound]), a.constants);
    } else {
      const FoldSlice dense(c[2], record_bound);
      const uint64_t pair = i - 1, at = 2 + dense.low(pair);
      const auto high = 2 * pair + 1 < live ? state[at + dense.high_delta()] : state[1];
      state[next_phase == QueryPhase::Point ? 1 : 2 + dense.next(pair)] = affine(a, state[at], high);
    }
  } else if (representative(a, piece.index, a.bound)) {
    const uint64_t key = point_index(r, next_bound);
    for (uint64_t j = 0; j < piece.index; ++j)
      if (representative(a, j, a.bound) && (point_index(rectangle(a, j), next_bound)) == key) return;
    // Only this key's writer consumes these parent points.
    PrimeWord low[2], high[2];
    point_pair(a, key, low, high);
    for (unsigned j = 0; j < 2; ++j) state[j] = affine(a, low[j], high[j]);
  }
}
BJC_QUERY_INLINE void pair_products(const BitzQueryArgs& a, const PrimeWord (&weights)[2],
                                    const PrimeWord (&values)[2], PrimeWord (&out)[2]) {
  bjc_recipe::bit_product(bjc_recipe::PrimeOps{a.constants}, weights, values, out);
}
BJC_QUERY_INLINE void round_pair(const BitzQueryArgs& a, const QueryPiece& piece, uint64_t pair,
                                 PrimeWord (&out)[2]) {
  const auto* r = piece.rectangle;
  const auto* c = piece.records;
  const auto* source = fields(a.p[7]) + piece.state;
  PrimeWord weights[2], values[2];
  if (phase(r, a.bound) == QueryPhase::Packed) {
    const uint64_t width = uint64_t(1) << r[2];
    const FoldSlice packed(width, a.bound);
    const auto at = packed.low(pair), high = at + packed.high_delta();
    weights[0] = source[at];
    weights[1] = source[high];
    values[0] = source[width + at];
    values[1] = source[width + high];
  } else {
    const uint64_t record_bound = a.bound - r[2], live = prefix(c[2], record_bound);
    const auto* rho = fields(a.p[5]) + record_bound;
    const uint64_t bits = r[3] - a.bound;
    const auto high = prime_mul(source[0], eq_index(a, rho + 1, bits - 1, pair), a.constants);
    weights[1] = prime_mul(high, rho[0], a.constants);
    weights[0] = prime_sub(high, weights[1], a.constants);
    const FoldSlice dense(c[2], record_bound);
    const auto at = 2 + dense.low(pair);
    values[0] = source[at];
    values[1] = 2 * pair + 1 < live ? source[at + dense.high_delta()] : source[1];
  }
  pair_products(a, weights, values, out);
}
BJC_QUERY_INLINE uint64_t round_pairs(const BitzQueryArgs& a, const QueryPiece& piece) {
  const auto* r = piece.rectangle;
  switch (phase(r, a.bound)) {
    case QueryPhase::Packed: return (uint64_t(1) << r[2]) >> (a.bound + 1);
    case QueryPhase::Dense: return (prefix(piece.records[2], a.bound - r[2]) + 1) / 2;
    case QueryPhase::Point: return 0;
  }
  return 0;
}
BJC_QUERY_INLINE PrimeWord tail_correction(const BitzQueryArgs& a, const QueryPiece& piece) {
  const auto* r = piece.rectangle;
  if (phase(r, a.bound) != QueryPhase::Dense) return {};
  const uint64_t record_bound = a.bound - r[2], pairs = round_pairs(a, piece);
  const uint64_t bits = r[3] - a.bound;
  if (pairs == (uint64_t(1) << (bits - 1))) return {};
  const auto* source = fields(a.p[7]) + piece.state;
  const auto* rho = fields(a.p[5]) + record_bound;
  const auto tail = dummy_mass(a, rho + 1, bits - 1, pairs);
  PrimeWord correction;
  bjc_recipe::fq_query_tail_correction(bjc_recipe::PrimeOps{a.constants}, source, rho, &tail, &correction);
  return correction;
}
BJC_QUERY_INLINE void point_round(const BitzQueryArgs& a, uint64_t k, PrimeWord (&out)[2]) {
  out[0] = out[1] = {};
  if (!representative(a, k, a.bound)) return;
  const uint64_t pair = point_index(rectangle(a, k), (a.bound + 1));
  for (uint64_t j = 0; j < k; ++j)
    if (representative(a, j, a.bound) && (point_index(rectangle(a, j), (a.bound + 1))) == pair) return;
  PrimeWord low[2], high[2], weights[2], values[2];
  point_pair(a, pair, low, high);
  weights[0] = low[0]; weights[1] = high[0];
  values[0] = low[1]; values[1] = high[1];
  pair_products(a, weights, values, out);
}
BJC_QUERY_INLINE void round_packet_piece(const BitzQueryArgs& a, const QueryPiece& view,
                                         uint64_t tile, uint64_t lane, uint64_t width,
                                         PrimeWord (&sums)[2]) {
  const auto* r = view.rectangle;
  const auto current = phase(r, a.bound);
  const auto pairs = round_pairs(a, view);
  if (current == QueryPhase::Packed) {
    const auto* source = fields(a.p[7]) + view.state;
    const uint64_t rect_width = uint64_t(1) << r[2];
    const FoldSlice packed(rect_width, a.bound);
    const uint64_t delta = packed.high_delta();
    for (uint64_t pair = tile * width + lane; pair < pairs; pair += a.tiles * width) {
      const auto at = packed.low(pair), hi = at + delta;
      const PrimeWord weights[2] = {source[at], source[hi]};
      const PrimeWord values[2] = {source[rect_width + at], source[rect_width + hi]};
      PrimeWord out[2];
      pair_products(a, weights, values, out);
      for (unsigned j = 0; j < 2; ++j) sums[j] = prime_add(sums[j], out[j], a.constants);
    }
  } else if (current == QueryPhase::Dense) {
    const auto* c = view.records;
    const auto* source = fields(a.p[7]) + view.state;
    const uint64_t record_bound = a.bound - r[2], live = prefix(c[2], record_bound);
    const auto* rho = fields(a.p[5]) + record_bound;
    const PrimeWord rho0 = rho[0];
    const uint64_t eq_bits = r[3] - a.bound - 1;
    const FoldSlice dense(c[2], record_bound);
    const uint64_t delta = dense.high_delta();
    const uint64_t stride = a.tiles * width;
    const uint64_t stride_tz = ctz64(stride);
#ifdef __CUDA_ARCH__
    if (width >= 32 && (width & (width - 1)) == 0) {
      const uint64_t wlane = lane & 31;
      const uint64_t warp_base = tile * width + (lane & ~uint64_t(31));
      if (warp_base < pairs) {
        const uint64_t warp_bits = eq_bits < 5 ? eq_bits : 5;
        const uint64_t fixed_bits = eq_bits < stride_tz ? eq_bits : stride_tz;
        const uint64_t mid_bits = fixed_bits - warp_bits;
        const uint64_t rem_bits = eq_bits - fixed_bits;
        PrimeWord low_w = eq_index(a, rho + 1, warp_bits, wlane);
        PrimeWord mid_w{};
        if (wlane == 0) {
          mid_w = mid_bits
              ? prime_mul(source[0],
                          eq_index(a, rho + 1 + warp_bits, mid_bits, warp_base >> warp_bits),
                          a.constants)
              : source[0];
        }
        mid_w.lo = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(mid_w.lo), 0);
        mid_w.hi = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(mid_w.hi), 0);
        if (!rem_bits) low_w = prime_mul(low_w, mid_w, a.constants);
        for (uint64_t base = warp_base; base < pairs; base += stride) {
          PrimeWord high_w{};
          if (rem_bits) {
            if (wlane == 0) {
              high_w = prime_mul(mid_w,
                                 eq_index(a, rho + 1 + fixed_bits, rem_bits, base >> fixed_bits),
                                 a.constants);
            }
            high_w.lo = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(high_w.lo), 0);
            high_w.hi = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(high_w.hi), 0);
          }
          const uint64_t pair = base + wlane;
          if (pair < pairs) {
            const PrimeWord high = rem_bits ? prime_mul(low_w, high_w, a.constants) : low_w;
            PrimeWord weights[2], values[2], out[2];
            weights[1] = prime_mul(high, rho0, a.constants);
            weights[0] = prime_sub(high, weights[1], a.constants);
            const auto at = 2 + dense.low(pair);
            values[0] = source[at];
            values[1] = 2 * pair + 1 < live ? source[at + delta] : source[1];
            pair_products(a, weights, values, out);
            for (unsigned j = 0; j < 2; ++j) sums[j] = prime_add(sums[j], out[j], a.constants);
          }
        }
      }
    } else
#endif
    {
      const uint64_t first_pair = tile * width + lane;
      if (first_pair < pairs) {
        const uint64_t fixed_bits = eq_bits < stride_tz ? eq_bits : stride_tz;
        const uint64_t rem_bits = eq_bits - fixed_bits;
        const PrimeWord low_w =
            prime_mul(source[0], eq_index(a, rho + 1, fixed_bits, first_pair), a.constants);
        for (uint64_t pair = first_pair; pair < pairs; pair += stride) {
          const PrimeWord high = rem_bits
              ? prime_mul(low_w, eq_index(a, rho + 1 + fixed_bits, rem_bits, pair >> fixed_bits),
                          a.constants)
              : low_w;
          PrimeWord weights[2], values[2], out[2];
          weights[1] = prime_mul(high, rho0, a.constants);
          weights[0] = prime_sub(high, weights[1], a.constants);
          const auto at = 2 + dense.low(pair);
          values[0] = source[at];
          values[1] = 2 * pair + 1 < live ? source[at + delta] : source[1];
          pair_products(a, weights, values, out);
          for (unsigned j = 0; j < 2; ++j) sums[j] = prime_add(sums[j], out[j], a.constants);
        }
      }
    }
    if (tile == 0 && lane == 0) sums[0] = prime_add(sums[0], tail_correction(a, view), a.constants);
  }
}
BJC_QUERY_INLINE void round_packet(const BitzQueryArgs& a, uint64_t packet, uint64_t lane,
                                   uint64_t width, PrimeWord (&sums)[2]) {
  if (packet < a.rectangles * a.tiles) {
    const uint64_t k = packet / a.tiles, tile = packet % a.tiles;
    round_packet_piece(a, piece(a, k), tile, lane, width, sums);
  } else {
    for (uint64_t k = lane; k < a.rectangles; k += width) {
      PrimeWord values[2];
      point_round(a, k, values);
      for (unsigned j = 0; j < 2; ++j) sums[j] = prime_add(sums[j], values[j], a.constants);
    }
  }
}

#ifdef __CUDACC__
constexpr unsigned WEIGHT_TILES_PER_QUERY_TILE = 8;
__device__ inline void column_weights(const BitzQueryArgs& a) {
  constexpr unsigned WARP_LOG = 5;
  constexpr unsigned WARP = 1u << WARP_LOG;
  const unsigned lane = threadIdx.x % WARP;
  const uint64_t tiles = a.tiles * WEIGHT_TILES_PER_QUERY_TILE;
  const uint64_t stride = tiles * blockDim.x;
  const uint64_t stride_tz = ctz64(stride);
  for (uint64_t block = blockIdx.x; block < a.classes * tiles; block += gridDim.x) {
    const uint64_t k = block / tiles, tile = block % tiles;
    const auto* c = cls(a, k);
    const uint64_t first = tile * blockDim.x + (threadIdx.x / WARP) * WARP;
    if (first >= c[2]) continue;
    auto* cache = writable(a.p[6]) + cache_offset(a, k);
    const auto* point = fields(a.p[5]);
    const auto bits = log_capacity(c);
    PrimeWord scale{};
    if (!lane) scale = weight_scale(a, k, c);
    if (tile == 0 && threadIdx.x == 0) {
      cache[c[2]] = scale;
      cache[c[2] + 1] = prime_mul(scale, dummy_mass(a, point, bits, c[2]), a.constants);
    }
    const uint64_t warp_bits = bits < WARP_LOG ? bits : WARP_LOG;
    const uint64_t fixed_bits = bits < stride_tz ? bits : stride_tz;
    const uint64_t mid_bits = fixed_bits - warp_bits;
    const uint64_t rem_bits = bits - fixed_bits;
    PrimeWord low = eq_index(a, point, warp_bits, lane);
    PrimeWord mid{};
    if (!lane) {
      mid = mid_bits
          ? prime_mul(scale, eq_index(a, point + warp_bits, mid_bits, first >> warp_bits),
                      a.constants)
          : scale;
    }
    mid.lo = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(mid.lo), 0);
    mid.hi = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(mid.hi), 0);
    if (!rem_bits) low = prime_mul(low, mid, a.constants);
    // Adjacent rows share their warp- and stride-fixed bits; lane 0 only evaluates
    // the remaining high bits per stride visit.
    for (uint64_t row = first; row < c[2]; row += stride) {
      PrimeWord high{};
      if (rem_bits) {
        if (!lane) {
          high = prime_mul(mid, eq_index(a, point + fixed_bits, rem_bits, row >> fixed_bits),
                           a.constants);
        }
        high.lo = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(high.lo), 0);
        high.hi = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(high.hi), 0);
      }
      if (row + lane < c[2])
        cache[row + lane] = rem_bits ? prime_mul(low, high, a.constants) : low;
    }
  }
}

__device__ __forceinline__ void warp_merge_bit_sum(PrimeBitSum& sum) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    PrimeBitSum other;
    other.lo = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(sum.lo), offset);
    other.hi = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(sum.hi), offset);
    other.top = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(sum.top), offset);
    sum.merge(other);
  }
}

template<unsigned QUERY_THREADS>
__device__ inline void column_sums(const BitzQueryArgs& a) {
  static_assert(QUERY_THREADS >= 32 && (QUERY_THREADS & 31) == 0);
  constexpr unsigned WARPS = QUERY_THREADS / 32;
  uint64_t bytes = 0;
  for (uint64_t k = 0; k < a.rectangles; ++k)
    bytes += ((uint64_t(1) << rectangle(a, k)[2]) + 7) / 8;
  __shared__ PrimeBitSum warp_sums[8][WARPS];
  for (uint64_t task_index = blockIdx.x; task_index < bytes * a.tiles; task_index += gridDim.x) {
    uint64_t byte = task_index / a.tiles;
    const uint64_t tile = task_index % a.tiles;
    uint64_t k = 0, column = 0;
    for (; k < a.rectangles; ++k) {
      const uint64_t width = uint64_t(1) << rectangle(a, k)[2];
      const uint64_t count = (width + 7) / 8;
      if (byte < count) break;
      byte -= count;
      column += width;
    }
    const auto* r = rectangle(a, k);
    const auto* c = cls(a, r[0]);
    const uint64_t width = uint64_t(1) << r[2];
    const uint64_t bit_base = r[1] + 8 * byte;
    if (8 * byte >= width || bit_base >= c[4]) {
      if (threadIdx.x < 8 && 8 * byte + threadIdx.x < width)
        bjc_query::scratch(a)[tile * a.columns + column + 8 * byte + threadIdx.x] = {};
      continue;
    }
    uint64_t slice_bits = width - 8 * byte;
    if (slice_bits > 8) slice_bits = 8;
    if (slice_bits > c[4] - bit_base) slice_bits = c[4] - bit_base;
    const bool is_wide = bjc_bigint::wide(c);
    const auto* cache = fields(a.p[6]) + cache_offset(a, r[0]);
    PrimeBitSum sums[8]{};
    for (uint64_t row = tile * blockDim.x + threadIdx.x; row < c[2]; row += a.tiles * blockDim.x) {
      const uint64_t pattern = row_byte_slice(a, c, row, bit_base, unsigned(slice_bits), is_wide);
      const auto weight = cache[row];
      for (unsigned bit = 0; bit < 8; ++bit) sums[bit].add_masked(weight, (pattern >> bit) & 1);
    }
    if (tile == 0 && threadIdx.x == 0) {
      const uint64_t pattern = row_byte_slice(a, c, c[2], bit_base, unsigned(slice_bits), is_wide);
      for (unsigned bit = 0; bit < 8; ++bit) sums[bit].add_masked(cache[c[2] + 1], (pattern >> bit) & 1);
    }
    for (unsigned bit = 0; bit < 8; ++bit) warp_merge_bit_sum(sums[bit]);
    if ((threadIdx.x & 31) == 0) {
      const unsigned warp = threadIdx.x / 32;
      for (unsigned bit = 0; bit < 8; ++bit) warp_sums[bit][warp] = sums[bit];
    }
    __syncthreads();
    if (threadIdx.x < 8 && 8 * byte + threadIdx.x < width) {
      PrimeBitSum total = warp_sums[threadIdx.x][0];
      for (unsigned warp = 1; warp < WARPS; ++warp) total.merge(warp_sums[threadIdx.x][warp]);
      bjc_query::scratch(a)[tile * a.columns + column + 8 * byte + threadIdx.x] =
          total.reduce(a.constants);
    }
    __syncthreads();
  }
}
#endif
}

#undef BJC_QUERY_INLINE
