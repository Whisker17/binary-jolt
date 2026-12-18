#pragma once
#include "f128.cuh"
#include "round/recipe_fields.cuh"
#include "bitz/partials.cuh"
#ifdef BJC_TREE_HOST
#define BJC_TREE_INLINE inline
#define BJC_TREE_HD inline
#else
#define BJC_TREE_INLINE __device__ __forceinline__
#define BJC_TREE_HD __host__ __device__ __forceinline__
#endif

struct BitzTreeArgs {
  uint64_t p[8], n[8], challenge[2];
  uint64_t bit_offset, rectangles, compact;
  uint32_t operation, arity;
};
static_assert(sizeof(BitzTreeArgs) == 176, "BitzTreeArgs layout");

// One layer's part of a transcript round (src/bitz/tree/launch.rs `TreeStep`).
// `a` describes the round after the bind: p[0] the current table, p[2] the
// equality tables, p[3] the bind output; n = pairs, rows, columns, level,
// bound, bucket tiles, inner, blocks; challenge[0] is one at a zero coordinate.
enum : uint32_t { BIND_NONE, BIND_DENSE, BIND_PATTERN, BIND_MATERIALIZE };
enum : uint32_t { ROUND_CHILDREN, ROUND_DENSE, ROUND_PACKED, ROUND_BUCKETS };
struct BitzTreeStep {
  BitzTreeArgs a;
  uint64_t rho[2], equality, written, dense_shift;
  uint32_t bind, round, first_block, slot;
  uint64_t rho_slot, coordinate_slot;
};
static_assert(sizeof(BitzTreeStep) == 248, "BitzTreeStep layout");
constexpr unsigned BITZ_TREE_STEPS = 16;
// `binds` launches only write the steps' pattern binds (src/bitz/tree/steps.rs `split_binds`).
struct BitzTreeSteps {
  uint64_t replies, cleared;
  uint32_t capacity, count, blocks, binds;
  BitzTreeStep step[BITZ_TREE_STEPS];
};
static_assert(sizeof(BitzTreeSteps) == 32 + BITZ_TREE_STEPS * 248, "BitzTreeSteps layout");
static_assert(sizeof(BitzTreeSteps) <= 4096, "BitzTreeSteps kernel parameter budget");

namespace bjc_tree {
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;
inline bool step_slots_valid(const BitzTreeStep& s) {
  const auto valid_slot = [](uint64_t address) {
    return address % alignof(F128) == 0 && address <= ~uint64_t(0) - sizeof(F128);
  };
  return (!s.rho_slot || (s.bind != BIND_NONE && valid_slot(s.rho_slot))) &&
         (!s.coordinate_slot || (s.round != ROUND_CHILDREN && valid_slot(s.coordinate_slot)));
}
BJC_TREE_INLINE const F128* fields(uint64_t p) { return reinterpret_cast<const F128*>(p); }
BJC_TREE_INLINE F128 bind_challenge(const BitzTreeStep& s) {
  return s.rho_slot ? *fields(s.rho_slot) : F128{s.rho[0], s.rho[1]};
}
BJC_TREE_INLINE bool round_at_one(const BitzTreeStep& s) {
  if (!s.coordinate_slot) return s.a.challenge[0] != 0;
  const F128 coordinate = *fields(s.coordinate_slot);
  return (coordinate.lo | coordinate.hi) == 0;
}
// Every extent a step divides by is a power of two; 64-bit division is slow on the device.
BJC_TREE_INLINE unsigned log2_exact(uint64_t power) {
#ifdef BJC_TREE_HOST
  return unsigned(__builtin_ctzll(power));
#else
  return unsigned(__ffsll(static_cast<long long>(power)) - 1);
#endif
}
BJC_TREE_INLINE F128* output(const BitzTreeArgs& a) { return reinterpret_cast<F128*>(a.p[4]); }
BJC_TREE_INLINE F128 fold(F128 lo, F128 hi, F128 rho) {
  return f128_add(lo, f128_mul(rho, f128_add(lo, hi)));
}
// `A` is the step's arity. A compile-time arity keeps the per-child arrays in registers.
template <unsigned A>
BJC_TREE_INLINE void evals(bool at_one, const F128* lo, const F128* hi, F128 (&e)[4]) {
  F128 slopes[A];
  for (unsigned h = 0; h < A; ++h) slopes[h] = f128_add(lo[h], hi[h]);
  const bjc_recipe::BinaryOps ops;
  if constexpr (A == 1) {
    e[0] = slopes[0];
  } else if constexpr (A == 2) {
    // The recipe writes all four nodes. The binary layer consumes the first two.
    if (at_one) bjc_recipe::product_pair_one(ops, lo, slopes, e);
    else bjc_recipe::product_pair_zero(ops, lo, slopes, e);
  } else {
    if (at_one) bjc_recipe::product_four_one(ops, lo, slopes, e);
    else bjc_recipe::product_four_zero(ops, lo, slopes, e);
  }
}
BJC_TREE_INLINE BitzBitViewArgs bit_view(const BitzTreeArgs& a) {
  return {{a.p[1], a.p[5], a.p[6], a.p[7]}, a.rectangles, a.bit_offset, a.compact};
}
// A step stages at most this many flattened rectangles; a view with more reads its tables.
constexpr unsigned STAGED_RUNS = 128;
BJC_TREE_HD bool staged(const BitzTreeArgs& a) {
  return a.compact == 1 && a.rectangles <= STAGED_RUNS;
}
BJC_TREE_HD uint64_t staged_runs_bytes(const BitzTreeArgs& a) {
  return staged(a) ? a.rectangles * bjc::BITZ_RUN_WORDS * sizeof(uint64_t) : 0;
}
constexpr unsigned STRIPE_COLUMNS = 16;
constexpr unsigned STRIPE_ROWS = 4;

// A word contains one leaf group's four rows across 16 consecutive columns.
// At each stripe, adjacent words serve adjacent groups.
BJC_TREE_INLINE uint64_t stripe_index(uint64_t rows, uint64_t stripe, uint64_t group) {
  return stripe * (rows / STRIPE_ROWS) + group;
}
BJC_TREE_INLINE uint64_t stripe_suffix(const BitzTreeArgs& a, uint64_t group, uint64_t first) {
  return reinterpret_cast<const uint64_t*>(a.p[1])[stripe_index(a.n[1], first / STRIPE_COLUMNS, group)]
         >> ((first % STRIPE_COLUMNS) * STRIPE_ROWS);
}
// Compress one child's bits from the four-row interleaved stripe.
BJC_TREE_INLINE unsigned stripe_child(uint64_t bits, unsigned child) {
  bits = (bits >> child) & 0x1111111111111111ull;
  bits = (bits | (bits >> 3)) & 0x0303030303030303ull;
  bits = (bits | (bits >> 6)) & 0x000f000f000f000full;
  bits = (bits | (bits >> 12)) & 0x000000ff000000ffull;
  return unsigned((bits | (bits >> 24)) & 0xffff);
}
BJC_TREE_INLINE uint64_t pattern(const BitzTreeArgs& a, uint64_t block, uint64_t first, uint64_t count,
                                 bjc::BitzBitReader& reader) {
  const BitzBitViewArgs view = bit_view(a);
  const unsigned width = 1u << a.n[3];
  const uint64_t mask = (uint64_t(1) << width) - 1;
  uint64_t result = 0;
  for (unsigned j = 0; j < count; ++j) {
    const uint64_t bit = (first + j) * a.n[1] + block * width;
    result |= (bjc::bitz_bits(view, bit, width, reader) & mask) << (j * width);
  }
  return result;
}
// `pattern` for each child of `group`. Child `h` covers rows [(A*group+h)*width, +width) of every
// column, so one read of A*width adjacent view bits per column serves all A children. A pattern
// indexes a table of at most 2^(2^TABLE_LOG) entries, so width <= 8 and a read is at most 32 bits.
template <unsigned A>
BJC_TREE_INLINE void group_patterns(const BitzTreeArgs& a, uint64_t group, uint64_t first, uint64_t count,
                                    bjc::BitzBitReader& reader, uint64_t (&patterns)[A]) {
  for (unsigned h = 0; h < A; ++h) patterns[h] = 0;
  const BitzBitViewArgs view = bit_view(a);
  const unsigned width = 1u << a.n[3];
  const uint64_t mask = (uint64_t(1) << width) - 1;
  for (unsigned j = 0; j < count; ++j) {
    const uint64_t bits = bjc::bitz_bits(view, (first + j) * a.n[1] + A * group * width, A * width, reader);
    for (unsigned h = 0; h < A; ++h) patterns[h] |= ((bits >> (h * width)) & mask) << (j * width);
  }
}
template <unsigned A>
BJC_TREE_INLINE void paired_patterns(const BitzTreeArgs& a, uint64_t group, uint64_t first,
                                    uint64_t width, bjc::BitzBitReader& reader,
                                    uint64_t (&low)[A], uint64_t (&high)[A]) {
  if constexpr (A == STRIPE_ROWS) {
    if (a.compact == 2) {
      const uint64_t bits = stripe_suffix(a, group, first);
      const uint64_t relevant = width >= 8 ? bits : (bits & ((uint64_t(1) << (8 * width)) - 1));
      if (!relevant) {
        for (unsigned h = 0; h < A; ++h) low[h] = high[h] = 0;
        return;
      }
      const unsigned mask = (1u << width) - 1;
      for (unsigned h = 0; h < A; ++h) {
        const unsigned child = stripe_child(relevant, h);
        low[h] = child & mask;
        high[h] = (child >> width) & mask;
      }
      return;
    }
  }
  group_patterns<A>(a, group, first, width, reader, low);
  group_patterns<A>(a, group, first + width, width, reader, high);
}
template <unsigned A>
BJC_TREE_INLINE unsigned leaf_bucket(const BitzTreeArgs& a, uint64_t group, uint64_t column,
                                     bjc::BitzBitReader& reader) {
  uint64_t low[A], high[A];
  paired_patterns<A>(a, group, 2 * column, 1, reader, low, high);
  unsigned bucket = 0;
  for (unsigned h = 0; h < A; ++h) bucket |= unsigned(low[h] | (high[h] << 1)) << (2 * h);
  return bucket;
}
template <unsigned A>
BJC_TREE_INLINE void bucket_evals(const BitzTreeArgs& a, bool at_one, unsigned bucket,
                                  uint64_t group, F128 (&e)[4]) {
  F128 lo[A], hi[A];
  for (unsigned h = 0; h < A; ++h) {
    const F128* table = fields(a.p[0]) + 2*(A*group+h);
    lo[h] = table[(bucket >> (2*h)) & 1];
    hi[h] = table[(bucket >> (2*h+1)) & 1];
  }
  evals<A>(at_one, lo, hi, e);
}
BJC_TREE_INLINE unsigned entries_log(const BitzTreeArgs& a, uint64_t bound) {
  return unsigned((uint64_t(1) << a.n[3]) << bound);
}
// The first bind compresses 128 adjacent rows into a tile's low half.
// When a tile reaches four rows, one warp compacts 32 tiles into a 64-row
// prefix. Later binds alternate tile halves, which are disjoint from their inputs.
constexpr uint64_t DENSE_TILE_ROWS = 128;
struct DenseTile {
  uint64_t mask, offset;
  unsigned shift;

  BJC_TREE_INLINE DenseTile(unsigned shift, uint64_t rows) : shift(shift) {
    const unsigned local = shift <= 5 ? shift : 1 + (shift - 6) % 5;
    mask = (DENSE_TILE_ROWS - 1) >> local;
    offset = shift != 0 && !(shift & 1) ?
        (rows < DENSE_TILE_ROWS ? rows : DENSE_TILE_ROWS) / 2 : 0;
  }

  BJC_TREE_INLINE uint64_t row(uint64_t i) const {
    return ((i & ~mask) << shift) + (i & mask) + offset;
  }
};
BJC_TREE_INLINE F128 dense_bound_value(const BitzTreeStep& s, F128 rho, uint64_t i) {
  const F128* in = fields(s.a.p[0]);
  if (s.bind == BIND_NONE) return in[i];
  const unsigned shift = unsigned(s.dense_shift);
  const uint64_t arity = s.a.arity;
  const DenseTile tile(shift, uint64_t(2) << shift);
  return fold(in[tile.offset * arity + i], in[(tile.offset + 1) * arity + i],
              rho);
}
// Entry `i` of the table after the step's bind, computed from the table before it.
BJC_TREE_INLINE F128 bound_value(const BitzTreeStep& s, F128 rho, uint64_t i, bjc::BitzBitReader& reader) {
  if (s.bind <= BIND_DENSE) return dense_bound_value(s, rho, i);
  const BitzTreeArgs& a = s.a;
  const F128* in = fields(a.p[0]);
  const uint64_t bound = a.n[4] - 1;
  const unsigned entries = entries_log(a, bound);
  if (s.bind == BIND_PATTERN) {
    const uint64_t block = i >> (2 * entries), mask = (uint64_t(1) << entries) - 1;
    return fold(in[(block << entries) + (i & mask)], in[(block << entries) + ((i >> entries) & mask)],
                rho);
  }
  // The last packed bind reads each child's two column patterns.
  const unsigned arity_log = log2_exact(a.arity);
  const uint64_t h = i & (a.arity - 1), pair = i >> arity_log;
  const unsigned columns = log2_exact(a.n[2]) - unsigned(bound) - 1;
  const uint64_t width = uint64_t(1) << bound;
  const uint64_t block = ((pair >> columns) << arity_log) + h;
  const uint64_t first = (pair & ((uint64_t(1) << columns) - 1)) * 2 * width;
  return fold(in[(block << entries) + pattern(a, block, first, width, reader)],
              in[(block << entries) + pattern(a, block, first + width, width, reader)], rho);
}
// The bound value at `A*pair + h` for every child `h` of a materializing bind.
template <unsigned A>
BJC_TREE_INLINE bool materialized(const BitzTreeStep& s, F128 rho, uint64_t pair, bjc::BitzBitReader& reader,
                                  F128* values) {
  const BitzTreeArgs& a = s.a;
  const F128* in = fields(a.p[0]);
  const uint64_t bound = a.n[4] - 1;
  const unsigned entries = entries_log(a, bound);
  const unsigned columns = log2_exact(a.n[2]) - unsigned(bound) - 1;
  const uint64_t width = uint64_t(1) << bound;
  const uint64_t group = pair >> columns;
  const uint64_t first = (pair & ((uint64_t(1) << columns) - 1)) * 2 * width;
  uint64_t low[A], high[A];
  paired_patterns<A>(a, group, first, width, reader, low, high);
  uint64_t any = 0;
  for (unsigned h = 0; h < A; ++h) any |= low[h] | high[h];
  if (!any) {
    for (unsigned h = 0; h < A; ++h) values[h] = {1, 0};
    return false;
  }
  for (unsigned h = 0; h < A; ++h) {
    if (low[h] == high[h]) {
      values[h] = low[h] ? in[((A * group + h) << entries) + low[h]] : F128{1, 0};
      continue;
    }
    const F128* table = in + ((A * group + h) << entries);
    values[h] = fold(low[h] ? table[low[h]] : F128{1, 0},
                     high[h] ? table[high[h]] : F128{1, 0}, rho);
  }
  return true;
}
// TreeStep::extents requires aligned dense banks for arity 2 and 4. Each
// row starts at an even field, and a 32-byte instruction fills a whole sector.
// `load_row` stays barrier-ordered for banks that alias writes in the same kernel;
// `load_row_ro` omits volatile/memory clobber only when the source bank is read-only.
template <unsigned A>
BJC_TREE_INLINE void load_row(const F128* src, F128* values) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if constexpr (A > 1) {
    for (unsigned h = 0; h < A; h += 2)
      asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];" :
                   "=l"(values[h].lo), "=l"(values[h].hi), "=l"(values[h + 1].lo),
                   "=l"(values[h + 1].hi) : "l"(src + h) : "memory");
    return;
  }
#endif
  for (unsigned h = 0; h < A; ++h) values[h] = src[h];
}
template <unsigned A>
BJC_TREE_INLINE void load_row_ro(const F128* src, F128* values) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if constexpr (A > 1) {
    for (unsigned h = 0; h < A; h += 2)
      asm("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];" :
          "=l"(values[h].lo), "=l"(values[h].hi), "=l"(values[h + 1].lo),
          "=l"(values[h + 1].hi) : "l"(src + h));
    return;
  }
#endif
  for (unsigned h = 0; h < A; ++h) values[h] = src[h];
}
template <unsigned A>
BJC_TREE_INLINE void store_row(F128* dst, const F128* values) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if constexpr (A > 1) {
    for (unsigned h = 0; h < A; h += 2)
      asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};" ::
                   "l"(dst + h), "l"(values[h].lo), "l"(values[h].hi),
                   "l"(values[h + 1].lo), "l"(values[h + 1].hi) : "memory");
    return;
  }
#endif
  for (unsigned h = 0; h < A; ++h) dst[h] = values[h];
}
template <unsigned A>
BJC_TREE_INLINE F128 column_product(const BitzTreeArgs& a, uint64_t column) {
  F128 values[A];
  load_row_ro<A>(fields(a.p[0]) + column * A, values);
  F128 root = values[0];
  for (unsigned h = 1; h < A; ++h) root = f128_mul(root, values[h]);
  if (a.p[3]) reinterpret_cast<F128*>(a.p[3])[column] = root;
  return root;
}
BJC_TREE_INLINE F128 root_weight(const BitzTreeArgs& a, uint64_t column, bool inner_only) {
  const F128* eq = fields(a.p[2]);
  const uint64_t inner = a.n[1];
  if (!inner) return eq[column];
  const F128 low = eq[column & (inner - 1)];
  return inner_only ? low : f128_mul(low, eq[inner + (column >> log2_exact(inner))]);
}

enum class DenseBindMode : unsigned { Any, None, Disjoint, Overlap };

template <unsigned A, bool DenseOnly = false, DenseBindMode Mode = DenseBindMode::Any>
BJC_TREE_INLINE bool dense_factors(const BitzTreeStep& s, F128 rho, uint64_t pair, F128* lo, F128* hi,
                                   bjc::BitzBitReader& reader) {
  const BitzTreeArgs& a = s.a;
  const uint64_t low = 2 * A * pair, high = low + A;
  const F128* in = fields(a.p[0]);
  if constexpr (Mode == DenseBindMode::None) {
    load_row_ro<A>(in + low, lo);
    load_row_ro<A>(in + high, hi);
    return true;
  }
  if (s.bind == BIND_NONE) {
    load_row_ro<A>(in + low, lo);
    load_row_ro<A>(in + high, hi);
    return true;
  }
  bool nonconstant = true;
  if (!DenseOnly && s.bind == BIND_MATERIALIZE) {
    const bool low_active = materialized<A>(s, rho, 2 * pair, reader, lo);
    const bool high_active = materialized<A>(s, rho, 2 * pair + 1, reader, hi);
    nonconstant = low_active || high_active;
  } else {
    F128 lo_select[A], hi_select[A];
    const unsigned shift = unsigned(s.dense_shift);
    const bool in_place = a.p[3] == 0;
    const uint64_t rows = (4 * a.n[0]) << shift;
    const DenseTile source(shift, rows);
    const uint64_t row = 4 * pair;
    const uint64_t local = row & source.mask;
    const uint64_t tile = (row - local) << shift;
    const F128* src = in + A * (tile + local + source.offset);
    if constexpr (Mode == DenseBindMode::Disjoint) {
      // Disjoint banks (`p[3] != 0` or `shift >= 1` alternating tile halves): all four
      // loads issue back-to-back without volatile/memory clobber.
      load_row_ro<A>(src, lo);
      load_row_ro<A>(src + A, lo_select);
      load_row_ro<A>(src + 2 * A, hi);
      load_row_ro<A>(src + 3 * A, hi_select);
    } else {
      load_row<A>(src, lo);
      load_row<A>(src + A, lo_select);
      load_row<A>(src + 2 * A, hi);
      load_row<A>(src + 3 * A, hi_select);
    }
    for (unsigned h = 0; h < A; ++h) {
      lo[h] = fold(lo[h], lo_select[h], rho);
      hi[h] = fold(hi[h], hi_select[h], rho);
    }
    if (in_place) {
      if constexpr (Mode != DenseBindMode::Disjoint) {
#ifndef BJC_TREE_HOST
        if (!shift && a.n[0] > 1) {
          const unsigned mask = a.n[0] >= 32 ? ~0u : (1u << a.n[0]) - 1;
          __syncwarp(mask);
        }
#endif
      }
      // Except at compaction, both generations use the same tile base.
      const uint64_t half = (shift & 1) ? (rows < DENSE_TILE_ROWS ? rows : DENSE_TILE_ROWS) / 2 : 0;
      const uint64_t target = source.mask == 3
          ? DenseTile(shift + 1, rows).row(2 * pair) : tile + local / 2 + half;
      F128* dst = reinterpret_cast<F128*>(a.p[0]) + A * target;
      store_row<A>(dst, lo);
      store_row<A>(dst + A, hi);
      return true;
    }
  }
  F128* out = reinterpret_cast<F128*>(a.p[3]);
  store_row<A>(out + low, lo);
  store_row<A>(out + high, hi);
  return nonconstant;
}
template <unsigned A, bool SkipZero = false>
BJC_TREE_INLINE bool packed_factors(const BitzTreeStep& s, F128 rho, uint64_t pair, F128* lo, F128* hi,
                                    bjc::BitzBitReader& reader) {
  const BitzTreeArgs& a = s.a;
  const uint64_t width = uint64_t(1) << a.n[4];
  const unsigned half = log2_exact(a.n[2]) - unsigned(a.n[4]) - 1;
  const uint64_t group = pair >> half, column = pair & ((uint64_t(1) << half) - 1);
  const unsigned entries = entries_log(a, a.n[4]);
  uint64_t low[A], high[A];
  paired_patterns<A>(a, group, 2 * width * column, width, reader, low, high);
  if constexpr (SkipZero) {
    uint64_t any = 0;
    for (unsigned h = 0; h < A; ++h) any |= low[h] | high[h];
    if (!any) return false;
  }
  if (s.bind == BIND_NONE) {
    const F128* in = fields(a.p[0]);
    for (unsigned h = 0; h < A; ++h) {
      const F128* table = in + ((A * group + h) << entries);
      lo[h] = low[h] ? table[low[h]] : F128{1, 0};
      hi[h] = high[h] == low[h] ? lo[h] : (high[h] ? table[high[h]] : F128{1, 0});
    }
    return true;
  }
  for (unsigned h = 0; h < A; ++h) {
    const uint64_t block = A * group + h;
    lo[h] = bound_value(s, rho, (block << entries) + low[h], reader);
    hi[h] = bound_value(s, rho, (block << entries) + high[h], reader);
  }
  return true;
}
template <unsigned A>
BJC_TREE_INLINE void step_factors(const BitzTreeStep& s, F128 rho, uint64_t pair, F128* lo, F128* hi,
                                  bjc::BitzBitReader& reader) {
  if (s.round == ROUND_DENSE) dense_factors<A>(s, rho, pair, lo, hi, reader);
  else packed_factors<A>(s, rho, pair, lo, hi, reader);
}
// The pair that loop index `t` visits. Packed rounds and materializing binds keep a pair's column
// in its low bits, and adjacent columns read view bits `2 * width * rows` apart. Visiting the
// groups fastest gives a warp adjacent blocks and so adjacent view bits. A materializing bind
// writes each pair's bound entries next to its column neighbours' entries, so it visits
// 2^`MATERIALIZE_RUN_LOG` adjacent columns of one group before the next group, and a warp's stores
// land in runs of adjacent entries. Round sums are XORs, so the order does not change them.
constexpr unsigned MATERIALIZE_RUN_LOG = 2;
BJC_TREE_INLINE uint64_t visit_order(const BitzTreeStep& s, uint64_t t) {
  const BitzTreeArgs& a = s.a;
  const bool materialize = s.round == ROUND_DENSE && s.bind == BIND_MATERIALIZE;
  if (s.round != ROUND_PACKED && !materialize) return t;
  const int columns = int(log2_exact(a.n[2])) - int(a.n[4]) - 1;
  if (columns <= 0) return t;
  const uint64_t groups = a.n[0] >> columns;
  if (!groups || (groups & (groups - 1)) || groups << columns != a.n[0]) return t;
  const unsigned run = materialize && unsigned(columns) >= MATERIALIZE_RUN_LOG ? MATERIALIZE_RUN_LOG : 0;
  const uint64_t low = t & ((uint64_t(1) << run) - 1), rest = t >> run;
  return ((rest & (groups - 1)) << columns) | ((rest >> log2_exact(groups)) << run) | low;
}
BJC_TREE_INLINE F128 step_weight(const BitzTreeStep& s, uint64_t pair) {
  const uint64_t inner = s.a.n[6];
  const F128* eq = fields(s.a.p[2]) + s.equality;
  return f128_mul(eq[pair & (inner - 1)], eq[inner + (pair >> log2_exact(inner))]);
}
BJC_TREE_INLINE void node_task(const BitzTreeArgs& a, uint64_t i, bjc::BitzBitReader& reader) {
  const F128* in = fields(a.p[0]);
  F128* out = output(a);
  const unsigned arity_log = log2_exact(a.arity);
  const unsigned col_log = log2_exact(a.n[2]);
  const uint64_t h = i & (a.arity - 1), p = i >> arity_log;
  const uint64_t column = p & (a.n[2] - 1), node = ((p >> col_log) << arity_log) + h;
  const unsigned block_log = a.n[3] < 3 ? a.n[3] : 3;
  const unsigned bits = 1u << block_log, entries = 1u << bits;
  const uint64_t blocks = uint64_t(1) << (a.n[3] - block_log);
  const BitzBitViewArgs view = bit_view(a);
  const uint64_t first_block = node * blocks, first_bit = column * a.n[1] + first_block * bits;
  if (bits == 8) {
    bool has_product = false;
    F128 product{1, 0};
    for (uint64_t k = 0; k < blocks; k += 8) {
      const unsigned take = unsigned(blocks - k < 8 ? blocks - k : 8);
      const uint64_t chunk = bjc::bitz_bits(view, first_bit + (k << 3), take << 3, reader);
      if (!chunk) continue;
      for (unsigned b = 0; b < take; ++b) {
        const unsigned subset = unsigned((chunk >> (b << 3)) & 0xffu);
        if (subset) {
          const F128 val = in[((first_block + k + b) << 8) + subset];
          product = has_product ? f128_mul(product, val) : val;
          has_product = true;
        }
      }
    }
    out[i] = product;
    return;
  }
  const uint64_t subset = bjc::bitz_bits(view, first_bit, bits, reader);
  out[i] = subset ? in[first_block * entries + subset] : F128{1, 0};
}
BJC_TREE_INLINE void task(const BitzTreeArgs& a, uint64_t i) {
  const F128* in = fields(a.p[0]); F128* out = output(a);
  if (a.operation == 0) {
    // One row block reuses the doubling recurrence for all subset products.
    const uint64_t entries = uint64_t(1) << a.n[1];
    F128* table = out + i * entries; table[0] = {1,0};
    for (unsigned bit = 0; bit < a.n[1]; ++bit) {
      const unsigned mask = 1u << bit;
      for (unsigned s = 0; s < mask; ++s) table[mask+s] = f128_mul(table[s], in[i*a.n[1]+bit]);
    }
  } else if (a.operation == 3) {
    bjc::BitzBitReader reader{nullptr, ~uint64_t(0)};
    node_task(a, i, reader);
  } else if (a.operation == 8) {
    // Every round's tables in round order: round b's inner table over the
    // low half of coordinates b+1.., then its outer table over the rest.
    uint64_t index = i, bound = 0, inner_log = 0;
    for (;; ++bound) {
      const uint64_t remaining = a.n[1] - bound - 1;
      inner_log = (remaining + 1) / 2;
      const uint64_t size = (uint64_t(1) << inner_log) + (uint64_t(1) << (remaining - inner_log));
      if (index < size) break;
      index -= size;
    }
    const uint64_t inner = uint64_t(1) << inner_log;
    const bool low = index < inner;
    const uint64_t local = low ? index : index - inner;
    const uint64_t first = bound + 1 + (low ? 0 : inner_log);
    const uint64_t count = low ? inner_log : a.n[1] - first;
    F128 value{1,0};
    for (uint64_t bit = 0; bit < count; ++bit) {
      F128 factor = in[first+bit];
      if (!(local & (uint64_t(1) << bit))) factor.lo ^= 1;
      value = f128_mul(value,factor);
    }
    out[i] = value;
  } else if (a.operation == 9) {
    const uint64_t geometry[4] = {i, a.n[1], a.n[2], a.arity};
    uint64_t first;
    bjc_recipe::parent_child(bjc_recipe::ParentIndexOps{}, geometry, &first);
    F128 value = in[first];
    for (unsigned k = 1; k < a.n[2]; ++k)
      value = f128_mul(value, in[first + k]);
    out[i] = value;
  } else if (a.operation == 11) {
    F128 sum{};
    for (uint64_t block = 0; block < a.n[1]; ++block) sum = f128_add(sum,in[block]);
    out[a.n[2]] = sum;
  }
}
}
#undef BJC_TREE_HD
#undef BJC_TREE_INLINE
