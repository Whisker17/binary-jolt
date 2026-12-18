#pragma once
#include "round/recipe_fields.cuh"

#ifdef __CUDACC__
#define BJC_AUX_INLINE __host__ __device__ __forceinline__
#else
#define BJC_AUX_INLINE inline
#endif

namespace bjc_aux {
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;
using U = uint64_t;
constexpr U ByteBits = 8;
constexpr U SymbolBytes = sizeof(F128);
constexpr U SymbolBits = SymbolBytes * ByteBits;
constexpr unsigned Threads = 256;

enum Op : U { Project, Assemble, BindRound, Expand, Round, Reduce, Partials, CompactWeights };
struct Projection {
  U first_symbol, rows, columns, row_base, eq_base, low;
};
struct Args {
  U p[7];
  Projection projection;
  U count, terms, tiles, depth, row_weight_base, bound_weights;
  F128 challenge;
  Op operation;
  U challenge_device;
};
struct Pair {
  F128 weight, value;
};
static_assert(sizeof(Args) == 184, "auxiliary reduction launch ABI");

inline bool valid_challenge_source(const Args& a) {
  return a.challenge_device == 0 ||
      ((a.operation == BindRound || a.operation == CompactWeights || a.operation == Assemble) &&
       a.challenge_device % alignof(F128) == 0 && a.challenge_device <= ~U(0) - sizeof(F128));
}

BJC_AUX_INLINE F128 bind_challenge(const Args& a) {
  return a.challenge_device == 0 ? a.challenge : *reinterpret_cast<const F128*>(a.challenge_device);
}

BJC_AUX_INLINE F128* fields(U addr) { return reinterpret_cast<F128*>(addr); }
BJC_AUX_INLINE Pair* entries(U addr) { return reinterpret_cast<Pair*>(addr); }

BJC_AUX_INLINE bool is_power_of_two(U n) { return n && !(n & (n - 1)); }

BJC_AUX_INLINE unsigned log2_exact(U power) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll(static_cast<long long>(power)) - 1);
#else
  return unsigned(__builtin_ctzll(power));
#endif
}

BJC_AUX_INLINE U byte_at(const U* words, U pos) {
  return (words[pos >> 3] >> ((pos & 7) << 3)) & 255;
}

BJC_AUX_INLINE F128 column_weight_fast(const F128* factors, Projection t, unsigned low_log,
                                       U low_mask, U column) {
  factors += t.eq_base;
  if (t.columns == 1) return F128{1, 0};
  return f128_mul(factors[column & low_mask], factors[t.low + (column >> low_log)]);
}

BJC_AUX_INLINE F128 column_weight(const F128* factors, Projection t, U column) {
  const unsigned low_log = log2_exact(t.low);
  return column_weight_fast(factors, t, low_log, t.low - 1, column);
}

// Each task accumulates all eight bit marginals of one byte. Threads strip-mine
// the column weights and share the packed byte across those marginals.
BJC_AUX_INLINE void project_byte(const Args& a, U task, U lane, U step,
                                F128 (&sums)[ByteBits]) {
  const auto t = a.projection;
  const U width = t.rows >> 3;
  const U byte = is_power_of_two(a.tiles) ? (task >> log2_exact(a.tiles)) : (task / a.tiles);
  const U tile = is_power_of_two(a.tiles) ? (task & (a.tiles - 1)) : (task % a.tiles);
  const U first = t.first_symbol * SymbolBytes;
  const unsigned low_log = log2_exact(t.low);
  const U low_mask = t.low - 1;
  const auto* raw = reinterpret_cast<const U*>(a.p[0]);
  const auto* factors = fields(a.p[2]);
  for (U column = tile * step + lane; column < t.columns; column += a.tiles * step) {
    U packed = byte_at(raw, first + column * width + byte);
    if (packed == 0) continue;
    const auto weight = column_weight_fast(factors, t, low_log, low_mask, column);
    for (U bit = 0; bit < ByteBits; ++bit) {
      if ((packed >> bit) & 1) sums[bit] = f128_add(sums[bit], weight);
    }
  }
}

BJC_AUX_INLINE F128 projected(const Args& a, U pos) {
  const auto* scratch = fields(a.p[5]);
  const U first = (pos / ByteBits) * a.tiles * ByteBits + pos % ByteBits;
  F128 total{};
  for (U tile = 0; tile < a.tiles; ++tile)
    total = f128_add(total, scratch[first + tile * ByteBits]);
  return total;
}

BJC_AUX_INLINE void assemble(const Args& a, U pos) {
  const U row = a.projection.row_base + pos;
  auto weight = fields(a.p[2])[a.row_weight_base + row];
  const auto gamma = bind_challenge(a);
  if (gamma.lo != 1 || gamma.hi) weight = f128_mul(weight, gamma);
  entries(a.p[4])[row] = {weight, projected(a, pos)};
}

BJC_AUX_INLINE F128 bind_value(F128 low, F128 high, F128 r) {
  F128 result;
  bjc_recipe::affine(bjc_recipe::BinaryOps{}, &low, &high, &r, &result);
  return result;
}

// After a warp compacts its first 128 parents into the low half, later
// generations alternate between disjoint halves of the same tiles.
constexpr U TileRows = 128;
constexpr U WarpLanes = TileRows / 4;
struct RowTile {
  U mask, offset, depth;

  BJC_AUX_INLINE RowTile(U depth, U rows)
      : mask((TileRows - 1) >> depth),
        offset(depth != 0 && !(depth & 1) ? (rows < TileRows ? rows : TileRows) / 2 : 0),
        depth(depth) {}

  BJC_AUX_INLINE U row(U i) const { return ((i & ~mask) << depth) + (i & mask) + offset; }
  BJC_AUX_INLINE U step() const { return mask == 0 ? U(1) << depth : 1; }
};

struct FoldLayout {
  RowTile source, target;
  U high;

  BJC_AUX_INLINE FoldLayout(const Args& a)
      : source(a.depth, (4 * a.count) << a.depth),
        target(a.depth + 1, (4 * a.count) << a.depth),
        high(source.row(2) - source.offset) {}
};

struct PairFold {
  Pair low, high;
};

BJC_AUX_INLINE Pair bind_entry(const Pair& low, const Pair& high, F128 r) {
  return {bind_value(low.weight, high.weight, r), bind_value(low.value, high.value, r)};
}

BJC_AUX_INLINE PairFold fold_pairs(const Args& a, const FoldLayout& layout, U index) {
  const auto* source = entries(a.p[4]) + layout.source.row(4 * index);
  const U step = layout.source.step();
  const auto challenge = bind_challenge(a);
  return {bind_entry(source[0], source[step], challenge),
          bind_entry(source[layout.high], source[layout.high + step], challenge)};
}

BJC_AUX_INLINE void store_fold(const Args& a, const RowTile& tile, U index,
                               const PairFold& fold) {
  auto* destination = entries(a.p[4]) + tile.row(2 * index);
  destination[0] = fold.low;
  destination[tile.step()] = fold.high;
}

BJC_AUX_INLINE void compact_weight(const Args& a, U index) {
  const RowTile tile(a.depth, (2 * a.count) << a.depth);
  const auto* source = entries(a.p[4]) + tile.row(2 * index);
  // Expansion still reads the column factors, so compact only the row interval.
  fields(a.p[2])[a.row_weight_base + index] =
      bind_value(source[0].weight, source[tile.step()].weight, bind_challenge(a));
}

BJC_AUX_INLINE void expand(const Args& a, U symbol) {
  const auto* terms = reinterpret_cast<const Projection*>(a.p[1]);
  const auto* factors = fields(a.p[2]);
  const auto* bound = factors + a.row_weight_base;
  bjc::F128Accumulator weight;
  for (U index = 0; index < a.terms; ++index) {
    const auto t = terms[index];
    const U width = t.rows >> 7;
    const unsigned width_log = log2_exact(width);
    const U local = symbol - t.first_symbol;
    if (local < (t.columns << width_log)) {
      const auto row = bound[(t.row_base >> 7) + (local & (width - 1))];
      weight.add(row, column_weight(factors, t, local >> width_log));
    }
  }
  const auto* raw = reinterpret_cast<const U*>(a.p[0]);
  const auto* subsets = fields(a.p[3]);
  const U w0 = raw[2 * symbol], w1 = raw[2 * symbol + 1];
  F128 value{};
  for (U byte = 0; byte < 8; ++byte) {
    value = f128_add(value, subsets[256 * byte + ((w0 >> (8 * byte)) & 255)]);
    value = f128_add(value, subsets[256 * (8 + byte) + ((w1 >> (8 * byte)) & 255)]);
  }
  entries(a.p[4])[symbol] = {weight.reduce(), value};
}

template <unsigned Width>
BJC_AUX_INLINE void evaluate(Pair low, Pair high, F128 (&sums)[Width]) {
  const F128 weights[] = {low.weight, high.weight};
  const F128 values[] = {low.value, high.value};
  F128 coefficients[2];
  bjc_recipe::bit_product(bjc_recipe::BinaryOps{}, weights, values, coefficients);
  for (U i = 0; i < 2; ++i) sums[i] = f128_add(sums[i], coefficients[i]);
  if constexpr (Width == 3) {
    bjc::F128Accumulator linear;
    linear.add(low.weight, f128_add(low.value, high.value));
    linear.add(low.value, f128_add(low.weight, high.weight));
    sums[2] = f128_add(sums[2], linear.reduce());
  }
}

template <unsigned Width>
BJC_AUX_INLINE void sum_tiles(const Args& a, U lane, U step, F128 (&sums)[Width]) {
  for (U tile = lane; tile < a.tiles; tile += step)
    for (U i = 0; i < Width; ++i)
      sums[i] = f128_add(sums[i], fields(a.p[5])[Width * tile + i]);
}

struct LiftArgs {
  U output;
  F128 point[7];
};
struct WeightArgs {
  U equality, rows, factors, width, prefix, low_log, high_log;
  F128 point[64];
};
static_assert(sizeof(LiftArgs) == 120 && sizeof(WeightArgs) == 1080, "auxiliary weight ABI");

BJC_AUX_INLINE F128 equality(const F128* point, U count, U index) {
  if (!count) return F128{1, 0};
  // ptxas 13.4 on sm_120 can truncate clmad with a constant unit (NVIDIA 7129386).
  F128 weight = point[0];
  weight.lo ^= 1 ^ (index & 1);
  for (U coordinate = 1; coordinate < count; ++coordinate) {
    const auto r = point[coordinate];
    const auto factor = (index >> coordinate) & 1 ? r : f128_add(F128{1, 0}, r);
    weight = f128_mul(weight, factor);
  }
  return weight;
}

BJC_AUX_INLINE void produce_weights(const WeightArgs& a, U start, U step, const F128* draws = nullptr) {
  const U low = U(1) << a.low_log;
  const U high = U(1) << a.high_log;
  const auto* point = (draws ? draws : a.point) + a.prefix;
  for (U i = start; i < low + high; i += step)
    fields(a.equality)[i] = i < low ? equality(point, a.low_log, i)
                                  : equality(point + a.low_log, a.high_log, i - low);
  if (a.width) {
    const unsigned width_log = log2_exact(a.width);
    const U width_mask = a.width - 1;
    for (U i = start; i < (a.width << a.prefix); i += step) {
      const auto factor = fields(a.factors)[i & width_mask];
      fields(a.rows)[i] = f128_mul(factor, equality(a.point, a.prefix, i >> width_log));
    }
  }
}
}
#undef BJC_AUX_INLINE
