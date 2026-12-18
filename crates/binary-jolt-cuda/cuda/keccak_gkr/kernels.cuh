// The Keccak GKR layer kernels' arithmetic, shared by the CUDA build (`device.cu`) and the
// host reference build (`host.cpp`). Launch records mirror `src/keccak_gkr/launch.rs`.
//
// Only one slice per segment is live. Each 512-instance block has eight
// words per bit position. The two occupied prefixes share one padding block.
#pragma once
#include <cstdint>

#include "f128.cuh"

#ifdef __CUDACC__
#define BJK_FN __host__ __device__ __forceinline__
#else
#define BJK_FN inline
#endif

namespace bjk {
using bjc::F128;
using bjc::F128Accumulator;

constexpr uint32_t BITS = 1600;
constexpr uint32_t LANES = 25;
constexpr uint32_t WORDS = 8;
constexpr uint32_t BLOCK = 512;
constexpr uint32_t ROW = 320;
constexpr uint32_t POINTS = 81;
constexpr uint32_t PRODUCT_BITS = 47;
constexpr uint32_t ROUND_SUMS = 3;
constexpr uint32_t EMBED_TABLE = 512;
constexpr uint32_t POWER_TABLE = 6 * 256;
constexpr uint32_t NIBBLE_TABLE = 64 * 16;

struct Groups {
  uint32_t blocks, first, second, stored;
};

struct Extent {
  uint64_t words;
  Groups groups;
  uint32_t depth;
  uint32_t segments;
};

struct WitnessLaunch {
  Extent extent;
  uint64_t counts[2];
  uint64_t point, outputs;
  uint32_t low;
};

struct WalkLaunch {
  Extent extent;
  uint32_t from, to;
};

// Concatenated tables of eq(point[k..len]) for k = first..=last, each 2^(len-k) entries.
struct EqLaunch {
  uint64_t point;
  uint64_t out;
  uint32_t len;
  uint32_t first;
  uint32_t last;
  uint32_t opening_stride;
  Groups groups;
};

struct MiddleLaunch {
  Extent extent;
  uint64_t point;
  uint64_t eq_high;
  uint64_t out;
};

struct ProductsLaunch {
  Extent extent;
  uint64_t embed;
  uint64_t weights;
  uint64_t point;
  uint64_t eq_high;
  uint64_t out;
  uint32_t ones;
  uint32_t pad;
};

struct SkipLaunch {
  Extent extent;
  uint64_t embed;
  uint64_t weights;
  uint64_t powers;
  uint64_t eq_group;
  uint64_t out;
  uint32_t ones;
  uint32_t pad;
};

struct BuildLaunch {
  Extent extent;
  uint64_t nibbles;
  uint64_t weights;
  uint64_t constants;
  uint64_t eq_high;
  uint64_t rows;
  uint64_t sums;
};

struct FoldLaunch {
  uint64_t src;
  uint64_t dst;
  uint64_t weights;
  uint64_t constants;
  uint64_t eq;
  uint64_t sums;
  uint64_t rho_lo;
  uint64_t rho_hi;
  Groups source, target;
  uint32_t src_rows;
  uint32_t with_round;
};

struct InputsLaunch {
  Extent extent;
  uint64_t point;
  uint64_t eq_high;
  uint64_t out;
};

template <typename T>
BJK_FN T* at(uint64_t address) {
  return reinterpret_cast<T*>(address);
}

BJK_FN F128 zero() { return {0, 0}; }

BJK_FN uint32_t along(uint32_t j, uint32_t k) {
  const uint32_t lane = j / 64, z = j % 64;
  return 64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z;
}

BJK_FN uint64_t round_constant(uint32_t round) {
  switch (round) {
    case 1: return 0x0000000000000001ull;
    case 2: return 0x0000000000008082ull;
    case 3: return 0x800000000000808Aull;
    case 4: return 0x8000000080008000ull;
    case 5: return 0x000000000000808Bull;
    case 6: return 0x0000000080000001ull;
    case 7: return 0x8000000080008081ull;
    case 8: return 0x8000000000008009ull;
    case 9: return 0x000000000000008Aull;
    case 10: return 0x0000000000000088ull;
    case 11: return 0x0000000080008009ull;
    case 12: return 0x000000008000000Aull;
    case 13: return 0x000000008000808Bull;
    case 14: return 0x800000000000008Bull;
    case 15: return 0x8000000000008089ull;
    case 16: return 0x8000000000008003ull;
    case 17: return 0x8000000000008002ull;
    case 18: return 0x8000000000000080ull;
    case 19: return 0x000000000000800Aull;
    case 20: return 0x800000008000000Aull;
    case 21: return 0x8000000080008081ull;
    case 22: return 0x8000000000008080ull;
    case 23: return 0x0000000080000001ull;
    default: return 0x8000000080008008ull;
  }
}

BJK_FN uint32_t rho_offset(uint32_t lane) {
  switch (lane) {
    case 0: return 0;
    case 1: return 1;
    case 2: return 62;
    case 3: return 28;
    case 4: return 27;
    case 5: return 36;
    case 6: return 44;
    case 7: return 6;
    case 8: return 55;
    case 9: return 20;
    case 10: return 3;
    case 11: return 10;
    case 12: return 43;
    case 13: return 25;
    case 14: return 39;
    case 15: return 41;
    case 16: return 45;
    case 17: return 15;
    case 18: return 21;
    case 19: return 8;
    case 20: return 18;
    case 21: return 2;
    case 22: return 61;
    case 23: return 56;
    default: return 14;
  }
}

BJK_FN uint64_t rotl(uint64_t v, uint32_t r) { return r == 0 ? v : (v << r) | (v >> (64 - r)); }

BJK_FN uint32_t pi_lane(uint32_t lane) {
  const uint32_t x = lane % 5, y = lane / 5;
  return y + 5 * ((2 * x + 3 * y) % 5);
}

// pi(rho(theta(a))): the linear part of a round, in the protocol's lane order.
BJK_FN void linear(const uint64_t a[LANES], uint64_t u[LANES]) {
  uint64_t c[5], d[5];
#pragma unroll
  for (uint32_t x = 0; x < 5; ++x) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
#pragma unroll
  for (uint32_t x = 0; x < 5; ++x) d[x] = c[(x + 4) % 5] ^ rotl(c[(x + 1) % 5], 1);
#pragma unroll
  for (uint32_t lane = 0; lane < LANES; ++lane) {
    u[pi_lane(lane)] = rotl(a[lane] ^ d[lane % 5], rho_offset(lane));
  }
}

BJK_FN void chi_iota(const uint64_t u[LANES], uint64_t a[LANES], uint32_t round) {
#pragma unroll
  for (uint32_t lane = 0; lane < LANES; ++lane) {
    const uint32_t x = lane % 5, row = 5 * (lane / 5);
    a[lane] = u[lane] ^ (~u[(x + 1) % 5 + row] & u[(x + 2) % 5 + row]);
  }
  a[0] ^= round_constant(round);
}

BJK_FN uint64_t* slice(const Extent& e, uint32_t row) {
  return at<uint64_t>(e.words) + uint64_t(row) * BITS * WORDS;
}

BJK_FN bool occupied(const WitnessLaunch& l, uint32_t g, uint32_t t) {
  const auto first = l.extent.groups.first;
  return g < first ? uint64_t(g) * BLOCK + t < l.counts[0]
                   : uint64_t(g - first) * BLOCK + t < l.counts[1];
}

BJK_FN uint32_t compact(const Groups& g, uint32_t row) {
  if (g.blocks == g.first + g.second) return row;
  const uint32_t base = row / g.blocks * g.stored, b = row % g.blocks;
  if (b < g.first) return base + b;
  const uint32_t offset = b - g.blocks / 2;
  if (offset < g.second) return base + g.first + offset;
  return base + g.stored - 1;
}

// The representative of a padding group is the first omitted block.
BJK_FN uint32_t logical(const Groups& g, uint32_t row) {
  if (g.blocks == g.first + g.second) return row;
  const uint32_t base = row / g.stored * g.blocks, b = row % g.stored;
  if (b < g.first) return base + b;
  if (b < g.first + g.second) return base + g.blocks / 2 + b - g.first;
  return base + (g.first < g.blocks / 2 ? g.first : g.blocks / 2 + g.second);
}

// Every omitted block has identical data, but a distinct equality weight.
// The two halves of a skip group have separate weights.
BJK_FN F128 group_weight(const Groups& g, uint32_t row, const F128* eq,
                         uint32_t stride = 1, uint32_t offset = 0) {
  if (row % g.stored < g.first + g.second) return eq[stride * logical(g, row) + offset];
  F128 sum = zero();
  const uint32_t base = row / g.stored * g.blocks, half = g.blocks / 2;
  for (uint32_t i = g.first; i < half; ++i)
    sum = bjc::f128_add(sum, eq[stride * (base + i) + offset]);
  for (uint32_t i = half + g.second; i < g.blocks; ++i)
    sum = bjc::f128_add(sum, eq[stride * (base + i) + offset]);
  return sum;
}

BJK_FN uint32_t fold_pairs(const FoldLaunch& l) {
  const uint32_t pairs = (l.src_rows + 3) / 4;
  return pairs / l.target.blocks * l.target.stored;
}

// eq(point[first..first+vars], x).
BJK_FN F128 eq_entry(const F128* point, uint32_t first, uint32_t vars, uint64_t x) {
  F128 out{1, 0};
  for (uint32_t i = 0; i < vars; ++i) {
    const F128 r = point[first + i];
    out = bjc::f128_mul(out, (x >> i) & 1 ? r : F128{r.lo ^ 1, r.hi});
  }
  return out;
}

// A missing row contributes the permutation of zero, already seeded in each corner.
BJK_FN F128 output_delta(const WitnessLaunch& l, F128 weight, uint32_t lane, uint64_t word) {
  const auto dead = at<const F128>(l.outputs)[lane].lo;
  return bjc::f128_mul(weight, F128{word ^ dead, 0});
}

BJK_FN F128 fold_pair(F128 low, F128 high, F128 rho) {
  return bjc::f128_add(low, bjc::f128_mul(rho, bjc::f128_add(low, high)));
}

// Sum eq(point, x) over x >= start. At each new high bit a zero
// threshold bit accepts the entire upper half.
BJK_FN F128 tail_weight(const F128* point, uint32_t vars, uint32_t start) {
  if (start == (1u << vars)) return zero();
  F128 weight{1, 0};
  for (uint32_t i = 0; i < vars; ++i) {
    const F128 r = point[i];
    weight = (start >> i) & 1
        ? bjc::f128_mul(r, weight)
        : bjc::f128_add(r, bjc::f128_mul(F128{r.lo ^ 1, r.hi}, weight));
  }
  return weight;
}

BJK_FN uint64_t eq_total(const EqLaunch& l) {
  if (l.opening_stride) return uint64_t(l.groups.stored) * l.opening_stride;
  return (uint64_t(2) << (l.len - l.first)) - (uint64_t(1) << (l.len - l.last));
}

BJK_FN F128 eq_suffix(const EqLaunch& l, uint64_t index) {
  if (l.opening_stride) {
    const auto* point = at<const F128>(l.point);
    const auto& g = l.groups;
    const uint32_t row = uint32_t(index) / l.opening_stride;
    const uint32_t offset = uint32_t(index) % l.opening_stride;
    if (row < g.first + g.second || g.blocks == 1)
      return eq_entry(point, l.first, l.len - l.first, logical(g, row) * l.opening_stride + offset);
    const uint32_t low = l.opening_stride == WORDS ? 3 : 0;
    const uint32_t vars = l.len - l.first - low - 1;
    const F128* high = point + l.first + low;
    const F128 pad = fold_pair(tail_weight(high, vars, g.first),
                               tail_weight(high, vars, g.second), high[vars]);
    return bjc::f128_mul(eq_entry(point, l.first, low, offset), pad);
  }
  uint32_t k = l.first;
  while (index >> (l.len - k) != 0) {
    index -= uint64_t(1) << (l.len - k);
    ++k;
  }
  return eq_entry(at<const F128>(l.point), k, l.len - k, index);
}

// Subset sums of eight values per byte: entry `256 * b + v` sums values `8 * b + t` over the
// set bits `t` of `v`.
BJK_FN F128 byte_subset(const F128* values, uint32_t entry) {
  const uint32_t base = 8 * (entry / 256), v = entry % 256;
  F128 out = zero();
  for (uint32_t t = 0; t < 8; ++t)
    if ((v >> t) & 1) out = bjc::f128_add(out, values[base + t]);
  return out;
}

BJK_FN F128 lookup_bytes(const F128* table, uint64_t bits, uint32_t bytes) {
  F128 out = zero();
  for (uint32_t b = 0; b < bytes; ++b)
    out = bjc::f128_add(out, table[256 * b + ((bits >> (8 * b)) & 255)]);
  return out;
}

BJK_FN uint32_t embed(const uint32_t* table, uint32_t bits) {
  return table[bits & 255] ^ table[256 + ((bits >> 8) & 255)];
}

// The carry-less product of two embeddings, below 2^47.
BJK_FN uint64_t clmul24(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
  return bjc::clmad_lo(a, b);
#else
  uint64_t out = 0;
  for (uint32_t i = 0; i < 24; ++i)
    if ((b >> i) & 1) out ^= uint64_t(a) << i;
  return out;
#endif
}

// The unprojected chi of pack bits a, b = a's next column, c = the one after:
// ones * (a + c) + b * c on embeddings.
BJK_FN uint64_t chi_product(const uint32_t* table, uint32_t ones, uint32_t a, uint32_t b,
                            uint32_t c) {
  const uint32_t ec = embed(table, c);
  return clmul24(ones, embed(table, a) ^ ec) ^ clmul24(embed(table, b), ec);
}

BJK_FN uint32_t pack_bits(const uint64_t* words, uint32_t q) {
  return uint32_t(words[q / 4] >> (16 * (q % 4))) & 0xffff;
}

// The packs of a group a point of {0, 1, infinity}^4 combines: digit k of `point` is pack
// variable k's value, 2 for infinity.
BJK_FN uint32_t point_packs(uint32_t point) {
  uint32_t set = 0;
  for (uint32_t q = 0; q < 16; ++q) {
    bool in = true;
    uint32_t p = point;
    for (uint32_t k = 0; k < 4; ++k, p /= 3) in = in && (p % 3 == 2 || p % 3 == ((q >> k) & 1));
    if (in) set |= 1u << q;
  }
  return set;
}

BJK_FN bool point_binary(uint32_t point) {
  for (uint32_t k = 0; k < 4; ++k, point /= 3)
    if (point % 3 == 2) return false;
  return true;
}

// The XOR of the 16-bit packs of four words that `masks` keeps.
BJK_FN uint32_t combine(const uint64_t* words, const uint64_t masks[4]) {
  uint64_t v = 0;
  for (uint32_t w = 0; w < 4; ++w) v ^= words[w] & masks[w];
  v ^= v >> 32;
  v ^= v >> 16;
  return uint32_t(v) & 0xffff;
}

BJK_FN void pack_masks(uint32_t set, uint64_t masks[4]) {
  for (uint32_t w = 0; w < 4; ++w) {
    masks[w] = 0;
    for (uint32_t t = 0; t < 4; ++t)
      if ((set >> (4 * w + t)) & 1) masks[w] |= uint64_t(0xffff) << (16 * t);
  }
}

// sum over a row's positions of weight * Q(point) at s, for one half (group) of a block:
// Q is chi's product on the combined packs, with chi's linear part only at binary points.
BJK_FN void skip_row(const uint64_t* row, const F128* weights, uint32_t half,
                     const uint64_t masks[4], bool binary, const uint32_t* table, uint32_t ones,
                     const F128* powers, F128Accumulator& acc) {
  for (uint32_t x = 0; x < 5; ++x) {
    const uint32_t x1 = (x + 1) % 5, x2 = (x + 2) % 5;
    for (uint32_t z = 0; z < 64; ++z) {
      const uint32_t b = combine(row + (64 * x1 + z) * WORDS + 4 * half, masks);
      const uint32_t c = combine(row + (64 * x2 + z) * WORDS + 4 * half, masks);
      const uint32_t ec = embed(table, c);
      uint64_t product = clmul24(embed(table, b), ec);
      if (binary) {
        const uint32_t a = combine(row + (64 * x + z) * WORDS + 4 * half, masks);
        product ^= clmul24(ones, embed(table, a) ^ ec);
      }
      acc.add(weights[64 * x + z], lookup_bytes(powers, product, 6));
    }
  }
}

// One group's field value of a position: the 256 bits of half a block against the fold of
// the bound pack challenges and instance weights, a nibble at a time.
BJK_FN F128 fold_half(const uint64_t* words, const F128* nibbles) {
  F128 out = zero();
  for (uint32_t n = 0; n < 64; ++n)
    out = bjc::f128_add(out, nibbles[16 * n + ((words[n / 16] >> (4 * (n % 16))) & 15)]);
  return out;
}

struct RoundTerms {
  F128Accumulator zero, infinity, one;
};

// The terms of one row-and-slice of F(T) = sum_j (w_j T_{j+1} + c_j) T_{j+2} for a pair of
// rows `a`, `b` (the current variable at 0 and 1), and its leading coefficient.
BJK_FN void round_terms(const F128 a[5], const F128 b[5], const F128* weights,
                        const F128* constants, uint32_t row, uint32_t z, RoundTerms& terms) {
  for (uint32_t x = 0; x < 5; ++x) {
    const uint32_t j = 64 * (x + 5 * row) + z, x1 = (x + 1) % 5, x2 = (x + 2) % 5;
    const F128 w = weights[j], c = constants[j];
    terms.zero.add(bjc::f128_add(bjc::f128_mul(w, a[x1]), c), a[x2]);
    terms.one.add(bjc::f128_add(bjc::f128_mul(w, b[x1]), c), b[x2]);
    terms.infinity.add(bjc::f128_mul(w, bjc::f128_add(a[x1], b[x1])),
                       bjc::f128_add(a[x2], b[x2]));
  }
}

// The packs of a block a word's instance `i` sits in: bit `4 * w + t` for pack `4 * w + t`.
BJK_FN uint32_t gather_packs(uint64_t shifted) {
  return uint32_t((shifted & 1) | ((shifted >> 15) & 2) | ((shifted >> 30) & 4) |
                  ((shifted >> 45) & 8));
}

#include "walk.cuh"

}  // namespace bjk
#undef BJK_FN
