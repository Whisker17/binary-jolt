// Host reference launches for the Keccak GKR kernels: the same arithmetic as `device.cu`,
// one logical thread at a time. Linked into test-utils builds (`src/keccak_gkr/host.rs`).

#include "keccak_gkr/kernels.cuh"

namespace bjk {
namespace {

void add_to(F128* out, F128 v) { *out = bjc::f128_add(*out, v); }

void fill_subsets(const F128* values, F128* table, uint32_t entries) {
  for (uint32_t e = 0; e < entries; ++e) table[e] = byte_subset(values, e);
}

void finish_round(const RoundTerms& terms, F128 weight, F128* sums) {
  add_to(sums, bjc::f128_mul(terms.zero.reduce(), weight));
  add_to(sums + 1, bjc::f128_mul(terms.infinity.reduce(), weight));
  add_to(sums + 2, bjc::f128_mul(terms.one.reduce(), weight));
}

}  // namespace
}  // namespace bjk

using namespace bjk;

extern "C" void bjk_host_witness(const WitnessLaunch* l) {
  uint64_t states[BLOCK][LANES];
  const auto stored = l->extent.groups.stored;
  for (uint32_t g = 0; g < stored; ++g) {
    const auto* input = slice(l->extent, g);
    for (uint32_t t = 0; t < BLOCK; ++t)
      for (uint32_t lane = 0; lane < LANES; ++lane)
        states[t][lane] = occupied(*l, g, t) ? input[t * LANES + lane] : 0;
    for (uint32_t segment = 0; segment < l->extent.segments; ++segment) {
      auto* out = slice(l->extent, segment * stored + g);
      for (uint32_t j = 0; j < BITS; ++j)
        for (uint32_t w = 0; w < WORDS; ++w) {
          uint64_t word = 0;
          for (uint32_t b = 0; b < 64; ++b)
            word |= ((states[w * 64 + b][j / 64] >> (j % 64)) & 1) << b;
          out[j * WORDS + w] = word;
        }
      if (segment + 1 < l->extent.segments || l->outputs)
        for (auto& a : states)
          for (uint32_t k = 1; k <= l->extent.depth; ++k) {
            uint64_t u[LANES];
            linear(a, u);
            chi_iota(u, a, segment * l->extent.depth + k);
          }
    }
    if (!l->outputs || g >= l->extent.groups.first + l->extent.groups.second) continue;
    for (uint32_t t = 0; t < BLOCK; ++t) {
      const unsigned i = logical(l->extent.groups, g) * BLOCK + t;
      const auto weight = eq_entry(at<const F128>(l->point), 0, l->low, i);
      auto* out = at<F128>(l->outputs) + (1 + (i >> l->low)) * LANES;
      for (uint32_t lane = 0; lane < LANES; ++lane)
        add_to(out + lane, output_delta(*l, weight, lane, states[t][lane]));
    }
  }
}

extern "C" void bjk_host_walk(const WalkLaunch* l) { host_walk(*l); }

extern "C" void bjk_host_eq(const EqLaunch* l) {
  auto* out = at<F128>(l->out);
  const uint64_t total = eq_total(*l);
  for (uint64_t i = 0; i < total; ++i) out[i] = eq_suffix(*l, i);
}

extern "C" void bjk_host_middle(const MiddleLaunch* l) {
  F128 low[64], table[8 * 256];
  for (uint32_t b = 0; b < 64; ++b) low[b] = eq_entry(at<const F128>(l->point), 0, 6, b);
  fill_subsets(low, table, 8 * 256);
  const auto* eq = at<const F128>(l->eq_high);
  const uint64_t words = uint64_t(l->extent.groups.stored) * WORDS;
  for (uint32_t segment = 0; segment < l->extent.segments; ++segment)
    for (uint32_t lane = 0; lane < LANES; ++lane) {
      F128 total = zero();
      for (uint32_t z = 0; z < 64; ++z) {
        F128Accumulator acc;
        for (uint64_t word = 0; word < words; ++word) {
          const auto row = segment * l->extent.groups.stored + uint32_t(word / WORDS);
          const uint64_t* block = slice(l->extent, row);
          acc.add(eq[word],
                  lookup_bytes(table, block[(64 * lane + z) * WORDS + word % WORDS], 8));
        }
        total = bjc::f128_add(total, bjc::f128_mul(acc.reduce(), F128{uint64_t(1) << z, 0}));
      }
      add_to(at<F128>(l->out) + LANES * segment + lane, total);
    }
}

extern "C" void bjk_host_products(const ProductsLaunch* l) {
  const auto* table = at<const uint32_t>(l->embed);
  const auto* weights = at<const F128>(l->weights);
  F128 low[32], lookup[4 * 256];
  for (uint32_t q = 0; q < 32; ++q) low[q] = eq_entry(at<const F128>(l->point), 0, 5, q);
  fill_subsets(low, lookup, 4 * 256);
  for (uint32_t row = 0; row < l->extent.groups.stored * l->extent.segments; ++row) {
    const uint64_t* block = slice(l->extent, row);
    F128Accumulator acc[PRODUCT_BITS];
    for (uint32_t j = 0; j < BITS; ++j) {
      uint32_t masks[PRODUCT_BITS] = {};
      for (uint32_t q = 0; q < 32; ++q) {
        const uint64_t product = chi_product(table, l->ones, pack_bits(block + j * WORDS, q),
                                             pack_bits(block + along(j, 1) * WORDS, q),
                                             pack_bits(block + along(j, 2) * WORDS, q));
        for (uint32_t k = 0; k < PRODUCT_BITS; ++k) masks[k] |= uint32_t((product >> k) & 1) << q;
      }
      for (uint32_t k = 0; k < PRODUCT_BITS; ++k) acc[k].add(weights[j], lookup_bytes(lookup, masks[k], 4));
    }
    const F128 weight = group_weight(l->extent.groups, row, at<const F128>(l->eq_high));
    for (uint32_t k = 0; k < PRODUCT_BITS; ++k)
      add_to(at<F128>(l->out) + k, bjc::f128_mul(acc[k].reduce(), weight));
  }
}

extern "C" void bjk_host_skip(const SkipLaunch* l) {
  const auto* table = at<const uint32_t>(l->embed);
  for (uint32_t row = 0; row < l->extent.groups.stored * l->extent.segments; ++row) {
    const uint64_t* block = slice(l->extent, row);
    for (uint32_t half = 0; half < 2; ++half) {
      const F128 weight = group_weight(l->extent.groups, row, at<const F128>(l->eq_group), 2, half);
      for (uint32_t point = 0; point < POINTS; ++point) {
        uint64_t masks[4];
        pack_masks(point_packs(point), masks);
        F128Accumulator acc;
        for (uint32_t r = 0; r < 5; ++r)
          skip_row(block + r * ROW * WORDS, at<const F128>(l->weights) + r * ROW, half, masks,
                   point_binary(point), table, l->ones, at<const F128>(l->powers), acc);
        add_to(at<F128>(l->out) + point, bjc::f128_mul(acc.reduce(), weight));
      }
    }
  }
}

extern "C" void bjk_host_build(const BuildLaunch* l) {
  const auto* nibbles = at<const F128>(l->nibbles);
  auto* rows = at<F128>(l->rows);
  for (uint32_t pair = 0; pair < l->extent.groups.stored * l->extent.segments; ++pair) {
    const uint64_t* block = slice(l->extent, pair);
    RoundTerms terms;
    for (uint32_t r = 0; r < 5; ++r)
      for (uint32_t z = 0; z < 64; ++z) {
        F128 a[5], b[5];
        for (uint32_t x = 0; x < 5; ++x) {
          const uint32_t j = 64 * (x + 5 * r) + z;
          a[x] = fold_half(block + j * WORDS, nibbles);
          b[x] = fold_half(block + j * WORDS + 4, nibbles);
          rows[uint64_t(2 * pair) * BITS + j] = a[x];
          rows[uint64_t(2 * pair + 1) * BITS + j] = b[x];
        }
        round_terms(a, b, at<const F128>(l->weights), at<const F128>(l->constants), r, z, terms);
      }
    finish_round(terms, group_weight(l->extent.groups, pair, at<const F128>(l->eq_high)), at<F128>(l->sums));
  }
}

extern "C" void bjk_host_fold(const FoldLaunch* l) {
  const uint32_t dst_rows = (l->src_rows + 1) / 2;
  const F128 rho{l->rho_lo, l->rho_hi};
  const auto* src = at<const F128>(l->src);
  auto* dst = at<F128>(l->dst);
  for (uint32_t pair = 0; pair < fold_pairs(*l); ++pair) {
    const uint32_t base = 4 * logical(l->target, pair);
    const uint32_t left = 2 * compact(l->source, base / 2);
    const uint32_t right = 2 * compact(l->source, base / 2 + 1);
    RoundTerms terms;
    for (uint32_t r = 0; r < 5; ++r)
      for (uint32_t z = 0; z < 64; ++z) {
        F128 a[5], b[5];
        for (uint32_t x = 0; x < 5; ++x) {
          const uint32_t j = 64 * (x + 5 * r) + z;
          F128 s[4];
          for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t source = (k < 2 ? left : right) + k % 2;
            s[k] = base + k < l->src_rows ? src[uint64_t(source) * BITS + j] : zero();
          }
          a[x] = fold_pair(s[0], s[1], rho);
          b[x] = fold_pair(s[2], s[3], rho);
          dst[uint64_t(2 * pair) * BITS + j] = a[x];
          if (2 * pair + 1 < dst_rows) dst[uint64_t(2 * pair + 1) * BITS + j] = b[x];
        }
        if (l->with_round)
          round_terms(a, b, at<const F128>(l->weights), at<const F128>(l->constants), r, z, terms);
      }
    if (l->with_round)
      finish_round(terms, group_weight(l->target, pair, at<const F128>(l->eq)), at<F128>(l->sums));
  }
}

extern "C" void bjk_host_inputs(const InputsLaunch* l) {
  F128 low[32], lookup[4 * 256];
  for (uint32_t q = 0; q < 32; ++q) low[q] = eq_entry(at<const F128>(l->point), 0, 5, q);
  fill_subsets(low, lookup, 4 * 256);
  const auto* eq = at<const F128>(l->eq_high);
  for (uint32_t segment = 0; segment < l->extent.segments; ++segment)
    for (uint32_t lane = 0; lane < LANES; ++lane)
      for (uint32_t z = 0; z < 64; ++z)
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t j = 64 * lane + z;
          F128Accumulator acc;
          for (uint32_t g = 0; g < l->extent.groups.stored; ++g) {
            const uint64_t* block = slice(l->extent, segment * l->extent.groups.stored + g);
            uint32_t mask = 0;
            for (uint32_t w = 0; w < WORDS; ++w)
              mask |= gather_packs(block[j * WORDS + w] >> i) << (4 * w);
            acc.add(eq[g], lookup_bytes(lookup, mask, 4));
          }
          at<F128>(l->out)[(uint64_t(i) + 16 * (LANES * segment + lane)) * 64 + z] = acc.reduce();
        }
}

#include "resident_host.cuh"
#include "records.cuh"
#include "split.cuh"
#include "early.cuh"

extern "C" uint32_t bjk_ranked_call(uint32_t cycle, uint32_t flavour) {
  return bjk::k2::ranked::call_header(cycle, flavour);
}
