// Shared host/device numerical core for resident Xbigint bridge, committed indicators,
// and resident Bytecode sumcheck rounds. Shares `cuda/device/ram/prefix.cuh::port_weight_core`
// as the single owner of compact RAM prefix evaluation.

#pragma once
#include <climits>
#include <cstdint>

#include "../../f128.cuh"
#include "../ram/prefix.cuh"
#include "round_recipes.cuh"

#ifdef __CUDACC__
#define BJC_BP_INLINE __host__ __device__ __forceinline__
#else
#define BJC_BP_INLINE inline
#endif

namespace bjc {
namespace bigint_ports {

// Widest port product: cycle (<= MAX_CHUNKS) + base (<= MAX_CHUNKS) + live + word/pushed.
constexpr uint32_t kMaxSumcheckFactors = bjc_recipe::bigint_max_sumcheck_factors;
constexpr uint32_t kMaxSumcheckDegree = kMaxSumcheckFactors;
constexpr uint32_t kMaxRecordBits = 26;
// Output bit count of `bjg_bigint_prefix_bit_sums`, one per bit of a `uint64_t` port word.
constexpr uint32_t kPrefixBitSumsLen = sizeof(uint64_t) * CHAR_BIT;
constexpr uint32_t kPrefixBitSumsMaxBlocks = 512;
constexpr uint32_t kPrefixBitSumsMaxBatch = 128;
constexpr uint32_t kPrefixBitSumsDeltaFlag = 1u << 31;

struct BigintPrefixArgs {
  const uint32_t* headers;
  const uint64_t* old_words;
  const uint64_t* deltas;
  const F128* prefix;
  const F128* r_bit;
  uint32_t* fault;
  F128* out;
  uint64_t prefix_fields;
  uint32_t live;
  uint32_t slot;
  uint32_t ports;
  uint32_t words;
  uint32_t writer;
  uint32_t record_bits;
  uint32_t log_t;
  uint32_t address_bits;
  uint32_t expected_flavour;
  uint32_t reserved;
};

struct BigintRamClaimsArgs {
  const uint32_t* headers;
  const uint64_t* deltas;
  const F128* prefix;
  const F128* r_bit;
  const F128* a_ram;
  const F128* r_4;
  const F128* r_5;
  uint32_t* fault;
  F128* out;
  uint64_t prefix_fields;
  uint32_t live;
  uint32_t slot;
  uint32_t ports;
  uint32_t words;
  uint32_t writer;
  uint32_t record_bits;
  uint32_t log_t;
  uint32_t address_bits;
  uint32_t expected_flavour;
  uint32_t reserved;
};

// Describes one `PointerBlock` in the committed bit-table (`BitsRow = [u64; 4]`).
struct BigintBlockDesc {
  uint64_t rect_row;
  uint32_t rect_col;
  uint32_t rect_log_cols;
  uint32_t first_indicator;
  uint32_t log_width;
  uint32_t first_rank;
  uint32_t rank_end;
};

// Evaluates indicator MLEs directly from the resident committed bit-table (`sources.committed`).
// Supports singleton classes (`record_bits == 0`). Challenge pointers live inline in `point[]`
// so CUDA kernels read device challenge slots directly without dereferencing host memory.
struct BigintCommittedIndicatorArgs {
  const uint64_t* committed_words;
  const BigintBlockDesc* blocks;
  F128* out;
  uint64_t committed_rows;
  uint32_t block_count;
  uint32_t records;
  uint32_t indicator_count;
  uint32_t record_bits;
  const F128* point[kMaxRecordBits];
};

// Projects one affine indicator column `constant + sum_k coeff[k] * ind[col[k]](record)` directly
// from `sources.committed` into `dest[0..records]` on device (zero host witness copies).
struct BigintProjectIndicatorArgs {
  const uint64_t* committed_words;
  const BigintBlockDesc* blocks;
  const uint32_t* read_cols;
  const F128* read_weights;
  F128* dest;
  uint64_t committed_rows;
  F128 constant;
  uint32_t block_count;
  uint32_t read_len;
  uint32_t records;
  uint32_t reserved;
};

struct BigintProductTerm {
  F128 coeff;
  uint32_t num_factors;
  uint32_t reserved;
  uint32_t factors[kMaxSumcheckFactors];
};

struct BigintSumcheckBindArgs {
  const F128* src;
  F128* dst;
  const F128* challenge;
  uint32_t num_cols;
  uint32_t src_stride;
  uint32_t dst_stride;
  uint32_t pairs;
};

struct BigintSumcheckRoundArgs {
  const F128* bank;
  const BigintProductTerm* terms;
  const F128* coefficient;
  F128* out;
  uint32_t col_stride;
  uint32_t pairs;
  uint32_t num_terms;
  uint32_t degree;
  uint32_t accumulate;
  uint32_t reserved;
};

struct BigintSumcheckOutputsArgs {
  const BigintProductTerm* certificate;
  uint64_t certificate_len;
  const F128* bank;
  const uint32_t* col_indices;
  const F128* constants;
  F128* out;
  uint32_t col_stride;
  uint32_t count;
};

struct BigintPayloadCopyArgs {
  const F128* src;
  F128* dst;
  uint64_t len;
};

struct BigintPrefixBitSumsJob {
  uint32_t word_offset;
  uint32_t out_offset;
};

struct BigintPrefixBitSumsArgs {
  const uint64_t* old_words;
  const uint64_t* delta_words;
  const F128* record_weights;
  uint32_t* fault;
  F128* out;
  uint32_t live;
  uint32_t old_stride;
  uint32_t delta_stride;
  uint32_t job_count;
  BigintPrefixBitSumsJob jobs[kPrefixBitSumsMaxBatch];
};

static_assert(sizeof(BigintPrefixArgs) == 104, "BigintPrefixArgs ABI size");
static_assert(sizeof(BigintRamClaimsArgs) == 120, "BigintRamClaimsArgs ABI size");
static_assert(sizeof(BigintBlockDesc) == 32, "BigintBlockDesc ABI size");
static_assert(sizeof(BigintCommittedIndicatorArgs) == 256,
              "BigintCommittedIndicatorArgs ABI size");
static_assert(sizeof(BigintProjectIndicatorArgs) == 80, "BigintProjectIndicatorArgs ABI size");
static_assert(sizeof(BigintProductTerm) == 128, "BigintProductTerm ABI size");
static_assert(sizeof(BigintSumcheckBindArgs) == 40, "BigintSumcheckBindArgs ABI size");
static_assert(sizeof(BigintSumcheckRoundArgs) == 56, "BigintSumcheckRoundArgs ABI size");
static_assert(sizeof(BigintSumcheckOutputsArgs) == 56, "BigintSumcheckOutputsArgs ABI size");
static_assert(sizeof(BigintPayloadCopyArgs) == 24, "BigintPayloadCopyArgs ABI size");
static_assert(sizeof(BigintPrefixBitSumsJob) == 8, "BigintPrefixBitSumsJob ABI size");
static_assert(sizeof(BigintPrefixBitSumsArgs) == 56 + kPrefixBitSumsMaxBatch * 8,
              "BigintPrefixBitSumsArgs ABI size");
static_assert(kPrefixBitSumsLen == sizeof(BigintPrefixBitSumsArgs::old_words[0]) * CHAR_BIT,
              "kPrefixBitSumsLen ABI word width");

BJC_BP_INLINE void build_bit_eq(const F128* r_bit, F128 eq_bit[64], uint64_t zero = 0) {
  eq_bit[0] = {1, 0};
  for (unsigned k = 0; k < 6; ++k) {
    const unsigned half = 1u << k;
    const F128 rk = r_bit[k];
    for (unsigned j = 0; j < half; ++j) {
      const F128 hi = f128_mul(eq_bit[j], rk, zero);
      eq_bit[j + half] = hi;
      eq_bit[j] = f128_add(eq_bit[j], hi);
    }
  }
}

BJC_BP_INLINE F128 lift_word_with_eq(uint64_t word, const F128 eq_bit[64]) {
  F128 acc{0, 0};
  while (word != 0) {
#if defined(__CUDA_ARCH__)
    const unsigned bit = static_cast<unsigned>(__ffsll(static_cast<long long>(word)) - 1);
#else
    const unsigned bit = static_cast<unsigned>(__builtin_ctzll(word));
#endif
    acc = f128_add(acc, eq_bit[bit]);
    word &= word - 1;
  }
  return acc;
}

BJC_BP_INLINE F128 eq_eval(const F128* point, uint32_t n, uint64_t index, uint64_t zero = 0) {
  F128 acc{1, 0};
  for (uint32_t k = 0; k < n; ++k) {
    const uint64_t bit = (index >> k) & 1ull;
    const F128 factor = f128_add(point[k], F128{1ull ^ bit, 0});
    acc = f128_mul(acc, factor, zero);
  }
  return acc;
}

BJC_BP_INLINE F128 eq_eval_indirect(const F128* const* point, uint32_t n, uint64_t index,
                                    uint64_t zero = 0) {
  F128 acc{1, 0};
  for (uint32_t k = 0; k < n; ++k) {
    const uint64_t bit = (index >> k) & 1ull;
    const F128 factor = f128_add(*point[k], F128{1ull ^ bit, 0});
    acc = f128_mul(acc, factor, zero);
  }
  return acc;
}

struct BpMul {
  uint64_t zero;
  BJC_BP_INLINE F128 operator()(F128 a, F128 b) const { return f128_mul(a, b, zero); }
};
struct BpAdd {
  BJC_BP_INLINE F128 operator()(F128 a, F128 b) const { return f128_add(a, b); }
};
struct BpReject {
  bool* bad;
  BJC_BP_INLINE void operator()() const { *bad = true; }
};

BJC_BP_INLINE F128 eval_prefix_weight(const F128* prefix, uint64_t fields, uint32_t slot,
                                      uint32_t port, uint32_t lane, uint32_t record, bool output,
                                      uint32_t record_bits, bool* bad, uint64_t zero = 0) {
  return port_weight_core(BpMul{zero}, BpAdd{}, BpReject{bad}, prefix, slot, port, lane, record,
                          output, fields, record_bits);
}

BJC_BP_INLINE bool read_committed_indicator(const uint64_t* committed_words,
                                            uint64_t committed_rows,
                                            const BigintBlockDesc* blocks, uint32_t block_count,
                                            uint32_t record, uint32_t indicator, bool* bad) {
  for (uint32_t b = 0; b < block_count; ++b) {
    const BigintBlockDesc& blk = blocks[b];
    if (record >= blk.first_rank && record < blk.rank_end &&
        indicator >= blk.first_indicator &&
        uint64_t(indicator - blk.first_indicator) < (1ull << blk.log_width)) {
      const uint64_t x = (uint64_t(record - blk.first_rank) << blk.log_width) +
                         uint64_t(indicator - blk.first_indicator);
      const uint64_t mask = (uint64_t(1) << blk.rect_log_cols) - 1ull;
      const uint64_t col = uint64_t(blk.rect_col) + (x & mask);
      const uint64_t row = blk.rect_row + (x >> blk.rect_log_cols);
      if (row >= committed_rows || col >= 256) {
        *bad = true;
        return false;
      }
      return ((committed_words[row * 4ull + (col >> 6)] >> (col & 63ull)) & 1ull) != 0;
    }
  }
  // Ranks beyond the exact reserved capacity have no committed cells.
  return false;
}

BJC_BP_INLINE bool validate_header(const uint32_t* headers, uint32_t g, uint32_t ports,
                                   uint32_t words, uint32_t log_t, uint32_t address_bits,
                                   uint32_t expected_flavour, uint32_t* cycle_out,
                                   uint32_t bases_out[3]) {
  const uint32_t* h = headers + uint64_t(g) * 4;
  const uint32_t cycle = h[0] & 0x3ffffffu;
  const uint32_t flavour = h[0] >> 26;
  const uint64_t max_cycle = uint64_t(1) << log_t;
  const uint64_t max_addr = uint64_t(1) << address_bits;
  if (uint64_t(cycle) >= max_cycle || flavour != expected_flavour) return false;
  for (uint32_t p = 0; p < ports; ++p) {
    const uint32_t base = h[p + 1];
    if (uint64_t(base) + words > max_addr) return false;
    bases_out[p] = base;
  }
  *cycle_out = cycle;
  return true;
}

BJC_BP_INLINE bool common_dims_valid(uint32_t ports, uint32_t words, uint32_t record_bits,
                                     uint32_t log_t, uint32_t address_bits, uint32_t live) {
  if (ports == 0 || ports > 3 || words == 0 || words > 64) return false;
  if (log_t == 0 || log_t > 26 || address_bits == 0 || address_bits > 25) return false;
  if (record_bits > 26) return false;
  if (uint64_t(live) > (uint64_t(1) << record_bits)) return false;
  return true;
}

BJC_BP_INLINE void prefix_record_contribution(const BigintPrefixArgs& a, const F128 eq_bit[64],
                                              uint32_t g, F128* c_mem, F128* c_delta, bool* bad,
                                              uint64_t zero = 0) {
  uint32_t cycle = 0;
  uint32_t bases[3] = {0, 0, 0};
  if (!validate_header(a.headers, g, a.ports, a.words, a.log_t, a.address_bits,
                       a.expected_flavour, &cycle, bases)) {
    *bad = true;
    return;
  }
  const uint64_t old_row = uint64_t(g) * a.ports * a.words;
  for (uint32_t p = 0; p < a.ports; ++p) {
    for (uint32_t l = 0; l < a.words; ++l) {
      const F128 w = eval_prefix_weight(a.prefix, a.prefix_fields, a.slot, p, l, g, false,
                                        a.record_bits, bad, zero);
      if (*bad) return;
      const F128 lifted = lift_word_with_eq(a.old_words[old_row + uint64_t(p) * a.words + l], eq_bit);
      *c_mem = f128_add(*c_mem, f128_mul(w, lifted, zero));
    }
  }
  const uint64_t delta_row = uint64_t(g) * a.words;
  for (uint32_t l = 0; l < a.words; ++l) {
    const F128 w = eval_prefix_weight(a.prefix, a.prefix_fields, a.slot, a.writer, l, g, true,
                                      a.record_bits, bad, zero);
    if (*bad) return;
    const F128 lifted = lift_word_with_eq(a.deltas[delta_row + l], eq_bit);
    *c_delta = f128_add(*c_delta, f128_mul(w, lifted, zero));
  }
}

BJC_BP_INLINE void ram_claims_record_contribution(const BigintRamClaimsArgs& a,
                                                  const F128 eq_bit[64], uint32_t g,
                                                  F128* ra_unfolded, F128* wa_r5, F128* wa_r4,
                                                  F128* c_delta, bool* bad, uint64_t zero = 0) {
  uint32_t cycle = 0;
  uint32_t bases[3] = {0, 0, 0};
  if (!validate_header(a.headers, g, a.ports, a.words, a.log_t, a.address_bits,
                       a.expected_flavour, &cycle, bases)) {
    *bad = true;
    return;
  }
  const F128 eq4 = eq_eval(a.r_4, a.log_t, cycle, zero);
  const F128 eq5 = eq_eval(a.r_5, a.log_t, cycle, zero);
  F128 ra_row{0, 0};
  for (uint32_t p = 0; p < a.ports; ++p) {
    for (uint32_t l = 0; l < a.words; ++l) {
      const F128 w_in = eval_prefix_weight(a.prefix, a.prefix_fields, a.slot, p, l, g, false,
                                           a.record_bits, bad, zero);
      if (*bad) return;
      const F128 eq_a = eq_eval(a.a_ram, a.address_bits, uint64_t(bases[p]) + l, zero);
      ra_row = f128_add(ra_row, f128_mul(w_in, eq_a, zero));
    }
  }
  *ra_unfolded = f128_add(*ra_unfolded, f128_mul(eq4, ra_row, zero));

  const uint64_t delta_row = uint64_t(g) * a.words;
  F128 wa_addr_row{0, 0};
  for (uint32_t l = 0; l < a.words; ++l) {
    const F128 lifted = lift_word_with_eq(a.deltas[delta_row + l], eq_bit);
    const F128 eq_a = eq_eval(a.a_ram, a.address_bits, uint64_t(bases[a.writer]) + l, zero);
    wa_addr_row = f128_add(wa_addr_row, f128_mul(lifted, eq_a, zero));
    const F128 w_out = eval_prefix_weight(a.prefix, a.prefix_fields, a.slot, a.writer, l, g, true,
                                          a.record_bits, bad, zero);
    if (*bad) return;
    *c_delta = f128_add(*c_delta, f128_mul(lifted, w_out, zero));
  }
  *wa_r5 = f128_add(*wa_r5, f128_mul(eq5, wa_addr_row, zero));
  *wa_r4 = f128_add(*wa_r4, f128_mul(eq4, wa_addr_row, zero));
}

BJC_BP_INLINE F128 sumcheck_output(const BigintSumcheckOutputsArgs& a, uint32_t i,
                                      uint64_t zero = 0) {
  if (!a.certificate) {
    const F128 val = a.bank[uint64_t(a.col_indices[i]) * a.col_stride];
    return a.constants ? f128_add(val, a.constants[i]) : val;
  }
  if (i + 1 < a.count) return a.bank[i + 1];
  // J comprises the nonconstant certificate terms with the common equality removed.
  F128 sum{0, 0};
  for (uint64_t t = 0; t < a.certificate_len; ++t) {
    const auto& term = a.certificate[t];
    if (term.num_factors <= 1) continue;
    F128 product = term.coeff;
    for (uint32_t k = 1; k < term.num_factors; ++k) {
      product = f128_mul(product, a.bank[term.factors[k]], zero);
    }
    sum = f128_add(sum, product);
  }
  return sum;
}

// Accumulates the monomial polynomial `coeff * prod_k (v0_k + (v0_k ^ v1_k) X)` for pair `j`.
// Every factor in `0..term.num_factors` contributes, including constant (call-only) factors with
// `v0 == v1` on lower-degree rounds where `term.num_factors > a.degree`.
template <uint32_t MaxDeg = kMaxSumcheckDegree>
BJC_BP_INLINE void accumulate_pair_poly(const BigintSumcheckRoundArgs& a, uint32_t j, F128* coeffs,
                                        uint64_t zero = 0) {
  static_assert(MaxDeg <= kMaxSumcheckDegree, "MaxDeg exceeds kMaxSumcheckDegree");
  for (uint32_t t = 0; t < a.num_terms; ++t) {
    const BigintProductTerm& term = a.terms[t];
    if (term.num_factors > kMaxSumcheckFactors) continue;
    F128 poly[MaxDeg + 1];
    for (uint32_t p = 0; p <= MaxDeg; ++p) poly[p] = {0, 0};
    poly[0] = term.coeff;
    uint32_t cur_deg = 0;
    for (uint32_t k = 0; k < term.num_factors; ++k) {
      const uint64_t base = uint64_t(term.factors[k]) * a.col_stride;
      const F128 v0 = a.bank[base + 2ull * j];
      const F128 v1 = a.bank[base + 2ull * j + 1ull];
      const F128 slope = f128_add(v0, v1);
      if (slope.lo == 0 && slope.hi == 0) {
        for (uint32_t p = 0; p <= cur_deg; ++p) {
          poly[p] = f128_mul(poly[p], v0, zero);
        }
      } else {
        for (int p = int(cur_deg); p >= 0; --p) {
          if (uint32_t(p + 1) <= MaxDeg) {
            poly[p + 1] = f128_add(poly[p + 1], f128_mul(poly[p], slope, zero));
          }
          poly[p] = f128_mul(poly[p], v0, zero);
        }
        if (cur_deg < MaxDeg) ++cur_deg;
      }
    }
    for (uint32_t p = 0; p <= a.degree; ++p) coeffs[p] = f128_add(coeffs[p], poly[p]);
  }
}

}  // namespace bigint_ports
}  // namespace bjc

#undef BJC_BP_INLINE
