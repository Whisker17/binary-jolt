// Host C++17 entrypoints for `cuda/device/bigint/ports.cuh` (compiled under `test-utils`).

#include "ports.cuh"

using namespace bjc;
using namespace bjc::bigint_ports;

namespace {

inline void latch_fault(uint32_t* fault) {
  if (fault) *fault |= 1u;
}

inline bool is_faulted(const uint32_t* fault) {
  return fault && (*fault != 0);
}

}  // namespace

extern "C" int bjc_bigint_prefix_sums_host(const BigintPrefixArgs* args) {
  if (!args || !args->out) return 1;
  args->out[0] = {0, 0};
  args->out[1] = {0, 0};
  if (is_faulted(args->fault)) return 0;
  if (!common_dims_valid(args->ports, args->words, args->record_bits, args->log_t,
                         args->address_bits, args->live) ||
      args->writer >= args->ports || !args->r_bit) {
    latch_fault(args->fault);
    return 0;
  }
  if (args->live == 0) return 0;
  if (!args->headers || !args->old_words || !args->deltas || !args->prefix) {
    latch_fault(args->fault);
    return 0;
  }
  F128 eq_bit[64];
  build_bit_eq(args->r_bit, eq_bit);
  F128 c_mem{0, 0};
  F128 c_delta{0, 0};
  bool bad = false;
  for (uint32_t g = 0; g < args->live && !bad; ++g) {
    prefix_record_contribution(*args, eq_bit, g, &c_mem, &c_delta, &bad);
  }
  if (bad) {
    latch_fault(args->fault);
    return 0;
  }
  args->out[0] = c_mem;
  args->out[1] = c_delta;
  return 0;
}

extern "C" int bjc_bigint_ram_claims_host(const BigintRamClaimsArgs* args) {
  if (!args || !args->out) return 1;
  for (int i = 0; i < 4; ++i) args->out[i] = {0, 0};
  if (is_faulted(args->fault)) return 0;
  if (!common_dims_valid(args->ports, args->words, args->record_bits, args->log_t,
                         args->address_bits, args->live) ||
      args->writer >= args->ports || !args->r_bit || !args->a_ram || !args->r_4 || !args->r_5) {
    latch_fault(args->fault);
    return 0;
  }
  if (args->live == 0) return 0;
  if (!args->headers || !args->deltas || !args->prefix) {
    latch_fault(args->fault);
    return 0;
  }
  F128 eq_bit[64];
  build_bit_eq(args->r_bit, eq_bit);
  F128 ra_unfolded{0, 0};
  F128 wa_r5{0, 0};
  F128 wa_r4{0, 0};
  F128 c_delta{0, 0};
  bool bad = false;
  for (uint32_t g = 0; g < args->live && !bad; ++g) {
    ram_claims_record_contribution(*args, eq_bit, g, &ra_unfolded, &wa_r5, &wa_r4, &c_delta, &bad);
  }
  if (bad) {
    latch_fault(args->fault);
    return 0;
  }
  args->out[0] = ra_unfolded;
  args->out[1] = wa_r5;
  args->out[2] = wa_r4;
  args->out[3] = c_delta;
  return 0;
}

extern "C" int bjc_bigint_committed_indicators_host(const BigintCommittedIndicatorArgs* args) {
  if (!args || !args->out) return 1;
  for (uint32_t c = 0; c < args->indicator_count; ++c) args->out[c] = {0, 0};
  if (args->record_bits > kMaxRecordBits) return 1;
  for (uint32_t b = 0; b < args->record_bits; ++b) {
    if (!args->point[b]) return 1;
  }
  if (args->records == 0 || args->indicator_count == 0) return 0;
  if (!args->committed_words || !args->blocks || args->block_count == 0) return 1;
  bool bad = false;
  for (uint32_t r = 0; r < args->records && !bad; ++r) {
    const F128 weight =
        args->record_bits == 0 ? F128{1, 0} : eq_eval_indirect(args->point, args->record_bits, r);
    for (uint32_t col = 0; col < args->indicator_count && !bad; ++col) {
      if (read_committed_indicator(args->committed_words, args->committed_rows, args->blocks,
                                   args->block_count, r, col, &bad)) {
        args->out[col] = f128_add(args->out[col], weight);
      }
    }
  }
  return bad ? 1 : 0;
}

extern "C" int bjc_bigint_project_indicator_host(const BigintProjectIndicatorArgs* args) {
  if (!args || !args->dest) return 1;
  if (args->records == 0) return 0;
  if (!args->committed_words || !args->blocks || args->block_count == 0) return 1;
  if (args->read_len != 0 && (!args->read_cols || !args->read_weights)) return 1;
  bool bad = false;
  for (uint32_t r = 0; r < args->records && !bad; ++r) {
    F128 acc = args->constant;
    for (uint32_t k = 0; k < args->read_len && !bad; ++k) {
      if (read_committed_indicator(args->committed_words, args->committed_rows, args->blocks,
                                   args->block_count, r, args->read_cols[k], &bad)) {
        acc = f128_add(acc, args->read_weights[k]);
      }
    }
    args->dest[r] = acc;
  }
  return bad ? 1 : 0;
}

extern "C" int bjc_bigint_sumcheck_bind_host(const BigintSumcheckBindArgs* args) {
  if (!args || !args->src || !args->dst || !args->challenge) return 1;
  const F128 r = *args->challenge;
  for (uint32_t c = 0; c < args->num_cols; ++c) {
    const F128* s = args->src + uint64_t(c) * args->src_stride;
    F128* d = args->dst + uint64_t(c) * args->dst_stride;
    for (uint32_t j = 0; j < args->pairs; ++j) {
      const F128 v0 = s[2ull * j];
      const F128 v1 = s[2ull * j + 1ull];
      d[j] = f128_add(v0, f128_mul(f128_add(v0, v1), r));
    }
  }
  return 0;
}

extern "C" int bjc_bigint_sumcheck_round_host(const BigintSumcheckRoundArgs* args) {
  if (!args || !args->bank || !args->coefficient || !args->out) return 1;
  if (args->degree == 0 || args->degree > kMaxSumcheckDegree) return 1;
  if (args->num_terms != 0 && !args->terms) return 1;
  F128 coeffs[kMaxSumcheckDegree + 1];
  for (uint32_t p = 0; p <= args->degree; ++p) coeffs[p] = {0, 0};
  for (uint32_t j = 0; j < args->pairs; ++j) {
    accumulate_pair_poly(*args, j, coeffs);
  }
  const F128 alpha = *args->coefficient;
  for (uint32_t j = 0; j <= args->degree; ++j) {
    const uint32_t from = j == 0 ? 0u : (j == args->degree ? 1u : j + 1u);
    const F128 term = f128_mul(coeffs[from], alpha);
    args->out[j] = args->accumulate != 0u ? f128_add(args->out[j], term) : term;
  }
  return 0;
}

extern "C" int bjc_bigint_sumcheck_outputs_host(const BigintSumcheckOutputsArgs* args) {
  if (!args || !args->bank || !args->out) return 1;
  if (args->count != 0 && !args->col_indices && !args->certificate) return 1;
  for (uint32_t i = 0; i < args->count; ++i) {
    args->out[i] = sumcheck_output(*args, i);
  }
  return 0;
}

extern "C" int bjc_bigint_scatter_payload_host(const BigintPayloadCopyArgs* args) {
  if (!args || !args->src || !args->dst) return 1;
  for (uint64_t i = 0; i < args->len; ++i) {
    args->dst[i] = args->src[i];
  }
  return 0;
}

extern "C" int bjc_bigint_prefix_bit_sums_host(const BigintPrefixBitSumsArgs* args) {
  if (!args || !args->out) return 1;
  if (args->job_count > kPrefixBitSumsMaxBatch) return 1;
  for (uint32_t j = 0; j < args->job_count; ++j) {
    F128* dst = args->out + args->jobs[j].out_offset;
    for (uint32_t b = 0; b < kPrefixBitSumsLen; ++b) dst[b] = {0, 0};
  }
  if (is_faulted(args->fault)) return 0;
  if (args->live == 0 || args->job_count == 0) return 0;
  if (!args->record_weights) {
    latch_fault(args->fault);
    return 0;
  }
  for (uint32_t j = 0; j < args->job_count; ++j) {
    const BigintPrefixBitSumsJob& job = args->jobs[j];
    const bool is_delta = (job.word_offset & kPrefixBitSumsDeltaFlag) != 0u;
    const uint32_t offset = job.word_offset & ~kPrefixBitSumsDeltaFlag;
    const uint64_t* words = is_delta ? args->delta_words : args->old_words;
    const uint32_t stride = is_delta ? args->delta_stride : args->old_stride;
    if (!words || offset >= stride) {
      latch_fault(args->fault);
      return 0;
    }
    F128* dst = args->out + job.out_offset;
    for (uint32_t g = 0; g < args->live; ++g) {
      const uint64_t word = words[uint64_t(g) * stride + offset];
      const F128 w = args->record_weights[g];
      uint64_t bits = word;
      while (bits != 0ull) {
        const unsigned b = static_cast<unsigned>(__builtin_ctzll(bits));
        dst[b] = f128_add(dst[b], w);
        bits &= bits - 1ull;
      }
    }
  }
  return 0;
}
