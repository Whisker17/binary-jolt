// Host C++17 entrypoints for `cuda/device/hosted_records/compact_ports.cuh`
// (compiled under `test-utils`). Runs the exact same arithmetic helpers as the CUDA kernels.

#include "../compact_ports.cuh"

using namespace bjc;
using namespace bjc::compact_ports;

namespace {

inline void latch_fault(uint32_t* fault) {
  if (fault) *fault |= 1u;
}

inline bool is_faulted(const uint32_t* fault) {
  return fault && (*fault != 0u);
}

struct HostSlotFile {
  F128 data[kCompactMaxSlots]{};
  inline F128 get(uint32_t idx) const { return data[idx]; }
  inline void set(uint32_t idx, F128 v) { data[idx] = v; }
};

}  // namespace

extern "C" int bjc_compact_port_dict_fold_host(const CompactDictFoldArgs* args) {
  if (!args || !args->fold_state || !args->challenge) return 1;
  if (is_faulted(args->fault)) return 0;
  if (args->lane_bits > kCompactMaxLaneBits || args->record_bits > kCompactMaxRecordBits ||
      args->round >= args->lane_bits + args->record_bits ||
      (args->round < args->lane_bits && args->fold_job_count != 0u && args->meta == nullptr) ||
      (args->round >= args->lane_bits && args->split_eq_count != 0u &&
       (args->meta == nullptr || args->pub_tables == nullptr))) {
    latch_fault(args->fault);
    return 0;
  }
  const F128 challenge = *args->challenge;
  if (args->round < args->lane_bits) {
    eq_lane_advance(args->fold_state, args->round, challenge);
    for (uint32_t j = 0u; j < args->fold_job_count; ++j) {
      const uint32_t* w = args->meta + args->fold_jobs_at + uint64_t(j) * 4ull;
      const CompactFoldJob job{w[0], w[1], w[2], w[3]};
      if (job.radix > kCompactMaxChunkRadix || job.lane_start > job.lane_end ||
          job.lane_end > args->lane_bits) {
        latch_fault(args->fault);
        return 0;
      }
      if (args->round >= job.lane_start && args->round < job.lane_end) {
        for (uint32_t d = 0u; d < job.radix; ++d) {
          fold_lane_digit(args->fold_state, job, d, args->round, challenge);
        }
      }
    }
  } else {
    const uint32_t k = args->round - args->lane_bits;
    if (args->has_tile != 0u) {
      tile_advance(args->fold_state, challenge);
    }
    if (args->split_eq_count != 0u) {
      split_eq_advance(args->pub_tables, args->meta, args->fold_state, args->split_eq_at,
                       args->split_eq_count, k, challenge);
    }
  }
  args->fold_state[kStateTileMetaOffset].hi += 1ull;
  return 0;
}

extern "C" int bjc_compact_port_family_round_host(const CompactFamilyRoundArgs* args) {
  if (!args || !args->partials || !args->meta || !args->fold_state) return 1;
  if (args->blocks == 0u || args->blocks > kCompactMaxBlocks || args->num_members == 0u ||
      args->num_members > kCompactMaxFusedMembers || args->max_width == 0u ||
      args->max_width > kCompactPortStride) {
    return 1;
  }
  const uint64_t total_partials =
      uint64_t(args->num_members) * args->blocks * kCompactPortStride;
  for (uint64_t i = 0ull; i < total_partials; ++i) {
    args->partials[i] = {0, 0};
  }
  if (is_faulted(args->fault)) return 0;
  if (!source_dims_valid(args->source) || args->max_slots > kCompactMaxSlots ||
      args->round >= args->source.lane_bits + args->source.record_bits ||
      (args->round == args->source.lane_bits + 1u && args->record_c0 == nullptr)) {
    latch_fault(args->fault);
    return 0;
  }
  const F128* lut = (args->word_lut_offset != kCompactNone && args->pub_tables != nullptr)
                        ? (args->pub_tables + args->word_lut_offset)
                        : nullptr;
  const bool skip_one = compact_skip_sample_one(args->max_active_cols);
  CompactMemberProg programs[kCompactMaxFusedMembers];
  for (uint32_t mi = 0u; mi < args->num_members; ++mi) {
    const CompactMemberProg prog = load_member_prog(args->meta, args->members_at, mi);
    if (prog.width == 0u || prog.width > args->max_width) {
      latch_fault(args->fault);
      return 0;
    }
    programs[mi] = prog;
  }
  HostSlotFile slots{};
  bool bad = false;
  for (uint64_t pair = 0ull; pair < args->pairs && !bad; ++pair) {
    DecodedRecord pair_recs[4]{};
    if (!validate_pair_records(*args, pair, pair_recs)) {
      bad = true;
      break;
    }
    const uint32_t block = static_cast<uint32_t>(pair % args->blocks);
    for (uint32_t mi = 0u; mi < args->num_members && !bad; ++mi) {
      const CompactMemberProg& prog = programs[mi];
      F128* dst =
          args->partials + (uint64_t(mi) * args->blocks + block) * kCompactPortStride;
      const uint32_t eval_w = compact_eval_width(prog.width, skip_one);
      for (uint32_t s = 0u; s < eval_w && !bad; ++s) {
        const uint32_t eval_x = compact_eval_x(s, skip_one);
        const F128 val = eval_member_program(*args, prog, lut, pair, eval_x, pair_recs, slots,
                                             &bad);
        dst[s] = f128_add(dst[s], val);
      }
    }
  }
  if (bad) {
    latch_fault(args->fault);
    for (uint64_t i = 0ull; i < total_partials; ++i) {
      args->partials[i] = {0, 0};
    }
  }
  return 0;
}

extern "C" int bjc_compact_port_materialize_fold2_host(const CompactMaterializeFold2Args* args) {
  if (!args || !args->meta || !args->fold_state ||
      !materialize_fold_steps_valid(args->source.record_bits, args->fold_steps)) {
    return 1;
  }
  if (is_faulted(args->fault)) return 0;
  const uint64_t witness_rows = active_live_rows(args->source.live, args->fold_steps);
  const uint64_t pushed_rows = pushed_domain_rows(args->source.record_bits, args->fold_steps);
  if (!source_dims_valid(args->source) ||
      ((args->num_witness_cols != 0u || args->num_pushed_cols != 0u) &&
       args->dst_bank == nullptr) ||
      (args->fold_steps >= 1u && args->c0 == nullptr) ||
      (args->fold_steps == 2u && args->c1 == nullptr) ||
      (args->fold_steps != 0u && args->split_eq_count != 0u && args->pub_tables == nullptr) ||
      !bank_strides_fit(args->num_witness_cols, witness_rows, args->dst_witness_stride,
                        args->num_pushed_cols, pushed_rows, args->dst_pushed_stride) ||
      !materialize_src_pushed_valid(*args, pushed_rows)) {
    latch_fault(args->fault);
    return 0;
  }
  const F128* lut = (args->word_lut_offset != kCompactNone && args->pub_tables != nullptr)
                        ? (args->pub_tables + args->word_lut_offset)
                        : nullptr;
  const F128 c0 = (args->fold_steps >= 1u) ? *args->c0 : F128{0, 0};
  const F128 c1 = (args->fold_steps == 2u) ? *args->c1 : F128{0, 0};
  const F128 one_c0 = f128_add(F128{1, 0}, c0);
  const F128 one_c1 = f128_add(F128{1, 0}, c1);
  const F128 w00 = f128_mul(one_c0, one_c1);
  const F128 w10 = f128_mul(c0, one_c1);
  const F128 w01 = f128_mul(one_c0, c1);
  const F128 w11 = f128_mul(c0, c1);

  bool bad = false;
  for (uint32_t g = 0u; g < args->source.live && !bad; ++g) {
    DecodedRecord tmp{};
    if (!decode_record(args->source, g, &tmp)) bad = true;
  }

  for (uint32_t c = 0u; c < args->num_witness_cols && !bad; ++c) {
    const uint32_t col_idx = args->meta[args->witness_cols_at + c];
    if (col_idx >= args->num_cols) {
      bad = true;
      break;
    }
    const CompactColDesc col = load_col_desc(args->meta, args->cols_at, col_idx);
    if (!valid_bank_column(col, c, false)) {
      latch_fault(args->fault);
      return 0;
    }
    for (uint64_t j = 0ull; j < witness_rows && !bad; ++j) {
      const F128 val = eval_materialize_row(*args, col, lut, j, w00, w10, w01, w11, c0, &bad);
      if (!bad) {
        args->dst_bank[uint64_t(col.bank_col) * args->dst_witness_stride + j] = val;
      }
    }
  }

  for (uint32_t p = 0u; p < args->num_pushed_cols && !bad; ++p) {
    const uint32_t col_idx = args->meta[args->pushed_cols_at + p];
    if (col_idx >= args->num_cols) {
      bad = true;
      break;
    }
    const CompactColDesc col = load_col_desc(args->meta, args->cols_at, col_idx);
    if (!valid_bank_column(col, p, true)) {
      latch_fault(args->fault);
      return 0;
    }
    for (uint64_t j = 0ull; j < pushed_rows && !bad; ++j) {
      const F128 val =
          (args->src_pushed_bank != nullptr)
              ? eval_materialize_pushed_from_bank(*args, col, j, w00, w10, w01, w11, c0, c1)
              : eval_materialize_row(*args, col, lut, j, w00, w10, w01, w11, c0, &bad);
      if (!bad) {
        args->dst_bank[args->dst_pushed_base + uint64_t(col.bank_col) * args->dst_pushed_stride +
                       j] = val;
      }
    }
  }

  if (bad) {
    latch_fault(args->fault);
    return 0;
  }

  if (args->fold_steps != 0u) {
    const uint32_t k = args->fold_steps - 1u;
    const F128 bound_c = (args->fold_steps == 1u) ? c0 : c1;
    if (args->has_tile != 0u) {
      tile_advance(args->fold_state, bound_c);
    }
    if (args->split_eq_count != 0u) {
      split_eq_advance(args->pub_tables, args->meta, args->fold_state, args->split_eq_at,
                       args->split_eq_count, k, bound_c);
    }
    args->fold_state[kStateTileMetaOffset].hi += 1ull;
  }
  return 0;
}

extern "C" int bjc_compact_port_pingpong_bind_host(const CompactPingPongBindArgs* args) {
  if (!args || !args->meta || !args->fold_state || !args->challenge) return 1;
  if (is_faulted(args->fault)) return 0;
  if (args->record_bits < 3u || args->record_bits > kCompactMaxRecordBits ||
      args->record_round < 2u || args->record_round >= args->record_bits ||
      uint64_t(args->live) > (1ull << args->record_bits) ||
      (args->split_eq_count != 0u && args->pub_tables == nullptr) ||
      (((args->num_witness_cols != 0u && args->live != 0u) || args->num_pushed_cols != 0u) &&
       (args->src_bank == nullptr || args->dst_bank == nullptr))) {
    latch_fault(args->fault);
    return 0;
  }

  const uint64_t src_live = active_live_rows(args->live, args->record_round);
  const uint64_t dst_live = active_live_rows(args->live, args->record_round + 1u);
  const uint64_t dst_pushed = pushed_domain_rows(args->record_bits, args->record_round + 1u);
  if (!bind_strides_fit(*args, src_live, dst_live, dst_pushed)) {
    latch_fault(args->fault);
    return 0;
  }

  const F128 r = *args->challenge;

  for (uint32_t c = 0u; c < args->num_witness_cols; ++c) {
    const uint32_t col_idx = args->meta[args->witness_cols_at + c];
    if (col_idx >= args->num_cols) {
      latch_fault(args->fault);
      return 0;
    }
    const CompactColDesc col = load_col_desc(args->meta, args->cols_at, col_idx);
    if (!valid_bank_column(col, c, false)) {
      latch_fault(args->fault);
      return 0;
    }
    const uint64_t src_base = uint64_t(col.bank_col) * args->src_witness_stride;
    const uint64_t dst_base = uint64_t(col.bank_col) * args->dst_witness_stride;
    const F128 tail = witness_tail(col, args->pub_tables, args->meta, args->fold_state);
    for (uint64_t j = 0ull; j < dst_live; ++j) {
      const F128 v0 = args->src_bank[src_base + 2ull * j];
      const F128 v1 = (2ull * j + 1ull < src_live) ? args->src_bank[src_base + 2ull * j + 1ull]
                                                   : tail;
      args->dst_bank[dst_base + j] = fold_pair(v0, v1, r);
    }
  }

  for (uint32_t p = 0u; p < args->num_pushed_cols; ++p) {
    const uint64_t src_base = args->src_pushed_base + uint64_t(p) * args->src_pushed_stride;
    const uint64_t dst_base = args->dst_pushed_base + uint64_t(p) * args->dst_pushed_stride;
    for (uint64_t j = 0ull; j < dst_pushed; ++j) {
      args->dst_bank[dst_base + j] =
          fold_pair(args->src_bank[src_base + 2ull * j],
                    args->src_bank[src_base + 2ull * j + 1ull], r);
    }
  }

  if (args->has_tile != 0u) {
    tile_advance(args->fold_state, r);
  }
  if (args->split_eq_count != 0u) {
    split_eq_advance(args->pub_tables, args->meta, args->fold_state, args->split_eq_at,
                     args->split_eq_count, args->record_round, r);
  }
  args->fold_state[kStateTileMetaOffset].hi += 1ull;
  return 0;
}

extern "C" int bjc_compact_port_sender_endpoint_host(const CompactSenderEndpointArgs* args) {
  if (!args || !args->meta || !args->fold_state || !args->out) return 1;
  for (uint32_t i = 0u; i < args->num_fields; ++i) {
    args->out[i] = {0, 0};
  }
  if (is_faulted(args->fault)) return 0;
  if (args->lane_bits > kCompactMaxLaneBits) {
    latch_fault(args->fault);
    return 0;
  }
  bool bad = false;
  for (uint32_t i = 0u; i < args->num_fields && !bad; ++i) {
    args->out[i] = eval_sender_field(*args, i, &bad);
  }
  if (bad) {
    latch_fault(args->fault);
    for (uint32_t i = 0u; i < args->num_fields; ++i) {
      args->out[i] = {0, 0};
    }
  }
  return 0;
}

extern "C" int bjc_compact_port_pushed_prebank_host(const CompactPushedPrebankArgs* args) {
  if (!args || !args->meta) return 1;
  if (is_faulted(args->fault)) return 0;
  uint64_t dst_rows = 0ull;
  if (!pushed_prebank_valid(*args, &dst_rows)) {
    latch_fault(args->fault);
    return 0;
  }
  if (args->num_pushed_cols == 0u || dst_rows == 0ull) return 0;
  if (args->is_fold != 0u) {
    const F128 r = *args->challenge;
    for (uint32_t p = 0u; p < args->num_pushed_cols; ++p) {
      const uint64_t sbase = uint64_t(p) * args->src_stride;
      const uint64_t dbase = uint64_t(p) * args->dst_stride;
      for (uint64_t j = 0ull; j < dst_rows; ++j) {
        args->dst_bank[dbase + j] =
            fold_pair(args->src_bank[sbase + 2ull * j], args->src_bank[sbase + 2ull * j + 1ull], r);
      }
    }
    return 0;
  }
  bool bad = false;
  for (uint32_t p = 0u; p < args->num_pushed_cols && !bad; ++p) {
    const uint32_t col_idx = args->meta[args->pushed_cols_at + p];
    if (col_idx >= args->num_cols) {
      bad = true;
      break;
    }
    const CompactColDesc col = load_col_desc(args->meta, args->cols_at, col_idx);
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    if (!valid_bank_column(col, p, true) || ls != 0u || le != args->source.lane_bits) {
      bad = true;
      break;
    }
    for (uint64_t j = 0ull; j < dst_rows && !bad; ++j) {
      const F128 val = eval_pushed_prebank_init(*args, col, j, &bad);
      if (!bad) {
        args->dst_bank[uint64_t(p) * args->dst_stride + j] = val;
      }
    }
  }
  if (bad) latch_fault(args->fault);
  return 0;
}
