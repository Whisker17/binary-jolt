// Host C++17 reference entrypoints for `cuda/device/bigint/cycles.cuh` (compiled under `test-utils`).

#include "cycles.cuh"

using namespace bjc;
using namespace bjc::bigint_cycles;

namespace {

inline void latch_fault(uint32_t* fault) {
  if (fault) *fault |= 1u;
}

inline bool is_faulted(const uint32_t* fault) {
  return fault && (*fault != 0u);
}

inline F128 eval_point_half_host(const F128* point, uint32_t start, uint32_t bits, uint32_t idx) {
  F128 eq{1, 0};
  const F128 one{1, 0};
  for (uint32_t b = 0; b < bits; ++b) {
    const F128 r = point[start + b];
    eq = f128_mul(eq, ((idx >> b) & 1u) ? r : f128_add(r, one));
  }
  return eq;
}

}  // namespace

extern "C" int bjc_bigint_z_link_host(const BigintZLinkArgs* args) {
  if (!args || !args->out || !args->split_eq) return 1;
  *args->out = {0, 0};
  if (is_faulted(args->fault)) return 0;
  if (!bigint_ports::common_dims_valid(args->ports, args->words, args->record_bits, args->log_t,
                                       args->address_bits, args->live) ||
      !args->r_bit || !args->reg_alphas || (args->record_bits != 0 && !args->r_link) ||
      (args->live != 0 && !args->headers)) {
    latch_fault(args->fault);
    return 0;
  }
  if (args->live == 0) return 0;

  const uint32_t lo_bits = args->record_bits / 2;
  const uint32_t hi_bits = args->record_bits - lo_bits;
  const uint32_t lo_len = 1u << lo_bits;
  const uint32_t total = lo_len + (1u << hi_bits);
  for (uint32_t i = 0; i < total; ++i) {
    const bool high = i >= lo_len;
    const uint32_t idx = high ? i - lo_len : i;
    args->split_eq[i] =
        eval_point_half_host(args->r_link, high ? lo_bits : 0u, high ? hi_bits : lo_bits, idx);
  }
  F128 eq_bit[64];
  F128 nibble[256];
  bigint_ports::build_bit_eq(args->r_bit, eq_bit);
  build_nibble_from_bit_eq(eq_bit, nibble);

  F128 z_link{0, 0};
  bool bad = false;
  for (uint32_t g = 0; g < args->live && !bad; ++g) {
    uint32_t cycle = 0;
    uint32_t bases[3] = {0, 0, 0};
    if (!bigint_ports::validate_header(args->headers, g, args->ports, args->words, args->log_t,
                                       args->address_bits, args->expected_flavour, &cycle, bases)) {
      bad = true;
      break;
    }
    const F128 eq_link = eval_split_eq(args->split_eq, args->record_bits, g);
    F128 addr_sum{0, 0};
    for (uint32_t p = 0; p < args->ports; ++p) {
      const uint64_t byte_addr = args->lowest_address + 8ull * uint64_t(bases[p]);
      const F128 lifted = lift_nibble(nibble, byte_addr);
      addr_sum = f128_add(addr_sum, f128_mul(args->reg_alphas[p], lifted));
    }
    z_link = f128_add(z_link, f128_mul(eq_link, addr_sum));
  }
  if (bad) {
    latch_fault(args->fault);
    return 0;
  }
  *args->out = z_link;
  return 0;
}

extern "C" int bjc_bigint_cycles_setup_host(const BigintCyclesSetupArgs* args) {
  if (!args || args->num_classes == 0 || args->num_classes > kMaxBigintClasses) return 1;
  const F128* config = ptr_ro<F128>(args->config);
  F128* split_eq = ptr_rw<F128>(args->split_eq);
  F128* partials = ptr_rw<F128>(args->partials);
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  fault[0] = 0u;
  fault[1] = 0u;

  const F128 alpha_adv = config[0];
  const F128 alpha_imm = config[1];
  const F128 beta_cyc =
      args->cyc_coeff_draw != 0 ? *ptr_ro<F128>(args->cyc_coeff_draw) : F128{0, 0};
  F128* tcache = partials + term_cache_offset(args->num_classes);
  F128* kscal = partials + k_scalars_offset(args->num_classes);

  for (uint32_t c = 0; c < args->num_classes; ++c) {
    tcache[3 * c + 0] = {0, 0};
    tcache[3 * c + 1] = {0, 0};
    tcache[3 * c + 2] = {0, 0};
    const ClassDesc d = read_class_desc(config, c);
    const F128 beta_link = (d.has_link != 0 && args->link_coeff_draws[c] != 0)
                               ? *ptr_ro<F128>(args->link_coeff_draws[c])
                               : F128{0, 0};
    kscal[6 * c + 0] = d.has_link ? f128_mul(beta_link, d.alpha_inc) : F128{0, 0};
    kscal[6 * c + 1] = d.has_link ? f128_mul(beta_link, d.alpha_rs1) : F128{0, 0};
    kscal[6 * c + 2] = d.has_link ? f128_mul(beta_link, d.alpha_rs2) : F128{0, 0};
    kscal[6 * c + 3] = d.has_link ? f128_mul(beta_link, d.alpha_rd_pre) : F128{0, 0};
    kscal[6 * c + 4] = f128_mul(beta_cyc, f128_mul(alpha_adv, d.s_adv));
    kscal[6 * c + 5] = f128_mul(beta_cyc, f128_mul(alpha_imm, d.s_imm));

    if (d.live == 0) continue;
    const uint32_t lo_bits = d.record_bits / 2;
    const uint32_t hi_bits = d.record_bits - lo_bits;
    const uint32_t lo_len = 1u << lo_bits;
    const uint32_t total = lo_len + (1u << hi_bits);
    const F128* tau_pt = config + d.tau_off;
    const F128* link_pt = config + d.r_link_off;
    for (uint32_t i = 0; i < total; ++i) {
      const bool high = i >= lo_len;
      const uint32_t idx = high ? i - lo_len : i;
      const uint32_t start = high ? lo_bits : 0u;
      const uint32_t bits = high ? hi_bits : lo_bits;
      split_eq[d.eq_tau_off + i] = eval_point_half_host(tau_pt, start, bits, idx);
      if (d.has_link != 0) {
        split_eq[d.eq_link_off + i] = eval_point_half_host(link_pt, start, bits, idx);
      }
    }
  }
  return 0;
}

extern "C" int bjc_bigint_cycles_validate_host(const BigintCyclesValidateArgs* args) {
  if (!args) return 1;
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  if (is_faulted(fault) || args->total_live == 0) return 0;
  const F128* config = ptr_ro<F128>(args->config);
  for (uint32_t c = 0; c < args->num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    if (d.live == 0) continue;
    if (!d.headers) {
      latch_fault(fault);
      return 0;
    }
    uint32_t prev = 0;
    for (uint32_t g = 0; g < d.live; ++g) {
      uint32_t cycle = 0;
      uint32_t bases[3] = {0, 0, 0};
      if (!bigint_ports::validate_header(d.headers, g, d.ports, d.words, args->log_t,
                                         args->address_bits, d.expected_flavour, &cycle, bases) ||
          (g > 0 && cycle <= prev)) {
        latch_fault(fault);
        return 0;
      }
      prev = cycle;
    }
  }
  return 0;
}

extern "C" int bjc_bigint_cycles_sparse_round_host(const BigintCyclesSparseArgs* args) {
  if (!args || args->round >= kDenseRound) return 1;
  F128* partials = ptr_rw<F128>(args->partials);
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  partials[0] = {0, 0};
  partials[1] = {0, 0};
  partials[2] = {0, 0};
  if (is_faulted(fault) || args->total_live == 0) return 0;

  F128 nibble[256];
  stage_nibble_from_image_host(ptr_ro<F128>(args->trace.image), args->trace.image_bytes, nibble);
  const uint32_t half_width = 1u << args->round;
  F128 eq_round[1u << kDenseRound];
  const F128 one{1, 0};
  for (uint32_t u = 0; u < half_width; ++u) {
    F128 w{1, 0};
    for (uint32_t bit = 0; bit < args->round; ++bit) {
      const F128 r = *ptr_ro<F128>(args->draws[bit]);
      w = f128_mul(w, ((u >> bit) & 1u) ? r : f128_add(r, one));
    }
    eq_round[u] = w;
  }

  const F128* config = ptr_ro<F128>(args->config);
  const F128* split_eq = ptr_ro<F128>(args->split_eq);
  const F128* kscal = partials + k_scalars_offset(args->num_classes);
  const uint32_t shift = args->round + 1u;
  const uint32_t low_mask = half_width - 1u;
  F128 q0{0, 0}, q1{0, 0}, c2{0, 0};

  for (uint32_t c = 0; c < args->num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    if (d.live == 0 || !d.headers) continue;
    uint32_t g = 0;
    while (g < d.live) {
      const uint32_t cycle = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
      if (uint64_t(cycle) >= args->trace.cycles) {
        latch_fault(fault);
        return 0;
      }
      const uint32_t p = cycle >> shift;
      F128 w_link_0{0, 0}, w_link_1{0, 0}, w_tau_0{0, 0}, w_tau_1{0, 0};
      while (g < d.live) {
        const uint32_t cyc2 = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
        if (uint64_t(cyc2) >= args->trace.cycles) {
          latch_fault(fault);
          return 0;
        }
        if ((cyc2 >> shift) != p) break;
        const F128 er = eq_round[cyc2 & low_mask];
        const uint32_t half = (cyc2 >> args->round) & 1u;
        const F128 wt = f128_mul(eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, g), er);
        if (half == 0) w_tau_0 = f128_add(w_tau_0, wt);
        else w_tau_1 = f128_add(w_tau_1, wt);
        if (d.has_link != 0) {
          const F128 wl = f128_mul(eval_split_eq(split_eq + d.eq_link_off, d.record_bits, g), er);
          if (half == 0) w_link_0 = f128_add(w_link_0, wl);
          else w_link_1 = f128_add(w_link_1, wl);
        }
        ++g;
      }

      F128 s_half[2][kNumSources];
      for (uint32_t h = 0; h < 2; ++h) {
        const uint64_t half_start = uint64_t(2u * p + h) << args->round;
        if (half_start >= args->trace.prefix) {
          load_trace_sources(args->trace, nibble, args->trace.prefix, s_half[h]);
        } else if (args->round == 0) {
          load_trace_sources(args->trace, nibble, half_start, s_half[h]);
        } else {
          for (int s = 0; s < int(kNumSources); ++s) s_half[h][s] = {0, 0};
          for (uint32_t u = 0; u < half_width; ++u) {
            F128 src[kNumSources];
            load_trace_sources(args->trace, nibble, half_start + u, src);
            const F128 er = eq_round[u];
            for (int s = 0; s < int(kNumSources); ++s) {
              s_half[h][s] = f128_add(s_half[h][s], f128_mul(src[s], er));
            }
          }
        }
      }

      const F128* kc = kscal + 6 * c;
      if (d.has_link != 0) {
        F128 l0{0, 0}, l1{0, 0};
        for (int s = 0; s < 4; ++s) {
          l0 = f128_add(l0, f128_mul(kc[s], s_half[0][s]));
          l1 = f128_add(l1, f128_mul(kc[s], s_half[1][s]));
        }
        q0 = f128_add(q0, f128_mul(w_link_0, l0));
        q1 = f128_add(q1, f128_mul(w_link_1, l1));
        c2 = f128_add(c2, f128_mul(f128_add(w_link_0, w_link_1), f128_add(l0, l1)));
      }
      const F128 m0 = f128_add(f128_mul(kc[4], s_half[0][4]), f128_mul(kc[5], s_half[0][5]));
      const F128 m1 = f128_add(f128_mul(kc[4], s_half[1][4]), f128_mul(kc[5], s_half[1][5]));
      q0 = f128_add(q0, f128_mul(w_tau_0, m0));
      q1 = f128_add(q1, f128_mul(w_tau_1, m1));
      c2 = f128_add(c2, f128_mul(f128_add(w_tau_0, w_tau_1), f128_add(m0, m1)));
    }
  }
  partials[0] = q0;
  partials[1] = q1;
  partials[2] = c2;
  return 0;
}

extern "C" int bjc_bigint_cycles_finish_host(const BigintCyclesFinishArgs* args) {
  if (!args) return 1;
  if (is_faulted(ptr_ro<uint32_t>(args->fault)) || args->blocks == 0) return 0;
  const F128* partials = ptr_ro<F128>(args->partials);
  const F128 q0 = partials[0];
  const F128 q1 = partials[1];
  const F128 c2 = partials[2];
  const F128 c1 = f128_add(f128_add(q0, q1), c2);
  F128* out = ptr_rw<F128>(args->out);
  out[0] = f128_add(out[0], q0);
  out[1] = f128_add(out[1], c2);
  out[5] = f128_add(out[5], c1);
  return 0;
}

extern "C" int bjc_bigint_cycles_zero_weights_host(const BigintCyclesZeroArgs* args) {
  if (!args || args->stride == 0) return 1;
  F128* dst = ptr_rw<F128>(args->bank) + uint64_t(kNumSources) * args->stride;
  const uint64_t total = uint64_t(kNumSources) * args->stride;
  for (uint64_t i = 0; i < total; ++i) dst[i] = {0, 0};
  return 0;
}

extern "C" int bjc_bigint_cycles_scatter_weights_host(const BigintCyclesScatterArgs* args) {
  if (!args || args->stride == 0) return 1;
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  if (is_faulted(fault) || args->total_live == 0) return 0;

  constexpr uint32_t width = 1u << kDenseRound;
  F128 eq_round[width];
  const F128 one{1, 0};
  for (uint32_t u = 0; u < width; ++u) {
    F128 w{1, 0};
    for (uint32_t bit = 0; bit < kDenseRound; ++bit) {
      const F128 r = *ptr_ro<F128>(args->draws[bit]);
      w = f128_mul(w, ((u >> bit) & 1u) ? r : f128_add(r, one));
    }
    eq_round[u] = w;
  }

  const F128* config = ptr_ro<F128>(args->config);
  const F128* split_eq = ptr_ro<F128>(args->split_eq);
  const F128* kscal = ptr_ro<F128>(args->partials) + k_scalars_offset(args->num_classes);
  F128* bank = ptr_rw<F128>(args->bank);
  const uint64_t max_cycle = uint64_t(1) << args->log_t;

  for (uint32_t c = 0; c < args->num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    if (d.live == 0 || !d.headers) continue;
    const F128* kc = kscal + 6 * c;
    for (uint32_t g = 0; g < d.live; ++g) {
      const uint32_t cycle = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
      if (uint64_t(cycle) >= max_cycle) {
        latch_fault(fault);
        return 0;
      }
      const uint64_t j = uint64_t(cycle) >> kDenseRound;
      const F128 eq_r = eq_round[cycle & (width - 1u)];
      const F128 wt = f128_mul(eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, g), eq_r);
      if (d.has_link != 0) {
        const F128 wl = f128_mul(eval_split_eq(split_eq + d.eq_link_off, d.record_bits, g), eq_r);
        for (int s = 0; s < 4; ++s) {
          bank[uint64_t(kNumSources + s) * args->stride + j] =
              f128_add(bank[uint64_t(kNumSources + s) * args->stride + j], f128_mul(kc[s], wl));
        }
      }
      for (int s = 4; s < 6; ++s) {
        bank[uint64_t(kNumSources + s) * args->stride + j] =
            f128_add(bank[uint64_t(kNumSources + s) * args->stride + j], f128_mul(kc[s], wt));
      }
    }
  }
  return 0;
}

extern "C" int bjc_bigint_cycles_materialize_round_host(const BigintCyclesMaterializeArgs* args) {
  if (!args || args->stride < 2) return 1;
  F128* partials = ptr_rw<F128>(args->partials);
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  partials[0] = {0, 0};
  partials[1] = {0, 0};
  partials[2] = {0, 0};
  if (is_faulted(fault)) return 0;

  F128 nibble[256];
  stage_nibble_from_image_host(ptr_ro<F128>(args->trace.image), args->trace.image_bytes, nibble);
  constexpr uint32_t width = 1u << kDenseRound;
  F128 eq_round[width];
  const F128 one{1, 0};
  for (uint32_t u = 0; u < width; ++u) {
    F128 w{1, 0};
    for (uint32_t bit = 0; bit < kDenseRound; ++bit) {
      const F128 r = *ptr_ro<F128>(args->draws[bit]);
      w = f128_mul(w, ((u >> bit) & 1u) ? r : f128_add(r, one));
    }
    eq_round[u] = w;
  }

  F128* bank = ptr_rw<F128>(args->bank);
  const uint64_t pairs = args->stride >> 1;
  F128 q0{0, 0}, q1{0, 0}, c2{0, 0};
  for (uint64_t p = 0; p < pairs; ++p) {
    const uint64_t j0 = 2ull * p;
    const uint64_t j1 = j0 + 1ull;
    F128 s_half[2][kNumSources];
    for (uint32_t h = 0; h < 2; ++h) {
      const uint64_t block_start = (j0 + h) << kDenseRound;
      if (block_start >= args->trace.prefix) {
        load_trace_sources(args->trace, nibble, args->trace.prefix, s_half[h]);
      } else {
        for (int s = 0; s < int(kNumSources); ++s) s_half[h][s] = {0, 0};
        for (uint32_t u = 0; u < width; ++u) {
          F128 src[kNumSources];
          load_trace_sources(args->trace, nibble, block_start + u, src);
          const F128 er = eq_round[u];
          for (int s = 0; s < int(kNumSources); ++s) {
            s_half[h][s] = f128_add(s_half[h][s], f128_mul(src[s], er));
          }
        }
      }
      for (int s = 0; s < int(kNumSources); ++s) {
        bank[uint64_t(s) * args->stride + j0 + h] = s_half[h][s];
      }
    }
    for (int s = 0; s < int(kNumSources); ++s) {
      const F128 w0 = bank[uint64_t(kNumSources + s) * args->stride + j0];
      const F128 w1 = bank[uint64_t(kNumSources + s) * args->stride + j1];
      q0 = f128_add(q0, f128_mul(w0, s_half[0][s]));
      q1 = f128_add(q1, f128_mul(w1, s_half[1][s]));
      c2 = f128_add(c2, f128_mul(f128_add(w0, w1), f128_add(s_half[0][s], s_half[1][s])));
    }
  }
  partials[0] = q0;
  partials[1] = q1;
  partials[2] = c2;
  return 0;
}

extern "C" int bjc_bigint_cycles_dense_round_host(const BigintCyclesDenseArgs* args) {
  if (!args || args->pairs == 0) return 1;
  F128* partials = ptr_rw<F128>(args->partials);
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  partials[0] = {0, 0};
  partials[1] = {0, 0};
  partials[2] = {0, 0};
  if (is_faulted(fault)) return 0;

  const F128* rbank = ptr_ro<F128>(args->read_bank);
  F128* wbank = ptr_rw<F128>(args->write_bank);
  const F128 r = *ptr_ro<F128>(args->challenge);
  F128 q0{0, 0}, q1{0, 0}, c2{0, 0};

  for (uint64_t p = 0; p < args->pairs; ++p) {
    const uint64_t j0 = 2ull * p;
    const uint64_t j1 = j0 + 1ull;
    const uint64_t r0 = 4ull * p;
    for (int s = 0; s < int(kNumSources); ++s) {
      const F128* rs = rbank + uint64_t(s) * args->read_stride;
      const F128* rw = rbank + uint64_t(kNumSources + s) * args->read_stride;
      F128* ws = wbank + uint64_t(s) * args->write_stride;
      F128* ww = wbank + uint64_t(kNumSources + s) * args->write_stride;

      const F128 s0 = f128_add(rs[r0 + 0], f128_mul(r, f128_add(rs[r0 + 0], rs[r0 + 1])));
      const F128 s1 = f128_add(rs[r0 + 2], f128_mul(r, f128_add(rs[r0 + 2], rs[r0 + 3])));
      const F128 w0 = f128_add(rw[r0 + 0], f128_mul(r, f128_add(rw[r0 + 0], rw[r0 + 1])));
      const F128 w1 = f128_add(rw[r0 + 2], f128_mul(r, f128_add(rw[r0 + 2], rw[r0 + 3])));
      ws[j0] = s0;
      ws[j1] = s1;
      ww[j0] = w0;
      ww[j1] = w1;
      q0 = f128_add(q0, f128_mul(w0, s0));
      q1 = f128_add(q1, f128_mul(w1, s1));
      c2 = f128_add(c2, f128_mul(f128_add(w0, w1), f128_add(s0, s1)));
    }
  }
  partials[0] = q0;
  partials[1] = q1;
  partials[2] = c2;
  return 0;
}

extern "C" int bjc_bigint_cycles_terminal_sparse_host(const BigintCyclesTerminalArgs* args) {
  if (!args || args->num_classes == 0 || args->num_classes > kMaxBigintClasses) return 1;
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  if (is_faulted(fault) || args->total_live == 0) return 0;

  const F128* config = ptr_ro<F128>(args->config);
  const F128* split_eq = ptr_ro<F128>(args->split_eq);
  const F128* eq3_base = ptr_ro<F128>(args->endpoint) + kScannedFields;
  F128* tcache = ptr_rw<F128>(args->partials) + term_cache_offset(args->num_classes);
  const uint32_t lo_bits = args->log_t / 2;
  const uint32_t lo_len = 1u << lo_bits;
  const uint32_t lo_mask = lo_len - 1u;
  const uint64_t max_cycle = uint64_t(1) << args->log_t;

  for (uint32_t c = 0; c < args->num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    F128 w_c{0, 0}, e_c{0, 0}, cov{0, 0};
    if (d.live != 0 && d.headers) {
      for (uint32_t g = 0; g < d.live; ++g) {
        const uint32_t cycle = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
        if (uint64_t(cycle) >= max_cycle) {
          latch_fault(fault);
          return 0;
        }
        const F128 eq3 = f128_mul(eq3_base[cycle & lo_mask], eq3_base[lo_len + (cycle >> lo_bits)]);
        cov = f128_add(cov, eq3);
        e_c = f128_add(e_c, f128_mul(eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, g), eq3));
        if (d.has_link != 0) {
          w_c = f128_add(w_c, f128_mul(eval_split_eq(split_eq + d.eq_link_off, d.record_bits, g), eq3));
        }
      }
    }
    tcache[3 * c + 0] = w_c;
    tcache[3 * c + 1] = e_c;
    tcache[3 * c + 2] = cov;
  }
  return 0;
}

extern "C" int bjc_bigint_cycles_terminal_copy_host(const BigintCyclesCopyArgs* args) {
  if (!args) return 1;
  if (args->len == 0) return 0;
  F128* out = ptr_rw<F128>(args->out);
  uint32_t* fault = ptr_rw<uint32_t>(args->fault);
  const bool bad = is_faulted(fault);
  const F128* config = ptr_ro<F128>(args->config);
  const F128* ep = ptr_ro<F128>(args->endpoint);
  const F128* tcache = ptr_ro<F128>(args->partials) + term_cache_offset(args->num_classes);

  for (uint32_t i = 0; i < args->len; ++i) {
    if (bad) {
      out[args->offset + i] = {0, 0};
      continue;
    }
    const uint32_t slot = args->first + i;
    F128 val{0, 0};
    if (args->role == 0) {
      if (args->class_idx >= args->num_classes) {
        latch_fault(fault);
        out[args->offset + i] = {0, 0};
        continue;
      }
      const ClassDesc d = read_class_desc(config, args->class_idx);
      if (slot == 0) {
        val = tcache[3 * args->class_idx + 0];
      } else if (slot == 1) {
        val = ep[kEndpointWordInc];
      } else {
        val = ep[reg_endpoint_index(d.reg_mask, slot - 2)];
      }
    } else {
      const uint32_t C = args->num_classes;
      if (slot < C) {
        const ClassDesc d = read_class_desc(config, slot);
        val = f128_mul(d.s_adv, tcache[3 * slot + 1]);
      } else if (slot < 2u * C) {
        const uint32_t c = slot - C;
        const ClassDesc d = read_class_desc(config, c);
        val = f128_mul(d.s_imm, tcache[3 * c + 1]);
      } else if (slot == 2u * C) {
        val = ep[kEndpointWordInc];
      } else if (slot < 3u * C + 1u) {
        const uint32_t c = slot - (2u * C + 1u);
        val = tcache[3 * c + 2];
      }
    }
    out[args->offset + i] = val;
  }
  return 0;
}
