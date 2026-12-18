// CUDA device kernels for sparse-to-compact Xbigint `router.cycles` producers
// and parallel `z_link` class-link input claim reduction.

#include "launch.cuh"
#include "bigint/cycles.cuh"

namespace bjg {
namespace bigint_cycles {

using namespace bjc::bigint_cycles;

__device__ __forceinline__ bool dev_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

// Block-uniform fault check so threads in a block never diverge before `__syncthreads`
// or warp-wide shuffles when another block concurrently latches `*fault`.
__device__ __forceinline__ bool block_faulted(uint32_t* fault) {
  __shared__ unsigned s_faulted;
  if (threadIdx.x == 0) {
    s_faulted = dev_faulted(fault) ? 1u : 0u;
  }
  __syncthreads();
  return s_faulted != 0u;
}

__device__ __forceinline__ void dev_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

__device__ __forceinline__ bjc::F128 shuffle_lane(bjc::F128 v, int src_lane) {
  unsigned a = __shfl_sync(0xffffffffu, unsigned(v.lo), src_lane);
  unsigned b = __shfl_sync(0xffffffffu, unsigned(v.lo >> 32), src_lane);
  unsigned c = __shfl_sync(0xffffffffu, unsigned(v.hi), src_lane);
  unsigned d = __shfl_sync(0xffffffffu, unsigned(v.hi >> 32), src_lane);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ void atomic_xor_f128(bjc::F128* dst, bjc::F128 v) {
  if (v.lo != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
              static_cast<unsigned long long>(v.lo));
  }
  if (v.hi != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
              static_cast<unsigned long long>(v.hi));
  }
}

__device__ __forceinline__ void stage_nibble_from_image(bjc::F128* s_nibble, uint64_t image_addr,
                                                        uint64_t bytes_off) {
  const bjc::F128* image = ptr_ro<bjc::F128>(image_addr);
  for (unsigned i = threadIdx.x; i < 256u; i += blockDim.x) {
    const unsigned b = i >> 5;
    const unsigned hi = (i >> 4) & 1u;
    const unsigned v = i & 15u;
    s_nibble[i] = image[bytes_off + uint64_t(b) * 256ull + (hi ? (v << 4) : v)];
  }
}

template <int N>
__device__ __forceinline__ void reduce_128(bjc::F128 vals[N]) {
  __shared__ bjc::F128 warp_sums[4][N];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      vals[k] = bjc::f128_add(vals[k], bjc::shuffle_xor(vals[k], off));
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) warp_sums[warp][k] = vals[k];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      vals[k] = lane < 4u ? warp_sums[lane][k] : bjc::F128{0, 0};
    }
    for (int off = 2; off > 0; off >>= 1) {
#pragma unroll
      for (int k = 0; k < N; ++k) {
        vals[k] = bjc::f128_add(vals[k], bjc::shuffle_xor(vals[k], off));
      }
    }
  }
}

__device__ __forceinline__ bjc::F128 eval_point_half(const bjc::F128* point, uint32_t start,
                                                     uint32_t bits, uint32_t idx, uint64_t zero) {
  bjc::F128 eq{1, 0};
  const bjc::F128 one{1, 0};
  for (uint32_t b = 0; b < bits; ++b) {
    const bjc::F128 r = point[start + b];
    const bjc::F128 f = ((idx >> b) & 1u) ? r : bjc::f128_add(r, one);
    eq = bjc::f128_mul(eq, f, zero);
  }
  return eq;
}

// ---------------------------------------------------------------------------
// 1. Parallel `z_link` class-link target reduction (replaces serial cycle_link)
// ---------------------------------------------------------------------------

__global__ void z_link_split_eq_kernel(BigintZLinkArgs a, uint64_t zero) {
  if (dev_faulted(a.fault)) return;
  if (!bjc::bigint_ports::common_dims_valid(a.ports, a.words, a.record_bits, a.log_t,
                                            a.address_bits, a.live) ||
      !a.r_bit || !a.reg_alphas || (a.record_bits != 0 && !a.r_link) ||
      (a.live != 0 && !a.headers)) {
    if (global_thread() == 0) dev_latch(a.fault);
    return;
  }
  const uint32_t lo_bits = a.record_bits / 2;
  const uint32_t hi_bits = a.record_bits - lo_bits;
  const uint32_t lo_len = 1u << lo_bits;
  const uint32_t total = lo_len + (1u << hi_bits);
  for (uint64_t i = global_thread(); i < total; i += grid_stride()) {
    const bool high = i >= lo_len;
    const uint32_t idx = static_cast<uint32_t>(high ? i - lo_len : i);
    a.split_eq[i] = eval_point_half(a.r_link, high ? lo_bits : 0u, high ? hi_bits : lo_bits, idx,
                                    zero);
  }
}

__global__ void __launch_bounds__(kRoundThreads)
z_link_scan_kernel(BigintZLinkArgs a, uint64_t zero) {
  __shared__ bjc::F128 s_eq_bit[64];
  __shared__ bjc::F128 s_nibble[256];
  if (block_faulted(a.fault)) {
    if (threadIdx.x == 0) a.partials[blockIdx.x] = {0, 0};
    return;
  }
  if (threadIdx.x == 0) {
    bjc::bigint_ports::build_bit_eq(a.r_bit, s_eq_bit, zero);
  }
  __syncthreads();
  for (unsigned i = threadIdx.x; i < 256u; i += blockDim.x) {
    const uint32_t n = i >> 4;
    const uint32_t v = i & 15u;
    bjc::F128 acc{0, 0};
    if (v & 1u) acc = bjc::f128_add(acc, s_eq_bit[4 * n + 0]);
    if (v & 2u) acc = bjc::f128_add(acc, s_eq_bit[4 * n + 1]);
    if (v & 4u) acc = bjc::f128_add(acc, s_eq_bit[4 * n + 2]);
    if (v & 8u) acc = bjc::f128_add(acc, s_eq_bit[4 * n + 3]);
    s_nibble[i] = acc;
  }
  __syncthreads();

  bjc::F128ProductSum<bjc::F128> acc;
  bool bad = false;
  for (uint64_t g = global_thread(); g < a.live; g += grid_stride()) {
    uint32_t cycle = 0;
    uint32_t bases[3] = {0, 0, 0};
    if (!bjc::bigint_ports::validate_header(a.headers, static_cast<uint32_t>(g), a.ports, a.words,
                                            a.log_t, a.address_bits, a.expected_flavour, &cycle,
                                            bases)) {
      bad = true;
      continue;
    }
    const bjc::F128 eq_link = eval_split_eq(a.split_eq, a.record_bits, static_cast<uint32_t>(g), zero);
    bjc::F128ProductSum<bjc::F128> addr_sum;
    for (uint32_t p = 0; p < a.ports; ++p) {
      const uint64_t byte_addr = a.lowest_address + 8ull * uint64_t(bases[p]);
      const bjc::F128 lifted = lift_nibble(s_nibble, byte_addr);
      addr_sum.add(a.reg_alphas[p], lifted, zero);
    }
    acc.add(eq_link, addr_sum.reduce(), zero);
  }
  if (bad) dev_latch(a.fault);
  bjc::F128 vals[1] = {acc.reduce()};
  reduce_128<1>(vals);
  if (threadIdx.x == 0) a.partials[blockIdx.x] = vals[0];
}

__global__ void z_link_reduce_kernel(BigintZLinkArgs a) {
  if (block_faulted(a.fault)) {
    if (threadIdx.x == 0) *a.out = {0, 0};
    return;
  }
  bjc::F128 sum{0, 0};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += blockDim.x) {
    sum = bjc::f128_add(sum, a.partials[b]);
  }
  bjc::F128 vals[1] = {sum};
  reduce_128<1>(vals);
  if (threadIdx.x == 0) *a.out = vals[0];
}

// ---------------------------------------------------------------------------
// 2. Setup + Header Validation
// ---------------------------------------------------------------------------

__global__ void setup_kernel(BigintCyclesSetupArgs a, uint64_t zero) {
  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  bjc::F128* split_eq = ptr_rw<bjc::F128>(a.split_eq);
  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    fault[0] = 0u;
    fault[1] = 0u;
    const bjc::F128 alpha_adv = config[0];
    const bjc::F128 alpha_imm = config[1];
    const bjc::F128 beta_cyc =
        a.cyc_coeff_draw != 0 ? *ptr_ro<bjc::F128>(a.cyc_coeff_draw) : bjc::F128{0, 0};
    bjc::F128* tcache = partials + term_cache_offset(a.num_classes);
    bjc::F128* kscal = partials + k_scalars_offset(a.num_classes);
    for (uint32_t c = 0; c < a.num_classes; ++c) {
      tcache[3 * c + 0] = {0, 0};
      tcache[3 * c + 1] = {0, 0};
      tcache[3 * c + 2] = {0, 0};
      const ClassDesc d = read_class_desc(config, c);
      const bjc::F128 beta_link =
          (d.has_link != 0 && a.link_coeff_draws[c] != 0)
              ? *ptr_ro<bjc::F128>(a.link_coeff_draws[c])
              : bjc::F128{0, 0};
      kscal[6 * c + 0] = d.has_link ? bjc::f128_mul(beta_link, d.alpha_inc, zero) : bjc::F128{0, 0};
      kscal[6 * c + 1] = d.has_link ? bjc::f128_mul(beta_link, d.alpha_rs1, zero) : bjc::F128{0, 0};
      kscal[6 * c + 2] = d.has_link ? bjc::f128_mul(beta_link, d.alpha_rs2, zero) : bjc::F128{0, 0};
      kscal[6 * c + 3] = d.has_link ? bjc::f128_mul(beta_link, d.alpha_rd_pre, zero) : bjc::F128{0, 0};
      kscal[6 * c + 4] = bjc::f128_mul(beta_cyc, bjc::f128_mul(alpha_adv, d.s_adv, zero), zero);
      kscal[6 * c + 5] = bjc::f128_mul(beta_cyc, bjc::f128_mul(alpha_imm, d.s_imm, zero), zero);
    }
  }

  for (uint32_t c = 0; c < a.num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    if (d.live == 0) continue;
    const uint32_t lo_bits = d.record_bits / 2;
    const uint32_t hi_bits = d.record_bits - lo_bits;
    const uint32_t lo_len = 1u << lo_bits;
    const uint32_t total = lo_len + (1u << hi_bits);
    const bjc::F128* tau_pt = config + d.tau_off;
    const bjc::F128* link_pt = config + d.r_link_off;
    for (uint64_t i = global_thread(); i < total; i += grid_stride()) {
      const bool high = i >= lo_len;
      const uint32_t idx = static_cast<uint32_t>(high ? i - lo_len : i);
      const uint32_t start = high ? lo_bits : 0u;
      const uint32_t bits = high ? hi_bits : lo_bits;
      split_eq[d.eq_tau_off + i] = eval_point_half(tau_pt, start, bits, idx, zero);
      if (d.has_link != 0) {
        split_eq[d.eq_link_off + i] = eval_point_half(link_pt, start, bits, idx, zero);
      }
    }
  }
}

__global__ void validate_kernel(BigintCyclesValidateArgs a) {
  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (dev_faulted(fault)) return;
  bool bad = false;
  for (uint64_t idx = global_thread(); idx < a.total_live; idx += grid_stride()) {
    ClassDesc d{};
    const uint32_t c = locate_class(config, a.num_classes, static_cast<uint32_t>(idx), &d);
    if (c >= a.num_classes || !d.headers) {
      bad = true;
      continue;
    }
    const uint32_t g = static_cast<uint32_t>(idx) - d.class_offset;
    uint32_t cycle = 0;
    uint32_t bases[3] = {0, 0, 0};
    if (!bjc::bigint_ports::validate_header(d.headers, g, d.ports, d.words, a.log_t,
                                            a.address_bits, d.expected_flavour, &cycle, bases)) {
      bad = true;
      continue;
    }
    if (g > 0) {
      const uint32_t prev = d.headers[uint64_t(g - 1) * 4ull] & 0x03ffffffu;
      if (cycle <= prev) {
        bad = true;
      }
    }
  }
  if (bad) dev_latch(fault);
}

// ---------------------------------------------------------------------------
// 3. Direct Sparse Leader-Scan Round Kernel (rounds 0..min(log_t, 4))
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kRoundThreads)
sparse_round_kernel(BigintCyclesSparseArgs a, uint64_t zero) {
  __shared__ bjc::F128 s_nibble[256];
  __shared__ bjc::F128 s_eq_round[1u << kDenseRound];

  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) {
    if (threadIdx.x == 0) {
      partials[uint64_t(blockIdx.x) * 3ull + 0] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 1] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 2] = {0, 0};
    }
    return;
  }

  stage_nibble_from_image(s_nibble, a.trace.image, a.trace.image_bytes);
  const uint32_t half_width = 1u << a.round;
  if (threadIdx.x < half_width) {
    bjc::F128 w{1, 0};
    const bjc::F128 one{1, 0};
    for (uint32_t bit = 0; bit < a.round; ++bit) {
      const bjc::F128 r = *ptr_ro<bjc::F128>(a.draws[bit]);
      w = bjc::f128_mul(w, ((threadIdx.x >> bit) & 1u) ? r : bjc::f128_add(r, one), zero);
    }
    s_eq_round[threadIdx.x] = w;
  }
  __syncthreads();

  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  const bjc::F128* split_eq = ptr_ro<bjc::F128>(a.split_eq);
  const bjc::F128* kscal = partials + k_scalars_offset(a.num_classes);
  const uint32_t shift = a.round + 1u;
  const uint32_t low_mask = half_width - 1u;

  bjc::F128ProductSum<bjc::F128> acc_q0, acc_q1, acc_c2;
  for (uint64_t idx = global_thread(); idx < a.total_live; idx += grid_stride()) {
    ClassDesc d{};
    const uint32_t c = locate_class(config, a.num_classes, static_cast<uint32_t>(idx), &d);
    if (c >= a.num_classes || !d.headers) continue;
    const uint32_t g = static_cast<uint32_t>(idx) - d.class_offset;
    const uint32_t cycle = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
    if (uint64_t(cycle) >= a.trace.cycles) {
      dev_latch(fault);
      continue;
    }
    const uint32_t p = cycle >> shift;
    if (g > 0) {
      const uint32_t prev_p = (d.headers[uint64_t(g - 1) * 4ull] & 0x03ffffffu) >> shift;
      if (prev_p == p) continue;
    }

    // Complete contiguous run walk for `(class c, pair-block p)`.
    bjc::F128 w_link_0{0, 0}, w_link_1{0, 0};
    bjc::F128 w_tau_0{0, 0}, w_tau_1{0, 0};
    for (uint32_t g2 = g; g2 < d.live; ++g2) {
      const uint32_t cyc2 = d.headers[uint64_t(g2) * 4ull] & 0x03ffffffu;
      if (uint64_t(cyc2) >= a.trace.cycles) {
        dev_latch(fault);
        break;
      }
      if ((cyc2 >> shift) != p) break;
      const bjc::F128 eq_r = s_eq_round[cyc2 & low_mask];
      const uint32_t half = (cyc2 >> a.round) & 1u;
      const bjc::F128 wt =
          bjc::f128_mul(eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, g2, zero), eq_r, zero);
      if (half == 0) {
        w_tau_0 = bjc::f128_add(w_tau_0, wt);
      } else {
        w_tau_1 = bjc::f128_add(w_tau_1, wt);
      }
      if (d.has_link != 0) {
        const bjc::F128 wl =
            bjc::f128_mul(eval_split_eq(split_eq + d.eq_link_off, d.record_bits, g2, zero), eq_r, zero);
        if (half == 0) {
          w_link_0 = bjc::f128_add(w_link_0, wl);
        } else {
          w_link_1 = bjc::f128_add(w_link_1, wl);
        }
      }
    }

    bjc::F128 s_half[2][kNumSources];
    for (uint32_t h = 0; h < 2; ++h) {
      const uint64_t half_start = uint64_t(2u * p + h) << a.round;
      if (half_start >= a.trace.prefix) {
        load_trace_sources(a.trace, s_nibble, a.trace.prefix, s_half[h]);
      } else if (a.round == 0) {
        load_trace_sources(a.trace, s_nibble, half_start, s_half[h]);
      } else {
        bjc::F128ProductSum<bjc::F128> sum_s[kNumSources];
        for (uint32_t u = 0; u < half_width; ++u) {
          bjc::F128 src[kNumSources];
          load_trace_sources(a.trace, s_nibble, half_start + u, src);
          const bjc::F128 er = s_eq_round[u];
#pragma unroll
          for (int s = 0; s < int(kNumSources); ++s) {
            if (src[s].lo != 0ull || src[s].hi != 0ull) {
              sum_s[s].add(src[s], er, zero);
            }
          }
        }
#pragma unroll
        for (int s = 0; s < int(kNumSources); ++s) s_half[h][s] = sum_s[s].reduce();
      }
    }

    const bjc::F128* kc = kscal + 6 * c;
    bjc::F128 l0{0, 0}, l1{0, 0};
    if (d.has_link != 0) {
      bjc::F128ProductSum<bjc::F128> pl0, pl1;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (kc[s].lo != 0ull || kc[s].hi != 0ull) {
          pl0.add(kc[s], s_half[0][s], zero);
          pl1.add(kc[s], s_half[1][s], zero);
        }
      }
      l0 = pl0.reduce();
      l1 = pl1.reduce();
      acc_q0.add(w_link_0, l0, zero);
      acc_q1.add(w_link_1, l1, zero);
      acc_c2.add(bjc::f128_add(w_link_0, w_link_1), bjc::f128_add(l0, l1), zero);
    }
    bjc::F128ProductSum<bjc::F128> pm0, pm1;
    pm0.add(kc[4], s_half[0][4], zero);
    pm0.add(kc[5], s_half[0][5], zero);
    pm1.add(kc[4], s_half[1][4], zero);
    pm1.add(kc[5], s_half[1][5], zero);
    const bjc::F128 m0 = pm0.reduce();
    const bjc::F128 m1 = pm1.reduce();
    acc_q0.add(w_tau_0, m0, zero);
    acc_q1.add(w_tau_1, m1, zero);
    acc_c2.add(bjc::f128_add(w_tau_0, w_tau_1), bjc::f128_add(m0, m1), zero);
  }

  bjc::F128 vals[3] = {acc_q0.reduce(), acc_q1.reduce(), acc_c2.reduce()};
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    partials[uint64_t(blockIdx.x) * 3ull + 0] = vals[0];
    partials[uint64_t(blockIdx.x) * 3ull + 1] = vals[1];
    partials[uint64_t(blockIdx.x) * 3ull + 2] = vals[2];
  }
}

__global__ void finish_kernel(BigintCyclesFinishArgs a) {
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) return;
  const bjc::F128* partials = ptr_ro<bjc::F128>(a.partials);
  bjc::F128 vals[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += blockDim.x) {
    vals[0] = bjc::f128_add(vals[0], partials[uint64_t(b) * 3ull + 0]);
    vals[1] = bjc::f128_add(vals[1], partials[uint64_t(b) * 3ull + 1]);
    vals[2] = bjc::f128_add(vals[2], partials[uint64_t(b) * 3ull + 2]);
  }
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    const bjc::F128 c0 = vals[0];
    const bjc::F128 c2 = vals[2];
    const bjc::F128 c1 = bjc::f128_add(bjc::f128_add(vals[0], vals[1]), vals[2]);
    bjc::F128* out = ptr_rw<bjc::F128>(a.out);
    out[0] = bjc::f128_add(out[0], c0);
    out[1] = bjc::f128_add(out[1], c2);
    out[5] = bjc::f128_add(out[5], c1);
  }
}

// ---------------------------------------------------------------------------
// 4. Round 4 Dense Switch: Zero Weights -> Scatter Weights -> Materialize + Round 4
// ---------------------------------------------------------------------------

__global__ void zero_weights_kernel(BigintCyclesZeroArgs a) {
  bjc::F128* dst = ptr_rw<bjc::F128>(a.bank) + uint64_t(kNumSources) * a.stride;
  const uint64_t total = uint64_t(kNumSources) * a.stride;
  for (uint64_t i = global_thread(); i < total; i += grid_stride()) {
    dst[i] = {0, 0};
  }
}

__global__ void __launch_bounds__(kRoundThreads)
scatter_weights_kernel(BigintCyclesScatterArgs a, uint64_t zero) {
  __shared__ bjc::F128 s_eq_round[1u << kDenseRound];
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) return;

  constexpr uint32_t width = 1u << kDenseRound;
  if (threadIdx.x < width) {
    bjc::F128 w{1, 0};
    const bjc::F128 one{1, 0};
    for (uint32_t bit = 0; bit < kDenseRound; ++bit) {
      const bjc::F128 r = *ptr_ro<bjc::F128>(a.draws[bit]);
      w = bjc::f128_mul(w, ((threadIdx.x >> bit) & 1u) ? r : bjc::f128_add(r, one), zero);
    }
    s_eq_round[threadIdx.x] = w;
  }
  __syncthreads();

  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  const bjc::F128* split_eq = ptr_ro<bjc::F128>(a.split_eq);
  const bjc::F128* kscal = ptr_ro<bjc::F128>(a.partials) + k_scalars_offset(a.num_classes);
  bjc::F128* bank = ptr_rw<bjc::F128>(a.bank);
  const uint64_t max_cycle = uint64_t(1) << a.log_t;

  for (uint64_t idx = global_thread(); idx < a.total_live; idx += grid_stride()) {
    ClassDesc d{};
    const uint32_t c = locate_class(config, a.num_classes, static_cast<uint32_t>(idx), &d);
    if (c >= a.num_classes || !d.headers) continue;
    const uint32_t g = static_cast<uint32_t>(idx) - d.class_offset;
    const uint32_t cycle = d.headers[uint64_t(g) * 4ull] & 0x03ffffffu;
    if (uint64_t(cycle) >= max_cycle) {
      dev_latch(fault);
      continue;
    }
    const uint64_t j = uint64_t(cycle) >> kDenseRound;
    const bjc::F128 eq_r = s_eq_round[cycle & (width - 1u)];
    const bjc::F128* kc = kscal + 6 * c;
    const bjc::F128 wt =
        bjc::f128_mul(eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, g, zero), eq_r, zero);
    if (d.has_link != 0) {
      const bjc::F128 wl =
          bjc::f128_mul(eval_split_eq(split_eq + d.eq_link_off, d.record_bits, g, zero), eq_r, zero);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (kc[s].lo != 0ull || kc[s].hi != 0ull) {
          atomic_xor_f128(bank + uint64_t(kNumSources + s) * a.stride + j,
                          bjc::f128_mul(kc[s], wl, zero));
        }
      }
    }
    for (int s = 4; s < 6; ++s) {
      if (kc[s].lo != 0ull || kc[s].hi != 0ull) {
        atomic_xor_f128(bank + uint64_t(kNumSources + s) * a.stride + j,
                        bjc::f128_mul(kc[s], wt, zero));
      }
    }
  }
}

__device__ __forceinline__ bjc::F128 ld_f128_cs(const bjc::F128* p) {
  uint64_t lo, hi;
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ bjc::F128 ld_f128_nc(const bjc::F128* p) {
  uint64_t lo, hi;
  asm("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ void st_f128_cs(bjc::F128* p, bjc::F128 v) {
  asm volatile("st.global.cs.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(v.lo), "l"(v.hi) : "memory");
}

__device__ __forceinline__ ulonglong2 ld_u64x2_cs(const uint64_t* p) {
  uint64_t a, b;
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p));
  return {a, b};
}

__device__ __forceinline__ uint2 ld_u32x2_cs(const uint32_t* p) {
  uint32_t a, b;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "l"(p));
  return {a, b};
}

__device__ __forceinline__ bjc::F128 lift_nibble_16(const bjc::F128Lanes<16>* s_nibble,
                                                    uint64_t word) {
  uint64_t lo = 0, hi = 0;
  if (uint32_t w0 = static_cast<uint32_t>(word)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const bjc::F128Lanes<16> e = s_nibble[16 * n + ((w0 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  if (uint32_t w1 = static_cast<uint32_t>(word >> 32)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const bjc::F128Lanes<16> e = s_nibble[128 + 16 * n + ((w1 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  return {lo, hi};
}

// Each warp tiles 16 pairs (32 halves = 512 cycles), one source column at a time:
// 8 lanes own each 16-cycle half (2 cycles/lane via 128-bit streaming loads and
// one F128ProductSum), flushing 32 halves coalesced and pairing weights in parallel.
__global__ void __launch_bounds__(kRoundThreads)
materialize_round_kernel(const __grid_constant__ BigintCyclesMaterializeArgs a, uint64_t zero) {
  __shared__ bjc::F128Lanes<16> s_nibble[256];
  __shared__ bjc::F128 s_eq_round[1u << kDenseRound];
  __shared__ bjc::F128 s_suffix[kNumSources];

  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) {
    if (threadIdx.x == 0) {
      partials[uint64_t(blockIdx.x) * 3ull + 0] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 1] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 2] = {0, 0};
    }
    return;
  }

  const bjc::F128* img = ptr_ro<bjc::F128>(a.trace.image);
  for (unsigned i = threadIdx.x; i < 256u; i += blockDim.x) {
    const unsigned b = i >> 5;
    const unsigned hi = (i >> 4) & 1u;
    const unsigned v = i & 15u;
    const bjc::F128 e =
        ld_f128_nc(img + a.trace.image_bytes + uint64_t(b) * 256ull + (hi ? (v << 4) : v));
    s_nibble[i] = {e.lo, e.hi};
  }
  constexpr uint32_t width = 1u << kDenseRound;
  if (threadIdx.x < width) {
    bjc::F128 w{1, 0};
    const bjc::F128 one{1, 0};
    for (uint32_t bit = 0; bit < kDenseRound; ++bit) {
      const bjc::F128 r = *ptr_ro<bjc::F128>(a.draws[bit]);
      w = bjc::f128_mul(w, ((threadIdx.x >> bit) & 1u) ? r : bjc::f128_add(r, one), zero);
    }
    s_eq_round[threadIdx.x] = w;
  }
  __syncthreads();

  if (a.trace.prefix < a.trace.cycles) {
    if (threadIdx.x == 0) {
      for (int w = 0; w < 4; ++w) {
        const uint64_t word = ptr_ro<uint64_t>(a.trace.words[w])[a.trace.prefix];
        s_suffix[w] = lift_nibble_16(s_nibble, word);
      }
      const uint32_t row = ptr_ro<uint32_t>(a.trace.index)[a.trace.prefix];
      if (uint64_t(row) < a.trace.row_count) {
        const uint64_t base = a.trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;
        s_suffix[4] = ((img[base + 4].hi & 2ull) != 0ull) ? bjc::F128{1, 0} : bjc::F128{0, 0};
        s_suffix[5] = img[base + 0];
      } else {
        s_suffix[4] = {0, 0};
        s_suffix[5] = {0, 0};
      }
    }
    __syncthreads();
  }

  bjc::F128* bank = ptr_rw<bjc::F128>(a.bank);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned group = lane >> 3;
  const unsigned k = lane & 7u;
  const int group_leader = int(group << 3);
  const int pull_src = int((lane & 3u) << 3);
  const bjc::F128 eq_even = s_eq_round[2u * k];
  const bjc::F128 eq_odd = s_eq_round[2u * k + 1u];
  const uint64_t total_tiles = (a.stride + 31ull) >> 5;
  const uint64_t warps_per_grid = uint64_t(gridDim.x) * 4ull;

  bjc::F128 sum_q0{0, 0}, sum_q1{0, 0}, sum_c2{0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * 4ull + warp; tile < total_tiles;
       tile += warps_per_grid) {
    const uint64_t base_half = tile << 5;
    const uint64_t base_cycle = base_half << kDenseRound;
    const bool valid_out = (base_half + lane) < a.stride;

    auto flush_and_accum = [&](int s, bjc::F128 s_out) {
      if (valid_out) {
        st_f128_cs(bank + uint64_t(s) * a.stride + base_half + lane, s_out);
      }
      const bjc::F128 w_mine =
          valid_out ? ld_f128_cs(bank + uint64_t(kNumSources + s) * a.stride + base_half + lane)
                    : bjc::F128{0, 0};
      if (__any_sync(0xffffffffu, (w_mine.lo | w_mine.hi) != 0ull)) {
        const bjc::F128 s_other = bjc::shuffle_xor(s_out, 1);
        const bjc::F128 w_other = bjc::shuffle_xor(w_mine, 1);
        if ((lane & 1u) == 0u) {
          if ((w_mine.lo | w_mine.hi) != 0ull && (s_out.lo | s_out.hi) != 0ull) {
            sum_q0 = bjc::f128_add(sum_q0, bjc::f128_mul(w_mine, s_out, zero));
          }
          if ((w_other.lo | w_other.hi) != 0ull && (s_other.lo | s_other.hi) != 0ull) {
            sum_q1 = bjc::f128_add(sum_q1, bjc::f128_mul(w_other, s_other, zero));
          }
          const bjc::F128 dw = bjc::f128_add(w_mine, w_other);
          const bjc::F128 ds = bjc::f128_add(s_out, s_other);
          if ((dw.lo | dw.hi) != 0ull && (ds.lo | ds.hi) != 0ull) {
            sum_c2 = bjc::f128_add(sum_c2, bjc::f128_mul(dw, ds, zero));
          }
        }
      }
    };

    if (base_cycle >= a.trace.prefix) {
#pragma unroll
      for (int s = 0; s < int(kNumSources); ++s) {
        flush_and_accum(s, s_suffix[s]);
      }
      continue;
    }

    const bool full_prefix =
        (base_cycle + 512ull <= a.trace.prefix) && (base_half + 32ull <= a.stride);

    for (int w = 0; w < 4; ++w) {
      const uint64_t* wptr = ptr_ro<uint64_t>(a.trace.words[w]);
      bjc::F128 s_out{0, 0};
#pragma unroll 1
      for (uint32_t iter = 0; iter < 8u; ++iter) {
        if (!full_prefix && base_half + uint64_t(iter) * 4ull >= a.stride) break;
        const uint64_t h_abs = base_half + uint64_t(iter) * 4ull + group;
        const bool h_valid = full_prefix || (h_abs < a.stride);
        uint64_t w0 = 0ull, w1 = 0ull;
        if (h_valid) {
          const uint64_t c0 = (h_abs << kDenseRound) + uint64_t(2u * k);
          if (full_prefix) {
            const ulonglong2 pair_w = ld_u64x2_cs(wptr + c0);
            w0 = pair_w.x;
            w1 = pair_w.y;
          } else {
            const uint64_t p0 = c0 < a.trace.prefix ? c0 : a.trace.prefix;
            const uint64_t p1 = (c0 + 1ull) < a.trace.prefix ? (c0 + 1ull) : a.trace.prefix;
            w0 = wptr[p0];
            w1 = wptr[p1];
          }
        }
        const uint64_t ref_w = __shfl_sync(0xffffffffu, w0, group_leader);
        const bool same_lane = (w0 == ref_w) && (w1 == ref_w);
        const unsigned diff_mask = __ballot_sync(0xffffffffu, !same_lane);
        const bool half_const = ((diff_mask >> group_leader) & 0xffu) == 0u;
        bjc::F128 v{0, 0};
        if (__all_sync(0xffffffffu, half_const)) {
          if (k == 0u && h_valid && ref_w != 0ull) {
            v = lift_nibble_16(s_nibble, ref_w);
          }
        } else {
          if (half_const) {
            if (k == 0u && h_valid && ref_w != 0ull) {
              v = lift_nibble_16(s_nibble, ref_w);
            }
          } else if (h_valid) {
            bjc::F128ProductSum<bjc::F128> acc;
            if (w0 != 0ull) acc.add(lift_nibble_16(s_nibble, w0), eq_even, zero);
            if (w1 != 0ull) acc.add(lift_nibble_16(s_nibble, w1), eq_odd, zero);
            v = acc.reduce();
          }
          v = bjc::f128_add(v, bjc::shuffle_xor(v, 4));
          v = bjc::f128_add(v, bjc::shuffle_xor(v, 2));
          v = bjc::f128_add(v, bjc::shuffle_xor(v, 1));
        }
        const bjc::F128 pulled = shuffle_lane(v, pull_src);
        if ((lane >> 2) == iter) s_out = pulled;
      }
      flush_and_accum(w, s_out);
    }

    const uint32_t* idx_ptr = ptr_ro<uint32_t>(a.trace.index);
    bjc::F128 s_adv{0, 0}, s_imm{0, 0};
#pragma unroll 1
    for (uint32_t iter = 0; iter < 8u; ++iter) {
      if (!full_prefix && base_half + uint64_t(iter) * 4ull >= a.stride) break;
      const uint64_t h_abs = base_half + uint64_t(iter) * 4ull + group;
      const bool h_valid = full_prefix || (h_abs < a.stride);
      uint32_t r0 = 0u, r1 = 0u;
      if (h_valid) {
        const uint64_t c0 = (h_abs << kDenseRound) + uint64_t(2u * k);
        if (full_prefix) {
          const uint2 pair_r = ld_u32x2_cs(idx_ptr + c0);
          r0 = pair_r.x;
          r1 = pair_r.y;
        } else {
          const uint64_t p0 = c0 < a.trace.prefix ? c0 : a.trace.prefix;
          const uint64_t p1 = (c0 + 1ull) < a.trace.prefix ? (c0 + 1ull) : a.trace.prefix;
          r0 = idx_ptr[p0];
          r1 = idx_ptr[p1];
        }
      }
      bjc::F128 a_v{0, 0};
      bjc::F128 imm0{0, 0}, imm1{0, 0};
      bool adv0 = false;
      if (h_valid && uint64_t(r0) < a.trace.row_count) {
        const uint64_t b0 = a.trace.image_endpoints + 1ull + uint64_t(r0) * kEndpointRowStride;
        adv0 = (ld_f128_nc(img + b0 + 4).hi & 2ull) != 0ull;
        if (adv0) a_v = eq_even;
        imm0 = ld_f128_nc(img + b0);
      }
      if (h_valid && r1 == r0) {
        if (adv0) a_v = bjc::f128_add(a_v, eq_odd);
        imm1 = imm0;
      } else if (h_valid && uint64_t(r1) < a.trace.row_count) {
        const uint64_t b1 = a.trace.image_endpoints + 1ull + uint64_t(r1) * kEndpointRowStride;
        if ((ld_f128_nc(img + b1 + 4).hi & 2ull) != 0ull) a_v = bjc::f128_add(a_v, eq_odd);
        imm1 = ld_f128_nc(img + b1);
      }
      if (__any_sync(0xffffffffu, (a_v.lo | a_v.hi) != 0ull)) {
        a_v = bjc::f128_add(a_v, bjc::shuffle_xor(a_v, 4));
        a_v = bjc::f128_add(a_v, bjc::shuffle_xor(a_v, 2));
        a_v = bjc::f128_add(a_v, bjc::shuffle_xor(a_v, 1));
        const bjc::F128 pulled_a = shuffle_lane(a_v, pull_src);
        if ((lane >> 2) == iter) s_adv = pulled_a;
      }
      const bjc::F128 ref_i = shuffle_lane(imm0, group_leader);
      const bool same_i = (imm0.lo == ref_i.lo) && (imm0.hi == ref_i.hi) &&
                          (imm1.lo == ref_i.lo) && (imm1.hi == ref_i.hi);
      const unsigned diff_i = __ballot_sync(0xffffffffu, !same_i);
      const bool imm_const = ((diff_i >> group_leader) & 0xffu) == 0u;
      bjc::F128 i_v{0, 0};
      if (__all_sync(0xffffffffu, imm_const)) {
        if (k == 0u) i_v = ref_i;
      } else {
        if (imm_const) {
          if (k == 0u) i_v = ref_i;
        } else {
          bjc::F128ProductSum<bjc::F128> acc;
          if ((imm0.lo | imm0.hi) != 0ull) acc.add(imm0, eq_even, zero);
          if ((imm1.lo | imm1.hi) != 0ull) acc.add(imm1, eq_odd, zero);
          i_v = acc.reduce();
        }
        i_v = bjc::f128_add(i_v, bjc::shuffle_xor(i_v, 4));
        i_v = bjc::f128_add(i_v, bjc::shuffle_xor(i_v, 2));
        i_v = bjc::f128_add(i_v, bjc::shuffle_xor(i_v, 1));
      }
      const bjc::F128 pulled_i = shuffle_lane(i_v, pull_src);
      if ((lane >> 2) == iter) s_imm = pulled_i;
    }
    flush_and_accum(4, s_adv);
    flush_and_accum(5, s_imm);
  }

  bjc::F128 vals[3] = {sum_q0, sum_q1, sum_c2};
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    partials[uint64_t(blockIdx.x) * 3ull + 0] = vals[0];
    partials[uint64_t(blockIdx.x) * 3ull + 1] = vals[1];
    partials[uint64_t(blockIdx.x) * 3ull + 2] = vals[2];
  }
}

// ---------------------------------------------------------------------------
// 5. Dense Tail Rounds (rounds 5..log_t - 1, fused bind + degree-2 round eval)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kRoundThreads)
dense_round_kernel(BigintCyclesDenseArgs a, uint64_t zero) {
  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) {
    if (threadIdx.x == 0) {
      partials[uint64_t(blockIdx.x) * 3ull + 0] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 1] = {0, 0};
      partials[uint64_t(blockIdx.x) * 3ull + 2] = {0, 0};
    }
    return;
  }

  const bjc::F128* rbank = ptr_ro<bjc::F128>(a.read_bank);
  bjc::F128* wbank = ptr_rw<bjc::F128>(a.write_bank);
  const bjc::F128 r = *ptr_ro<bjc::F128>(a.challenge);

  bjc::F128ProductSum<bjc::F128> acc_q0, acc_q1, acc_c2;
  for (uint64_t p = global_thread(); p < a.pairs; p += grid_stride()) {
    const uint64_t j0 = 2ull * p;
    const uint64_t j1 = j0 + 1ull;
    const uint64_t r0 = 4ull * p;
#pragma unroll
    for (int s = 0; s < int(kNumSources); ++s) {
      const bjc::F128* rs = rbank + uint64_t(s) * a.read_stride;
      const bjc::F128* rw = rbank + uint64_t(kNumSources + s) * a.read_stride;
      bjc::F128* ws = wbank + uint64_t(s) * a.write_stride;
      bjc::F128* ww = wbank + uint64_t(kNumSources + s) * a.write_stride;

      const bjc::F128 s0 =
          bjc::f128_add(rs[r0 + 0], bjc::f128_mul(r, bjc::f128_add(rs[r0 + 0], rs[r0 + 1]), zero));
      const bjc::F128 s1 =
          bjc::f128_add(rs[r0 + 2], bjc::f128_mul(r, bjc::f128_add(rs[r0 + 2], rs[r0 + 3]), zero));
      const bjc::F128 w0 =
          bjc::f128_add(rw[r0 + 0], bjc::f128_mul(r, bjc::f128_add(rw[r0 + 0], rw[r0 + 1]), zero));
      const bjc::F128 w1 =
          bjc::f128_add(rw[r0 + 2], bjc::f128_mul(r, bjc::f128_add(rw[r0 + 2], rw[r0 + 3]), zero));
      ws[j0] = s0;
      ws[j1] = s1;
      ww[j0] = w0;
      ww[j1] = w1;
      acc_q0.add(w0, s0, zero);
      acc_q1.add(w1, s1, zero);
      acc_c2.add(bjc::f128_add(w0, w1), bjc::f128_add(s0, s1), zero);
    }
  }

  bjc::F128 vals[3] = {acc_q0.reduce(), acc_q1.reduce(), acc_c2.reduce()};
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    partials[uint64_t(blockIdx.x) * 3ull + 0] = vals[0];
    partials[uint64_t(blockIdx.x) * 3ull + 1] = vals[1];
    partials[uint64_t(blockIdx.x) * 3ull + 2] = vals[2];
  }
}

// ---------------------------------------------------------------------------
// 6. Terminal Sparse Evaluation + Wire Copy
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kRoundThreads)
terminal_sparse_kernel(BigintCyclesTerminalArgs a, uint64_t zero) {
  const uint32_t c = blockIdx.y;
  if (c >= a.num_classes) return;
  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  bjc::F128* out_p = partials + term_partials_offset() +
                     (uint64_t(c) * a.blocks + uint64_t(blockIdx.x)) * 3ull;
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) {
    if (threadIdx.x == 0) {
      out_p[0] = {0, 0};
      out_p[1] = {0, 0};
      out_p[2] = {0, 0};
    }
    return;
  }

  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  const ClassDesc d = read_class_desc(config, c);
  if (d.live == 0 || !d.headers) {
    if (threadIdx.x == 0) {
      out_p[0] = {0, 0};
      out_p[1] = {0, 0};
      out_p[2] = {0, 0};
    }
    return;
  }

  const bjc::F128* split_eq = ptr_ro<bjc::F128>(a.split_eq);
  const bjc::F128* eq3_base = ptr_ro<bjc::F128>(a.endpoint) + kScannedFields;
  const uint32_t lo_bits = a.log_t / 2;
  const uint32_t lo_len = 1u << lo_bits;
  const uint32_t lo_mask = lo_len - 1u;
  const uint64_t max_cycle = uint64_t(1) << a.log_t;

  bjc::F128ProductSum<bjc::F128> acc_w, acc_e;
  bjc::F128 acc_cov{0, 0};
  const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t g = tid; g < d.live; g += stride) {
    const uint32_t cycle = d.headers[g * 4ull] & 0x03ffffffu;
    if (uint64_t(cycle) >= max_cycle) {
      dev_latch(fault);
      continue;
    }
    const bjc::F128 eq3 =
        bjc::f128_mul(eq3_base[cycle & lo_mask], eq3_base[lo_len + (cycle >> lo_bits)], zero);
    acc_cov = bjc::f128_add(acc_cov, eq3);
    const bjc::F128 et = eval_split_eq(split_eq + d.eq_tau_off, d.record_bits, static_cast<uint32_t>(g), zero);
    acc_e.add(et, eq3, zero);
    if (d.has_link != 0) {
      const bjc::F128 el =
          eval_split_eq(split_eq + d.eq_link_off, d.record_bits, static_cast<uint32_t>(g), zero);
      acc_w.add(el, eq3, zero);
    }
  }
  bjc::F128 vals[3] = {acc_w.reduce(), acc_e.reduce(), acc_cov};
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    out_p[0] = vals[0];
    out_p[1] = vals[1];
    out_p[2] = vals[2];
  }
}

__global__ void terminal_reduce_kernel(BigintCyclesTerminalArgs a) {
  const uint32_t c = blockIdx.x;
  if (c >= a.num_classes) return;
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  if (block_faulted(fault)) return;
  bjc::F128* partials = ptr_rw<bjc::F128>(a.partials);
  const bjc::F128* in_p = partials + term_partials_offset() + uint64_t(c) * a.blocks * 3ull;
  bjc::F128 vals[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += blockDim.x) {
    vals[0] = bjc::f128_add(vals[0], in_p[uint64_t(b) * 3ull + 0]);
    vals[1] = bjc::f128_add(vals[1], in_p[uint64_t(b) * 3ull + 1]);
    vals[2] = bjc::f128_add(vals[2], in_p[uint64_t(b) * 3ull + 2]);
  }
  reduce_128<3>(vals);
  if (threadIdx.x == 0) {
    bjc::F128* tcache = partials + term_cache_offset(a.num_classes);
    tcache[3 * c + 0] = vals[0];
    tcache[3 * c + 1] = vals[1];
    tcache[3 * c + 2] = vals[2];
  }
}

__global__ void terminal_copy_kernel(BigintCyclesCopyArgs a, uint64_t zero) {
  bjc::F128* out = ptr_rw<bjc::F128>(a.out);
  uint32_t* fault = ptr_rw<uint32_t>(a.fault);
  const bool bad = dev_faulted(fault);
  const bjc::F128* config = ptr_ro<bjc::F128>(a.config);
  const bjc::F128* ep = ptr_ro<bjc::F128>(a.endpoint);
  const bjc::F128* tcache = ptr_ro<bjc::F128>(a.partials) + term_cache_offset(a.num_classes);

  for (uint32_t i = threadIdx.x; i < a.len; i += blockDim.x) {
    if (bad) {
      out[a.offset + i] = {0, 0};
      continue;
    }
    const uint32_t slot = a.first + i;
    bjc::F128 val{0, 0};
    if (a.role == 0) {
      if (a.class_idx >= a.num_classes) {
        dev_latch(fault);
        out[a.offset + i] = {0, 0};
        continue;
      }
      const ClassDesc d = read_class_desc(config, a.class_idx);
      if (slot == 0) {
        val = tcache[3 * a.class_idx + 0];
      } else if (slot == 1) {
        val = ep[kEndpointWordInc];
      } else {
        val = ep[reg_endpoint_index(d.reg_mask, slot - 2)];
      }
    } else {
      const uint32_t C = a.num_classes;
      if (slot < C) {
        const ClassDesc d = read_class_desc(config, slot);
        val = bjc::f128_mul(d.s_adv, tcache[3 * slot + 1], zero);
      } else if (slot < 2u * C) {
        const uint32_t c = slot - C;
        const ClassDesc d = read_class_desc(config, c);
        val = bjc::f128_mul(d.s_imm, tcache[3 * c + 1], zero);
      } else if (slot == 2u * C) {
        val = ep[kEndpointWordInc];
      } else if (slot < 3u * C + 1u) {
        const uint32_t c = slot - (2u * C + 1u);
        val = tcache[3 * c + 2];
      }
    }
    out[a.offset + i] = val;
  }
}

}  // namespace bigint_cycles
}  // namespace bjg

using namespace bjc::bigint_cycles;

static inline unsigned grid_128(uint64_t work, uint32_t cap) {
  uint64_t b = (work + kRoundThreads - 1) / kRoundThreads;
  if (b == 0) b = 1;
  if (b > cap) b = cap;
  return static_cast<unsigned>(b);
}

extern "C" int bjg_bigint_z_link(const BigintZLinkArgs* args, void* stream) {
  if (!args || !args->out || !args->split_eq || !args->partials) {
    return int(cudaErrorInvalidValue);
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (args->live == 0) {
    const cudaError_t err = cudaMemsetAsync(args->out, 0, sizeof(bjc::F128), st);
    return int(err);
  }
  if (args->record_bits > bjc::bigint_ports::kMaxRecordBits) {
    return int(cudaErrorInvalidValue);
  }
  if (args->blocks == 0 || args->blocks > kMaxRoundBlocks) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t eq_len = split_eq_fields(args->record_bits);
  bjg::bigint_cycles::z_link_split_eq_kernel<<<grid_128(eq_len, kMaxRoundBlocks), kRoundThreads, 0,
                                               st>>>(*args, 0ull);
  int status = int(cudaGetLastError());
  if (status != 0) return status;
  bjg::bigint_cycles::z_link_scan_kernel<<<args->blocks, kRoundThreads, 0, st>>>(*args, 0ull);
  status = int(cudaGetLastError());
  if (status != 0) return status;
  bjg::bigint_cycles::z_link_reduce_kernel<<<1, kRoundThreads, 0, st>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_setup(const BigintCyclesSetupArgs* args, void* stream) {
  if (!args || args->num_classes == 0 || args->num_classes > kMaxBigintClasses) {
    return int(cudaErrorInvalidValue);
  }
  bjg::bigint_cycles::setup_kernel<<<16, kRoundThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      *args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_validate(const BigintCyclesValidateArgs* args, void* stream) {
  if (!args) return int(cudaErrorInvalidValue);
  if (args->total_live == 0) return int(cudaSuccess);
  const unsigned blocks = grid_128(args->total_live, kMaxRoundBlocks);
  bjg::bigint_cycles::validate_kernel<<<blocks, kRoundThreads, 0,
                                        static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_sparse_round(const BigintCyclesSparseArgs* args, void* stream) {
  if (!args || args->round >= kDenseRound) return int(cudaErrorInvalidValue);
  if (args->total_live == 0) return int(cudaSuccess);
  if (args->blocks == 0 || args->blocks > kMaxRoundBlocks) return int(cudaErrorInvalidValue);
  bjg::bigint_cycles::sparse_round_kernel<<<args->blocks, kRoundThreads, 0,
                                            static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_finish(const BigintCyclesFinishArgs* args, void* stream) {
  if (!args) return int(cudaErrorInvalidValue);
  if (args->blocks == 0) return int(cudaSuccess);
  bjg::bigint_cycles::finish_kernel<<<1, kRoundThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      *args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_zero_weights(const BigintCyclesZeroArgs* args, void* stream) {
  if (!args || args->stride == 0) return int(cudaErrorInvalidValue);
  const uint64_t total = uint64_t(kNumSources) * args->stride;
  const unsigned blocks = grid_128(total, kMaxRoundBlocks);
  bjg::bigint_cycles::zero_weights_kernel<<<blocks, kRoundThreads, 0,
                                            static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_scatter_weights(const BigintCyclesScatterArgs* args,
                                                 void* stream) {
  if (!args || args->stride == 0) return int(cudaErrorInvalidValue);
  if (args->total_live == 0) return int(cudaSuccess);
  const unsigned blocks = grid_128(args->total_live, kMaxRoundBlocks);
  bjg::bigint_cycles::scatter_weights_kernel<<<blocks, kRoundThreads, 0,
                                               static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_materialize_round(const BigintCyclesMaterializeArgs* args,
                                                   void* stream) {
  if (!args || args->stride < 2) return int(cudaErrorInvalidValue);
  if (args->blocks == 0 || args->blocks > kMaxRoundBlocks) return int(cudaErrorInvalidValue);
  bjg::bigint_cycles::materialize_round_kernel<<<args->blocks, kRoundThreads, 0,
                                                 static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_dense_round(const BigintCyclesDenseArgs* args, void* stream) {
  if (!args || args->pairs == 0) return int(cudaErrorInvalidValue);
  if (args->blocks == 0 || args->blocks > kMaxRoundBlocks) return int(cudaErrorInvalidValue);
  bjg::bigint_cycles::dense_round_kernel<<<args->blocks, kRoundThreads, 0,
                                           static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_terminal_sparse(const BigintCyclesTerminalArgs* args,
                                                 void* stream) {
  if (!args || args->num_classes == 0 || args->num_classes > kMaxBigintClasses) {
    return int(cudaErrorInvalidValue);
  }
  if (args->total_live == 0) return int(cudaSuccess);
  if (args->blocks == 0 || args->blocks > kTermBlocks) return int(cudaErrorInvalidValue);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  bjg::bigint_cycles::terminal_sparse_kernel<<<dim3(args->blocks, args->num_classes), kRoundThreads,
                                               0, st>>>(*args, 0ull);
  int status = int(cudaGetLastError());
  if (status != 0) return status;
  bjg::bigint_cycles::terminal_reduce_kernel<<<args->num_classes, kRoundThreads, 0, st>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_cycles_terminal_copy(const BigintCyclesCopyArgs* args, void* stream) {
  if (!args) return int(cudaErrorInvalidValue);
  if (args->len == 0) return int(cudaSuccess);
  bjg::bigint_cycles::terminal_copy_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      *args, 0ull);
  return int(cudaGetLastError());
}
