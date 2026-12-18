// CUDA device kernels for resident Xbigint bridge, committed indicators, and Bytecode sumcheck.

#include "launch.cuh"
#include "bigint/ports.cuh"

namespace bjg {
namespace bigint_ports {

using ArgsPrefix = bjc::bigint_ports::BigintPrefixArgs;
using ArgsRam = bjc::bigint_ports::BigintRamClaimsArgs;
using ArgsCommittedInd = bjc::bigint_ports::BigintCommittedIndicatorArgs;
using ArgsProjInd = bjc::bigint_ports::BigintProjectIndicatorArgs;
using ArgsBind = bjc::bigint_ports::BigintSumcheckBindArgs;
using ArgsRound = bjc::bigint_ports::BigintSumcheckRoundArgs;
using ArgsOutputs = bjc::bigint_ports::BigintSumcheckOutputsArgs;

__device__ __forceinline__ F128 to_aligned(bjc::F128 v) { return F128{v.lo, v.hi}; }
__device__ __forceinline__ bjc::F128 to_wire(F128 v) { return bjc::F128{v.lo, v.hi}; }

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit atomicXor limb");
static_assert(bjg::kBlockThreads >= bjc::bigint_ports::kPrefixBitSumsLen,
              "prefix_bit_sums block must cover all output word bits");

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

__device__ __forceinline__ bool device_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

__device__ __forceinline__ void device_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

__global__ void prefix_sums_kernel(ArgsPrefix a, uint64_t zero) {
  __shared__ bjc::F128 eq_bit[64];
  __shared__ unsigned init_bad;
  __shared__ unsigned loop_bad;
  if (threadIdx.x == 0) {
    init_bad = 0u;
    loop_bad = 0u;
    if (device_faulted(a.fault)) {
      init_bad = 1u;
    } else if (!bjc::bigint_ports::common_dims_valid(a.ports, a.words, a.record_bits, a.log_t,
                                                     a.address_bits, a.live) ||
               a.writer >= a.ports || !a.r_bit ||
               (a.live != 0 && (!a.headers || !a.old_words || !a.deltas || !a.prefix))) {
      device_latch(a.fault);
      init_bad = 1u;
    } else {
      bjc::bigint_ports::build_bit_eq(a.r_bit, eq_bit, zero);
    }
  }
  __syncthreads();
  if (init_bad != 0u) {
    if (threadIdx.x == 0) {
      a.out[0] = {0, 0};
      a.out[1] = {0, 0};
    }
    return;
  }

  bjc::F128 c_mem{0, 0};
  bjc::F128 c_delta{0, 0};
  bool bad = false;
  for (uint32_t g = threadIdx.x; g < a.live && !bad; g += blockDim.x) {
    bjc::bigint_ports::prefix_record_contribution(a, eq_bit, g, &c_mem, &c_delta, &bad, zero);
  }
  if (bad) atomicOr(&loop_bad, 1u);
  __syncthreads();
  if (loop_bad != 0u) {
    if (threadIdx.x == 0) {
      device_latch(a.fault);
      a.out[0] = {0, 0};
      a.out[1] = {0, 0};
    }
    return;
  }

  F128 acc[2] = {to_aligned(c_mem), to_aligned(c_delta)};
  block_reduce<2>(acc);
  if (threadIdx.x == 0) {
    a.out[0] = to_wire(acc[0]);
    a.out[1] = to_wire(acc[1]);
  }
}

__global__ void ram_claims_kernel(ArgsRam a, uint64_t zero) {
  __shared__ bjc::F128 eq_bit[64];
  __shared__ unsigned init_bad;
  __shared__ unsigned loop_bad;
  if (threadIdx.x == 0) {
    init_bad = 0u;
    loop_bad = 0u;
    if (device_faulted(a.fault)) {
      init_bad = 1u;
    } else if (!bjc::bigint_ports::common_dims_valid(a.ports, a.words, a.record_bits, a.log_t,
                                                     a.address_bits, a.live) ||
               a.writer >= a.ports || !a.r_bit || !a.a_ram || !a.r_4 || !a.r_5 ||
               (a.live != 0 && (!a.headers || !a.deltas || !a.prefix))) {
      device_latch(a.fault);
      init_bad = 1u;
    } else {
      bjc::bigint_ports::build_bit_eq(a.r_bit, eq_bit, zero);
    }
  }
  __syncthreads();
  if (init_bad != 0u) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < 4; ++i) a.out[i] = {0, 0};
    }
    return;
  }

  bjc::F128 ra_unfolded{0, 0};
  bjc::F128 wa_r5{0, 0};
  bjc::F128 wa_r4{0, 0};
  bjc::F128 c_delta{0, 0};
  bool bad = false;
  for (uint32_t g = threadIdx.x; g < a.live && !bad; g += blockDim.x) {
    bjc::bigint_ports::ram_claims_record_contribution(a, eq_bit, g, &ra_unfolded, &wa_r5, &wa_r4,
                                                      &c_delta, &bad, zero);
  }
  if (bad) atomicOr(&loop_bad, 1u);
  __syncthreads();
  if (loop_bad != 0u) {
    if (threadIdx.x == 0) {
      device_latch(a.fault);
      for (int i = 0; i < 4; ++i) a.out[i] = {0, 0};
    }
    return;
  }

  F128 acc[4] = {to_aligned(ra_unfolded), to_aligned(wa_r5), to_aligned(wa_r4), to_aligned(c_delta)};
  block_reduce<4>(acc);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 4; ++i) a.out[i] = to_wire(acc[i]);
  }
}

__global__ void committed_indicators_kernel(ArgsCommittedInd a, uint64_t zero) {
  const uint32_t col = blockIdx.x;
  if (col >= a.indicator_count) return;
  bjc::F128 sum{0, 0};
  bool bad = false;
  bool points_ok = a.record_bits <= bjc::bigint_ports::kMaxRecordBits;
  for (uint32_t b = 0; b < a.record_bits && points_ok; ++b) {
    if (a.point[b] == nullptr) points_ok = false;
  }
  if (a.records != 0 && a.committed_words != nullptr && a.blocks != nullptr && a.block_count != 0 &&
      points_ok) {
    for (uint32_t r = threadIdx.x; r < a.records && !bad; r += blockDim.x) {
      if (bjc::bigint_ports::read_committed_indicator(a.committed_words, a.committed_rows, a.blocks,
                                                      a.block_count, r, col, &bad)) {
        const bjc::F128 w =
            a.record_bits == 0
                ? bjc::F128{1, 0}
                : bjc::bigint_ports::eq_eval_indirect(a.point, a.record_bits, r, zero);
        sum = bjc::f128_add(sum, w);
      }
    }
  }
  F128 acc[1] = {to_aligned(sum)};
  block_reduce<1>(acc);
  if (threadIdx.x == 0) a.out[col] = to_wire(acc[0]);
}

__global__ void project_indicator_kernel(ArgsProjInd a) {
  for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
    bool bad = false;
    bjc::F128 acc = a.constant;
    for (uint32_t k = 0; k < a.read_len && !bad; ++k) {
      if (bjc::bigint_ports::read_committed_indicator(a.committed_words, a.committed_rows, a.blocks,
                                                      a.block_count, static_cast<uint32_t>(r),
                                                      a.read_cols[k], &bad)) {
        acc = bjc::f128_add(acc, a.read_weights[k]);
      }
    }
    a.dest[r] = bad ? bjc::F128{0, 0} : acc;
  }
}

__global__ void sumcheck_bind_kernel(ArgsBind a, uint64_t zero) {
  const uint64_t total = uint64_t(a.num_cols) * a.pairs;
  const bjc::F128 r = *a.challenge;
  for (uint64_t idx = global_thread(); idx < total; idx += grid_stride()) {
    const uint32_t c = static_cast<uint32_t>(idx / a.pairs);
    const uint32_t j = static_cast<uint32_t>(idx % a.pairs);
    const bjc::F128* s = a.src + uint64_t(c) * a.src_stride;
    bjc::F128* d = a.dst + uint64_t(c) * a.dst_stride;
    const bjc::F128 v0 = s[2ull * j];
    const bjc::F128 v1 = s[2ull * j + 1ull];
    d[j] = bjc::f128_add(v0, bjc::f128_mul(bjc::f128_add(v0, v1), r, zero));
  }
}

constexpr uint32_t kMaxSumcheckRoundBlocks = 512;

template <uint32_t MaxDeg>
__global__ void sumcheck_round_kernel(ArgsRound a, uint64_t zero) {
  static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit atomicXor limb");
  bjc::F128 local[MaxDeg + 1];
#pragma unroll
  for (uint32_t p = 0; p <= MaxDeg; ++p) local[p] = {0, 0};
  for (uint64_t j = global_thread(); j < a.pairs; j += grid_stride()) {
    bjc::bigint_ports::accumulate_pair_poly<MaxDeg>(a, static_cast<uint32_t>(j), local, zero);
  }
  F128 acc[MaxDeg + 1];
#pragma unroll
  for (uint32_t p = 0; p <= MaxDeg; ++p) acc[p] = to_aligned(local[p]);
  block_reduce<int(MaxDeg + 1)>(acc);
  if (threadIdx.x == 0) {
    const bjc::F128 alpha = *a.coefficient;
    for (uint32_t j = 0; j <= a.degree; ++j) {
      const uint32_t from = j == 0 ? 0u : (j == a.degree ? 1u : j + 1u);
      const bjc::F128 term = bjc::f128_mul(to_wire(acc[from]), alpha, zero);
      if (term.lo != 0ull) {
        atomicXor(reinterpret_cast<unsigned long long*>(&a.out[j].lo),
                  static_cast<unsigned long long>(term.lo));
      }
      if (term.hi != 0ull) {
        atomicXor(reinterpret_cast<unsigned long long*>(&a.out[j].hi),
                  static_cast<unsigned long long>(term.hi));
      }
    }
  }
}

__global__ void sumcheck_outputs_kernel(ArgsOutputs a, uint64_t zero) {
  for (uint64_t i = global_thread(); i < a.count; i += grid_stride()) {
    a.out[i] = bjc::bigint_ports::sumcheck_output(a, static_cast<uint32_t>(i), zero);
  }
}

__global__ void payload_copy_kernel(bjc::bigint_ports::BigintPayloadCopyArgs a) {
  for (uint64_t idx = global_thread(); idx < a.len; idx += grid_stride()) {
    a.dst[idx] = a.src[idx];
  }
}

using ArgsPrefixBitSums = bjc::bigint_ports::BigintPrefixBitSumsArgs;

__global__ void prefix_bit_sums_kernel(const __grid_constant__ ArgsPrefixBitSums a) {
  const uint32_t job_idx = blockIdx.y;
  if (job_idx >= a.job_count) return;
  const bjc::bigint_ports::BigintPrefixBitSumsJob job = a.jobs[job_idx];
  const bool is_delta = (job.word_offset & bjc::bigint_ports::kPrefixBitSumsDeltaFlag) != 0u;
  const uint32_t offset = job.word_offset & ~bjc::bigint_ports::kPrefixBitSumsDeltaFlag;
  const uint64_t* words = is_delta ? a.delta_words : a.old_words;
  const uint32_t stride = is_delta ? a.delta_stride : a.old_stride;

  __shared__ unsigned long long smem_lo[bjc::bigint_ports::kPrefixBitSumsLen];
  __shared__ unsigned long long smem_hi[bjc::bigint_ports::kPrefixBitSumsLen];
  __shared__ bjc::F128 warp_w[bjg::kWarps][32];
  __shared__ unsigned block_bad;

  if (threadIdx.x == 0) {
    block_bad = 0u;
    if (device_faulted(a.fault)) {
      block_bad = 1u;
    } else if (a.live != 0u && (!words || !a.record_weights || offset >= stride)) {
      device_latch(a.fault);
      block_bad = 1u;
    }
  }
  if (threadIdx.x < bjc::bigint_ports::kPrefixBitSumsLen) {
    smem_lo[threadIdx.x] = 0ull;
    smem_hi[threadIdx.x] = 0ull;
  }
  __syncthreads();
  if (block_bad != 0u) return;

  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  bjc::F128 acc_lo{0, 0};
  bjc::F128 acc_hi{0, 0};
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t g_base = uint64_t(blockIdx.x) * blockDim.x + uint64_t(warp) * 32ull;
       g_base < a.live; g_base += step) {
    const uint64_t g = g_base + lane;
    uint64_t word = 0ull;
    bjc::F128 w{0, 0};
    if (g < a.live) {
      w = a.record_weights[g];
      if ((w.lo | w.hi) != 0ull) word = words[g * stride + offset];
    }
    const uint32_t active = __ballot_sync(0xffffffffu, word != 0ull);
    if (active == 0u) continue;
    warp_w[warp][lane] = w;
    __syncwarp();
    const uint32_t wlo = uint32_t(word);
    const uint32_t whi = uint32_t(word >> 32);
    if (!__any_sync(0xffffffffu, whi != 0u)) {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = unsigned(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, warp_w[warp][j]);
      }
    } else {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = unsigned(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        const uint32_t b1 = __shfl_sync(0xffffffffu, whi, j);
        const bjc::F128 wj = warp_w[warp][j];
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, wj);
        if ((b1 >> lane) & 1u) acc_hi = bjc::f128_add(acc_hi, wj);
      }
    }
    __syncwarp();
  }
  if (acc_lo.lo != 0ull) atomicXor(&smem_lo[lane], static_cast<unsigned long long>(acc_lo.lo));
  if (acc_lo.hi != 0ull) atomicXor(&smem_hi[lane], static_cast<unsigned long long>(acc_lo.hi));
  if (acc_hi.lo != 0ull) atomicXor(&smem_lo[lane + 32u], static_cast<unsigned long long>(acc_hi.lo));
  if (acc_hi.hi != 0ull) atomicXor(&smem_hi[lane + 32u], static_cast<unsigned long long>(acc_hi.hi));
  __syncthreads();
  if (threadIdx.x < bjc::bigint_ports::kPrefixBitSumsLen) {
    const bjc::F128 sum{static_cast<uint64_t>(smem_lo[threadIdx.x]),
                        static_cast<uint64_t>(smem_hi[threadIdx.x])};
    bjc::F128* dst = a.out + job.out_offset;
    if (gridDim.x == 1u) {
      dst[threadIdx.x] = sum;
    } else {
      atomic_xor_f128(&dst[threadIdx.x], sum);
    }
  }
}

}  // namespace bigint_ports
}  // namespace bjg

extern "C" int bjg_bigint_prefix_sums(const bjc::bigint_ports::BigintPrefixArgs* args,
                                      void* stream) {
  if (!args || !args->out) return int(cudaErrorInvalidValue);
  bjg::bigint_ports::prefix_sums_kernel<<<1, bjg::kBlockThreads, 0,
                                          static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_ram_claims(const bjc::bigint_ports::BigintRamClaimsArgs* args,
                                     void* stream) {
  if (!args || !args->out) return int(cudaErrorInvalidValue);
  bjg::bigint_ports::ram_claims_kernel<<<1, bjg::kBlockThreads, 0,
                                         static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_committed_indicators(
    const bjc::bigint_ports::BigintCommittedIndicatorArgs* args, void* stream) {
  if (!args || !args->out) return int(cudaErrorInvalidValue);
  if (args->indicator_count == 0) return int(cudaSuccess);
  bjg::bigint_ports::committed_indicators_kernel<<<args->indicator_count, bjg::kBlockThreads, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                        0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_project_indicator(
    const bjc::bigint_ports::BigintProjectIndicatorArgs* args, void* stream) {
  if (!args || !args->dest) return int(cudaErrorInvalidValue);
  if (args->records == 0) return int(cudaSuccess);
  bjg::bigint_ports::project_indicator_kernel<<<bjg::grid_for(args->records), bjg::kBlockThreads, 0,
                                                static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_sumcheck_bind(const bjc::bigint_ports::BigintSumcheckBindArgs* args,
                                        void* stream) {
  if (!args || !args->src || !args->dst || !args->challenge) return int(cudaErrorInvalidValue);
  const uint64_t total = uint64_t(args->num_cols) * args->pairs;
  if (total == 0) return int(cudaSuccess);
  bjg::bigint_ports::sumcheck_bind_kernel<<<bjg::grid_for(total), bjg::kBlockThreads, 0,
                                            static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_sumcheck_round(const bjc::bigint_ports::BigintSumcheckRoundArgs* args,
                                         void* stream) {
  if (!args || !args->bank || !args->coefficient || !args->out) return int(cudaErrorInvalidValue);
  if (args->degree == 0 || args->degree > bjc::bigint_ports::kMaxSumcheckDegree) {
    return int(cudaErrorInvalidValue);
  }
  if (args->num_terms != 0u && !args->terms) return int(cudaErrorInvalidValue);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (args->accumulate == 0u) {
    const cudaError_t err =
        cudaMemsetAsync(args->out, 0, size_t(args->degree + 1u) * sizeof(bjc::F128), s);
    if (err != cudaSuccess) return int(err);
  }
  if (args->pairs == 0u || args->num_terms == 0u) return int(cudaSuccess);
  uint32_t blocks = bjg::grid_for(args->pairs);
  if (blocks > bjg::bigint_ports::kMaxSumcheckRoundBlocks) {
    blocks = bjg::bigint_ports::kMaxSumcheckRoundBlocks;
  }
  if (args->degree <= 4u) {
    bjg::bigint_ports::sumcheck_round_kernel<4u><<<blocks, bjg::kBlockThreads, 0, s>>>(*args, 0ull);
  } else if (args->degree <= 8u) {
    bjg::bigint_ports::sumcheck_round_kernel<8u><<<blocks, bjg::kBlockThreads, 0, s>>>(*args, 0ull);
  } else if (args->degree <= 16u) {
    bjg::bigint_ports::sumcheck_round_kernel<16u><<<blocks, bjg::kBlockThreads, 0, s>>>(*args,
                                                                                        0ull);
  } else {
    bjg::bigint_ports::sumcheck_round_kernel<bjc::bigint_ports::kMaxSumcheckDegree>
        <<<blocks, bjg::kBlockThreads, 0, s>>>(*args, 0ull);
  }
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_sumcheck_outputs(const bjc::bigint_ports::BigintSumcheckOutputsArgs* args,
                                           void* stream) {
  if (!args || !args->bank || !args->out) return int(cudaErrorInvalidValue);
  if (args->count == 0) return int(cudaSuccess);
  if (!args->col_indices && !args->certificate) return int(cudaErrorInvalidValue);
  bjg::bigint_ports::sumcheck_outputs_kernel<<<bjg::grid_for(args->count), bjg::kBlockThreads, 0,
                                               static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_scatter_payload(const bjc::bigint_ports::BigintPayloadCopyArgs* args,
                                          void* stream) {
  if (!args || !args->src || !args->dst) return int(cudaErrorInvalidValue);
  if (args->len == 0) return int(cudaSuccess);
  bjg::bigint_ports::payload_copy_kernel<<<bjg::grid_for(args->len), bjg::kBlockThreads, 0,
                                           static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_prefix_bit_sums(const bjc::bigint_ports::BigintPrefixBitSumsArgs* args,
                                          void* stream) {
  if (!args || !args->out) return int(cudaErrorInvalidValue);
  if (args->job_count > bjc::bigint_ports::kPrefixBitSumsMaxBatch) {
    return int(cudaErrorInvalidValue);
  }
  if (args->job_count == 0u || args->live == 0u) return int(cudaSuccess);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  uint32_t blocks = bjg::grid_for(args->live);
  if (blocks > bjc::bigint_ports::kPrefixBitSumsMaxBlocks) {
    blocks = bjc::bigint_ports::kPrefixBitSumsMaxBlocks;
  }
  const dim3 grid(blocks, args->job_count, 1u);
  bjg::bigint_ports::prefix_bit_sums_kernel<<<grid, bjg::kBlockThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}
