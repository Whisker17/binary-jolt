// Dense outer F128 rounds. The device schedule mirrors the launch arguments
// in src/device/schedule/outer.rs. Every block reduction is limbwise XOR.

#include <cstdint>
#include <cuda_runtime.h>

#include "equality.cuh"
#include "preload.cuh"

#include "f128.cuh"
#include "reduce.cuh"

using bjc::block_reduce;
using bjc::F128;
using bjc::F128Accumulator;
using bjc::f128_add;
using bjc::f128_mul;
using bjc::is_aligned16;
using bjc::load_f128;
using bjc::load_f128_nc;
using bjc::PackedEq;
using bjc::shfl_f128;
using bjc::shuffle_xor;
using bjc::split_weighted_moments;
using bjc::split_weighted_moments_warp;
using bjc::store_f128;

constexpr unsigned THREADS = bjc::REDUCE_THREADS;

struct OuterRoundArgs {
  F128* a[3];
  F128* b[3];
  const F128* eq;
  F128* partials;
  uint64_t eq_len;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint64_t hi_len;
  uint64_t pairs;
  uint64_t challenge_lo;
  uint64_t challenge_hi;
  uint32_t lo_bits;
  uint32_t blocks;
  uint32_t at_one;
  uint32_t fused;
  // A device challenge replaces the limbs when non-null.
  const F128* challenge;
};

struct OuterTerminalArgs {
  const F128* tables[3];
  F128* reply;
  uint64_t challenge_lo;
  uint64_t challenge_hi;
  const F128* challenge;
  uint64_t lanes;
};

// One folded round message from the block partials of `[q(0), leading, q(1)]`.
// The running equality scalar first absorbs `1 + tau + r` for each bound
// coordinate, then the message is `coefficient * l(X) q(X)` with
// `l(X) = s (1 + tau_j) + s X`, written as `[c0, c2, c3, c1]`.
struct OuterMessageArgs {
  const F128* partials;
  const F128* coefficient;
  const F128* tau;
  F128* scalar;
  F128* out;
  const F128* bound[8];
  uint32_t first_bound;
  uint32_t bound_count;
  uint32_t coordinate;
  uint32_t reset;
  uint64_t blocks;
};

static_assert(sizeof(OuterRoundArgs) == 16 * 8 + 4 * 4, "OuterRoundArgs layout");
static_assert(sizeof(OuterTerminalArgs) == 8 * 8, "OuterTerminalArgs layout");
static_assert(sizeof(OuterMessageArgs) == 14 * 8 + 4 * 4, "OuterMessageArgs layout");

__device__ __forceinline__ F128 bind(F128 low, F128 high, F128 r) {
  return f128_add(low, f128_mul(r, f128_add(low, high)));
}

__device__ __forceinline__ F128 challenge(const F128* device, uint64_t lo, uint64_t hi) {
  return device ? load_f128_nc(device, is_aligned16(device)) : F128{lo, hi};
}

// Fused cycle round: binds input pairs `(4i, 4i+1)` and `(4i+2, 4i+3)` of `a`
// into entries `2i`, `2i+1` of `b` using warp-coalesced 16-byte loads/stores
// and shuffle pairing on every full 32-pair group.
__global__ void binary_jolt_outer_round_fused(OuterRoundArgs args) {
  const F128 r = challenge(args.challenge, args.challenge_lo, args.challenge_hi);
  const PackedEq eq{args.eq, args.eq_len, args.lo_offset, args.hi_offset,
                    args.hi_len, args.lo_bits, 0};
  const bool aligned_io = is_aligned16(args.a[0]) && is_aligned16(args.a[1]) &&
                          is_aligned16(args.a[2]) && is_aligned16(args.b[0]) &&
                          is_aligned16(args.b[1]) && is_aligned16(args.b[2]);
  F128 values[3] = {};
  split_weighted_moments_warp(
      eq, args.pairs, args.at_one, values,
      [&](uint64_t group_base, const F128* low_group, bool eq_aligned, unsigned l,
          F128Accumulator (&sums)[3]) {
        F128 zero[3], one[3];
        const int out_src = int(((l & 15u) << 1) | (l >> 4));
#pragma unroll
        for (int lane = 0; lane < 3; ++lane) {
          const F128* in = args.a[lane] + 4 * group_base;
          F128* out = args.b[lane] + 2 * group_base;

          const F128 v0 = load_f128_nc(in + l, aligned_io);
          const F128 v1 = load_f128_nc(in + 32 + l, aligned_io);
          const F128 peer01 = shuffle_xor((l & 1u) ? v0 : v1, 1);
          const F128 b01 = bind((l & 1u) ? peer01 : v0, (l & 1u) ? v1 : peer01, r);
          store_f128(out + l, shfl_f128(b01, out_src), aligned_io);

          const F128 v2 = load_f128_nc(in + 64 + l, aligned_io);
          const F128 v3 = load_f128_nc(in + 96 + l, aligned_io);
          const F128 peer23 = shuffle_xor((l & 1u) ? v2 : v3, 1);
          const F128 b23 = bind((l & 1u) ? peer23 : v2, (l & 1u) ? v3 : peer23, r);
          store_f128(out + 32 + l, shfl_f128(b23, out_src), aligned_io);

          const F128 pair_peer = shuffle_xor((l & 2u) ? b01 : b23, 2);
          zero[lane] = (l & 2u) ? pair_peer : b01;
          one[lane] = (l & 2u) ? b23 : pair_peer;
        }
        const unsigned pair_id = ((l & 2u) << 3) | ((l & 1u) << 3) | (l >> 2);
        const F128 weight = load_f128_nc(low_group + pair_id, eq_aligned);
        sums[0].add(weight, f128_add(f128_mul(zero[0], zero[1]), zero[2]));
        sums[1].add(weight, f128_mul(f128_add(zero[0], one[0]), f128_add(zero[1], one[1])));
        if (args.at_one) sums[2].add(weight, f128_add(f128_mul(one[0], one[1]), one[2]));
      },
      [&](uint64_t i, F128 weight, F128Accumulator (&sums)[3]) {
        F128 zero[3], one[3];
#pragma unroll
        for (int lane = 0; lane < 3; ++lane) {
          const F128* in = args.a[lane] + 4 * i;
          zero[lane] = bind(load_f128_nc(in, aligned_io), load_f128_nc(in + 1, aligned_io), r);
          one[lane] = bind(load_f128_nc(in + 2, aligned_io), load_f128_nc(in + 3, aligned_io), r);
          store_f128(args.b[lane] + 2 * i, zero[lane], aligned_io);
          store_f128(args.b[lane] + 2 * i + 1, one[lane], aligned_io);
        }
        sums[0].add(weight, f128_add(f128_mul(zero[0], zero[1]), zero[2]));
        sums[1].add(weight, f128_mul(f128_add(zero[0], one[0]), f128_add(zero[1], one[1])));
        if (args.at_one) sums[2].add(weight, f128_add(f128_mul(one[0], one[1]), one[2]));
      });
  block_reduce<3>(values, args.partials + 3 * uint64_t(blockIdx.x));
}

template <bool ZERO_HIGH>
__device__ __forceinline__ void outer_round_scalar(const OuterRoundArgs& args) {
  const F128 r = challenge(args.challenge, args.challenge_lo, args.challenge_hi);
  const PackedEq eq{args.eq, args.eq_len, args.lo_offset, args.hi_offset,
                    args.hi_len, args.lo_bits, 0};
  const bool aligned_io = is_aligned16(args.a[0]) && is_aligned16(args.a[1]) &&
                          is_aligned16(args.a[2]) && is_aligned16(args.b[0]) &&
                          is_aligned16(args.b[1]) && is_aligned16(args.b[2]);
  F128 values[3] = {};
  split_weighted_moments(
      eq, args.pairs, args.at_one, values,
      [&](uint64_t i, F128 weight, F128Accumulator (&sums)[3]) {
        F128 zero[3], one[3];
#pragma unroll
        for (int lane = 0; lane < 3; ++lane) {
          if constexpr (ZERO_HIGH) {
            const F128* in = args.a[lane] + 4 * i;
            zero[lane] = bind(load_f128_nc(in, aligned_io), load_f128_nc(in + 1, aligned_io), r);
            one[lane] = F128{};
            store_f128(args.b[lane] + 2 * i, zero[lane], aligned_io);
            store_f128(args.b[lane] + 2 * i + 1, one[lane], aligned_io);
          } else {
            F128* left = args.a[lane] + 2 * i;
            const F128* right = args.b[lane] + 2 * i;
            const F128 l0 = load_f128(left, aligned_io), l1 = load_f128(left + 1, aligned_io);
            const F128 r0 = load_f128_nc(right, aligned_io),
                       r1 = load_f128_nc(right + 1, aligned_io);
            zero[lane] = bind(l0, r0, r);
            one[lane] = bind(l1, r1, r);
            store_f128(left, zero[lane], aligned_io);
            store_f128(left + 1, one[lane], aligned_io);
          }
        }
        sums[0].add(weight, f128_add(f128_mul(zero[0], zero[1]), zero[2]));
        sums[1].add(weight, f128_mul(f128_add(zero[0], one[0]), f128_add(zero[1], one[1])));
        if (args.at_one) sums[2].add(weight, f128_add(f128_mul(one[0], one[1]), one[2]));
      });
  block_reduce<3>(values, args.partials + 3 * uint64_t(blockIdx.x));
}

__global__ void binary_jolt_outer_round(OuterRoundArgs args) {
  outer_round_scalar<false>(args);
}

// Every cycle beyond the first pair was zero before binding the preceding
// variable. The high endpoint is implicit, but the terminal still reads two.
__global__ void binary_jolt_outer_round_zero_high(OuterRoundArgs args) {
  outer_round_scalar<true>(args);
}

__global__ void binary_jolt_outer_terminal(OuterTerminalArgs args) {
  const F128 r = challenge(args.challenge, args.challenge_lo, args.challenge_hi);
  const unsigned lane = threadIdx.x;
  if (lane < args.lanes && lane < 3) {
    const F128* table = args.tables[lane];
    args.reply[lane] = bind(table[0], table[1], r);
  }
}

__global__ void binary_jolt_outer_round_message(OuterMessageArgs args) {
  const bool aligned = is_aligned16(args.partials);
  F128 values[3] = {};
  for (uint64_t block = threadIdx.x; block < args.blocks; block += blockDim.x) {
#pragma unroll
    for (int lane = 0; lane < 3; ++lane) {
      values[lane] = f128_add(values[lane], load_f128_nc(args.partials + 3 * block + lane, aligned));
    }
  }
  __shared__ F128 reduced[3];
  block_reduce<3>(values, reduced);
  if (threadIdx.x != 0) return;
  const F128 one = {1, 0};
  F128 s = args.reset ? one : *args.scalar;
  for (uint32_t k = 0; k < args.bound_count && k < 8; ++k) {
    s = f128_mul(s, f128_add(one, f128_add(args.tau[args.first_bound + k], *args.bound[k])));
  }
  *args.scalar = s;
  const F128 q0 = reduced[0], a = reduced[1], q1 = reduced[2];
  const F128 b = f128_add(f128_add(q0, q1), a);
  const F128 l0 = f128_mul(s, f128_add(one, args.tau[args.coordinate]));
  const F128 c = *args.coefficient;
  args.out[0] = f128_mul(c, f128_mul(l0, q0));
  args.out[1] = f128_mul(c, f128_add(f128_mul(l0, a), f128_mul(s, b)));
  args.out[2] = f128_mul(c, f128_mul(s, a));
  args.out[3] = f128_mul(c, f128_add(f128_mul(l0, b), f128_mul(s, q0)));
}

extern "C" int binary_jolt_launch_outer_round(cudaStream_t stream, const OuterRoundArgs* args) {
  if (args->fused)
    binary_jolt_outer_round_fused<<<args->blocks, THREADS, 0, stream>>>(*args);
  else
    binary_jolt_outer_round<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_outer_terminal(cudaStream_t stream,
                                                 const OuterTerminalArgs* args) {
  binary_jolt_outer_terminal<<<1, 32, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_outer_round(const OuterRoundArgs* args, bool zero_high, cudaStream_t stream) {
  if (!zero_high) return binary_jolt_launch_outer_round(stream, args);
  if (args->pairs != 1 || args->fused != 1) return int(cudaErrorInvalidValue);
  binary_jolt_outer_round_zero_high<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_outer_terminal(const OuterTerminalArgs* args, cudaStream_t stream) {
  return binary_jolt_launch_outer_terminal(stream, args);
}

extern "C" int bjg_outer_round_message(const OuterMessageArgs* args, cudaStream_t stream) {
  binary_jolt_outer_round_message<<<1, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_outer() {
  return binary_jolt_preload(
      binary_jolt_outer_round_fused,
      binary_jolt_outer_round,
      binary_jolt_outer_round_zero_high,
      binary_jolt_outer_terminal,
      binary_jolt_outer_round_message);
}
