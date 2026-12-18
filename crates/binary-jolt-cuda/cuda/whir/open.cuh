#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "f128.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using bjc::F128;
using bjc::F128Accumulator;
using bjc::f128_add;
using bjc::f128_mul;

constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;

static uint64_t grid_for(uint64_t work) {
  const uint64_t blocks = (work + THREADS - 1) / THREADS;
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}

static bool power_of_two(uint64_t n) { return n && !(n & (n - 1)); }

// Out-of-domain samples of a Johnson level.
constexpr unsigned SAMPLES = 2;

__device__ __forceinline__ unsigned trailing_zeros(uint64_t x) {
  return unsigned(__ffsll((long long)x) - 1);
}

// Callers check the 16-byte alignment required by both instructions.
__device__ __forceinline__ F128 affine_load(const F128* value) {
  F128 result;
  asm("ld.global.v2.u64 {%0, %1}, [%2];" : "=l"(result.lo), "=l"(result.hi) : "l"(value));
  return result;
}

__device__ __forceinline__ void affine_store(F128* dest, F128 value) {
  asm volatile("st.global.v2.u64 [%0], {%1, %2};"
               :: "l"(dest), "l"(value.lo), "l"(value.hi) : "memory");
}

// A lane pair occupies one 32-byte sector. Blackwell can move the whole pair
// in one instruction when the bank base is aligned to a sector.
__device__ __forceinline__ bool element_aligned(const F128* bank) {
  return (reinterpret_cast<uintptr_t>(bank) % sizeof(F128)) == 0;
}

__device__ __forceinline__ bool sector_aligned(const F128* bank) {
  return (reinterpret_cast<uintptr_t>(bank) % (2 * sizeof(F128))) == 0;
}

__device__ __forceinline__ void affine_load_pair(const F128* src, bool aligned, F128 (&pair)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (aligned) {
    asm("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
        : "=l"(pair[0].lo), "=l"(pair[0].hi), "=l"(pair[1].lo), "=l"(pair[1].hi) : "l"(src));
    return;
  }
#else
  (void)aligned;
#endif
  pair[0] = affine_load(src);
  pair[1] = affine_load(src + 1);
}

__device__ __forceinline__ void affine_store_pair(F128* dst, bool aligned,
                                                  const F128 (&pair)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (aligned) {
    asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "l"(pair[0].lo), "l"(pair[0].hi), "l"(pair[1].lo), "l"(pair[1].hi)
                 : "memory");
    return;
  }
#else
  (void)aligned;
#endif
  affine_store(dst, pair[0]);
  affine_store(dst + 1, pair[1]);
}

// Level 0's bridge weight on the folded arena (`src/device/whir/fold.rs`), as
// `binary_jolt_pcs::backend::LevelZeroFold` defines it: pair k's [Δ, W] is the sum
// of the Φ column pairs `phi[2i], phi[2i + 1]` over the set bits i of
// e = low[k mod low_len]·high[k / low_len], and weight[2k] = Δ + W + S(2k),
// weight[2k + 1] = W + S(2k + 1), with S(t) the sum over the samples of
// L_s[t mod sample_low]·H_s[t / sample_low] (`samples` holds every L_s, then every H_s).
// Each block first sums the columns of every nibble subset into shared memory.
struct WhirBridgeArgs {
  const F128* phi;
  const F128* low;
  const F128* high;
  const F128* samples;
  F128* weight;
  uint64_t pairs;
  uint64_t low_len;
  uint64_t sample_low;
  uint64_t sample_high;
  uint64_t point_stride;
  uint32_t samples_count;
  uint32_t blocks;
};
static_assert(sizeof(WhirBridgeArgs) == 11 * 8, "WhirBridgeArgs layout");

constexpr unsigned BRIDGE_NIBBLES = 32;

template <unsigned POINTS>
struct BridgeWeights {
  // Each instruction looks up one word of a nibble subset. Consecutive
  // nibble values use different banks and identical values broadcast.
  using Subsets = uint32_t[POINTS][BRIDGE_NIBBLES][8][16];

  const WhirBridgeArgs& args;
  Subsets& subsets;
  const unsigned log_low, log_sample;
  const F128* sample_high;
  const bool weight_aligned;
  const bool sample_low_wide;

  __device__ BridgeWeights(const WhirBridgeArgs& input, Subsets& storage)
      : args(input), subsets(storage), log_low(trailing_zeros(args.low_len)),
        log_sample(args.samples_count ? trailing_zeros(args.sample_low) : 0),
        sample_high(args.samples_count ? args.samples + args.samples_count * args.sample_low : nullptr),
        weight_aligned(sector_aligned(args.weight)),
        sample_low_wide(args.sample_low >= 2) {
#pragma unroll
    for (unsigned p = 0; p < POINTS; ++p) {
      for (unsigned i = threadIdx.x; i < BRIDGE_NIBBLES * 16; i += THREADS) {
        const unsigned nibble = i / 16, value = i % 16;
        F128 sums[2] = {{0, 0}, {0, 0}};
        for (unsigned b = 0; b < 4; ++b) {
          if (!(value >> b & 1)) continue;
          const F128* column = args.phi + p * args.point_stride + 2 * (4 * nibble + b);
          sums[0] = f128_add(sums[0], column[0]);
          sums[1] = f128_add(sums[1], column[1]);
        }
#pragma unroll
        for (unsigned field = 0; field < 2; ++field) {
          subsets[p][nibble][4 * field + 0][value] = uint32_t(sums[field].lo);
          subsets[p][nibble][4 * field + 1][value] = uint32_t(sums[field].lo >> 32);
          subsets[p][nibble][4 * field + 2][value] = uint32_t(sums[field].hi);
          subsets[p][nibble][4 * field + 3][value] = uint32_t(sums[field].hi >> 32);
        }
      }
    }
    __syncthreads();
  }

  __device__ __forceinline__ void pair(uint64_t k, F128 (&weight)[2]) const {
    uint32_t sums[8] = {};
#pragma unroll
    for (unsigned p = 0; p < POINTS; ++p) {
      const uint64_t offset = p * args.point_stride;
      const F128 e = f128_mul(args.low[offset + (k & (args.low_len - 1))],
                              args.high[offset + (k >> log_low)]);
#pragma unroll
      for (unsigned n = 0; n < BRIDGE_NIBBLES; ++n) {
        const uint64_t word = n < 16 ? e.lo : e.hi;
        const unsigned index = unsigned(word >> (4 * (n % 16))) & 15;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) sums[i] ^= subsets[p][n][i][index];
      }
    }
#pragma unroll
    for (unsigned field = 0; field < 2; ++field) {
      weight[field] = {uint64_t(sums[4 * field]) | (uint64_t(sums[4 * field + 1]) << 32),
                       uint64_t(sums[4 * field + 2]) | (uint64_t(sums[4 * field + 3]) << 32)};
    }
    weight[0] = f128_add(weight[0], weight[1]);
    if (args.samples_count) {
      F128Accumulator acc[2];
      const uint64_t low_mask = args.sample_low - 1;
      if (sample_low_wide) {
        const uint64_t l_base = (2 * k) & low_mask;
        const uint64_t h_idx = (2 * k) >> log_sample;
        for (unsigned s = 0; s < args.samples_count; ++s) {
          const F128 hi = sample_high[s * args.sample_high + h_idx];
          const F128* lo = args.samples + s * args.sample_low + l_base;
          acc[0].add(lo[0], hi);
          acc[1].add(lo[1], hi);
        }
      } else {
        for (unsigned s = 0; s < args.samples_count; ++s) {
          const F128 lo = args.samples[s * args.sample_low];
          const F128* hi = sample_high + s * args.sample_high + 2 * k;
          acc[0].add(lo, hi[0]);
          acc[1].add(lo, hi[1]);
        }
      }
      weight[0] = f128_add(weight[0], acc[0].reduce());
      weight[1] = f128_add(weight[1], acc[1].reduce());
    }
    affine_store_pair(args.weight + 2 * k, weight_aligned, weight);
  }
};

static bool bridge_input(const WhirBridgeArgs* args) {
  if (args == nullptr || !args->phi || !args->low || !args->high || !args->weight ||
      !power_of_two(args->low_len) || !power_of_two(args->pairs) || args->pairs < args->low_len ||
      args->pairs > UINT64_MAX / 2 || args->samples_count > SAMPLES ||
      args->blocks != grid_for(args->pairs))
    return false;
  if (args->samples_count &&
      (!args->samples || !power_of_two(args->sample_low) || !power_of_two(args->sample_high) ||
       args->sample_high > UINT64_MAX / args->sample_low ||
       args->sample_low * args->sample_high != 2 * args->pairs))
    return false;
  return reinterpret_cast<uintptr_t>(args->weight) % sizeof(F128) == 0 &&
         (!args->point_stride || args->point_stride == 256 + args->low_len + args->pairs / args->low_len);
}

// The sample part of a later level's induced weight (`src/device/whir/levels.rs`), as
// `binary_jolt_pcs::levels::LevelInduction` defines it: weight[t] += S(t), with S(t)
// the sum over the samples of L_s[t mod sample_low]·H_s[t / sample_low] (`samples`
// holds every L_s, then every H_s).
struct WhirSampleWeightArgs {
  const F128* samples;
  F128* weight;
  uint64_t len;
  uint64_t sample_low;
  uint64_t sample_high;
  uint32_t samples_count;
  uint32_t blocks;
};
static_assert(sizeof(WhirSampleWeightArgs) == 6 * 8, "WhirSampleWeightArgs layout");

struct SampleWeights {
  WhirSampleWeightArgs args;
  const unsigned log_low;
  const F128* high;
  const bool weight_aligned;
  const bool sample_low_wide;

  __device__ explicit SampleWeights(WhirSampleWeightArgs input)
      : args(input), log_low(trailing_zeros(args.sample_low)),
        high(args.samples + args.samples_count * args.sample_low),
        weight_aligned(sector_aligned(args.weight)),
        sample_low_wide(args.sample_low >= 2) {}

  __device__ __forceinline__ F128 add_samples(uint64_t t, F128 sum) const {
    F128Accumulator acc;
    for (unsigned s = 0; s < args.samples_count; ++s) {
      acc.add(args.samples[s * args.sample_low + (t & (args.sample_low - 1))],
              high[s * args.sample_high + (t >> log_low)]);
    }
    return f128_add(sum, acc.reduce());
  }

  __device__ __forceinline__ void update(uint64_t t) const {
    affine_store(args.weight + t, add_samples(t, affine_load(args.weight + t)));
  }

  __device__ __forceinline__ void pair(uint64_t k, F128 (&weight)[2]) const {
    affine_load_pair(args.weight + 2 * k, weight_aligned, weight);
    F128Accumulator acc[2];
    const uint64_t low_mask = args.sample_low - 1;
    if (sample_low_wide) {
      const uint64_t l_base = (2 * k) & low_mask;
      const uint64_t h_idx = (2 * k) >> log_low;
      for (unsigned s = 0; s < args.samples_count; ++s) {
        const F128 hi = high[s * args.sample_high + h_idx];
        const F128* lo = args.samples + s * args.sample_low + l_base;
        acc[0].add(lo[0], hi);
        acc[1].add(lo[1], hi);
      }
    } else {
      for (unsigned s = 0; s < args.samples_count; ++s) {
        const F128 lo = args.samples[s * args.sample_low];
        const F128* hi = high + s * args.sample_high + 2 * k;
        acc[0].add(lo, hi[0]);
        acc[1].add(lo, hi[1]);
      }
    }
    weight[0] = f128_add(weight[0], acc[0].reduce());
    weight[1] = f128_add(weight[1], acc[1].reduce());
    affine_store_pair(args.weight + 2 * k, weight_aligned, weight);
  }
};

static bool sample_weight_input(const WhirSampleWeightArgs* args) {
  return args && args->samples && args->weight &&
         reinterpret_cast<uintptr_t>(args->weight) % sizeof(F128) == 0 &&
         args->samples_count && args->samples_count <= SAMPLES && power_of_two(args->sample_low) &&
         power_of_two(args->sample_high) && args->sample_high <= UINT64_MAX / args->sample_low &&
         args->len == args->sample_low * args->sample_high && args->blocks == grid_for(args->len);
}
