#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "sha3.cuh"

struct WhirGrindArgs {
  const uint64_t* predicate;
  uint64_t* control;
  uint64_t bound;
  uint64_t mask;
  uint32_t nonce_word;
  uint32_t count_hashes;
  uint32_t blocks;
  uint32_t batch;
};
static_assert(sizeof(WhirGrindArgs) == 48, "WhirGrindArgs layout");
extern "C" int binary_jolt_launch_whir_grind(cudaStream_t, const WhirGrindArgs*);

namespace bjc {

struct GrindBatch {
  uint64_t base, size, rank, stride;
};

static __device__ __constant__ const KeccakRoundConstants grind_constants =
    keccak_round_constants();

// Final round computing only lane 0 (the digest check word).
__device__ __forceinline__ uint64_t keccak_round_lane0(const uint64_t (&a)[25], uint64_t rc) {
  uint64_t c[5];
#pragma unroll
  for (unsigned x = 0; x < 5; ++x) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
  const uint64_t d0 = c[4] ^ rotl64(c[1], 1);
  const uint64_t d1 = c[0] ^ rotl64(c[2], 1);
  const uint64_t d2 = c[1] ^ rotl64(c[3], 1);
  const uint64_t b0 = a[0] ^ d0;
  const uint64_t b1 = rotl64(a[6] ^ d1, 44);
  const uint64_t b2 = rotl64(a[12] ^ d2, 43);
  return (b0 ^ (~b1 & b2)) ^ rc;
}

// Keep the hot search loop compact. With only lane zero live after the final
// round, omit the other 24 output lanes in round 23.
__device__ __forceinline__ uint64_t grind_digest(uint64_t (&state)[25]) {
#pragma unroll 2
  for (unsigned round = 0; round < 22; ++round) {
    keccak_round(state, grind_constants.values[round]);
  }
  constexpr auto constants = keccak_round_constants();
  keccak_round(state, constants.values[22]);
  return keccak_round_lane0(state, constants.values[23]);
}

// The search supplies batches and synchronizes their results. Use a count so
// the final batch can include UINT64_MAX without forming an exclusive end.
template <bool Trace = false, typename Search>
__device__ __forceinline__ void grind_nonces(Search& search, const uint64_t* seed,
                                            unsigned nonce_word, uint64_t mask) {
  for (;;) {
    const auto batch = search.claim();
    if (batch.size == 0) return;
    for (uint64_t offset = batch.rank; offset < batch.size; offset += batch.stride) {
      const uint64_t nonce = batch.base + offset;
      uint64_t state[25];
#pragma unroll
      for (unsigned i = 0; i < 25; ++i) state[i] = i == nonce_word ? nonce : seed[i];
      search.template trace_state<0>(nonce, state);
      uint64_t digest;
      if constexpr (Trace) {
        keccak_f1600(state);
        digest = state[0];
      } else {
        digest = grind_digest(state);
      }
      search.template trace_state<25>(nonce, state);
      if ((digest & mask) == 0) {
        search.hit(nonce);
        break;
      }
    }
    if (search.finish_batch()) return;
  }
}

}  // namespace bjc
