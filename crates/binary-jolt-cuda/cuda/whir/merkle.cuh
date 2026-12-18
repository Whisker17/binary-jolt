#pragma once

// WHIR Merkle nodes use the canonical leaf-first order of binary-jolt-pcs.
// The bottom pass keeps its leaf digests in shared memory for the first
// parent layer. Subsequent bands keep each pair of parents in registers for
// their own parent. Every digest is written once for later openings.

#include <cstdint>
#include <cuda_runtime.h>

#include "sha3.cuh"

namespace bjc::whir {
constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;
constexpr uint64_t DIGEST_LANES = 4;
constexpr uint64_t LEAVES_PER_TILE = 2 * THREADS;

struct WhirMerkleBottomArgs {
  const uint64_t* codeword;
  uint64_t* nodes;
  uint64_t code_len;
  uint64_t nodes_len;
  uint64_t leaves;
  uint32_t blocks;
  uint32_t leaf_words;
  uint32_t digest_pad;
  uint32_t reserved;
};

struct WhirMerkleBandArgs {
  uint64_t* nodes;
  uint64_t nodes_len;
  uint64_t children;
  uint32_t blocks;
  uint32_t digest_pad;
};

static_assert(sizeof(WhirMerkleBottomArgs) == 7 * 8, "WhirMerkleBottomArgs layout");
static_assert(sizeof(WhirMerkleBandArgs) == 4 * 8, "WhirMerkleBandArgs layout");

__device__ __forceinline__ void store_digest(uint64_t* out, const uint64_t* digest) {
#pragma unroll
  for (unsigned i = 0; i < DIGEST_LANES; ++i) out[i] = digest[i];
}

__device__ __forceinline__ bool aligned_32(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 31) == 0;
}

__device__ __forceinline__ void load_global_digest(const uint64_t* src, uint64_t* digest,
                                                   bool aligned32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (aligned32) {
    asm("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
        : "=l"(digest[0]), "=l"(digest[1]), "=l"(digest[2]), "=l"(digest[3]) : "l"(src));
    return;
  }
#else
  (void)aligned32;
#endif
#pragma unroll
  for (unsigned i = 0; i < DIGEST_LANES; ++i) digest[i] = src[i];
}

__device__ __forceinline__ void store_global_digest(uint64_t* out, const uint64_t* digest,
                                                    bool aligned32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (aligned32) {
    asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};"
                 :: "l"(out), "l"(digest[0]), "l"(digest[1]), "l"(digest[2]), "l"(digest[3])
                 : "memory");
    return;
  }
#else
  (void)aligned32;
#endif
  store_digest(out, digest);
}

struct KeepWhirRoot {
  __device__ void operator()(const uint64_t*) const {}
};

static __device__ __constant__ const KeccakRoundConstants leaf_constants = keccak_round_constants();

__device__ __forceinline__ void keccak_permute_compact(uint64_t (&state)[25]) {
#pragma unroll 2
  for (unsigned round = 0; round < 24; ++round) {
    keccak_round(state, leaf_constants.values[round]);
  }
}

template <unsigned WORDS, uint8_t PAD>
__device__ __forceinline__ void hash_leaf(const uint64_t* words, uint64_t digest[4],
                                          bool aligned32 = false) {
  static_assert(PAD == SHA3_PAD || PAD == KECCAK_PAD, "unsupported digest pad");
  if constexpr (WORDS == 64) {
    uint64_t state[25] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (aligned32) {
      unsigned lane = 0;
#pragma unroll
      for (unsigned chunk = 0; chunk < 16; ++chunk) {
        uint64_t v[4];
        load_global_digest(words + 4 * chunk, v, true);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
          state[lane++] ^= v[j];
          if (lane == SHA3_RATE) {
            keccak_permute_compact(state);
            lane = 0;
          }
        }
      }
      state[lane] ^= PAD;
      state[SHA3_RATE - 1] ^= 0x8000000000000000ull;
      keccak_permute_compact(state);
#pragma unroll
      for (unsigned lane_out = 0; lane_out < DIGEST_LANES; ++lane_out)
        digest[lane_out] = state[lane_out];
      return;
    }
#else
    (void)aligned32;
#endif
    constexpr unsigned full_blocks = WORDS / SHA3_RATE;
    constexpr unsigned tail = WORDS % SHA3_RATE;
    // Keep the lane indices constant while reusing the round code across blocks.
#pragma unroll 1
    for (unsigned block = 0; block <= full_blocks; ++block) {
      const uint64_t* input = words + block * SHA3_RATE;
      if (block < full_blocks) {
#pragma unroll
        for (unsigned lane = 0; lane < SHA3_RATE; ++lane) state[lane] ^= input[lane];
      } else {
#pragma unroll
        for (unsigned lane = 0; lane < tail; ++lane) state[lane] ^= input[lane];
        state[tail] ^= PAD;
        state[SHA3_RATE - 1] ^= 0x8000000000000000ull;
      }
      keccak_permute_compact(state);
    }
#pragma unroll
    for (unsigned lane = 0; lane < DIGEST_LANES; ++lane) digest[lane] = state[lane];
  } else {
    (void)aligned32;
    bjc::sha3_256<WORDS, PAD>(words, digest);
  }
}

template <unsigned WORDS, uint8_t PAD, class RootSink>
__global__ void __launch_bounds__(THREADS)
    binary_jolt_whir_merkle_bottom(WhirMerkleBottomArgs args, RootSink root) {
  __shared__ uint64_t tile[DIGEST_LANES][LEAVES_PER_TILE];
  const bool code_aligned32 = aligned_32(args.codeword);
  const bool nodes_aligned32 = aligned_32(args.nodes);
  for (uint64_t first = uint64_t(blockIdx.x) * LEAVES_PER_TILE; first < args.leaves;
       first += uint64_t(gridDim.x) * LEAVES_PER_TILE) {
    const uint64_t available = args.leaves - first;
    const unsigned size = unsigned(available < LEAVES_PER_TILE ? available : LEAVES_PER_TILE);
#pragma unroll 1
    for (unsigned local = threadIdx.x; local < size; local += THREADS) {
      uint64_t digest[DIGEST_LANES];
      hash_leaf<WORDS, PAD>(args.codeword + (first + local) * WORDS, digest, code_aligned32);
      store_global_digest(args.nodes + (first + local) * DIGEST_LANES, digest, nodes_aligned32);
#pragma unroll
      for (unsigned i = 0; i < DIGEST_LANES; ++i) tile[i][local] = digest[i];
      if (args.leaves == 1) root(digest);
    }
    __syncthreads();
    const unsigned child = 2 * threadIdx.x;
    if (child + 1 < size) {
      uint64_t children[2 * DIGEST_LANES];
#pragma unroll
      for (unsigned i = 0; i < DIGEST_LANES; ++i) {
        children[i] = tile[i][child];
        children[DIGEST_LANES + i] = tile[i][child + 1];
      }
      uint64_t digest[DIGEST_LANES];
      bjc::sha3_256<2 * DIGEST_LANES, PAD>(children, digest);
      store_global_digest(args.nodes + (args.leaves + (first + child) / 2) * DIGEST_LANES, digest,
                          nodes_aligned32);
      if (args.leaves == 2) root(digest);
    }
    __syncthreads();
  }
}

template <uint8_t PAD, class RootSink>
__global__ void __launch_bounds__(THREADS)
    binary_jolt_whir_merkle_band(WhirMerkleBandArgs args, RootSink root) {
  // The layers starting at `child` are the complete suffix of the tree.
  const uint64_t child = args.nodes_len + 1 - 2 * args.children;
  const uint64_t parent = child + args.children;
  const bool nodes_aligned32 = aligned_32(args.nodes);
  if (args.children == 2) {
    if (threadIdx.x == 0) {
      uint64_t pair[2 * DIGEST_LANES], digest[DIGEST_LANES];
      load_global_digest(args.nodes + child * DIGEST_LANES, pair, nodes_aligned32);
      load_global_digest(args.nodes + (child + 1) * DIGEST_LANES, pair + DIGEST_LANES,
                         nodes_aligned32);
      bjc::sha3_256<2 * DIGEST_LANES, PAD>(pair, digest);
      store_global_digest(args.nodes + parent * DIGEST_LANES, digest, nodes_aligned32);
      root(digest);
    }
    return;
  }

  const uint64_t next = parent + args.children / 2;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.children / 4;
       i += step) {
    uint64_t pair0[2 * DIGEST_LANES], pair1[2 * DIGEST_LANES];
    uint64_t parents[2 * DIGEST_LANES], digest[DIGEST_LANES];
    const uint64_t* children = args.nodes + (child + 4 * i) * DIGEST_LANES;
    load_global_digest(children, pair0, nodes_aligned32);
    load_global_digest(children + DIGEST_LANES, pair0 + DIGEST_LANES, nodes_aligned32);
    load_global_digest(children + 2 * DIGEST_LANES, pair1, nodes_aligned32);
    load_global_digest(children + 3 * DIGEST_LANES, pair1 + DIGEST_LANES, nodes_aligned32);
    bjc::sha3_256<2 * DIGEST_LANES, PAD>(pair0, parents);
    bjc::sha3_256<2 * DIGEST_LANES, PAD>(pair1, parents + DIGEST_LANES);
    store_global_digest(args.nodes + (parent + 2 * i) * DIGEST_LANES, parents, nodes_aligned32);
    store_global_digest(args.nodes + (parent + 2 * i + 1) * DIGEST_LANES, parents + DIGEST_LANES,
                        nodes_aligned32);
    bjc::sha3_256<2 * DIGEST_LANES, PAD>(parents, digest);
    store_global_digest(args.nodes + (next + i) * DIGEST_LANES, digest, nodes_aligned32);
    if (args.children == 4) root(digest);
  }
}
} // namespace bjc::whir
