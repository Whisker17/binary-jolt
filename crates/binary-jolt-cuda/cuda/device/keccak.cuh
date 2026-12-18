#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace bjg {

static __device__ __constant__ const uint64_t kKeccakRound[24] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
    0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
    0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
    0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
    0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull,
};

struct KeccakRho {
  unsigned lanes[25];
};
constexpr KeccakRho kKeccakRho{{
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
}};

constexpr unsigned kSpongeWarp = 0xffffffffu;

static __device__ __forceinline__ uint64_t lane_read(uint64_t word, unsigned source) {
  return __shfl_sync(kSpongeWarp, static_cast<unsigned long long>(word), source);
}

static __device__ __forceinline__ uint64_t rotate_lane(uint64_t word, unsigned amount) {
  return (word << amount) | (word >> ((64 - amount) & 63));
}

// Each lane holds one word at x + 5*y. Lanes 25..31 participate in shuffles.
static __device__ __noinline__ uint64_t permute_sponge(uint64_t word, unsigned lane) {
  const unsigned index = lane < 25 ? lane : 0;
  const unsigned x = index % 5, y = index / 5;
  const unsigned next = (x + 1) % 5, next2 = (x + 2) % 5, prev = (x + 4) % 5;
  // NVCC needs a device-side table for the lane-dependent lookup.
  constexpr auto rho = kKeccakRho;
  const unsigned rotation = rho.lanes[index], pi_source = (x + 3 * y) % 5 + 5 * x;
#pragma unroll
  for (unsigned r = 0; r < 24; ++r) {
    const uint64_t column = lane_read(word, x) ^ lane_read(word, x + 5) ^
                            lane_read(word, x + 10) ^ lane_read(word, x + 15) ^
                            lane_read(word, x + 20);
    const uint64_t d = lane_read(column, prev) ^ rotate_lane(lane_read(column, next), 1);
    const uint64_t b = lane_read(rotate_lane(word ^ d, rotation), pi_source);
    word = b ^ (~lane_read(b, 5 * y + next) & lane_read(b, 5 * y + next2));
    if (lane == 0) word ^= kKeccakRound[r];
  }
  return word;
}

}  // namespace bjg
