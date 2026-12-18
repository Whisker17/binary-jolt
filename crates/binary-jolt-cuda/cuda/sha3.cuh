// The 256-bit SHA3-256 or Keccak-256 digest of whole 64-bit lanes: Keccak-f[1600]
// over a fully unrolled state whose every index is a compile-time constant, so the
// 25 lanes stay in registers; the 136-byte rate; the domain pad byte and final
// 0x80 bit. Lanes are little-endian, as `binary_jolt_verifier::whir::merkle` reads
// them, and the digest is the first four state lanes.

#pragma once
#include <cstdint>
#ifndef BJC_DUPLEX_HOST
#include <cuda_runtime.h>
#endif

namespace bjc {

// The domain pad bytes of SHA3-256 and Keccak-256, as `HashSuite::domain_pad`
// in binary-jolt-verifier defines them.
constexpr uint8_t SHA3_PAD = 0x06;
constexpr uint8_t KECCAK_PAD = 0x01;

// SHA3-256 digest rate. The transcript duplex rate is DUPLEX_RATE_LANES, which matches
// binary_jolt_transcript::LANE_RATE_BYTES / 8.
constexpr unsigned SHA3_RATE = 17;
constexpr unsigned DUPLEX_RATE_LANES = 16;

__host__ __device__ __forceinline__ uint64_t rotl64(uint64_t x, unsigned n) {
  return (x << n) | (x >> ((64 - n) & 63));
}

struct KeccakRoundConstants {
  uint64_t values[24];
};

__host__ __device__ constexpr KeccakRoundConstants keccak_round_constants() {
  return {{
      0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808Aull, 0x8000000080008000ull,
      0x000000000000808Bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
      0x000000000000008Aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000Aull,
      0x000000008000808Bull, 0x800000000000008Bull, 0x8000000000008089ull, 0x8000000000008003ull,
      0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800Aull, 0x800000008000000Aull,
      0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull,
  }};
}

// Lane (x, y) is a[x + 5 y].
__host__ __device__ __forceinline__ void keccak_round(uint64_t (&a)[25], uint64_t rc) {
  uint64_t c[5];
#pragma unroll
  for (unsigned x = 0; x < 5; ++x) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
#pragma unroll
  for (unsigned x = 0; x < 5; ++x) {
    const uint64_t d = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1);
#pragma unroll
    for (unsigned y = 0; y < 25; y += 5) a[x + y] ^= d;
  }
  // rho and pi: lane (x, y) rotates into (y, 2x + 3y).
  uint64_t b[25];
  b[0] = a[0];
  b[10] = rotl64(a[1], 1);
  b[20] = rotl64(a[2], 62);
  b[5] = rotl64(a[3], 28);
  b[15] = rotl64(a[4], 27);
  b[16] = rotl64(a[5], 36);
  b[1] = rotl64(a[6], 44);
  b[11] = rotl64(a[7], 6);
  b[21] = rotl64(a[8], 55);
  b[6] = rotl64(a[9], 20);
  b[7] = rotl64(a[10], 3);
  b[17] = rotl64(a[11], 10);
  b[2] = rotl64(a[12], 43);
  b[12] = rotl64(a[13], 25);
  b[22] = rotl64(a[14], 39);
  b[23] = rotl64(a[15], 41);
  b[8] = rotl64(a[16], 45);
  b[18] = rotl64(a[17], 15);
  b[3] = rotl64(a[18], 21);
  b[13] = rotl64(a[19], 8);
  b[14] = rotl64(a[20], 18);
  b[24] = rotl64(a[21], 2);
  b[9] = rotl64(a[22], 61);
  b[19] = rotl64(a[23], 56);
  b[4] = rotl64(a[24], 14);
#pragma unroll
  for (unsigned y = 0; y < 25; y += 5) {
#pragma unroll
    for (unsigned x = 0; x < 5; ++x) {
      a[y + x] = b[y + x] ^ (~b[y + (x + 1) % 5] & b[y + (x + 2) % 5]);
    }
  }
  a[0] ^= rc;
}

__host__ __device__ __forceinline__ void keccak_f1600(uint64_t (&a)[25]) {
  constexpr auto constants = keccak_round_constants();
#pragma unroll
  for (unsigned round = 0; round < 24; ++round) keccak_round(a, constants.values[round]);
}

// The digest with domain pad byte `PAD` of `LANES` little-endian lanes read from `words`.
template <unsigned LANES, uint8_t PAD>
__host__ __device__ __forceinline__ void sha3_256(const uint64_t* __restrict__ words,
                                                  uint64_t digest[4]) {
  uint64_t a[25];
#pragma unroll
  for (unsigned i = 0; i < 25; ++i) a[i] = 0;
#pragma unroll
  for (unsigned i = 0; i < LANES; ++i) {
    a[i % SHA3_RATE] ^= words[i];
    if (i % SHA3_RATE == SHA3_RATE - 1) keccak_f1600(a);
  }
  static_assert(PAD == SHA3_PAD || PAD == KECCAK_PAD, "unsupported digest pad");
  a[LANES % SHA3_RATE] ^= PAD;
  a[SHA3_RATE - 1] ^= 0x8000000000000000ull;
  keccak_f1600(a);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) digest[i] = a[i];
}

}  // namespace bjc
