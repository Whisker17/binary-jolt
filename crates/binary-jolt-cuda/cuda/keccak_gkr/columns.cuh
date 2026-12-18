#pragma once

#ifdef __CUDACC__
namespace bjk {
namespace columns {

// Four independent nonces per warp. Lanes 0..4 of each octet own one
// column each. The other lanes participate in every shuffle.
__device__ __forceinline__ uint64_t read(uint64_t word, unsigned source) {
  return __shfl_sync(0xffffffffu, static_cast<unsigned long long>(word), source, 8);
}

struct Five {
  uint64_t v[5];
};

// Register indices must stay constant even when the shift varies by lane.
__device__ __forceinline__ Five shift(Five a, unsigned amount) {
#pragma unroll
  for (unsigned d = 1; d <= 4; d *= 2) {
    Five tmp;
#pragma unroll
    for (unsigned i = 0; i < 5; ++i)
      tmp.v[i] = (amount & d) ? a.v[(i + d) % 5] : a.v[i];
    a = tmp;
  }
  return a;
}

__device__ __forceinline__ uint64_t rotate(uint64_t v, unsigned n) {
  const unsigned lo = unsigned(v), hi = unsigned(v >> 32);
  const unsigned a = __funnelshift_l(hi, lo, n);
  const unsigned b = __funnelshift_l(lo, hi, n);
  return uint64_t(n < 32 ? a : b) | (uint64_t(n < 32 ? b : a) << 32);
}

// Each row fits in one immediate. A lane-dependent switch here would
// send the five columns through different branches before every batch.
__device__ constexpr unsigned rho_row(unsigned y) {
  constexpr auto rho = bjg::kKeccakRho;
  unsigned packed = 0;
  for (unsigned x = 0; x < 5; ++x) packed |= rho.lanes[5 * y + x] << (6 * x);
  return packed;
}

__device__ __forceinline__ Five permute(Five a, unsigned x) {
  constexpr unsigned rows[] = {rho_row(0), rho_row(1), rho_row(2), rho_row(3), rho_row(4)};
  unsigned rotation[5], source[5], column[5];
#pragma unroll
  for (unsigned k = 0; k < 5; ++k) {
    rotation[k] = (rows[k] >> (6 * x)) & 63u;
    source[k] = (3 * x + k) % 5;
    column[k] = (x + 5 - k) % 5;
  }
#pragma unroll 2
  for (unsigned round = 0; round < 24; ++round) {
    const uint64_t parity = a.v[0] ^ a.v[1] ^ a.v[2] ^ a.v[3] ^ a.v[4];
    const uint64_t d = read(parity, (x + 4) % 5) ^ rotl(read(parity, (x + 1) % 5), 1);
    // After pi, lane x has row x. Column k of that row came from
    // (3*x+k, k) before pi. Chi now needs only register operands.
    Five b, row;
#pragma unroll
    for (unsigned k = 0; k < 5; ++k)
      b.v[k] = read(rotate(a.v[k] ^ d, rotation[k]), source[k]);
#pragma unroll
    for (unsigned k = 0; k < 5; ++k)
      row.v[k] = b.v[k] ^ (~b.v[(k + 1) % 5] & b.v[(k + 2) % 5]);
    if (!x) row.v[0] ^= bjg::kKeccakRound[round];

    // Transpose through diagonals. Register k in row y holds column y+k.
    // Lane x gathers from y=x-k, then restores ascending row order.
    const Five diagonal = shift(row, x);
    Five gathered;
#pragma unroll
    for (unsigned k = 0; k < 5; ++k)
      gathered.v[k] = read(diagonal.v[k], column[k]);
    const Five ordered = shift(gathered, x);
#pragma unroll
    for (unsigned k = 0; k < 5; ++k) a.v[k] = ordered.v[(5 - k) % 5];
  }
  return a;
}

}  // namespace columns
}  // namespace bjk
#endif
