#pragma once

// Each half warp loads 16 columns of 16 four-row groups. Exchange the
// off-diagonal quadrants of the 16x16 array of four-bit entries, one axis bit
// at a time, to give each lane one group's column stripe.
__device__ __forceinline__ uint64_t transpose_stripe(uint64_t bits, unsigned column) {
#pragma unroll
  for (unsigned distance = 1; distance < STRIPE_COLUMNS; distance <<= 1) {
    const unsigned shift = distance * STRIPE_ROWS;
    uint64_t low = 0;
#pragma unroll
    for (unsigned i = 0; i < STRIPE_COLUMNS * STRIPE_ROWS; i += 2 * shift)
      low |= ((1ull << shift) - 1) << i;
    const uint64_t peer = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(bits), distance);
    const uint64_t high = low << shift;
    bits = column & distance ? (bits & high) | ((peer & high) >> shift)
                             : (bits & low) | ((peer & low) << shift);
  }
  return bits;
}

__global__ void __launch_bounds__(TREE_THREADS) binary_jolt_bitz_tree_stripes(BitzTreeArgs a) {
  extern __shared__ uint64_t runs[];
  bjc::BitzBitReader reader{stage_runs(a, runs), ~uint64_t(0)};
  const BitzBitViewArgs view = bit_view(a);
  const uint64_t clusters = a.n[1] / (STRIPE_ROWS * STRIPE_COLUMNS);
  const unsigned cluster_log = log2_exact(clusters);
  auto* stripes = reinterpret_cast<uint64_t*>(a.p[4]);
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.n[0];
       i += uint64_t(gridDim.x) * blockDim.x) {
    const unsigned lane = unsigned(i % STRIPE_COLUMNS);
    const uint64_t cluster = i / STRIPE_COLUMNS;
    const uint64_t stripe = cluster >> cluster_log;
    const uint64_t group = (cluster & (clusters - 1)) * STRIPE_COLUMNS;
    const uint64_t bit = (stripe * STRIPE_COLUMNS + lane) * a.n[1] + group * STRIPE_ROWS;
    const uint64_t column = bjc::bitz_bits(view, bit, STRIPE_COLUMNS * STRIPE_ROWS, reader);
    stripes[stripe_index(a.n[1], stripe, group + lane)] = transpose_stripe(column, lane);
  }
}
