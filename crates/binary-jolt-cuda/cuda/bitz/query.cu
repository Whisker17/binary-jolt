#include "query.cuh"
#include "preload.cuh"

using namespace bjc_query;
constexpr unsigned QUERY_THREADS = 256;
constexpr unsigned QUERY_WARPS = QUERY_THREADS / 32;

__global__ void __launch_bounds__(QUERY_THREADS, 2)
    binary_jolt_bitz_query_weights(const __grid_constant__ BitzQueryArgs a) {
  bjc_query::column_weights(a);
}

__device__ __forceinline__ PrimeWord warp_sum_prime(PrimeWord value,
                                                    const bjc::PrimeConstants& constants) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    PrimeWord other;
    other.lo = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(value.lo), offset);
    other.hi = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(value.hi), offset);
    value = prime_add(value, other, constants);
  }
  return value;
}

__device__ void query_reduce(const BitzQueryArgs& a, PrimeWord (&values)[2],
                             uint64_t packet, bool final) {
  __shared__ PrimeWord warps[2][QUERY_WARPS];
  for (unsigned j = 0; j < 2; ++j) {
    values[j] = warp_sum_prime(values[j], a.constants);
    if ((threadIdx.x & 31) == 0) warps[j][threadIdx.x / 32] = values[j];
  }
  __syncthreads();
  if (threadIdx.x < 2) {
    PrimeWord sum = warps[threadIdx.x][0];
    for (unsigned warp = 1; warp < QUERY_WARPS; ++warp)
      sum = prime_add(sum, warps[threadIdx.x][warp], a.constants);
    if (final) writable(a.p[9])[threadIdx.x] = bjc::prime_decode(sum, a.constants);
    else bjc_query::scratch(a)[2 * packet + threadIdx.x] = sum;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(QUERY_THREADS, 2)
    binary_jolt_bitz_query_columns(const __grid_constant__ BitzQueryArgs a) {
  bjc_query::column_sums<QUERY_THREADS>(a);
}

__global__ void __launch_bounds__(QUERY_THREADS, 2)
    binary_jolt_bitz_query_round(const __grid_constant__ BitzQueryArgs a) {
  const uint64_t packets = a.rectangles * a.tiles + 1;
  for (uint64_t packet = blockIdx.x; packet < packets; packet += gridDim.x) {
    PrimeWord sums[2]{};
    round_packet(a, packet, threadIdx.x, blockDim.x, sums);
    query_reduce(a, sums, packet, false);
  }
}

__global__ void __launch_bounds__(QUERY_THREADS, 1)
    binary_jolt_bitz_query_reduce(const __grid_constant__ BitzQueryArgs a) {
  PrimeWord sums[2]{};
  for (uint64_t packet = threadIdx.x; packet < a.rectangles * a.tiles + 1; packet += blockDim.x)
    for (unsigned j = 0; j < 2; ++j)
      sums[j] = prime_add(sums[j], bjc_query::scratch(a)[2 * packet + j], a.constants);
  query_reduce(a, sums, 0, true);
}

__global__ void __launch_bounds__(QUERY_THREADS, 2)
    binary_jolt_bitz_query_pieces(const __grid_constant__ BitzQueryArgs a) {
  for (uint64_t block = blockIdx.x; block < a.rectangles * a.tiles; block += gridDim.x) {
    const uint64_t k = block / a.tiles, tile = block % a.tiles;
    const auto view = piece(a, k);
    const auto count = piece_tasks(a, view);
    for (uint64_t i = tile * blockDim.x + threadIdx.x; i < count; i += a.tiles * blockDim.x)
      piece_task(a, view, i);
  }
}

__global__ void __launch_bounds__(QUERY_THREADS, 2)
    binary_jolt_bitz_query_tasks(const __grid_constant__ BitzQueryArgs a) {
  if (a.operation == 7) {
    if (blockIdx.x == 0 && threadIdx.x == 0) terminal(a);
    return;
  }
  const uint64_t count = prepare_tasks(a);
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += uint64_t(gridDim.x) * blockDim.x) prepare_task(a, i);
}

extern "C" int binary_jolt_launch_bitz_query(cudaStream_t stream, const BitzQueryArgs* a) {
  if (!a || !slot_valid(*a) || a->operation > 7 || !a->classes || !a->rectangles || !a->tiles ||
      a->tiles > 32 || !a->max_width || !a->columns || !a->p[1] || !a->p[4] || !a->p[5])
    return int(cudaErrorInvalidValue);
  uint64_t count = a->rectangles * a->tiles;
  if (a->operation == 0) count = a->classes * a->tiles * WEIGHT_TILES_PER_QUERY_TILE;
  if (a->operation == 1) count = ((a->columns + 7 * a->rectangles) / 8) * a->tiles;
  if (a->operation == 3) count = (prepare_tasks(*a) + QUERY_THREADS - 1) / QUERY_THREADS;
  if (a->operation == 5) ++count;
  if (a->operation == 6 || a->operation == 7) count = 1;
  const unsigned blocks = unsigned(count < 4096 ? count : 4096);
  if (a->operation == 0)
    binary_jolt_bitz_query_weights<<<blocks, QUERY_THREADS, 0, stream>>>(*a);
  else if (a->operation == 1)
    binary_jolt_bitz_query_columns<<<blocks, QUERY_THREADS, 0, stream>>>(*a);
  else if (a->operation == 5)
    binary_jolt_bitz_query_round<<<blocks, QUERY_THREADS, 0, stream>>>(*a);
  else if (a->operation == 6)
    binary_jolt_bitz_query_reduce<<<1, QUERY_THREADS, 0, stream>>>(*a);
  else if (a->operation == 2 || a->operation == 4)
    binary_jolt_bitz_query_pieces<<<blocks, QUERY_THREADS, 0, stream>>>(*a);
  else
    binary_jolt_bitz_query_tasks<<<blocks, QUERY_THREADS, 0, stream>>>(*a);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_query() {
  return int(binary_jolt_preload(binary_jolt_bitz_query_weights, binary_jolt_bitz_query_columns,
                                 binary_jolt_bitz_query_round, binary_jolt_bitz_query_reduce,
                                 binary_jolt_bitz_query_pieces, binary_jolt_bitz_query_tasks));
}
