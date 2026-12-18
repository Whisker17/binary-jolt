#include <cstdint>
#include <cuda_runtime.h>

#include "preload.cuh"

#include "f128.cuh"
#include "reduce.cuh"

using bjc::block_reduce;
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;

struct BitsColumnsArgs {
  const uint64_t* rows;
  const F128* equalities;
  F128* partials;
  uint64_t rows_len, equalities_len, partials_len, cycles, low_len, high_len, live_rows;
  F128 suffix_weight;
  uint32_t blocks, sheet;
};
struct BitsColumnsReduceArgs {
  const F128* partials;
  F128* out;
  uint64_t partials_len, blocks, out_len;
};
static_assert(sizeof(BitsColumnsArgs) == 104, "BitsColumnsArgs layout");
static_assert(sizeof(BitsColumnsReduceArgs) == 40, "BitsColumnsReduceArgs layout");

// Transposes the 8x8 bit matrix whose byte i is row i: bit 8i + b moves to 8b + i.
__device__ __forceinline__ uint64_t transpose8(uint64_t x) {
  uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull;
  x ^= t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull;
  x ^= t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull;
  return x ^ t ^ (t << 28);
}

constexpr uint32_t BITS_GROUP = 8;
constexpr uint32_t BITS_WARPS = THREADS / 32;

// Each block stages tiles of 256 rows and their weights, zero past the last cycle.
// Each warp takes groups of eight rows: it tabulates the 256 subset sums of the
// group's weights, and lane `l` adds to each of its columns `8l..8l + 7` the entry
// that column's eight bits select. The warps' sums are added once per block.
__global__ void binary_jolt_bits_columns(BitsColumnsArgs args) {
  __shared__ uint64_t rows[THREADS][4];
  __shared__ F128 weights[THREADS];
  __shared__ F128 tables[BITS_WARPS][256];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  F128 sums[BITS_GROUP] = {};
  const uint64_t stride = uint64_t(gridDim.x) * THREADS;
  for (uint64_t base = uint64_t(blockIdx.x) * THREADS; base < args.live_rows; base += stride) {
    const uint64_t cycle = base + threadIdx.x;
    const bool live = cycle < args.live_rows;
    const uint64_t* row = args.rows + 4 * (uint64_t(args.sheet) * args.cycles + cycle);
#pragma unroll
    for (uint32_t word = 0; word < 4; ++word) rows[threadIdx.x][word] = live ? row[word] : 0;
    weights[threadIdx.x] = live ? f128_mul(args.equalities[cycle % args.low_len],
                                           args.equalities[args.low_len + cycle / args.low_len])
                                : F128{0, 0};
    __syncthreads();
    const uint64_t count = args.live_rows - base < THREADS ? args.live_rows - base : THREADS;
    for (uint32_t first = warp * BITS_GROUP; first < count; first += THREADS / 32 * BITS_GROUP) {
      F128 low = {0, 0};
#pragma unroll
      for (uint32_t i = 0; i < 5; ++i) {
        const uint64_t keep = 0 - uint64_t((lane >> i) & 1);
        low = f128_add(low, F128{weights[first + i].lo & keep, weights[first + i].hi & keep});
      }
      // Gray order: entry `32 g + lane`, `g = k ^ (k >> 1)`, adds one weight to the last.
      F128 high = {0, 0};
#pragma unroll
      for (uint32_t k = 0; k < 8; ++k) {
        if (k) high = f128_add(high, weights[first + 5 + __ffs(k) - 1]);
        tables[warp][32 * (k ^ (k >> 1)) + lane] = f128_add(low, high);
      }
      __syncwarp();
      // Byte `l` of a row holds columns `8l..8l + 7`.
      uint64_t bits = 0;
#pragma unroll
      for (uint32_t i = 0; i < BITS_GROUP; ++i)
        bits |= uint64_t(reinterpret_cast<const uint8_t*>(rows[first + i])[lane]) << (8 * i);
      bits = transpose8(bits);
#pragma unroll
      for (uint32_t b = 0; b < BITS_GROUP; ++b)
        sums[b] = f128_add(sums[b], tables[warp][(bits >> (8 * b)) & 0xff]);
      __syncwarp();
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t b = 0; b < BITS_GROUP; ++b) tables[warp][BITS_GROUP * lane + b] = sums[b];
  __syncthreads();
  F128 sum = {0, 0};
#pragma unroll
  for (uint32_t w = 0; w < BITS_WARPS; ++w) sum = f128_add(sum, tables[w][threadIdx.x]);
  if (blockIdx.x == 0 && args.live_rows < args.cycles) {
    const uint64_t row = uint64_t(args.sheet) * args.cycles + args.live_rows;
    const uint64_t word = args.rows[4 * row + threadIdx.x / 64];
    if ((word >> (threadIdx.x % 64)) & 1) sum = f128_add(sum, args.suffix_weight);
  }
  args.partials[uint64_t(blockIdx.x) * THREADS + threadIdx.x] = sum;
}

__global__ void binary_jolt_bits_columns_reduce(BitsColumnsReduceArgs args) {
  F128 value[1] = {{0, 0}};
  for (uint64_t block = threadIdx.x; block < args.blocks; block += blockDim.x) {
    value[0] = f128_add(value[0], args.partials[THREADS * block + blockIdx.x]);
  }
  block_reduce<1>(value, args.out + blockIdx.x);
}

static uint64_t grid(uint64_t work) {
  const uint64_t blocks = work / THREADS + uint64_t(work % THREADS != 0);
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}

static bool power_of_two(uint64_t value) { return value != 0 && (value & (value - 1)) == 0; }

extern "C" int binary_jolt_launch_bits_columns(cudaStream_t stream, const BitsColumnsArgs* args) {
  if (args == nullptr || !power_of_two(args->cycles) || args->cycles > UINT64_MAX / 4 ||
      !power_of_two(args->low_len) || !power_of_two(args->high_len) ||
      args->low_len > args->cycles || args->high_len != args->cycles / args->low_len ||
      args->rows == nullptr || args->equalities == nullptr || args->partials == nullptr ||
      args->rows_len < 4 * args->cycles || args->rows_len > UINT64_MAX / sizeof(uint64_t) ||
      args->equalities_len > UINT64_MAX / sizeof(F128) ||
      args->low_len > args->equalities_len ||
      args->high_len > args->equalities_len - args->low_len ||
      args->partials_len > UINT64_MAX / sizeof(F128) ||
      args->live_rows == 0 || args->live_rows > args->cycles ||
      args->blocks != grid(args->live_rows) || args->partials_len < uint64_t(args->blocks) * THREADS ||
      args->sheet >= 2 || uint64_t(args->sheet + 1) > args->rows_len / (4 * args->cycles) ||
      args->equalities == args->partials ||
      reinterpret_cast<const void*>(args->rows) == args->equalities ||
      reinterpret_cast<const void*>(args->rows) == args->partials) return int(cudaErrorInvalidValue);
  binary_jolt_bits_columns<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bits_columns_reduce(cudaStream_t stream, const BitsColumnsReduceArgs* args) {
  if (args == nullptr || args->blocks == 0 || args->blocks > MAX_BLOCKS ||
      args->partials == nullptr || args->out == nullptr || args->partials == args->out ||
      args->partials_len > UINT64_MAX / sizeof(F128) ||
      args->partials_len < args->blocks * THREADS ||
      args->out_len > UINT64_MAX / sizeof(F128) || args->out_len < THREADS)
    return int(cudaErrorInvalidValue);
  binary_jolt_bits_columns_reduce<<<THREADS, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_tail() {
  return binary_jolt_preload(binary_jolt_bits_columns, binary_jolt_bits_columns_reduce);
}
