#include <cuda_runtime.h>
#include "partials.cuh"
#include "preload.cuh"

constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;
constexpr uint64_t PARTIAL_STAGED_RUNS = 128;

__global__ void __launch_bounds__(THREADS) binary_jolt_bitz_partial_tensor_subsets(BitzTensorSubsetArgs a) {
  __shared__ bjc::PrimeWord table[256];
  __shared__ bjc::PrimeWord lift;
  const uint64_t groups = a.rows >> bjc::bitz_log2_exact(a.width);
  for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
    if (threadIdx.x == 0) table[0] = {0, 0};
    __syncthreads();
    for (unsigned bit = 0; bit < a.width; ++bit) {
      if (threadIdx.x == 0) lift = bjc::bitz_tensor_lift(a, group * a.width + bit);
      __syncthreads();
      const unsigned mask = 1u << bit;
      if (threadIdx.x < mask) bjc::bitz_partial_subset_step(table, lift, mask, threadIdx.x);
      __syncthreads();
    }
    if (threadIdx.x < (1u << a.width))
      a.tables[(group << a.width) + threadIdx.x] = table[threadIdx.x];
    __syncthreads();
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_bitz_partial_resident_columns(BitzResidentColumnArgs a) {
  extern __shared__ uint64_t runs[];
  const bool stage = a.view.compact == 1 && a.view.rectangles <= PARTIAL_STAGED_RUNS;
  if (stage) {
    for (uint64_t i = threadIdx.x; i < a.view.rectangles; i += blockDim.x)
      bjc::bitz_run(a.view, i, runs + bjc::BITZ_RUN_WORDS * i);
    __syncthreads();
  }
  const uint64_t* staged = stage ? runs : nullptr;
  const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
  for (uint64_t column = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       column < a.columns; column += step)
    bjc::bitz_store_partial(a, column, staged);
}

__global__ void __launch_bounds__(THREADS) binary_jolt_bitz_partial_zero_rows(BitzZeroRowsArgs a) {
  const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
  for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < a.words; index += step)
    a.output[a.offset + index] = 0;
}

static bool power_of_two(uint64_t n) { return n && !(n & (n - 1)); }
static uint64_t grid_for(uint64_t n) {
  const uint64_t blocks = n / THREADS + (n % THREADS != 0);
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}
static bool valid_rows(uint64_t rows, unsigned width) {
  return power_of_two(rows) && width == (rows < 8 ? rows : 8) &&
         rows <= UINT64_MAX / ((uint64_t(1) << width) / width) / sizeof(bjc::PrimeWord);
}

static uint64_t subset_grid(uint64_t groups) { return groups < MAX_BLOCKS ? groups : MAX_BLOCKS; }

extern "C" int binary_jolt_launch_bitz_partial_tensor_subsets(cudaStream_t stream,
                                                               const BitzTensorSubsetArgs* a) {
  if (!a || !a->factors || !a->tables || a->factors == a->tables || a->reserved ||
      !valid_rows(a->rows, a->width) || a->row_log >= 64 ||
      (uint64_t(1) << a->row_log) != a->rows || !a->constants.q.hi ||
      !(a->constants.q.lo & 1) ||
      (a->row_log && (a->constants.q.hi >> (64 - a->row_log))) ||
      a->blocks != subset_grid(a->rows / a->width)) return int(cudaErrorInvalidValue);
  binary_jolt_bitz_partial_tensor_subsets<<<a->blocks, THREADS, 0, stream>>>(*a);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_partial_resident_columns(cudaStream_t stream,
                                                                const BitzResidentColumnArgs* a) {
  if (!a || !a->view.p[0] || !a->tables || !a->output || !valid_rows(a->rows, a->width) ||
      !power_of_two(a->columns) || a->columns > UINT64_MAX / a->rows ||
      a->columns > (UINT64_MAX - a->output_word) / 2 || a->output_word > UINT64_MAX / 64 ||
      a->blocks != grid_for(a->columns) || a->view.compact > 1 ||
      reinterpret_cast<const void*>(a->tables) == a->output) return int(cudaErrorInvalidValue);
  for (unsigned i = 0; i < (a->view.compact ? 3 : 1); ++i)
    if (reinterpret_cast<const void*>(a->view.p[i]) == a->tables) return int(cudaErrorInvalidValue);
  if (a->view.compact) {
    if (!a->view.p[1] || !a->view.p[2] || !a->view.rectangles || a->view.bit_offset)
      return int(cudaErrorInvalidValue);
    for (unsigned i = 0; i < 3; ++i)
      if (reinterpret_cast<const void*>(a->view.p[i]) == a->output) return int(cudaErrorInvalidValue);
  } else {
    const uint64_t bits = a->rows * a->columns;
    if (a->view.p[1] || a->view.p[2] || a->view.rectangles || a->view.bit_offset % 64 ||
        a->view.bit_offset > UINT64_MAX - bits ||
        (reinterpret_cast<const void*>(a->view.p[0]) == a->output &&
         a->view.bit_offset + bits > a->output_word * 64)) return int(cudaErrorInvalidValue);
  }
  const size_t runs_bytes =
      a->view.compact == 1 && a->view.rectangles <= PARTIAL_STAGED_RUNS
          ? size_t(a->view.rectangles) * bjc::BITZ_RUN_WORDS * sizeof(uint64_t)
          : 0;
  binary_jolt_bitz_partial_resident_columns<<<a->blocks, THREADS, runs_bytes, stream>>>(*a);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_partial_zero_rows(cudaStream_t stream,
                                                         const BitzZeroRowsArgs* a) {
  if (!a || !a->output || !a->words || a->words > UINT64_MAX / sizeof(uint64_t) ||
      a->offset > UINT64_MAX / sizeof(uint64_t) - a->words ||
      a->blocks != grid_for(a->words) || a->reserved) return int(cudaErrorInvalidValue);
  binary_jolt_bitz_partial_zero_rows<<<a->blocks, THREADS, 0, stream>>>(*a);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_partials() {
  return binary_jolt_preload(binary_jolt_bitz_partial_tensor_subsets,
      binary_jolt_bitz_partial_resident_columns,
      binary_jolt_bitz_partial_zero_rows);
}
