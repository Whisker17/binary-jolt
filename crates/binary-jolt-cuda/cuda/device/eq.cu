// Equality tables: `out[x] = scale * eq(point, x)` for `x < len`, where point
// coordinate i pairs with bit i of x, the convention of
// `binary_jolt_kernels::round::eq::eq_table`. One launch builds up to two tables
// (`blockIdx.y` picks the job), which is what a split (Gruen) eq needs.
//
// Each entry costs one multiplication: x splits into its low kEqLowVars bits l and
// the rest h, and eq(point, x) = high[h] * low[l]. A block computes the low factors
// once in shared memory and the high factors of each 256-entry chunk of h, so the
// factor products add a few multiplications per thread per chunk.

#include "launch.cuh"

namespace bjg {

constexpr unsigned kEqLowVars = 8;
constexpr unsigned kEqMaxVars = 64;
static_assert(1u << kEqLowVars == kBlockThreads, "one low factor per thread");

// `EqJob` in `src/device/ffi.rs`; the field order and types must match it.
struct EqJob {
  const F128* point;
  uint32_t vars;
  uint64_t len;
  const F128* scale;
  uint64_t scale_lo, scale_hi;
  F128* out;
};

struct EqJobs {
  EqJob job[2];
};

__device__ __forceinline__ F128 eq_factor(F128 coordinate, uint64_t bit) {
  return bit ? coordinate : F128{coordinate.lo ^ 1, coordinate.hi};
}

__host__ __device__ inline unsigned eq_low_vars(const EqJob& job) {
  return job.vars < kEqLowVars ? job.vars : kEqLowVars;
}

// The number of distinct high indices h below `len`.
__host__ __device__ inline uint64_t eq_highs(const EqJob& job) {
  const unsigned low_vars = eq_low_vars(job);
  return (job.len + (uint64_t(1) << low_vars) - 1) >> low_vars;
}

__global__ void eq_kernel(EqJobs jobs, F128Mul mul) {
  const EqJob job = jobs.job[blockIdx.y];
  __shared__ F128 point[kEqMaxVars];
  __shared__ F128 low[kBlockThreads];
  __shared__ F128 high[kBlockThreads];
  const unsigned t = threadIdx.x;
  const unsigned low_vars = eq_low_vars(job);
  const unsigned high_vars = job.vars - low_vars;
  const uint64_t low_len = uint64_t(1) << low_vars;
  const uint64_t highs = eq_highs(job);
  const F128 scale = scalar(job.scale, f128_from(job.scale_lo, job.scale_hi));
  if (t < job.vars) point[t] = job.point[t];
  __syncthreads();
  if (t < low_len) {
    F128 acc = {1, 0};
    for (unsigned i = 0; i < low_vars; ++i) {
      const F128 f = eq_factor(point[i], (t >> i) & 1);
      acc = i == 0 ? f : mul(acc, f);
    }
    low[t] = acc;
  }
  const uint64_t chunks = (highs + kBlockThreads - 1) / kBlockThreads;
  for (uint64_t c = blockIdx.x; c < chunks; c += gridDim.x) {
    __syncthreads();
    const uint64_t h = c * kBlockThreads + t;
    if (h < highs) {
      F128 acc = scale;
      for (unsigned i = 0; i < high_vars; ++i)
        acc = mul(acc, eq_factor(point[low_vars + i], (h >> i) & 1));
      high[t] = acc;
    }
    __syncthreads();
    const uint64_t base = c * kBlockThreads << low_vars;
    for (uint64_t k = t; k < (kBlockThreads << low_vars); k += kBlockThreads) {
      const uint64_t x = base + k;
      if (x < job.len) job.out[x] = mul(high[k >> low_vars], low[k & (low_len - 1)]);
    }
  }
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_eq_tables(const EqJob* jobs, uint32_t count, void* stream) {
  EqJobs batch = {};
  uint64_t chunks = 1;
  for (uint32_t i = 0; i < count && i < 2; ++i) {
    batch.job[i] = jobs[i];
    const uint64_t job_chunks = (eq_highs(jobs[i]) + kBlockThreads - 1) / kBlockThreads;
    if (job_chunks > chunks) chunks = job_chunks;
  }
  const dim3 grid(unsigned(chunks < kMaxBlocks ? chunks : kMaxBlocks), count);
  eq_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(batch, multiplier());
  return cudaGetLastError();
}
