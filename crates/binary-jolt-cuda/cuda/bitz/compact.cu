#include "compact.cuh"
#include "preload.cuh"

using namespace bjc_compact;
constexpr unsigned COMPACT_THREADS = 128;

__device__ void compact_reduce(const BitzCompactArgs& a, PrimeWord values[2], bool final) {
  __shared__ PrimeWord scratch[2][COMPACT_THREADS];
  for (unsigned k = 0; k < 2; ++k) scratch[k][threadIdx.x] = values[k];
  __syncthreads();
  for (unsigned stride = COMPACT_THREADS / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      for (unsigned k = 0; k < 2; ++k)
        scratch[k][threadIdx.x] =
            prime_add(scratch[k][threadIdx.x], scratch[k][threadIdx.x + stride], a.constants);
    __syncthreads();
  }
  if (threadIdx.x < 2) {
    const auto value = scratch[threadIdx.x][0];
    if (final)
      writable(a.p[9])[threadIdx.x] = bjc::prime_decode(value, a.constants);
    else
      writable(a.p[8])[2 * blockIdx.x + threadIdx.x] = value;
  }
}
__global__ void __launch_bounds__(COMPACT_THREADS)
    binary_jolt_bitz_compact_round(BitzCompactArgs a) {
  PrimeWord sums[2]{};
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.n[0];
       i += uint64_t(gridDim.x) * blockDim.x) {
    PrimeWord values[2];
    round_task(a, i, values);
    for (unsigned k = 0; k < 2; ++k) sums[k] = prime_add(sums[k], values[k], a.constants);
  }
  compact_reduce(a, sums, gridDim.x == 1);
}
__global__ void __launch_bounds__(COMPACT_THREADS)
    binary_jolt_bitz_compact_reduce(BitzCompactArgs a) {
  PrimeWord sums[2]{};
  for (uint64_t block = threadIdx.x; block < a.n[7]; block += blockDim.x)
    for (unsigned k = 0; k < 2; ++k)
      sums[k] = prime_add(sums[k], fields(a.p[8])[2 * block + k], a.constants);
  compact_reduce(a, sums, true);
}
__global__ void __launch_bounds__(COMPACT_THREADS)
    binary_jolt_bitz_compact_tasks(BitzCompactArgs a) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.n[0];
       i += uint64_t(gridDim.x) * blockDim.x)
    task(a, i);
}

// The numerical kernels supply two endpoint statistics. Carry the normalized
// claim forward on the same stream, then write the canonical transcript wire.
__global__ void binary_jolt_bitz_fq_wire(
    bjc::PrimeConstants constants, const PrimeWord* statistics, PrimeWord* polynomial,
    const PrimeWord* previous, PrimeWord* wire, PrimeWord tau, PrimeWord inverse,
    unsigned form) {
  const bjc_recipe::PrimeOps ops{constants};
  auto claim = polynomial[0];
  if (previous) {
    const auto r = *previous;
    claim = ops.add(claim, ops.mul(r, ops.add(polynomial[1], ops.mul(r, polynomial[2]))));
  }
  const PrimeWord sums[2]{bjc::prime_encode(statistics[0], constants),
                          bjc::prime_encode(statistics[1], constants)};
  if (form == 0) {
    bjc_recipe::fq_query(ops, &claim, sums, polynomial);
  } else if (form == 1) {
    bjc_recipe::fq_zerocheck_zero(ops, &tau, &claim, sums, &inverse, sums + 1, polynomial);
  } else {
    bjc_recipe::fq_zerocheck_one(ops, &tau, &claim, sums, &inverse, sums + 1, polynomial);
  }
  wire[0] = bjc::prime_decode(polynomial[form == 0 ? 0 : 1], constants);
  wire[1] = bjc::prime_decode(polynomial[2], constants);
  wire[2] = bjc::prime_decode(polynomial[form == 0 ? 1 : 0], constants);
}

extern "C" int binary_jolt_launch_bitz_fq_wire(
    cudaStream_t stream, const bjc::PrimeConstants* constants, const PrimeWord* statistics,
    PrimeWord* polynomial, const PrimeWord* previous, PrimeWord* wire,
    PrimeWord tau, PrimeWord inverse, unsigned form) {
  binary_jolt_bitz_fq_wire<<<1, 1, 0, stream>>>(
      *constants, statistics, polynomial, previous, wire, tau, inverse, form);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_compact(cudaStream_t stream, const BitzCompactArgs* a) {
  if (!a || !slot_valid(*a) || !a->n[0] || !a->p[1] || !a->p[2] || !a->p[4])
    return int(cudaErrorInvalidValue);
  switch (a->operation) {
    case CompactOperation::FirstRound:
    case CompactOperation::Round:
      if (!a->n[7] || a->n[7] > 4096 || !a->p[7] || !a->p[a->n[7] == 1 ? 9 : 8])
        return int(cudaErrorInvalidValue);
      binary_jolt_bitz_compact_round<<<unsigned(a->n[7]), COMPACT_THREADS, 0, stream>>>(*a);
      break;
    case CompactOperation::Reduce:
      if (a->n[7] < 2 || !a->p[8] || !a->p[9]) return int(cudaErrorInvalidValue);
      binary_jolt_bitz_compact_reduce<<<1, COMPACT_THREADS, 0, stream>>>(*a);
      break;
    case CompactOperation::Equality:
    case CompactOperation::Bind:
    case CompactOperation::Terminal:
    case CompactOperation::WideForms: {
      const uint64_t count = (a->n[0] + COMPACT_THREADS - 1) / COMPACT_THREADS;
      const unsigned blocks = unsigned(count < 4096 ? count : 4096);
      binary_jolt_bitz_compact_tasks<<<blocks, COMPACT_THREADS, 0, stream>>>(*a);
      break;
    }
    default:
      return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_preload_bitz_compact() {
  return int(binary_jolt_preload(binary_jolt_bitz_compact_round, binary_jolt_bitz_compact_reduce,
                                 binary_jolt_bitz_compact_tasks, binary_jolt_bitz_fq_wire));
}
