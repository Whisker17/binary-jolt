#include "scheduled_certificate.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_certificate;
using bjc::REDUCE_THREADS;

__global__ void __launch_bounds__(REDUCE_THREADS) scheduled_bind_kernel(ScheduledCertificate a) {
  for (uint64_t pair = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       pair < a.expression.n[0] / 2; pair += uint64_t(gridDim.x) * blockDim.x)
    scheduled_bind(a, pair);
}

__global__ void __launch_bounds__(REDUCE_THREADS) scheduled_round_kernel(ScheduledCertificate a) {
  F128 sum[COEFFICIENTS]{};
  for (uint64_t pair = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       pair < a.expression.n[0] / 2; pair += uint64_t(gridDim.x) * blockDim.x)
    scheduled_add(a, pair, sum);
  bjc::block_reduce<COEFFICIENTS>(sum, a.partials + uint64_t(blockIdx.x) * COEFFICIENTS);
}

__global__ void __launch_bounds__(REDUCE_THREADS) scheduled_reply_kernel(ScheduledCertificate a) {
  F128 sum[COEFFICIENTS]{};
  for (unsigned block = threadIdx.x; block < a.blocks; block += blockDim.x)
    for (unsigned k = 0; k <= a.degree; ++k)
      sum[k] = f128_add(sum[k], a.partials[block * COEFFICIENTS + k]);
  __shared__ F128 reduced[COEFFICIENTS];
  bjc::block_reduce<COEFFICIENTS>(sum, reduced);
  __syncthreads();
  if (threadIdx.x <= a.degree) scheduled_reply(a, threadIdx.x, reduced[threadIdx.x]);
}

__global__ void scheduled_outputs_kernel(ScheduledCertificate a) {
  scheduled_outputs(a);
}

extern "C" int bjg_record_check(const ScheduledCertificate* args, ScheduledOp op, cudaStream_t stream) {
  if (op == ScheduledOp::Bind)
    scheduled_bind_kernel<<<args->blocks, REDUCE_THREADS, 0, stream>>>(*args);
  else if (op == ScheduledOp::Round) {
    scheduled_round_kernel<<<args->blocks, REDUCE_THREADS, 0, stream>>>(*args);
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) return int(status);
    scheduled_reply_kernel<<<1, REDUCE_THREADS, 0, stream>>>(*args);
  } else
    scheduled_outputs_kernel<<<1, 1, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_certificate() {
  return int(binary_jolt_preload(scheduled_bind_kernel, scheduled_round_kernel,
                                 scheduled_reply_kernel, scheduled_outputs_kernel));
}
