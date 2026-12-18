#include "projection.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_projection;

__global__ void binary_jolt_records_split_partials(Args a) {
  for (U task = blockIdx.x; task < a.count * a.tiles; task += gridDim.x) {
    F128 sums[] = {split_partial(a, task, threadIdx.x, Threads)};
    bjc::block_reduce(sums, a.scratch() + task);
    __syncthreads();
  }
}

__global__ void binary_jolt_records_split_reply(Args a) {
  for (U job = blockIdx.x; job < a.jobs; job += gridDim.x) {
    F128 sums[] = {split_reply(a, job, threadIdx.x, Threads)};
    bjc::block_reduce(sums, a.replies() + job);
    __syncthreads();
  }
}

extern "C" int binary_jolt_launch_bitz_records_projection(cudaStream_t stream, const Args* request) {
  const auto a = *request;
  const auto blocks = [](U count) { return unsigned(count < MaxBlocks ? count : MaxBlocks); };
  if (a.count) {
    binary_jolt_records_split_partials<<<blocks(a.count * a.tiles), Threads, 0, stream>>>(a);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
  }
  binary_jolt_records_split_reply<<<blocks(a.jobs), Threads, 0, stream>>>(a);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_records_projection() {
  return int(binary_jolt_preload(binary_jolt_records_split_partials, binary_jolt_records_split_reply));
}
