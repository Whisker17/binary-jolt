#include <cuda_runtime.h>
#include "preload.cuh"
#include "witness.cuh"

using namespace bjc_witness;

__global__ void bitz_pack_records(const __grid_constant__ Args args) {
  const U rank = U(blockIdx.x) * blockDim.x + threadIdx.x;
  if (rank < args.count) pack(args, rank);
}

extern "C" int binary_jolt_launch_bitz_witness(cudaStream_t stream, const Args* args) {
  bitz_pack_records<<<unsigned((args->count + 255) / 256), 256, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_witness() {
  return int(binary_jolt_preload(bitz_pack_records));
}
