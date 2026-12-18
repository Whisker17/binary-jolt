#pragma once
#include <cuda_runtime.h>

// Attribute queries load lazy kernel code without executing it. Run before any
// proof stream is exposed, since a first-use load may synchronize the context.
template <typename... Kernels>
cudaError_t binary_jolt_preload(Kernels... kernels) {
  cudaFuncAttributes attributes{};
  cudaError_t status = cudaSuccess;
  ((status == cudaSuccess ? status = cudaFuncGetAttributes(&attributes, kernels) : status), ...);
  return status;
}
