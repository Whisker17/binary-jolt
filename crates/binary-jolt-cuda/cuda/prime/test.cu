#include "prime.cuh"

namespace {
__global__ void prime_conformance(bjc::PrimeLaunch request) {
  const auto* a = reinterpret_cast<const bjc::PrimeWord*>(request.a);
  const auto* b = reinterpret_cast<const bjc::PrimeWord*>(request.b);
  auto* out = reinterpret_cast<bjc::PrimeWord*>(request.out);
  out[0] = bjc::prime_accumulate(request, a, b);
}
}

extern "C" int binary_jolt_prime_launch(cudaStream_t stream, const bjc::PrimeLaunch* request) {
  prime_conformance<<<1, 1, 0, stream>>>(*request);
  return int(cudaGetLastError());
}
