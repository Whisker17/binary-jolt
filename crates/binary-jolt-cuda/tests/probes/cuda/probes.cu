#include "device/launch.cuh"

namespace {

using namespace bjg;

__global__ void mul_chain(const F128* in, F128* out, uint64_t n, F128 factor,
                          uint32_t rounds, F128Mul mul) {
  for (uint64_t i = global_thread(); i < n; i += grid_stride()) {
    F128 x = in[i];
    for (uint32_t k = 0; k < rounds; ++k) x = mul(x, factor);
    out[i] = x;
  }
}

// Keep the two ones visible to the compiler to exercise ptxas bug 7129386.
__global__ void fold_probe(const F128* in, F128* out, uint64_t n, F128Mul mul) {
  const F128 one = {1, 0};
  for (uint64_t i = global_thread(); i < n; i += grid_stride()) out[i] = mul(mul(one, one), in[i]);
}

struct Buffers {
  F128* in = nullptr;
  F128* out = nullptr;

  cudaError_t upload(const void* src, size_t bytes) {
    if (auto code = cudaSetDevice(0); code != cudaSuccess) return code;
    if (auto code = cudaMalloc(&in, bytes); code != cudaSuccess) return code;
    if (auto code = cudaMalloc(&out, bytes); code != cudaSuccess) return code;
    return cudaMemcpy(in, src, bytes, cudaMemcpyHostToDevice);
  }

  ~Buffers() {
    if (out) cudaFree(out);
    if (in) cudaFree(in);
  }
};

struct Timing {
  cudaEvent_t begin = nullptr, end = nullptr;

  ~Timing() {
    if (end) cudaEventDestroy(end);
    if (begin) cudaEventDestroy(begin);
  }
};

}  // namespace

extern "C" int bjg_test_fold(const void* src, void* dst, size_t n) {
  Buffers buffers;
  const size_t bytes = n * sizeof(F128);
  if (auto code = buffers.upload(src, bytes); code != cudaSuccess) return code;
  fold_probe<<<grid_for(n), kBlockThreads>>>(buffers.in, buffers.out, n, multiplier());
  if (auto code = cudaGetLastError(); code != cudaSuccess) return code;
  return cudaMemcpy(dst, buffers.out, bytes, cudaMemcpyDeviceToHost);
}

extern "C" int bjg_test_mul_chain(const void* src, size_t n, uint64_t factor_lo, uint64_t factor_hi,
                                  uint32_t rounds, uint32_t warmup, uint32_t repeats,
                                  float* elapsed_ms) {
  Buffers buffers;
  Timing timing;
  if (auto code = buffers.upload(src, n * sizeof(F128)); code != cudaSuccess) return code;
  if (auto code = cudaEventCreate(&timing.begin); code != cudaSuccess) return code;
  if (auto code = cudaEventCreate(&timing.end); code != cudaSuccess) return code;
  const auto factor = f128_from(factor_lo, factor_hi);
  auto launch = [&]() {
    mul_chain<<<grid_for(n), kBlockThreads>>>(buffers.in, buffers.out, n, factor, rounds,
                                             multiplier());
    return cudaGetLastError();
  };
  for (uint32_t i = 0; i < warmup; ++i) {
    if (auto code = launch(); code != cudaSuccess) return code;
  }
  if (auto code = cudaEventRecord(timing.begin); code != cudaSuccess) return code;
  for (uint32_t i = 0; i < repeats; ++i) {
    if (auto code = launch(); code != cudaSuccess) return code;
  }
  if (auto code = cudaEventRecord(timing.end); code != cudaSuccess) return code;
  if (auto code = cudaEventSynchronize(timing.end); code != cudaSuccess) return code;
  return cudaEventElapsedTime(elapsed_ms, timing.begin, timing.end);
}
