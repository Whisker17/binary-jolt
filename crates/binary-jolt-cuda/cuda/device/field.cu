// Elementwise F128 vector arithmetic and reduction to one F128.

#include "launch.cuh"

namespace bjg {

__global__ void f128_mul_kernel(const F128* a, const F128* b, F128* out, uint64_t n, F128Mul mul) {
  for (uint64_t i = global_thread(); i < n; i += grid_stride()) out[i] = mul(a[i], b[i]);
}

__global__ void f128_add_kernel(const F128* a, const F128* b, F128* out, uint64_t n) {
  for (uint64_t i = global_thread(); i < n; i += grid_stride()) out[i] = f128_add(a[i], b[i]);
}

__global__ void f128_sum_kernel(const F128* in, uint64_t n, Scratch scratch, F128* out) {
  F128 sum[1] = {{0, 0}};
  for (uint64_t i = global_thread(); i < n; i += grid_stride()) sum[0] = f128_add(sum[0], in[i]);
  if (grid_xor(sum, scratch)) *out = sum[0];
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_f128_mul(const void* a, const void* b, void* out, uint64_t n, void* stream) {
  f128_mul_kernel<<<grid_for(n), kBlockThreads, 0, cudaStream_t(stream)>>>(
      static_cast<const F128*>(a), static_cast<const F128*>(b), static_cast<F128*>(out), n,
      multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_f128_add(const void* a, const void* b, void* out, uint64_t n, void* stream) {
  f128_add_kernel<<<grid_for(n), kBlockThreads, 0, cudaStream_t(stream)>>>(
      static_cast<const F128*>(a), static_cast<const F128*>(b), static_cast<F128*>(out), n);
  return cudaGetLastError();
}

extern "C" int bjg_f128_sum(const void* in, uint64_t n, void* scratch, uint64_t partials, void* out,
                            void* stream) {
  f128_sum_kernel<<<reduction_grid(n, partials, 1), kBlockThreads, 0, cudaStream_t(stream)>>>(
      static_cast<const F128*>(in), n, scratch_at(scratch, partials), static_cast<F128*>(out));
  return cudaGetLastError();
}
