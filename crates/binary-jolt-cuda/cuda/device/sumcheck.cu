// Low-variable-first dense sum-check steps over F128 tables: the bind (fold) of
// adjacent entries, and one degree-2 round over the product of two tables,
// optionally fused with the bind of the previous challenge and scaled by a
// device field. Each is one launch.

#include "launch.cuh"

namespace bjg {

// `RoundBind` in `src/device/ffi.rs`; the field order and types must match it.
struct RoundBind {
  const F128* challenge;
  uint64_t challenge_lo, challenge_hi;
  F128* left;
  F128* right;
};

// low + r * (high - low), as `jolt_poly::bind_prefix_in_place` computes it.
__device__ __forceinline__ F128 bind_pair(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return f128_add(low, mul(r, f128_add(high, low)));
}

// out[i] binds in[2i] and in[2i + 1]; an odd length binds its last entry against
// `boundary`, the value of the table's implicit suffix.
__global__ void bind_kernel(const F128* in, uint64_t n, const F128* challenge, F128 challenge_value,
                            const F128* boundary, F128 boundary_value, F128* out, F128Mul mul) {
  const F128 r = scalar(challenge, challenge_value);
  const F128 tail = scalar(boundary, boundary_value);
  const uint64_t outputs = (n + 1) / 2;
  for (uint64_t i = global_thread(); i < outputs; i += grid_stride()) {
    const F128 high = 2 * i + 1 < n ? in[2 * i + 1] : tail;
    out[i] = bind_pair(mul, in[2 * i], high, r);
  }
}

// Accumulate the two endpoint evaluations and the leading coefficient.
// Reducing each accumulator once is cheaper than reducing every product.
struct Quadratic {
  F128Accumulator at_zero, at_one, leading;

  __device__ __forceinline__ void add(const F128Mul& mul, F128 a0, F128 a1, F128 b0, F128 b1) {
    at_zero.add(a0, b0, mul.zero);
    at_one.add(a1, b1, mul.zero);
    leading.add(f128_add(a0, a1), f128_add(b0, b1), mul.zero);
  }

  __device__ __forceinline__ void write(F128 (&sums)[3], const F128Mul& mul, F128* out,
                                       bool compressed) const {
    const F128 linear = f128_add(f128_add(sums[0], sums[1]), sums[2]);
    out[0] = sums[0];
    out[1] = compressed ? sums[2] : sums[1];
    out[2] = compressed ? linear :
        f128_add(sums[0], mul(F128{2, 0}, f128_add(linear, mul(F128{2, 0}, sums[2]))));
  }

  // A non-null `scale` multiplies the message by the device field it points
  // to. Every written field is linear in the three sums, so scaling the sums
  // scales each field.
  __device__ __forceinline__ void finish(const F128Mul& mul, Scratch scratch, F128* out,
                                        bool compressed, const F128* scale) const {
    F128 sums[3] = {at_zero.reduce(), at_one.reduce(), leading.reduce()};
    if (!grid_xor(sums, scratch)) return;
    if (scale != nullptr) {
      const F128 factor = *scale;
      for (F128& sum : sums) sum = mul(factor, sum);
    }
    write(sums, mul, out, compressed);
  }
};

__device__ __forceinline__ Quadratic accumulate_round(
    const F128* left, const F128* right, uint64_t n, const F128Mul& mul) {
  Quadratic round;
  for (uint64_t i = 2 * global_thread(); i < n; i += 2 * grid_stride()) {
    constexpr F128 zero = {0, 0};
    const F128 a1 = i + 1 < n ? left[i + 1] : zero;
    const F128 b1 = i + 1 < n ? right[i + 1] : zero;
    round.add(mul, left[i], a1, right[i], b1);
  }
  return round;
}

// Consume the bound entries in registers and store them for the next round.
__device__ __forceinline__ Quadratic accumulate_bound_round(
    const F128* left, const F128* right, uint64_t n, RoundBind bind, const F128Mul& mul) {
  const F128 r = scalar(bind.challenge, f128_from(bind.challenge_lo, bind.challenge_hi));
  Quadratic round;
  for (uint64_t i = 4 * global_thread(); i < n; i += 4 * grid_stride()) {
    constexpr F128 zero = {0, 0};
    const F128 a0 = bind_pair(mul, left[i], i + 1 < n ? left[i + 1] : zero, r);
    const F128 b0 = bind_pair(mul, right[i], i + 1 < n ? right[i + 1] : zero, r);
    bind.left[i / 2] = a0;
    bind.right[i / 2] = b0;
    F128 a1 = zero, b1 = zero;
    if (i + 2 < n) {
      a1 = bind_pair(mul, left[i + 2], i + 3 < n ? left[i + 3] : zero, r);
      b1 = bind_pair(mul, right[i + 2], i + 3 < n ? right[i + 3] : zero, r);
      bind.left[i / 2 + 1] = a1;
      bind.right[i / 2 + 1] = b1;
    }
    round.add(mul, a0, a1, b0, b1);
  }
  return round;
}

__global__ void round_kernel(const F128* left, const F128* right, uint64_t n, Scratch scratch,
                             F128* out, F128Mul mul, bool compressed, const F128* scale) {
  accumulate_round(left, right, n, mul).finish(mul, scratch, out, compressed, scale);
}

__global__ void bind_round_kernel(const F128* left, const F128* right, uint64_t n, RoundBind bind,
                                  Scratch scratch, F128* out, F128Mul mul, bool compressed,
                                  const F128* scale) {
  accumulate_bound_round(left, right, n, bind, mul).finish(mul, scratch, out, compressed, scale);
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_bind(const void* in, uint64_t n, const void* challenge, uint64_t challenge_lo,
                        uint64_t challenge_hi, const void* boundary, uint64_t boundary_lo,
                        uint64_t boundary_hi, void* out, void* stream) {
  bind_kernel<<<grid_for((n + 1) / 2), kBlockThreads, 0, cudaStream_t(stream)>>>(
      static_cast<const F128*>(in), n, static_cast<const F128*>(challenge),
      f128_from(challenge_lo, challenge_hi), static_cast<const F128*>(boundary),
      f128_from(boundary_lo, boundary_hi), static_cast<F128*>(out), multiplier());
  return cudaGetLastError();
}

// `scale` is null or a device field that multiplies the staged message.
extern "C" int bjg_round(const void* left, const void* right, uint64_t n, const RoundBind* bind,
                        void* scratch, uint64_t partials, void* out, void* stream, bool compressed,
                        const void* scale) {
  const Scratch at = scratch_at(scratch, partials);
  const cudaStream_t s = cudaStream_t(stream);
  const F128* factor = static_cast<const F128*>(scale);
  if (bind == nullptr) {
    round_kernel<<<reduction_grid((n + 1) / 2, partials, 3), kBlockThreads, 0, s>>>(
        static_cast<const F128*>(left), static_cast<const F128*>(right), n, at,
        static_cast<F128*>(out), multiplier(), compressed, factor);
  } else {
    bind_round_kernel<<<reduction_grid((n + 3) / 4, partials, 3), kBlockThreads, 0, s>>>(
        static_cast<const F128*>(left), static_cast<const F128*>(right), n, *bind, at,
        static_cast<F128*>(out), multiplier(), compressed, factor);
  }
  return cudaGetLastError();
}

#include "schedule.cuh"
