// F128 arithmetic on the device: the polynomial basis modulo x^128 + x^7 + x^2 + x + 1,
// the representation of `jolt_field::F128::to_raw`. Addition is XOR.
//
// The host build uses portable carry-less limb products in place of `clmad`;
// both builds use the same product assembly and reduction. `clmad` needs
// CUDA 13.3 (`build.rs`).

#pragma once
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BJC_F128_INLINE __host__ __device__ __forceinline__
#else
#define BJC_F128_INLINE inline
#endif

namespace bjc {

// Bytes 0-7 hold coefficients 0-63 (`lo`), bytes 8-15 coefficients 64-127 (`hi`);
// `src/round/encoding.rs` writes this layout.
template <unsigned Alignment>
struct alignas(Alignment) F128Lanes {
  uint64_t lo, hi;
};
using F128 = F128Lanes<alignof(uint64_t)>;
static_assert(sizeof(F128) == 16, "F128 is two 64-bit limbs");
static_assert(alignof(F128) == 8, "F128 keeps 8-byte FFI alignment");

template <typename Field = F128>
BJC_F128_INLINE Field f128_add(Field a, Field b) {
  return {a.lo ^ b.lo, a.hi ^ b.hi};
}

// Portable carry-less products for the host and the portable device build.
BJC_F128_INLINE uint64_t clmul_lo(uint64_t a, uint64_t b, uint64_t c) {
  for (unsigned bit = 0; bit < 64; ++bit)
    if ((b >> bit) & 1) c ^= a << bit;
  return c;
}

BJC_F128_INLINE uint64_t clmul_hi(uint64_t a, uint64_t b, uint64_t c) {
  for (unsigned bit = 1; bit < 64; ++bit)
    if ((b >> bit) & 1) c ^= a >> (64 - bit);
  return c;
}

// ptxas 13.4 (V13.4.92) miscompiles `clmad` for sm_120 (NVIDIA bug 7129386)
// when it folds one `clmad` to the constant 1 and feeds that constant to
// another: it lowers the second as a 32-bit move or XOR of the other operand's
// low word and leaves the high word of the result stale.
// `f128_mul(f128_mul(one(), one()), x)` is the smallest case.
// BJC_CLMAD_UNIT_GUARD handles constants visible to C++ but misses constants
// discovered later by ptxas.
//
#if defined(__CUDA_ARCH__)
#define BJC_DEVICE_CLMAD
#endif

// CUDA initializes this constant-memory symbol to zero, and the host leaves it
// untouched. Device code cannot write it, but the host may, so neither compiler
// can fold its load. Both multiplicands need the runtime XOR because a known
// zero or one on either side can trigger simplification.
#if defined(__CUDACC__) && defined(BJC_CLMAD_OPERAND_BARRIER)
__constant__ uint64_t bitz_late_clmad_zero;
#endif

#if defined(BJC_DEVICE_CLMAD) && defined(BJC_CLMAD_UNIT_GUARD)
#define BJC_KNOWN(value, constant) (__builtin_constant_p(value) && (value) == (constant))
#endif

BJC_F128_INLINE uint64_t clmad_lo(uint64_t a, uint64_t b, uint64_t c = 0) {
#ifdef BJC_DEVICE_CLMAD
#ifdef BJC_CLMAD_UNIT_GUARD
  if (__builtin_constant_p(a) && __builtin_constant_p(b)) return clmul_lo(a, b, c);
  if (BJC_KNOWN(a, 0) || BJC_KNOWN(b, 0)) return c;
  if (BJC_KNOWN(a, 1)) return b ^ c;
  if (BJC_KNOWN(b, 1)) return a ^ c;
#endif
#ifdef BJC_CLMAD_OPERAND_BARRIER
  const uint64_t zero = bitz_late_clmad_zero;
  a ^= zero;
  b ^= zero;
#endif
  uint64_t d;
  asm("clmad.lo.u64 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
#else
  return clmul_lo(a, b, c);
#endif
}

BJC_F128_INLINE uint64_t clmad_hi(uint64_t a, uint64_t b, uint64_t c = 0) {
#ifdef BJC_DEVICE_CLMAD
#ifdef BJC_CLMAD_UNIT_GUARD
  if (__builtin_constant_p(a) && __builtin_constant_p(b)) return clmul_hi(a, b, c);
  if (BJC_KNOWN(a, 0) || BJC_KNOWN(b, 0) || BJC_KNOWN(a, 1) || BJC_KNOWN(b, 1)) return c;
#endif
#ifdef BJC_CLMAD_OPERAND_BARRIER
  const uint64_t zero = bitz_late_clmad_zero;
  a ^= zero;
  b ^= zero;
#endif
  uint64_t d;
  asm("clmad.hi.u64 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
#else
  return clmul_hi(a, b, c);
#endif
}

// The unreduced 256-bit carry-less product, by Karatsuba over the two limbs.
template <typename Field = F128>
BJC_F128_INLINE void f128_product(Field a, Field b, uint64_t r[4], uint64_t zero = 0) {
  const uint64_t a_cross = a.lo ^ a.hi ^ zero, b_cross = b.lo ^ b.hi ^ zero;
  a.lo ^= zero;
  a.hi ^= zero;
  b.lo ^= zero;
  b.hi ^= zero;
  uint64_t l0 = clmad_lo(a.lo, b.lo), h0 = clmad_hi(a.lo, b.lo);
  uint64_t l2 = clmad_lo(a.hi, b.hi), h2 = clmad_hi(a.hi, b.hi);
  uint64_t lm = clmad_lo(a_cross, b_cross, l0 ^ l2);
  uint64_t hm = clmad_hi(a_cross, b_cross, h0 ^ h2);
  r[0] = l0;
  r[1] = h0 ^ lm;
  r[2] = l2 ^ hm;
  r[3] = h2;
}

// Reduces a 256-bit product modulo x^128 + x^7 + x^2 + x + 1.
template <typename Field = F128>
BJC_F128_INLINE Field f128_reduce(const uint64_t r[4]) {
  uint64_t h0 = r[2], h1 = r[3];
  uint64_t overflow = (h1 >> 63) ^ (h1 >> 62) ^ (h1 >> 57);
  uint64_t lo = r[0] ^ h0 ^ (h0 << 1) ^ (h0 << 2) ^ (h0 << 7);
  uint64_t hi = r[1] ^ h1 ^ ((h1 << 1) | (h0 >> 63)) ^ ((h1 << 2) | (h0 >> 62)) ^
                ((h1 << 7) | (h0 >> 57));
  return {lo ^ overflow ^ (overflow << 1) ^ (overflow << 2) ^ (overflow << 7), hi};
}

template <typename Field = F128>
BJC_F128_INLINE Field f128_mul(Field a, Field b, uint64_t zero = 0) {
  uint64_t r[4];
  f128_product(a, b, r, zero);
  return f128_reduce<Field>(r);
}

// A sum of products kept unreduced in six Karatsuba accumulators: `lm` and `hm`
// store raw cross products so every limb fuses directly into `clmad`, and the
// low/high contributions are folded back once in `reduce()`.
template <typename Field>
struct F128ProductSum {
  uint64_t l0 = 0, h0 = 0, l2 = 0, h2 = 0, lm = 0, hm = 0;
  BJC_F128_INLINE void add(Field a, Field b, uint64_t zero = 0) {
    const uint64_t a_cross = a.lo ^ a.hi ^ zero, b_cross = b.lo ^ b.hi ^ zero;
    a.lo ^= zero;
    a.hi ^= zero;
    b.lo ^= zero;
    b.hi ^= zero;
    l0 = clmad_lo(a.lo, b.lo, l0);
    h0 = clmad_hi(a.lo, b.lo, h0);
    l2 = clmad_lo(a.hi, b.hi, l2);
    h2 = clmad_hi(a.hi, b.hi, h2);
    lm = clmad_lo(a_cross, b_cross, lm);
    hm = clmad_hi(a_cross, b_cross, hm);
  }
  BJC_F128_INLINE Field reduce() const {
    const uint64_t r[4] = {l0, h0 ^ lm ^ l0 ^ l2, l2 ^ hm ^ h0 ^ h2, h2};
    return f128_reduce<Field>(r);
  }
};
using F128Accumulator = F128ProductSum<F128>;

// One butterfly step of a full-warp XOR reduction: four 32-bit shuffles. Every lane
// of the warp must call it.
#ifdef __CUDACC__
template <typename Field>
__device__ __forceinline__ Field shuffle_xor(Field v, int offset) {
  unsigned a = __shfl_xor_sync(0xffffffffu, unsigned(v.lo), offset);
  unsigned b = __shfl_xor_sync(0xffffffffu, unsigned(v.lo >> 32), offset);
  unsigned c = __shfl_xor_sync(0xffffffffu, unsigned(v.hi), offset);
  unsigned d = __shfl_xor_sync(0xffffffffu, unsigned(v.hi >> 32), offset);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}
#endif

}  // namespace bjc
#undef BJC_F128_INLINE
