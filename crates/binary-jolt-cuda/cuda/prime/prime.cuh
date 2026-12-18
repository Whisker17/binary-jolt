// Runtime two-limb Montgomery arithmetic, R = 2^128. The Rust owner is
// binary-jolt-integer/src/{montgomery,field}.rs. Device and fake-driver host
// execution include this definition; no modulus is stored in device globals.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BJC_PRIME_INLINE __host__ __device__ __forceinline__
#else
#define BJC_PRIME_INLINE inline
#endif

namespace bjc {

// Little-endian limbs; all canonical Montgomery operands are below q.
struct PrimeWord { uint64_t lo, hi; };
struct PrimeConstants {
  PrimeWord q, r, r2;
  uint64_t neg_q_inv;
};
static_assert(sizeof(PrimeWord) == 16, "prime elements have two limbs");
static_assert(sizeof(PrimeConstants) == 56, "prime constants match Rust");

BJC_PRIME_INLINE bool prime_ge(PrimeWord a, PrimeWord b) {
  return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}
BJC_PRIME_INLINE bool prime_zero(PrimeWord a) { return (a.lo | a.hi) == 0; }
BJC_PRIME_INLINE PrimeWord prime_add_raw(PrimeWord a, PrimeWord b, uint64_t& carry) {
#ifdef __CUDA_ARCH__
  uint64_t lo, hi;
  asm("add.cc.u64  %0, %3, %5;\n\t"
      "addc.cc.u64 %1, %4, %6;\n\t"
      "addc.u64    %2, 0, 0;"
      : "=l"(lo), "=l"(hi), "=l"(carry)
      : "l"(a.lo), "l"(a.hi), "l"(b.lo), "l"(b.hi));
  return {lo, hi};
#else
  uint64_t lo = a.lo + b.lo;
  uint64_t hi = a.hi + b.hi;
  uint64_t overflow = hi < a.hi;
  uint64_t out = hi + uint64_t(lo < a.lo);
  carry = overflow | uint64_t(out < hi);
  return {lo, out};
#endif
}
BJC_PRIME_INLINE PrimeWord prime_add_raw(PrimeWord a, PrimeWord b) {
#ifdef __CUDA_ARCH__
  uint64_t lo, hi;
  asm("add.cc.u64 %0, %2, %4;\n\t"
      "addc.u64   %1, %3, %5;"
      : "=l"(lo), "=l"(hi)
      : "l"(a.lo), "l"(a.hi), "l"(b.lo), "l"(b.hi));
  return {lo, hi};
#else
  uint64_t carry;
  return prime_add_raw(a, b, carry);
#endif
}
BJC_PRIME_INLINE PrimeWord prime_sub_raw(PrimeWord a, PrimeWord b) {
#ifdef __CUDA_ARCH__
  uint64_t lo, hi;
  asm("sub.cc.u64 %0, %2, %4;\n\t"
      "subc.u64   %1, %3, %5;"
      : "=l"(lo), "=l"(hi)
      : "l"(a.lo), "l"(a.hi), "l"(b.lo), "l"(b.hi));
  return {lo, hi};
#else
  return {a.lo - b.lo, a.hi - b.hi - uint64_t(a.lo < b.lo)};
#endif
}
BJC_PRIME_INLINE PrimeWord prime_mul64(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
  return {a * b, __umul64hi(a, b)};
#else
  unsigned __int128 wide = static_cast<unsigned __int128>(a) * b;
  return {uint64_t(wide), uint64_t(wide >> 64)};
#endif
}
BJC_PRIME_INLINE PrimeWord prime_add(PrimeWord a, PrimeWord b, const PrimeConstants& p) {
#ifdef __CUDA_ARCH__
  uint64_t s_lo, s_hi, d_lo, d_hi, borrow;
  asm("{\n\t"
      ".reg .u64 carry;\n\t"
      "add.cc.u64  %0, %5, %7;\n\t"
      "addc.cc.u64 %1, %6, %8;\n\t"
      "addc.u64    carry, 0, 0;\n\t"
      "sub.cc.u64  %2, %0, %9;\n\t"
      "subc.cc.u64 %3, %1, %10;\n\t"
      "subc.u64    %4, carry, 0;\n\t"
      "}"
      : "=l"(s_lo), "=l"(s_hi), "=l"(d_lo), "=l"(d_hi), "=l"(borrow)
      : "l"(a.lo), "l"(a.hi), "l"(b.lo), "l"(b.hi), "l"(p.q.lo), "l"(p.q.hi));
  return (borrow >> 63) ? PrimeWord{s_lo, s_hi} : PrimeWord{d_lo, d_hi};
#else
  uint64_t carry;
  PrimeWord sum = prime_add_raw(a, b, carry);
  return carry || prime_ge(sum, p.q) ? prime_sub_raw(sum, p.q) : sum;
#endif
}
BJC_PRIME_INLINE PrimeWord prime_sub(PrimeWord a, PrimeWord b, const PrimeConstants& p) {
#ifdef __CUDA_ARCH__
  uint64_t d_lo, d_hi, borrow, s_lo, s_hi;
  asm("sub.cc.u64  %0, %5, %7;\n\t"
      "subc.cc.u64 %1, %6, %8;\n\t"
      "subc.u64    %2, 0, 0;\n\t"
      "add.cc.u64  %3, %0, %9;\n\t"
      "addc.u64    %4, %1, %10;"
      : "=l"(d_lo), "=l"(d_hi), "=l"(borrow), "=l"(s_lo), "=l"(s_hi)
      : "l"(a.lo), "l"(a.hi), "l"(b.lo), "l"(b.hi), "l"(p.q.lo), "l"(p.q.hi));
  return borrow ? PrimeWord{s_lo, s_hi} : PrimeWord{d_lo, d_hi};
#else
  PrimeWord difference = prime_sub_raw(a, b);
  return prime_ge(a, b) ? difference : prime_add_raw(difference, p.q);
#endif
}
BJC_PRIME_INLINE PrimeWord prime_neg(PrimeWord a, const PrimeConstants& p) {
  return prime_zero(a) ? a : prime_sub_raw(p.q, a);
}
// First 32-bit CIOS iteration starting from T = 0: computes (a0*b + m*q) / 2^32
// into (t0..t3, t4) with t4 in {0, 1}.
BJC_PRIME_INLINE void prime_cios_step0(uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3,
                                       uint32_t& t4, uint32_t a0, uint32_t b0, uint32_t b1,
                                       uint32_t b2, uint32_t b3, uint32_t q0, uint32_t q1,
                                       uint32_t q2, uint32_t q3, uint32_t q_inv) {
#ifdef __CUDA_ARCH__
  asm("{\n\t"
      ".reg .u32 m;\n\t"
      "mul.lo.u32     %0, %5, %6;\n\t"
      "mul.lo.u32     %1, %5, %7;\n\t"
      "mul.lo.u32     %2, %5, %8;\n\t"
      "mul.lo.u32     %3, %5, %9;\n\t"
      "mad.hi.cc.u32  %1, %5, %6, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
      "madc.hi.cc.u32 %3, %5, %8, %3;\n\t"
      "madc.hi.u32    %4, %5, %9, 0;\n\t"
      "mul.lo.u32     m, %0, %14;\n\t"
      "mad.lo.cc.u32  %0, m, %10, %0;\n\t"
      "madc.lo.cc.u32 %1, m, %11, %1;\n\t"
      "madc.lo.cc.u32 %2, m, %12, %2;\n\t"
      "madc.lo.cc.u32 %3, m, %13, %3;\n\t"
      "addc.u32       %4, %4, 0;\n\t"
      "mad.hi.cc.u32  %0, m, %10, %1;\n\t"
      "madc.hi.cc.u32 %1, m, %11, %2;\n\t"
      "madc.hi.cc.u32 %2, m, %12, %3;\n\t"
      "madc.hi.cc.u32 %3, m, %13, %4;\n\t"
      "addc.u32       %4, 0, 0;\n\t"
      "}"
      : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4)
      : "r"(a0), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(q0), "r"(q1), "r"(q2), "r"(q3),
        "r"(q_inv));
#else
  const uint64_t p0 = uint64_t(a0) * b0, p1 = uint64_t(a0) * b1;
  const uint64_t p2 = uint64_t(a0) * b2, p3 = uint64_t(a0) * b3;
  uint64_t w = p0;
  t0 = uint32_t(w);
  w = (w >> 32) + uint32_t(p1);
  t1 = uint32_t(w);
  w = (w >> 32) + (p1 >> 32) + uint32_t(p2);
  t2 = uint32_t(w);
  w = (w >> 32) + (p2 >> 32) + uint32_t(p3);
  t3 = uint32_t(w);
  t4 = uint32_t((w >> 32) + (p3 >> 32));
  const uint32_t m = t0 * q_inv;
  const uint64_t r0 = uint64_t(m) * q0, r1 = uint64_t(m) * q1;
  const uint64_t r2 = uint64_t(m) * q2, r3 = uint64_t(m) * q3;
  w = uint64_t(t0) + uint32_t(r0);
  uint64_t s1 = uint64_t(t1) + uint32_t(r1) + (w >> 32);
  uint64_t s2 = uint64_t(t2) + uint32_t(r2) + (s1 >> 32);
  uint64_t s3 = uint64_t(t3) + uint32_t(r3) + (s2 >> 32);
  uint64_t s4 = uint64_t(t4) + (s3 >> 32);
  w = uint32_t(s1) + (r0 >> 32);
  t0 = uint32_t(w);
  w = (w >> 32) + uint32_t(s2) + (r1 >> 32);
  t1 = uint32_t(w);
  w = (w >> 32) + uint32_t(s3) + (r2 >> 32);
  t2 = uint32_t(w);
  w = (w >> 32) + uint32_t(s4) + (r3 >> 32);
  t3 = uint32_t(w);
  t4 = uint32_t(w >> 32);
#endif
}
// Subsequent 32-bit CIOS iteration: maintains T <= 2*2^128 - 2 (t4 in {0, 1})
// for arbitrary 128-bit operands and odd modulus q < 2^128.
BJC_PRIME_INLINE void prime_cios_step(uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3,
                                      uint32_t& t4, uint32_t a_i, uint32_t b0, uint32_t b1,
                                      uint32_t b2, uint32_t b3, uint32_t q0, uint32_t q1,
                                      uint32_t q2, uint32_t q3, uint32_t q_inv) {
#ifdef __CUDA_ARCH__
  asm("{\n\t"
      ".reg .u32 m, t5;\n\t"
      "mad.lo.cc.u32  %0, %5, %6, %0;\n\t"
      "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
      "madc.lo.cc.u32 %2, %5, %8, %2;\n\t"
      "madc.lo.cc.u32 %3, %5, %9, %3;\n\t"
      "addc.u32       %4, %4, 0;\n\t"
      "mad.hi.cc.u32  %1, %5, %6, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
      "madc.hi.cc.u32 %3, %5, %8, %3;\n\t"
      "madc.hi.cc.u32 %4, %5, %9, %4;\n\t"
      "addc.u32       t5, 0, 0;\n\t"
      "mul.lo.u32     m, %0, %14;\n\t"
      "mad.lo.cc.u32  %0, m, %10, %0;\n\t"
      "madc.lo.cc.u32 %1, m, %11, %1;\n\t"
      "madc.lo.cc.u32 %2, m, %12, %2;\n\t"
      "madc.lo.cc.u32 %3, m, %13, %3;\n\t"
      "addc.cc.u32    %4, %4, 0;\n\t"
      "addc.u32       t5, t5, 0;\n\t"
      "mad.hi.cc.u32  %0, m, %10, %1;\n\t"
      "madc.hi.cc.u32 %1, m, %11, %2;\n\t"
      "madc.hi.cc.u32 %2, m, %12, %3;\n\t"
      "madc.hi.cc.u32 %3, m, %13, %4;\n\t"
      "addc.u32       %4, t5, 0;\n\t"
      "}"
      : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4)
      : "r"(a_i), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(q0), "r"(q1), "r"(q2), "r"(q3),
        "r"(q_inv));
#else
  const uint64_t p0 = uint64_t(a_i) * b0, p1 = uint64_t(a_i) * b1;
  const uint64_t p2 = uint64_t(a_i) * b2, p3 = uint64_t(a_i) * b3;
  uint64_t w = uint64_t(t0) + uint32_t(p0);
  t0 = uint32_t(w);
  w = (w >> 32) + uint64_t(t1) + uint32_t(p1);
  t1 = uint32_t(w);
  w = (w >> 32) + uint64_t(t2) + uint32_t(p2);
  t2 = uint32_t(w);
  w = (w >> 32) + uint64_t(t3) + uint32_t(p3);
  t3 = uint32_t(w);
  t4 += uint32_t(w >> 32);
  w = uint64_t(t1) + (p0 >> 32);
  t1 = uint32_t(w);
  w = (w >> 32) + uint64_t(t2) + (p1 >> 32);
  t2 = uint32_t(w);
  w = (w >> 32) + uint64_t(t3) + (p2 >> 32);
  t3 = uint32_t(w);
  w = (w >> 32) + uint64_t(t4) + (p3 >> 32);
  t4 = uint32_t(w);
  uint32_t t5 = uint32_t(w >> 32);
  const uint32_t m = t0 * q_inv;
  const uint64_t r0 = uint64_t(m) * q0, r1 = uint64_t(m) * q1;
  const uint64_t r2 = uint64_t(m) * q2, r3 = uint64_t(m) * q3;
  w = uint64_t(t0) + uint32_t(r0);
  w = (w >> 32) + uint64_t(t1) + uint32_t(r1);
  t1 = uint32_t(w);
  w = (w >> 32) + uint64_t(t2) + uint32_t(r2);
  t2 = uint32_t(w);
  w = (w >> 32) + uint64_t(t3) + uint32_t(r3);
  t3 = uint32_t(w);
  w = (w >> 32) + uint64_t(t4);
  t4 = uint32_t(w);
  t5 += uint32_t(w >> 32);
  w = uint64_t(t1) + (r0 >> 32);
  t0 = uint32_t(w);
  w = (w >> 32) + uint64_t(t2) + (r1 >> 32);
  t1 = uint32_t(w);
  w = (w >> 32) + uint64_t(t3) + (r2 >> 32);
  t2 = uint32_t(w);
  w = (w >> 32) + uint64_t(t4) + (r3 >> 32);
  t3 = uint32_t(w);
  t4 = t5 + uint32_t(w >> 32);
#endif
}
// Requires a*b < q*R. One factor below q and one arbitrary two-limb factor suffice.
// Writes t4 * 2^128 + (t0..t3) in [0, 2q) with t4 in {0, 1}.
BJC_PRIME_INLINE void prime_mul_limbs(PrimeWord a, PrimeWord b, const PrimeConstants& p,
                                      uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3,
                                      uint32_t& t4) {
  const uint32_t a0 = uint32_t(a.lo), a1 = uint32_t(a.lo >> 32);
  const uint32_t a2 = uint32_t(a.hi), a3 = uint32_t(a.hi >> 32);
  const uint32_t b0 = uint32_t(b.lo), b1 = uint32_t(b.lo >> 32);
  const uint32_t b2 = uint32_t(b.hi), b3 = uint32_t(b.hi >> 32);
  const uint32_t q0 = uint32_t(p.q.lo), q1 = uint32_t(p.q.lo >> 32);
  const uint32_t q2 = uint32_t(p.q.hi), q3 = uint32_t(p.q.hi >> 32);
  const uint32_t q_inv = uint32_t(p.neg_q_inv);
  prime_cios_step0(t0, t1, t2, t3, t4, a0, b0, b1, b2, b3, q0, q1, q2, q3, q_inv);
  prime_cios_step(t0, t1, t2, t3, t4, a1, b0, b1, b2, b3, q0, q1, q2, q3, q_inv);
  prime_cios_step(t0, t1, t2, t3, t4, a2, b0, b1, b2, b3, q0, q1, q2, q3, q_inv);
  prime_cios_step(t0, t1, t2, t3, t4, a3, b0, b1, b2, b3, q0, q1, q2, q3, q_inv);
}
// Requires a*b < q*R. Returns low with top * 2^128 + low in [0, 2q).
BJC_PRIME_INLINE PrimeWord prime_mul_unreduced(PrimeWord a, PrimeWord b,
                                               const PrimeConstants& p, uint64_t& top) {
  uint32_t t0, t1, t2, t3, t4;
  prime_mul_limbs(a, b, p, t0, t1, t2, t3, t4);
  top = uint64_t(t4);
  return {uint64_t(t0) | (uint64_t(t1) << 32), uint64_t(t2) | (uint64_t(t3) << 32)};
}
BJC_PRIME_INLINE PrimeWord prime_mul(PrimeWord a, PrimeWord b, const PrimeConstants& p) {
  uint32_t t0, t1, t2, t3, t4;
  prime_mul_limbs(a, b, p, t0, t1, t2, t3, t4);
#ifdef __CUDA_ARCH__
  const uint32_t q0 = uint32_t(p.q.lo), q1 = uint32_t(p.q.lo >> 32);
  const uint32_t q2 = uint32_t(p.q.hi), q3 = uint32_t(p.q.hi >> 32);
  uint32_t d0, d1, d2, d3, borrow;
  asm("sub.cc.u32  %0, %5, %10;\n\t"
      "subc.cc.u32 %1, %6, %11;\n\t"
      "subc.cc.u32 %2, %7, %12;\n\t"
      "subc.cc.u32 %3, %8, %13;\n\t"
      "subc.u32    %4, %9, 0;"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "=r"(borrow)
      : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(q0), "r"(q1), "r"(q2), "r"(q3));
  const bool underflow = (borrow >> 31) != 0;
  const uint32_t r0 = underflow ? t0 : d0;
  const uint32_t r1 = underflow ? t1 : d1;
  const uint32_t r2 = underflow ? t2 : d2;
  const uint32_t r3 = underflow ? t3 : d3;
  return {uint64_t(r0) | (uint64_t(r1) << 32), uint64_t(r2) | (uint64_t(r3) << 32)};
#else
  const PrimeWord low{uint64_t(t0) | (uint64_t(t1) << 32), uint64_t(t2) | (uint64_t(t3) << 32)};
  return t4 || prime_ge(low, p.q) ? prime_sub_raw(low, p.q) : low;
#endif
}
BJC_PRIME_INLINE PrimeWord prime_encode(PrimeWord canonical, const PrimeConstants& p) {
  return prime_mul(canonical, p.r2, p);
}
BJC_PRIME_INLINE PrimeWord prime_decode(PrimeWord montgomery, const PrimeConstants& p) {
  return prime_mul(montgomery, {1, 0}, p);
}

struct PrimeWide {
  PrimeWord low, high;
  uint64_t head;
  BJC_PRIME_INLINE PrimeWord redc(const PrimeConstants& p) const {
    PrimeWord a = prime_mul(low, {1, 0}, p);
    PrimeWord b = prime_mul(high, p.r, p);
    PrimeWord c = prime_mul({head, 0}, p.r2, p);
    return prime_add(prime_add(a, b, p), c, p);
  }
};

BJC_PRIME_INLINE PrimeWord prime_challenge(PrimeWide wide, const PrimeConstants& prime) {
  return prime_mul(wide.redc(prime), prime.r2, prime);
}

// At most 2^62 terms, INCLUDING merged inputs. Each column stays below 2^128:
// a product contributes less than 3*2^64 to any column. Four 64x64 products
// and independent column adds replace a per-term 256-bit carry chain.
struct PrimeColumns {
  PrimeWord c[4] = {};
  BJC_PRIME_INLINE void add_product(PrimeWord a, PrimeWord b) {
    PrimeWord p00 = prime_mul64(a.lo, b.lo), p01 = prime_mul64(a.lo, b.hi);
    PrimeWord p10 = prime_mul64(a.hi, b.lo), p11 = prime_mul64(a.hi, b.hi);
    c[0] = prime_add_raw(c[0], {p00.lo, 0});
    c[1] = prime_add_raw(c[1], prime_add_raw(prime_add_raw({p00.hi, 0}, {p01.lo, 0}), {p10.lo, 0}));
    c[2] = prime_add_raw(c[2], prime_add_raw(prime_add_raw({p01.hi, 0}, {p10.hi, 0}), {p11.lo, 0}));
    c[3] = prime_add_raw(c[3], {p11.hi, 0});
  }
  BJC_PRIME_INLINE void add_product_u64(PrimeWord a, uint64_t b) {
    PrimeWord p0 = prime_mul64(a.lo, b), p1 = prime_mul64(a.hi, b);
    c[0] = prime_add_raw(c[0], {p0.lo, 0});
    c[1] = prime_add_raw(c[1], prime_add_raw({p0.hi, 0}, {p1.lo, 0}));
    c[2] = prime_add_raw(c[2], {p1.hi, 0});
  }
  BJC_PRIME_INLINE void add(PrimeWord a) {
    c[0] = prime_add_raw(c[0], {a.lo, 0});
    c[1] = prime_add_raw(c[1], {a.hi, 0});
  }
  BJC_PRIME_INLINE void add_masked(PrimeWord a, bool bit) {
    uint64_t mask = -uint64_t(bit);
    add({a.lo & mask, a.hi & mask});
  }
  BJC_PRIME_INLINE void merge(const PrimeColumns& other) {
    for (unsigned j = 0; j < 4; ++j) c[j] = prime_add_raw(c[j], other.c[j]);
  }
  BJC_PRIME_INLINE PrimeWide normalize() const {
    PrimeWord low = prime_add_raw(c[1], {c[0].hi, 0});
    PrimeWord mid = prime_add_raw(c[2], {low.hi, 0});
    PrimeWord high = prime_add_raw(c[3], {mid.hi, 0});
    return {{c[0].lo, low.lo}, {mid.lo, high.lo}, high.hi};
  }
};

// Two's-complement sum of a Montgomery form times signed 64-bit scalars.
// At most 2^63 terms keep the exact magnitude below 2^255.
struct PrimeSignedSum {
  PrimeWord low = {}, high = {};
  BJC_PRIME_INLINE void add_signed(PrimeWord a, uint64_t magnitude, bool negative) {
    PrimeWord p0 = prime_mul64(a.lo, magnitude), p1 = prime_mul64(a.hi, magnitude);
    uint64_t carry;
    PrimeWord lo = prime_add_raw(p0, {0, p1.lo}, carry);
    PrimeWord hi = {p1.hi + carry, 0};
    uint64_t mask = -uint64_t(negative);
    lo = {lo.lo ^ mask, lo.hi ^ mask};
    hi = {hi.lo ^ mask, hi.hi ^ mask};
    lo = prime_add_raw(lo, {uint64_t(negative), 0}, carry);
    hi = prime_add_raw(hi, {carry, 0});
    low = prime_add_raw(low, lo, carry);
    high = prime_add_raw(prime_add_raw(high, hi), {carry, 0});
  }
  BJC_PRIME_INLINE void merge(const PrimeSignedSum& other) {
    uint64_t carry;
    low = prime_add_raw(low, other.low, carry);
    high = prime_add_raw(prime_add_raw(high, other.high), {carry, 0});
  }
  BJC_PRIME_INLINE PrimeWide magnitude(bool& negative) const {
    negative = high.hi >> 63;
    if (!negative) return {low, high, 0};
    uint64_t carry;
    PrimeWord lo = prime_add_raw({~low.lo, ~low.hi}, {1, 0}, carry);
    PrimeWord hi = prime_add_raw({~high.lo, ~high.hi}, {carry, 0});
    return {lo, hi, 0};
  }
  BJC_PRIME_INLINE PrimeWord reduce(const PrimeConstants& p) const {
    bool negative;
    PrimeWord value = prime_mul(magnitude(negative).redc(p), p.r2, p);
    return negative ? prime_neg(value, p) : value;
  }
};

struct PrimeAccumulator {
  PrimeColumns products, scaled;
  PrimeSignedSum signed_sum;
  BJC_PRIME_INLINE void add(PrimeWord a) { scaled.add(a); }
  BJC_PRIME_INLINE void fmadd(PrimeWord a, PrimeWord b) { products.add_product(a, b); }
  BJC_PRIME_INLINE void fmadd_u128(PrimeWord a, PrimeWord b) { scaled.add_product(a, b); }
  BJC_PRIME_INLINE void fmadd_signed(PrimeWord a, uint64_t magnitude, bool negative) {
    signed_sum.add_signed(a, magnitude, negative);
  }
  BJC_PRIME_INLINE void merge(const PrimeAccumulator& other) {
    products.merge(other.products); scaled.merge(other.scaled); signed_sum.merge(other.signed_sum);
  }
  BJC_PRIME_INLINE PrimeWord reduce(const PrimeConstants& p) const {
    PrimeWord a = products.normalize().redc(p);
    PrimeWord b = prime_mul(scaled.normalize().redc(p), p.r2, p);
    return prime_add(prime_add(a, b, p), signed_sum.reduce(p), p);
  }
};

// Conformance launch ABI. Production kernels call the operations above directly.
enum class PrimeOperation : uint32_t {
  SumProducts = 9, SumScaled, SumSigned
};
struct PrimeLaunch {
  PrimeConstants constants;
  uint64_t a, b, out, len;
  PrimeOperation operation;
  uint32_t doublings;
};
static_assert(sizeof(PrimeLaunch) == 96, "prime launch matches Rust");

BJC_PRIME_INLINE PrimeWord prime_accumulate(const PrimeLaunch& request,
                                           const PrimeWord* a, const PrimeWord* b) {
  PrimeAccumulator accumulator;
  for (uint64_t i = 0; i < request.len; ++i) {
    if (request.operation == PrimeOperation::SumProducts) accumulator.fmadd(a[i], b[i]);
    if (request.operation == PrimeOperation::SumScaled) accumulator.fmadd_u128(a[i], b[i]);
    if (request.operation == PrimeOperation::SumSigned)
      accumulator.fmadd_signed(a[i], b[i].lo, b[i].hi != 0);
  }
  for (uint32_t i = 0; i < request.doublings; ++i) {
    PrimeAccumulator copy = accumulator;
    accumulator.merge(copy);
  }
  return accumulator.reduce(request.constants);
}

}  // namespace bjc
#undef BJC_PRIME_INLINE
