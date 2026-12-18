#if defined(__aarch64__) && defined(__ARM_FEATURE_AES)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__PCLMUL__)
#include <wmmintrin.h>
#endif

typedef unsigned __int128 u128;

static inline u128 segment_clmul(uint64_t a, uint64_t b) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_AES)
    return vmull_p64(a, b);
#elif defined(__x86_64__) && defined(__PCLMUL__)
    const __m128i product = _mm_clmulepi64_si128(_mm_set_epi64x(0, a), _mm_set_epi64x(0, b), 0);
    return (u128)(uint64_t)_mm_cvtsi128_si64(product) |
           (u128)(uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(product, 8)) << 64;
#else
    u128 product = 0;
    while (b) {
        unsigned bit = __builtin_ctzll(b);
        product ^= (u128)a << bit;
        b &= b - 1;
    }
    return product;
#endif
}

static inline u128 segment_gf(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    const u128 low = segment_clmul(a0, b0), high = segment_clmul(a1, b1);
    const u128 middle = segment_clmul(a0 ^ a1, b0 ^ b1) ^ low ^ high;
    const u128 upper = high ^ (middle >> 64);
    const u128 fold = segment_clmul((uint64_t)upper, 0x87);
    const u128 overflow = segment_clmul((uint64_t)(upper >> 64), 0x87);
    return low ^ (middle << 64) ^ fold ^ (overflow << 64) ^
           segment_clmul((uint64_t)(overflow >> 64), 0x87);
}
