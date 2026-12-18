typedef unsigned __int128 SegmentWide;

static inline uint64_t segment_bigint_sub(uint64_t *out, const uint64_t *left,
                                          const uint64_t *right, unsigned words) {
    uint64_t borrow = 0;
    for (unsigned i = 0; i < words; ++i) {
        const SegmentWide subtrahend = (SegmentWide)right[i] + borrow;
        const SegmentWide minuend = left[i];
        out[i] = (uint64_t)(minuend - subtrahend);
        borrow = minuend < subtrahend;
    }
    return borrow;
}

static inline void segment_bigint_near_radix(uint64_t out[4], const uint64_t product[8],
                                             uint64_t modulus_low) {
    // For p = 2^256 - c, replace each carry across bit 256 with c.
    const uint64_t c = -modulus_low;
    SegmentWide carry = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 4; ++i) {
        carry += (SegmentWide)product[i + 4] * c + product[i];
        out[i] = (uint64_t)carry;
        carry >>= 64;
    }
    while (carry) {
        carry *= c;
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < 4; ++i) {
            carry += out[i];
            out[i] = (uint64_t)carry;
            carry >>= 64;
        }
    }
    if (out[0] >= modulus_low && (out[1] & out[2] & out[3]) == UINT64_MAX) {
        out[0] -= modulus_low;
        out[1] = out[2] = out[3] = 0;
    }
}

static void jolt_segment_mulmod(uint64_t out[4], const uint64_t a[4], const uint64_t b[4],
                                unsigned prime_slot) {
    uint64_t product[8] = {0};
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 4; ++i) {
        SegmentWide carry = 0;
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j < 4; ++j) {
            carry += (SegmentWide)a[i] * b[j] + product[i + j];
            product[i + j] = (uint64_t)carry;
            carry >>= 64;
        }
        product[i + 4] = (uint64_t)carry;
    }
    const uint64_t *modulus = segment_moduli[prime_slot].value;
    if ((modulus[1] & modulus[2] & modulus[3]) == UINT64_MAX && modulus[0]) {
        segment_bigint_near_radix(out, product, modulus[0]);
        return;
    }

    // Barrett reduction with b = 2^64. Dropping the lowest three limbs of the
    // product before multiplying by floor(b^8/p) gives an estimate within two
    // of the quotient. Five limbs therefore hold the residual before correction.
    const uint64_t *reciprocal = segment_moduli[prime_slot].reciprocal;
    uint64_t scaled[10] = {0};
    for (unsigned i = 0; i < 5; ++i) {
        SegmentWide carry = 0;
        for (unsigned j = 0; j < 5; ++j) {
            carry += (SegmentWide)product[i + 3] * reciprocal[j] + scaled[i + j];
            scaled[i + j] = (uint64_t)carry;
            carry >>= 64;
        }
        scaled[i + 5] = (uint64_t)carry;
    }
    uint64_t rounded[5] = {0};
    for (unsigned i = 0; i < 5; ++i) {
        SegmentWide carry = 0;
        for (unsigned j = 0; j < 4 && i + j < 5; ++j) {
            carry += (SegmentWide)scaled[i + 5] * modulus[j] + rounded[i + j];
            rounded[i + j] = (uint64_t)carry;
            carry >>= 64;
        }
        if (i == 0) rounded[4] = (uint64_t)carry;
    }
    uint64_t remainder[5], reduced[5];
    const uint64_t extended[5] = {modulus[0], modulus[1], modulus[2], modulus[3], 0};
    (void)segment_bigint_sub(remainder, product, rounded, 5);
    while (!segment_bigint_sub(reduced, remainder, extended, 5)) {
        __builtin_memcpy(remainder, reduced, sizeof(remainder));
    }
    __builtin_memcpy(out, remainder, 4 * sizeof(*out));
}

static inline int segment_u256_ge(const uint64_t a[4], const uint64_t b[4]) {
    if (a[3] != b[3]) return a[3] > b[3];
    if (a[2] != b[2]) return a[2] > b[2];
    if (a[1] != b[1]) return a[1] > b[1];
    return a[0] >= b[0];
}

static inline int segment_u320_ge(const uint64_t a[5], const uint64_t b[5]) {
    if (a[4] != b[4]) return a[4] > b[4];
    if (a[3] != b[3]) return a[3] > b[3];
    if (a[2] != b[2]) return a[2] > b[2];
    if (a[1] != b[1]) return a[1] > b[1];
    return a[0] >= b[0];
}

static inline void segment_u320_add(uint64_t out[5], const uint64_t a[5], const uint64_t b[5]) {
    SegmentWide carry = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 5; ++i) {
        carry += (SegmentWide)a[i] + b[i];
        out[i] = (uint64_t)carry;
        carry >>= 64;
    }
}

static inline void segment_mul_u256_u64(uint64_t out[5], const uint64_t a[4], uint64_t m) {
    SegmentWide carry = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 4; ++i) {
        carry += (SegmentWide)a[i] * m;
        out[i] = (uint64_t)carry;
        carry >>= 64;
    }
    out[4] = (uint64_t)carry;
}

static inline unsigned segment_u256_bitlen(const uint64_t a[4]) {
    if (a[3]) return 256u - (unsigned)__builtin_clzll(a[3]);
    if (a[2]) return 192u - (unsigned)__builtin_clzll(a[2]);
    if (a[1]) return 128u - (unsigned)__builtin_clzll(a[1]);
    if (a[0]) return 64u - (unsigned)__builtin_clzll(a[0]);
    return 0u;
}

static inline uint64_t segment_extract_approx(const uint64_t x[4], unsigned shift) {
    const unsigned word = shift >> 6;
    const unsigned bit = shift & 63u;
    const uint64_t lo = x[word] >> bit;
    const uint64_t hi = (bit != 0u && word + 1u < 4u) ? (x[word + 1u] << (64u - bit)) : 0u;
    return ((lo | hi) << 31) | (x[0] & UINT64_C(0x7fffffff));
}

static inline int segment_lincomb_shr31(uint64_t out[4], const uint64_t a[4], const uint64_t b[4],
                                        int64_t f, int64_t g) {
    const uint64_t fa = (uint64_t)(f < 0 ? -f : f);
    const uint64_t ga = (uint64_t)(g < 0 ? -g : g);
    uint64_t pa[5], pb[5], sum[5];
    segment_mul_u256_u64(pa, a, fa);
    segment_mul_u256_u64(pb, b, ga);
    int neg;
    if ((f < 0) == (g < 0)) {
        segment_u320_add(sum, pa, pb);
        neg = (f < 0);
    } else if (segment_u320_ge(pa, pb)) {
        (void)segment_bigint_sub(sum, pa, pb, 5);
        neg = (f < 0);
    } else {
        (void)segment_bigint_sub(sum, pb, pa, 5);
        neg = (g < 0);
    }
    out[0] = (sum[0] >> 31) | (sum[1] << 33);
    out[1] = (sum[1] >> 31) | (sum[2] << 33);
    out[2] = (sum[2] >> 31) | (sum[3] << 33);
    out[3] = (sum[3] >> 31) | (sum[4] << 33);
    return neg;
}

static inline void segment_mod_lincomb_div2_31(uint64_t out[4], const uint64_t u[4],
                                               const uint64_t v[4], int64_t f, int64_t g,
                                               const uint64_t p[4], uint64_t p_inv31) {
    uint64_t ua[4], va[4];
    if (f < 0 && (u[0] | u[1] | u[2] | u[3])) {
        (void)segment_bigint_sub(ua, p, u, 4);
    } else {
        __builtin_memcpy(ua, u, 4 * sizeof(*u));
    }
    if (g < 0 && (v[0] | v[1] | v[2] | v[3])) {
        (void)segment_bigint_sub(va, p, v, 4);
    } else {
        __builtin_memcpy(va, v, 4 * sizeof(*v));
    }
    uint64_t pu[5], pv[5], s[5], qp[5];
    segment_mul_u256_u64(pu, ua, (uint64_t)(f < 0 ? -f : f));
    segment_mul_u256_u64(pv, va, (uint64_t)(g < 0 ? -g : g));
    segment_u320_add(s, pu, pv);
    const uint64_t q = (s[0] * p_inv31) & UINT64_C(0x7fffffff);
    segment_mul_u256_u64(qp, p, q);
    segment_u320_add(s, s, qp);
    out[0] = (s[0] >> 31) | (s[1] << 33);
    out[1] = (s[1] >> 31) | (s[2] << 33);
    out[2] = (s[2] >> 31) | (s[3] << 33);
    out[3] = (s[3] >> 31) | (s[4] << 33);
    if ((s[4] >> 31) || segment_u256_ge(out, p)) {
        (void)segment_bigint_sub(out, out, p, 4);
    }
}

static int jolt_segment_invmod(uint64_t out[4], const uint64_t input[4], unsigned prime_slot) {
    const uint64_t *p = segment_moduli[prime_slot].value;
    uint64_t a[4] = {input[0], input[1], input[2], input[3]};
    while (segment_u256_ge(a, p)) {
        (void)segment_bigint_sub(a, a, p, 4);
    }
    if ((a[0] | a[1] | a[2] | a[3]) == 0) return 0;
    uint64_t inv = p[0];
    inv *= UINT64_C(2) - p[0] * inv;
    inv *= UINT64_C(2) - p[0] * inv;
    inv *= UINT64_C(2) - p[0] * inv;
    inv *= UINT64_C(2) - p[0] * inv;
    const uint64_t p_inv31 = (-inv) & UINT64_C(0x7fffffff);
    uint64_t b[4] = {p[0], p[1], p[2], p[3]};
    uint64_t u[4] = {1, 0, 0, 0};
    uint64_t v[4] = {0, 0, 0, 0};
    for (;;) {
        if ((a[1] | a[2] | a[3]) == 0) {
            if (a[0] == 0) {
                if ((b[1] | b[2] | b[3]) == 0 && b[0] == 1) {
                    __builtin_memcpy(out, v, 4 * sizeof(*out));
                    return 1;
                }
                return 0;
            }
            if (a[0] == 1) {
                __builtin_memcpy(out, u, 4 * sizeof(*out));
                return 1;
            }
        }
        if ((b[1] | b[2] | b[3]) == 0 && b[0] == 1) {
            __builtin_memcpy(out, v, 4 * sizeof(*out));
            return 1;
        }
        const unsigned la = segment_u256_bitlen(a);
        const unsigned lb = segment_u256_bitlen(b);
        const unsigned len = la > lb ? la : lb;
        uint64_t xa, xb;
        if (len <= 64u) {
            xa = a[0];
            xb = b[0];
        } else {
            const unsigned shift = len - 33u;
            xa = segment_extract_approx(a, shift);
            xb = segment_extract_approx(b, shift);
        }
        int64_t f0 = 1, g0 = 0, f1 = 0, g1 = 1;
        for (unsigned i = 0; i < 31u; ++i) {
            if ((xa & 1u) == 0u) {
                xa >>= 1;
            } else {
                if (xa < xb) {
                    uint64_t tx = xa; xa = xb; xb = tx;
                    int64_t tf = f0; f0 = f1; f1 = tf;
                    int64_t tg = g0; g0 = g1; g1 = tg;
                }
                xa = (xa - xb) >> 1;
                f0 -= f1;
                g0 -= g1;
            }
            f1 *= 2;
            g1 *= 2;
        }
        uint64_t next_a[4], next_b[4];
        if (len <= 64u) {
            next_a[0] = xa; next_a[1] = 0; next_a[2] = 0; next_a[3] = 0;
            next_b[0] = xb; next_b[1] = 0; next_b[2] = 0; next_b[3] = 0;
        } else {
            if (segment_lincomb_shr31(next_a, a, b, f0, g0)) { f0 = -f0; g0 = -g0; }
            if (segment_lincomb_shr31(next_b, a, b, f1, g1)) { f1 = -f1; g1 = -g1; }
        }
        uint64_t next_u[4], next_v[4];
        segment_mod_lincomb_div2_31(next_u, u, v, f0, g0, p, p_inv31);
        segment_mod_lincomb_div2_31(next_v, u, v, f1, g1, p, p_inv31);
        __builtin_memcpy(a, next_a, 4 * sizeof(*a));
        __builtin_memcpy(b, next_b, 4 * sizeof(*b));
        __builtin_memcpy(u, next_u, 4 * sizeof(*u));
        __builtin_memcpy(v, next_v, 4 * sizeof(*v));
    }
}
