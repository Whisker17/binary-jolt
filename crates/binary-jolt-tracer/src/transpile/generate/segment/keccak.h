/* FIPS 202 Keccak-f[1600], with lanes in x + 5*y order. */
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3)
#include <arm_neon.h>
typedef uint64x2_t SegmentKeccakLane;
#define SEGMENT_LANE(word) vdupq_n_u64(word)
#define SEGMENT_WORD(lane) vgetq_lane_u64((lane), 0)
#define SEGMENT_XOR(a, b) veorq_u64((a), (b))
#define SEGMENT_XOR3(a, b, c) veor3q_u64((a), (b), (c))
#define SEGMENT_THETA(a, b) vrax1q_u64((a), (b))
#define SEGMENT_RHO(a, b, n) vxarq_u64((a), (b), ((64 - (n)) & 63))
#define SEGMENT_CHI(a, b, c) vbcaxq_u64((a), (c), (b))
#else
typedef uint64_t SegmentKeccakLane;
static inline uint64_t segment_keccak_rotate(uint64_t lane, unsigned bits) {
    return (lane << (bits & 63)) | (lane >> ((64 - bits) & 63));
}
#define SEGMENT_LANE(word) (word)
#define SEGMENT_WORD(lane) (lane)
#define SEGMENT_XOR(a, b) ((a) ^ (b))
#define SEGMENT_XOR3(a, b, c) ((a) ^ (b) ^ (c))
#define SEGMENT_THETA(a, b) ((a) ^ segment_keccak_rotate((b), 1))
#define SEGMENT_RHO(a, b, n) segment_keccak_rotate(((a) ^ (b)), (n))
#define SEGMENT_CHI(a, b, c) ((a) ^ (~(b) & (c)))
#endif

static void jolt_segment_keccak_f(uint64_t words[25]) {
    static const uint64_t constants[24] = {
        UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082),
        UINT64_C(0x800000000000808a), UINT64_C(0x8000000080008000),
        UINT64_C(0x000000000000808b), UINT64_C(0x0000000080000001),
        UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009),
        UINT64_C(0x000000000000008a), UINT64_C(0x0000000000000088),
        UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000a),
        UINT64_C(0x000000008000808b), UINT64_C(0x800000000000008b),
        UINT64_C(0x8000000000008089), UINT64_C(0x8000000000008003),
        UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
        UINT64_C(0x000000000000800a), UINT64_C(0x800000008000000a),
        UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008080),
        UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008),
    };
    SegmentKeccakLane state[25];
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) state[i] = SEGMENT_LANE(words[i]);
    for (unsigned round = 0; round < 24; ++round) {
        SegmentKeccakLane parity[5], theta[5], rotated[25];
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            const SegmentKeccakLane first = SEGMENT_XOR3(state[x], state[x + 5], state[x + 10]);
            parity[x] = SEGMENT_XOR3(first, state[x + 15], state[x + 20]);
        }
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            theta[x] = SEGMENT_THETA(parity[(x + 4) % 5], parity[(x + 1) % 5]);
        }
        // Keep the rotation immediate for XAR, and place its result at the pi destination.
        #define RHO_PI(x, y, n) rotated[(y) + 5 * ((2 * (x) + 3 * (y)) % 5)] = \
            SEGMENT_RHO(state[(x) + 5 * (y)], theta[x], (n))
        RHO_PI(0, 0, 0);  RHO_PI(1, 0, 1);  RHO_PI(2, 0, 62); RHO_PI(3, 0, 28); RHO_PI(4, 0, 27);
        RHO_PI(0, 1, 36); RHO_PI(1, 1, 44); RHO_PI(2, 1, 6);  RHO_PI(3, 1, 55); RHO_PI(4, 1, 20);
        RHO_PI(0, 2, 3);  RHO_PI(1, 2, 10); RHO_PI(2, 2, 43); RHO_PI(3, 2, 25); RHO_PI(4, 2, 39);
        RHO_PI(0, 3, 41); RHO_PI(1, 3, 45); RHO_PI(2, 3, 15); RHO_PI(3, 3, 21); RHO_PI(4, 3, 8);
        RHO_PI(0, 4, 18); RHO_PI(1, 4, 2);  RHO_PI(2, 4, 61); RHO_PI(3, 4, 56); RHO_PI(4, 4, 14);
        #undef RHO_PI
        #pragma clang loop unroll(full)
        for (unsigned y = 0; y < 25; y += 5) {
            #pragma clang loop unroll(full)
            for (unsigned x = 0; x < 5; ++x) {
                state[y + x] = SEGMENT_CHI(
                    rotated[y + x], rotated[y + (x + 1) % 5], rotated[y + (x + 2) % 5]);
            }
        }
        state[0] = SEGMENT_XOR(state[0], SEGMENT_LANE(constants[round]));
    }
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) words[i] = SEGMENT_WORD(state[i]);
}

#undef SEGMENT_LANE
#undef SEGMENT_WORD
#undef SEGMENT_XOR
#undef SEGMENT_XOR3
#undef SEGMENT_THETA
#undef SEGMENT_RHO
#undef SEGMENT_CHI

static void jolt_segment_keccak(uint64_t *out, const uint64_t *first, const uint64_t *second,
                               unsigned state_words, unsigned message_words,
                               uint64_t delimiter, uint64_t final_lane) {
    if (state_words) {
        __builtin_memcpy(out, first, state_words * sizeof(*out));
        for (unsigned i = 0; i < message_words; ++i) out[i] ^= second[i];
        jolt_segment_keccak_f(out);
    } else {
        uint64_t state[25] = {0};
        const unsigned half = message_words / 2;
        __builtin_memcpy(state, first, half * sizeof(*state));
        __builtin_memcpy(state + half, second, half * sizeof(*state));
        state[8] = delimiter;
        state[16] = final_lane;
        jolt_segment_keccak_f(state);
        __builtin_memcpy(out, state, half * sizeof(*state));
    }
}
