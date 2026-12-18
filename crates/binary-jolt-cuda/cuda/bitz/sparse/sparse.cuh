#pragma once

#include "round/recipe_fields.cuh"
#include "bitz/records_projection/placed.cuh"

namespace bjc_sparse {
using U = uint64_t;
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

#ifdef __CUDACC__
#define SPARSE_HD __host__ __device__ inline
#else
#define SPARSE_HD inline
#endif

enum Op : U { Init, Prepare, Round, Finish, Clear };
constexpr U ComparisonHistory = 3 * 64 * 16 * 16 + 64 * 8;
constexpr U ComparisonPreparation = 533;
constexpr U DecoderSources = 128;
constexpr U PositionRounds = 6;
constexpr U Nodes = 8;
constexpr U Threads = 256;
constexpr U MaxRounds = 44;

// Each launch advances one member in its own suffix of the outer point.
struct Member {
    U kind, bit_rounds, log_capacity, live;
    U width, left, right;
};

struct Packet {
    U p[8];
    Member member;
    U tiles, history_fields, round;
    Op op;
    F128 point[MaxRounds];
    U dummy[5];
};
static_assert(sizeof(Packet) == 896);

enum class Source : U { Separate, Placed };
struct Args : Packet {
    Source source;
    bjc_records::PlacedM placed;
    U first, pointers;
};

// Placed rows have their own slab. Slot zero then holds the writer's
// device-resident point suffix, which changes on every graph replay.
SPARSE_HD const F128* bound_point(const Args& a) {
    return a.source == Source::Placed ? reinterpret_cast<const F128*>(a.p[0]) : a.point;
}

struct Row { U left, right, meta; };
struct Packed { F128 values[4]; };
struct Endpoint { F128 values[8]; };
static_assert(sizeof(Row) == 24);

SPARSE_HD F128 one() { return {1, 0}; }
SPARSE_HD F128 zero() { return {0, 0}; }

SPARSE_HD U record_start(const Member& m) {
    return m.bit_rounds + PositionRounds;
}

SPARSE_HD Row raw(const Args& a, const Member& m, U index) {
    const U mask = ~U(0) >> (64 - m.width);
    const bool live = index < m.live;
    const bool placed = live && a.source == Source::Placed;
    U cycle = 0;
    if (placed && !a.placed.cycle(a.pointers, index, cycle)) return {};
    const U* record = live && !placed ? reinterpret_cast<const U*>(a.p[0]) + 5 * index : a.dummy;
    const auto word = [&](U i) {
        return placed ? a.placed.word(i, a.first + index, cycle) : record[i];
    };
    const U flags = placed ? a.placed.native(cycle) : record[4];
    const U position = placed ? a.placed.position(flags) : flags & 63;
    if (m.kind == 2) return {word(3) & mask, 0, position};
    const U divisor = word(1);
    const auto operand = [&](U code) { return (code & 3) == 1 ? divisor : word(code & 3); };
    const auto key = [&](U code) {
        U value = operand(code);
        if (code & 16) value ^= U(0) - ((operand(code >> 2) >> (m.width - 1)) & 1);
        return value & mask;
    };
    const U sign = (divisor >> (m.width - 1)) & 1;
    const U differ = placed ? a.placed.flag(flags, 4) : (flags >> 10) & 1;
    const U zero = placed ? a.placed.flag(flags, 2) : (flags >> 8) & 1;
    const U meta = position | (differ << 6) | (zero << 7) | (sign << 8);
    return {key(m.left), key(m.right), meta};
}

SPARSE_HD const F128* fields(const Args& a) {
    return reinterpret_cast<const F128*>(a.p[2]);
}

SPARSE_HD const U* shape(const Args& a, const Member& m) {
    return reinterpret_cast<const U*>(a.p[1]);
}

#include "sparse_decoder.cuh"
SPARSE_HD unsigned decoder_map(U width, U position, U bit) {
    return DecoderMap[width == 64][64 * position + bit];
}

SPARSE_HD F128* history(const Args& a, const Member& m) {
    return reinterpret_cast<F128*>(a.p[4]);
}

SPARSE_HD F128 f128_mul_x(F128 a) {
    return bjc_recipe::BinaryOps{}.mul_x(a);
}

SPARSE_HD F128 eq_at(const F128* point, U depth, U index) {
    if (depth == 0) return one();
    F128 value = (index & 1) ? point[0] : f128_add(one(), point[0]);
    for (U i = 1; i < depth; ++i) {
        const auto x = point[i];
        value = f128_mul(value, (index >> i) & 1 ? x : f128_add(one(), x));
    }
    return value;
}

SPARSE_HD F128 eq_prefix_mass(const F128* point, U depth, U end) {
    if (end >= (U(1) << depth)) return one();
    F128 mass = zero(), prefix = one();
    while (depth != 0) {
        --depth;
        const auto x = point[depth], low = f128_add(one(), x);
        if ((end >> depth) & 1) {
            mass = f128_add(mass, f128_mul(prefix, low));
            prefix = f128_mul(prefix, x);
        } else {
            prefix = f128_mul(prefix, low);
        }
    }
    return mass;
}

SPARSE_HD F128 bind(F128 low, F128 high, F128 x) {
    const bjc_recipe::BinaryOps ops;
    const F128 coordinate[1] = {x};
    F128 out[1];
    bjc_recipe::affine(ops, &low, &high, coordinate, out);
    return out[0];
}

SPARSE_HD F128 trial(F128 low, F128 high, U node) {
    if (node == 0) return low;
    if (node == 1) return high;
    const F128 slope = f128_add(low, high);
    const F128 base = (node & 1) ? high : low;
    if (node < 4) return f128_add(base, f128_mul_x(slope));
    if (node < 6) return f128_add(base, f128_mul_x(f128_mul_x(slope)));
    const bjc_recipe::BinaryOps ops;
    const F128 linear[2] = {low, slope};
    F128 values[7];
    bjc_recipe::linear_at_nodes(ops, linear, values);
    return values[node - 2];
}
}
