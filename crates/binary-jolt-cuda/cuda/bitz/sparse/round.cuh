#pragma once

#include "sparse.cuh"
#include "comparison.cuh"
#include "decoder.cuh"

namespace bjc_sparse {
SPARSE_HD bool comparison(const Member& m) { return m.kind != 2; }
SPARSE_HD U columns(const Member& m) { return comparison(m) ? 8 : 4; }
SPARSE_HD U active(const Member& m, U depth) {
    return (m.live + (U(1) << depth) - 1) >> depth;
}

SPARSE_HD F128* row_address(const Args& a, const Member& m, U index, U depth) {
    return reinterpret_cast<F128*>(a.p[5]) + ((4 * index) << depth);
}

SPARSE_HD Endpoint expand(const Args& a, const Member& m, Packed packed) {
    if (comparison(m)) return comparison_expand(a, m, packed);
    Endpoint values{};
    for (U i = 0; i < 4; ++i) values.values[i] = packed.values[i];
    return values;
}

SPARSE_HD Packed pack(const Args& a, const Member& m, U index) {
    return comparison(m) ? comparison_pack(a, m, index) : decoder_pack(a, m, index);
}

SPARSE_HD Endpoint padding(const Args& a, const Member& m, U index, U depth) {
    if (comparison(m)) return comparison_expand(a, m, comparison_pack(a, m, m.live));
    return decoder_dummy(a, m, index, depth);
}

template <U Cols>
SPARSE_HD void store_folded_n(const Args& a, const Member& m, U index, U depth, const Endpoint& row) {
    F128* out = row_address(a, m, index, depth);
    for (U i = 0; i < Cols; ++i) out[i] = row.values[i];
}

SPARSE_HD Endpoint load_cmp(const Args& a, const Member& m, U index, U depth, const F128* prepared) {
    if (index >= active(m, depth))
        return comparison_expand_from(comparison_pack_from(a, m, m.live, prepared), prepared);
    const auto* in = row_address(a, m, index, depth);
    if (depth == 0) return comparison_expand_from(*reinterpret_cast<const Packed*>(in), prepared);
    Endpoint out{};
    for (U col = 0; col < 8; ++col) out.values[col] = in[col];
    return out;
}

SPARSE_HD Endpoint restricted_cmp(const Args& a, const Member& m, U index, U depth,
                                  const F128* prepared) {
    const Endpoint low = load_cmp(a, m, 2 * index, depth - 1, prepared);
    const Endpoint high = load_cmp(a, m, 2 * index + 1, depth - 1, prepared);
    Endpoint out{};
    const F128 challenge = bound_point(a)[a.round - 1];
    for (U i = 0; i < 8; ++i) out.values[i] = bind(low.values[i], high.values[i], challenge);
    return out;
}

SPARSE_HD Endpoint load_dec(const Args& a, const Member& m, U index, U depth) {
    if (index >= active(m, depth)) return decoder_dummy(a, m, index, depth);
    const auto* in = row_address(a, m, index, depth);
    Endpoint out{};
    for (U col = 0; col < 4; ++col) out.values[col] = in[col];
    return out;
}

SPARSE_HD Endpoint restricted_dec(const Args& a, const Member& m, U index, U depth) {
    const Endpoint low = load_dec(a, m, 2 * index, depth - 1);
    const Endpoint high = load_dec(a, m, 2 * index + 1, depth - 1);
    Endpoint out{};
    const F128 challenge = bound_point(a)[a.round - 1];
    for (U i = 0; i < 4; ++i) out.values[i] = bind(low.values[i], high.values[i], challenge);
    return out;
}

SPARSE_HD Endpoint load(const Args& a, const Member& m, U index, U depth) {
    return comparison(m) ? load_cmp(a, m, index, depth, history(a, m)) : load_dec(a, m, index, depth);
}

SPARSE_HD Endpoint restricted(const Args& a, const Member& m, U index, U depth) {
    return comparison(m) ? restricted_cmp(a, m, index, depth, history(a, m))
                         : restricted_dec(a, m, index, depth);
}

SPARSE_HD Endpoint packed_row(const Args& a, const Member& m, U index) {
    const Packed packed = pack(a, m, index);
    *reinterpret_cast<Packed*>(row_address(a, m, index, 0)) = packed;
    return expand(a, m, packed);
}

SPARSE_HD void store_folded(const Args& a, const Member& m, U index, U depth, const Endpoint& row) {
    if (comparison(m)) store_folded_n<8>(a, m, index, depth, row);
    else store_folded_n<4>(a, m, index, depth, row);
}

SPARSE_HD void init_item(const Args& a, const Member& m, U item) {
    if (comparison(m) && item <= m.live) comparison_scatter(a, m, item, fields(a));
}

SPARSE_HD void prepare_item(const Args& a, const Member& m, U item) {
    if (comparison(m)) {
        if (a.round == m.bit_rounds + PositionRounds && item < ComparisonPreparation)
            comparison_prepare(a, m, item);
    } else if (a.round >= m.bit_rounds && a.round <= m.bit_rounds + PositionRounds) {
        decoder_prepare(a, m, item);
    }
}

template <bool ComparisonPosition = true>
SPARSE_HD void round_item(const Args& a, const Member& m, U item, F128 (&sums)[Nodes]) {
    if (a.round < m.bit_rounds + 6) {
        if (comparison(m)) {
            if (a.round < PositionRounds) {
                constexpr unsigned parts = Threads / 64;
                const unsigned suffixes = 64u >> (a.round + 1);
                const unsigned active_parts = suffixes < parts ? suffixes : parts;
                if (item < 64 * active_parts)
                    comparison_prefix<false>(a, m, item % 64, sums, item / 64, active_parts);
            } else if constexpr (ComparisonPosition) {
                if (item < 64) comparison_prefix(a, m, item, sums);
            }
        } else if (item < m.live) {
            decoder_prefix(a, m, item, sums);
        }
        return;
    }
    const U start = record_start(m);
    if (a.round < start) return;
    const U depth = a.round - start;
    const U live = active(m, depth);
    const U pairs = (live + 1) / 2;
    if (item >= pairs) return;
    const U first = 2 * item;
    const bool has_high = first + 1 < live;
    Endpoint low, high;
    if (depth == 0) {
        low = packed_row(a, m, first);
        high = has_high ? packed_row(a, m, first + 1) : padding(a, m, first + 1, depth);
    } else {
        // The two folded rows read four disjoint parents before either lower
        // address is overwritten. At depth one a comparison uses both packed slots.
        low = restricted(a, m, first, depth);
        high = has_high ? restricted(a, m, first + 1, depth) : padding(a, m, first + 1, depth);
        store_folded(a, m, first, depth, low);
        if (has_high) store_folded(a, m, first + 1, depth, high);
    }
    if (comparison(m)) {
        comparison_body(a, m, item, low, high, sums);
        if (item == 0) comparison_tail(a, m, pairs, sums);
    } else {
        decoder_body(a, m, low, high, sums);
    }
}

SPARSE_HD void finish_member(const Args& a, const Member& m, F128* out) {
    const U depth = a.round - record_start(m);
    const Endpoint row = depth == 0 ? expand(a, m, pack(a, m, 0)) : restricted(a, m, 0, depth);
    for (U i = 0; i < Nodes; ++i) out[i] = zero();
    if (comparison(m)) {
        const U count = m.kind == 0 ? 7 : 8;
        for (U i = 0; i < count; ++i) out[i] = row.values[i];
    } else {
        for (U i = 0; i < 3; ++i) out[i] = row.values[i + 1];
    }
}

struct Terminal {
    U destination, ticket, source, generation, completed;
};
struct Stamp {
    U ticket, source, generation, fault, completed, failure;
};
static_assert(sizeof(Terminal) == 40 && sizeof(Stamp) == 48);

}
#include "factors.cuh"
namespace bjc_sparse {
// Placed history ends with a cursor private to this member. The stream
// orders successive kernels. Only the last CTA advances the cursor.
struct Cursor {
    U ticket, ordinal, point, prologue, round, stage, completion;
    unsigned arrivals, reserved;
};
static_assert(sizeof(Cursor) == 4 * sizeof(F128));
constexpr U Reduction = Clear + 1;

SPARSE_HD Cursor& cursor(const Args& a) {
    return reinterpret_cast<Cursor*>(reinterpret_cast<F128*>(a.p[4]) + a.history_fields)[-1];
}

SPARSE_HD bool ready(const Args& a, const Terminal& terminal, U stage) {
    if (a.source != Source::Placed) return true;
    if (!current(a, terminal)) {
        a.placed.reject(2);
        return false;
    }
    const auto prefix = bound_point(a)[record_start(a.member) + a.member.log_capacity];
    const U expected = stage == Clear || stage == Init ? 0 : a.point[1].hi + a.round;
    if (prefix.lo == terminal.ticket && prefix.hi == expected) {
        if (stage == Clear && !a.round) return true;
        const auto& c = cursor(a);
        if (c.ticket == terminal.ticket && c.ordinal == a.point[1].lo &&
            c.point == a.p[0] && c.prologue == a.point[0].lo &&
            c.completion == terminal.destination && c.round == a.round && c.stage == stage)
            return true;
    }
    a.placed.reject(3);
    return false;
}

// One CTA publishes the ticket only after every histogram bin has been cleared.
SPARSE_HD void clear_history(const Args& a, const Terminal& t, U lane, U stride) {
    if (!ready(a, t, Clear)) return;
    auto* data = history(a, a.member);
    for (U i = lane; i < a.history_fields - 4; i += stride) data[i] = zero();
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
    if (!lane)
        cursor(a) = {t.ticket, a.point[1].lo, a.p[0], a.point[0].lo, 0, Init, t.destination, 0, 0};
}

SPARSE_HD void complete(const Args& a, const Terminal& t, U stage) {
    if (a.source != Source::Placed) return;
    auto& c = cursor(a);
#ifdef __CUDA_ARCH__
    __syncthreads();
    if (threadIdx.x || atomicAdd(&c.arrivals, 1u) != gridDim.x - 1) return;
#endif
    const U records = record_start(a.member);
    const U end = records + a.member.log_capacity;
    U round = a.round;
    U next = Round;
    if (stage == Round && a.tiles > 1) next = Reduction;
    else if (stage == Round || stage == Reduction) {
        ++round;
        if (round == records || (!comparison(a.member) &&
            round >= a.member.bit_rounds && round < records)) next = Prepare;
        else if (round == end) next = Finish;
    } else if (stage == Prepare && round == end) next = Finish;
    c = {t.ticket, a.point[1].lo, a.p[0], a.point[0].lo, round, next, t.destination, 0, 0};
}

// The terminal kernels are serialized on the proof stream. A singleton
// can first encounter a bad cycle in finish_member itself.
SPARSE_HD void finish_checked(const Args& a, const Terminal& terminal) {
    auto* out = reinterpret_cast<F128*>(a.p[7]);
    if (a.source != Source::Placed) {
        finish_member(a, a.member, out);
        return;
    }
    F128 pending[Nodes];
    if (ready(a, terminal, Finish)) {
        finish_member(a, a.member, pending);
        cursor(a).ticket = 0;
    }
    auto& previous = *reinterpret_cast<Stamp*>(terminal.destination);
    if (terminal.completed != a.point[1].lo || (terminal.completed &&
        (previous.ticket != terminal.ticket || previous.source != terminal.source ||
         previous.generation != terminal.generation || previous.fault != a.placed.fault ||
         previous.completed != terminal.completed || previous.failure))) a.placed.reject(3);
    auto* latch = reinterpret_cast<unsigned*>(a.placed.fault);
#ifdef __CUDA_ARCH__
    const unsigned failure = atomicAdd(latch, 0u);
#else
    const unsigned failure = *latch;
#endif
    if (!failure)
        for (U i = 0; i < Nodes; ++i) out[i] = pending[i];
    previous = {terminal.ticket, terminal.source, terminal.generation, a.placed.fault,
                terminal.completed + 1, failure};
}
}
