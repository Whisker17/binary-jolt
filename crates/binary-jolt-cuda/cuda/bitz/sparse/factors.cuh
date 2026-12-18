#pragma once

namespace bjc_sparse {
struct Window {
    U base;
    uint32_t first_rank;
    uint8_t height_log, start, width, stride_log, low_log, gap, reserved[6];
};

struct FactorPlan {
    U ordinal, row_log, column_log, pieces[2], count;
    Window windows[128];
};
static_assert(sizeof(FactorPlan) == 3120);

SPARSE_HD const F128* prologue(const Args& a) {
    return reinterpret_cast<const F128*>(a.point[0].lo);
}

// The writer publishes the receipt after its draw and normalization checks.
// Bind the ticket even when the next graph reuses all addresses.
SPARSE_HD bool current(const Args& a, const Terminal& t) {
    const F128* r = prologue(a);
    return r[0].lo == t.ticket && r[0].hi == t.source &&
        r[1].lo == t.generation && r[1].hi == a.placed.fault &&
        r[2].lo == a.point[1].lo && r[2].hi == a.placed.slab &&
        r[3].lo == a.placed.rows &&
        r[3].hi == (comparison(a.member) ? a.member.log_capacity + 8 : 2);
}

SPARSE_HD void comparison_factors(const Args& a, const F128* tau, U item) {
    if (item >= 64) return;
    const U log = a.member.log_capacity;
    auto* generated = reinterpret_cast<F128*>(a.p[2]);
    if (item < log) generated[item] = tau[item];
    const auto* xi = tau + log;
    const auto origin = item == 0 ? one() : zero();
    const F128 indicators[] = {eq_at(xi, 6, item), origin, origin};
    F128 factors[3];
    bjc_recipe::comparison_factors(bjc_recipe::BinaryOps{}, xi + 6, indicators, factors);
    for (unsigned j = 0; j < 3; ++j) generated[log + 64*j + item] = factors[j];
}

// Factor the original tensor at a decoder window. Low record bits index
// rows. Higher record bits stay as a point. All other column bits are fixed
// by the rectangle and the source bit, even when a row is narrower than a word.
SPARSE_HD void decoder_factors(const Args& a, const FactorPlan& p, const F128* draws, U item) {
    auto* metadata = reinterpret_cast<U*>(a.p[1]);
    auto* output = reinterpret_cast<F128*>(a.p[2]);
    if (item == 0) {
        if (draws[2].lo != p.pieces[0] || draws[2].hi != p.pieces[1]) a.placed.reject(2);
        bjc_recipe::decoder_claim(bjc_recipe::BinaryOps{}, draws, draws + 3,
                                  reinterpret_cast<F128*>(a.p[3]));
        if (a.point[0].hi == 9) {
            const auto value = *reinterpret_cast<F128*>(a.p[3]);
            if (value.lo != a.point[3].lo || value.hi != a.point[3].hi) a.placed.reject(2);
        }
    }
    // The joint writer retains the verifier's combined supports. Only the
    // decoder coefficients depend on the device prologue.
    if (a.point[0].hi == 9) {
        if (item < metadata[2]) {
            const auto* group = metadata + 3 + 4 * (metadata[1] + item);
            output[group[2]] = f128_mul(output[group[2]], draws[group[1]]);
        }
        return;
    }
    const F128* rows = draws + 5;
    const F128* columns = rows + (U(1) << p.row_log);
    if (item == 0) {
        metadata[0] = a.member.width;
        metadata[1] = metadata[2] = p.count;
    }
    U first = 0;
    for (U i = 0; i < p.count; ++i) {
        const auto& w = p.windows[i];
        const U high = w.height_log - w.low_log;
        const U offset = w.stride_log > p.row_log ? w.stride_log - p.row_log : 0;
        const U end = first + high + 1 + (U(64) << w.low_log);
        if (item >= end) {
            first = end;
            continue;
        }
        if (item == first) {
            U* support = metadata + 3 + 4*i;
            support[0] = w.first_rank;
            support[1] = w.low_log;
            support[2] = high;
            support[3] = first;
            U* group = support + 4*p.count;
            group[0] = i;
            group[1] = w.gap;
            group[2] = first + high;
            group[3] = first + high + 1;
        }
        const U index = item - first;
        if (index < high) output[item] = columns[offset + index];
        else if (index == high) output[item] = draws[w.gap];
        else {
            const U cell = index - high - 1;
            const U bit = cell % 64;
            F128 value{};
            if (bit >= w.start && bit - w.start < w.width) {
                const U address = w.base + (cell / 64 << w.stride_log) + bit - w.start;
                const U column = address >> p.row_log;
                value = rows[address & ((U(1) << p.row_log) - 1)];
                for (U k = 0; k < p.column_log; ++k) {
                    if (offset <= k && k < offset + high) continue;
                    const F128 x = columns[k];
                    value = f128_mul(value, ((column >> k) & 1) ? x : f128_add(one(), x));
                }
            }
            output[item] = value;
        }
        return;
    }
}

SPARSE_HD void placed_init(const Args& a, const FactorPlan& p, U item) {
    const F128* draws = prologue(a) + 4;
    if (comparison(a.member)) {
        if (item == 0) *reinterpret_cast<F128*>(a.p[3]) = zero();
        comparison_factors(a, draws, item);
        if (item <= a.member.live) comparison_scatter(a, a.member, item, draws);
    } else {
        decoder_factors(a, p, draws, item);
    }
}
}
