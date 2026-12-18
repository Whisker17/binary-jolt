#include <cstring>
#include "round.cuh"

static void run_sparse(const bjc_sparse::Args& a, bjc_sparse::Terminal terminal, const bjc_sparse::FactorPlan* plan = nullptr) {
    using namespace bjc_sparse;
    const auto& m = a.member;
    auto* out = reinterpret_cast<F128*>(a.p[7]);
    if (a.op == Finish) {
        finish_checked(a, terminal);
        return;
    }
    if (a.op == Clear) {
        clear_history(a, terminal, 0, 1);
        return;
    }
    if (a.op == Init && !plan)
        std::memset(reinterpret_cast<void*>(a.p[4]), 0, a.history_fields * sizeof(F128));
    if (!ready(a, terminal, a.op)) return;
    F128 sums[Nodes]{};
    for (U i = 0; i < a.tiles * Threads; ++i) {
        if (a.op == Init) {
            if (plan) placed_init(a, *plan, i);
            else init_item(a, m, i);
        }
        if (a.op == Prepare) prepare_item(a, m, i);
        if (a.op == Round) round_item(a, m, i, sums);
    }
    complete(a, terminal, a.op);
    if (a.op == Round) {
        if (a.tiles > 1 && ready(a, terminal, Reduction)) complete(a, terminal, Reduction);
        std::memcpy(out, sums, sizeof(sums));
    }
}

extern "C" void binary_jolt_bitz_sparse_host(const bjc_sparse::Packet* args) {
    using namespace bjc_sparse;
    run_sparse(Args{*args, Source::Separate, {}, 0, 0}, {});
}

extern "C" void binary_jolt_bitz_sparse_placed_host(const bjc_sparse::Packet* args,
        const bjc_records::PlacedM* placed, uint64_t first, uint64_t pointers,
        const bjc_sparse::Terminal* terminal, const bjc_sparse::FactorPlan* plan) {
    using namespace bjc_sparse;
    run_sparse(Args{*args, Source::Placed, *placed, first, pointers}, *terminal, plan);
}

extern "C" void binary_jolt_bitz_sparse_placed_row_host(const bjc_records::PlacedM* placed,
        uint64_t first, uint64_t pointers, const bjc_sparse::Member* member,
        uint64_t index, bjc_sparse::Row* output) {
    using namespace bjc_sparse;
    const Args a{{}, Source::Placed, *placed, first, pointers};
    *output = raw(a, *member, index);
}
