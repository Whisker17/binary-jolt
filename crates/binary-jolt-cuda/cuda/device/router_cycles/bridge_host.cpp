// C++17 host wrappers over `router_cycles/bridge.cuh` for macOS and Linux host
// parity and ABI verification under `--features test-utils`.

#include "device/router_cycles/bridge.cuh"

using bjc::F128;
using bjg_bridge::CompactR0Tile;
using bjg_bridge::CompactR1Pair;
using bjg_bridge::MappedTerm;
using bjg_bridge::SparseEntry;

extern "C" void binary_jolt_bridge_project_host(
    uint32_t gather_count, uint32_t source_count, const uint64_t* gather_starts,
    const uint32_t* gather_sources, const MappedTerm* terms, uint64_t term_count,
    const F128* tables, uint64_t table_len, const F128* points, uint64_t points_len,
    const F128* eq_bit, const F128* alphas, const uint32_t* record_cycles, uint64_t live_records,
    uint64_t cycles, F128* unscaled_out, F128* combined_out) {
  for (uint64_t rank = 0; rank < live_records; ++rank) {
    const uint64_t cycle = record_cycles[rank];
    if (cycle >= cycles) continue;
    bjg_bridge::project_mapped_gathers_record(
        gather_count, source_count, gather_starts, gather_sources, terms, term_count, tables,
        table_len, points, points_len, eq_bit, alphas, rank, cycle, cycles, unscaled_out,
        combined_out);
  }
}

extern "C" void binary_jolt_bridge_sparse_round_host(
    const SparseEntry* entries, const F128* missing_sources, uint64_t count, const F128* r,
    F128 sums_out[3], SparseEntry* next_entries, uint64_t* next_count) {
  bjg_bridge::sparse_round_step(entries, missing_sources, count, *r, sums_out, next_entries,
                                next_count);
}

extern "C" void binary_jolt_bridge_sparse_materialize_host(
    const SparseEntry* entries, uint64_t count, const F128* gap_sources, uint64_t dense_len,
    F128* dense_sources, F128* dense_weights) {
  bjg_bridge::sparse_materialize_dense(entries, count, gap_sources, dense_len, dense_sources,
                                       dense_weights);
}

extern "C" bool binary_jolt_bridge_pack_code_host(const uint8_t codes[bjg_bridge::kRoles],
                                                  bool exit_flag, uint32_t* out) {
  return bjg_bridge::pack_weighted_code(codes, exit_flag, out);
}

extern "C" bool binary_jolt_bridge_unpack_code_host(uint32_t word,
                                                    uint8_t codes[bjg_bridge::kRoles],
                                                    bool* exit_flag) {
  return bjg_bridge::unpack_weighted_code(word, codes, exit_flag);
}

extern "C" void binary_jolt_bridge_compact_r0_r1_r2_host(
    const F128 variant[4], const F128 memory[4], const F128 compare[4], const uint32_t codes[4],
    const uint64_t rs2[4], const F128 branch[4], const F128* byte_tables,
    const F128* factor_tables, uint64_t factor_len,
    const uint32_t factor_offsets[bjg_bridge::kRoles], const F128* exit_scale, const F128* r0,
    const F128* r1, F128 full_r1_even[bjg_bridge::kFullColumns],
    F128 full_r1_odd[bjg_bridge::kFullColumns], F128 full_r2[bjg_bridge::kFullColumns]) {
  CompactR0Tile tile{};
  for (uint32_t i = 0; i < 4; ++i) {
    bjg_bridge::compact_r0_store(&tile, i, variant[i], memory[i], compare[i], codes[i]);
  }
  CompactR1Pair p0{}, p1{};
  bjg_bridge::compact_r1_bind_from_r0(&tile, 0, rs2[0], branch[0], rs2[1], branch[1], byte_tables,
                                      factor_tables, factor_len, factor_offsets, *exit_scale, *r0,
                                      full_r1_even, &p0);
  bjg_bridge::compact_r1_bind_from_r0(&tile, 2, rs2[2], branch[2], rs2[3], branch[3], byte_tables,
                                      factor_tables, factor_len, factor_offsets, *exit_scale, *r0,
                                      full_r1_odd, &p1);
  bjg_bridge::compact_r2_bind(p0, p1, factor_tables, factor_len, factor_offsets, *exit_scale, *r0,
                              *r1, full_r2);
}
