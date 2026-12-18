// L2 active-router resident bridge primitives:
// - Mapped M gather directory lowering without a 64-term cap
// - Zero-alpha-safe unscaled pushed weight projection and per-SourceId combined accumulation
// - Sparse-to-dense round folding with missing-sibling gap source handling
// - Real 52 B/cycle planar compact R0 -> R1 -> R2 weighted code packing
//
// Shared between CUDA device kernels (`router_cycles.cu`) and the C++17 host
// conformance wrapper (`bridge_host.cpp`).

#pragma once

#include "f128.cuh"
#include <cstdint>

#ifdef __CUDACC__
#define BJG_BRIDGE_HD __host__ __device__ __forceinline__
#else
#define BJG_BRIDGE_HD inline
#endif

namespace bjg_bridge {

using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

// L2 tile sizing constants.
constexpr uint32_t kTileCycles512 = 512;
constexpr uint32_t kTileBytes512 = 43008;
constexpr uint32_t kHalfTileCycles256 = 256;
constexpr uint32_t kHalfTileBytes256 = 21504;
constexpr uint32_t kCompactR0CycleBytes = 52;
constexpr uint32_t kCompactR0TileBytes = kHalfTileCycles256 * kCompactR0CycleBytes;
static_assert(kTileCycles512 == 2 * kHalfTileCycles256, "tile holds two 256-cycle half-tiles");
static_assert(kCompactR0TileBytes == 13312, "compact R0 256-cycle tile is 13,312 bytes");
static_assert(kTileBytes512 == 2 * kHalfTileBytes256, "512-cycle tile is two 256-cycle half-tiles");

// Canonical weighted role packing:
// [Variant(0), Pos0(1), Pos1(2), ShiftKind(3), KeyKind(4), AccessKind(5), Branch(6), ShouldBranch(7)]
constexpr uint32_t kRoles = 8;
constexpr uint32_t kExitBit = 30;
constexpr uint32_t kReservedBit = 31;
constexpr uint32_t kShapes = 5;
constexpr uint32_t kFullColumns = kShapes + kRoles + 1;
constexpr uint32_t kKeptR1Columns = 10;
constexpr uint32_t kByteTableEntries = 8 * 256;
static_assert(kByteTableEntries == 2048, "8 byte tables of 256 entries");

BJG_BRIDGE_HD constexpr uint32_t role_count(uint32_t role) {
  switch (role) {
    case 0:
      return 65;
    case 1:
    case 2:
    case 3:
    case 4:
      return 9;
    case 5:
      return 17;
    case 6:
    case 7:
      return 2;
    default:
      return 0;
  }
}

BJG_BRIDGE_HD constexpr uint32_t role_width(uint32_t role) {
  switch (role) {
    case 0:
      return 7;
    case 1:
    case 2:
    case 3:
    case 4:
      return 4;
    case 5:
      return 5;
    case 6:
    case 7:
      return 1;
    default:
      return 0;
  }
}

BJG_BRIDGE_HD constexpr uint32_t role_offset(uint32_t role) {
  switch (role) {
    case 0:
      return 0;
    case 1:
      return 7;
    case 2:
      return 11;
    case 3:
      return 15;
    case 4:
      return 19;
    case 5:
      return 23;
    case 6:
      return 28;
    case 7:
      return 29;
    default:
      return 0;
  }
}

// Geometry bit packing in `MappedTerm::packed_geometry`.
constexpr uint64_t kGeomWordBit = uint64_t(1) << 32;
constexpr uint64_t kGeomActiveBit = uint64_t(1) << 33;

// Matches `MappedTerm` in `src/device/schedule/router_cycles/bridge.rs`.
struct MappedTerm {
  F128 scale;
  uint64_t global_start;
  uint64_t table_offset;
  uint64_t row_offset;
  uint64_t point_offset;
  uint64_t endpoint_index;
  uint64_t packed_geometry;
};

// Matches `SparseEntry` in `src/device/schedule/router_cycles/bridge.rs`.
struct SparseEntry {
  uint64_t index;
  uint64_t pad;
  F128 source;
  F128 weight;
};

// Real 52-byte per-cycle compact R0 record (Variant, Memory, Compare, u32 code).
// Shift is reconstructed in R1 via byte-table lift of raw Rs2; Branch comes from the row image.
struct CompactR0Cycle {
  uint32_t words[12];
  uint32_t code;
};

// Planar 256-cycle compact R0 half-tile (contiguous 16-byte aligned planes, exact 13,312 bytes).
struct CompactR0Tile {
  F128 variant[kHalfTileCycles256];
  F128 memory[kHalfTileCycles256];
  F128 compare[kHalfTileCycles256];
  uint32_t codes[kHalfTileCycles256];
};

// Compact R1 pair: 5 bound sources + 5 kept bound factors (Variant, Pos0, Pos1, ShiftKind, KeyKind)
// plus both raw R0 code words for reconstructing AccessKind, Branch, ShouldBranch, and Exit in R2.
struct CompactR1Pair {
  F128 kept[kKeptR1Columns];
  uint32_t code_even;
  uint32_t code_odd;
  uint32_t pad[2];
};

static_assert(sizeof(MappedTerm) == 64, "MappedTerm must be 64 bytes");
static_assert(sizeof(SparseEntry) == 48, "SparseEntry must be 48 bytes");
static_assert(sizeof(CompactR0Cycle) == 52, "CompactR0Cycle must be 52 bytes");
static_assert(sizeof(CompactR0Tile) == kCompactR0TileBytes, "CompactR0Tile must be 13,312 B");
static_assert(sizeof(CompactR1Pair) == kKeptR1Columns * 16 + 16, "CompactR1Pair must be 176 B");

BJG_BRIDGE_HD bool is_zero(F128 x) { return (x.lo | x.hi) == 0; }

BJG_BRIDGE_HD F128 bind_f128(F128 lo, F128 hi, F128 r, uint64_t mul_zero = 0) {
  const F128 delta = f128_add(lo, hi);
  return is_zero(delta) ? lo : f128_add(lo, f128_mul(r, delta, mul_zero));
}

BJG_BRIDGE_HD F128 lift_word_bytes(const F128* byte_tables, uint64_t word) {
  F128 acc = {0, 0};
  for (uint32_t b = 0; b < 8; ++b) {
    acc = f128_add(acc, byte_tables[b * 256 + ((word >> (8 * b)) & 255ull)]);
  }
  return acc;
}

BJG_BRIDGE_HD uint32_t term_low_log(const MappedTerm& t) {
  return uint32_t(t.packed_geometry & 0xffffu);
}

BJG_BRIDGE_HD uint32_t term_point_len(const MappedTerm& t) {
  return uint32_t((t.packed_geometry >> 16) & 0xffffu);
}

BJG_BRIDGE_HD bool term_is_word(const MappedTerm& t) {
  return (t.packed_geometry & kGeomWordBit) != 0;
}

BJG_BRIDGE_HD bool term_is_active(const MappedTerm& t) {
  return (t.packed_geometry & kGeomActiveBit) != 0;
}

// Evaluates `eq(point[0..len], index)` in LSB-first order.
BJG_BRIDGE_HD F128 eq_at(const F128* point, uint32_t len, uint64_t index, uint64_t mul_zero = 0) {
  F128 acc = {1, 0};
  const F128 one = {1, 0};
  for (uint32_t bit = 0; bit < len; ++bit) {
    const F128 r = point[bit];
    const F128 factor = ((index >> bit) & 1ull) ? r : f128_add(r, one);
    acc = (bit == 0) ? factor : f128_mul(acc, factor, mul_zero);
  }
  return acc;
}

// Evaluates a single `MappedTerm` at global record `rank`, contracting its word
// or scalar low table against `eq_bit` (64 entries for `eq(r_bit, b)`).
// Rejects any out-of-bounds `table_offset`/`row_offset`/`point_offset` against
// the live `table_len` and `points_len` extents.
BJG_BRIDGE_HD F128 eval_mapped_term(const MappedTerm& term, const F128* tables, uint64_t table_len,
                                    const F128* points, uint64_t points_len, const F128* eq_bit,
                                    uint64_t rank, uint64_t mul_zero = 0) {
  if (!term_is_active(term) || is_zero(term.scale)) return {0, 0};
  const uint32_t low_log = term_low_log(term);
  const uint32_t point_len = term_point_len(term);
  const uint32_t local_log = low_log + point_len;
  if (local_log >= 64 || rank < term.global_start) return {0, 0};
  if (term.point_offset > points_len || point_len > points_len - term.point_offset) return {0, 0};
  const uint64_t local = rank - term.global_start;
  if ((local >> local_log) != 0) return {0, 0};
  const uint64_t low = local & ((uint64_t(1) << low_log) - 1);
  const uint64_t high = local >> low_log;
  const F128 eq_high = eq_at(points + term.point_offset, point_len, high, mul_zero);
  if (is_zero(eq_high)) return {0, 0};
  const bool is_word = term_is_word(term);
  const uint64_t width = is_word ? 64 : 1;
  if (term.table_offset > table_len || term.row_offset > table_len - term.table_offset) {
    return {0, 0};
  }
  const uint64_t avail = table_len - term.table_offset - term.row_offset;
  if (low >= avail / width) return {0, 0};
  const F128* row = tables + term.table_offset + term.row_offset + low * width;
  F128 bit_sum = {0, 0};
  if (is_word) {
    for (uint32_t b = 0; b < 64; ++b) {
      if (!is_zero(row[b])) bit_sum = f128_add(bit_sum, f128_mul(row[b], eq_bit[b], mul_zero));
    }
  } else {
    // Scalar table weighs bit-zero selector eq(0, b) at r_bit: eq_bit[0].
    bit_sum = f128_mul(row[0], eq_bit[0], mul_zero);
  }
  return f128_mul(f128_mul(term.scale, bit_sum, mul_zero), eq_high, mul_zero);
}

// Projects `gather_count` mapped gathers grouped into `source_count` distinct
// `SourceId`s (`gather_sources[g] < source_count`), accumulating:
// - `unscaled_out[g * cycles + c]`: exact unscaled pushed weight (preserved even when alpha[g] == 0)
// - `combined_out[source_slot * cycles + c]`: per-SourceId XOR-sum of `alpha[g] * w(g, c)`
BJG_BRIDGE_HD void project_mapped_gathers_record(
    uint32_t gather_count, uint32_t source_count, const uint64_t* gather_starts,
    const uint32_t* gather_sources, const MappedTerm* terms, uint64_t term_count,
    const F128* tables, uint64_t table_len, const F128* points, uint64_t points_len,
    const F128* eq_bit, const F128* alphas, uint64_t rank, uint64_t cycle, uint64_t cycles,
    F128* unscaled_out, F128* combined_out) {
  for (uint32_t g = 0; g < gather_count; ++g) {
    F128 w = {0, 0};
    const uint64_t start = gather_starts[g];
    const uint64_t end = gather_starts[g + 1];
    if (start > end || end > term_count) continue;
    for (uint64_t t = start; t < end; ++t) {
      w = f128_add(w, eval_mapped_term(terms[t], tables, table_len, points, points_len, eq_bit,
                                       rank));
    }
    if (!is_zero(w)) {
      const uint64_t unscaled_slot = uint64_t(g) * cycles + cycle;
      unscaled_out[unscaled_slot] = f128_add(unscaled_out[unscaled_slot], w);
      const F128 alpha = alphas[g];
      const uint32_t src = gather_sources[g];
      if (!is_zero(alpha) && src < source_count) {
        const uint64_t combined_slot = uint64_t(src) * cycles + cycle;
        combined_out[combined_slot] = f128_add(combined_out[combined_slot], f128_mul(alpha, w));
      }
    }
  }
}

// Evaluates one sparse quadratic round over sorted `entries[0..count]` and binds
// with `r` into `next_entries[0..*next_count]`. For every entry whose sibling
// `(index ^ 1)` is missing from `entries`, `missing_sources[i]` supplies that
// missing sibling's exact source value so the quadratic leading term and bound
// source bank remain exact.
BJG_BRIDGE_HD void sparse_round_step(const SparseEntry* entries, const F128* missing_sources,
                                     uint64_t count, F128 r, F128 sums_out[3],
                                     SparseEntry* next_entries, uint64_t* next_count) {
  F128 q0 = {0, 0}, q1 = {0, 0}, leading = {0, 0};
  uint64_t out = 0;
  uint64_t i = 0;
  while (i < count) {
    const uint64_t idx = entries[i].index;
    const uint64_t pair = idx >> 1;
    F128 s_lo = {0, 0}, w_lo = {0, 0}, s_hi = {0, 0}, w_hi = {0, 0};
    if ((idx & 1ull) == 0) {
      s_lo = entries[i].source;
      w_lo = entries[i].weight;
      if (i + 1 < count && entries[i + 1].index == idx + 1) {
        s_hi = entries[i + 1].source;
        w_hi = entries[i + 1].weight;
        i += 2;
      } else {
        s_hi = missing_sources[i];
        w_hi = {0, 0};
        i += 1;
      }
    } else {
      s_lo = missing_sources[i];
      w_lo = {0, 0};
      s_hi = entries[i].source;
      w_hi = entries[i].weight;
      i += 1;
    }
    q0 = f128_add(q0, f128_mul(s_lo, w_lo));
    q1 = f128_add(q1, f128_mul(s_hi, w_hi));
    leading = f128_add(leading, f128_mul(f128_add(s_lo, s_hi), f128_add(w_lo, w_hi)));
    if (next_entries != nullptr) {
      next_entries[out++] = {pair, 0, bind_f128(s_lo, s_hi, r), bind_f128(w_lo, w_hi, r)};
    }
  }
  sums_out[0] = q0;
  sums_out[1] = q1;
  sums_out[2] = leading;
  if (next_count != nullptr) *next_count = out;
}

// Materializes a sparse frontier into a dense bank `[0..dense_len)` when switching
// from sparse to dense: every gap index receives its exact `gap_sources[idx]` and
// zero weight.
BJG_BRIDGE_HD void sparse_materialize_dense(const SparseEntry* entries, uint64_t count,
                                            const F128* gap_sources, uint64_t dense_len,
                                            F128* dense_sources, F128* dense_weights) {
  uint64_t cursor = 0;
  for (uint64_t idx = 0; idx < dense_len; ++idx) {
    if (cursor < count && entries[cursor].index == idx) {
      dense_sources[idx] = entries[cursor].source;
      dense_weights[idx] = entries[cursor].weight;
      ++cursor;
    } else {
      dense_sources[idx] = gap_sources[idx];
      dense_weights[idx] = {0, 0};
    }
  }
}

// Packs the 8 role codes + exit bit into one 32-bit word with bit 31 clear.
// Returns false if any code exceeds its role's bound.
BJG_BRIDGE_HD bool pack_weighted_code(const uint8_t codes[kRoles], bool exit_flag,
                                      uint32_t* out) {
  uint32_t word = 0;
  for (uint32_t r = 0; r < kRoles; ++r) {
    if (codes[r] >= role_count(r)) return false;
    word |= uint32_t(codes[r]) << role_offset(r);
  }
  if (exit_flag) word |= uint32_t(1) << kExitBit;
  *out = word;
  return true;
}

// Unpacks one 32-bit code word, rejecting bit 31 set or any out-of-range role code.
BJG_BRIDGE_HD bool unpack_weighted_code(uint32_t word, uint8_t codes[kRoles], bool* exit_flag) {
  if ((word & (uint32_t(1) << kReservedBit)) != 0) return false;
  for (uint32_t r = 0; r < kRoles; ++r) {
    const uint32_t mask = (uint32_t(1) << role_width(r)) - 1;
    const uint32_t code = (word >> role_offset(r)) & mask;
    if (code >= role_count(r)) return false;
    codes[r] = uint8_t(code);
  }
  *exit_flag = ((word >> kExitBit) & 1u) != 0;
  return true;
}

// Looks up one role's scaled factor table value from a packed code word,
// rejecting any code or offset outside `factor_len`.
BJG_BRIDGE_HD F128 decode_role_factor(uint32_t word, uint32_t role, const F128* factor_tables,
                                      uint64_t factor_len,
                                      const uint32_t factor_offsets[kRoles]) {
  const uint32_t mask = (uint32_t(1) << role_width(role)) - 1;
  const uint32_t code = (word >> role_offset(role)) & mask;
  if (code >= role_count(role)) return {0, 0};
  const uint64_t idx = uint64_t(factor_offsets[role]) + uint64_t(code);
  if (idx >= factor_len) return {0, 0};
  return factor_tables[idx];
}

// Stores one cycle into the 52-byte-per-cycle planar compact R0 half-tile.
BJG_BRIDGE_HD void compact_r0_store(CompactR0Tile* tile, uint32_t local, F128 variant, F128 memory,
                                    F128 compare, uint32_t code) {
  tile->variant[local] = variant;
  tile->memory[local] = memory;
  tile->compare[local] = compare;
  tile->codes[local] = code;
}

// Binds an even/odd pair from a 52-byte-per-cycle planar compact R0 half-tile by `r0`:
// - Reads Variant(0), Memory(2), Compare(3), and `code` from `tile`
// - Reconstructs Shift(1) via byte-table lift of raw `rs2` and reads Branch(4) from row image
// - Writes all 14 bound columns to `full_r1` (for the R1 round reply)
// - Stores only the 5 sources + 5 kept factors `[Variant(0), Pos0(1), Pos1(2), ShiftKind(3), KeyKind(4)]`
//   and both raw codes into `compact_r1`.
BJG_BRIDGE_HD void compact_r1_bind_from_r0(
    const CompactR0Tile* tile, uint32_t even_idx, uint64_t rs2_even, F128 branch_even,
    uint64_t rs2_odd, F128 branch_odd, const F128* byte_tables, const F128* factor_tables,
    uint64_t factor_len, const uint32_t factor_offsets[kRoles], F128 exit_scale, F128 r0,
    F128 full_r1[kFullColumns], CompactR1Pair* compact_r1, uint64_t mul_zero = 0) {
  const uint32_t odd_idx = even_idx + 1;
  const F128 src_even[kShapes] = {
      tile->variant[even_idx],
      lift_word_bytes(byte_tables, rs2_even),
      tile->memory[even_idx],
      tile->compare[even_idx],
      branch_even,
  };
  const F128 src_odd[kShapes] = {
      tile->variant[odd_idx],
      lift_word_bytes(byte_tables, rs2_odd),
      tile->memory[odd_idx],
      tile->compare[odd_idx],
      branch_odd,
  };
  const uint32_t code_even = tile->codes[even_idx];
  const uint32_t code_odd = tile->codes[odd_idx];
  for (uint32_t s = 0; s < kShapes; ++s) {
    const F128 bound = bind_f128(src_even[s], src_odd[s], r0, mul_zero);
    full_r1[s] = bound;
    compact_r1->kept[s] = bound;
  }
  for (uint32_t r = 0; r < kRoles; ++r) {
    const F128 lo = decode_role_factor(code_even, r, factor_tables, factor_len, factor_offsets);
    const F128 hi = decode_role_factor(code_odd, r, factor_tables, factor_len, factor_offsets);
    full_r1[kShapes + r] = bind_f128(lo, hi, r0, mul_zero);
  }
  // Canonical kept roles: Variant(0), Pos0(1), Pos1(2), ShiftKind(3), KeyKind(4).
  for (uint32_t r = 0; r < 5; ++r) {
    compact_r1->kept[kShapes + r] = full_r1[kShapes + r];
  }
  const F128 exit_lo = ((code_even >> kExitBit) & 1u) ? exit_scale : F128{0, 0};
  const F128 exit_hi = ((code_odd >> kExitBit) & 1u) ? exit_scale : F128{0, 0};
  full_r1[kFullColumns - 1] = bind_f128(exit_lo, exit_hi, r0, mul_zero);
  compact_r1->code_even = code_even;
  compact_r1->code_odd = code_odd;
}

BJG_BRIDGE_HD void reconstruct_compact_r1(const CompactR1Pair& pair,
                                                 const F128* factor_tables, uint64_t factor_len,
                                                 const uint32_t factor_offsets[kRoles],
                                                 F128 exit_scale, F128 r0,
                                                 F128 out[kFullColumns], uint64_t mul_zero) {
  for (uint32_t s = 0; s < kShapes; ++s) out[s] = pair.kept[s];
  for (uint32_t r = 0; r < 5; ++r) out[kShapes + r] = pair.kept[kShapes + r];
  for (uint32_t r = 5; r < kRoles; ++r) {
    const F128 lo =
        decode_role_factor(pair.code_even, r, factor_tables, factor_len, factor_offsets);
    const F128 hi =
        decode_role_factor(pair.code_odd, r, factor_tables, factor_len, factor_offsets);
    out[kShapes + r] = bind_f128(lo, hi, r0, mul_zero);
  }
  const F128 exit_lo = ((pair.code_even >> kExitBit) & 1u) ? exit_scale : F128{0, 0};
  const F128 exit_hi = ((pair.code_odd >> kExitBit) & 1u) ? exit_scale : F128{0, 0};
  out[kFullColumns - 1] = bind_f128(exit_lo, exit_hi, r0, mul_zero);
}

// Reconstructs all 14 R1 columns from a `CompactR1Pair` (recovering the four
// omitted columns `AccessKind(5), Branch(6), ShouldBranch(7), Exit` using `r0`)
// and binds an even/odd R1 pair by `r1` into `full_r2`.
BJG_BRIDGE_HD void compact_r2_bind(const CompactR1Pair& even_r1, const CompactR1Pair& odd_r1,
                                   const F128* factor_tables, uint64_t factor_len,
                                   const uint32_t factor_offsets[kRoles], F128 exit_scale,
                                   F128 r0, F128 r1, F128 full_r2[kFullColumns],
                                   uint64_t mul_zero = 0) {
  F128 lo[kFullColumns], hi[kFullColumns];
  reconstruct_compact_r1(even_r1, factor_tables, factor_len, factor_offsets, exit_scale, r0, lo,
                         mul_zero);
  reconstruct_compact_r1(odd_r1, factor_tables, factor_len, factor_offsets, exit_scale, r0, hi,
                         mul_zero);
  for (uint32_t c = 0; c < kFullColumns; ++c) {
    full_r2[c] = bind_f128(lo[c], hi[c], r1, mul_zero);
  }
}

#ifdef __CUDACC__
__global__ void bjg_bridge_project_kernel(
    uint32_t gather_count, uint32_t source_count, const uint64_t* gather_starts,
    const uint32_t* gather_sources, const MappedTerm* terms, uint64_t term_count,
    const F128* tables, uint64_t table_len, const F128* points, uint64_t points_len,
    const F128* eq_bit, const F128* alphas, const uint32_t* record_cycles, uint64_t live_records,
    uint64_t cycles, F128* unscaled_out, F128* combined_out, uint64_t mul_zero) {
  for (uint64_t rank = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; rank < live_records;
       rank += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t cycle = record_cycles[rank];
    if (cycle >= cycles) continue;
    for (uint32_t g = 0; g < gather_count; ++g) {
      F128 w = {0, 0};
      const uint64_t start = gather_starts[g];
      const uint64_t end = gather_starts[g + 1];
      if (start > end || end > term_count) continue;
      for (uint64_t t = start; t < end; ++t) {
        w = f128_add(w, eval_mapped_term(terms[t], tables, table_len, points, points_len, eq_bit,
                                         rank, mul_zero));
      }
      if (!is_zero(w)) {
        const uint64_t unscaled_slot = uint64_t(g) * cycles + cycle;
        atomicXor(reinterpret_cast<unsigned long long*>(&unscaled_out[unscaled_slot].lo),
                  static_cast<unsigned long long>(w.lo));
        atomicXor(reinterpret_cast<unsigned long long*>(&unscaled_out[unscaled_slot].hi),
                  static_cast<unsigned long long>(w.hi));
        const F128 alpha = alphas[g];
        const uint32_t src = gather_sources[g];
        if (!is_zero(alpha) && src < source_count) {
          const F128 scaled = f128_mul(alpha, w, mul_zero);
          const uint64_t combined_slot = uint64_t(src) * cycles + cycle;
          atomicXor(reinterpret_cast<unsigned long long*>(&combined_out[combined_slot].lo),
                    static_cast<unsigned long long>(scaled.lo));
          atomicXor(reinterpret_cast<unsigned long long*>(&combined_out[combined_slot].hi),
                    static_cast<unsigned long long>(scaled.hi));
        }
      }
    }
  }
}

__global__ void bjg_bridge_compact_r1_kernel(
    const CompactR0Tile* tiles, const uint64_t* rs2, const F128* branch, const F128* byte_tables,
    const F128* factor_tables, uint64_t factor_len, const uint32_t* factor_offsets,
    const F128* exit_scale_ptr, const F128* r0_ptr, uint64_t pairs, F128* full_r1_out,
    CompactR1Pair* compact_r1_out, uint64_t mul_zero) {
  const F128 exit_scale = *exit_scale_ptr;
  const F128 r0 = *r0_ptr;
  uint32_t offsets[kRoles];
  for (uint32_t r = 0; r < kRoles; ++r) offsets[r] = factor_offsets[r];
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < pairs;
       p += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t tile_idx = p / (kHalfTileCycles256 / 2);
    const uint32_t even_local = uint32_t((p % (kHalfTileCycles256 / 2)) * 2);
    const uint64_t even_cycle = p * 2;
    F128 full_row[kFullColumns];
    CompactR1Pair compact{};
    compact_r1_bind_from_r0(&tiles[tile_idx], even_local, rs2[even_cycle], branch[even_cycle],
                            rs2[even_cycle + 1], branch[even_cycle + 1], byte_tables,
                            factor_tables, factor_len, offsets, exit_scale, r0, full_row,
                            &compact, mul_zero);
    compact_r1_out[p] = compact;
    if (full_r1_out != nullptr) {
      for (uint32_t c = 0; c < kFullColumns; ++c) {
        full_r1_out[c * pairs + p] = full_row[c];
      }
    }
  }
}

__global__ void bjg_bridge_compact_r2_kernel(
    const CompactR1Pair* compact_r1, const F128* factor_tables, uint64_t factor_len,
    const uint32_t* factor_offsets, const F128* exit_scale_ptr, const F128* r0_ptr,
    const F128* r1_ptr, uint64_t r2_pairs, F128* full_r2_out, uint64_t mul_zero) {
  const F128 exit_scale = *exit_scale_ptr;
  const F128 r0 = *r0_ptr;
  const F128 r1 = *r1_ptr;
  uint32_t offsets[kRoles];
  for (uint32_t r = 0; r < kRoles; ++r) offsets[r] = factor_offsets[r];
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < r2_pairs;
       p += uint64_t(gridDim.x) * blockDim.x) {
    F128 full_row[kFullColumns];
    compact_r2_bind(compact_r1[2 * p], compact_r1[2 * p + 1], factor_tables, factor_len, offsets,
                    exit_scale, r0, r1, full_row, mul_zero);
    for (uint32_t c = 0; c < kFullColumns; ++c) {
      full_r2_out[c * r2_pairs + p] = full_row[c];
    }
  }
}
#endif

}  // namespace bjg_bridge

#ifdef __CUDACC__
extern "C" int bjg_router_cycles_bridge_project(
    uint32_t gather_count, uint32_t source_count, const uint64_t* gather_starts,
    const uint32_t* gather_sources, const bjg_bridge::MappedTerm* terms, uint64_t term_count,
    const bjc::F128* tables, uint64_t table_len, const bjc::F128* points, uint64_t points_len,
    const bjc::F128* eq_bit, const bjc::F128* alphas, const uint32_t* record_cycles,
    uint64_t live_records, uint64_t cycles, bjc::F128* unscaled_out, bjc::F128* combined_out,
    void* stream) {
  if (live_records == 0 || gather_count == 0) return cudaSuccess;
  const unsigned threads = 128;
  const unsigned blocks =
      static_cast<unsigned>((live_records + threads - 1) / threads > 4096
                                ? 4096
                                : (live_records + threads - 1) / threads);
  bjg_bridge::bjg_bridge_project_kernel<<<blocks, threads, 0, cudaStream_t(stream)>>>(
      gather_count, source_count, gather_starts, gather_sources, terms, term_count, tables,
      table_len, points, points_len, eq_bit, alphas, record_cycles, live_records, cycles,
      unscaled_out, combined_out, 0ull);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_bridge_compact_r1(
    const bjg_bridge::CompactR0Tile* tiles, const uint64_t* rs2, const bjc::F128* branch,
    const bjc::F128* byte_tables, const bjc::F128* factor_tables, uint64_t factor_len,
    const uint32_t* factor_offsets, const bjc::F128* exit_scale, const bjc::F128* r0,
    uint64_t pairs, bjc::F128* full_r1_out, bjg_bridge::CompactR1Pair* compact_r1_out,
    void* stream) {
  if (pairs == 0) return cudaSuccess;
  const unsigned threads = 128;
  const unsigned blocks = static_cast<unsigned>(
      (pairs + threads - 1) / threads > 4096 ? 4096 : (pairs + threads - 1) / threads);
  bjg_bridge::bjg_bridge_compact_r1_kernel<<<blocks, threads, 0, cudaStream_t(stream)>>>(
      tiles, rs2, branch, byte_tables, factor_tables, factor_len, factor_offsets, exit_scale, r0,
      pairs, full_r1_out, compact_r1_out, 0ull);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_bridge_compact_r2(
    const bjg_bridge::CompactR1Pair* compact_r1, const bjc::F128* factor_tables,
    uint64_t factor_len, const uint32_t* factor_offsets, const bjc::F128* exit_scale,
    const bjc::F128* r0, const bjc::F128* r1, uint64_t r2_pairs, bjc::F128* full_r2_out,
    void* stream) {
  if (r2_pairs == 0) return cudaSuccess;
  const unsigned threads = 128;
  const unsigned blocks = static_cast<unsigned>(
      (r2_pairs + threads - 1) / threads > 4096 ? 4096 : (r2_pairs + threads - 1) / threads);
  bjg_bridge::bjg_bridge_compact_r2_kernel<<<blocks, threads, 0, cudaStream_t(stream)>>>(
      compact_r1, factor_tables, factor_len, factor_offsets, exit_scale, r0, r1, r2_pairs,
      full_r2_out, 0ull);
  return cudaGetLastError();
}
#endif

#undef BJG_BRIDGE_HD
