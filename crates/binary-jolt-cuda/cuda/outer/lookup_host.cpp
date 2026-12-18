// Host entry points over `lookup.cuh` for the conformance tests in
// `src/device/schedule/outer/lookup_tests.rs`: each builds a round's shared tables
// as `row_tables` and `decode_weights` in `first.cuh` do, one entry at a time,
// then sums each cycle's moments as the kernels do.

#include "f128.cuh"
#include "outer/lookup.cuh"

namespace {

// Fields of the largest row round's tables: round 3's pair tables.
constexpr uint32_t ROW_TABLE_FIELDS = RowPairs<3>::FIELDS;
static_assert(ROW_LOOKUP_FIELDS <= ROW_TABLE_FIELDS && RowPairs<1>::FIELDS <= ROW_TABLE_FIELDS &&
                  RowPairs<2>::FIELDS <= ROW_TABLE_FIELDS && RowChunks<5>::FIELDS <= ROW_TABLE_FIELDS &&
                  RowChunks<4>::FIELDS <= ROW_TABLE_FIELDS,
              "every round's tables fit");

// The tables of row round `ROUND` (`row_tables`), with entry `corrupt` (if any)
// flipped in its low bit so a test can confirm it notices a wrong entry.
template <uint32_t ROUND>
void row_round(const bjc::F128* low, const bjc::F128* high, bjc::F128 theta, bool pairs, bool resident,
               const uint64_t* words, const uint8_t* flags, uint32_t count, uint32_t corrupt,
               bjc::F128* out) {
  const bjc::F128 high_theta = bjc::f128_mul(high[0], theta);
  bjc::F128 tables[ROW_TABLE_FIELDS];
  uint32_t fields = 0;
  if constexpr (ROUND == 0) {
    fields = ROW_LOOKUP_FIELDS;
    for (uint32_t e = 0; e < ROW_LOOKUP_FIELDS; ++e) tables[e] = high_byte_entry(high, e);
  } else if (pairs) {
    if constexpr (ROUND <= 3) {
      using P = RowPairs<ROUND>;
      bjc::F128 scratch[P::SCRATCH];
      for (uint32_t k = 0; k < P::SCRATCH; ++k) scratch[k] = pair_scratch_entry<ROUND>(low, high, k);
      fields = P::FIELDS;
      for (uint32_t e = 0; e < P::FIELDS; ++e)
        tables[e] = pair_entry<ROUND>(low, scratch, high_theta, e, resident);
    }
  } else {
    using C = RowChunks<ROUND>;
    bjc::F128 scaled[32];
    if constexpr (ROUND < 5) {
      for (uint32_t row = 0; row < 32; ++row)
        scaled[row] = bjc::f128_mul(low[row % C::WIDTH], high[row / C::WIDTH]);
    }
    fields = C::FIELDS;
    for (uint32_t e = 0; e < fields; ++e) tables[e] = chunk_entry<ROUND>(low, scaled, e);
  }
  if (corrupt < fields) tables[corrupt].lo ^= 1;
  for (uint32_t k = 0; k < count; ++k) {
    const uint64_t a = words[3 * k], b = words[3 * k + 1], c = words[3 * k + 2];
    const bool right_key = flags[k] & 1, less_than = flags[k] & 2;
    bjc::F128 cycle[3];
    if constexpr (ROUND == 0) {
      if (resident) {
        cycle[0] = cycle[2] = bjc::F128{};
        cycle[1] = checked_row_leading(tables, high_theta, a, b, right_key);
      } else {
        row_cycle_first(tables, high_theta, a, b, c, right_key, less_than, cycle);
      }
    } else if (pairs) {
      if constexpr (ROUND <= 3)
        row_cycle_pairs<ROUND>(tables, high_theta, a, b, c, right_key, less_than, cycle, resident);
    } else {
      row_cycle<ROUND, false>(tables, tables + RowChunks<ROUND>::SCALED, theta, high_theta, a, b, c,
                              right_key, less_than, cycle, high[0]);
    }
    for (int m = 0; m < 3; ++m) out[3 * k + m] = cycle[m];
  }
}

}  // namespace

// Row round `round` of `count` regular cycles: `low[x]` over the round's `2^round`
// bound rows, `high[y]` over the `32 / 2^round` values above, `theta = θ⁴ low[0]`,
// the words `[A, B, C]` and the flags (bit 0 `right_key`, bit 1 `less_than`) of
// each cycle. `resident` applies the shortcuts for checked words. `pairs` selects
// the pair tables of rounds 1 to 3 over the chunk
// tables. Writes the three moments of each cycle to `out`. Returns false for a
// round past 5 or pair tables outside rounds 1 to 3.
extern "C" bool binary_jolt_outer_row_lookup(uint32_t round, bool pairs, bool resident,
                                             const bjc::F128* low,
                                             const bjc::F128* high, const bjc::F128* theta,
                                             const uint64_t* words, const uint8_t* flags,
                                             uint32_t count, uint32_t corrupt, bjc::F128* out) {
  if (round > 5 || (pairs && (round < 1 || round > 3))) return false;
  switch (round) {
    case 0: row_round<0>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
    case 1: row_round<1>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
    case 2: row_round<2>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
    case 3: row_round<3>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
    case 4: row_round<4>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
    default: row_round<5>(low, high, *theta, pairs, resident, words, flags, count, corrupt, out); break;
  }
  return true;
}

// `sum_x bit(word, x) low[x]` over 64 rows for each of `count` words, from the
// decode byte tables of `low`.
extern "C" void binary_jolt_outer_decode_lookup(const bjc::F128* low, const uint64_t* words,
                                                uint32_t count, bjc::F128* out) {
  bjc::F128 tables[DECODE_LOOKUP_FIELDS];
  for (uint32_t e = 0; e < DECODE_LOOKUP_FIELDS; ++e) tables[e] = byte_entry(low, e);
  for (uint32_t k = 0; k < count; ++k) out[k] = lift64(tables, words[k]);
}

extern "C" void binary_jolt_outer_resident_lookup(const bjc::F128* low, const bjc::F128* theta,
                                                  const uint64_t* words, uint8_t* flags,
                                                  uint32_t count, bjc::F128* out) {
  bjc::F128 tables[DECODE_LOOKUP_FIELDS];
  for (uint32_t e = 0; e < DECODE_LOOKUP_FIELDS; ++e) tables[e] = byte_entry(low, e);
  for (uint32_t k = 0; k < count; ++k) {
    const uint64_t a = words[3 * k], b = words[3 * k + 1];
    const uint8_t flag = resident_flags(a, b, flags[k] & 1, flags[k] & 2);
    flags[k] = flag;
    bjc::F128 triple[3] = {};
    if (flag != LANE_ZERO) lift_resident(tables, *theta, a, b, flag, triple);
    for (int i = 0; i < 3; ++i) out[k * 3 + i] = triple[i];
  }
}
