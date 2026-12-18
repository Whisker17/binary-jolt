#pragma once

#include <stdint.h>

namespace bjg::router_selector {

constexpr unsigned kSheetColumns = 256;
constexpr unsigned kRowDigit = 0, kChunk = 1, kFlag = 2;

// Bit `k - 1` of the result is stored indicator `k`, as in `expand.cu`.
__device__ __forceinline__ uint64_t stored(const uint64_t* row, uint32_t chunk) {
  const unsigned start = (chunk & 0xffffu) % kSheetColumns;
  const unsigned indicators = (1u << (chunk >> 16)) - 1;
  const unsigned offset = start % 64;
  const unsigned word = start / 64;
  uint64_t value = row[word] >> offset;
  if (offset + indicators > 64 && word + 1 < 4) value |= row[word + 1] << (64 - offset);
  return value & ((uint64_t(1) << indicators) - 1);
}

__device__ __forceinline__ uint64_t digit_mask(unsigned i) {
  switch (i) {
    case 0: return 0x5555555555555555ull;
    case 1: return 0x6666666666666666ull;
    case 2: return 0x7878787878787878ull;
    case 3: return 0x7f807f807f807f80ull;
    case 4: return 0x7fff80007fff8000ull;
    case 5: return 0x7fffffff80000000ull;
    default: return 0;
  }
}

// The committed row of sheet `y / 256` at `cycle`.
__device__ __forceinline__ const uint64_t* sheet_row(const uint64_t* rows, uint64_t cycles,
                                                     uint32_t y, uint64_t cycle) {
  return rows + ((y / kSheetColumns) * cycles + cycle) * 4;
}

// The encoded digit of a column rule at `cycle`: zero for absence, `d + 1`
// for digit `d`.
__device__ __forceinline__ unsigned column_digit(const uint64_t* rows, uint64_t cycles,
                                                 uint32_t rule, uint64_t cycle, uint64_t row_digits) {
  const unsigned kind = rule >> 24;
  const uint32_t payload = rule & 0xffffffu;
  if (kind == kRowDigit) return unsigned(row_digits >> (8 * payload)) & 0xffu;
  if (kind == kFlag) {
    const unsigned column = payload % kSheetColumns;
    return unsigned(sheet_row(rows, cycles, payload, cycle)[column / 64] >> (column % 64)) & 1u;
  }
  if (kind != kChunk) return 0;
  const uint64_t value = stored(sheet_row(rows, cycles, payload & 0xffffu, cycle), payload);
  const unsigned bits = payload >> 16;
  unsigned digit = 0;
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    if (i < bits) digit |= unsigned(__popcll(value & digit_mask(i)) & 1) << i;
  }
  return digit + 1;
}

}  // namespace bjg::router_selector
