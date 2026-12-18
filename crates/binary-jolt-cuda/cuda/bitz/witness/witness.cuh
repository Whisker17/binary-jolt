#pragma once

#include <cstdint>
#ifdef __CUDACC__
#define DEVICE_TRACE_FN __device__ __forceinline__
#else
#define DEVICE_TRACE_FN inline
#endif
#define BITZ_M_FN DEVICE_TRACE_FN
#include "device_trace_m_generated.cuh"

namespace bjc_witness {
using U = uint64_t;
#include "device_trace_records_generated.cuh"

struct Cells {
  U origin, first;
  uint32_t log_columns, width;
};

struct Tile {
  Cells advice, upper, indicators[12];
  uint32_t widths[12], chunks, interleaved;
};

struct Args {
  U* records;
  uint8_t* logical;
  uint32_t* pointers;
  U count, opcode;
  const U* rows;
  const U* trace[4];
  U columns[5];
  Tile tile;
};

static_assert(sizeof(Args) == 512);

// The low cell bits select the column. Reads may cross a word or row.
DEVICE_TRACE_FN U read_cells(const U* rows, const Cells& span, U rank, U offset, U bits) {
  U cell = span.first + rank * span.width + offset;
  const U columns = U(1) << span.log_columns;
  U value = 0;
  for (U shift = 0; shift < bits;) {
    const U column = cell & (columns - 1);
    const U bit = span.origin + (cell >> span.log_columns) * 256 + column;
    U take = bits - shift;
    if (take > columns - column) take = columns - column;
    if (take > 64 - bit % 64) take = 64 - bit % 64;
    value |= ((rows[bit / 64] >> (bit % 64)) & (~U(0) >> (64 - take))) << shift;
    cell += take;
    shift += take;
  }
  return value;
}

DEVICE_TRACE_FN U even_bits(U x) {
  x &= 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0f0f0f0f0f0f0f0fULL;
  x = (x | (x >> 4)) & 0x00ff00ff00ff00ffULL;
  x = (x | (x >> 8)) & 0x0000ffff0000ffffULL;
  return (x | (x >> 16)) & 0xffffffffULL;
}

DEVICE_TRACE_FN U advice_word(const Args& args, U rank) {
  const Tile& t = args.tile;
  U word = read_cells(args.rows, t.advice, rank, 0, t.advice.width);
  if (t.interleaved) return even_bits(word) | (even_bits(word >> 1) << (t.advice.width / 2));
  if (t.upper.width)
    word |= read_cells(args.rows, t.upper, rank, 0, t.upper.width) << t.advice.width;
  return word;
}

// Each digit omits its zero indicator. A digit may straddle column spans.
DEVICE_TRACE_FN U cycle_index(const Args& args, U rank) {
  U cycle = 0, shift = 0, span = 0, offset = 0;
  for (unsigned i = 0; i < args.tile.chunks; ++i) {
    const U width = args.tile.widths[i], indicators = (U(1) << width) - 1;
    for (U done = 0; done < indicators;) {
      const Cells& cells = args.tile.indicators[span];
      U take = cells.width - offset;
      if (take > indicators - done) take = indicators - done;
      if (take > 64) take = 64;
      const U bits = read_cells(args.rows, cells, rank, offset, take);
      if (bits) {
#ifdef __CUDACC__
        const U digit = done + __ffsll(bits);
#else
        const U digit = done + __builtin_ffsll(bits);
#endif
        cycle |= digit << shift;
      }
      done += take;
      offset += take;
      if (offset == cells.width) {
        ++span;
        offset = 0;
      }
    }
    shift += width;
  }
  return cycle;
}

DEVICE_TRACE_FN void pack(const Args& args, U rank) {
  U* words = args.records + 5 * rank;
  if (args.rows) {
    const U cycle = cycle_index(args, rank);
    const U* row = args.rows + 4 * cycle;
    const auto bit = [&](U col) { return (row[col / 64] >> (col % 64)) & 1; };
    U pos = 0;
    for (unsigned chunk = 0; chunk < 2; ++chunk)
      for (U digit = 1; digit < 8; ++digit)
        pos ^= (digit * bit(args.columns[chunk] + digit - 1)) << (3 * chunk);
    words[0] = args.trace[0][cycle];
    words[1] = args.trace[1][cycle];
    words[2] = args.trace[2][cycle] ^ args.trace[3][cycle];
    words[3] = advice_word(args, rank);
    words[4] = (cycle << 32) | pos | (bit(args.columns[2]) << 8)
             | (bit(args.columns[3]) << 9) | (bit(args.columns[4]) << 10);
  }
  const U flags = words[4];
  const binary_jolt_m::Record r{words[2], words[3], flags & 255, (flags >> 8) & 1,
                                (flags >> 9) & 1, (flags >> 10) & 1};
  const unsigned opcode = unsigned(args.opcode);
  device_trace_record_pack(opcode, words[0], words[1], words[2], r,
                           args.logical + rank * device_trace_record_stride(opcode));
  args.pointers[rank] = uint32_t(flags >> 32);
}
}
#undef BITZ_M_FN
#undef DEVICE_TRACE_FN
