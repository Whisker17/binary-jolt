#pragma once

#include <cstdint>
#include "prime/prime.cuh"
#include "compact.cuh"

#ifdef __CUDACC__
#define BJC_PARTIAL_HD __host__ __device__ __forceinline__
#else
#define BJC_PARTIAL_HD inline
#endif

// p[3] holds the word-major bigint payload when it differs from the M payload p[0].
struct BitzBitViewArgs {
  uint64_t p[4];
  uint64_t rectangles, bit_offset, compact;
};
static_assert(sizeof(BitzBitViewArgs) == 56, "resident bit view ABI");

struct BitzTensorSubsetArgs {
  bjc::PrimeConstants constants;
  const bjc::PrimeWord* factors;
  bjc::PrimeWord* tables;
  uint64_t rows;
  uint32_t row_log, width, blocks, reserved;
};
static_assert(sizeof(BitzTensorSubsetArgs) == 96, "tensor subset ABI");

struct BitzResidentColumnArgs {
  BitzBitViewArgs view;
  const bjc::PrimeWord* tables;
  uint64_t* output;
  uint64_t output_word, rows, columns;
  uint32_t width, blocks;
};
static_assert(sizeof(BitzResidentColumnArgs) == 104, "resident column ABI");

struct BitzZeroRowsArgs {
  uint64_t* output;
  uint64_t offset, words;
  uint32_t blocks, reserved;
};
static_assert(sizeof(BitzZeroRowsArgs) == 32, "zero rows ABI");

namespace bjc {

// One rectangle with the class fields a read needs: view offset, `log_size | log_width << 8 |
// wide << 16`, first bit, live bits, live rows, live row base, row stride (bytes, or words for a
// wide class) and trailer address. A read then follows one descriptor to its data instead of a
// rectangle, then its class, then the class's fields.
constexpr unsigned BITZ_RUN_WORDS = 8;
BJC_PARTIAL_HD void bitz_run(const BitzBitViewArgs& view, uint64_t i, uint64_t d[BITZ_RUN_WORDS]) {
  const auto* r = reinterpret_cast<const uint64_t*>(view.p[2]) + 5 * i;
  const auto* c = reinterpret_cast<const uint64_t*>(view.p[1]) + bjc_compact::CLASS_WORDS * r[0];
  const bool wide = bjc_bigint::wide(c);
  d[0] = r[4];
  d[1] = r[3] | r[2] << 8 | uint64_t(wide) << 16;
  d[2] = r[1];
  d[3] = c[4];
  d[4] = c[2];
  d[5] = (wide && view.p[3] ? view.p[3] : view.p[0]) + c[0];
  d[6] = wide ? bjc_bigint::column_stride(c) : c[5];
  d[7] = view.p[1] + c[6];
}

// Bits `at .. at + run` of rectangle `d` (from `bitz_run`), with `run` cut at the end of the row.
BJC_PARTIAL_HD uint64_t bitz_run_bits(const uint64_t* d, uint64_t at, uint64_t& run) {
  const unsigned log_width = unsigned(d[1] >> 8 & 0xff);
  const uint64_t local = at - d[0];
  const uint64_t column = local & ((uint64_t(1) << log_width) - 1);
  const uint64_t row_end = (uint64_t(1) << log_width) - column;
  if (run > row_end) run = row_end;
  const uint64_t bit = d[2] + column;
  if (bit >= d[3]) return 0;
  const unsigned live = unsigned(d[3] - bit < run ? d[3] - bit : run);
  const uint64_t row = local >> log_width;
  const bool stored = row < d[4];
  if (d[1] >> 16 & 1) {
    const auto* words = reinterpret_cast<const uint64_t*>(stored ? d[5] : d[7]);
    return bjc_bigint::slice_words(words + (stored ? row : 0), stored ? d[6] : 1, bit, live);
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(stored ? d[5] + row * d[6] : d[7]);
  return bjc_compact::slice_bytes(bytes, bit, live);
}

// Where a read finds rectangle descriptors: `runs` holds every rectangle flattened by
// `bitz_run`, or is null to flatten from the view's tables. `hint` is the last rectangle hit.
struct BitzBitReader {
  const uint64_t* runs;
  uint64_t hint;
};

// Bits `position .. position + count` of the view, bit `k` of the result at
// `k`, with `count` at most 64. Each run of the bits inside one record row is
// one slice read, and bits that no rectangle covers are zero. The reader's
// hint is tried before the scan; rectangles are disjoint (`CompactLayout` and
// `IntegerLayout::check_rectangles`), so any containing rectangle is the one
// the scan would find.
BJC_PARTIAL_HD uint64_t bitz_bits(const BitzBitViewArgs& view, uint64_t position,
                                  unsigned count, BitzBitReader& reader) {
  const uint64_t mask = count == 64 ? ~uint64_t(0) : (uint64_t(1) << count) - 1;
  if (!view.compact) {
    const uint64_t index = view.bit_offset + position;
    const unsigned shift = unsigned(index % 64);
    const auto* words = reinterpret_cast<const uint64_t*>(view.p[0]) + index / 64;
    uint64_t value = words[0] >> shift;
    if (shift + count > 64) value |= words[1] << (64 - shift);
    return value & mask;
  }
  const auto* rectangles = reinterpret_cast<const uint64_t*>(view.p[2]);
  const auto bounds = [&](uint64_t i, uint64_t& offset, unsigned& log_size) {
    if (reader.runs) {
      offset = reader.runs[BITZ_RUN_WORDS * i];
      log_size = unsigned(reader.runs[BITZ_RUN_WORDS * i + 1] & 0xff);
    } else {
      offset = rectangles[5 * i + 4];
      log_size = unsigned(rectangles[5 * i + 3]);
    }
  };
  uint64_t result = 0;
  for (unsigned done = 0; done < count;) {
    const uint64_t at = position + done;
    uint64_t run = count - done, next = ~uint64_t(0), value = 0, offset = 0;
    unsigned log_size = 0;
    bool found = false;
    if (reader.hint < view.rectangles) {
      bounds(reader.hint, offset, log_size);
      found = at >= offset && !((at - offset) >> log_size);
    }
    for (uint64_t i = 0; !found && i < view.rectangles; ++i) {
      bounds(i, offset, log_size);
      if (at < offset) {
        if (offset < next) next = offset;
      } else if (!((at - offset) >> log_size)) {
        found = true;
        reader.hint = i;
      }
    }
    if (found && reader.runs) {
      value = bitz_run_bits(reader.runs + BITZ_RUN_WORDS * reader.hint, at, run);
    } else if (found) {
      uint64_t flat[BITZ_RUN_WORDS];
      bitz_run(view, reader.hint, flat);
      value = bitz_run_bits(flat, at, run);
    } else if (next - at < run) {
      run = next - at;
    }
    result |= value << done;
    done += unsigned(run);
  }
  return result;
}

BJC_PARTIAL_HD void bitz_partial_subset_step(PrimeWord* table, PrimeWord lift,
                                            unsigned mask, unsigned subset) {
  table[mask | subset] = prime_add_raw(table[subset], lift);
}

BJC_PARTIAL_HD PrimeWord bitz_tensor_lift(const BitzTensorSubsetArgs& a, uint64_t row) {
  PrimeWord value = a.constants.r;
  for (unsigned bit = 0; bit < a.row_log; ++bit)
    value = prime_mul(value, a.factors[2 * bit + ((row >> bit) & 1)], a.constants);
  return prime_decode(value, a.constants);
}

BJC_PARTIAL_HD void bitz_tensor_subsets(const BitzTensorSubsetArgs& a, uint64_t group) {
  PrimeWord* table = a.tables + (group << a.width);
  table[0] = {0, 0};
  for (unsigned bit = 0; bit < a.width; ++bit) {
    const unsigned mask = 1u << bit;
    const PrimeWord lift = bitz_tensor_lift(a, group * a.width + bit);
    for (unsigned subset = 0; subset < mask; ++subset)
      bitz_partial_subset_step(table, lift, mask, subset);
  }
}

BJC_PARTIAL_HD unsigned bitz_log2_exact(uint64_t power) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll(static_cast<long long>(power)) - 1);
#else
  return unsigned(__builtin_ctzll(power));
#endif
}

BJC_PARTIAL_HD PrimeWord bitz_resident_partial_column(const BitzResidentColumnArgs& a,
                                                      uint64_t column,
                                                      const uint64_t* runs = nullptr) {
  PrimeWord sum{0, 0};
  BitzBitReader reader{runs, ~uint64_t(0)};
  const uint64_t groups = a.rows >> bitz_log2_exact(a.width);
  for (uint64_t group = 0; group < groups; ++group) {
    const uint64_t start = column * a.rows + group * a.width;
    const unsigned subset = unsigned(bitz_bits(a.view, start, a.width, reader));
    sum = prime_add_raw(sum, a.tables[(group << a.width) + subset]);
  }
  return sum;
}

BJC_PARTIAL_HD void bitz_store_partial(const BitzResidentColumnArgs& a, uint64_t column,
                                       const uint64_t* runs = nullptr) {
  const PrimeWord value = bitz_resident_partial_column(a, column, runs);
  a.output[a.output_word + 2 * column] = value.lo;
  a.output[a.output_word + 2 * column + 1] = value.hi;
}

}  // namespace bjc

#undef BJC_PARTIAL_HD
