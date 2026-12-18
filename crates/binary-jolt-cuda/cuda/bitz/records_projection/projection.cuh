#pragma once

#include "round/recipe_fields.cuh"
#include "placed.cuh"

#ifdef __CUDACC__
#define BJC_PROJECTION_INLINE __host__ __device__ __forceinline__
#else
#define BJC_PROJECTION_INLINE inline
#endif

namespace bjc_projection {
using U = uint64_t;
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;
constexpr U Threads = 256;
constexpr unsigned MaxBlocks = 4096;

enum Slot : U { Slab, Digits, Rs1, Rs2, RdPre, Inc, Packed, Descriptors, Factors, Scratch, Reply };
enum Read : U { SourceRs1, SourceRs2, SourceRd, SourceAdvice, SourceFlag, SourceLogical, SourcePacked, SourceRaw };
enum Digit : U { Position, KeysDiffer, ZeroDivisor, Overflow };

enum class Source : U { Separate, Placed };

struct Args {
  U p[11];
  U offsets[4];
  U shifts[4];
  U masks[4];
  U advice, count, jobs, tiles;
  Source source;
  bjc_records::PlacedM placed;

  BJC_PROJECTION_INLINE const U* words(Slot slot, U byte_offset = 0) const {
    return reinterpret_cast<const U*>(p[slot] + byte_offset);
  }
  BJC_PROJECTION_INLINE const F128* factors() const {
    return reinterpret_cast<const F128*>(p[Factors]);
  }
  BJC_PROJECTION_INLINE F128* scratch() const { return reinterpret_cast<F128*>(p[Scratch]); }
  BJC_PROJECTION_INLINE F128* replies() const { return reinterpret_cast<F128*>(p[Reply]); }
};

struct Span {
  U pointers, logical, stride, first;
};

struct SplitTerm {
  Span span;
  Read read;
  U shift, mask;
  U start, count, low, width, factor_offset, factor_low, table_offset;
  U high_offset, high_shift;
  F128 coefficient;
};

static_assert(sizeof(Args) == 336);
static_assert(sizeof(SplitTerm) == 18 * sizeof(U));

BJC_PROJECTION_INLINE const uint8_t* slab(const Args& a) {
  return reinterpret_cast<const uint8_t*>(a.p[Slab]);
}

BJC_PROJECTION_INLINE U cycle(const Args& a, Span span, U row) {
  return reinterpret_cast<const uint32_t*>(slab(a) + span.pointers)[row];
}

BJC_PROJECTION_INLINE U digit(const Args& a, Digit field, U i) {
  return (a.words(Digits)[i] >> a.shifts[field]) & a.masks[field];
}

BJC_PROJECTION_INLINE U record_word(const Args& a, Read read, U row, U i) {
  switch (read) {
    case SourceRs1: return a.words(Rs1)[a.offsets[0] + i];
    case SourceRs2: return a.words(Rs2)[a.offsets[1] + i];
    case SourceRd: return a.words(RdPre)[a.offsets[2] + i] ^ a.words(Inc)[a.offsets[3] + i];
    case SourceAdvice: return a.words(Slab, a.advice)[row];
    default: return 0;
  }
}

BJC_PROJECTION_INLINE U logical(const Args& a, const SplitTerm& t, U row) {
  const auto* bytes = slab(a) + t.span.logical + t.span.stride * row;
  const U first = t.shift / 8;
  const U shift = t.shift % 8;
  U value = U(bytes[first]) >> shift;
  for (U bit = 8 - shift; bit < 64 && (t.mask >> bit); bit += 8)
    value |= U(bytes[first + (bit + shift) / 8]) << bit;
  return value & t.mask;
}

BJC_PROJECTION_INLINE U selected(const Args& a, const SplitTerm& t, U row) {
  if (a.source == Source::Placed && ((!a.placed.slab && t.read <= SourceLogical) ||
      (!a.p[Packed] && t.read == SourcePacked))) {
    a.placed.reject();
    return 0;
  }
  if (a.source == Source::Placed && t.read <= SourceFlag) {
    const auto& m = a.placed;
    U i = 0;
    if (t.read != SourceAdvice && !m.cycle(t.span.pointers, row, i)) return 0;
    if (t.read == SourceFlag)
      return m.flag(m.native(i), t.shift == KeysDiffer ? 4 : t.shift);
    return m.word(t.read, t.span.first + row, i);
  }
  switch (t.read) {
    case SourceRaw:
      if (a.source == Source::Placed) {
        a.placed.reject();
        return 0;
      }
      return (a.words(Packed)[5 * (t.span.first + row) + t.shift / 64] >> (t.shift % 64)) & t.mask;
    case SourceLogical: return logical(a, t, row);
    case SourcePacked: return a.words(Packed)[t.span.first + row] & t.mask;
    case SourceFlag: return digit(a, Digit(t.shift), cycle(a, t.span, row));
    case SourceAdvice: return record_word(a, t.read, t.span.first + row, 0);
    default: return record_word(a, t.read, t.span.first + row, cycle(a, t.span, row));
  }
}

BJC_PROJECTION_INLINE F128 split_partial(const Args& a, U task, U lane, U step) {
  const auto& t = reinterpret_cast<const SplitTerm*>(a.p[Descriptors])[task / a.tiles];
  const U tile = task % a.tiles;
  const auto* weights = a.factors();
  const auto* eq = weights + t.factor_offset;
  bjc::F128Accumulator sum;
  for (U local = tile * step + lane; local < t.count; local += a.tiles * step) {
    U bits = selected(a, t, t.start + local);
    if (bits == 0) continue;
    const auto* table = weights + t.table_offset + (local % t.low) * t.width;
    F128 dot{};
    for (U bit = 0; bits != 0; ++bit, bits >>= 1)
      if (bits & 1) dot = f128_add(dot, table[bit]);
    const U column = (t.high_offset + local) >> t.high_shift;
    const auto eq_column = f128_mul(eq[column % t.factor_low], eq[t.factor_low + column / t.factor_low]);
    sum.add(dot, eq_column);
  }
  return f128_mul(sum.reduce(), t.coefficient);
}

BJC_PROJECTION_INLINE F128 split_reply(const Args& a, U job, U lane, U step) {
  if (!a.count) return {};
  const auto* ends = a.words(Descriptors) + a.count * (sizeof(SplitTerm) / sizeof(U));
  const U first = (job == 0 ? 0 : ends[job - 1]) * a.tiles;
  const U end = ends[job] * a.tiles;
  F128 sum{};
  for (U task = first + lane; task < end; task += step)
    sum = f128_add(sum, a.scratch()[task]);
  return sum;
}

}

#undef BJC_PROJECTION_INLINE
