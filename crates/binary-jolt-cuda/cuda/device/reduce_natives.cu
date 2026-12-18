// The standalone `reduce.cycles` native producer: the batched round polynomial
// of `bytecode_read_cycle`, `ram_ra_product`, `bits_reduction` and
// `chunk_mirror`, and the 256 committed columns at the batch point `r_6`.
// `src/device/schedule/reduce_natives.rs` builds the arguments and the constant
// table, and `reduce_natives/model.rs` runs the same arithmetic on the host.
//
// Each pair reads every factor as the linear form `v0 + X (v0 + v1)` and
// multiplies the forms straight into coefficients:
//   bits:     E3 A3 + E5 A5
//   bytecode: Wb prod_{bytecode c} C_c
//   RAM:      Wr prod_{RAM c} C_c
//   mirror:   E3 sum_c mu_c C_c F_c
// with the batching coefficients folded into A3, A5, Wb, Wr and mu at round 0.
// A decoded round reads the committed rows and weights the bound low variables
// by their equality factors; a fold round binds the previous challenge as it
// reads one bank and writes the other.

#include "ram/wire.cuh"

#ifndef BJC_NATIVES_NIBBLE_DECODE_VARIANT
// 0: 5 KiB SMEM bit-sliced warp-uniform broadcast + factored eq_w[b].
// 1: slot-0 compact per-nibble L1 LUT (__ldg) + factored eq_w[b].
#define BJC_NATIVES_NIBBLE_DECODE_VARIANT 0
#endif

#ifndef BJC_NATIVES_HIGH_N_MIN_BLOCKS
// 2: 33.3% occupancy (512 threads/SM) for 7 <= N <= 10; 1: 16.7% fallback.
#define BJC_NATIVES_HIGH_N_MIN_BLOCKS 2
#endif

namespace bjg {
namespace natives {

constexpr unsigned kMembers = 4;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kMirrorChunks = 26;
constexpr int kMaxDegree = 13;
constexpr int kCoefficients = kMaxDegree + 1;
// The bits and mirror members reach coefficients `0..kLow` only.
constexpr int kLow = 4;
constexpr unsigned kChunkTable = 64;
constexpr unsigned kNibbles = 64;
constexpr unsigned kNibbleTable = kNibbles * 16;
constexpr unsigned kLeading = 2;
constexpr unsigned kDecodedRounds = 5;
constexpr unsigned kAnalyticRounds = 12;
constexpr unsigned kColumnsPerSheet = 256;
constexpr unsigned kProjectionTileBits = kDecodedRounds + 5;
constexpr unsigned kProjectionTile = 1u << kProjectionTileBits;
constexpr unsigned kMaxSmemNibbleWords = 20;
constexpr unsigned kProjectedDegree = 9;

// Scratch offsets in fields, as in `reduce_natives.rs`.
constexpr uint64_t kCounter = kMaxBlocks * kCoefficients;
constexpr uint64_t kScaled = kCounter + 1;
constexpr uint64_t kScaledMu = 0;
constexpr uint64_t kScaledFolds = kMirrorChunks;
constexpr uint64_t kScaledRam = kScaledFolds + 5;
constexpr uint64_t kScaledNibbles = kScaledRam + 2;
constexpr uint64_t kScaledFields = kScaledNibbles + 2 * kNibbleTable;
constexpr uint64_t kDecode = kScaled + kScaledFields;
constexpr unsigned kMaxChunkDecodeFields = 2 * (kColumnsPerSheet + kMirrorChunks);
constexpr unsigned kMaxDecodeSlots = 1u << (kDecodedRounds - 1);
constexpr uint64_t kChunkDecode = kDecode;
constexpr uint64_t kNibbleDecode = kChunkDecode + uint64_t(kMaxDecodeSlots) * kMaxChunkDecodeFields;
constexpr uint64_t kNibbleLegFields = uint64_t(kMaxDecodeSlots) * kNibbleTable;
constexpr unsigned kDecodeFields = 2 * kNibbleTable + kMaxChunkDecodeFields;
constexpr uint64_t kSource = kNibbleDecode + 2 * kNibbleLegFields;
constexpr uint64_t kMirrorEndpoints = kSource + 14;
constexpr uint64_t kColumns = kMirrorEndpoints + kMirrorChunks + 1;
constexpr uint64_t kPoint = kColumns + kColumnsPerSheet;
static_assert(kSource == kDecode + uint64_t(kMaxDecodeSlots) * kDecodeFields,
              "compact decode regions match decode scratch");

static_assert(kBlockThreads == kColumnsPerSheet, "one column per thread in the column reduction");

// `Offsets` in `reduce_natives.rs`.
struct Offsets {
  uint32_t eq[3];
  uint32_t mu, folds, ram;
  uint32_t nibbles[2];
  uint32_t chunks;
};

// `NativesArgs` in `reduce_natives.rs`; the field order and types must match it.
struct Args {
  const uint64_t* rows;
  const F128* consts;
  F128* scratch;
  const F128* src;
  F128* dst;
  F128* out;
  const F128* betas[kMembers];
  const F128* draws[kMaxRounds];
  uint64_t pairs, src_stride, dst_stride;
  uint32_t log_t, round, degree, blocks, decoded, write, first, len;
  uint32_t bytecode, ram, chunks, certified, lo_bits;
  Offsets offsets;
  uint16_t starts[kMirrorChunks];
  uint8_t widths[kMirrorChunks];
  uint8_t pad[2];
};
static_assert(sizeof(Offsets) == 36, "Offsets layout");
static_assert(sizeof(Args) == 528, "NativesArgs layout");

__device__ __forceinline__ F128 zero() { return F128{0, 0}; }

__device__ __forceinline__ bool nonzero(F128 v) { return (v.lo | v.hi) != 0; }

__device__ __forceinline__ F128 one_plus(F128 x) { return F128{x.lo ^ 1, x.hi}; }

__device__ __forceinline__ F128 eq_factor(F128 coordinate, uint64_t bit) {
  return bit ? coordinate : one_plus(coordinate);
}

__device__ __forceinline__ bool certified(const Args& a, unsigned c) {
  return (a.certified & (1u << c)) != 0;
}

__device__ __forceinline__ unsigned mirror_index(const Args& a, unsigned c) {
  return __popc(a.certified & ((1u << c) - 1));
}

__device__ __forceinline__ unsigned chunk_tables(const Args& a) {
  return a.chunks + __popc(a.certified);
}

#include "reduce/reduce_natives_equality.cuh"

struct Source {
  uint32_t words, nibble_words[2];
  uint8_t word[16];
  uint16_t nibble_mask[2][16];
  uint16_t chunk[kMirrorChunks + 1];
  // Offsets in groups of four fields, the smallest possible pair table.
  uint16_t pairs4[kMirrorChunks + 1];
  uint16_t adjacent[kProjectedDegree - 1];
};
static_assert(sizeof(Source) <= (kMirrorEndpoints - kSource) * sizeof(F128), "source metadata");

__device__ __forceinline__ const Source& source(const Args& a) {
  return *reinterpret_cast<const Source*>(a.scratch + kSource);
}

__device__ void setup_source(const Args& a) {
  auto& s = *reinterpret_cast<Source*>(a.scratch + kSource);
  unsigned live = 0;
  for (unsigned leg = 0; leg < 2; ++leg) {
    unsigned words = 0;
    const F128* table = a.consts + a.offsets.nibbles[leg];
    for (unsigned word = 0; word < 16; ++word) {
      unsigned mask = 0;
      for (unsigned nibble = 0; nibble < 4; ++nibble) {
        const F128* weights = table + (4 * word + nibble) * 16;
        for (unsigned bit = 0; bit < 4; ++bit)
          if (nonzero(weights[1u << bit])) mask |= 1u << (4 * nibble + bit);
      }
      s.nibble_mask[leg][word] = mask;
      if (mask != 0) words |= 1u << word;
    }
    s.nibble_words[leg] = words;
    live |= words;
  }
  unsigned chunk_entries = 0, pairs = 0;
  for (unsigned c = 0; c < a.chunks; ++c) {
    const unsigned digits = 1u << a.widths[c];
    const unsigned start = a.starts[c], end = start + digits - 2;
    live |= ((2u << (end / 16)) - 1) ^ ((1u << (start / 16)) - 1);
    s.chunk[c] = chunk_entries;
    s.pairs4[c] = pairs / 4;
    if (certified(a, c)) pairs += digits * digits;
    chunk_entries += certified(a, c) ? 2 * digits : digits;
  }
  s.chunk[a.chunks] = chunk_entries;
  s.pairs4[a.chunks] = pairs / 4;
  unsigned count = 0;
  for (unsigned word = 0; word < 16; ++word)
    s.word[word] = (live & (1u << word)) ? count++ : 0xff;
  s.words = count;
}

// Bank B holds the projection until the first folded round overwrites it.
__device__ __forceinline__ bool uses_tiled_projection(const Args& a) {
  return a.decoded >= 4 && a.log_t >= kProjectionTileBits;
}

__device__ __forceinline__ uint16_t* projection(const Args& a, uint64_t t) {
  return reinterpret_cast<uint16_t*>(const_cast<F128*>(a.src)) + t * source(a).words;
}

__device__ __forceinline__ void project(const Args& a, uint64_t t) {
  const uint64_t* row = a.rows + 4 * t;
  uint16_t* dst = projection(a, t);
#pragma unroll
  for (unsigned group = 0; group < 4; ++group) {
    const uint64_t word = row[group];
#pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
      const unsigned slot = source(a).word[4 * group + b];
      if (slot != 0xff) dst[slot] = uint16_t(word >> (16 * b));
    }
  }
}

__device__ __forceinline__ uint16_t* tiled_projection(const Args& a, uint64_t t) {
  const uint64_t cycle = t & (kProjectionTile - 1);
  return reinterpret_cast<uint16_t*>(const_cast<F128*>(a.src)) +
         (t - cycle) * source(a).words + cycle;
}

__device__ __forceinline__ void project_tiled_pair(const Args& a, uint64_t i) {
  const ulonglong2* row = reinterpret_cast<const ulonglong2*>(a.rows + 8 * i);
  const Source& s = source(a);
  uint32_t* dst = reinterpret_cast<uint32_t*>(tiled_projection(a, 2 * i));
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
    const ulonglong2 first = row[half], second = row[2 + half];
    const uint64_t f_words[2] = {first.x, first.y};
    const uint64_t s_words[2] = {second.x, second.y};
#pragma unroll
    for (unsigned g = 0; g < 2; ++g) {
      const unsigned group = 2 * half + g;
#pragma unroll
      for (unsigned b = 0; b < 4; ++b) {
        const unsigned slot = s.word[4 * group + b];
        if (slot != 0xff)
          dst[slot * (kProjectionTile / 2)] =
              uint16_t(f_words[g] >> (16 * b)) | (uint32_t(uint16_t(s_words[g] >> (16 * b))) << 16);
      }
    }
  }
}

template <int Decoded>
__device__ __forceinline__ const uint16_t* source_row_base(const Args& a, uint64_t first,
                                                           unsigned& cycle_stride) {
  if constexpr (Decoded == 0) {
    cycle_stride = 16;
    return reinterpret_cast<const uint16_t*>(a.rows + 4 * first);
  } else if (uses_tiled_projection(a)) {
    cycle_stride = 1;
    return tiled_projection(a, first);
  } else if (source(a).words == 16) {
    cycle_stride = 16;
    return reinterpret_cast<const uint16_t*>(a.rows + 4 * first);
  } else {
    cycle_stride = source(a).words;
    return projection(a, first);
  }
}

template <int Decoded>
__device__ __forceinline__ const uint16_t* source_word_base(const Args& a, uint64_t first,
                                                            unsigned word,
                                                            unsigned& cycle_stride) {
  if constexpr (Decoded == 0) {
    cycle_stride = 16;
    return reinterpret_cast<const uint16_t*>(a.rows + 4 * first) + word;
  } else if (uses_tiled_projection(a)) {
    cycle_stride = 1;
    return tiled_projection(a, first) + uint64_t(source(a).word[word]) * kProjectionTile;
  } else if (source(a).words == 16) {
    cycle_stride = 16;
    return reinterpret_cast<const uint16_t*>(a.rows + 4 * first) + word;
  } else {
    cycle_stride = source(a).words;
    return projection(a, first) + source(a).word[word];
  }
}

template <int Decoded>
__device__ __forceinline__ unsigned source_word(const Args& a, const uint16_t* row, unsigned word) {
  if constexpr (Decoded == 0) return row[word];
  if (uses_tiled_projection(a)) return row[uint64_t(source(a).word[word]) * kProjectionTile];
  if (source(a).words == 16) return row[word];
  return row[source(a).word[word]];
}

template <int Decoded>
__device__ __forceinline__ uint64_t stored_bits(const Args& a, unsigned word, unsigned offset,
                                                unsigned indicators, uint64_t mask,
                                                const uint16_t* row) {
  uint64_t bits = source_word<Decoded>(a, row, word) >> offset;
#pragma unroll 1
  for (unsigned k = 16 - offset, j = 1; k < indicators; k += 16, ++j)
    bits |= uint64_t(source_word<Decoded>(a, row, word + j)) << k;
  return bits & mask;
}

__device__ __forceinline__ F128 nibble_sum_word(const F128* table, unsigned bits) {
  F128 v = zero();
  while (bits != 0) {
    const unsigned shift = (unsigned(__ffs(bits)) - 1) & ~3u;
    const ulonglong2 e = __ldg(
        reinterpret_cast<const ulonglong2*>(table + 4 * shift + ((bits >> shift) & 15)));
    v.lo ^= e.x;
    v.hi ^= e.y;
    bits &= ~(15u << shift);
  }
  return v;
}

#if BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0
__device__ __forceinline__ void accumulate_bits_smem(const F128* word_bits, unsigned lane_mask,
                                                     unsigned bits0, unsigned bits1,
                                                     F128& v0, F128& v1) {
  unsigned active = __reduce_or_sync(lane_mask, bits0 | bits1);
  while (active != 0) {
    const unsigned bit = unsigned(__ffs(active)) - 1;
    active &= active - 1;
    const F128 w = word_bits[bit];
    const uint64_t m0 = uint64_t(0) - ((bits0 >> bit) & 1u);
    const uint64_t m1 = uint64_t(0) - ((bits1 >> bit) & 1u);
    v0.lo ^= w.lo & m0;
    v0.hi ^= w.hi & m0;
    v1.lo ^= w.lo & m1;
    v1.hi ^= w.hi & m1;
  }
}
#endif

__device__ __forceinline__ const F128* chunk_decode(const Args& a, unsigned slot) {
  return a.scratch + kChunkDecode + uint64_t(slot) * source(a).chunk[a.chunks];
}

__device__ __forceinline__ unsigned nibble_leg_stride(const Source& s, unsigned leg) {
  return unsigned(__popc(s.nibble_words[leg])) * 64u;
}

__device__ __forceinline__ const F128* nibble_decode(const Args& a, unsigned leg, unsigned slot) {
  const Source& s = source(a);
  return a.scratch + kNibbleDecode + leg * kNibbleLegFields +
         uint64_t(slot) * nibble_leg_stride(s, leg);
}

// The two Bits legs occupy the tail of A until the first challenge is bound.
__host__ __device__ inline uint64_t mirror_capacity(const Args& a, unsigned mirrors) {
  const uint64_t fields = (kLeading + a.chunks + mirrors + 4) * a.dst_stride;
  return a.degree == kProjectedDegree ? fields - (uint64_t(2) << a.log_t) : fields;
}

__device__ __forceinline__ uint64_t mirror_capacity(const Args& a) {
  return mirror_capacity(a, __popc(a.certified));
}

#include "reduce/mirror_pairs.cuh"

// Only slot zero of each nibble leg is live. For adjacent digit counts x,y,
// xy <= kChunkTable * (x + y) / 2 and sum(digits) <= columns + chunks.
constexpr uint64_t kAdjacent = kNibbleDecode + kNibbleTable;
static_assert(kChunkTable * (kColumnsPerSheet + kMirrorChunks) / 2 <=
              kNibbleLegFields - kNibbleTable);

__device__ void prepare_adjacent_digits(const Args& a, F128Mul mul) {
  auto& s = *reinterpret_cast<Source*>(a.scratch + kSource);
  const F128* direct = chunk_decode(a, 1);
  unsigned offset = 0;
  for (unsigned side = 0; side < 2; ++side) {
    const unsigned begin = side ? a.bytecode : 0;
    const unsigned end = side ? a.bytecode + a.ram : a.bytecode;
    for (unsigned c = begin; c + 1 < end; c += 2) {
      if (global_thread() == 0) s.adjacent[c / 2] = offset;
      const unsigned bits = a.widths[c + 1], entries = 1u << (a.widths[c] + bits);
      const F128* left = direct + s.chunk[c];
      const F128* right = direct + s.chunk[c + 1];
      for (unsigned j = global_thread(); j < entries; j += grid_stride())
        a.scratch[kAdjacent + offset + j] = mul(left[j >> bits], right[j & ((1u << bits) - 1)]);
      offset += entries;
    }
  }
}

__global__ void equality_kernel(Args a, F128Mul mul) {
  prepare_equality(a, mul);
  if (a.round == 0) {
    prepare_mirror_pairs<false>(a, mul);
    if (a.degree == kProjectedDegree && has_mirror_pairs<false>(a)) prepare_adjacent_digits(a, mul);
  }
}

template <bool Initial>
__device__ void decode_tables(const Args& a, F128Mul mul) {
  const unsigned span = 1u << a.round;
  const Source& s = source(a);
  const unsigned chunk_entries = s.chunk[a.chunks];
  const unsigned nibble_entries0 = Initial ? nibble_leg_stride(s, 0) : 0u;
  const unsigned nibble_entries1 = Initial ? nibble_leg_stride(s, 1) : 0u;
  const unsigned entries = chunk_entries + nibble_entries0 + nibble_entries1;
  const F128* scaled = a.scratch + kScaled;
  if (Initial && global_thread() == 0) {
    // For a one-hot digit d, eq(x,d) eq(1+x,d) equals its value at d=0.
    F128 sum = zero();
    for (unsigned c = 0; c < a.chunks; ++c) {
      if (!certified(a, c)) continue;
      const unsigned m = mirror_index(a, c);
      const F128* tables = a.consts + a.offsets.chunks;
      const F128 v = mul(tables[c * kChunkTable], tables[(a.chunks + m) * kChunkTable]);
      const F128 endpoint = mul(v, scaled[kScaledMu + m]);
      a.scratch[kMirrorEndpoints + c] = endpoint;
      sum = f128_add(sum, endpoint);
    }
    a.scratch[kMirrorEndpoints + kMirrorChunks] = sum;
  }
  for (unsigned i = unsigned(global_thread()); i < span * entries; i += unsigned(grid_stride())) {
    const unsigned slot = i / entries, entry = i % entries;
    // Slot zero keeps the unweighted table for the anchor row.
    if (!Initial && slot == 0) continue;
    F128 w = {1, 0};
    for (unsigned k = 0; k < a.round; ++k)
      w = mul(w, eq_factor(*a.draws[k], (slot >> k) & 1));
    if (entry < chunk_entries) {
      unsigned c = 0;
      while (entry >= s.chunk[c + 1]) ++c;
      const unsigned digits = 1u << a.widths[c], index = entry - s.chunk[c];
      const bool flip = index >= digits;
      const unsigned m = mirror_index(a, c);
      const unsigned table = flip ? a.chunks + m : c;
      F128 v = a.consts[a.offsets.chunks + table * kChunkTable + (index & (digits - 1))];
      if (flip) v = mul(v, scaled[kScaledMu + m]);
      a.scratch[kChunkDecode + uint64_t(slot) * chunk_entries + entry] = Initial ? v : mul(w, v);
      if constexpr (Initial) {
        // Slot one is free until the first draw. Cache the direct digit values there.
        if (!flip && a.degree > 4) {
          const F128 base = a.consts[a.offsets.chunks + table * kChunkTable];
          a.scratch[kChunkDecode + chunk_entries + entry] = index ? f128_add(base, v) : base;
        }
      }
    } else if constexpr (Initial) {
      const unsigned nib = entry - chunk_entries;
      const unsigned leg = nib >= nibble_entries0 ? 1u : 0u;
      const unsigned leg_entry = leg ? (nib - nibble_entries0) : nib;
      const unsigned leg_stride = leg ? nibble_entries1 : nibble_entries0;
      const unsigned live_idx = leg_entry >> 6;
      const unsigned within = leg_entry & 63u;
      unsigned mask = s.nibble_words[leg];
      for (unsigned k = 0; k < live_idx; ++k) mask &= mask - 1;
      const unsigned word = unsigned(__ffs(mask)) - 1;
      const F128 v = scaled[kScaledNibbles + leg * kNibbleTable + 64u * word + within];
      a.scratch[kNibbleDecode + leg * kNibbleLegFields + uint64_t(slot) * leg_stride + leg_entry] = v;
    }
  }
}

__global__ void decode_kernel(Args a, F128Mul mul) {
  // The lookup tables and equality factors occupy disjoint scratch regions.
  decode_tables<false>(a, mul);
  if (a.round == 1 && a.degree == kProjectedDegree) prepare_mirror_pairs<true>(a, mul);
  if (uint64_t(blockIdx.x) * kBlockThreads < equality_entries(a)) prepare_equality(a, mul);
}

__global__ void setup_kernel(Args a, F128Mul mul) {
  F128* scaled = a.scratch + kScaled;
  const F128 bytecode = *a.betas[0], ram = *a.betas[1], bits = *a.betas[2], mirror = *a.betas[3];
  for (uint64_t i = threadIdx.x; i < kScaledFields; i += blockDim.x) {
    F128 v = zero();
    if (i < kScaledFolds) {
      if (i < unsigned(__popc(a.certified))) v = mul(mirror, a.consts[a.offsets.mu + i]);
    } else if (i < kScaledRam) {
      v = mul(bytecode, a.consts[a.offsets.folds + (i - kScaledFolds)]);
    } else if (i < kScaledNibbles) {
      v = mul(ram, a.consts[a.offsets.ram + (i - kScaledRam)]);
    } else {
      const uint64_t k = i - kScaledNibbles;
      v = mul(bits, a.consts[a.offsets.nibbles[k / kNibbleTable] + k % kNibbleTable]);
    }
    scaled[i] = v;
  }
  if (threadIdx.x == 0) {
    a.scratch[kCounter] = zero();
    setup_source(a);
  }
  __syncthreads();
  decode_tables<true>(a, mul);
}

// Four consecutive fields of a later fold use separate 32-pair stripes.
__device__ __forceinline__ uint64_t bank_index(uint64_t entry, uint64_t stride) {
  const uint64_t tile = stride < 128 ? stride : 128;
  const uint64_t mask = tile - 1;
  return tile < 4 ? entry : (entry & ~mask) + (entry & 3) * (tile / 4) + ((entry & mask) >> 2);
}

__device__ __forceinline__ void put_pair(const Args& a, unsigned f, uint64_t i, F128 v0, F128 v1) {
  if (a.write) {
    F128* dst = a.dst + f * a.dst_stride;
    dst[bank_index(2 * i, a.dst_stride)] = v0;
    dst[bank_index(2 * i + 1, a.dst_stride)] = v1;
  }
}

__device__ __forceinline__ void fold_four(const F128* src, uint64_t stride, uint64_t i, F128 r,
                                          F128Mul mul, F128& v0, F128& v1) {
  const uint64_t base = 4 * i;
  v0 = src[bank_index(base, stride)];
  v1 = src[bank_index(base + 2, stride)];
  const F128 d0 = f128_add(v0, src[bank_index(base + 1, stride)]);
  const F128 d1 = f128_add(v1, src[bank_index(base + 3, stride)]);
  if (nonzero(d0)) v0 = f128_add(v0, mul(r, d0));
  if (nonzero(d1)) v1 = f128_add(v1, mul(r, d1));
}

__device__ __forceinline__ void fold_pair(const Args& a, unsigned f, uint64_t i, F128 r,
                                          F128Mul mul, F128& v0, F128& v1) {
  fold_four(a.src + f * a.src_stride, a.src_stride, i, r, mul, v0, v1);
}

template <int Decoded>
__device__ __forceinline__ void read_equality(const Args& a, unsigned f, uint64_t i, F128 r,
                                              F128Mul mul, F128& v0, F128& v1) {
  const unsigned slot = kLeading + chunk_tables(a) + f / 2 + (f == 5);
  if constexpr (Decoded < 0) {
    if (a.round >= kAnalyticRounds) {
      fold_pair(a, slot, i, r, mul, v0, v1);
      put_pair(a, slot, i, v0, v1);
      return;
    }
  }
  equality_pair(a, f, i, mul, v0, v1);
  if constexpr (Decoded < 0) {
    if (a.round + 1 == kAnalyticRounds) put_pair(a, slot, i, v0, v1);
  }
}

template <int Decoded>
__device__ __forceinline__ void nibble_pair(const Args& a, unsigned leg, uint64_t i, F128 r,
                                            const F128* eq_w, const F128 (*smem_bits)[16],
                                            unsigned smem_leg_off, bool use_smem_bits,
                                            F128Mul mul, F128& v0, F128& v1) {
  if constexpr (Decoded < 0) {
    (void)eq_w;
    (void)smem_bits;
    (void)smem_leg_off;
    (void)use_smem_bits;
    fold_pair(a, leg, i, r, mul, v0, v1);
  } else {
    constexpr unsigned span = 1u << Decoded;
    const uint64_t first = i * (2 * span);
    const Source& s = source(a);
    v0 = zero();
    v1 = zero();
#if BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0
    if (use_smem_bits) {
      const unsigned lane_mask = __activemask();
      unsigned live_idx = 0;
#pragma unroll 1
      for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, ++live_idx) {
        const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
        unsigned cycle_stride;
        const uint16_t* base = source_word_base<Decoded>(a, first, word, cycle_stride);
        accumulate_bits_smem(smem_bits[smem_leg_off + live_idx], lane_mask,
                             base[0] & mask, base[span * cycle_stride] & mask, v0, v1);
      }
      if constexpr (Decoded > 0) {
#pragma unroll 1
        for (unsigned b = 1; b < span; ++b) {
          F128 d0 = zero(), d1 = zero();
          unsigned idx = 0;
#pragma unroll 1
          for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, ++idx) {
            const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
            unsigned cycle_stride;
            const uint16_t* base = source_word_base<Decoded>(a, first, word, cycle_stride);
            const unsigned diff0 = (base[0] ^ base[b * cycle_stride]) & mask;
            const unsigned diff1 =
                (base[span * cycle_stride] ^ base[(span + b) * cycle_stride]) & mask;
            accumulate_bits_smem(smem_bits[smem_leg_off + idx], lane_mask, diff0, diff1, d0, d1);
          }
          if (nonzero(d0)) v0 = f128_add(v0, mul(eq_w[b], d0));
          if (nonzero(d1)) v1 = f128_add(v1, mul(eq_w[b], d1));
        }
      }
      put_pair(a, leg, i, v0, v1);
      return;
    }
#else
    (void)smem_bits;
    (void)smem_leg_off;
    (void)use_smem_bits;
#endif
    const F128* base_table = nibble_decode(a, leg, 0);
#pragma unroll 1
    for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, base_table += 64u) {
      const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
      unsigned cycle_stride;
      const uint16_t* base = source_word_base<Decoded>(a, first, word, cycle_stride);
      v0 = f128_add(v0, nibble_sum_word(base_table, base[0] & mask));
      v1 = f128_add(v1, nibble_sum_word(base_table, base[span * cycle_stride] & mask));
    }
    // A nibble table is linear in its four bits. The binding weights sum to one.
    if constexpr (Decoded > 0) {
#pragma unroll 1
      for (unsigned b = 1; b < span; ++b) {
        F128 d0 = zero(), d1 = zero();
        const F128* tbl = nibble_decode(a, leg, 0);
#pragma unroll 1
        for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, tbl += 64u) {
          const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
          unsigned cycle_stride;
          const uint16_t* base = source_word_base<Decoded>(a, first, word, cycle_stride);
          const unsigned diff0 = (base[0] ^ base[b * cycle_stride]) & mask;
          const unsigned diff1 =
              (base[span * cycle_stride] ^ base[(span + b) * cycle_stride]) & mask;
          if (diff0 != 0) d0 = f128_add(d0, nibble_sum_word(tbl, diff0));
          if (diff1 != 0) d1 = f128_add(d1, nibble_sum_word(tbl, diff1));
        }
        if (nonzero(d0)) v0 = f128_add(v0, mul(eq_w[b], d0));
        if (nonzero(d1)) v1 = f128_add(v1, mul(eq_w[b], d1));
      }
    } else {
      (void)eq_w;
    }
  }
  put_pair(a, leg, i, v0, v1);
}

#include "reduce/decoded_projection.cuh"

template <int Decoded, bool Projected>
__device__ __forceinline__ void chunk_pair(const Args& a, unsigned c, uint64_t i, F128 r,
                                           F128Mul mul, F128 (&mirror)[3], F128& c0, F128& c1) {
  const unsigned f = kLeading + c;
  const unsigned flip = kLeading + a.chunks + mirror_index(a, c);
  F128 f0, f1;
  if constexpr (Decoded < 0) {
    fold_pair(a, f, i, r, mul, c0, c1);
    put_pair(a, f, i, c0, c1);
    if (!certified(a, c)) return;
    fold_pair(a, flip, i, r, mul, f0, f1);
    const F128 dc = f128_add(c0, c1), df = f128_add(f0, f1);
    const F128 at_zero = mul(c0, f0);
    mirror[0] = f128_add(mirror[0], at_zero);
    if (nonzero(dc) || nonzero(df)) {
      mirror[1] = f128_add(mirror[1], mul(c1, f1));
      mirror[2] = f128_add(mirror[2], mul(dc, df));
    } else {
      mirror[1] = f128_add(mirror[1], at_zero);
    }
  } else if constexpr (Decoded == 0) {
    initial_values(a, c, initial_digits<Projected>(a, c, i), mul, mirror, c0, c1);
    return;
  } else {
    constexpr unsigned span = 1u << Decoded;
    const uint64_t first = i * (2 * span);
    bool canonical0, canonical1;
    if constexpr (Projected && Decoded > 1) {
      canonical0 = projected_endpoint<Decoded>(a, c, first, c0, f0);
      canonical1 = projected_endpoint<Decoded>(a, c, first + span, c1, f1);
    } else {
      if constexpr (Projected) {
        if (bound_pair(a, c, i, mul, mirror, c0, c1)) return;
      }
      constexpr int source_round = Projected ? 0 : Decoded;
      canonical0 = chunk_endpoint<Decoded, source_round>(a, c, first, c0, f0);
      canonical1 = chunk_endpoint<Decoded, source_round>(a, c, first + span, c1, f1);
    }
    put_pair(a, f, i, c0, c1);
    if (!certified(a, c)) return;
    if (!canonical0)
      mirror[0] = f128_add(mirror[0], f128_add(mul(c0, f0), a.scratch[kMirrorEndpoints + c]));
    if (!canonical1)
      mirror[1] = f128_add(mirror[1], f128_add(mul(c1, f1), a.scratch[kMirrorEndpoints + c]));
    const F128 dc = f128_add(c0, c1), df = f128_add(f0, f1);
    if (nonzero(dc) && nonzero(df)) mirror[2] = f128_add(mirror[2], mul(dc, df));
  }
  put_pair(a, flip, i, f0, f1);
}

#include "reduce/native_coefficients.cuh"

// Accumulate the evaluations at 0, 1 and infinity.
__device__ __forceinline__ void add_quadratic(F128 (&acc)[3], F128 a0, F128 a1, F128 b0, F128 b1,
                                              F128Mul mul) {
  acc[0] = f128_add(acc[0], mul(a0, b0));
  acc[1] = f128_add(acc[1], mul(a1, b1));
  acc[2] = f128_add(acc[2], mul(f128_add(a0, a1), f128_add(b0, b1)));
}

// q0, q1 and q2 are the quadratic's evaluations at 0, 1 and infinity.
__device__ __forceinline__ void cubic(F128 q0, F128 q1, F128 q2, F128 a0, F128 a1,
                                      F128Mul mul, F128 (&out)[4]) {
  const F128 d = f128_add(a0, a1);
  const F128 at_one = mul(a1, q1);
  out[0] = mul(a0, q0);
  out[3] = mul(d, q2);
  out[2] = f128_add(mul(a0, q2), mul(d, f128_add(q0, f128_add(q1, q2))));
  out[1] = f128_add(f128_add(out[0], at_one), f128_add(out[2], out[3]));
}

#include "reduce/decoded_product.cuh"

template <int Decoded, int N>
__global__ void __launch_bounds__(
    kBlockThreads, (N <= 6 ? 2 : (N <= 10 ? BJC_NATIVES_HIGH_N_MIN_BLOCKS : 1)))
round_kernel(const __grid_constant__ Args a, F128Mul mul) {
  if constexpr (N <= 6 || (N <= 10 && BJC_NATIVES_HIGH_N_MIN_BLOCKS >= 2))
    asm volatile(".pragma \"enable_smem_spilling\";");
  F128 r = zero();
  if constexpr (Decoded < 0) r = *a.draws[a.round - 1];
  const unsigned bytecode = a.bytecode, products = a.bytecode + a.ram;
  constexpr bool projected = N == kProjectedDegree + 1 && Decoded >= 0;
  constexpr bool decode_bits = Decoded >= 0 && (!projected || Decoded == 0);
  __shared__ F128 high[(N > kLow ? N - kLow : 1)][kBlockThreads];
  __shared__ F128 eq_w[decode_bits && Decoded > 0 ? (1u << Decoded) : 1];
#if BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0
  __shared__ F128 smem_bits_buf[decode_bits ? kMaxSmemNibbleWords : 1][16];
  const F128 (*const smem_bits)[16] = smem_bits_buf;
#else
  const F128 (*const smem_bits)[16] = nullptr;
#endif
  unsigned live0 = 0;
  bool use_smem_bits = false;
  if constexpr (decode_bits && Decoded > 0) {
    constexpr unsigned span = 1u << Decoded;
    if (threadIdx.x < span) {
      F128 w = {1, 0};
      for (unsigned k = 0; k < unsigned(Decoded); ++k)
        w = mul(w, eq_factor(*a.draws[k], (threadIdx.x >> k) & 1u));
      eq_w[threadIdx.x] = w;
    }
  }
#if BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0
  if constexpr (decode_bits) {
    const Source& s = source(a);
    live0 = unsigned(__popc(s.nibble_words[0]));
    const unsigned live1 = unsigned(__popc(s.nibble_words[1]));
    use_smem_bits = (live0 + live1) <= kMaxSmemNibbleWords;
    if (use_smem_bits) {
      const F128* const tbl0 = nibble_decode(a, 0, 0);
      const F128* const tbl1 = nibble_decode(a, 1, 0);
      const unsigned total_bits = (live0 + live1) * 16u;
      for (unsigned idx = threadIdx.x; idx < total_bits; idx += kBlockThreads) {
        const unsigned slot = idx >> 4;
        const unsigned bit = idx & 15u;
        const unsigned nib = bit >> 2;
        const unsigned in_nib = 1u << (bit & 3u);
        const F128* src = slot < live0 ? (tbl0 + slot * 64u) : (tbl1 + (slot - live0) * 64u);
        smem_bits_buf[slot][bit] = src[16u * nib + in_nib];
      }
    }
  }
#endif
  if constexpr (decode_bits && (Decoded > 0 || BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0)) {
    __syncthreads();
  }
  F128 acc[kLow] = {};
#pragma unroll
  for (int k = kLow; k < N; ++k) high[k - kLow][threadIdx.x] = zero();
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    if constexpr (Decoded == 0 && !projected) {
      if (a.log_t > 1) {
        if (uses_tiled_projection(a)) {
          project_tiled_pair(a, i);
        } else if (source(a).words < 16) {
          project(a, 2 * i);
          project(a, 2 * i + 1);
        }
      }
    }
    F128 mirror[3] = {};
    if constexpr (Decoded >= 0)
      mirror[0] = mirror[1] = a.scratch[kMirrorEndpoints + kMirrorChunks];
#pragma unroll 1
    for (unsigned side = 0; side < 3; ++side) {
      SideState<N, projected> state;
      if (!projected && side < 2) {
        F128 x0, x1;
        read_equality<Decoded>(a, 4 + side, i, r, mul, x0, x1);
        if constexpr (N == kLow) {
          state.p[0] = x0;
          state.p[1] = x1;
          state.p[2] = zero();
          state.p[3] = zero();
        } else if constexpr (!projected) {
          state.address.start(x0, x1);
        }
      }
      const unsigned begin = side == 0 ? 0 : side == 1 ? bytecode : products;
      const unsigned end = side == 0 ? bytecode : side == 1 ? products : a.chunks;
#pragma unroll 1
      for (unsigned c = begin; c < end; ++c) {
        if constexpr (projected && Decoded == 0) {
          const bool paired = side < 2 && c + 1 < end;
          const Quadratic q = initial_product(a, c, i, paired, mul, mirror);
          if (side < 2) state.address.push(q, mul);
          c += paired;
          continue;
        }
        F128 c0, c1;
        chunk_pair<Decoded, projected>(a, c, i, r, mul, mirror, c0, c1);
        if (side < 2) {
          if constexpr (N == kLow) {
            if (c == begin) {
              state.p[2] = mul(f128_add(state.p[0], state.p[1]), f128_add(c0, c1));
              state.p[0] = mul(state.p[0], c0);
              state.p[1] = mul(state.p[1], c1);
            } else {
              cubic(state.p[0], state.p[1], state.p[2], c0, c1, mul, state.p);
            }
          } else {
            state.address.push(c0, c1, mul);
          }
        }
      }
      if (side < 2) {
        if constexpr (N == kLow) {
          if (end - begin == 1)
            state.p[1] = f128_add(state.p[1], f128_add(state.p[0], state.p[2]));
#pragma unroll
          for (int k = 0; k < kLow; ++k) acc[k] = f128_add(acc[k], state.p[k]);
        } else if constexpr (projected) {
          state.finish(a, 4 + side, i, mul, acc, high);
        } else {
          state.address.finish(acc, high, mul);
        }
      }
    }
    F128 e0, e1;
    read_equality<Decoded>(a, 0, i, r, mul, e0, e1);
    F128 x0, x1;
    bits_pair<Decoded, projected>(a, 0, i, r, eq_w, smem_bits, 0u, use_smem_bits, mul, x0, x1);
    mirror[0] = f128_add(mirror[0], x0);
    mirror[1] = f128_add(mirror[1], x1);
    F128 coefficients[4];
    cubic(mirror[0], mirror[1], mirror[2], e0, e1, mul, coefficients);
#pragma unroll
    for (int k = 0; k < kLow; ++k) acc[k] = f128_add(acc[k], coefficients[k]);

    F128 bits[3] = {};
    read_equality<Decoded>(a, 2, i, r, mul, e0, e1);
    bits_pair<Decoded, projected>(a, 1, i, r, eq_w, smem_bits, live0, use_smem_bits, mul, x0, x1);
    add_quadratic(bits, e0, e1, x0, x1, mul);
    acc[0] = f128_add(acc[0], bits[0]);
    acc[1] = f128_add(acc[1], f128_add(bits[0], f128_add(bits[1], bits[2])));
    acc[2] = f128_add(acc[2], bits[2]);
  }
  F128 sums[N];
#pragma unroll
  for (int k = 0; k < kLow; ++k) sums[k] = acc[k];
#pragma unroll
  for (int k = kLow; k < N; ++k) sums[k] = high[k - kLow][threadIdx.x];
  if (grid_xor<N>(sums, scratch_at(a.scratch, kCounter))) wire::stage(a.out, sums, a.degree);
}

#include "reduce/reduce_natives_columns.cuh"

// The split equality table of `r_6`, the 4-bit low subset-XOR table for tiled
// columns, and cleared column sums.
__global__ void point_kernel(Args a, F128Mul mul) {
  const unsigned lo_bits = a.lo_bits, hi_bits = a.log_t - a.lo_bits;
  const uint64_t lo_len = uint64_t(1) << lo_bits, hi_len = uint64_t(1) << hi_bits;
  F128* lo = a.scratch + kPoint;
  F128* hi = lo + lo_len;
  F128* lo4 = equality_scratch(a);
  const bool tiled = tiled_columns(a);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned group_base = lane & ~3u;
  const unsigned q = lane & 3u;
  for (uint64_t x = global_thread(); x < hi_len; x += grid_stride()) {
    if (x < lo_len) {
      F128 acc = {1, 0};
      for (unsigned k = 0; k < lo_bits; ++k) {
        const F128 f = eq_factor(*a.draws[k], (x >> k) & 1);
        acc = k == 0 ? f : mul(acc, f);
      }
      lo[x] = acc;
      if (tiled) {
        const F128 e0 = shfl_f128(acc, int(group_base));
        const F128 e1 = shfl_f128(acc, int(group_base + 1));
        const F128 e2 = shfl_f128(acc, int(group_base + 2));
        const F128 e3 = shfl_f128(acc, int(group_base + 3));
        const F128 base_q = f128_add((q & 1u) ? e0 : zero(), (q & 2u) ? e1 : zero());
        F128* dst = lo4 + (x & ~uint64_t(3)) * 4;
        dst[q] = base_q;
        dst[q + 4] = f128_add(base_q, e2);
        dst[q + 8] = f128_add(base_q, e3);
        dst[q + 12] = f128_add(base_q, f128_add(e2, e3));
      }
    }
    F128 acc = {1, 0};
    for (unsigned k = 0; k < hi_bits; ++k) {
      const F128 f = eq_factor(*a.draws[lo_bits + k], (x >> k) & 1);
      acc = k == 0 ? f : mul(acc, f);
    }
    hi[x] = acc;
  }
  if (global_thread() < kColumnsPerSheet) a.scratch[kColumns + global_thread()] = zero();
}

__global__ void copy_kernel(Args a) {
  for (uint64_t k = threadIdx.x; k < a.len; k += blockDim.x)
    a.out[k] = a.scratch[kColumns + a.first + k];
}

__global__ void add_round_kernel(F128* out, const F128* source, unsigned degree,
                                 unsigned source_degree) {
  const unsigned k = threadIdx.x;
  if (k <= source_degree) wire::accumulate(out, degree, source, source_degree, k);
}

struct ScaleRound {
  const F128* coefficient;
  const F128* challenge;
  F128* weight;
  F128* out;
  uint64_t claim[2];
};

__global__ void scale_round_kernel(ScaleRound a, F128Mul mul) {
  F128 weight = *a.coefficient;
  if (a.challenge) weight = wire::pad(mul, weight, *a.challenge);
  *a.weight = weight;
  if (a.out) {
    const F128 idle = mul(weight, F128{a.claim[0], a.claim[1]});
    a.out[0] = idle;
    a.out[1] = idle;
  }
}

}  // namespace natives
}  // namespace bjg

using namespace bjg;
using natives::Args;

extern "C" int bjg_natives_setup(const Args* args, void* stream) {
  natives::setup_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_decode(const Args* args, void* stream) {
  const uint64_t decode = uint64_t(natives::kMaxChunkDecodeFields) << args->round;
  const uint64_t equality = natives::equality_entries(*args);
  natives::decode_kernel<<<grid_for(decode > equality ? decode : equality), kBlockThreads, 0,
                            cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_equality(const Args* args, void* stream) {
  natives::equality_kernel<<<grid_for(natives::equality_entries(*args)), kBlockThreads, 0,
                              cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

template <int N>
int launch_native_round(const Args& a, cudaStream_t stream) {
  if (!a.decoded)
    natives::round_kernel<-1, N><<<a.blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 0)
    natives::round_kernel<0, N><<<a.blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 1)
    natives::round_kernel<1, N><<<a.blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 2)
    natives::round_kernel<2, N><<<a.blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 3)
    natives::round_kernel<3, N><<<a.blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if constexpr (N <= 6)
    natives::round_kernel<natives::kDecodedRounds - 1, N><<<a.blocks, kBlockThreads, 0, stream>>>(
        a, multiplier());
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

extern "C" int bjg_natives_round(const Args* args, void* stream) {
  if (args->degree < natives::kLow)
    return launch_native_round<natives::kLow>(*args, cudaStream_t(stream));
  if (args->degree < 6)
    return launch_native_round<6>(*args, cudaStream_t(stream));
  switch (args->degree) {
    case 6: return launch_native_round<7>(*args, cudaStream_t(stream));
    case 7: return launch_native_round<8>(*args, cudaStream_t(stream));
    case 8: return launch_native_round<9>(*args, cudaStream_t(stream));
    case 9: return launch_native_round<10>(*args, cudaStream_t(stream));
    case 10: return launch_native_round<11>(*args, cudaStream_t(stream));
    case 11: return launch_native_round<12>(*args, cudaStream_t(stream));
    case 12: return launch_native_round<13>(*args, cudaStream_t(stream));
    case 13: return launch_native_round<14>(*args, cudaStream_t(stream));
    default: return cudaErrorInvalidValue;
  }
}

extern "C" int bjg_natives_point(const Args* args, void* stream) {
  natives::point_kernel<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                                    multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_columns(const Args* args, void* stream) {
  if (!natives::tiled_columns(*args)) {
    natives::columns_small_kernel<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(
        *args, multiplier());
  } else {
    const unsigned blocks = natives::columns_blocks(*args);
    natives::columns_kernel<<<blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  }
  return cudaGetLastError();
}

extern "C" int bjg_natives_copy(const Args* args, void* stream) {
  natives::copy_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return cudaGetLastError();
}

extern "C" int bjg_reduce_add_round(F128* out, const F128* source, uint32_t degree,
                                    uint32_t source_degree, void* stream) {
  natives::add_round_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(
      out, source, degree, source_degree);
  return cudaGetLastError();
}

extern "C" int bjg_reduce_scale_round(const natives::ScaleRound* args, void* stream) {
  natives::scale_round_kernel<<<1, 1, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}
