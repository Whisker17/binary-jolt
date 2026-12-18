// Shared host/device ABI and numerical core for the compact port kernels:
// `port_dict_fold`, `port_family_round`, `port_materialize_fold2`, `port_pingpong_bind`,
// `port_sender_endpoint`, and `port_pushed_prebank`.
//
// Reuses `cuda/f128.cuh`, `cuda/round/recipe_fields.cuh`, `cuda/device/ram/prefix.cuh`,
// and `cuda/keccak_gkr/records/ranked.cuh`.

#pragma once
#include <cstdint>

#include "../../f128.cuh"
#include "../../keccak_gkr/records/ranked.cuh"
#include "../../round/recipe_fields.cuh"
#include "../ram/prefix.cuh"
#include "port_limits.cuh"

#ifdef __CUDACC__
#define BJC_CP_INLINE __host__ __device__ __forceinline__
#else
#define BJC_CP_INLINE inline
#endif

namespace bjc {
namespace compact_ports {

constexpr uint32_t kCompactMaxLaneBits = 5;
constexpr uint32_t kCompactMaxLanes = 32;
constexpr uint32_t kCompactMaxRecordBits = 26;
constexpr uint32_t kCompactMaxPorts = 3;
constexpr uint32_t kCompactMaxChunks = 12;
constexpr uint32_t kCompactNone = 0xffffffffu;

constexpr uint32_t kCompactActiveColsMask = 0x1ffu;
constexpr uint32_t kCompactVaryColsShift = 9u;
constexpr uint32_t kCompactLaneDepColsShift = 18u;
constexpr uint32_t kCompactFlagSkipSampleOne = 1u << 31;

BJC_CP_INLINE bool compact_skip_sample_one(uint32_t max_active_cols) {
  return (max_active_cols & kCompactFlagSkipSampleOne) != 0u;
}

BJC_CP_INLINE uint32_t compact_eval_width(uint32_t width, bool skip_one) {
  return (skip_one && width >= 2u) ? (width - 1u) : width;
}

BJC_CP_INLINE uint32_t compact_eval_x(uint32_t sample, bool skip_one) {
  return (skip_one && sample != 0u) ? (sample + 1u) : sample;
}

BJC_CP_INLINE uint32_t compact_slot_limit(uint32_t slots) {
  if (slots == 0u || slots > kCompactMaxSlots) return kCompactMaxSlots;
  return slots < kCompactHotSlots ? kCompactHotSlots : slots;
}

constexpr uint32_t kStateEqLaneOffset = 0;
constexpr uint32_t kStateChallengesOffset = 32;
constexpr uint32_t kStateTileBOffset = 37;
constexpr uint32_t kStateTileMetaOffset = 38;
constexpr uint32_t kStateSplitEqOffset = 39;

enum PortHeaderKind : uint32_t {
  kHeaderCall4 = 0,
  kHeaderKey64 = 1,
};

enum CompactFactorClass : uint32_t {
  kFactorConstOne = 0,
  kFactorConstLane = 1,
  kFactorSplitEq = 2,
  kFactorTile = 3,
  kFactorPushed = 4,
  kFactorDictPtr = 5,
  kFactorMultiPtr = 6,
  kFactorFlag = 7,
  kFactorWord = 8,
  kFactorRankWeight = 9,
};

enum CompactWordKind : uint32_t {
  kWordIncrement = 0,
  kWordDelta = 1,
};

enum CompactOpcode : uint32_t {
  kOpLoadCol = 0,
  kOpLoadConst = 1,
  kOpAdd = 2,
  kOpMul = 3,
  kOpAddCol = 4,
  kOpMulCol = 5,
  kOpMulConst = 6,
  kOpFmaConst = 7,
  kOpGroupFlagsPrefix = 8,
  kOpLoadOne = 9,
  kOpSkipIfColZero = 10,
};

struct PortSourceDesc {
  const void* headers_or_keys;
  const uint64_t* words;
  const F128* prefix;
  uint64_t prefix_fields;
  uint32_t header_kind;
  uint32_t live;
  uint32_t capacity;
  uint32_t lane_bits;
  uint32_t record_bits;
  uint32_t log_t;
  uint32_t address_bits;
  uint32_t ports;
  uint32_t flavour_base;
  uint32_t flavour_count;
  uint32_t prefix_slot;
  uint32_t word_stride;
  uint32_t word_offset;
  uint32_t word_count;
  uint16_t port_words[3];
  uint16_t reserved;
};

struct CompactColDesc {
  uint32_t kind;
  uint32_t lane_window;
  uint32_t bank_col;
  uint32_t data_offset;
  uint32_t aux1;
  uint32_t aux2;
  uint32_t aux3;
  uint32_t reserved;
};

struct CompactMultiChunk {
  uint32_t shift_mask;
  uint32_t dict_offset;
};

struct CompactFoldJob {
  uint32_t state_offset;
  uint32_t radix;
  uint32_t lane_start;
  uint32_t lane_end;
};

struct CompactSplitEqDesc {
  uint32_t u_point_offset;
  uint32_t reserved;
};

struct CompactOp {
  uint32_t word0;
  uint32_t word1;
};

struct CompactMemberProg {
  uint32_t ops_at;
  uint32_t num_ops;
  uint32_t result_slot;
  uint32_t width;
};

struct CompactEndpointField {
  uint32_t col_idx;
  uint32_t const_offset;
};

struct CompactDictFoldArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  const F128* challenge;
  uint32_t* fault;
  uint32_t round;
  uint32_t lane_bits;
  uint32_t record_bits;
  uint32_t fold_jobs_at;
  uint32_t fold_job_count;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
};

struct CompactFamilyRoundArgs {
  PortSourceDesc source;
  const F128* pub_tables;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* active_bank;
  const F128* record_c0;
  F128* partials;
  uint32_t* fault;
  uint64_t pairs;
  uint64_t bank_witness_stride;
  uint64_t bank_pushed_base;
  uint64_t bank_pushed_stride;
  uint32_t round;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t members_at;
  uint32_t num_members;
  uint32_t max_width;
  uint32_t blocks;
  uint32_t word_lut_offset;
  uint32_t max_slots;
  uint32_t max_active_cols;
};

struct CompactMaterializeFold2Args {
  PortSourceDesc source;
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  F128* dst_bank;
  const F128* c0;
  const F128* c1;
  const F128* src_pushed_bank;
  uint32_t* fault;
  uint64_t dst_witness_stride;
  uint64_t dst_pushed_base;
  uint64_t dst_pushed_stride;
  uint64_t src_pushed_stride;
  uint32_t fold_steps;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t witness_cols_at;
  uint32_t num_witness_cols;
  uint32_t pushed_cols_at;
  uint32_t num_pushed_cols;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
  uint32_t word_lut_offset;
  uint32_t src_pushed_steps;
};

struct CompactPushedPrebankArgs {
  PortSourceDesc source;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* src_bank;
  F128* dst_bank;
  const F128* challenge;
  uint32_t* fault;
  uint64_t src_stride;
  uint64_t dst_stride;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t pushed_cols_at;
  uint32_t num_pushed_cols;
  uint32_t round;
  uint32_t is_fold;
};

struct CompactPingPongBindArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  const F128* src_bank;
  F128* dst_bank;
  const F128* challenge;
  uint32_t* fault;
  uint64_t src_witness_stride;
  uint64_t dst_witness_stride;
  uint64_t src_pushed_base;
  uint64_t src_pushed_stride;
  uint64_t dst_pushed_base;
  uint64_t dst_pushed_stride;
  uint32_t record_round;
  uint32_t record_bits;
  uint32_t live;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t witness_cols_at;
  uint32_t num_witness_cols;
  uint32_t num_pushed_cols;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
  uint32_t reserved;
};

struct CompactSenderEndpointArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* final_bank;
  F128* out;
  uint32_t* fault;
  uint64_t bank_witness_stride;
  uint64_t bank_pushed_base;
  uint64_t bank_pushed_stride;
  uint32_t lane_bits;
  uint32_t live;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t fields_at;
  uint32_t num_fields;
};

static_assert(sizeof(PortSourceDesc) == 96, "PortSourceDesc ABI size");
static_assert(sizeof(CompactColDesc) == 32, "CompactColDesc ABI size");
static_assert(sizeof(CompactMultiChunk) == 8, "CompactMultiChunk ABI size");
static_assert(sizeof(CompactFoldJob) == 16, "CompactFoldJob ABI size");
static_assert(sizeof(CompactSplitEqDesc) == 8, "CompactSplitEqDesc ABI size");
static_assert(sizeof(CompactOp) == 8, "CompactOp ABI size");
static_assert(sizeof(CompactMemberProg) == 16, "CompactMemberProg ABI size");
static_assert(sizeof(CompactEndpointField) == 8, "CompactEndpointField ABI size");
static_assert(sizeof(CompactDictFoldArgs) == 72, "CompactDictFoldArgs ABI size");
static_assert(sizeof(CompactFamilyRoundArgs) == 224, "CompactFamilyRoundArgs ABI size");
static_assert(sizeof(CompactMaterializeFold2Args) == 240, "CompactMaterializeFold2Args ABI size");
static_assert(sizeof(CompactPushedPrebankArgs) == 184, "CompactPushedPrebankArgs ABI size");
static_assert(sizeof(CompactPingPongBindArgs) == 152, "CompactPingPongBindArgs ABI size");
static_assert(sizeof(CompactSenderEndpointArgs) == 96, "CompactSenderEndpointArgs ABI size");

struct DecodedRecord {
  uint32_t cycle;
  uint32_t local_flavour;
  uint32_t bases[3];
};

BJC_CP_INLINE uint32_t cp_ldg32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

BJC_CP_INLINE F128 cp_ldg_f128(const F128* p) {
#if defined(__CUDA_ARCH__)
  return {uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(&p->lo))),
          uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(&p->hi)))};
#else
  return *p;
#endif
}

BJC_CP_INLINE CompactColDesc load_col_desc(const uint32_t* meta, uint32_t cols_at,
                                           uint32_t col_idx) {
  const uint32_t* w = meta + cols_at + uint64_t(col_idx) * 8ull;
  return {cp_ldg32(w),     cp_ldg32(w + 1), cp_ldg32(w + 2), cp_ldg32(w + 3),
          cp_ldg32(w + 4), cp_ldg32(w + 5), cp_ldg32(w + 6), cp_ldg32(w + 7)};
}

BJC_CP_INLINE CompactMemberProg load_member_prog(const uint32_t* meta, uint32_t members_at,
                                                 uint32_t mi) {
  const uint32_t* w = meta + members_at + uint64_t(mi) * 4ull;
  return {cp_ldg32(w), cp_ldg32(w + 1), cp_ldg32(w + 2), cp_ldg32(w + 3)};
}

// Active witness row count ceil(live / 2^bound_record_rounds) (0 when live == 0).
BJC_CP_INLINE uint64_t active_live_rows(uint32_t live, uint32_t bound_record_rounds) {
  if (live == 0u) return 0ull;
  return (uint64_t(live) + (1ull << bound_record_rounds) - 1ull) >> bound_record_rounds;
}

// Full pushed domain row count 2^(record_bits - bound_record_rounds).
BJC_CP_INLINE uint64_t pushed_domain_rows(uint32_t record_bits, uint32_t bound_record_rounds) {
  return 1ull << (record_bits - bound_record_rounds);
}

// Bank A materialization requires fold_steps == min(record_bits, 2).
BJC_CP_INLINE bool materialize_fold_steps_valid(uint32_t record_bits, uint32_t fold_steps) {
  if (record_bits > kCompactMaxRecordBits) return false;
  const uint32_t expected = (record_bits < 2u) ? record_bits : 2u;
  return fold_steps == expected;
}

BJC_CP_INLINE bool bank_strides_fit(uint32_t num_witness_cols, uint64_t witness_rows,
                                    uint64_t witness_stride, uint32_t num_pushed_cols,
                                    uint64_t pushed_rows, uint64_t pushed_stride) {
  if (num_witness_cols != 0u && witness_rows > witness_stride) return false;
  if (num_pushed_cols != 0u && pushed_rows > pushed_stride) return false;
  return true;
}

BJC_CP_INLINE bool bind_strides_fit(const CompactPingPongBindArgs& a, uint64_t src_live,
                                    uint64_t dst_live, uint64_t dst_pushed) {
  return bank_strides_fit(a.num_witness_cols, src_live, a.src_witness_stride,
                          a.num_pushed_cols, 2ull * dst_pushed, a.src_pushed_stride) &&
         bank_strides_fit(a.num_witness_cols, dst_live, a.dst_witness_stride,
                          a.num_pushed_cols, dst_pushed, a.dst_pushed_stride);
}

BJC_CP_INLINE F128 fold_pair(F128 lo, F128 hi, F128 c, uint64_t zero = 0) {
  return f128_add(lo, f128_mul(c, f128_add(lo, hi), zero));
}

// Evaluates lo + F128{sample, 0} * (lo + hi) for sample in [0, max_width) <= 32
// strictly via shift-and-XOR using `bjc_recipe::BinaryOps::mul_x`.
BJC_CP_INLINE F128 interp_small_sample(F128 lo, F128 hi, uint32_t sample, uint32_t max_width) {
  const bjc_recipe::BinaryOps ops{};
  F128 d = f128_add(lo, hi);
  const uint64_t m0 = -uint64_t(sample & 1u);
  F128 acc{lo.lo ^ (d.lo & m0), lo.hi ^ (d.hi & m0)};
  if (max_width > 2u) {
    d = ops.mul_x(d);
    const uint64_t m1 = -uint64_t((sample >> 1) & 1u);
    acc.lo ^= d.lo & m1;
    acc.hi ^= d.hi & m1;
    if (max_width > 4u) {
      d = ops.mul_x(d);
      const uint64_t m2 = -uint64_t((sample >> 2) & 1u);
      acc.lo ^= d.lo & m2;
      acc.hi ^= d.hi & m2;
      if (max_width > 8u) {
        d = ops.mul_x(d);
        const uint64_t m3 = -uint64_t((sample >> 3) & 1u);
        acc.lo ^= d.lo & m3;
        acc.hi ^= d.hi & m3;
        if (max_width > 16u) {
          d = ops.mul_x(d);
          const uint64_t m4 = -uint64_t((sample >> 4) & 1u);
          acc.lo ^= d.lo & m4;
          acc.hi ^= d.hi & m4;
        }
      }
    }
  }
  return acc;
}

// Evaluates lo + F128{eval_x, 0} * d for precomputed slope d = lo ^ hi and
// eval_x in [0, MaxEvalX), MaxEvalX <= 32.
template <uint32_t MaxEvalX>
BJC_CP_INLINE F128 interp_delta_small(F128 lo, F128 d, uint32_t eval_x) {
  static_assert(MaxEvalX <= 32u);
  const bjc_recipe::BinaryOps ops{};
  const uint64_t m0 = -uint64_t(eval_x & 1u);
  F128 acc{lo.lo ^ (d.lo & m0), lo.hi ^ (d.hi & m0)};
  if constexpr (MaxEvalX > 2u) {
    d = ops.mul_x(d);
    const uint64_t m1 = -uint64_t((eval_x >> 1) & 1u);
    acc.lo ^= d.lo & m1;
    acc.hi ^= d.hi & m1;
  }
  if constexpr (MaxEvalX > 4u) {
    d = ops.mul_x(d);
    const uint64_t m2 = -uint64_t((eval_x >> 2) & 1u);
    acc.lo ^= d.lo & m2;
    acc.hi ^= d.hi & m2;
  }
  if constexpr (MaxEvalX > 8u) {
    d = ops.mul_x(d);
    const uint64_t m3 = -uint64_t((eval_x >> 3) & 1u);
    acc.lo ^= d.lo & m3;
    acc.hi ^= d.hi & m3;
  }
  if constexpr (MaxEvalX > 16u) {
    d = ops.mul_x(d);
    const uint64_t m4 = -uint64_t((eval_x >> 4) & 1u);
    acc.lo ^= d.lo & m4;
    acc.hi ^= d.hi & m4;
  }
  return acc;
}

static_assert(kCompactWordNibbles == 16u && kCompactNibblePatterns == 16u &&
              kCompactWordNibbles * kCompactNibblePatterns == kCompactWordLutFields);

BJC_CP_INLINE F128 lift_word_nibble(const F128* lut, uint64_t word) {
  if (word == 0ull) return {0, 0};
  F128 acc = lut[word & 15ull];
  uint64_t rest = word >> 4;
#ifdef __CUDACC__
#pragma unroll
#endif
  for (uint32_t nibble = 1u; nibble < 8u; ++nibble, rest >>= 4) {
    acc = f128_add(acc, lut[(nibble << 4) + (rest & 15ull)]);
  }
  if (rest != 0ull) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (uint32_t nibble = 8u; nibble < 16u; ++nibble, rest >>= 4) {
      acc = f128_add(acc, lut[(nibble << 4) + (rest & 15ull)]);
    }
  }
  return acc;
}

BJC_CP_INLINE bool source_dims_valid(const PortSourceDesc& s) {
  if (s.header_kind > kHeaderKey64) return false;
  if (s.lane_bits > kCompactMaxLaneBits || s.record_bits > kCompactMaxRecordBits) return false;
  if (s.log_t == 0u || s.log_t > 26u || s.address_bits == 0u || s.address_bits > 25u) return false;
  if (s.ports == 0u || s.ports > kCompactMaxPorts) return false;
  if (s.flavour_count == 0u) return false;
  if (s.live > s.capacity) return false;
  if (uint64_t(s.live) > (1ull << s.record_bits)) return false;
  if (s.live != 0u && s.headers_or_keys == nullptr) return false;
  if (s.header_kind == kHeaderKey64 && s.ports != 1u) return false;
  return true;
}

BJC_CP_INLINE bool decode_record(const PortSourceDesc& s, uint32_t g, DecodedRecord* out) {
  const uint64_t max_cycle = 1ull << s.log_t;
  const uint64_t max_addr = 1ull << s.address_bits;
  uint32_t cycle = 0u;
  uint32_t raw_flavour = 0u;
  out->bases[0] = 0u;
  out->bases[1] = 0u;
  out->bases[2] = 0u;
  if (s.header_kind == kHeaderCall4) {
    const uint32_t* h = static_cast<const uint32_t*>(s.headers_or_keys) + uint64_t(g) * 4ull;
    cycle = ranked::cycle(h[0]);
    raw_flavour = ranked::flavour(h[0]);
    if (s.ports >= 1u) {
      const uint32_t base = h[1u];
      if (uint64_t(base) + uint64_t(s.port_words[0]) > max_addr) return false;
      out->bases[0] = base;
    }
    if (s.ports >= 2u) {
      const uint32_t base = h[2u];
      if (uint64_t(base) + uint64_t(s.port_words[1]) > max_addr) return false;
      out->bases[1] = base;
    }
    if (s.ports >= 3u) {
      const uint32_t base = h[3u];
      if (uint64_t(base) + uint64_t(s.port_words[2]) > max_addr) return false;
      out->bases[2] = base;
    }
  } else {
    const uint64_t key = static_cast<const uint64_t*>(s.headers_or_keys)[g];
    cycle = static_cast<uint32_t>(key & 0xffffffffull);
    const uint32_t base0 = static_cast<uint32_t>((key >> 32) & 0x1ffffffull);
    raw_flavour = static_cast<uint32_t>(key >> 57);
    if (uint64_t(base0) + uint64_t(s.port_words[0]) > max_addr) return false;
    out->bases[0] = base0;
  }
  if (uint64_t(cycle) >= max_cycle) return false;
  if (raw_flavour < s.flavour_base) return false;
  const uint32_t local = raw_flavour - s.flavour_base;
  if (local >= s.flavour_count) return false;
  out->cycle = cycle;
  out->local_flavour = local;
  return true;
}

BJC_CP_INLINE uint32_t record_pointer(const DecodedRecord& rec, uint32_t ptr_kind, uint32_t ports,
                                      bool* bad) {
  if (ptr_kind == 0u) return rec.cycle;
  const uint32_t port = ptr_kind - 1u;
  if (port >= ports) {
    *bad = true;
    return 0u;
  }
  return port == 0u ? rec.bases[0] : (port == 1u ? rec.bases[1] : rec.bases[2]);
}

struct CpMul {
  uint64_t zero;
  BJC_CP_INLINE F128 operator()(F128 a, F128 b) const { return f128_mul(a, b, zero); }
};
struct CpAdd {
  BJC_CP_INLINE F128 operator()(F128 a, F128 b) const { return f128_add(a, b); }
};
struct CpReject {
  bool* bad;
  BJC_CP_INLINE void operator()() const { *bad = true; }
};

BJC_CP_INLINE F128 eval_pushed_raw(const PortSourceDesc& s, uint32_t port, bool is_output,
                                   uint32_t lane, uint32_t record, bool* bad, uint64_t zero = 0) {
  return port_weight_core(CpMul{zero}, CpAdd{}, CpReject{bad}, s.prefix, s.prefix_slot, port, lane,
                          record, is_output, s.prefix_fields, s.record_bits);
}

BJC_CP_INLINE F128 eq_lane_weight(const F128* fold_state, uint32_t lane_start, uint32_t bound_bits,
                                  uint32_t total_bound_lanes, uint32_t idx, uint64_t zero = 0) {
  if (bound_bits == 0u) return {1, 0};
  if (lane_start == 0u && bound_bits == total_bound_lanes) {
    return fold_state[kStateEqLaneOffset + idx];
  }
  F128 acc{1, 0};
  for (uint32_t k = 0u; k < bound_bits; ++k) {
    const F128 ck = fold_state[kStateChallengesOffset + lane_start + k];
    const uint64_t bit = (idx >> k) & 1ull;
    acc = f128_mul(acc, f128_add(ck, F128{1ull ^ bit, 0}), zero);
  }
  return acc;
}

BJC_CP_INLINE void tile_advance(F128* fold_state, F128 challenge, uint64_t zero = 0) {
  const uint64_t L = fold_state[kStateTileMetaOffset].lo;
  if (L == 0ull) {
    fold_state[kStateTileBOffset] = {0, 0};
    return;
  }
  const F128 b = fold_state[kStateTileBOffset];
  if ((L & 1ull) != 0ull) {
    fold_state[kStateTileMetaOffset].lo = (L + 1ull) >> 1;
    fold_state[kStateTileBOffset] = f128_mul(b, f128_add(F128{1, 0}, challenge), zero);
  } else {
    fold_state[kStateTileMetaOffset].lo = L >> 1;
    fold_state[kStateTileBOffset] =
        f128_add(F128{1, 0}, f128_mul(challenge, f128_add(F128{1, 0}, b), zero));
  }
}

BJC_CP_INLINE F128 tile_eval(const F128* fold_state, uint64_t row) {
  const uint64_t L = fold_state[kStateTileMetaOffset].lo;
  if (L == 0ull || row >= L) return {0, 0};
  if (row + 1ull < L) return {1, 0};
  return fold_state[kStateTileBOffset];
}

BJC_CP_INLINE void split_eq_advance(const F128* pub_tables, const uint32_t* meta, F128* fold_state,
                                    uint32_t split_eq_at, uint32_t split_eq_count,
                                    uint32_t record_round, F128 challenge, uint64_t zero = 0) {
  const F128 one_plus_c = f128_add(F128{1, 0}, challenge);
  for (uint32_t id = 0u; id < split_eq_count; ++id) {
    const uint32_t u_off = meta[split_eq_at + 2u * id];
    const F128 uk = pub_tables[u_off + record_round];
    const F128 factor = f128_add(one_plus_c, uk);
    fold_state[kStateSplitEqOffset + id] =
        f128_mul(fold_state[kStateSplitEqOffset + id], factor, zero);
  }
}

BJC_CP_INLINE void eq_lane_advance(F128* fold_state, uint32_t round, F128 challenge,
                                   uint64_t zero = 0) {
  fold_state[kStateChallengesOffset + round] = challenge;
  const uint32_t half = 1u << round;
  for (uint32_t j = 0u; j < half; ++j) {
    const F128 lo = fold_state[kStateEqLaneOffset + j];
    const F128 hi = f128_mul(lo, challenge, zero);
    fold_state[kStateEqLaneOffset + j + half] = hi;
    fold_state[kStateEqLaneOffset + j] = f128_add(lo, hi);
  }
}

BJC_CP_INLINE void fold_lane_digit(F128* fold_state, const CompactFoldJob& job, uint32_t digit,
                                   uint32_t round, F128 challenge, uint64_t zero = 0) {
  const uint32_t w_lo = job.lane_end - job.lane_start;
  const uint32_t init_stride = 1u << w_lo;
  const uint32_t new_stride = 1u << (job.lane_end - round - 1u);
  F128* base = fold_state + job.state_offset + uint64_t(digit) * init_stride;
  for (uint32_t l = 0u; l < new_stride; ++l) {
    base[l] = fold_pair(base[2u * l], base[2u * l + 1u], challenge, zero);
  }
}

BJC_CP_INLINE F128 witness_tail(const CompactColDesc& col, const F128* pub_tables,
                                const uint32_t* meta, const F128* fold_state) {
  if (col.kind == kFactorDictPtr) {
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    return (le > ls) ? fold_state[col.data_offset] : pub_tables[col.data_offset];
  }
  if (col.kind == kFactorMultiPtr) {
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    if (le == ls && col.aux1 != kCompactNone) {
      return pub_tables[col.aux1];
    }
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    F128 acc{0, 0};
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = meta[col.data_offset + 2u * c];
      const uint32_t off = meta[col.data_offset + 2u * c + 1u];
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      acc = f128_add(acc, in_state ? fold_state[off] : pub_tables[off]);
    }
    return acc;
  }
  return {0, 0};
}

BJC_CP_INLINE uint64_t extract_word(const PortSourceDesc& s, const CompactColDesc& col,
                                    uint32_t g, uint32_t lane, bool* bad) {
  const uint32_t kind = (col.lane_window >> 16) & 0xffu;
  const uint32_t first = col.lane_window >> 24;
  if (lane >= col.aux1) return 0ull;
  const uint32_t idx = first + lane;
  if ((kind != kWordIncrement && kind != kWordDelta) ||
      (kind == kWordDelta && (s.header_kind != kHeaderKey64 || col.aux1 != 2u)) ||
      s.words == nullptr || idx >= s.word_count || s.word_offset >= s.word_stride ||
      idx >= s.word_stride - s.word_offset) {
    *bad = true;
    return 0ull;
  }
  return s.words[uint64_t(g) * s.word_stride + s.word_offset + idx];
}

// RankWindow = [start, end, coefficient offset, point length]. Restrict before
// folding: the MLE of the restricted equality is not the product of two MLEs.
// When `col.aux2 != 0`, `JointTile` uses precomputed split-eq tables (`lo` at `data_offset`,
// `hi` at `aux1`, `half = col.aux2 >> 1`, `live = col.aux3`).
BJC_CP_INLINE F128 rank_weight(const CompactColDesc& col, const uint32_t* meta,
                               const F128* tables, uint32_t g, bool* bad, uint64_t zero) {
  if (col.aux2 != 0u) {
    if (tables == nullptr) {
      *bad = true;
      return {0, 0};
    }
    const uint32_t half = col.aux2 >> 1;
    if (half > kCompactMaxRecordBits) {
      *bad = true;
      return {0, 0};
    }
    if (g >= col.aux3) return {0, 0};
    const uint64_t lo_idx = (half == 0u) ? 0ull : (uint64_t(g) & ((1ull << half) - 1ull));
    const uint64_t hi_idx = uint64_t(g) >> half;
    return f128_mul(cp_ldg_f128(tables + col.data_offset + lo_idx),
                    cp_ldg_f128(tables + col.aux1 + hi_idx), zero);
  }
  if (col.aux1 == 0u) return {0, 0};
  if (tables == nullptr) {
    *bad = true;
    return {0, 0};
  }
  uint32_t lo = 0u, hi = col.aux1;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    const uint32_t* w = meta + col.data_offset + 4ull * mid;
    if (g < w[0]) {
      hi = mid;
    } else if (g >= w[1]) {
      lo = mid + 1u;
    } else {
      if (w[3] > kCompactMaxRecordBits) {
        *bad = true;
        return {0, 0};
      }
      const uint32_t local = g - w[0];
      const F128* point = tables + w[2];
      F128 value = point[0];
      for (uint32_t bit = 0u; bit < w[3]; ++bit) {
        const F128 digit{1u ^ ((local >> bit) & 1u), 0};
        value = f128_mul(value, f128_add(point[1u + bit], digit), zero);
      }
      return value;
    }
  }
  return {0, 0};
}

// Evaluates a lane-table (`ConstLane` / `DictPtr` / `MultiPtr` chunk) at a lane round `r < nu`.
// Returns true iff the value varies in x_r (both lo_out and hi_out populated);
// returns false iff constant in x_r (only lo_out populated).
BJC_CP_INLINE bool eval_lane_table_pair(const F128* table_base, uint32_t ls, uint32_t le,
                                        uint32_t round, uint32_t lane_hi, F128* lo_out,
                                        F128* hi_out) {
  if (round >= le) {
    *lo_out = table_base[0];
    return false;
  }
  if (round < ls) {
    const uint32_t w_lo = le - ls;
    const uint32_t idx = (lane_hi >> (ls - round - 1u)) & ((1u << w_lo) - 1u);
    *lo_out = table_base[idx];
    return false;
  }
  const uint32_t rem = le - round - 1u;
  const uint32_t base_idx = (lane_hi & ((1u << rem) - 1u)) << 1;
  *lo_out = table_base[base_idx];
  *hi_out = table_base[base_idx | 1u];
  return true;
}

// Evaluates a witness or pushed column at record `g` after all `lane_bits` lane variables are
// bound (used on record rounds k = 0, 1 and in `port_materialize_fold2`).
BJC_CP_INLINE F128 eval_bound_record_col(const PortSourceDesc& s, const CompactColDesc& col,
                                         const F128* pub_tables, const uint32_t* meta,
                                         const F128* fold_state, const F128* word_lut, uint32_t g,
                                         const DecodedRecord* cached_rec, bool* bad,
                                         uint64_t zero = 0) {
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  const uint32_t w_lo = le - ls;
  if (col.kind == kFactorPushed) {
    const uint32_t port = (col.lane_window >> 16) & 0xffu;
    const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
    const uint32_t width = 1u << w_lo;
    F128 acc{0, 0};
    for (uint32_t idx = 0u; idx < width; ++idx) {
      const F128 v = eval_pushed_raw(s, port, is_output, idx << ls, g, bad, zero);
      if ((v.lo | v.hi) != 0ull) {
        const F128 w = eq_lane_weight(fold_state, ls, w_lo, s.lane_bits, idx, zero);
        acc = f128_add(acc, f128_mul(w, v, zero));
      }
    }
    return acc;
  }
  if (g >= s.live) {
    return witness_tail(col, pub_tables, meta, fold_state);
  }
  if (col.kind == kFactorRankWeight) {
    return rank_weight(col, meta, pub_tables, g, bad, zero);
  }
  DecodedRecord local_rec{};
  const DecodedRecord* rec = cached_rec;
  if (rec == nullptr) {
    if (!decode_record(s, g, &local_rec)) {
      *bad = true;
      return {0, 0};
    }
    rec = &local_rec;
  }
  if (col.kind == kFactorDictPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t shift = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = record_pointer(*rec, ptr_kind, s.ports, bad);
    const uint32_t digit = (ptr >> shift) & col.aux1;
    const uint32_t stride = 1u << w_lo;
    return (w_lo > 0u) ? fold_state[col.data_offset + uint64_t(digit) * stride]
                       : pub_tables[col.data_offset + digit];
  }
  if (col.kind == kFactorMultiPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = record_pointer(*rec, ptr_kind, s.ports, bad);
    const uint32_t stride = 1u << w_lo;
    F128 acc{0, 0};
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = meta[col.data_offset + 2u * c];
      const uint32_t off = meta[col.data_offset + 2u * c + 1u];
      const uint32_t shift = sm & 0xffu;
      const uint32_t mask = (sm >> 8) & 0xffu;
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      const uint32_t digit = (ptr >> shift) & mask;
      const F128 v =
          in_state ? fold_state[off + uint64_t(digit) * stride] : pub_tables[off + digit];
      acc = f128_add(acc, v);
    }
    return acc;
  }
  if (col.kind == kFactorFlag) {
    const uint32_t flag_idx = (col.lane_window >> 16) & 0xffffu;
    return rec->local_flavour == flag_idx ? F128{1, 0} : F128{0, 0};
  }
  if (col.kind == kFactorWord) {
    if (word_lut == nullptr) {
      *bad = true;
      return {0, 0};
    }
    const uint32_t width = 1u << w_lo;
    F128 acc{0, 0};
    for (uint32_t idx = 0u; idx < width; ++idx) {
      const uint64_t w = extract_word(s, col, g, idx << ls, bad);
      if (w == 0ull) continue;
      const F128 lifted = lift_word_nibble(word_lut, w);
      const F128 eq_w = eq_lane_weight(fold_state, ls, w_lo, s.lane_bits, idx, zero);
      acc = f128_add(acc, f128_mul(eq_w, lifted, zero));
    }
    return acc;
  }
  *bad = true;
  return {0, 0};
}

// Evaluates `(lo, hi)` endpoints of `col` on a lane round (`a.round < a.source.lane_bits`).
BJC_CP_INLINE bool eval_col_endpoints_lane(const CompactFamilyRoundArgs& a,
                                           const CompactColDesc& col, const F128* word_lut,
                                           uint64_t pair, const DecodedRecord* pair_recs,
                                           bool* bad, F128* lo_out, F128* hi_out,
                                           uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t r = a.round;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  const uint32_t w_lo = le - ls;

  if (col.kind == kFactorConstOne) {
    *lo_out = {1, 0};
    return false;
  }

  const uint32_t lane_rem = s.lane_bits - 1u - r;
  const uint32_t lane_hi = static_cast<uint32_t>(pair & ((1ull << lane_rem) - 1ull));
  const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);

  if (col.kind == kFactorConstLane) {
    return eval_lane_table_pair(a.fold_state + col.data_offset, ls, le, r, lane_hi, lo_out, hi_out);
  }

  if (col.kind == kFactorSplitEq) {
    const uint32_t half = (col.lane_window >> 24) & 0xffu;
    const F128* lo_pyr = a.pub_tables + col.aux1;
    const F128* hi_pyr = a.pub_tables + col.aux2;
    const uint32_t mask_col_idx = col.aux3;
    const uint64_t lo_idx = (half == 0u) ? 0ull : (uint64_t(g) & ((1ull << half) - 1ull));
    const uint64_t hi_idx = uint64_t(g) >> half;
    const F128 rec_val = f128_mul(lo_pyr[lo_idx], hi_pyr[hi_idx], zero);
    if (mask_col_idx == kCompactNone) {
      *lo_out = rec_val;
      return false;
    }
    if (mask_col_idx >= a.num_cols) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
    const uint32_t mls = mcol.lane_window & 0xffu;
    const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
    F128 mlo{0, 0}, mhi{0, 0};
    const bool varies =
        eval_lane_table_pair(a.fold_state + mcol.data_offset, mls, mle, r, lane_hi, &mlo, &mhi);
    *lo_out = f128_mul(rec_val, mlo, zero);
    if (!varies) return false;
    *hi_out = f128_mul(rec_val, mhi, zero);
    return true;
  }

  if (col.kind == kFactorTile) {
    *lo_out = tile_eval(a.fold_state, g);
    return false;
  }

  if (col.kind == kFactorPushed) {
    if (a.active_bank != nullptr && a.bank_pushed_stride != 0ull) {
      if (pair >= a.bank_pushed_stride / 2ull) {
        *bad = true;
        *lo_out = {0, 0};
        return false;
      }
      const uint64_t off = a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride;
      *lo_out = a.active_bank[off + 2ull * pair];
      *hi_out = a.active_bank[off + 2ull * pair + 1ull];
      return true;
    }
    const uint32_t port = (col.lane_window >> 16) & 0xffu;
    const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
    if (r < ls) {
      const uint32_t idx = (lane_hi >> (ls - r - 1u)) & ((1u << w_lo) - 1u);
      *lo_out = eval_pushed_raw(s, port, is_output, idx << ls, g, bad, zero);
      return false;
    }
    if (r >= le) {
      const uint32_t width = 1u << w_lo;
      F128 acc{0, 0};
      for (uint32_t idx = 0u; idx < width; ++idx) {
        const F128 v = eval_pushed_raw(s, port, is_output, idx << ls, g, bad, zero);
        if ((v.lo | v.hi) != 0ull) {
          const F128 eq_w = eq_lane_weight(a.fold_state, ls, w_lo, r, idx, zero);
          acc = f128_add(acc, f128_mul(eq_w, v, zero));
        }
      }
      *lo_out = acc;
      return false;
    }
    const uint32_t bound_bits = r - ls;
    const uint32_t bound_cnt = 1u << bound_bits;
    const uint32_t rem = le - r - 1u;
    const uint32_t hi_bits_local = lane_hi & ((1u << rem) - 1u);
    F128 acc0{0, 0}, acc1{0, 0};
    for (uint32_t p = 0u; p < bound_cnt; ++p) {
      const uint32_t idx0 = p | ((hi_bits_local << 1) << bound_bits);
      const uint32_t idx1 = p | (((hi_bits_local << 1) | 1u) << bound_bits);
      const F128 v0 = eval_pushed_raw(s, port, is_output, idx0 << ls, g, bad, zero);
      const F128 v1 = eval_pushed_raw(s, port, is_output, idx1 << ls, g, bad, zero);
      if (((v0.lo | v0.hi) | (v1.lo | v1.hi)) != 0ull) {
        const F128 eq_w = eq_lane_weight(a.fold_state, ls, bound_bits, r, p, zero);
        if ((v0.lo | v0.hi) != 0ull) acc0 = f128_add(acc0, f128_mul(eq_w, v0, zero));
        if ((v1.lo | v1.hi) != 0ull) acc1 = f128_add(acc1, f128_mul(eq_w, v1, zero));
      }
    }
    *lo_out = acc0;
    *hi_out = acc1;
    return true;
  }

  if (col.kind == kFactorRankWeight) {
    *lo_out = (g < s.live) ? rank_weight(col, a.meta, a.pub_tables, g, bad, zero) : F128{0, 0};
    return false;
  }

  if (col.kind == kFactorDictPtr) {
    const uint32_t stride = 1u << w_lo;
    uint32_t digit = 0u;
    if (g < s.live) {
      const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
      const uint32_t shift = (col.lane_window >> 24) & 0xffu;
      const uint32_t ptr = record_pointer(pair_recs[0], ptr_kind, s.ports, bad);
      digit = (ptr >> shift) & col.aux1;
    }
    if (w_lo == 0u) {
      *lo_out = cp_ldg_f128(a.pub_tables + col.data_offset + digit);
      return false;
    }
    const F128* base = a.fold_state + col.data_offset + uint64_t(digit) * stride;
    return eval_lane_table_pair(base, ls, le, r, lane_hi, lo_out, hi_out);
  }

  if (col.kind == kFactorMultiPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = (g < s.live) ? record_pointer(pair_recs[0], ptr_kind, s.ports, bad) : 0u;
    const uint32_t stride = 1u << w_lo;
    F128 acc0{0, 0}, acc1{0, 0};
    bool varies = false;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = cp_ldg32(a.meta + col.data_offset + 2u * c);
      const uint32_t off = cp_ldg32(a.meta + col.data_offset + 2u * c + 1u);
      const uint32_t shift = sm & 0xffu;
      const uint32_t mask = (sm >> 8) & 0xffu;
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      const uint32_t digit = (ptr >> shift) & mask;
      if (w_lo == 0u) {
        acc0 = f128_add(acc0,
                        in_state ? a.fold_state[off + digit] : cp_ldg_f128(a.pub_tables + off + digit));
      } else {
        const F128* base =
            (in_state ? a.fold_state : a.pub_tables) + off + uint64_t(digit) * stride;
        F128 clo{0, 0}, chi{0, 0};
        varies = eval_lane_table_pair(base, ls, le, r, lane_hi, &clo, &chi);
        acc0 = f128_add(acc0, clo);
        if (varies) acc1 = f128_add(acc1, chi);
      }
    }
    *lo_out = acc0;
    if (!varies) return false;
    *hi_out = acc1;
    return true;
  }

  if (col.kind == kFactorFlag) {
    if (g >= s.live) {
      *lo_out = {0, 0};
      return false;
    }
    const uint32_t flag_idx = (col.lane_window >> 16) & 0xffffu;
    *lo_out = pair_recs[0].local_flavour == flag_idx ? F128{1, 0} : F128{0, 0};
    return false;
  }

  if (col.kind == kFactorWord) {
    if (g >= s.live) {
      *lo_out = {0, 0};
      return false;
    }
    if (word_lut == nullptr) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    if (w_lo == 0u) {
      const uint64_t w = extract_word(s, col, g, 0u, bad);
      *lo_out = lift_word_nibble(word_lut, w);
      return false;
    }
    if (r < ls) {
      const uint32_t idx = (lane_hi >> (ls - r - 1u)) & ((1u << w_lo) - 1u);
      const uint64_t w = extract_word(s, col, g, idx << ls, bad);
      *lo_out = lift_word_nibble(word_lut, w);
      return false;
    }
    if (r >= le) {
      const uint32_t width = 1u << w_lo;
      F128 acc{0, 0};
      for (uint32_t idx = 0u; idx < width; ++idx) {
        const uint64_t w = extract_word(s, col, g, idx << ls, bad);
        if (w == 0ull) continue;
        const F128 eq_w = eq_lane_weight(a.fold_state, ls, w_lo, r, idx, zero);
        acc = f128_add(acc, f128_mul(eq_w, lift_word_nibble(word_lut, w), zero));
      }
      *lo_out = acc;
      return false;
    }
    const uint32_t bound_bits = r - ls;
    const uint32_t bound_cnt = 1u << bound_bits;
    const uint32_t rem = le - r - 1u;
    const uint32_t hi_bits_local = lane_hi & ((1u << rem) - 1u);
    F128 acc0{0, 0}, acc1{0, 0};
    for (uint32_t p = 0u; p < bound_cnt; ++p) {
      const F128 eq_w = eq_lane_weight(a.fold_state, ls, bound_bits, r, p, zero);
      const uint32_t idx0 = p | ((hi_bits_local << 1) << bound_bits);
      const uint32_t idx1 = p | (((hi_bits_local << 1) | 1u) << bound_bits);
      const uint64_t w0 = extract_word(s, col, g, idx0 << ls, bad);
      const uint64_t w1 = extract_word(s, col, g, idx1 << ls, bad);
      if (w0 != 0ull) acc0 = f128_add(acc0, f128_mul(eq_w, lift_word_nibble(word_lut, w0), zero));
      if (w1 != 0ull) acc1 = f128_add(acc1, f128_mul(eq_w, lift_word_nibble(word_lut, w1), zero));
    }
    *lo_out = acc0;
    *hi_out = acc1;
    return true;
  }

  *bad = true;
  *lo_out = {0, 0};
  return false;
}

// Evaluates `(lo, hi)` endpoints of `col` on a record round (`a.round >= a.source.lane_bits`).
// `BankedOnly` omits the `k < 2` raw-record decoding path for banked record tiles.
template <bool BankedOnly = false>
BJC_CP_INLINE bool eval_col_endpoints_record(const CompactFamilyRoundArgs& a,
                                             const CompactColDesc& col, const F128* word_lut,
                                             uint64_t pair, const DecodedRecord* pair_recs,
                                             bool* bad, F128* lo_out, F128* hi_out,
                                             uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t k = a.round - s.lane_bits;

  if (col.kind == kFactorConstOne) {
    *lo_out = {1, 0};
    return false;
  }

  if (col.kind == kFactorConstLane) {
    *lo_out = a.fold_state[col.data_offset];
    return false;
  }

  if (col.kind == kFactorSplitEq) {
    const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
    const uint32_t half = (col.lane_window >> 24) & 0xffu;
    const uint32_t hi_bits = s.record_bits - half;
    const F128* lo_pyr = a.pub_tables + col.aux1;
    const F128* hi_pyr = a.pub_tables + col.aux2;
    const uint32_t mask_col_idx = col.aux3;
    F128 common = a.fold_state[kStateSplitEqOffset + split_id];
    if (mask_col_idx != kCompactNone) {
      if (mask_col_idx >= a.num_cols) {
        *bad = true;
        *lo_out = {0, 0};
        return false;
      }
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
      common = f128_mul(common, a.fold_state[mcol.data_offset], zero);
    }
    if (k < half) {
      const uint32_t lo_rem = half - k;
      const uint32_t lo_level_off = (1u << (half + 1u)) - (1u << (lo_rem + 1u));
      const uint32_t lo_pair_bits = lo_rem - 1u;
      const uint64_t lo_pair_mask = (1ull << lo_pair_bits) - 1ull;
      const uint64_t lo_pair = pair & lo_pair_mask;
      const uint64_t hi_idx = pair >> lo_pair_bits;
      const F128 scale = f128_mul(common, hi_pyr[hi_idx], zero);
      *lo_out = f128_mul(scale, lo_pyr[lo_level_off + 2ull * lo_pair], zero);
      *hi_out = f128_mul(scale, lo_pyr[lo_level_off + 2ull * lo_pair + 1ull], zero);
      return true;
    }
    const uint32_t j = k - half;
    const uint32_t hi_rem = hi_bits - j;
    const uint32_t hi_level_off = (1u << (hi_bits + 1u)) - (1u << (hi_rem + 1u));
    *lo_out = f128_mul(common, hi_pyr[hi_level_off + 2ull * pair], zero);
    *hi_out = f128_mul(common, hi_pyr[hi_level_off + 2ull * pair + 1ull], zero);
    return true;
  }

  if (col.kind == kFactorTile) {
    *lo_out = tile_eval(a.fold_state, 2ull * pair);
    *hi_out = tile_eval(a.fold_state, 2ull * pair + 1ull);
    return true;
  }

  if (col.kind == kFactorPushed &&
      (BankedOnly || k >= 2u || (a.active_bank != nullptr && a.bank_pushed_stride != 0ull))) {
    if (a.active_bank == nullptr || pair >= a.bank_pushed_stride / 2ull) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    const uint64_t off = a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride;
    *lo_out = a.active_bank[off + 2ull * pair];
    *hi_out = a.active_bank[off + 2ull * pair + 1ull];
    return true;
  }

  if (BankedOnly || k >= 2u) {
    const uint64_t active_live = active_live_rows(s.live, k);
    const uint64_t row0 = 2ull * pair;
    const uint64_t row1 = row0 + 1ull;
    if (row0 >= active_live) {
      *lo_out = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      return false;
    }
    if (a.active_bank == nullptr) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    const uint64_t col_base = uint64_t(col.bank_col) * a.bank_witness_stride;
    *lo_out = a.active_bank[col_base + row0];
    *hi_out = (row1 < active_live) ? a.active_bank[col_base + row1]
                                   : witness_tail(col, a.pub_tables, a.meta, a.fold_state);
    return true;
  }

  if constexpr (!BankedOnly) {
    const uint32_t base = static_cast<uint32_t>(pair << (k + 1u));
    if (col.kind != kFactorPushed && base >= s.live) {
      *lo_out = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      return false;
    }
    const uint32_t count = (k == 0u) ? 2u : 4u;
    F128 v0{0, 0}, v1{0, 0}, v2{0, 0}, v3{0, 0};
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (uint32_t t = 0u; t < count; ++t) {
      const DecodedRecord* rec_t =
          (pair_recs != nullptr && base + t < s.live) ? &pair_recs[t] : nullptr;
      const F128 v = eval_bound_record_col(s, col, a.pub_tables, a.meta, a.fold_state, word_lut,
                                           base + t, rec_t, bad, zero);
      if (t == 0u) {
        v0 = v;
      } else if (t == 1u) {
        v1 = v;
      } else if (t == 2u) {
        v2 = v;
      } else {
        v3 = v;
      }
    }
    if (k == 0u) {
      *lo_out = v0;
      *hi_out = v1;
    } else {
      const F128 c0 = *a.record_c0;
      *lo_out = fold_pair(v0, v1, c0, zero);
      *hi_out = fold_pair(v2, v3, c0, zero);
    }
    return true;
  } else {
    (void)word_lut;
    (void)pair_recs;
    return false;
  }
}

// Evaluates `(lo, hi)` endpoints of `col` at `(round, pair)` in `port_family_round`.
// Returns true iff `col` varies in x_round (both `lo_out` and `hi_out` valid);
// returns false iff constant in x_round (only `lo_out` valid).
BJC_CP_INLINE bool eval_col_endpoints(const CompactFamilyRoundArgs& a, const CompactColDesc& col,
                                      const F128* word_lut, uint64_t pair,
                                      const DecodedRecord* pair_recs, bool* bad, F128* lo_out,
                                      F128* hi_out, uint64_t zero = 0) {
  if (a.round < a.source.lane_bits) {
    return eval_col_endpoints_lane(a, col, word_lut, pair, pair_recs, bad, lo_out, hi_out, zero);
  }
  return eval_col_endpoints_record(a, col, word_lut, pair, pair_recs, bad, lo_out, hi_out, zero);
}

BJC_CP_INLINE F128 eval_col_sample(const CompactFamilyRoundArgs& a, uint32_t col_idx,
                                   const F128* word_lut, uint64_t pair, uint32_t sample,
                                   const DecodedRecord* pair_recs, bool* bad, uint64_t zero = 0) {
  if (col_idx >= a.num_cols) {
    *bad = true;
    return {0, 0};
  }
  const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
  F128 lo{0, 0}, hi{0, 0};
  const bool varies =
      eval_col_endpoints(a, col, word_lut, pair, pair_recs, bad, &lo, &hi, zero);
  if (!varies) return lo;
  return interp_small_sample(lo, hi, sample, a.max_width);
}

// A lane pair needs one record slot. The first two record rounds need two and four
// slots respectively. Banked rounds never touch pair_recs_out.
BJC_CP_INLINE bool validate_pair_records(const CompactFamilyRoundArgs& a, uint64_t pair,
                                         DecodedRecord* pair_recs_out) {
  const PortSourceDesc& s = a.source;
  if (s.live == 0u) return true;
  if (a.round < s.lane_bits) {
    const uint32_t lane_rem = s.lane_bits - 1u - a.round;
    const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);
    if (g < s.live) {
      return decode_record(s, g, &pair_recs_out[0]);
    }
    return true;
  }
  const uint32_t k = a.round - s.lane_bits;
  if (k == 0u) {
    const uint32_t g0 = static_cast<uint32_t>(2ull * pair);
    if (g0 < s.live && !decode_record(s, g0, &pair_recs_out[0])) return false;
    if (g0 + 1u < s.live && !decode_record(s, g0 + 1u, &pair_recs_out[1])) return false;
    return true;
  }
  if (k == 1u) {
    const uint32_t base = static_cast<uint32_t>(4ull * pair);
    for (uint32_t t = 0u; t < 4u; ++t) {
      if (base + t < s.live && !decode_record(s, base + t, &pair_recs_out[t])) return false;
    }
  }
  return true;
}

// First pair index whose covered records are all padding (>= source.live).
BJC_CP_INLINE uint64_t live_pair_limit(const PortSourceDesc& s, uint32_t round) {
  if (s.live == 0u) return 0ull;
  if (round < s.lane_bits) {
    return uint64_t(s.live) << (s.lane_bits - 1u - round);
  }
  return active_live_rows(s.live, round - s.lane_bits + 1u);
}

BJC_CP_INLINE bool col_is_dead_zero(const CompactFamilyRoundArgs& a, const CompactColDesc& col) {
  if (col.kind == kFactorTile) {
    const uint32_t k = a.round < a.source.lane_bits ? 0u : a.round - a.source.lane_bits;
    return a.fold_state[kStateTileMetaOffset].lo <= active_live_rows(a.source.live, k);
  }
  // Rank windows are restricted before folding. Pushed values and digit-zero
  // dictionaries can still contribute outside the live witness prefix.
  return col.kind == kFactorFlag || col.kind == kFactorWord || col.kind == kFactorRankWeight;
}

BJC_CP_INLINE bool col_may_vary_lane(const CompactFamilyRoundArgs& a, const CompactColDesc& col) {
  const uint32_t r = a.round;
  if (r >= a.source.lane_bits) return true;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  switch (col.kind) {
    case kFactorConstOne:
    case kFactorTile:
    case kFactorFlag:
    case kFactorRankWeight:
      return false;
    case kFactorSplitEq: {
      if (col.aux3 == kCompactNone || col.aux3 >= a.num_cols) return false;
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
      const uint32_t mls = mcol.lane_window & 0xffu;
      const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
      return r >= mls && r < mle;
    }
    default:
      return r >= ls && r < le;
  }
}

// True iff `col` depends only on record index `g` (independent of both `lane_hi` and `x_r`)
// on a lane round `a.round < a.source.lane_bits`.
BJC_CP_INLINE bool col_is_lane_record_const(const CompactFamilyRoundArgs& a,
                                            const CompactColDesc& col) {
  const uint32_t r = a.round;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  switch (col.kind) {
    case kFactorConstOne:
    case kFactorTile:
    case kFactorFlag:
    case kFactorRankWeight:
      return true;
    case kFactorSplitEq: {
      if (col.aux3 == kCompactNone || col.aux3 >= a.num_cols) return true;
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
      const uint32_t mls = mcol.lane_window & 0xffu;
      const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
      return (mle <= mls) || (r >= mle);
    }
    case kFactorPushed:
      if (a.active_bank != nullptr && a.bank_pushed_stride != 0ull) return false;
      return (le <= ls) || (r >= le);
    default:
      return (le <= ls) || (r >= le);
  }
}

// Exact sum_{pair = live_limit}^{2^n - 1} eq(v[0..n-1], pair) in O(n) multiplications.
BJC_CP_INLINE F128 eq_tail_sum(const F128* v, uint32_t n, uint64_t live_limit, uint64_t zero = 0) {
  if (live_limit == 0ull) return {1, 0};
  if (n >= 64u || live_limit >= (1ull << n)) return {0, 0};
  F128 acc{0, 0};
  F128 prefix{1, 0};
  for (uint32_t step = n; step > 0u; --step) {
    const uint32_t b = step - 1u;
    const F128 vb = v[b];
    if (((live_limit >> b) & 1ull) == 0ull) {
      acc = f128_add(acc, f128_mul(prefix, vb, zero));
      prefix = f128_mul(prefix, f128_add(F128{1, 0}, vb), zero);
    } else {
      prefix = f128_mul(prefix, vb, zero);
    }
  }
  return f128_add(acc, prefix);
}

BJC_CP_INLINE bool eval_split_eq_dead_tail(const CompactFamilyRoundArgs& a,
                                           const CompactColDesc& col, uint64_t live_limit,
                                           F128* lo_sum, F128* hi_sum, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  if (col.kind != kFactorSplitEq || col.data_offset == 0u || a.pub_tables == nullptr ||
      a.round < s.lane_bits || a.round >= s.lane_bits + s.record_bits) {
    return false;
  }
  const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
  const uint32_t mask_col_idx = col.aux3;
  F128 common = a.fold_state[kStateSplitEqOffset + split_id];
  if (mask_col_idx != kCompactNone) {
    if (mask_col_idx >= a.num_cols) return false;
    const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
    common = f128_mul(common, a.fold_state[mcol.data_offset], zero);
  }
  const uint32_t k = a.round - s.lane_bits;
  const uint32_t n_rem = s.record_bits - 1u - k;
  const F128* u = a.pub_tables + (col.data_offset - 1u);
  const F128 tail = eq_tail_sum(u + k + 1u, n_rem, live_limit, zero);
  const F128 base = f128_mul(common, tail, zero);
  const F128 uk = u[k];
  *lo_sum = f128_mul(base, f128_add(F128{1, 0}, uk), zero);
  *hi_sum = f128_mul(base, uk, zero);
  return true;
}

BJC_CP_INLINE F128 eval_col_dead_const(const CompactFamilyRoundArgs& a, const CompactColDesc& col,
                                       bool* bad) {
  switch (col.kind) {
    case kFactorConstOne:
      return {1, 0};
    case kFactorConstLane:
      return a.fold_state[col.data_offset];
    case kFactorDictPtr:
    case kFactorMultiPtr:
      return witness_tail(col, a.pub_tables, a.meta, a.fold_state);
    case kFactorFlag:
    case kFactorWord:
    case kFactorRankWeight:
      return {0, 0};
    case kFactorTile:
      if (col_is_dead_zero(a, col)) return {0, 0};
      *bad = true;
      return {0, 0};
    default:
      *bad = true;
      return {0, 0};
  }
}

struct DeadColSampler {
  uint32_t eq_col;

  BJC_CP_INLINE F128 eval(const CompactFamilyRoundArgs& a, uint32_t col_idx, const F128*,
                          uint64_t, uint32_t, const DecodedRecord*, bool* bad,
                          uint64_t) const {
    if (col_idx >= a.num_cols) {
      *bad = true;
      return {0, 0};
    }
    if (col_idx == eq_col) return {1, 0};
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
    return eval_col_dead_const(a, col, bad);
  }
};

// Bitmask of local flavours (0..63) present in the live records covered by `pair`.
// Returns ~0ull when flavours cannot be narrowed (banked rounds or local flavour >= 64).
BJC_CP_INLINE uint64_t pair_flavour_mask(const CompactFamilyRoundArgs& a, uint64_t pair,
                                         const DecodedRecord* recs) {
  const PortSourceDesc& s = a.source;
  if (a.round < s.lane_bits) {
    const uint32_t lane_rem = s.lane_bits - 1u - a.round;
    const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);
    if (g >= s.live) return 0ull;
    return (recs[0].local_flavour < 64u) ? (1ull << recs[0].local_flavour) : ~0ull;
  }
  const uint32_t k = a.round - s.lane_bits;
  if (k > 1u) return ~0ull;
  const uint32_t count = (k == 0u) ? 2u : 4u;
  const uint32_t base = static_cast<uint32_t>(pair << (k + 1u));
  uint64_t mask = 0ull;
  for (uint32_t t = 0u; t < count; ++t) {
    if (base + t < s.live) {
      if (recs[t].local_flavour >= 64u) return ~0ull;
      mask |= 1ull << recs[t].local_flavour;
    }
  }
  return mask;
}

struct DirectColSampler {
  BJC_CP_INLINE F128 eval(const CompactFamilyRoundArgs& a, uint32_t col_idx, const F128* word_lut,
                          uint64_t pair, uint32_t sample, const DecodedRecord* pair_recs, bool* bad,
                          uint64_t zero) const {
    return eval_col_sample(a, col_idx, word_lut, pair, sample, pair_recs, bad, zero);
  }
};

// Executes one member's post-order bytecode program at `(pair, sample)`.
// `SlotFile` provides `F128 get(uint32_t idx)` and `void set(uint32_t idx, F128 v)`.
template <typename SlotFile, typename ColSampler, bool FuseChains = false>
BJC_CP_INLINE F128 eval_member_program_with(const CompactFamilyRoundArgs& a,
                                            const CompactMemberProg& prog, const F128* word_lut,
                                            uint64_t pair, uint32_t sample,
                                            const DecodedRecord* pair_recs, SlotFile& slots,
                                            const ColSampler& col_sampler, bool* bad,
                                            uint64_t zero = 0) {
  if (prog.num_ops == 0u) return {0, 0};
  const uint32_t slot_limit = compact_slot_limit(a.max_slots);
  if (prog.result_slot >= slot_limit) {
    *bad = true;
    return {0, 0};
  }
  for (uint32_t pc = 0u; pc < prog.num_ops; ++pc) {
    const uint32_t w0 = cp_ldg32(a.meta + prog.ops_at + 2u * pc);
    const uint32_t imm = cp_ldg32(a.meta + prog.ops_at + 2u * pc + 1u);
    const uint32_t op = w0 & 0xffu;
    if (op == kOpSkipIfColZero) {
      const uint32_t skip = w0 >> 16;
      if (skip == 0u || skip >= prog.num_ops - pc) {
        *bad = true;
        return {0, 0};
      }
      const F128 col_val =
          col_sampler.eval(a, imm, word_lut, pair, sample, pair_recs, bad, zero);
      if (*bad) return {0, 0};
      if ((col_val.lo | col_val.hi) == 0ull) {
        pc += skip;
      }
      continue;
    }
    const uint32_t dst = (w0 >> 8) & 0xffu;
    const uint32_t src_a = (w0 >> 16) & 0xffu;
    const uint32_t src_b = (w0 >> 24) & 0xffu;
    if (dst >= slot_limit) {
      *bad = true;
      return {0, 0};
    }
    switch (op) {
      case kOpLoadCol:
      case kOpAddCol:
      case kOpMulCol: {
        if (op != kOpLoadCol && src_a >= slot_limit) {
          *bad = true;
          return {0, 0};
        }
        const F128 col_val =
            col_sampler.eval(a, imm, word_lut, pair, sample, pair_recs, bad, zero);
        if (*bad) return {0, 0};
        F128 cur;
        if (op == kOpLoadCol) {
          cur = col_val;
        } else if (op == kOpAddCol) {
          cur = f128_add(slots.get(src_a), col_val);
        } else {
          const F128 lhs = slots.get(src_a);
          cur = ((lhs.lo | lhs.hi) == 0ull || (col_val.lo | col_val.hi) == 0ull)
                    ? F128{0, 0}
                    : f128_mul(lhs, col_val, zero);
        }
        if constexpr (FuseChains) {
          while (pc + 1u < prog.num_ops) {
            const uint32_t nw0 = cp_ldg32(a.meta + prog.ops_at + 2u * (pc + 1u));
            const uint32_t nop = nw0 & 0xffu;
            if (nop != kOpMulCol && nop != kOpAddCol) break;
            const uint32_t ndst = (nw0 >> 8) & 0xffu;
            const uint32_t nsrc_a = (nw0 >> 16) & 0xffu;
            if (ndst != dst || nsrc_a != dst) break;
            ++pc;
            const uint32_t nimm = cp_ldg32(a.meta + prog.ops_at + 2u * pc + 1u);
            const F128 nval =
                col_sampler.eval(a, nimm, word_lut, pair, sample, pair_recs, bad, zero);
            if (*bad) return {0, 0};
            if (nop == kOpAddCol) {
              cur = f128_add(cur, nval);
            } else {
              cur = ((cur.lo | cur.hi) == 0ull || (nval.lo | nval.hi) == 0ull)
                        ? F128{0, 0}
                        : f128_mul(cur, nval, zero);
            }
          }
        }
        slots.set(dst, cur);
        break;
      }
      case kOpLoadConst:
        slots.set(dst, cp_ldg_f128(a.pub_tables + imm));
        break;
      case kOpAdd:
        if (src_a >= slot_limit || src_b >= slot_limit) {
          *bad = true;
          return {0, 0};
        }
        slots.set(dst, f128_add(slots.get(src_a), slots.get(src_b)));
        break;
      case kOpMul: {
        if (src_a >= slot_limit || src_b >= slot_limit) {
          *bad = true;
          return {0, 0};
        }
        const F128 lhs = slots.get(src_a);
        const F128 rhs = slots.get(src_b);
        slots.set(dst, ((lhs.lo | lhs.hi) == 0ull || (rhs.lo | rhs.hi) == 0ull)
                           ? F128{0, 0}
                           : f128_mul(lhs, rhs, zero));
        break;
      }
      case kOpMulConst: {
        if (src_a >= slot_limit) {
          *bad = true;
          return {0, 0};
        }
        const F128 lhs = slots.get(src_a);
        slots.set(dst, (lhs.lo | lhs.hi) == 0ull
                           ? F128{0, 0}
                           : f128_mul(lhs, cp_ldg_f128(a.pub_tables + imm), zero));
        break;
      }
      case kOpFmaConst: {
        if (src_a >= slot_limit) {
          *bad = true;
          return {0, 0};
        }
        const F128 lhs = slots.get(src_a);
        if ((lhs.lo | lhs.hi) != 0ull) {
          slots.set(dst,
                    f128_add(slots.get(dst),
                             f128_mul(lhs, cp_ldg_f128(a.pub_tables + imm), zero)));
        }
        break;
      }
      case kOpGroupFlagsPrefix: {
        const uint32_t count = src_b;
        if (count < 2u || count > kCompactMaxGroupFlags) {
          *bad = true;
          return {0, 0};
        }
        const uint32_t eq_col = cp_ldg32(a.meta + imm);
        const uint32_t coeffs_off = cp_ldg32(a.meta + imm + 1u);
        F128 prefix_sum{0, 0};
        F128 acc{0, 0};
        const uint32_t total_steps = count + (eq_col != kCompactNone ? 1u : 0u);
        for (uint32_t i = 0u; i < total_steps; ++i) {
          const uint32_t cidx = (i < count) ? cp_ldg32(a.meta + imm + 2u + i) : eq_col;
          const F128 fi =
              col_sampler.eval(a, cidx, word_lut, pair, sample, pair_recs, bad, zero);
          if (*bad) return {0, 0};
          if (i == 0u) {
            prefix_sum = fi;
          } else if (i < count) {
            if ((fi.lo | fi.hi) != 0ull) {
              if ((prefix_sum.lo | prefix_sum.hi) != 0ull) {
                const F128 prod = f128_mul(fi, prefix_sum, zero);
                acc = f128_add(acc, f128_mul(cp_ldg_f128(a.pub_tables + coeffs_off + i - 1u), prod,
                                             zero));
              }
              prefix_sum = f128_add(prefix_sum, fi);
            }
          } else {
            acc = f128_mul(fi, acc, zero);
          }
        }
        slots.set(dst, acc);
        break;
      }
      case kOpLoadOne:
        slots.set(dst, F128{1, 0});
        break;
      default:
        *bad = true;
        return {0, 0};
    }
    if (*bad) return {0, 0};
  }
  return slots.get(prog.result_slot);
}

// Fast-path bytecode interpreter when prologue verified the program, every active column fits
// in the warp shared cache, and no column evaluation faulted (`!warp_has_bad`).
template <typename SlotFile, typename FastColSampler>
BJC_CP_INLINE F128 eval_member_program_cached(const uint32_t* meta, const F128* pub_tables,
                                              const CompactMemberProg& prog, uint32_t sample,
                                              SlotFile& slots, const FastColSampler& col_sampler,
                                              uint64_t zero, const uint32_t* words) {
  if (prog.num_ops == 0u) return {0, 0};
  // A staged instruction may live in shared memory. Group payloads stay in meta.
  for (uint32_t pc = 0u; pc < prog.num_ops; ++pc) {
    const uint32_t w0 = words[2u * pc];
    const uint32_t imm = words[2u * pc + 1u];
    const uint32_t op = w0 & 0xffu;
    if (op == kOpSkipIfColZero) {
      const F128 col_val = col_sampler.eval(imm, sample);
      if ((col_val.lo | col_val.hi) == 0ull) {
        pc += (w0 >> 16);
      }
      continue;
    }
    const uint32_t dst = (w0 >> 8) & 0xffu;
    const uint32_t src_a = (w0 >> 16) & 0xffu;
    const uint32_t src_b = (w0 >> 24) & 0xffu;
    switch (op) {
      case kOpLoadCol:
      case kOpAddCol:
      case kOpMulCol: {
        F128 cur{0, 0};
        if (op == kOpLoadCol) {
          cur = col_sampler.eval(imm, sample);
        } else if (op == kOpAddCol) {
          cur = f128_add(slots.get(src_a), col_sampler.eval(imm, sample));
        } else {
          const F128 lhs = slots.get(src_a);
          if ((lhs.lo | lhs.hi) != 0ull) {
            const F128 col_val = col_sampler.eval(imm, sample);
            if ((col_val.lo | col_val.hi) != 0ull) {
              cur = f128_mul(lhs, col_val, zero);
            }
          }
        }
        while (pc + 1u < prog.num_ops) {
          const uint32_t nw0 = words[2u * (pc + 1u)];
          const uint32_t nop = nw0 & 0xffu;
          const uint32_t ndst = (nw0 >> 8) & 0xffu;
          const uint32_t nsrc_a = (nw0 >> 16) & 0xffu;
          if (nop != kOpMulCol && nop != kOpAddCol) break;
          if (ndst != dst || nsrc_a != dst) break;
          ++pc;
          if (nop == kOpAddCol) {
            const uint32_t nimm = words[2u * pc + 1u];
            cur = f128_add(cur, col_sampler.eval(nimm, sample));
          } else if ((cur.lo | cur.hi) != 0ull) {
            const uint32_t nimm = words[2u * pc + 1u];
            const F128 nval = col_sampler.eval(nimm, sample);
            cur = ((nval.lo | nval.hi) == 0ull) ? F128{0, 0} : f128_mul(cur, nval, zero);
          }
        }
        slots.set(dst, cur);
        break;
      }
      case kOpLoadConst:
        slots.set(dst, cp_ldg_f128(pub_tables + imm));
        break;
      case kOpAdd:
        slots.set(dst, f128_add(slots.get(src_a), slots.get(src_b)));
        break;
      case kOpMul: {
        const F128 lhs = slots.get(src_a);
        if ((lhs.lo | lhs.hi) == 0ull) {
          slots.set(dst, {0, 0});
        } else {
          const F128 rhs = slots.get(src_b);
          slots.set(dst, ((rhs.lo | rhs.hi) == 0ull) ? F128{0, 0} : f128_mul(lhs, rhs, zero));
        }
        break;
      }
      case kOpMulConst: {
        const F128 lhs = slots.get(src_a);
        slots.set(dst, (lhs.lo | lhs.hi) == 0ull
                           ? F128{0, 0}
                           : f128_mul(lhs, cp_ldg_f128(pub_tables + imm), zero));
        break;
      }
      case kOpFmaConst: {
        const F128 lhs = slots.get(src_a);
        if ((lhs.lo | lhs.hi) != 0ull) {
          slots.set(dst,
                    f128_add(slots.get(dst),
                             f128_mul(lhs, cp_ldg_f128(pub_tables + imm), zero)));
        }
        break;
      }
      case kOpGroupFlagsPrefix: {
        const uint32_t count = src_b;
        const uint32_t eq_col = cp_ldg32(meta + imm);
        const uint32_t coeffs_off = cp_ldg32(meta + imm + 1u);
        F128 prefix_sum{0, 0};
        F128 acc{0, 0};
        const uint32_t total_steps = count + (eq_col != kCompactNone ? 1u : 0u);
        for (uint32_t i = 0u; i < total_steps; ++i) {
          const uint32_t cidx = (i < count) ? cp_ldg32(meta + imm + 2u + i) : eq_col;
          const F128 fi = col_sampler.eval(cidx, sample);
          if (i == 0u) {
            prefix_sum = fi;
          } else if (i < count) {
            if ((fi.lo | fi.hi) != 0ull) {
              if ((prefix_sum.lo | prefix_sum.hi) != 0ull) {
                const F128 prod = f128_mul(fi, prefix_sum, zero);
                acc = f128_add(acc, f128_mul(cp_ldg_f128(pub_tables + coeffs_off + i - 1u), prod,
                                             zero));
              }
              prefix_sum = f128_add(prefix_sum, fi);
            }
          } else {
            acc = f128_mul(fi, acc, zero);
          }
        }
        slots.set(dst, acc);
        break;
      }
      case kOpLoadOne:
        slots.set(dst, F128{1, 0});
        break;
      default:
        break;
    }
  }
  return slots.get(prog.result_slot);
}

template <typename SlotFile>
BJC_CP_INLINE F128 eval_member_program(const CompactFamilyRoundArgs& a,
                                       const CompactMemberProg& prog, const F128* word_lut,
                                       uint64_t pair, uint32_t sample,
                                       const DecodedRecord* pair_recs, SlotFile& slots, bool* bad,
                                       uint64_t zero = 0) {
  const DirectColSampler sampler{};
  return eval_member_program_with(a, prog, word_lut, pair, sample, pair_recs, slots, sampler, bad,
                                  zero);
}

BJC_CP_INLINE bool valid_bank_column(const CompactColDesc& col, uint32_t index, bool pushed) {
  return col.bank_col == index && (col.kind == kFactorPushed) == pushed &&
         (pushed || (col.kind >= kFactorDictPtr && col.kind <= kFactorRankWeight));
}

BJC_CP_INLINE bool materialize_src_pushed_valid(const CompactMaterializeFold2Args& a,
                                                uint64_t pushed_rows) {
  if (a.src_pushed_bank == nullptr || a.num_pushed_cols == 0u) return true;
  return a.src_pushed_bank != a.dst_bank &&
         (a.src_pushed_steps == 1u || a.src_pushed_steps == 2u) &&
         a.src_pushed_steps <= a.fold_steps &&
         a.src_pushed_stride >= (pushed_rows << a.src_pushed_steps);
}

BJC_CP_INLINE F128 eval_materialize_pushed_from_bank(const CompactMaterializeFold2Args& a,
                                                     const CompactColDesc& col, uint64_t j,
                                                     F128 w00, F128 w10, F128 w01, F128 w11,
                                                     F128 c0, F128 c1, uint64_t zero = 0) {
  const uint64_t sbase = uint64_t(col.bank_col) * a.src_pushed_stride;
  if (a.src_pushed_steps == 1u) {
    const F128 ch = (a.fold_steps == 1u) ? c0 : c1;
    return fold_pair(a.src_pushed_bank[sbase + 2ull * j],
                     a.src_pushed_bank[sbase + 2ull * j + 1ull], ch, zero);
  }
  const uint64_t o = sbase + 4ull * j;
  const F128 p0 = f128_add(f128_mul(w00, a.src_pushed_bank[o], zero),
                           f128_mul(w10, a.src_pushed_bank[o + 1ull], zero));
  const F128 p1 = f128_add(f128_mul(w01, a.src_pushed_bank[o + 2ull], zero),
                           f128_mul(w11, a.src_pushed_bank[o + 3ull], zero));
  return f128_add(p0, p1);
}

BJC_CP_INLINE bool pushed_prebank_valid(const CompactPushedPrebankArgs& a, uint64_t* dst_rows_out) {
  const PortSourceDesc& s = a.source;
  if (!source_dims_valid(s) || a.meta == nullptr || a.is_fold > 1u) return false;
  if (a.num_pushed_cols == 0u) {
    *dst_rows_out = 0ull;
    return true;
  }
  if (a.dst_bank == nullptr) return false;
  if (a.is_fold == 0u) {
    if (a.round > s.lane_bits || a.fold_state == nullptr || s.prefix == nullptr ||
        s.prefix_slot >= s.prefix_fields) {
      return false;
    }
    const uint64_t dst_rows = 1ull << (s.lane_bits + s.record_bits - a.round);
    if (a.dst_stride < dst_rows) return false;
    *dst_rows_out = dst_rows;
    return true;
  }
  if (a.round >= s.lane_bits + s.record_bits || a.src_bank == nullptr ||
      a.src_bank == a.dst_bank || a.challenge == nullptr) {
    return false;
  }
  const uint64_t dst_rows = 1ull << (s.lane_bits + s.record_bits - 1u - a.round);
  if (a.src_stride < 2ull * dst_rows || a.dst_stride < dst_rows) return false;
  *dst_rows_out = dst_rows;
  return true;
}

BJC_CP_INLINE F128 eval_pushed_prebank_init(const CompactPushedPrebankArgs& a,
                                            const CompactColDesc& col, uint64_t j, bool* bad,
                                            uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t port = (col.lane_window >> 16) & 0xffu;
  const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
  const uint32_t rem_lane = s.lane_bits - a.round;
  const uint32_t lane_hi = static_cast<uint32_t>(j & ((1ull << rem_lane) - 1ull));
  const uint32_t g = static_cast<uint32_t>(j >> rem_lane);
  if (a.round == 0u) {
    return eval_pushed_raw(s, port, is_output, lane_hi, g, bad, zero);
  }
  const uint32_t bound_cnt = 1u << a.round;
  F128 acc{0, 0};
  for (uint32_t q = 0u; q < bound_cnt; ++q) {
    const uint32_t lane = q | (lane_hi << a.round);
    const F128 v = eval_pushed_raw(s, port, is_output, lane, g, bad, zero);
    if ((v.lo | v.hi) != 0ull) {
      const F128 w = a.fold_state[kStateEqLaneOffset + q];
      acc = f128_add(acc, f128_mul(w, v, zero));
    }
  }
  return acc;
}

// Evaluates one column row in `port_materialize_fold2` (`fold_steps` in {0, 1, 2}),
// reusing pre-decoded records when `cached_recs != nullptr`.
BJC_CP_INLINE F128 eval_materialize_row_cached(const CompactMaterializeFold2Args& a,
                                               const CompactColDesc& col, const F128* word_lut,
                                               uint64_t j, const DecodedRecord* cached_recs,
                                               F128 w00, F128 w10, F128 w01, F128 w11, F128 c0,
                                               bool* bad, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t count = 1u << a.fold_steps;
  const uint32_t base = static_cast<uint32_t>(j << a.fold_steps);
  F128 acc{0, 0};
  F128 v0{0, 0};
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (uint32_t t = 0u; t < count; ++t) {
    const DecodedRecord* rec_t =
        (cached_recs != nullptr && base + t < s.live) ? &cached_recs[t] : nullptr;
    const F128 v = eval_bound_record_col(s, col, a.pub_tables, a.meta, a.fold_state, word_lut,
                                         base + t, rec_t, bad, zero);
    if (a.fold_steps == 0u) {
      acc = v;
    } else if (a.fold_steps == 1u) {
      if (t == 0u) {
        v0 = v;
      } else {
        acc = fold_pair(v0, v, c0, zero);
      }
    } else {
      const F128 w = (t == 0u) ? w00 : (t == 1u ? w10 : (t == 2u ? w01 : w11));
      acc = f128_add(acc, f128_mul(w, v, zero));
    }
  }
  return acc;
}

BJC_CP_INLINE F128 eval_materialize_row(const CompactMaterializeFold2Args& a,
                                        const CompactColDesc& col, const F128* word_lut, uint64_t j,
                                        F128 w00, F128 w10, F128 w01, F128 w11, F128 c0, bool* bad,
                                        uint64_t zero = 0) {
  return eval_materialize_row_cached(a, col, word_lut, j, nullptr, w00, w10, w01, w11, c0, bad,
                                     zero);
}

// Evaluates one sender endpoint field at `(l*, g*)` in `port_sender_endpoint`.
BJC_CP_INLINE F128 eval_sender_field(const CompactSenderEndpointArgs& a, uint32_t field_idx,
                                     bool* bad, uint64_t zero = 0) {
  const uint32_t col_idx = a.meta[a.fields_at + 2u * field_idx];
  const uint32_t const_off = a.meta[a.fields_at + 2u * field_idx + 1u];
  if (col_idx >= a.num_cols) {
    *bad = true;
    return {0, 0};
  }
  const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
  F128 val{0, 0};
  switch (col.kind) {
    case kFactorConstOne:
      val = {1, 0};
      break;
    case kFactorConstLane:
      val = a.fold_state[col.data_offset];
      break;
    case kFactorSplitEq: {
      const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
      val = a.fold_state[kStateSplitEqOffset + split_id];
      if (col.aux3 != kCompactNone) {
        if (col.aux3 >= a.num_cols) {
          *bad = true;
          return {0, 0};
        }
        const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
        val = f128_mul(val, a.fold_state[mcol.data_offset], zero);
      }
      break;
    }
    case kFactorTile:
      val = (a.live == 0u) ? F128{0, 0} : a.fold_state[kStateTileBOffset];
      break;
    case kFactorPushed:
      if (a.final_bank == nullptr) {
        *bad = true;
        return {0, 0};
      }
      val = a.final_bank[a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride];
      break;
    case kFactorRankWeight:
    case kFactorDictPtr:
    case kFactorMultiPtr:
    case kFactorFlag:
    case kFactorWord:
      if (a.live == 0u) {
        val = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      } else {
        if (a.final_bank == nullptr) {
          *bad = true;
          return {0, 0};
        }
        val = a.final_bank[uint64_t(col.bank_col) * a.bank_witness_stride];
      }
      break;
    default:
      *bad = true;
      return {0, 0};
  }
  if (const_off != kCompactNone) {
    if (a.pub_tables == nullptr) {
      *bad = true;
      return {0, 0};
    }
    const uint32_t lanes = 1u << a.lane_bits;
    for (uint32_t l = 0u; l < lanes; ++l) {
      val = f128_add(val, f128_mul(a.fold_state[kStateEqLaneOffset + l],
                                   a.pub_tables[const_off + l], zero));
    }
  }
  return val;
}

}  // namespace compact_ports
}  // namespace bjc

#undef BJC_CP_INLINE
