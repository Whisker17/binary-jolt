// CUDA device kernels and launchers for the compact port kernels.
// All arithmetic is shared with C++17 host mirrors through `compact_ports.cuh`.

#include "../launch.cuh"
#include "compact_ports.cuh"
#include <type_traits>

namespace bjg {
namespace compact_ports {

using namespace bjc::compact_ports;

constexpr unsigned kWarpSize = 32;
static_assert(kCompactPortStride == kWarpSize);
constexpr uint32_t kCachedCols = 128;
constexpr uint32_t kFullCachedCols = 192;
constexpr uint32_t kLaneCachedCols = 112;
constexpr uint32_t kLaneVaryCols = 24;
constexpr uint32_t kLaneBadWords = (kLaneCachedCols + 31u) / 32u;
constexpr uint32_t kRemapWords = kCompactRemapCols / kWarpSize;
constexpr uint32_t kGateWords = kCompactRemapCols / sizeof(uint32_t);
constexpr uint8_t kUncachedSlot = 0xffu;
constexpr uint8_t kUnusedFlavour = 0xfeu;
constexpr uint8_t kUncondFlavour = 0xffu;
constexpr uint8_t kMaxSkipFlavours = 64u;
constexpr uint8_t kDeadZero = 0u;
constexpr uint8_t kDeadConst = 1u;
constexpr uint8_t kDeadLin = 2u;
constexpr uint8_t kDeadOther = 3u;
constexpr uint8_t kInvalidColumn = 4u;
constexpr uint32_t kRoundStaticBytes = 1024u;
constexpr uint32_t kMaxRoundDynSmem = 48u * 1024u - kRoundStaticBytes;
constexpr uint32_t kLane16StageExtraOps = 128u;
// Raw cached columns are below kCompactRemapCols; private staged ops carry direct cache offsets.
constexpr uint32_t kDirectColumn = 1u << 31;
constexpr uint32_t kRecordConstant = 1u << 30;
constexpr unsigned kZeroOps = 1024u;
constexpr uint32_t kZeroGate = 1u << 31;
constexpr uint32_t kZeroSkip = 1u << 30;

static_assert(kCompactHotSlots == 8 && kCompactMaxSlots == 24 && kCompactMaxSlots <= 32u);
static_assert(kCachedCols == 128 && kLaneCachedCols == 112 && kLaneVaryCols == 24 &&
              kLaneBadWords == 4);
static_assert(kCompactRemapCols == 256 && kRemapWords == 8 && kGateWords == 64);
static_assert(kCompactRemapCols <= kCompactActiveColsMask);
static_assert(kCachedCols < kFullCachedCols && kFullCachedCols <= kUncachedSlot);
static_assert((kDirectColumn & 0x00ffffffu) == 0u && (kRecordConstant & 0x00ffffffu) == 0u &&
              kDirectColumn != kRecordConstant);
static_assert(sizeof(bjg::F128) == 16 && alignof(bjg::F128) == 16);
static_assert(sizeof(DecodedRecord) == 20 && alignof(DecodedRecord) == 4);

// Lane tiles share record-constant columns. Record tiles pack multiple pairs per
// warp when the evaluated width fits and keep wide bytecode slots thread-local.
template <bool IsLane, unsigned SubWidth, unsigned Warps, unsigned MaxMembers, bool RegAcc,
          bool HasCold, unsigned MinBlocks>
struct RoundTile {
  static constexpr bool is_lane = IsLane;
  static constexpr unsigned samples = SubWidth;
  static constexpr unsigned pairs = kWarpSize / SubWidth;
  static constexpr unsigned lane_pair_bits = 3u;
  static constexpr unsigned warps = Warps;
  static constexpr unsigned threads = warps * kWarpSize;
  static constexpr unsigned records = IsLane ? 1u : 4u;
  static constexpr unsigned max_members = MaxMembers;
  static constexpr uint32_t max_cached_cols = IsLane ? kLaneCachedCols : kCachedCols;
  static constexpr uint32_t smem_limit = kMaxRoundDynSmem;
  static constexpr uint32_t stage_ops = kCompactStageOps;
  static constexpr bool reg_acc = IsLane || RegAcc;
  static constexpr bool has_cold = HasCold;
  static constexpr bool local_slots = IsLane || (HasCold && SubWidth >= 16u);
  static constexpr bool short_record = false;
  static constexpr bool banked_zero = false;
  static constexpr bool mixed_widths = false;
  static constexpr unsigned min_blocks_per_sm = MinBlocks;
  static constexpr uint32_t max_eval_x = (SubWidth == 32u) ? 32u : (SubWidth + 1u);

  static_assert(Warps == 1u || Warps == 2u || Warps == 4u);
  static_assert(SubWidth == 4u || SubWidth == 8u || SubWidth == 16u || SubWidth == 32u);
  static_assert(samples * pairs == kWarpSize);
  static_assert(!IsLane || (SubWidth == kCompactLaneSamples && RegAcc &&
                            pairs == (1u << lane_pair_bits)));
  static_assert(max_members <= kCompactMaxFusedMembers);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    const bool skip_one = compact_skip_sample_one(a.max_active_cols);
    const uint32_t eval_max = compact_eval_width(a.max_width, skip_one);
    return (!IsLane || a.round < a.source.lane_bits) && eval_max <= samples &&
           a.num_members <= max_members &&
           (HasCold || (a.max_slots != 0u && a.max_slots <= kCompactHotSlots));
  }
};

template <unsigned Warps, bool HasCold, unsigned MinBlocks>
using LaneTile = RoundTile<true, kCompactLaneSamples, Warps, kCompactLaneMembers, true, HasCold,
                           MinBlocks>;
using LaneTileHot4W = LaneTile<4, false, 2>;
using LaneTileHot2W = LaneTile<2, false, 4>;
using LaneTileCold4W = LaneTile<4, true, 2>;
using LaneTileCold2W = LaneTile<2, true, 2>;
using LaneTileCold1W = LaneTile<1, true, 3>;
using RecTile4Hot = RoundTile<false, 4, 2, 8, true, false, 4>;
using RecTile4Cold = RoundTile<false, 4, 2, kCompactMaxFusedMembers, false, true, 2>;
using RecTile8Hot = RoundTile<false, 8, 2, 8, true, false, 4>;
using RecTile8Cold = RoundTile<false, 8, 2, kCompactMaxFusedMembers, false, true, 2>;
using RecTile16Hot4W = RoundTile<false, 16, 4, 4, true, false, 2>;
using RecTile16Hot = RoundTile<false, 16, 2, 8, true, false, 4>;
using RecTile16Reg4Cold4W = RoundTile<false, 16, 4, 4, true, true, 2>;
using RecTile16Cold = RoundTile<false, 16, 2, kCompactMaxFusedMembers, false, true, 2>;
using RecTile32Reg4Hot4W = RoundTile<false, 32, 4, 4, true, false, 2>;
using RecTile32Reg4Cold4W = RoundTile<false, 32, 4, 4, true, true, 2>;
using RecTile32RegHot = RoundTile<false, 32, 2, 8, true, false, 4>;
using RecTile32RegCold = RoundTile<false, 32, 2, 8, true, true, 2>;
using RecTile32MemHot = RoundTile<false, 32, 2, kCompactMaxFusedMembers, false, false, 4>;
using RecTile32MemCold = RoundTile<false, 32, 2, kCompactMaxFusedMembers, false, true, 2>;

struct ShortColumns {
  uint8_t kinds[kCompactRemapCols];
  uint8_t flavours[kCompactRemapCols];
  uint8_t list[kCompactRemapCols];
};

template <typename Owner>
struct ShortRecord : Owner {
  static constexpr bool short_record = true;
  static constexpr uint32_t max_cached_cols =
      Owner::samples == 32u ? kFullCachedCols : Owner::max_cached_cols;
  static constexpr uint32_t smem_limit = kMaxRoundDynSmem - sizeof(ShortColumns);
  static_assert(!Owner::is_lane && Owner::warps == 2u);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    return a.round >= a.source.lane_bits && a.pairs <= kCompactStagePairs && Owner::fits(a);
  }
};

using Rec32ShortHot = ShortRecord<RecTile32RegHot>;
using Rec32Short = ShortRecord<RecTile32RegCold>;

template <typename Owner>
struct BankedZero : ShortRecord<Owner> {
  static constexpr bool banked_zero = true;

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    return a.round >= a.source.lane_bits + 2u && ShortRecord<Owner>::fits(a);
  }
};

using Rec16ZeroHot = BankedZero<RecTile16Hot>;
using Rec16ZeroCold = BankedZero<RecTile16Cold>;
using Rec32ZeroHot = BankedZero<RecTile32RegHot>;
using Rec32Zero = BankedZero<RecTile32RegCold>;

template <typename Owner>
struct MixedWidths : Owner {
  static constexpr bool mixed_widths = true;
  static_assert(!Owner::is_lane && Owner::pairs * Owner::warps == 8u && Owner::reg_acc);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    return a.round >= a.source.lane_bits && a.pairs >= kCompactStagePairs &&
           (a.num_members == 4u || (Owner::warps == 2u && a.num_members == 2u)) && Owner::fits(a);
  }
};

using Rec8Mixed = MixedWidths<RecTile8Hot>;
using Rec16MixedHot = MixedWidths<RecTile16Hot4W>;
using Rec16Mixed = MixedWidths<RecTile16Reg4Cold4W>;

// The second cache holds the third stripe across both interpreter passes.
template <typename Owner>
struct Rec32TriplesTile : Owner {
  static constexpr unsigned pairs = 2u;
  static constexpr unsigned half = kWarpSize / 3u;
  static constexpr unsigned primary = 2u * half;
  static_assert(RecTile16Cold::samples < primary && primary + half <= kWarpSize);
  static_assert(Owner::samples == kWarpSize && Owner::reg_acc &&
                (!Owner::has_cold || Owner::local_slots));

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    const bool skip_one = compact_skip_sample_one(a.max_active_cols);
    const uint32_t width = compact_eval_width(a.max_width, skip_one);
    return a.round >= a.source.lane_bits && a.pairs >= kCompactStagePairs &&
           width > RecTile16Cold::samples && width <= primary && Owner::fits(a);
  }

  // Lanes 20..29 supply samples 0..9 on the first pass and 10..19 on the second.
  __device__ static bjc::F128 fold(bjc::F128 val, unsigned lane, unsigned first) {
    const unsigned src = (primary + lane - first) & (kWarpSize - 1u);
    const bjc::F128 extra{__shfl_sync(0xffffffffu, val.lo, src),
                          __shfl_sync(0xffffffffu, val.hi, src)};
    return lane - first < half ? bjc::f128_add(val, extra) : val;
  }
};

using Rec32TriplesHot = Rec32TriplesTile<RecTile32Reg4Hot4W>;
using Rec32Triples = Rec32TriplesTile<RecTile32Reg4Cold4W>;

struct RoundProgram {
  CompactMemberProg prog;
  const uint32_t* words;
};

struct RoundSmemLayout {
  uint32_t cached_cols;
  uint32_t vary_cols;
  uint32_t lane_dep_cols;
  uint32_t lane_shift;
  uint32_t recs_per_tile;
  uint32_t lo_entries_per_warp;
  uint32_t cold_slots;
  uint32_t word_lut_off;
  uint32_t cold_off;
  uint32_t acc_off;
  uint32_t lo_off;
  uint32_t hi_off;
  uint32_t recs_off;
  uint32_t tag_off;
  uint32_t program_off;
  bool split_warps;
  uint32_t total_bytes;
};

template <typename Tile>
__host__ __device__ __forceinline__ RoundSmemLayout
compute_round_smem_layout(const CompactFamilyRoundArgs& a) {
  const bool has_word_lut =
      !Tile::banked_zero && (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  const uint32_t max_active = a.max_active_cols & kCompactActiveColsMask;
  const uint32_t max_vary_enc = (a.max_active_cols >> kCompactVaryColsShift) & kCompactActiveColsMask;
  const uint32_t max_lane_dep_enc =
      (a.max_active_cols >> kCompactLaneDepColsShift) & kCompactActiveColsMask;
  const uint32_t active = (max_active != 0u && max_active < a.num_cols) ? max_active : a.num_cols;
  const uint32_t cc = (active < Tile::max_cached_cols) ? active : Tile::max_cached_cols;
  uint32_t vc = Tile::is_lane ? ((cc < kLaneVaryCols) ? cc : kLaneVaryCols) : cc;
  uint32_t ld = Tile::is_lane ? cc : 0u;
  uint32_t lane_shift = 0u;
  uint32_t recs_per_tile = Tile::pairs;
  uint32_t lo_entries_per_warp = cc * Tile::pairs;
  if constexpr (Tile::is_lane) {
    if (max_vary_enc != 0u && (max_vary_enc - 1u) < vc) {
      vc = max_vary_enc - 1u;
    }
    if (max_lane_dep_enc != 0u && (max_lane_dep_enc - 1u) < ld) {
      ld = max_lane_dep_enc - 1u;
    }
    const uint32_t lane_rem =
        (a.round < a.source.lane_bits) ? (a.source.lane_bits - 1u - a.round) : 0u;
    lane_shift = (lane_rem < Tile::lane_pair_bits) ? lane_rem : Tile::lane_pair_bits;
    recs_per_tile = Tile::pairs >> lane_shift;
    lo_entries_per_warp = cc * recs_per_tile + ld * (Tile::pairs - recs_per_tile);
  }
  const uint32_t cold = Tile::has_cold ? compact_slot_limit(a.max_slots) - kCompactHotSlots : 0u;
  uint32_t off = 0u;
  const uint32_t word_lut_off = off;
  if (has_word_lut) {
    off += kCompactWordLutFields * uint32_t(sizeof(bjc::F128));
  }
  const uint32_t cold_off = off;
  if constexpr (!Tile::local_slots) {
    off += cold * Tile::threads * uint32_t(sizeof(bjg::F128));
  }
  const uint32_t acc_off = off;
  if constexpr (Tile::reg_acc) {
    if constexpr (Tile::warps > 1u) {
      off += (Tile::warps - 1u) * a.num_members * Tile::samples * uint32_t(sizeof(bjg::F128));
    }
  } else {
    off += a.num_members * Tile::threads * uint32_t(sizeof(bjg::F128));
  }
  const uint32_t lo_off = off;
  off += Tile::warps * lo_entries_per_warp * uint32_t(sizeof(bjg::F128));
  const uint32_t hi_off = off;
  off += Tile::warps * vc * Tile::pairs * uint32_t(sizeof(bjg::F128));
  const uint32_t recs_off = off;
  if constexpr (!Tile::banked_zero) {
    off += Tile::warps * Tile::pairs * Tile::records * uint32_t(sizeof(DecodedRecord));
  }
  const uint32_t tag_off = off;
  if constexpr (Tile::is_lane) {
    off += Tile::warps * kLaneBadWords * Tile::pairs * uint32_t(sizeof(uint32_t));
  } else {
    off += Tile::warps * cc * Tile::pairs * uint32_t(sizeof(uint8_t));
  }
  const uint32_t program_off = (off + 15u) & ~15u;
  uint32_t total_bytes = program_off;
  const bool stage = a.pairs >= kCompactStagePairs || Tile::short_record;
  if (Tile::warps > 1u && stage && program_off < Tile::smem_limit) {
    const uint32_t headers = sizeof(RoundProgram) * a.num_members;
    const uint32_t request = headers + sizeof(CompactOp) * Tile::stage_ops;
    const uint32_t room = Tile::smem_limit - program_off;
    if (room >= headers) total_bytes += (request < room) ? request : room;
  }

  // Cold four-warp tiles inherit two-warp stripes, except where a full-width
  // record tile already fits four warps with 192 columns and shared slots.
  bool split = Tile::warps == 4u && Tile::has_cold;
  if constexpr (Tile::warps == 4u && Tile::has_cold && Tile::samples == 32u) {
    const uint32_t cols = (active < kFullCachedCols) ? active : kFullCachedCols;
    const uint32_t owner_cache = cols * (2u * sizeof(bjg::F128) + sizeof(uint8_t)) +
                                 Tile::records * sizeof(DecodedRecord);
    split = lo_off + Tile::warps * owner_cache + cold * Tile::threads * sizeof(bjg::F128) >
            kMaxRoundDynSmem;
  }
  return {cc, vc, ld, lane_shift, recs_per_tile, lo_entries_per_warp, cold, word_lut_off, cold_off,
          acc_off, lo_off, hi_off, recs_off, tag_off, program_off, split, total_bytes};
}

// Keep the eight-pair owner's block assignment and four output samples.
template <typename Owner, unsigned Warps>
struct LanePairs16 : LaneTile<Warps, Owner::has_cold, 2> {
  static constexpr unsigned lane_pair_bits = 4u;
  static constexpr unsigned pairs = 1u << lane_pair_bits;
  static constexpr uint32_t stage_ops = kCompactStageOps + (Warps == 4u ? kLane16StageExtraOps : 0u);
  static_assert(pairs == 2u * Owner::pairs);
  static_assert(Owner::warps % 2u == 0u && (2u * Warps) % Owner::warps == 0u);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    if (!Owner::fits(a) || !compact_skip_sample_one(a.max_active_cols) ||
        a.pairs < kCompactStagePairs || a.round + 1u >= a.source.lane_bits) {
      return false;
    }
    const uint32_t lane_rem = a.source.lane_bits - 1u - a.round;
    if (lane_rem >= lane_pair_bits && Warps < Owner::warps) return false;
    return compute_round_smem_layout<Owner>(a).total_bytes <= kMaxRoundDynSmem;
  }

  // One record per warp keeps the owner's index. Otherwise join adjacent
  // owner warps, taking later stripes from the same block.
  __device__ static uint64_t warp_index(unsigned warp, uint32_t recs_per_tile) {
    if (recs_per_tile == 1u) return uint64_t(blockIdx.x) * Warps + warp;
    constexpr unsigned groups = Owner::warps / 2u;
    return groups * (uint64_t(blockIdx.x) + uint64_t(gridDim.x) * (warp / groups)) + warp % groups;
  }
};

using LaneHot16Pairs4W = LanePairs16<LaneTileHot4W, 4>;
using LaneHot16Pairs2W = LanePairs16<LaneTileHot4W, 2>;
using LaneCold16Pairs2W = LanePairs16<LaneTileCold2W, 2>;

__device__ __forceinline__ RoundProgram global_program(const CompactFamilyRoundArgs& a,
                                                       uint32_t mi) {
  const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
  return {prog, prog.num_ops ? a.meta + prog.ops_at : a.meta};
}

// Warp zero scans the columns concurrently. Only complete programs are staged.
template <typename Tile>
__device__ __forceinline__ void stage_programs(const CompactFamilyRoundArgs& a,
                                              RoundProgram* programs, uint32_t bytes) {
  if constexpr (Tile::warps > 1u) {
    const unsigned worker = threadIdx.x - kWarpSize;
    uint32_t* out = reinterpret_cast<uint32_t*>(programs + a.num_members);
    uint32_t remaining = (bytes - a.num_members * sizeof(RoundProgram)) / sizeof(CompactOp);
    for (uint32_t mi = 0; mi < a.num_members; ++mi) {
      RoundProgram p = global_program(a, mi);
      if (p.prog.num_ops <= remaining) {
        const uint32_t n = 2u * p.prog.num_ops;
        for (uint32_t i = worker; i < n; i += Tile::threads - kWarpSize) {
          out[i] = cp_ldg32(p.words + i);
        }
        p.words = out;
        out += n;
        remaining -= p.prog.num_ops;
      }
      if (worker == 0u) programs[mi] = p;
    }
  }
}

// Keep the uncached column fallback out of line so the bytecode interpreter loop
// does not absorb register pressure or spills from `eval_col_endpoints`.
__device__ __noinline__ bjc::F128 eval_col_sample_slow(const CompactFamilyRoundArgs& a,
                                                       uint32_t col_idx, const bjc::F128* word_lut,
                                                       uint64_t pair, uint32_t eval_x,
                                                       const DecodedRecord* pair_recs, bool* bad,
                                                       uint64_t zero) {
  return eval_col_sample(a, col_idx, word_lut, pair, eval_x, pair_recs, bad, zero);
}

// Keep the rare lane-round fallback out of line in record-tile kernels.
__device__ __noinline__ bool eval_col_endpoints_lane_slow(const CompactFamilyRoundArgs& a,
                                                          const CompactColDesc& col,
                                                          const bjc::F128* word_lut, uint64_t pair,
                                                          const DecodedRecord* pair_recs, bool* bad,
                                                          bjc::F128* lo_out, bjc::F128* hi_out,
                                                          uint64_t zero) {
  return eval_col_endpoints_lane(a, col, word_lut, pair, pair_recs, bad, lo_out, hi_out, zero);
}

struct SlowEvalRes {
  bjc::F128 val;
  bool bad;
};

template <typename Tile>
__device__ __forceinline__ uint32_t lane_operand(uint32_t idx, const uint8_t* hi_slot,
                                                 uint32_t rc, uint32_t recs) {
  if (idx < rc) return kDirectColumn | kRecordConstant | (idx * recs);
  const uint32_t base = rc * recs + (idx - rc) * Tile::pairs;
  return kDirectColumn | (uint32_t(hi_slot[idx]) << 16) | base;
}

template <typename Tile>
struct WarpCachedColSampler {
  const bjg::F128* lo;
  const bjg::F128* hi;
  const uint32_t* bad_words;
  const uint8_t* varies;
  const uint8_t* col_slot;
  const uint8_t* hi_slot;
  uint32_t cached_cols;
  uint32_t rec_const_count;
  uint32_t rec_const_lo_end;
  uint32_t recs_per_tile;
  unsigned slot;
  unsigned rec_slot;
  uint32_t remap_cols;

  __device__ __forceinline__ bjc::F128 cached(uint8_t idx, uint32_t eval_x, bool lo_only) const {
    if constexpr (Tile::is_lane) {
      const bool is_rc = (uint32_t(idx) < rec_const_count);
      const uint32_t off =
          is_rc ? (uint32_t(idx) * recs_per_tile + rec_slot)
                : (rec_const_lo_end + uint32_t(idx - rec_const_count) * Tile::pairs + slot);
      const bjg::F128 lo_v = lo[off];
      const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
      if (is_rc || lo_only) return lo_f;
      const uint8_t h = hi_slot[idx];
      if (h == kUncachedSlot) return lo_f;
      const bjg::F128 d_v = hi[uint32_t(h) * Tile::pairs + slot];
      return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
    } else {
      const uint32_t off = uint32_t(idx) * Tile::pairs + slot;
      const bjg::F128 lo_v = lo[off];
      const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
      if (lo_only) return lo_f;
      const bjg::F128 d_v = hi[off];
      return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
    }
  }

  __device__ __forceinline__ bjc::F128 eval(uint32_t col_idx, uint32_t eval_x) const {
    if constexpr (Tile::is_lane) {
      const uint32_t operand =
          (col_idx & kDirectColumn)
              ? col_idx
              : lane_operand<Tile>(col_slot[col_idx], hi_slot, rec_const_count, recs_per_tile);
      const bool is_rc = (operand & kRecordConstant) != 0u;
      const uint32_t off = (operand & 0xffffu) + (is_rc ? rec_slot : slot);
      const bjg::F128 lo_v = lo[off];
      const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
      if (is_rc || eval_x == 0u) return lo_f;
      const uint8_t h = static_cast<uint8_t>(operand >> 16);
      if (h == kUncachedSlot) return lo_f;
      const bjg::F128 d_v = hi[uint32_t(h) * Tile::pairs + slot];
      return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
    } else {
      const uint32_t base = (col_idx & kDirectColumn)
                                ? (col_idx & 0xffffu)
                                : uint32_t(col_slot[col_idx]) * Tile::pairs;
      const uint32_t off = base + slot;
      const bjg::F128 lo_v = lo[off];
      const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
      if (eval_x == 0u) return lo_f;
      const bjg::F128 d_v = hi[off];
      return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
    }
  }

  __device__ __forceinline__ bjc::F128 eval(
      const CompactFamilyRoundArgs& a, uint32_t col_idx, const bjc::F128* word_lut, uint64_t pair,
      uint32_t eval_x, const DecodedRecord* pair_recs, bool* bad, uint64_t zero) const {
    if (col_idx < remap_cols) {
      const uint8_t idx = col_slot[col_idx];
      if (idx < cached_cols) {
        if constexpr (Tile::is_lane) {
          const bool is_rc = (uint32_t(idx) < rec_const_count);
          const unsigned bslot = is_rc ? rec_slot : slot;
          if (((bad_words[(idx >> 5) * Tile::pairs + bslot] >> (idx & 31u)) & 1u) != 0u) {
            *bad = true;
            return {0, 0};
          }
          return cached(idx, eval_x, false);
        } else {
          const uint8_t tag = varies[uint32_t(idx) * Tile::pairs + slot];
          if (tag <= 1u) return cached(idx, eval_x, tag == 0u);
          *bad = true;
          return {0, 0};
        }
      }
    }
    return eval_col_sample_slow(a, col_idx, word_lut, pair, eval_x, pair_recs, bad, zero);
  }
};

__device__ __forceinline__ bool device_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

// Another block can latch a fault between lane reads. Exit together before barriers or shuffles.
__device__ __forceinline__ bool block_faulted(uint32_t* fault) {
  return __syncthreads_or(threadIdx.x == 0u && device_faulted(fault)) != 0;
}

__device__ __forceinline__ void device_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

template <typename Tile, bool Local = Tile::local_slots>
struct DeviceSlotFile {
  bjc::F128 r0, r1, r2, r3, r4, r5, r6, r7;
  bjg::F128* cold;
  unsigned tid;

  __device__ __forceinline__ DeviceSlotFile(bjg::F128* cold_mem, unsigned t)
      : r0{0, 0},
        r1{0, 0},
        r2{0, 0},
        r3{0, 0},
        r4{0, 0},
        r5{0, 0},
        r6{0, 0},
        r7{0, 0},
        cold(cold_mem),
        tid(t) {}

  __device__ __forceinline__ bjc::F128 get(uint32_t idx) const {
    switch (idx) {
      case 0: return r0;
      case 1: return r1;
      case 2: return r2;
      case 3: return r3;
      case 4: return r4;
      case 5: return r5;
      case 6: return r6;
      case 7: return r7;
      default:
        if constexpr (Tile::has_cold) {
          const bjg::F128 v = cold[(idx - kCompactHotSlots) * Tile::threads + tid];
          return {v.lo, v.hi};
        } else {
          return {0, 0};
        }
    }
  }

  __device__ __forceinline__ void set(uint32_t idx, bjc::F128 v) {
    switch (idx) {
      case 0: r0 = v; break;
      case 1: r1 = v; break;
      case 2: r2 = v; break;
      case 3: r3 = v; break;
      case 4: r4 = v; break;
      case 5: r5 = v; break;
      case 6: r6 = v; break;
      case 7: r7 = v; break;
      default:
        if constexpr (Tile::has_cold) {
          cold[(idx - kCompactHotSlots) * Tile::threads + tid] = {v.lo, v.hi};
        }
        break;
    }
  }
};

template <typename Tile>
struct DeviceSlotFile<Tile, true> {
  bjg::F128 values[Tile::has_cold ? kCompactMaxSlots : kCompactHotSlots]{};

  __device__ __forceinline__ DeviceSlotFile(bjg::F128*, unsigned) {}

  __device__ __forceinline__ bjc::F128 get(uint32_t idx) const {
    const bjg::F128 v = values[idx];
    return {v.lo, v.hi};
  }

  __device__ __forceinline__ void set(uint32_t idx, bjc::F128 v) {
    values[idx] = {v.lo, v.hi};
  }
};

template <typename Tile>
__device__ __noinline__ SlowEvalRes eval_member_program_fallback(
    const CompactFamilyRoundArgs* a, CompactMemberProg prog, const bjc::F128* lut,
    uint64_t pair, uint32_t eval_x, const DecodedRecord* pair_recs, bjg::F128* cold_slots,
    unsigned tid, WarpCachedColSampler<Tile> col_sampler, uint64_t zero) {
  DeviceSlotFile<Tile> slots(cold_slots, tid);
  bool bad = false;
  const bjc::F128 val = eval_member_program_with<DeviceSlotFile<Tile>, WarpCachedColSampler<Tile>,
                                                 true>(*a, prog, lut, pair, eval_x, pair_recs,
                                                       slots, col_sampler, &bad, zero);
  return {val, bad};
}

// 1. `port_dict_fold`: binds one lane round (eq_lane + foldable ConstLane/DictPtr/MultiPtr jobs)
//    or one record round (Tile + SplitEq prefix).
__global__ void __launch_bounds__(kBlockThreads)
    port_dict_fold_kernel(CompactDictFoldArgs a, uint64_t zero) {
  if (device_faulted(a.fault)) return;
  if (a.lane_bits > kCompactMaxLaneBits || a.record_bits > kCompactMaxRecordBits ||
      a.round >= a.lane_bits + a.record_bits || a.fold_state == nullptr ||
      a.challenge == nullptr ||
      (a.round < a.lane_bits && a.fold_job_count != 0u && a.meta == nullptr) ||
      (a.round >= a.lane_bits && a.split_eq_count != 0u &&
       (a.meta == nullptr || a.pub_tables == nullptr))) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const bjc::F128 challenge = *a.challenge;
  if (a.round < a.lane_bits) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      eq_lane_advance(a.fold_state, a.round, challenge, zero);
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
    const uint64_t total_slots = uint64_t(a.fold_job_count) * kCompactMaxChunkRadix;
    for (uint64_t work = global_thread(); work < total_slots; work += grid_stride()) {
      const uint32_t j = static_cast<uint32_t>(work / kCompactMaxChunkRadix);
      const uint32_t digit = static_cast<uint32_t>(work % kCompactMaxChunkRadix);
      const uint32_t* w = a.meta + a.fold_jobs_at + uint64_t(j) * 4ull;
      const CompactFoldJob job{w[0], w[1], w[2], w[3]};
      if (job.radix > kCompactMaxChunkRadix || job.lane_start > job.lane_end ||
          job.lane_end > a.lane_bits) {
        device_latch(a.fault);
        break;
      }
      if (digit < job.radix && a.round >= job.lane_start && a.round < job.lane_end) {
        fold_lane_digit(a.fold_state, job, digit, a.round, challenge, zero);
      }
    }
  } else {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      const uint32_t k = a.round - a.lane_bits;
      if (a.has_tile != 0u) {
        tile_advance(a.fold_state, challenge, zero);
      }
      if (a.split_eq_count != 0u) {
        split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                         challenge, zero);
      }
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
  }
}

struct ActiveColumns {
  uint32_t bits[kRemapWords];
  uint32_t dead_bits[kRemapWords];
  uint32_t gate_words[kGateWords];
  uint32_t count;
  uint32_t dead_count;
  uint32_t rec_const_count;
  uint32_t dead_rec_const;
  uint32_t dead_lane_dep;
  uint8_t list[kCachedCols];
  uint8_t hi_slot[kLaneCachedCols];
  uint8_t col_slot[kCompactRemapCols];
  unsigned uncached_any;

  __device__ __forceinline__ uint8_t gate_flavour(uint32_t col) const {
    return static_cast<uint8_t>((gate_words[col >> 2] >> ((col & 3u) * 8u)) & 0xffu);
  }

  __device__ __forceinline__ void merge_flavour(uint32_t col, uint8_t flavour) {
    uint32_t* word = &gate_words[col >> 2];
    const unsigned shift = (col & 3u) * 8u;
    const uint32_t mask = 0xffu << shift;
    uint32_t old = atomicAdd(word, 0u);
    for (;;) {
      const uint8_t cur = static_cast<uint8_t>((old >> shift) & 0xffu);
      const uint8_t next = (cur == kUnusedFlavour) ? flavour
                         : (cur == flavour)        ? cur
                                                   : kUncondFlavour;
      if (next == cur) return;
      const uint32_t desired = (old & ~mask) | (uint32_t(next) << shift);
      const uint32_t prev = atomicCAS(word, old, desired);
      if (prev == old) return;
      old = prev;
    }
  }

  template <bool IsLane>
  __device__ __noinline__ void scan(const CompactFamilyRoundArgs& a, uint32_t max_cache,
                                    uint32_t max_vary, uint32_t max_lane_dep) {
    constexpr unsigned kNumKinds = kFactorRankWeight + 1u;
    constexpr unsigned kNumBuckets = IsLane ? 4u : 2u;
    constexpr unsigned kNumBins = kNumBuckets * kNumKinds;
    for (uint32_t c = 0u; c < kCompactRemapCols; ++c) col_slot[c] = kUncachedSlot;
    if constexpr (IsLane) {
      for (uint32_t i = 0u; i < kLaneCachedCols; ++i) hi_slot[i] = kUncachedSlot;
    }
    uint8_t sel_col[kCachedCols];
    uint8_t sel_bin[kCachedCols];
    uint8_t sel_hi[IsLane ? kLaneCachedCols : 1u];
    uint8_t bin_count[kNumBins]{};
    uint32_t n = 0u;
    uint32_t vary_n = 0u;
    uint32_t ld_n = 0u;
    (void)max_vary;
    (void)max_lane_dep;
    (void)sel_hi;
    (void)vary_n;
    (void)ld_n;

    auto try_select = [&](uint32_t col, const CompactColDesc& desc, bool is_dead) {
      if (n >= max_cache || desc.kind > kFactorRankWeight) return;
      unsigned bucket = 0u;
      if constexpr (IsLane) {
        const bool rc = col_is_lane_record_const(a, desc);
        if (!rc && ld_n >= max_lane_dep) return;
        const bool varies = !rc && col_may_vary_lane(a, desc);
        if (varies && vary_n >= max_vary) return;
        bucket = (rc ? 0u : 2u) + (is_dead ? 0u : 1u);
        sel_hi[n] = varies ? static_cast<uint8_t>(vary_n++) : kUncachedSlot;
        if (!rc) ++ld_n;
      } else {
        bucket = is_dead ? 0u : 1u;
      }
      const unsigned bin = bucket * kNumKinds + desc.kind;
      sel_col[n] = static_cast<uint8_t>(col);
      sel_bin[n] = static_cast<uint8_t>(bin);
      ++bin_count[bin];
      col_slot[col] = 0u;
      ++n;
    };

    for (uint32_t w = 0u; w < kRemapWords && n < max_cache; ++w) {
      for (uint32_t mask = dead_bits[w]; mask != 0u && n < max_cache; mask &= mask - 1u) {
        const uint32_t col = (w << 5) + static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
        try_select(col, load_col_desc(a.meta, a.cols_at, col), true);
      }
    }
    for (unsigned pass = 0u; pass < 2u && n < max_cache; ++pass) {
      for (uint32_t w = 0u; w < kRemapWords && n < max_cache; ++w) {
        for (uint32_t mask = bits[w] & ~dead_bits[w]; mask != 0u && n < max_cache;
             mask &= mask - 1u) {
          const uint32_t col = (w << 5) + static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
          if (col_slot[col] != kUncachedSlot) continue;
          const CompactColDesc desc = load_col_desc(a.meta, a.cols_at, col);
          if (pass == 0u) {
            const bool priority = (desc.kind == kFactorPushed || desc.kind == kFactorWord ||
                                   desc.kind == kFactorSplitEq || desc.kind == kFactorMultiPtr ||
                                   desc.kind == kFactorFlag || desc.kind == kFactorRankWeight);
            if (!priority) continue;
          }
          try_select(col, desc, false);
        }
      }
    }

    uint32_t total_touched = 0u;
    for (uint32_t w = 0u; w < kRemapWords; ++w) {
      total_touched += static_cast<uint32_t>(__popc(bits[w] | dead_bits[w]));
    }
    if (n < total_touched) {
      uncached_any = 1u;
    }

    // Group cached columns by (bucket, kind) in O(n) to avoid warp divergence during fill.
    uint8_t bin_off[kNumBins];
    uint32_t total = 0u;
    for (unsigned b = 0u; b < kNumBins; ++b) {
      bin_off[b] = static_cast<uint8_t>(total);
      total += bin_count[b];
    }
    dead_count = 0u;
    rec_const_count = 0u;
    dead_rec_const = 0u;
    dead_lane_dep = 0u;
    if constexpr (IsLane) {
      dead_rec_const = bin_off[1u * kNumKinds];
      rec_const_count = bin_off[2u * kNumKinds];
      dead_lane_dep = bin_off[3u * kNumKinds] - rec_const_count;
    } else {
      dead_count = bin_off[1u * kNumKinds];
    }
    for (uint32_t i = 0u; i < n; ++i) {
      const uint8_t out = bin_off[sel_bin[i]]++;
      const uint8_t c = sel_col[i];
      col_slot[c] = out;
      list[out] = c;
      if constexpr (IsLane) {
        hi_slot[out] = sel_hi[i];
      }
    }
    count = total;
  }
};

template <typename Tile>
__device__ __forceinline__ void bind_staged_columns(RoundProgram* programs, uint32_t members,
                                                    const ActiveColumns& cols, uint32_t recs) {
  static_assert(Tile::pairs * kCompactRemapCols <= 0x10000u);
  auto* out = reinterpret_cast<uint32_t*>(programs + members);
  for (uint32_t mi = 0u; mi < members; ++mi) {
    const RoundProgram p = programs[mi];
    if (p.words != out) continue;
    for (uint32_t pc = threadIdx.x; pc < p.prog.num_ops; pc += Tile::threads) {
      const uint32_t op = out[2u * pc] & 0xffu;
      if (op == kOpLoadCol || op == kOpAddCol || op == kOpMulCol || op == kOpSkipIfColZero) {
        uint32_t& imm = out[2u * pc + 1u];
        const uint32_t idx = cols.col_slot[imm];
        if constexpr (Tile::is_lane) {
          imm = lane_operand<Tile>(idx, cols.hi_slot, cols.rec_const_count, recs);
        } else {
          imm = kDirectColumn | (idx * Tile::pairs);
        }
      }
    }
    out += 2u * p.prog.num_ops;
  }
}

struct RoundStaticStorage {
  ActiveColumns columns;
  uint32_t dead_eq_col[kCompactMaxFusedMembers];
  unsigned dead_zero_mask;
  unsigned dead_const_mask;
  unsigned dead_lin_mask;
  unsigned init_bad;
  unsigned prog_bad;
  unsigned run_bad;
};
static_assert(sizeof(RoundStaticStorage) <= kRoundStaticBytes);

__device__ __forceinline__ uint8_t get_slot_kind(uint64_t kinds, uint32_t slot) {
  return static_cast<uint8_t>((kinds >> (2u * slot)) & 3u);
}

__device__ __forceinline__ uint64_t set_slot_kind(uint64_t kinds, uint32_t slot, uint8_t k) {
  const uint64_t shift = 2u * slot;
  return (kinds & ~(3ull << shift)) | (uint64_t(k) << shift);
}

__device__ __forceinline__ uint8_t dead_add_kind(uint8_t a, uint8_t b) {
  if (a == kDeadZero) return b;
  if (b == kDeadZero) return a;
  if (a == b && a != kDeadOther) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t dead_mul_kind(uint8_t a, uint8_t b) {
  if (a == kDeadZero || b == kDeadZero) return kDeadZero;
  if (a == kDeadConst) return b;
  if (b == kDeadConst) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t dead_merge_kind(uint8_t a, uint8_t b) {
  if (a == b) return a;
  if (a == kDeadZero) return b;
  if (b == kDeadZero) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t column_kind(const CompactFamilyRoundArgs& a,
                                                const CompactColDesc& desc) {
  if (desc.kind > kFactorRankWeight) return kInvalidColumn;
  if (desc.kind == kFactorSplitEq && desc.aux3 != kCompactNone && desc.aux3 >= a.num_cols) {
    return kInvalidColumn;
  }
  if (desc.kind == kFactorPushed) {
    if (a.round >= a.source.lane_bits + 2u) {
      if (a.active_bank == nullptr) return kInvalidColumn;
    } else if (a.source.prefix == nullptr || a.source.prefix_slot >= a.source.prefix_fields) {
      return kInvalidColumn;
    }
  }
  if (col_is_dead_zero(a, desc)) return kDeadZero;
  if (desc.kind == kFactorConstOne || desc.kind == kFactorConstLane) return kDeadConst;
  if (desc.kind == kFactorDictPtr) {
    const uint32_t ls = desc.lane_window & 0xffu;
    const uint32_t le = (desc.lane_window >> 8) & 0xffu;
    if (le > ls || a.pub_tables != nullptr) return kDeadConst;
  }
  if (desc.kind == kFactorMultiPtr && a.pub_tables != nullptr) return kDeadConst;
  if (desc.kind == kFactorSplitEq && desc.data_offset != 0u && a.pub_tables != nullptr) {
    return kDeadLin;
  }
  return kDeadOther;
}

__device__ __forceinline__ uint8_t flag_flavour(const CompactColDesc& desc) {
  const uint32_t flavour = desc.lane_window >> 16;
  return desc.kind == kFactorFlag && flavour < kMaxSkipFlavours
             ? static_cast<uint8_t>(flavour)
             : kUncondFlavour;
}

struct ShortRoundStorage : RoundStaticStorage {
  ShortColumns prepared;

  // Warp zero compacts the dead prefix first.
  __device__ __forceinline__ void scan_record(unsigned lane, uint32_t limit) {
    const uint32_t bit = 1u << lane;
    uint32_t n = 0u;
    for (unsigned pass = 0; pass < 2u; ++pass) {
      for (unsigned w = 0; w < kRemapWords; ++w) {
        const uint32_t dead = columns.dead_bits[w];
        const uint32_t mask = pass ? columns.bits[w] & ~dead : dead;
        const uint32_t col = w * kWarpSize + lane;
        const uint32_t rank = n + __popc(mask & (bit - 1u));
        if ((mask & bit) && rank < limit) {
          prepared.list[rank] = static_cast<uint8_t>(col);
          columns.col_slot[col] = static_cast<uint8_t>(rank);
        } else if (pass == 0u) {
          columns.col_slot[col] = kUncachedSlot;
        }
        n += __popc(mask);
      }
      if (pass == 0u && lane == 0u) columns.dead_count = n < limit ? n : limit;
    }
    if (lane == 0u) {
      columns.count = n < limit ? n : limit;
      if (n > limit) columns.uncached_any = 1u;
    }
  }
};
static_assert(sizeof(ShortRoundStorage) + Rec32Short::smem_limit <=
              kRoundStaticBytes + kMaxRoundDynSmem);

// Bits of the truth table are indexed by lhs_zero + 2 * rhs_zero.
__device__ __forceinline__ uint32_t zero_instruction(uint32_t w, bool col_zero) {
  const unsigned op = w & 0xffu;
  if (op == kOpSkipIfColZero) return kZeroGate | (col_zero ? kZeroSkip : 0u) | (w >> 16);
  constexpr unsigned always = 0xfu, lhs = 0xau, both = 0x8u, either = 0xeu;
  const unsigned dst = (w >> 8) & 0xffu;
  const unsigned x = (w >> 16) & 0xffu;
  unsigned y = w >> 24;
  unsigned table = 0u;
  switch (op) {
    case kOpLoadCol:
    case kOpGroupFlagsPrefix: table = col_zero ? always : 0u; break;
    case kOpAddCol: table = col_zero ? lhs : 0u; break;
    case kOpMulCol: table = col_zero ? always : lhs; break;
    case kOpAdd: table = x == y ? always : both; break;
    case kOpMul: table = either; break;
    case kOpMulConst: table = lhs; break;
    case kOpFmaConst:
      table = both;
      y = dst;
      break;
    default: break;
  }
  return (table << 24) | (y << 16) | (x << 8) | dst;
}

__device__ __forceinline__ bool zero_on_padding(const uint32_t* ops, CompactMemberProg prog) {
  uint32_t zeros = 0u;
  uint32_t entry = 0u;
  uint32_t join = 0u;
  bool skip = false;
  for (uint32_t pc = 0u; pc < prog.num_ops; ++pc) {
    const uint32_t w = ops[pc];
    if (w & kZeroGate) {
      const uint32_t target = pc + 1u + (w & 0xffffu);
      if (pc >= join) {
        join = target;
        entry = zeros;
        skip = false;
      } else if (join != target) {
        return false;
      }
      skip |= (w & kZeroSkip) != 0u;
    } else if (!skip) {
      const unsigned dst = w & 31u;
      const unsigned lhs = (zeros >> ((w >> 8) & 31u)) & 1u;
      const unsigned rhs = (zeros >> ((w >> 16) & 31u)) & 1u;
      const unsigned z = (w >> (24u + lhs + 2u * rhs)) & 1u;
      zeros = (zeros & ~(1u << dst)) | (z << dst);
    }
    if (pc + 1u == join) {
      zeros &= entry;
      skip = false;
    }
  }
  return prog.num_ops == 0u || ((zeros >> prog.result_slot) & 1u) != 0u;
}

// In the banked phase there is no flavour mask. Check independent ops in parallel,
// then track only proven zeros on padding. Unproved members fall back to the full scan.
__device__ __noinline__ void check_banked_members(
    const CompactFamilyRoundArgs* args, ShortRoundStorage* storage, uint32_t max_slots,
    uint32_t remap_cols, uint32_t* scratch, uint32_t words) {
  const auto& a = *args;
  auto& shared = *storage;
  const unsigned tid = threadIdx.x;
  if (words < kZeroOps + a.num_members) return;
  uint32_t* retry = scratch + kZeroOps;
  if (tid < a.num_members) retry[tid] = 0u;
  __syncthreads();
  uint32_t offset = 0u;
  uint32_t own_offset = 0u;
  bool checked = false;
  for (unsigned mi = 0u; mi < a.num_members; ++mi) {
    const auto prog = load_member_prog(a.meta, a.members_at, mi);
    if (prog.num_ops > kZeroOps - offset) break;
    if (tid == mi) {
      own_offset = offset;
      checked = true;
    }
    if (prog.width == 0u || prog.width > a.max_width ||
        (prog.num_ops != 0u && prog.result_slot >= max_slots)) {
      if (tid == 0u) atomicOr(retry + mi, 1u);
    } else {
      for (uint32_t pc = tid; pc < prog.num_ops; pc += blockDim.x) {
        const uint32_t w = a.meta[prog.ops_at + 2u * pc];
        const uint32_t imm = a.meta[prog.ops_at + 2u * pc + 1u];
        const unsigned op = w & 0xffu;
        const unsigned dst = (w >> 8) & 0xffu;
        const unsigned x = (w >> 16) & 0xffu;
        const unsigned y = w >> 24;
        bool valid = op <= kOpSkipIfColZero;
        auto touch = [&](uint32_t c) {
          if (c >= remap_cols || shared.prepared.kinds[c] == kInvalidColumn) {
            valid = false;
            return false;
          }
          atomicOr(&shared.columns.bits[c >> 5], 1u << (c & 31u));
          return shared.prepared.kinds[c] == kDeadZero;
        };
        if (op == kOpSkipIfColZero) {
          valid &= (w >> 16) != 0u && (w >> 16) < prog.num_ops - pc;
        } else {
          valid &= dst < max_slots;
          if (op == kOpAdd || op == kOpMul) valid &= x < max_slots && y < max_slots;
          if (op == kOpAddCol || op == kOpMulCol || op == kOpMulConst || op == kOpFmaConst) {
            valid &= x < max_slots;
          }
        }
        bool z = false;
        if (op == kOpLoadCol || op == kOpAddCol || op == kOpMulCol || op == kOpSkipIfColZero) {
          z = touch(imm);
        } else if (op == kOpGroupFlagsPrefix && valid) {
          valid = y >= 2u && y <= kCompactMaxGroupFlags;
          if (valid) {
            const uint32_t eq = a.meta[imm];
            const bool eq_zero = eq != kCompactNone && touch(eq);
            bool flags_zero = true;
            for (unsigned i = 0u; i < y; ++i) flags_zero &= touch(a.meta[imm + 2u + i]);
            z = eq_zero || flags_zero;
          }
        }
        if (!valid) atomicOr(retry + mi, 1u);
        scratch[offset + pc] = zero_instruction(w, z);
      }
    }
    offset += prog.num_ops;
  }
  __syncthreads();
  if (checked && retry[tid] == 0u) {
    const auto prog = load_member_prog(a.meta, a.members_at, tid);
    if (zero_on_padding(scratch + own_offset, prog)) {
      atomicOr(&shared.dead_zero_mask, 1u << tid);
    }
  }
}

template <typename Storage>
__device__ __forceinline__ uint8_t touch_member_col(const CompactFamilyRoundArgs& a,
                                                    Storage& shared, uint32_t* local_bits,
                                                    uint32_t remap_cols, uint32_t col_idx,
                                                    uint8_t flavour, bool full_record_domain,
                                                    bool active_on_dead, uint32_t* member_eq_col,
                                                    bool* dead_eval_safe, bool* prog_err) {
  if (col_idx >= a.num_cols) {
    *prog_err = true;
    return kDeadOther;
  }
  constexpr bool prepared = std::is_same_v<Storage, ShortRoundStorage>;
  if (col_idx < remap_cols) {
    local_bits[col_idx >> 5] |= 1u << (col_idx & 31u);
    if (!prepared || a.round < a.source.lane_bits + 2u) {
      shared.columns.merge_flavour(col_idx, flavour);
    }
  } else {
    atomicOr(&shared.columns.uncached_any, 1u);
  }
  uint8_t kind;
  if constexpr (prepared) {
    kind = col_idx < remap_cols ? shared.prepared.kinds[col_idx]
                               : column_kind(a, load_col_desc(a.meta, a.cols_at, col_idx));
  } else {
    kind = column_kind(a, load_col_desc(a.meta, a.cols_at, col_idx));
  }
  if (kind == kInvalidColumn) {
    *prog_err = true;
    return kDeadOther;
  }
  if (kind == kDeadZero) return kDeadZero;
  if (full_record_domain) {
    if (kind == kDeadConst) return kDeadConst;
    if (kind == kDeadLin) {
      if (*member_eq_col == kCompactNone) *member_eq_col = col_idx;
      if (*member_eq_col == col_idx) return kDeadLin;
    }
  }
  if (active_on_dead) *dead_eval_safe = false;
  return kDeadOther;
}

__device__ __forceinline__ void zero_partials(const CompactFamilyRoundArgs& a) {
  if (threadIdx.x >= kCompactPortStride || a.partials == nullptr || blockIdx.x >= a.blocks) return;
  for (uint32_t mi = 0; mi < a.num_members && mi < kCompactMaxFusedMembers; ++mi) {
    a.partials[(uint64_t(mi) * a.blocks + blockIdx.x) * kCompactPortStride + threadIdx.x] = {0, 0};
  }
}

template <typename Tile>
__device__ __noinline__ void add_dead_tail_contributions(
    const CompactFamilyRoundArgs& a, const RoundStaticStorage& shared, const bjc::F128* lut,
    uint64_t live_limit, unsigned sample, unsigned eval_x, bool skip_one, unsigned tid,
    DeviceSlotFile<Tile>& slots, bjc::F128* acc, bjg::F128* acc_smem,
    bool* bad, uint64_t zero) {
  const uint32_t dead_const_mask = shared.dead_const_mask;
  const uint32_t dead_lin_mask = shared.dead_lin_mask;
  const uint64_t dead_pairs = a.pairs - live_limit;
  (void)acc;
  (void)acc_smem;
  (void)tid;
  for (uint32_t mi = 0u; mi < a.num_members && !(*bad); ++mi) {
    const bool is_lin = ((dead_lin_mask >> mi) & 1u) != 0u;
    const bool is_const = ((dead_const_mask >> mi) & 1u) != 0u;
    if (!is_lin && !(is_const && ((dead_pairs & 1ull) != 0ull))) continue;
    const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
    if (sample >= compact_eval_width(prog.width, skip_one)) continue;
    const uint32_t eq_col = shared.dead_eq_col[mi];
    const DeadColSampler dead_sampler{eq_col};
    const bjc::F128 c_mi = eval_member_program_with(a, prog, lut, 0ull, eval_x, nullptr, slots,
                                                    dead_sampler, bad, zero);
    if (*bad) break;
    bjc::F128 contrib = c_mi;
    if (is_lin) {
      const CompactColDesc eq_desc = load_col_desc(a.meta, a.cols_at, eq_col);
      bjc::F128 s_lo{0, 0}, s_hi{0, 0};
      if (!eval_split_eq_dead_tail(a, eq_desc, live_limit, &s_lo, &s_hi, zero)) {
        *bad = true;
        break;
      }
      const bjc::F128 d_s = bjc::f128_add(s_lo, s_hi);
      contrib = bjc::f128_mul(c_mi, interp_delta_small<Tile::max_eval_x>(s_lo, d_s, eval_x), zero);
    }
    if constexpr (Tile::reg_acc) {
      acc[mi] = bjc::f128_add(acc[mi], contrib);
    } else {
      const uint32_t idx_acc = mi * Tile::threads + tid;
      const bjg::F128 prev = acc_smem[idx_acc];
      acc_smem[idx_acc] = {prev.lo ^ contrib.lo, prev.hi ^ contrib.hi};
    }
  }
}

template <unsigned OutputPairs>
__device__ __forceinline__ bjc::F128 reduce_output_pairs(bjc::F128 total) {
  static_assert(OutputPairs == 1u || OutputPairs == 2u || OutputPairs == 4u || OutputPairs == 8u);
  if constexpr (OutputPairs >= 2u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 1));
  if constexpr (OutputPairs >= 4u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 2));
  if constexpr (OutputPairs >= 8u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 4));
  return total;
}

template <typename Tile>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks_per_sm)
    port_family_round_kernel(CompactFamilyRoundArgs a, uint64_t zero) {
  extern __shared__ bjg::F128 dyn_smem_align[];
  constexpr bool short_record = Tile::short_record;
  using Storage = std::conditional_t<short_record, ShortRoundStorage, RoundStaticStorage>;
  __shared__ Storage shared;
  const unsigned tid = threadIdx.x;
  const unsigned s = tid % kWarpSize;
  const unsigned warp = tid / kWarpSize;
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  constexpr unsigned pass_pairs = Tile::is_lane ? Tile::pairs : output_pairs;
  constexpr unsigned samples_per_pass = kWarpSize / pass_pairs;
  constexpr bool triples = !Tile::is_lane && Tile::pairs > output_pairs;
  const unsigned slot = s % pass_pairs;
  const unsigned sample = s / pass_pairs;
  const unsigned output_slot = slot % output_pairs;
  const unsigned output_sample = sample + (slot / output_pairs) * samples_per_pass;

  if (tid < kRemapWords) {
    shared.columns.bits[tid] = 0u;
    shared.columns.dead_bits[tid] = 0u;
  }
  for (unsigned i = tid; i < kGateWords; i += Tile::threads) {
    shared.columns.gate_words[i] = uint32_t(kUnusedFlavour) * 0x01010101u;
  }
  if (tid < kCompactMaxFusedMembers) {
    shared.dead_eq_col[tid] = kCompactNone;
  }
  if (tid == 0) {
    shared.dead_zero_mask = 0u;
    shared.dead_const_mask = 0u;
    shared.dead_lin_mask = 0u;
    shared.prog_bad = 0u;
    shared.run_bad = 0u;
    shared.init_bad = 0u;
    shared.columns.uncached_any = 0u;
    if (device_faulted(a.fault)) {
      shared.init_bad = 1u;
    } else if (!source_dims_valid(a.source) || a.meta == nullptr || a.fold_state == nullptr ||
               a.partials == nullptr || a.num_members == 0u || a.max_width == 0u ||
               a.max_slots > kCompactMaxSlots || !Tile::fits(a) || a.blocks == 0u ||
               a.blocks > kCompactMaxBlocks ||
               a.round >= a.source.lane_bits + a.source.record_bits ||
               (a.round == a.source.lane_bits + 1u && a.record_c0 == nullptr)) {
      device_latch(a.fault);
      shared.init_bad = 1u;
    }
  }
  __syncthreads();

  if (shared.init_bad != 0u || a.pairs == 0ull) {
    zero_partials(a);
    return;
  }

  const bool has_word_lut =
      !Tile::banked_zero && (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  const RoundSmemLayout layout = compute_round_smem_layout<Tile>(a);
  const uint32_t max_slots = compact_slot_limit(a.max_slots);
  uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_align);
  bjc::F128* word_lut = reinterpret_cast<bjc::F128*>(dyn_smem + layout.word_lut_off);
  bjg::F128* cold_slots = reinterpret_cast<bjg::F128*>(dyn_smem + layout.cold_off);
  bjg::F128* acc_smem = reinterpret_cast<bjg::F128*>(dyn_smem + layout.acc_off);
  bjg::F128* cache_lo =
      reinterpret_cast<bjg::F128*>(dyn_smem + layout.lo_off) +
      uint32_t(warp) * layout.lo_entries_per_warp;
  bjg::F128* cache_hi =
      reinterpret_cast<bjg::F128*>(dyn_smem + layout.hi_off) +
      uint32_t(warp) * layout.vary_cols * Tile::pairs;
  DecodedRecord* warp_recs =
      reinterpret_cast<DecodedRecord*>(dyn_smem + layout.recs_off) +
      uint32_t(warp) * Tile::pairs * Tile::records;
  uint32_t* cache_bad_words =
      Tile::is_lane
          ? (reinterpret_cast<uint32_t*>(dyn_smem + layout.tag_off) +
             uint32_t(warp) * kLaneBadWords * Tile::pairs)
          : nullptr;
  uint8_t* cache_varies =
      Tile::is_lane ? nullptr
                    : (dyn_smem + layout.tag_off + uint32_t(warp) * layout.cached_cols * Tile::pairs);

  bjc::F128 acc[Tile::reg_acc ? Tile::max_members : 1];
  if constexpr (Tile::reg_acc) {
#pragma unroll
    for (unsigned mi = 0u; mi < Tile::max_members; ++mi) acc[mi] = {0, 0};
  } else {
    for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
      acc_smem[mi * Tile::threads + tid] = {0, 0};
    }
  }
  if constexpr (Tile::has_cold && !Tile::local_slots) {
    for (uint32_t c = 0u; c < layout.cold_slots; ++c) {
      cold_slots[c * Tile::threads + tid] = {0, 0};
    }
  }
  if (has_word_lut) {
    for (unsigned idx = tid; idx < kCompactWordLutFields; idx += Tile::threads) {
      word_lut[idx] = a.pub_tables[a.word_lut_offset + idx];
    }
  }
  const uint32_t remap_cols = (a.num_cols < kCompactRemapCols) ? a.num_cols : kCompactRemapCols;
  const bool full_record_domain =
      (a.round >= a.source.lane_bits) &&
      (a.pairs == (1ull << (a.source.record_bits - 1u - (a.round - a.source.lane_bits))));
  if constexpr (short_record) {
    for (uint32_t c = tid; c < remap_cols; c += Tile::threads) {
      const CompactColDesc desc = load_col_desc(a.meta, a.cols_at, c);
      shared.prepared.kinds[c] = column_kind(a, desc);
      shared.prepared.flavours[c] = flag_flavour(desc);
    }
    __syncthreads();
  }
  bool needs_scan = tid < a.num_members;
  if constexpr (Tile::banked_zero) {
    // Endpoint caches are unused until the prologue finishes.
    check_banked_members(&a, &shared, max_slots, remap_cols,
                         reinterpret_cast<uint32_t*>(dyn_smem + layout.lo_off),
                         (layout.recs_off - layout.lo_off) / sizeof(uint32_t));
    __syncthreads();
    needs_scan = needs_scan && ((shared.dead_zero_mask & (1u << tid)) == 0u);
    __syncthreads();
  }
  if (needs_scan) {
    const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, tid);
    bool prog_err = (prog.width == 0u || prog.width > a.max_width ||
                     (prog.num_ops != 0u && prog.result_slot >= max_slots));
    uint32_t local_bits[kRemapWords]{};
    uint64_t slot_kinds = ~0ull;
    uint32_t member_eq_col = kCompactNone;
    bool dead_eval_safe = full_record_domain;
    // All gates for a group jump to the same join. For other control flow
    // retain the full member on padding, even if the fall-through path is zero.
    uint32_t join = 0u;
    uint64_t entry_kinds = ~0ull;
    bool skip_body = false;
    bool any_body_op = false;
    bool group_gate_ok = true;
    bool common_joins = true;
    uint8_t active_flavour = kUncondFlavour;

    for (uint32_t pc = 0u; pc < prog.num_ops && !prog_err; ++pc) {
      if (pc == join) {
        active_flavour = kUncondFlavour;
        skip_body = false;
        any_body_op = false;
        group_gate_ok = true;
      }
      const uint32_t w0 = a.meta[prog.ops_at + 2u * pc];
      const uint32_t imm = a.meta[prog.ops_at + 2u * pc + 1u];
      const uint32_t op = w0 & 0xffu;
      if (op == kOpSkipIfColZero) {
        const uint32_t skip = w0 >> 16;
        if (skip == 0u || skip >= prog.num_ops - pc) {
          prog_err = true;
          break;
        }
        const uint8_t gate_kind =
            touch_member_col(a, shared, local_bits, remap_cols, imm, active_flavour,
                             full_record_domain, !skip_body, &member_eq_col, &dead_eval_safe,
                             &prog_err);
        if (prog_err) break;
        const uint32_t target = pc + 1u + skip;
        if (pc >= join) {
          entry_kinds = slot_kinds;
          any_body_op = false;
          group_gate_ok = true;
          if constexpr (short_record) {
            active_flavour = imm < remap_cols
                                 ? shared.prepared.flavours[imm]
                                 : flag_flavour(load_col_desc(a.meta, a.cols_at, imm));
          } else {
            active_flavour = flag_flavour(load_col_desc(a.meta, a.cols_at, imm));
          }
          join = target;
        } else if (target != join) {
          common_joins = false;
          group_gate_ok = false;
          dead_eval_safe = false;
          active_flavour = kUncondFlavour;
          if (target > join) join = target;
        }
        if (gate_kind == kDeadZero) {
          skip_body = true;
        } else if (gate_kind != kDeadConst) {
          group_gate_ok = false;
          if (!skip_body) dead_eval_safe = false;
        }
      } else {
        const uint32_t dst = (w0 >> 8) & 0xffu;
        const uint32_t src_a = (w0 >> 16) & 0xffu;
        const uint32_t src_b = (w0 >> 24) & 0xffu;
        if (dst >= max_slots) {
          prog_err = true;
          break;
        }
        uint8_t dst_kind = kDeadOther;
        switch (op) {
          case kOpLoadCol:
            dst_kind = touch_member_col(a, shared, local_bits, remap_cols, imm,
                                        active_flavour, full_record_domain, !skip_body,
                                        &member_eq_col, &dead_eval_safe, &prog_err);
            break;
          case kOpAddCol:
          case kOpMulCol: {
            if (src_a >= max_slots) {
              prog_err = true;
              break;
            }
            const uint8_t col_kind =
                touch_member_col(a, shared, local_bits, remap_cols, imm, active_flavour,
                                 full_record_domain, !skip_body, &member_eq_col, &dead_eval_safe,
                                 &prog_err);
            const uint8_t a_kind = get_slot_kind(slot_kinds, src_a);
            dst_kind = (op == kOpAddCol) ? dead_add_kind(a_kind, col_kind)
                                         : dead_mul_kind(a_kind, col_kind);
            break;
          }
          case kOpLoadConst:
          case kOpLoadOne:
            dst_kind = full_record_domain ? kDeadConst : kDeadOther;
            break;
          case kOpAdd:
          case kOpMul: {
            if (src_a >= max_slots || src_b >= max_slots) {
              prog_err = true;
              break;
            }
            const uint8_t a_kind = get_slot_kind(slot_kinds, src_a);
            const uint8_t b_kind = get_slot_kind(slot_kinds, src_b);
            dst_kind = (op == kOpAdd)
                           ? ((src_a == src_b) ? kDeadZero : dead_add_kind(a_kind, b_kind))
                           : dead_mul_kind(a_kind, b_kind);
            break;
          }
          case kOpMulConst:
            if (src_a >= max_slots) {
              prog_err = true;
              break;
            }
            dst_kind = get_slot_kind(slot_kinds, src_a);
            break;
          case kOpFmaConst:
            if (src_a >= max_slots) {
              prog_err = true;
              break;
            }
            dst_kind =
                dead_add_kind(get_slot_kind(slot_kinds, dst), get_slot_kind(slot_kinds, src_a));
            break;
          case kOpGroupFlagsPrefix: {
            const uint32_t count = src_b;
            if (count < 2u || count > kCompactMaxGroupFlags) {
              prog_err = true;
              break;
            }
            const uint32_t eq_col = a.meta[imm];
            bool eq_zero = false;
            if (eq_col != kCompactNone) {
              eq_zero = touch_member_col(a, shared, local_bits, remap_cols, eq_col,
                                         active_flavour, full_record_domain, !skip_body,
                                         &member_eq_col, &dead_eval_safe, &prog_err) == kDeadZero;
            }
            bool all_flags_zero = true;
            for (uint32_t i = 0u; i < count && !prog_err; ++i) {
              if (touch_member_col(a, shared, local_bits, remap_cols,
                                   a.meta[imm + 2u + i], active_flavour, full_record_domain,
                                   !skip_body, &member_eq_col, &dead_eval_safe,
                                   &prog_err) != kDeadZero) {
                all_flags_zero = false;
              }
            }
            dst_kind = (all_flags_zero || eq_zero) ? kDeadZero : kDeadOther;
            break;
          }
          default:
            prog_err = true;
            break;
        }
        if (!prog_err && !skip_body) {
          any_body_op = true;
          slot_kinds = set_slot_kind(slot_kinds, dst, dst_kind);
        }
      }
      if (pc + 1u == join) {
        if (skip_body && !any_body_op) {
          slot_kinds = entry_kinds;
        } else {
          uint64_t merged = 0ull;
          for (uint32_t sk = 0u; sk < max_slots; ++sk) {
            const uint8_t ek = get_slot_kind(entry_kinds, sk);
            const uint8_t ck = get_slot_kind(slot_kinds, sk);
            const uint8_t mk = group_gate_ok
                                   ? dead_merge_kind(ek, ck)
                                   : ((ek == kDeadZero && ck == kDeadZero) ? kDeadZero
                                                                           : kDeadOther);
            merged |= uint64_t(mk) << (2u * sk);
          }
          slot_kinds = merged;
        }
      }
    }
    if (prog_err) {
      atomicOr(&shared.prog_bad, 1u);
    } else {
      const uint8_t raw_kind =
          (prog.num_ops == 0u) ? kDeadZero
                               : (common_joins ? get_slot_kind(slot_kinds, prog.result_slot)
                                               : kDeadOther);
      const uint8_t res_kind =
          (raw_kind == kDeadZero) ? kDeadZero : (dead_eval_safe ? raw_kind : kDeadOther);
      const bool member_dead_zero = (res_kind == kDeadZero);
      if (member_dead_zero) {
        atomicOr(&shared.dead_zero_mask, 1u << tid);
      } else if (res_kind == kDeadConst) {
        shared.dead_eq_col[tid] = member_eq_col;
        atomicOr(&shared.dead_const_mask, 1u << tid);
      } else if (res_kind == kDeadLin && member_eq_col != kCompactNone) {
        shared.dead_eq_col[tid] = member_eq_col;
        atomicOr(&shared.dead_lin_mask, 1u << tid);
      }
      for (uint32_t w = 0u; w < kRemapWords; ++w) {
        if (local_bits[w] != 0u) {
          atomicOr(&shared.columns.bits[w], local_bits[w]);
          if (!member_dead_zero) {
            atomicOr(&shared.columns.dead_bits[w], local_bits[w]);
          }
        }
      }
    }
  }
  __syncthreads();
  if (shared.prog_bad != 0u) {
    if (tid == 0) device_latch(a.fault);
    zero_partials(a);
    return;
  }
  const uint32_t program_bytes = layout.total_bytes - layout.program_off;
  auto* programs = reinterpret_cast<RoundProgram*>(dyn_smem + layout.program_off);
  if (warp != 0u && program_bytes != 0u) {
    stage_programs<Tile>(a, programs, program_bytes);
  }
  const uint8_t* record_cols = shared.columns.list;
  if constexpr (short_record) {
    if (warp == 0u) shared.scan_record(s, layout.cached_cols);
    record_cols = shared.prepared.list;
  } else if (tid == 0u) {
    shared.columns.template scan<Tile::is_lane>(a, layout.cached_cols, layout.vary_cols,
                                                layout.lane_dep_cols);
  }
  __syncthreads();

  const bool all_cols_cached = shared.columns.uncached_any == 0u;
  if (program_bytes != 0u && all_cols_cached) {
    bind_staged_columns<Tile>(programs, a.num_members, shared.columns, layout.recs_per_tile);
    __syncthreads();
  }
  auto fast_program = [&](uint32_t mi) {
    if (program_bytes != 0u) return programs[mi];
    return global_program(a, mi);
  };
  const uint32_t active_cols = shared.columns.count;
  const uint32_t dead_zero_mask = shared.dead_zero_mask;
  const uint32_t dead_const_mask = shared.dead_const_mask;
  const uint32_t dead_lin_mask = shared.dead_lin_mask;
  const uint32_t all_members_mask = (1u << a.num_members) - 1u;
  const uint64_t live_limit = live_pair_limit(a.source, a.round);
  const bool all_dead_clamped =
      ((dead_zero_mask | dead_const_mask | dead_lin_mask) == all_members_mask);
  const uint64_t effective_pairs =
      (all_dead_clamped && live_limit < a.pairs) ? live_limit : a.pairs;
  const bool skip_one = compact_skip_sample_one(a.max_active_cols);
  const uint32_t eval_x = compact_eval_x(sample, skip_one);
  const bjc::F128* lut = has_word_lut ? word_lut : nullptr;
  DeviceSlotFile<Tile> slots(cold_slots, tid);
  bool bad = false;
  uint64_t warp_id;
  if constexpr (pass_pairs > output_pairs) {
    warp_id = Tile::warp_index(warp, layout.recs_per_tile);
  } else if (layout.split_warps) {
    warp_id = 2ull * blockIdx.x + (warp & 1u) + 2ull * gridDim.x * (warp >> 1);
  } else {
    warp_id = uint64_t(blockIdx.x) * Tile::warps + warp;
  }
  const uint64_t total_warps = uint64_t(gridDim.x) * Tile::warps;

  auto accumulate = [&](uint32_t mi, bjc::F128 val) {
    if constexpr (Tile::reg_acc) {
      acc[mi] = bjc::f128_add(acc[mi], val);
    } else {
      const uint32_t idx = mi * Tile::threads + tid;
      const bjg::F128 prev = acc_smem[idx];
      acc_smem[idx] = {prev.lo ^ val.lo, prev.hi ^ val.hi};
    }
  };
  auto eval_members = [&](uint64_t pair, bool active, bool dead, bool warp_has_bad,
                          const DecodedRecord* recs, const WarpCachedColSampler<Tile>& col_sampler) {
    __syncwarp();
    if constexpr (pass_pairs > output_pairs) {
      const bool cached = all_cols_cached && !warp_has_bad;
      for (uint32_t mi = 0u; mi < a.num_members && !bad; ++mi) {
        const bool live = active && !(dead && ((dead_zero_mask >> mi) & 1u));
        if (!__any_sync(0xffffffffu, live)) continue;
        const RoundProgram program = cached ? fast_program(mi) : global_program(a, mi);
        const uint32_t width = compact_eval_width(program.prog.width, skip_one);
        for (uint32_t base = 0u; base < width; base += samples_per_pass) {
          bjc::F128 val{0, 0};
          if (live && base + sample < width) {
            const uint32_t x = compact_eval_x(base + sample, skip_one);
            if (cached) {
              val = eval_member_program_cached(a.meta, a.pub_tables, program.prog, x, slots,
                                               col_sampler, zero, program.words);
            } else {
              const SlowEvalRes res = eval_member_program_fallback<Tile>(
                  &a, program.prog, lut, pair, x, recs, cold_slots, tid, col_sampler, zero);
              bad = res.bad;
              val = res.val;
            }
          }
          if (!cached && __any_sync(0xffffffffu, bad)) {
            bad = true;
            break;
          }
          // Fold the two groups of eight into this pass's output lanes.
          val = bjc::f128_add(val, bjc::shuffle_xor(val, output_pairs));
          if (output_sample == base + sample) accumulate(mi, val);
        }
      }
    } else if (all_cols_cached && !warp_has_bad) {
      for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
        const bool skip_dead = dead && (((dead_zero_mask >> mi) & 1u) != 0u);
        if (__all_sync(0xffffffffu, !active || skip_dead)) continue;
        const RoundProgram program = fast_program(mi);
        if (active && !skip_dead && sample < compact_eval_width(program.prog.width, skip_one)) {
          const bjc::F128 val = eval_member_program_cached(
              a.meta, a.pub_tables, program.prog, eval_x, slots, col_sampler, zero, program.words);
          accumulate(mi, val);
        }
      }
    } else {
      for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
        const bool skip_dead = dead && (((dead_zero_mask >> mi) & 1u) != 0u);
        if (__all_sync(0xffffffffu, !active || skip_dead)) continue;
        const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
        if (active && !skip_dead && sample < compact_eval_width(prog.width, skip_one)) {
          const SlowEvalRes res = eval_member_program_fallback<Tile>(
              &a, prog, lut, pair, eval_x, recs, cold_slots, tid, col_sampler, zero);
          bad = res.bad;
          if (!bad) accumulate(mi, res.val);
        }
        if (__any_sync(0xffffffffu, bad)) {
          bad = true;
          break;
        }
      }
    }
    __syncwarp();
  };

  if constexpr (Tile::is_lane) {
    const uint32_t rec_const_cols = shared.columns.rec_const_count;
    const uint32_t dead_rec_const = shared.columns.dead_rec_const;
    const uint32_t dead_lane_dep = shared.columns.dead_lane_dep;
    const uint32_t lane_rem = a.source.lane_bits - 1u - a.round;
    const uint32_t shift_r = layout.lane_shift;
    const uint32_t recs_per_tile = layout.recs_per_tile;
    const uint32_t shift_rec_slots = Tile::lane_pair_bits - shift_r;
    const uint32_t sub_tiles = 1u << (lane_rem - shift_r);
    const unsigned rec_slot = slot >> shift_r;
    const unsigned lh_in_tile = slot & ((1u << shift_r) - 1u);
    const uint32_t rec_const_lo_end = rec_const_cols * recs_per_tile;
    const uint64_t total_recs = (effective_pairs + (1ull << lane_rem) - 1ull) >> lane_rem;
    const unsigned r_slot = s & (recs_per_tile - 1u);
    const unsigned r_lane = s >> shift_rec_slots;
    const unsigned r_stride = kWarpSize >> shift_rec_slots;
    // Preserve pair % gridDim.x == blockIdx.x on tiny final lane rounds (`<= 64` pairs) so
    // per-block partials match `bjc_compact_port_family_round_host`; coalesce larger domains.
    const bool block_strided = (lane_rem == 0u) && (effective_pairs <= 64ull);
    const uint64_t rec_step = block_strided ? total_warps : 1ull;
    const uint64_t g_first =
        block_strided ? (uint64_t(blockIdx.x) + uint64_t(gridDim.x) * warp)
                      : (warp_id * recs_per_tile);
    const uint64_t g_stride = total_warps * recs_per_tile;
    const WarpCachedColSampler<Tile> col_sampler{cache_lo,
                                                 cache_hi,
                                                 cache_bad_words,
                                                 cache_varies,
                                                 shared.columns.col_slot,
                                                 shared.columns.hi_slot,
                                                 layout.cached_cols,
                                                 rec_const_cols,
                                                 rec_const_lo_end,
                                                 recs_per_tile,
                                                 slot,
                                                 rec_slot,
                                                 remap_cols};
    DecodedRecord* slot_recs = warp_recs + rec_slot;

    for (uint64_t g_base = g_first; g_base < total_recs && !bad; g_base += g_stride) {
      bool rec_bad = false;
      if (s < recs_per_tile) {
        const uint64_t g_dec = g_base + uint64_t(s) * rec_step;
        if (g_dec < total_recs && g_dec < a.source.live) {
          rec_bad = !decode_record(a.source, static_cast<uint32_t>(g_dec), &warp_recs[s]);
        }
      }
      if (__any_sync(0xffffffffu, rec_bad)) {
        bad = true;
        break;
      }
      for (unsigned bw = sample; bw < kLaneBadWords; bw += samples_per_pass) {
        cache_bad_words[bw * Tile::pairs + slot] = 0u;
      }
      __syncwarp();

      // Fill record-constant columns once per record across all 32 warp lanes.
      const uint64_t g_r = g_base + uint64_t(r_slot) * rec_step;
      const bool active_r = g_r < total_recs;
      const bool dead_r = g_r >= a.source.live;
      const uint32_t fill_rc = dead_r ? dead_rec_const : rec_const_cols;
      const uint64_t flav_r =
          (!active_r || dead_r)
              ? 0ull
              : ((warp_recs[r_slot].local_flavour < 64u)
                     ? (1ull << warp_recs[r_slot].local_flavour)
                     : ~0ull);
      const uint64_t rep_pair = g_r << lane_rem;
      bool rc_col_bad = false;
      for (uint32_t idx = r_lane; active_r && idx < fill_rc; idx += r_stride) {
        const uint32_t c = shared.columns.list[idx];
        const uint8_t gf = shared.columns.gate_flavour(c);
        if (gf < kMaxSkipFlavours && ((flav_r >> gf) & 1ull) == 0ull) {
          continue;
        }
        const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
        bjc::F128 lo{0, 0}, hi{0, 0};
        bool col_bad = false;
        (void)eval_col_endpoints_lane(a, col, lut, rep_pair, &warp_recs[r_slot], &col_bad, &lo, &hi,
                                      zero);
        cache_lo[idx * recs_per_tile + r_slot] = {lo.lo, lo.hi};
        if (col_bad) {
          rc_col_bad = true;
          atomicOr(&cache_bad_words[(idx >> 5) * Tile::pairs + r_slot], 1u << (idx & 31u));
        }
      }
      const bool warp_rc_bad = __any_sync(0xffffffffu, rc_col_bad);
      __syncwarp();
      static_assert(kLaneBadWords % samples_per_pass == 0u);
      uint32_t saved_rec_bad[kLaneBadWords / samples_per_pass]{};
      if (warp_rc_bad) {
        for (unsigned bw = sample; bw < kLaneBadWords; bw += samples_per_pass) {
          saved_rec_bad[bw / samples_per_pass] = cache_bad_words[bw * Tile::pairs + slot];
        }
        if (sub_tiles > 1u) __syncwarp();
      }

      const uint64_t g_slot = g_base + uint64_t(rec_slot) * rec_step;
      const bool dead_slot = g_slot >= a.source.live;
      const uint32_t fill_lane_end = dead_slot ? (rec_const_cols + dead_lane_dep) : active_cols;
      const uint64_t flav_slot =
          (g_slot >= total_recs || dead_slot)
              ? 0ull
              : ((warp_recs[rec_slot].local_flavour < 64u)
                     ? (1ull << warp_recs[rec_slot].local_flavour)
                     : ~0ull);

      for (uint32_t sub = 0u; sub < sub_tiles && !bad; ++sub) {
        if (sub > 0u) {
          for (unsigned bw = sample; bw < kLaneBadWords; bw += samples_per_pass) {
            cache_bad_words[bw * Tile::pairs + slot] = saved_rec_bad[bw / samples_per_pass];
          }
          __syncwarp();
        }
        const uint64_t pair = (g_slot << lane_rem) | (uint64_t(sub) * Tile::pairs + lh_in_tile);
        const bool active = (g_slot < total_recs) && (pair < effective_pairs);
        bool sub_col_bad = false;
        for (uint32_t idx = rec_const_cols + sample; active && idx < fill_lane_end;
             idx += samples_per_pass) {
          const uint32_t c = shared.columns.list[idx];
          const uint8_t gf = shared.columns.gate_flavour(c);
          if (gf < kMaxSkipFlavours && ((flav_slot >> gf) & 1ull) == 0ull) {
            continue;
          }
          const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
          bjc::F128 lo{0, 0}, hi{0, 0};
          bool col_bad = false;
          const bool varies =
              eval_col_endpoints_lane(a, col, lut, pair, slot_recs, &col_bad, &lo, &hi, zero);
          const uint32_t off = rec_const_lo_end + (idx - rec_const_cols) * Tile::pairs + slot;
          cache_lo[off] = {lo.lo, lo.hi};
          const uint8_t h = shared.columns.hi_slot[idx];
          if (h != kUncachedSlot) {
            const bjc::F128 d_val = varies ? bjc::f128_add(lo, hi) : bjc::F128{0, 0};
            cache_hi[uint32_t(h) * Tile::pairs + slot] = {d_val.lo, d_val.hi};
          }
          if (col_bad) {
            sub_col_bad = true;
            atomicOr(&cache_bad_words[(idx >> 5) * Tile::pairs + slot], 1u << (idx & 31u));
          }
        }
        const bool warp_has_bad = warp_rc_bad || __any_sync(0xffffffffu, sub_col_bad);
        eval_members(pair, active, dead_slot, warp_has_bad, slot_recs, col_sampler);
      }
    }
  } else {
    const uint32_t dead_cols = shared.columns.dead_count;
    const unsigned eval_slot = triples ? unsigned(s >= Rec32Triples::primary) : slot;
    const WarpCachedColSampler<Tile> col_sampler{cache_lo,
                                                 cache_hi,
                                                 cache_bad_words,
                                                 cache_varies,
                                                 shared.columns.col_slot,
                                                 shared.columns.hi_slot,
                                                 layout.cached_cols,
                                                 0u,
                                                 0u,
                                                 Tile::pairs,
                                                 eval_slot,
                                                 eval_slot,
                                                 remap_cols};
    const DecodedRecord* recs =
        Tile::banked_zero ? nullptr : (warp_recs + eval_slot * Tile::records);
    const bool is_record_round = Tile::banked_zero || (a.round >= a.source.lane_bits);
    // Retain canonical 2-slot block ownership `(pair >> 1) % gridDim.x == blockIdx.x` on tiny
    // domains (`<= 64` pairs) across both 2-warp and 4-warp tiles so split-group and fault-block
    // tests see identical per-block partials; use coalesced contiguous warp tiles on larger domains.
    const bool small_strided = (effective_pairs <= 64ull);
    const uint64_t base_stride = uint64_t(gridDim.x) * 2ull;
    const uint64_t pair_step = small_strided ? (base_stride * (Tile::warps / 2u)) : 1ull;
    const uint64_t tile_first =
        small_strided
            ? (uint64_t(blockIdx.x) * 2ull + (warp & 1u) + uint64_t(warp >> 1) * base_stride)
            : (warp_id * output_pairs);
    const uint64_t tile_stride =
        small_strided ? (pair_step * output_pairs) : (total_warps * output_pairs);

    unsigned narrow = 0u;
    if constexpr (Tile::mixed_widths) {
      auto fits_eight = [&](unsigned mi) {
        return compact_eval_width(fast_program(mi).prog.width, skip_one) <= 4u;
      };
      if constexpr (Tile::warps == 4u) {
        if (fits_eight(1u) && fits_eight(2u)) narrow = 2u;
      } else if (a.num_members == 2u) {
        if (fits_eight(0u) && fits_eight(1u)) narrow = 2u;
      } else if (fits_eight(3u)) {
        narrow = 1u;
      }
    }
    auto more_tiles = [&](uint64_t base) {
      if constexpr (Tile::mixed_widths) return __syncthreads_or(base < effective_pairs) != 0;
      return base < effective_pairs;
    };

    // Triples fill stripes 0 and 2 together, then replace only stripe 0 with stripe 1.
    unsigned pass = 0u;
    bool cached_bad = false;
    for (uint64_t tile_base = tile_first; more_tiles(tile_base) && !bad;
         tile_base += tile_stride * (1u + pass), pass ^= unsigned(triples)) {
      const bool fill_both = triples && pass == 0u;
      const unsigned fill_slot = fill_both ? (s & 1u) : slot;
      const unsigned fill_lane = fill_both ? (s >> 1u) : sample;
      const unsigned fill_step = fill_both ? kWarpSize / 2u : Tile::samples;
      const uint64_t fill_pair = tile_base + fill_slot * (triples ? 2u * tile_stride : pair_step);
      const bool filling = fill_pair < effective_pairs;
      const bool fill_dead = fill_pair >= live_limit;
      DecodedRecord* fill_recs =
          Tile::banked_zero ? nullptr : (warp_recs + fill_slot * Tile::records);
      if constexpr (!Tile::banked_zero) {
        bool rec_bad = false;
        if (filling && !fill_dead && fill_lane == 0u) {
          rec_bad = !validate_pair_records(a, fill_pair, fill_recs);
        }
        bool any_rec_bad;
        if constexpr (Tile::mixed_widths) {
          any_rec_bad = __syncthreads_or(rec_bad) != 0;
        } else {
          any_rec_bad = __any_sync(0xffffffffu, rec_bad) != 0;
        }
        if (any_rec_bad) {
          bad = true;
          break;
        }
        __syncwarp();
      }
      const uint32_t fill_cols = fill_dead ? dead_cols : active_cols;
      const uint64_t flav_mask = (Tile::banked_zero || !filling || fill_dead)
                                     ? 0ull
                                     : pair_flavour_mask(a, fill_pair, fill_recs);
      (void)flav_mask;
      bool fill_col_bad = false;
      for (uint32_t idx = fill_lane; filling && idx < fill_cols; idx += fill_step) {
        const uint32_t c = record_cols[idx];
        if constexpr (!Tile::banked_zero) {
          const uint8_t gf = shared.columns.gate_flavour(c);
          if (gf < kMaxSkipFlavours && ((flav_mask >> gf) & 1ull) == 0ull) {
            continue;
          }
        }
        const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
        bjc::F128 lo{0, 0}, hi{0, 0};
        bool col_bad = false;
        bool varies;
        if constexpr (Tile::banked_zero) {
          varies = eval_col_endpoints_record<true>(a, col, lut, fill_pair, fill_recs, &col_bad, &lo,
                                                   &hi, zero);
        } else {
          varies = is_record_round
                       ? eval_col_endpoints_record(a, col, lut, fill_pair, fill_recs, &col_bad, &lo,
                                                   &hi, zero)
                       : eval_col_endpoints_lane_slow(a, col, lut, fill_pair, fill_recs, &col_bad,
                                                      &lo, &hi, zero);
        }
        if (col_bad) fill_col_bad = true;
        const uint32_t off = idx * Tile::pairs + fill_slot;
        cache_lo[off] = {lo.lo, lo.hi};
        cache_hi[off] = varies ? bjg::F128{lo.lo ^ hi.lo, lo.hi ^ hi.hi} : bjg::F128{0, 0};
        cache_varies[off] = col_bad ? 2u : (varies ? 1u : 0u);
      }
      const bool warp_has_bad = __any_sync(0xffffffffu, fill_col_bad) || (pass && cached_bad);
      cached_bad = warp_has_bad;
      if constexpr (triples) {
        __syncwarp();
        const uint64_t pair = tile_base + eval_slot * (2u - pass) * tile_stride;
        const unsigned first = pass * Tile::half;
        const unsigned x = eval_slot ? first + s - Tile::primary : s;
        const unsigned point = compact_eval_x(x, skip_one);
        const bool active = pair < effective_pairs && s < Tile::primary + Tile::half;
        const bool dead = pair >= live_limit;
        for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
          const RoundProgram program = fast_program(mi);
          const uint32_t width = compact_eval_width(program.prog.width, skip_one);
          bjc::F128 val{0, 0};
          if (active && !(dead && ((dead_zero_mask >> mi) & 1u)) && x < width) {
            if (all_cols_cached && !warp_has_bad) {
              val = eval_member_program_cached(a.meta, a.pub_tables, program.prog, point, slots,
                                               col_sampler, zero, program.words);
            } else {
              const SlowEvalRes res = eval_member_program_fallback<Tile>(
                  &a, program.prog, lut, pair, point, recs, cold_slots, tid, col_sampler, zero);
              bad = res.bad;
              val = res.val;
            }
          }
          val = Tile::fold(val, s, first);
          if (s < Tile::primary) accumulate(mi, val);
          if (__any_sync(0xffffffffu, bad)) {
            bad = true;
            break;
          }
        }
        __syncwarp();
      } else if constexpr (Tile::mixed_widths) {
        __syncwarp();
        const bool exchange =
            __syncthreads_and(filling && !fill_dead && !warp_has_bad && all_cols_cached &&
                              narrow != 0u) != 0;
        if (exchange) {
          // Each narrow warp reads all eight pairs; remaining warps visit two stripes per member.
          const bool gather = warp < narrow;
          const unsigned steps = gather ? 1u : 2u * (a.num_members - narrow);
          const unsigned x = gather ? sample % 4u : sample;
          for (unsigned step = 0u; step < steps; ++step) {
            unsigned mi;
            if constexpr (Tile::warps == 4u) {
              mi = gather ? warp + 1u : (step < 2u ? 0u : 3u);
            } else {
              mi = gather ? (narrow == 2u ? warp : 3u) : step / 2u;
            }
            const unsigned source = gather ? sample / 4u : warp - narrow + (step & 1u) * narrow;
            const int delta = int(source) - int(warp);
            auto sampler = col_sampler;
            sampler.lo += delta * int(layout.lo_entries_per_warp);
            sampler.hi += delta * int(layout.vary_cols * Tile::pairs);
            const RoundProgram program = fast_program(mi);
            bjc::F128 val{0, 0};
            if (x < compact_eval_width(program.prog.width, skip_one)) {
              val = eval_member_program_cached(a.meta, a.pub_tables, program.prog,
                                               compact_eval_x(x, skip_one), slots, sampler, zero,
                                               program.words);
            }
            if (gather) {
              if constexpr (Tile::warps == 4u) val = bjc::f128_add(val, bjc::shuffle_xor(val, 8));
              val = bjc::f128_add(val, bjc::shuffle_xor(val, 16));
            }
            if (!gather || sample < 4u) accumulate(mi, val);
          }
        } else {
          eval_members(fill_pair, filling, fill_dead, warp_has_bad, recs, col_sampler);
        }
        bad = __syncthreads_or(bad) != 0;
      } else {
        eval_members(fill_pair, filling, fill_dead, warp_has_bad, recs, col_sampler);
      }
    }
    if (blockIdx.x == 0u && warp == 0u && slot == 0u && !bad && all_dead_clamped &&
        live_limit < a.pairs && (dead_const_mask | dead_lin_mask) != 0u) {
      add_dead_tail_contributions<Tile>(a, shared, lut, live_limit, sample, eval_x, skip_one, tid,
                                        slots, acc, acc_smem, &bad, zero);
    }
  }

  if constexpr (Tile::reg_acc && Tile::warps > 1u) {
    if (warp >= 1u) {
      for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
        const bjc::F128 total = reduce_output_pairs<output_pairs>(acc[mi]);
        if (output_slot == 0u) {
          acc_smem[((warp - 1u) * a.num_members + mi) * Tile::samples + output_sample] =
              {total.lo, total.hi};
        }
      }
    }
  }
  if (bad) atomicOr(&shared.run_bad, 1u);
  __syncthreads();

  if (shared.run_bad != 0u) {
    if (tid == 0) device_latch(a.fault);
    zero_partials(a);
    return;
  }

  if (warp == 0u) {
    for (uint32_t mi = 0u; mi < a.num_members; ++mi) {
      const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
      const uint32_t eval_w = compact_eval_width(prog.width, skip_one);
      const uint64_t row = (uint64_t(mi) * a.blocks + blockIdx.x) * kCompactPortStride;
      if constexpr (Tile::reg_acc) {
        bjc::F128 total = reduce_output_pairs<output_pairs>(acc[mi]);
        if (output_slot == 0u) {
          if constexpr (Tile::warps > 1u) {
#pragma unroll
            for (unsigned w = 1u; w < Tile::warps; ++w) {
              const bjg::F128 ww =
                  acc_smem[((w - 1u) * a.num_members + mi) * Tile::samples + output_sample];
              total = bjc::f128_add(total, {ww.lo, ww.hi});
            }
          }
          a.partials[row + output_sample] = (output_sample < eval_w) ? total : bjc::F128{0, 0};
        }
        if constexpr (Tile::samples < kCompactPortStride) {
          if (s >= Tile::samples) {
            a.partials[row + s] = {0, 0};
          }
        }
      } else {
        bjc::F128 total{0, 0};
        if (s < eval_w) {
#pragma unroll
          for (unsigned w = 0; w < Tile::warps; ++w) {
#pragma unroll
            for (unsigned p = 0; p < Tile::pairs; ++p) {
              const unsigned lane = kWarpSize * w + s * Tile::pairs + p;
              const bjg::F128 v = acc_smem[mi * Tile::threads + lane];
              total = bjc::f128_add(total, {v.lo, v.hi});
            }
          }
        }
        a.partials[row + s] = total;
      }
    }
  }
}

constexpr uint32_t kMatColChunk = 16u;

// 3. `port_materialize_fold2`: materializes Bank A (witness rows [0, active_live_rows) and full
//    pushed rows [0, 2^{m - fold_steps})) for fold_steps == min(m, 2), and advances Tile & SplitEq.
__global__ void __launch_bounds__(kBlockThreads)
    port_materialize_fold2_kernel(CompactMaterializeFold2Args a, uint64_t zero) {
  static_assert(kBlockThreads == kCompactWordLutFields);
  __shared__ bjc::F128 word_lut[kCompactWordLutFields];
  __shared__ unsigned init_bad;

  if (threadIdx.x == 0) {
    init_bad = 0u;
    if (device_faulted(a.fault)) {
      init_bad = 1u;
    } else if (!source_dims_valid(a.source) ||
               !materialize_fold_steps_valid(a.source.record_bits, a.fold_steps) ||
               a.meta == nullptr || a.fold_state == nullptr ||
               ((a.num_witness_cols != 0u || a.num_pushed_cols != 0u) && a.dst_bank == nullptr) ||
               (a.fold_steps >= 1u && a.c0 == nullptr) ||
               (a.fold_steps == 2u && a.c1 == nullptr) ||
               (a.fold_steps != 0u && a.split_eq_count != 0u && a.pub_tables == nullptr) ||
               !bank_strides_fit(a.num_witness_cols,
                                 active_live_rows(a.source.live, a.fold_steps),
                                 a.dst_witness_stride, a.num_pushed_cols,
                                 pushed_domain_rows(a.source.record_bits, a.fold_steps),
                                 a.dst_pushed_stride) ||
               !materialize_src_pushed_valid(
                   a, pushed_domain_rows(a.source.record_bits, a.fold_steps))) {
      device_latch(a.fault);
      init_bad = 1u;
    }
  }
  __syncthreads();
  if (init_bad != 0u) return;

  const bool has_word_lut = (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  if (has_word_lut) {
    word_lut[threadIdx.x] = a.pub_tables[a.word_lut_offset + threadIdx.x];
    __syncthreads();
  }

  const bjc::F128* lut = has_word_lut ? word_lut : nullptr;
  const bjc::F128 c0 = (a.fold_steps >= 1u) ? *a.c0 : bjc::F128{0, 0};
  const bjc::F128 c1 = (a.fold_steps == 2u) ? *a.c1 : bjc::F128{0, 0};
  const bjc::F128 one_c0 = bjc::f128_add(bjc::F128{1, 0}, c0);
  const bjc::F128 one_c1 = bjc::f128_add(bjc::F128{1, 0}, c1);
  const bjc::F128 w00 = bjc::f128_mul(one_c0, one_c1, zero);
  const bjc::F128 w10 = bjc::f128_mul(c0, one_c1, zero);
  const bjc::F128 w01 = bjc::f128_mul(one_c0, c1, zero);
  const bjc::F128 w11 = bjc::f128_mul(c0, c1, zero);

  bool any_bad = false;
  const uint64_t j_tid = global_thread();
  const uint64_t j_stride = grid_stride();
  const uint64_t witness_rows = active_live_rows(a.source.live, a.fold_steps);

  if (a.num_witness_cols != 0u && witness_rows != 0ull) {
    // Decode each row's 1..4 records once and reuse them across `kMatColChunk` columns.
    const uint32_t c_start = blockIdx.y * kMatColChunk;
    const uint32_t c_end = (c_start + kMatColChunk < a.num_witness_cols) ? (c_start + kMatColChunk)
                                                                         : a.num_witness_cols;
    const uint32_t rec_count = 1u << a.fold_steps;
    for (uint64_t j = j_tid; j < witness_rows && !any_bad; j += j_stride) {
      DecodedRecord recs[4]{};
      const uint32_t base = static_cast<uint32_t>(j << a.fold_steps);
      for (uint32_t t = 0u; t < rec_count; ++t) {
        if (base + t < a.source.live && !decode_record(a.source, base + t, &recs[t])) {
          any_bad = true;
          break;
        }
      }
      for (uint32_t c = c_start; c < c_end && !any_bad; ++c) {
        const uint32_t col_idx = a.meta[a.witness_cols_at + c];
        if (col_idx >= a.num_cols) {
          any_bad = true;
          break;
        }
        const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
        if (!valid_bank_column(col, c, false)) {
          any_bad = true;
          break;
        }
        bool bad = false;
        const bjc::F128 val = eval_materialize_row_cached(a, col, lut, j, recs, w00, w10, w01, w11,
                                                          c0, &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[uint64_t(col.bank_col) * a.dst_witness_stride + j] = val;
      }
    }
  } else if (blockIdx.y == 0u) {
    // Validate every live record even when num_witness_cols == 0 (e.g. m == 0, nu == 0).
    for (uint64_t g = j_tid; g < a.source.live; g += j_stride) {
      DecodedRecord tmp{};
      if (!decode_record(a.source, static_cast<uint32_t>(g), &tmp)) {
        any_bad = true;
        break;
      }
    }
  }

  // Pushed columns: always full domain 2^{m - fold_steps}, independent of live.
  if (blockIdx.y == 0u) {
    const uint64_t pushed_rows = pushed_domain_rows(a.source.record_bits, a.fold_steps);
    for (uint32_t p = 0u; p < a.num_pushed_cols && !any_bad; ++p) {
      const uint32_t col_idx = a.meta[a.pushed_cols_at + p];
      if (col_idx >= a.num_cols) {
        any_bad = true;
        break;
      }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, p, true)) {
        any_bad = true;
        break;
      }
      const uint64_t dst_base = a.dst_pushed_base + uint64_t(col.bank_col) * a.dst_pushed_stride;
      for (uint64_t j = j_tid; j < pushed_rows && !any_bad; j += j_stride) {
        bool bad = false;
        const bjc::F128 val =
            (a.src_pushed_bank != nullptr)
                ? eval_materialize_pushed_from_bank(a, col, j, w00, w10, w01, w11, c0, c1, zero)
                : eval_materialize_row(a, col, lut, j, w00, w10, w01, w11, c0, &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[dst_base + j] = val;
      }
    }
  }

  if (any_bad) device_latch(a.fault);

  // Advance Tile & SplitEq for the newly bound record variable:
  // fold_steps == 1 binds k = 0 with c0; fold_steps == 2 binds k = 1 with c1.
  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && a.fold_steps != 0u && !any_bad) {
    const uint32_t k = a.fold_steps - 1u;
    const bjc::F128 bound_c = (a.fold_steps == 1u) ? c0 : c1;
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, bound_c, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                       bound_c, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 4. `port_pingpong_bind`: folds active Bank -> inactive Bank for record_round k >= 2
//    and advances Tile & SplitEq. Witness columns skip bank access when live == 0.
__device__ __forceinline__ bjc::F128 load_f128_opt(const bjc::F128* p, bool a16) {
  if (!a16) return *p;
  const ulonglong2 q = __ldg(reinterpret_cast<const ulonglong2*>(p));
  return {q.x, q.y};
}
__device__ __forceinline__ void store_f128_opt(bjc::F128* p, bjc::F128 v, bool a16) {
  if (a16) *reinterpret_cast<ulonglong2*>(p) = {v.lo, v.hi}; else *p = v;
}
__device__ __forceinline__ void fold_vec_warp_step(
    const ulonglong2* s, ulonglong2* d, uint64_t jw, bjc::F128 r, uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const bool odd = (lane & 1u) != 0u;
  const ulonglong2 q0 = __ldg(s + 2ull * jw + lane), q1 = __ldg(s + 2ull * jw + 32ull + lane);
  const bjc::F128 f0{q0.x, q0.y}, f1{q1.x, q1.y};
  const bjc::F128 peer = bjc::shuffle_xor(odd ? f0 : f1, 1);
  const bjc::F128 out = fold_pair(odd ? peer : f0, odd ? f1 : peer, r, zero);
  d[jw + ((lane & 1u) << 4) + (lane >> 1)] = {out.lo, out.hi};
}
__device__ __forceinline__ void fold_col_vec(
    const bjc::F128* sc, bjc::F128* dc, uint64_t full_warps, uint64_t dst_rows, uint64_t src_limit,
    const CompactPingPongBindArgs* a, const CompactColDesc* col, bool a16, bjc::F128 r,
    uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t j_stride = grid_stride();
  uint64_t jw = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
  if (a16) {
    const auto* sv = reinterpret_cast<const ulonglong2*>(sc);
    auto* dv = reinterpret_cast<ulonglong2*>(dc);
    for (; jw < full_warps; jw += j_stride) fold_vec_warp_step(sv, dv, jw, r, zero);
  }
  for (; jw < dst_rows; jw += j_stride) {
    const uint64_t j = jw + lane;
    if (j < dst_rows) {
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (col == nullptr || 2ull * j + 1ull < src_limit)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(*col, a->pub_tables, a->meta, a->fold_state);
      store_f128_opt(dc + j, fold_pair(v0, v1, r, zero), a16);
    }
  }
}

template <bool FlatSmall>
__global__ void __launch_bounds__(kBlockThreads)
    port_pingpong_bind_kernel(CompactPingPongBindArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  if (a.record_bits < 3u || a.record_bits > kCompactMaxRecordBits || a.record_round < 2u ||
      a.record_round >= a.record_bits || uint64_t(a.live) > (1ull << a.record_bits) ||
      a.meta == nullptr || a.fold_state == nullptr || a.challenge == nullptr ||
      (a.split_eq_count != 0u && a.pub_tables == nullptr) ||
      (((a.num_witness_cols != 0u && a.live != 0u) || a.num_pushed_cols != 0u) &&
       (a.src_bank == nullptr || a.dst_bank == nullptr))) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const uint64_t src_live = active_live_rows(a.live, a.record_round);
  const uint64_t dst_live = active_live_rows(a.live, a.record_round + 1u);
  const uint64_t dst_pushed = pushed_domain_rows(a.record_bits, a.record_round + 1u);
  if (!bind_strides_fit(a, src_live, dst_live, dst_pushed)) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const bjc::F128 r = *a.challenge;
  const bool a16 =
      ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
       15u) == 0u;
  bool any_bad = false;

  if constexpr (FlatSmall) {
    const uint64_t j_tid = global_thread(), j_stride = grid_stride();
    const uint64_t witness_total = uint64_t(a.num_witness_cols) * dst_live;
    for (uint64_t work = j_tid; work < witness_total; work += j_stride) {
      const uint32_t c = static_cast<uint32_t>(work / dst_live);
      const uint64_t j = work % dst_live;
      const uint32_t col_idx = a.meta[a.witness_cols_at + c];
      if (col_idx >= a.num_cols) { any_bad = true; break; }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, c, false)) { any_bad = true; break; }
      const bjc::F128* sc = a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride;
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (2ull * j + 1ull < src_live)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      store_f128_opt(a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride + j,
                     fold_pair(v0, v1, r, zero), a16);
    }
    const uint64_t pushed_total = uint64_t(a.num_pushed_cols) * dst_pushed;
    for (uint64_t work = j_tid; work < pushed_total && !any_bad; work += j_stride) {
      const uint32_t p = static_cast<uint32_t>(work / dst_pushed);
      const uint64_t j = work % dst_pushed;
      const bjc::F128* sc = a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride;
      store_f128_opt(a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    if (blockIdx.x == 0u) any_bad = (__syncthreads_or(any_bad) != 0);
  } else {
    __shared__ CompactColDesc s_col;
    __shared__ unsigned s_bad;
    if (dst_live != 0ull) {
      const uint64_t full_warps = (src_live / 2ull) & ~31ull;
      for (uint32_t c = blockIdx.y; c < a.num_witness_cols; c += gridDim.y) {
        if (threadIdx.x == 0u) {
          s_bad = 0u;
          const uint32_t col_idx = a.meta[a.witness_cols_at + c];
          const CompactColDesc col = (col_idx < a.num_cols)
                                         ? load_col_desc(a.meta, a.cols_at, col_idx)
                                         : CompactColDesc{};
          if (col_idx >= a.num_cols || !valid_bank_column(col, c, false)) {
            s_bad = 1u;
          } else {
            s_col = col;
          }
        }
        __syncthreads();
        if (s_bad != 0u) { any_bad = true; break; }
        const CompactColDesc col = s_col;
        fold_col_vec(a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride,
                     a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride, full_warps,
                     dst_live, src_live, &a, &col, a16, r, zero);
        if (c + gridDim.y < a.num_witness_cols) __syncthreads();
      }
    }
    const uint64_t pushed_full = dst_pushed & ~31ull;
    for (uint32_t p = blockIdx.y; p < a.num_pushed_cols && !any_bad; p += gridDim.y) {
      fold_col_vec(a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride,
                   a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride, pushed_full,
                   dst_pushed, 0ull, &a, nullptr, a16, r, zero);
    }
  }

  if (any_bad) device_latch(a.fault);

  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && !any_bad) {
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, r, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count,
                       a.record_round, r, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 5. `port_sender_endpoint`: evaluates sender wire fields at (l*, g*), folding lane affine
//    constants and substituting witness tails when live == 0 without reading final_bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_sender_endpoint_kernel(CompactSenderEndpointArgs a, uint64_t zero) {
  __shared__ unsigned bad_flag;
  if (threadIdx.x == 0) {
    bad_flag = 0u;
    if (device_faulted(a.fault)) {
      bad_flag = 1u;
    } else if (a.lane_bits > kCompactMaxLaneBits || a.meta == nullptr || a.fold_state == nullptr ||
               a.out == nullptr) {
      device_latch(a.fault);
      bad_flag = 1u;
    }
  }
  __syncthreads();
  if (bad_flag != 0u) {
    if (a.out != nullptr) {
      for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
        a.out[i] = {0, 0};
      }
    }
    return;
  }

  // Finish every warp's initialization check before reusing bad_flag for field errors.
  __syncthreads();
  bool local_bad = false;
  for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
    a.out[i] = eval_sender_field(a, i, &local_bad, zero);
  }
  if (local_bad) atomicOr(&bad_flag, 1u);
  __syncthreads();
  if (bad_flag != 0u) {
    if (threadIdx.x == 0) device_latch(a.fault);
    for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
      a.out[i] = {0, 0};
    }
  }
}

// Each (column, row) owns one destination. The stream orders reads from the opposite bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_pushed_prebank_kernel(CompactPushedPrebankArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  uint64_t dst_rows = 0ull;
  if (!pushed_prebank_valid(a, &dst_rows)) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const uint64_t total = uint64_t(a.num_pushed_cols) * dst_rows;
  if (total == 0ull) return;

  bool any_bad = false;
  if (a.is_fold != 0u) {
    const bjc::F128 r = *a.challenge;
    const uint32_t shift = a.source.lane_bits + a.source.record_bits - 1u - a.round;
    const uint64_t mask = dst_rows - 1ull;
    const bool a16 =
        ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
         15u) == 0u;
    if (a16 && dst_rows >= 32ull) {
      for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); w < total;
           w += grid_stride()) {
        const uint32_t p = static_cast<uint32_t>(w >> shift);
        fold_vec_warp_step(
            reinterpret_cast<const ulonglong2*>(a.src_bank + uint64_t(p) * a.src_stride),
            reinterpret_cast<ulonglong2*>(a.dst_bank + uint64_t(p) * a.dst_stride), w & mask, r,
            zero);
      }
      return;
    }
    for (uint64_t work = global_thread(); work < total; work += grid_stride()) {
      const uint32_t p = static_cast<uint32_t>(work >> shift);
      const uint64_t j = work & mask;
      const bjc::F128* sc = a.src_bank + uint64_t(p) * a.src_stride;
      store_f128_opt(a.dst_bank + uint64_t(p) * a.dst_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    return;
  }

  for (uint64_t work = global_thread(); work < total && !any_bad; work += grid_stride()) {
    const uint32_t p = static_cast<uint32_t>(work / dst_rows);
    const uint64_t j = work % dst_rows;
    const uint32_t col_idx = a.meta[a.pushed_cols_at + p];
    if (col_idx >= a.num_cols) {
      any_bad = true;
      break;
    }
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    if (!valid_bank_column(col, p, true) || ls != 0u || le != a.source.lane_bits) {
      any_bad = true;
      break;
    }
    bool bad = false;
    const bjc::F128 val = eval_pushed_prebank_init(a, col, j, &bad, zero);
    if (bad) {
      any_bad = true;
      break;
    }
    a.dst_bank[uint64_t(p) * a.dst_stride + j] = val;
  }
  if (any_bad) device_latch(a.fault);
}

}  // namespace compact_ports
}  // namespace bjg

extern "C" int bjg_compact_port_dict_fold(const bjc::compact_ports::CompactDictFoldArgs* args,
                                          void* stream) {
  if (args == nullptr || args->fold_state == nullptr || args->challenge == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t work = (args->round < args->lane_bits)
                            ? uint64_t(args->fold_job_count) *
                                  bjc::compact_ports::kCompactMaxChunkRadix
                            : 1ull;
  const unsigned blocks = bjg::grid_for(work);
  bjg::compact_ports::port_dict_fold_kernel<<<blocks, bjg::kBlockThreads, 0,
                                              static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

template <typename Tile>
static bool try_launch_round(const bjc::compact_ports::CompactFamilyRoundArgs& args,
                             cudaStream_t queue) {
  using namespace bjg::compact_ports;
  if (!Tile::fits(args)) return false;
  const uint32_t smem = compute_round_smem_layout<Tile>(args).total_bytes;
  if (smem > Tile::smem_limit) return false;
  port_family_round_kernel<Tile><<<args.blocks, Tile::threads, smem, queue>>>(args, 0ull);
  return true;
}

extern "C" int bjg_compact_port_family_round(const bjc::compact_ports::CompactFamilyRoundArgs* args,
                                             void* stream) {
  if (args == nullptr || args->blocks == 0u ||
      args->blocks > bjc::compact_ports::kCompactMaxBlocks || args->num_members == 0u ||
      args->num_members > bjc::compact_ports::kCompactMaxFusedMembers || args->max_width == 0u ||
      args->max_width > bjc::compact_ports::kCompactPortStride || args->partials == nullptr ||
      args->meta == nullptr || args->fold_state == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  using namespace bjg::compact_ports;
  const auto queue = static_cast<cudaStream_t>(stream);
  if (try_launch_round<LaneHot16Pairs4W>(*args, queue) ||
      try_launch_round<LaneHot16Pairs2W>(*args, queue) ||
      try_launch_round<LaneTileHot4W>(*args, queue) ||
      try_launch_round<LaneTileHot2W>(*args, queue) ||
      try_launch_round<LaneTileCold4W>(*args, queue) ||
      try_launch_round<LaneCold16Pairs2W>(*args, queue) ||
      try_launch_round<LaneTileCold2W>(*args, queue) ||
      try_launch_round<LaneTileCold1W>(*args, queue) ||
      try_launch_round<RecTile4Hot>(*args, queue) ||
      try_launch_round<RecTile4Cold>(*args, queue) ||
      try_launch_round<Rec8Mixed>(*args, queue) ||
      try_launch_round<RecTile8Hot>(*args, queue) ||
      try_launch_round<RecTile8Cold>(*args, queue) ||
      try_launch_round<Rec16MixedHot>(*args, queue) ||
      try_launch_round<RecTile16Hot4W>(*args, queue) ||
      try_launch_round<Rec16ZeroHot>(*args, queue) ||
      try_launch_round<RecTile16Hot>(*args, queue) ||
      try_launch_round<Rec16Mixed>(*args, queue) ||
      try_launch_round<RecTile16Reg4Cold4W>(*args, queue) ||
      try_launch_round<Rec16ZeroCold>(*args, queue) ||
      try_launch_round<RecTile16Cold>(*args, queue) ||
      try_launch_round<Rec32TriplesHot>(*args, queue) ||
      try_launch_round<RecTile32Reg4Hot4W>(*args, queue) ||
      try_launch_round<Rec32Triples>(*args, queue) ||
      try_launch_round<RecTile32Reg4Cold4W>(*args, queue) ||
      try_launch_round<Rec32ZeroHot>(*args, queue) ||
      try_launch_round<Rec32ShortHot>(*args, queue) ||
      try_launch_round<RecTile32RegHot>(*args, queue) ||
      try_launch_round<Rec32Zero>(*args, queue) ||
      try_launch_round<Rec32Short>(*args, queue) ||
      try_launch_round<RecTile32RegCold>(*args, queue) ||
      try_launch_round<RecTile32MemHot>(*args, queue) ||
      try_launch_round<RecTile32MemCold>(*args, queue)) {
    return int(cudaGetLastError());
  }
  return int(cudaErrorInvalidConfiguration);
}

extern "C" int bjg_compact_port_materialize_fold2(
    const bjc::compact_ports::CompactMaterializeFold2Args* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      !bjc::compact_ports::materialize_fold_steps_valid(args->source.record_bits,
                                                        args->fold_steps)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t witness_rows =
      bjc::compact_ports::active_live_rows(args->source.live, args->fold_steps);
  const uint64_t pushed_rows =
      bjc::compact_ports::pushed_domain_rows(args->source.record_bits, args->fold_steps);
  uint64_t row_work = (args->num_witness_cols == 0u) ? uint64_t(args->source.live) : witness_rows;
  if (args->num_pushed_cols != 0u && pushed_rows > row_work) row_work = pushed_rows;
  const unsigned blocks_x = bjg::grid_for(row_work);
  const unsigned blocks_y =
      (args->num_witness_cols != 0u && witness_rows != 0ull)
          ? (args->num_witness_cols + bjg::compact_ports::kMatColChunk - 1u) /
                bjg::compact_ports::kMatColChunk
          : 1u;
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_materialize_fold2_kernel<<<grid, bjg::kBlockThreads, 0,
                                                      static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                           0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pingpong_bind(
    const bjc::compact_ports::CompactPingPongBindArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->challenge == nullptr || args->record_bits < 3u ||
      args->record_bits > bjc::compact_ports::kCompactMaxRecordBits || args->record_round < 2u ||
      args->record_round >= args->record_bits) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t dst_live =
      bjc::compact_ports::active_live_rows(args->live, args->record_round + 1u);
  const uint64_t dst_pushed =
      bjc::compact_ports::pushed_domain_rows(args->record_bits, args->record_round + 1u);
  const uint64_t witness_rows = (args->num_witness_cols != 0u) ? dst_live : 0ull;
  const uint64_t pushed_rows = (args->num_pushed_cols != 0u) ? dst_pushed : 0ull;
  const uint64_t row_work = (witness_rows > pushed_rows) ? witness_rows : pushed_rows;
  const auto queue = static_cast<cudaStream_t>(stream);
  if (row_work < bjg::kBlockThreads) {
    const uint64_t wt = uint64_t(args->num_witness_cols) * dst_live;
    const uint64_t pt = uint64_t(args->num_pushed_cols) * dst_pushed;
    bjg::compact_ports::port_pingpong_bind_kernel<true>
        <<<bjg::grid_for(wt > pt ? wt : pt), bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
    return int(cudaGetLastError());
  }
  const uint32_t active_w = (dst_live != 0ull) ? args->num_witness_cols : 0u;
  const uint32_t max_cols =
      (active_w > args->num_pushed_cols) ? active_w : args->num_pushed_cols;
  const unsigned blocks_y = (max_cols != 0u) ? ((max_cols < 256u) ? max_cols : 256u) : 1u;
  constexpr uint64_t kVecRows = uint64_t(bjg::kBlockThreads) * 4ull;
  const uint64_t bx = (row_work + kVecRows - 1ull) / kVecRows;
  const unsigned blocks_x = (blocks_y >= 32u)
      ? unsigned(bx < bjg::kMaxBlocks ? (bx == 0ull ? 1ull : bx) : bjg::kMaxBlocks)
      : bjg::grid_for(row_work);
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_pingpong_bind_kernel<false>
      <<<grid, bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_sender_endpoint(
    const bjc::compact_ports::CompactSenderEndpointArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->out == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if (args->num_fields == 0u && args->lane_bits <= bjc::compact_ports::kCompactMaxLaneBits) {
    return int(cudaSuccess);
  }
  bjg::compact_ports::port_sender_endpoint_kernel<<<1, bjg::kBlockThreads, 0,
                                                    static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                         0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pushed_prebank(
    const bjc::compact_ports::CompactPushedPrebankArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  uint64_t dst_rows = 0ull;
  if (!bjc::compact_ports::pushed_prebank_valid(*args, &dst_rows)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t work = uint64_t(args->num_pushed_cols) * dst_rows;
  if (work == 0ull) return int(cudaSuccess);
  const unsigned blocks = bjg::grid_for(work);
  bjg::compact_ports::port_pushed_prebank_kernel<<<blocks, bjg::kBlockThreads, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                        0ull);
  return int(cudaGetLastError());
}
