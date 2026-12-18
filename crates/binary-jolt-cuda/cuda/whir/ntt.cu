// WHIR position-major F128 encoding and sparse transpose follow
// `Encoder::forward` and `Encoder::transpose` in `crates/binary-jolt-pcs/src/ntt.rs`.
// See the credits there and `crates/binary-jolt-pcs/THIRD_PARTY_NOTICES.md`.
// Element `p * 2^lanes_log + lane` is lane `lane` of position `p`. Layer `l` pairs
// positions `p` and `p + 2^l` inside runs of `2^(l+1)` positions; the run starting
// at `r 2^(l+1)` sums the constants for layer `l` over the set bits `i` of `r`.
// `EncodeCommitRequest::layer_bases` supplies `code_log - l - 1` constants. A butterfly
// is `top += t bot; bot += top`. See src/device/whir/kernels.rs for the argument structs.

#include <cstdint>
#include <cuda_runtime.h>

#include "preload.cuh"

#include "f128.cuh"
#include "merkle.cuh"

using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;
using TileField = bjc::F128Lanes<16>;

constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;
constexpr uint32_t SCATTER_LAYERS = 3;
// The forward transform fuses one layer more: radix 16 keeps its rows in 142
// registers without spilling, and each pass saved is a full codeword round trip.
constexpr uint32_t REGISTER_LAYERS = 4;
// Longer forward passes run through shared memory: a tile is the 2^count
// positions of one pass group by consecutive elements below them.
constexpr uint32_t MAX_TILE_LAYERS = 9;
constexpr unsigned TILE_INNER_LOG = 3;

struct WhirTransformArgs {
  F128* codeword;
  const F128* bases;
  const F128* message;
  uint64_t message_len;
  uint64_t code_len;
  uint64_t bases_len;
  uint32_t code_log;
  uint32_t lanes_log;
  uint32_t stride;
  uint32_t high;
  uint32_t count;
  uint32_t blocks;
};

struct WhirTransformMerkleArgs {
  F128* codeword;
  const F128* bases;
  const F128* message;
  uint64_t* nodes;
  uint64_t message_len;
  uint64_t code_len;
  uint64_t bases_len;
  uint64_t nodes_len;
  uint64_t leaves;
  uint32_t code_log;
  uint32_t lanes_log;
  uint32_t stride;
  uint32_t high;
  uint32_t count;
  uint32_t digest_pad;
  uint32_t blocks;
  uint32_t reserved;
};

struct WhirZeroArgs {
  F128* domain;
  uint64_t domain_len;
  uint32_t blocks;
  uint32_t reserved;
};

struct WhirScatterArgs {
  F128* domain;
  const uint64_t* positions;
  const F128* coefficients;
  const F128* bases;
  uint64_t domain_len;
  uint64_t count;
  uint64_t bases_len;
  uint32_t code_log;
  uint32_t stride;
  uint32_t layers;
  uint32_t blocks;
};

struct WhirMergeArgs {
  uint64_t scale[2];
  const F128* domain;
  F128* weight;
  uint64_t domain_len;
  uint64_t message_len;
  uint32_t blocks;
  uint32_t reserved;
};

struct WhirInterleaveArgs {
  F128* target;
  const F128* even;
  const F128* odd;
  uint64_t even_len;
  uint64_t odd_len;
  uint64_t half;
  uint32_t blocks;
  uint32_t reserved;
};

static_assert(sizeof(WhirZeroArgs) == 3 * 8, "WhirZeroArgs layout");
static_assert(sizeof(WhirInterleaveArgs) == 7 * 8, "WhirInterleaveArgs layout");
static_assert(sizeof(WhirScatterArgs) == 9 * 8, "WhirScatterArgs layout");
static_assert(sizeof(WhirMergeArgs) == 7 * 8, "WhirMergeArgs layout");
static_assert(sizeof(WhirTransformArgs) == 6 * 8 + 6 * 4, "WhirTransformArgs layout");
static_assert(sizeof(WhirTransformMerkleArgs) == 13 * 8, "WhirTransformMerkleArgs layout");

__host__ __device__ constexpr unsigned basis_offset(unsigned code_log, unsigned layer) {
  return layer * (2 * code_log - 1 - layer) / 2;
}

__device__ __forceinline__ F128 twiddle(const F128* basis, uint64_t run) {
  F128 sum{0, 0};
  for (unsigned bit = 0; run != 0; ++bit, run >>= 1) {
    if (run & 1) sum = f128_add(sum, basis[bit]);
  }
  return sum;
}

__device__ __forceinline__ F128 tile_twiddle(const F128* basis, uint64_t run, F128 sum = {}) {
  while (run != 0) {
    const unsigned bit = __ffsll(run) - 1;
    sum = f128_add(sum, basis[bit]);
    run &= run - 1;
  }
  return sum;
}

__device__ __forceinline__ F128 mul_one_limb(uint64_t t, F128 value) {
  const uint64_t product[4] = {
      bjc::clmad_lo(t, value.lo),
      bjc::clmad_hi(t, value.lo, bjc::clmad_lo(t, value.hi)),
      bjc::clmad_hi(t, value.hi),
      0,
  };
  return bjc::f128_reduce(product);
}

// The first two production layers have one-limb twiddles. Keep the full
// product for any supplied basis that uses the high limb.
__device__ __forceinline__ F128 twiddle_product(F128 t, F128 value, bool narrow_layer) {
  if (!narrow_layer || t.hi != 0) return f128_mul(t, value);
  if (t.lo == 0) return F128{};
  return mul_one_limb(t.lo, value);
}

// In a fused pass `base` has no bits in `lo..=high`, so row `j`'s run at layer
// `lo + h` is `(base >> (high + 1)) << (COUNT - 1 - h) | j >> (h + 1)`, two
// disjoint bit ranges. Its twiddle is the outer part, summed once per layer,
// plus the static basis elements of `j >> (h + 1)`: the same XOR terms as
// `twiddle` over the whole run, regrouped.
template <unsigned COUNT>
__device__ __forceinline__ F128 inner_twiddle(F128 outer, const F128* basis, unsigned h,
                                              unsigned j) {
#pragma unroll
  for (unsigned bit = 0; bit + 1 + h < COUNT; ++bit) {
    if ((j >> (h + 1 + bit)) & 1) outer = f128_add(outer, basis[bit]);
  }
  return outer;
}

// Layers `high` down to `high - COUNT + 1`. Work item `t` is lane `t mod 2^lanes_log`
// of the group of `2^COUNT` positions that agree outside bits `lo..=high`; a warp
// shares one group, so its twiddles are uniform.
template <unsigned COUNT, bool FROM_MESSAGE = false>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_transform(WhirTransformArgs args) {
  constexpr unsigned ROWS = 1u << COUNT;
  const unsigned lo = args.high + 1 - COUNT;
  const uint64_t lane_mask = (uint64_t(1) << args.lanes_log) - 1;
  const uint64_t low_mask = (uint64_t(1) << lo) - 1;
  const uint64_t work = args.code_len >> COUNT;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < work; t += step) {
    const uint64_t lane = t & lane_mask;
    const uint64_t group = t >> args.lanes_log;
    const uint64_t base = (group & low_mask) | ((group >> lo) << (args.high + 1));
    F128 v[ROWS];
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      const uint64_t index = ((base + (uint64_t(j) << lo)) << args.lanes_log) | lane;
      if constexpr (FROM_MESSAGE) {
        v[j] = args.message[index & (args.message_len - 1)];
      } else {
        v[j] = args.codeword[index];
      }
    }
#pragma unroll
    for (unsigned h = COUNT; h-- > 0;) {
      const unsigned layer = lo + h;
      const F128* basis = args.bases + basis_offset(args.code_log, layer);
      const F128 outer = twiddle(basis + (COUNT - 1 - h), base >> (args.high + 1));
#pragma unroll
      for (unsigned j = 0; j < ROWS; ++j) {
        if ((j >> h) & 1) continue;
        const F128 t = inner_twiddle<COUNT>(outer, basis, h, j);
        const unsigned k = j | (1u << h);
        v[j] = f128_add(v[j], twiddle_product(t, v[k], layer < 2));
        v[k] = f128_add(v[k], v[j]);
      }
    }
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      args.codeword[((base + (uint64_t(j) << lo)) << args.lanes_log) | lane] = v[j];
    }
  }
}

// Layers `high` down to `lo = high + 1 - COUNT` through shared memory, for
// `COUNT` in 5..=MAX_TILE_LAYERS. With `inner_log = lanes_log + lo`, element
// `(group << (inner_log + COUNT)) | (j << inner_log) | inner` is row `j` of its
// tile. The tile index splits into the chunk of inner elements and the pass
// group, which is also the run bits above `high`.
//
// Each phase holds consecutive layer bits in registers. A thread owns all
// settings of those bits for one inner index and one setting of the other row
// bits. These cells are disjoint across threads. Each barrier transfers cell
// ownership between phases without a race.
//
// Twiddle `(1 << (COUNT - 1 - h)) - 1 + m` is layer `lo + h`'s for rows with
// `j >> (h + 1) = m`: `twiddle` of the run `(group << (COUNT - 1 - h)) | m`, the
// basis terms of the register kernel's outer and inner parts together.
template <unsigned COUNT>
struct Tile {
  static constexpr unsigned ROWS = 1u << COUNT;
  // A nine-layer tile needs four inner elements to stay below 48 KiB.
  static constexpr unsigned INNER_LOG = COUNT == 9 ? 2 : TILE_INNER_LOG;
  static constexpr unsigned INNER = 1u << INNER_LOG;
  static constexpr unsigned ELEMENTS = ROWS * INNER;
  static constexpr unsigned PHASE_LAYERS = COUNT >= 8 ? 3 : 2;
  static constexpr unsigned PHASE_ROWS = 1u << PHASE_LAYERS;
  static constexpr unsigned THREADS = ELEMENTS / PHASE_ROWS;
  static constexpr unsigned PHASES = (COUNT + PHASE_LAYERS - 1) / PHASE_LAYERS;
  static constexpr unsigned HEAD_TWIDDLES = PHASE_ROWS - 1;
  static constexpr size_t SHARED = (ELEMENTS + ROWS - 1) * sizeof(F128);
  static_assert(SHARED <= 49152, "unfused tile stays within 48 KiB static shared memory");
  // Blocks the 100 KiB SMEM per SM (sm_89, sm_120) holds with 1 KiB per-block
  // reservation, capped at 1024 threads/SM (64 regs/thread) to avoid spilling.
  static constexpr unsigned SMEM_BLOCKS = 101376 / (SHARED + 1024);
  static constexpr unsigned REG_BLOCKS = 1024 / THREADS;
  static constexpr unsigned BLOCKS = SMEM_BLOCKS < REG_BLOCKS ? SMEM_BLOCKS : REG_BLOCKS;
};

constexpr size_t SM120_STATIC_SMEM = 49152;
constexpr size_t SM120_MAX_DYNAMIC_SMEM = 101376;

// Final-pass forward NTT fused with Merkle leaf + first-parent hashing. Each
// tile covers `2^COUNT` contiguous leaves of `2^INNER_LOG` elements (all lanes),
// hashing directly from shared memory before the codeword leaves the SM.
template <unsigned COUNT, unsigned INNER_LOG_VAL>
struct FusedTile {
  static constexpr unsigned ROWS = 1u << COUNT;
  static constexpr unsigned INNER_LOG = INNER_LOG_VAL;
  static constexpr unsigned INNER = 1u << INNER_LOG;
  static constexpr unsigned ELEMENTS = ROWS * INNER;
  static constexpr unsigned PHASE_LAYERS = ELEMENTS >= 2048 ? 3 : 2;
  static constexpr unsigned PHASE_ROWS = 1u << PHASE_LAYERS;
  static constexpr unsigned THREADS = ELEMENTS / PHASE_ROWS;
  static constexpr unsigned PHASES = (COUNT + PHASE_LAYERS - 1) / PHASE_LAYERS;
  static constexpr unsigned HEAD_TWIDDLES = PHASE_ROWS - 1;
  static constexpr size_t SHARED =
      (ELEMENTS + ROWS - 1) * sizeof(TileField) + ROWS * bjc::whir::DIGEST_LANES * sizeof(uint64_t);
  static_assert(SHARED <= SM120_MAX_DYNAMIC_SMEM,
                "fused tile exceeds SM120 99 KiB dynamic shared memory limit");
  // Cap resident threads at 512/SM (128 regs/thread) so Keccak-f[1600] never spills.
  static constexpr unsigned SMEM_BLOCKS = SM120_MAX_DYNAMIC_SMEM / (SHARED + 1024);
  static constexpr unsigned REG_BLOCKS = 512 / THREADS;
  static constexpr unsigned BLOCKS = SMEM_BLOCKS < REG_BLOCKS ? SMEM_BLOCKS : REG_BLOCKS;
  static_assert(BLOCKS >= 1, "fused tile must fit at least one block per SM");
};
// Blocks of one tile launch; a codeword with more tiles loops over them.
constexpr uint64_t MAX_TILE_GRID = uint64_t(1) << 20;

__device__ __forceinline__ void butterfly(F128& top, F128& bottom, F128 t,
                                           bool narrow_layer = false) {
  top = f128_add(top, twiddle_product(t, bottom, narrow_layer));
  bottom = f128_add(bottom, top);
}

template <unsigned WIDTH>
__device__ __forceinline__ unsigned phase_row(unsigned thread_rows, unsigned low, unsigned k) {
  const unsigned mask = (1u << low) - 1;
  return ((thread_rows >> low) << (low + WIDTH)) | (k << low) | (thread_rows & mask);
}

template <class Shape>
__device__ __forceinline__ unsigned tile_index(unsigned row, unsigned inner) {
  if constexpr (Shape::INNER == 4) {
    // Pair the two four-thread row groups in each 128-byte shared transaction.
    // Their rows differ in bit 0 except when the phase uses the low row bits.
    row ^= (row >> Shape::PHASE_LAYERS) & 1;
  }
  return (row << Shape::INNER_LOG) | inner;
}

// First-pass cosets read the same message stripe. Put their tiles near one
// another to reuse those loads while keeping four adjacent output stripes.
__device__ __forceinline__ uint64_t interleave_coset_tiles(uint64_t t, unsigned chunks_log,
                                                          unsigned group_log) {
  const unsigned nearby_log = chunks_log < 2 ? chunks_log : 2;
  const uint64_t nearby_mask = (uint64_t(1) << nearby_log) - 1;
  const uint64_t group = (t >> nearby_log) & ((uint64_t(1) << group_log) - 1);
  const uint64_t chunk = (t & nearby_mask) | ((t >> group_log) & ~nearby_mask);
  return (group << chunks_log) | chunk;
}

template <unsigned COUNT, bool FROM_MESSAGE = false, bool NARROW_TAIL = false>
__global__ void __launch_bounds__(Tile<COUNT>::THREADS, Tile<COUNT>::BLOCKS)
    binary_jolt_whir_transform_tile(WhirTransformArgs args) {
  using Shape = Tile<COUNT>;
  extern __shared__ TileField tile_memory[];
  TileField* const tile = tile_memory;
  TileField* const twiddles = tile + Shape::ELEMENTS;
  auto* const output = reinterpret_cast<TileField*>(args.codeword);
  const auto* const input = reinterpret_cast<const TileField*>(args.message);
  const unsigned lo = args.high + 1 - COUNT;
  const unsigned inner_log = args.lanes_log + lo;
  const unsigned chunks_log = inner_log - Shape::INNER_LOG;
  const unsigned group_log = args.code_log - args.high - 1;
  const uint64_t tiles = args.code_len >> (COUNT + Shape::INNER_LOG);
  const unsigned inner = threadIdx.x & (Shape::INNER - 1);
  const unsigned thread_rows = threadIdx.x >> Shape::INNER_LOG;
  for (uint64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const uint64_t index = FROM_MESSAGE ? interleave_coset_tiles(t, chunks_log, group_log) : t;
    const uint64_t group = index >> chunks_log;
    const uint64_t origin = (group << (inner_log + COUNT)) |
                            ((index & ((uint64_t(1) << chunks_log) - 1)) << Shape::INNER_LOG) |
                            inner;
    // Each layer's m=0 entry holds the group contribution for all its rows.
    if (threadIdx.x < COUNT) {
      const unsigned level = threadIdx.x;
      const F128* basis = args.bases + basis_offset(args.code_log, args.high - level);
      const F128 outer = tile_twiddle(basis + level, group);
      const unsigned first = (1u << level) - 1;
      twiddles[first] = {outer.lo, outer.hi};
      if (level < Shape::PHASE_LAYERS) {
        for (unsigned m = 1; m <= first; ++m) {
          const F128 value = tile_twiddle(basis, m, outer);
          twiddles[first + m] = {value.lo, value.hi};
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned offset = 0; offset < Shape::ROWS - 1; offset += Shape::THREADS) {
      const unsigned i = threadIdx.x + offset;
      if (i < Shape::HEAD_TWIDDLES || i >= Shape::ROWS - 1) continue;
      const unsigned level = 31 - __clz(i + 1);
      const unsigned first = (1u << level) - 1;
      const unsigned m = i - first;
      if (m != 0) {
        const F128* basis = args.bases + basis_offset(args.code_log, args.high - level);
        const auto outer = twiddles[first];
        const F128 value = tile_twiddle(basis, m, {outer.lo, outer.hi});
        twiddles[i] = {value.lo, value.hi};
      }
    }
#pragma unroll
    for (unsigned phase = 0; phase < Shape::PHASES; ++phase) {
      const unsigned end = COUNT - phase * Shape::PHASE_LAYERS;
      const unsigned low = end > Shape::PHASE_LAYERS ? end - Shape::PHASE_LAYERS : 0;
      const unsigned j0 = phase_row<Shape::PHASE_LAYERS>(thread_rows, low, 0);
      F128 v[Shape::PHASE_ROWS];
#pragma unroll
      for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
        const unsigned row = j0 | (k << low);
        if (phase == 0) {
          const uint64_t address = origin | (uint64_t(row) << inner_log);
          const auto value = input[FROM_MESSAGE ? address & (args.message_len - 1) : address];
          v[k] = {value.lo, value.hi};
        } else {
          const auto value = tile[tile_index<Shape>(row, inner)];
          v[k] = {value.lo, value.hi};
        }
      }
#pragma unroll
      for (unsigned local = Shape::PHASE_LAYERS; local-- > 0;) {
        const unsigned h = low + local;
        if (h >= end) continue;
        const unsigned first = (1u << (COUNT - 1 - h)) - 1;
#pragma unroll
        for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
          if ((k >> local) & 1) continue;
          const unsigned m = (j0 | (k << low)) >> (h + 1);
          const unsigned bottom = k | (1u << local);
          if (phase == 0 && (k >> (local + 1)) == 0 && group == 0) {
            v[bottom] = f128_add(v[bottom], v[k]);
          } else {
            const auto value = twiddles[first + m];
            butterfly(v[k], v[bottom], {value.lo, value.hi}, NARROW_TAIL && lo + h < 2);
          }
        }
      }
#pragma unroll
      for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
        const unsigned row = j0 | (k << low);
        const TileField value{v[k].lo, v[k].hi};
        if (phase + 1 == Shape::PHASES) {
          output[origin | (uint64_t(row) << inner_log)] = value;
        } else {
          tile[tile_index<Shape>(row, inner)] = value;
        }
      }
      if (phase + 1 < Shape::PHASES) __syncthreads();
    }
    // The next tile rewrites cells and twiddles this one read.
    if (t + gridDim.x < tiles) __syncthreads();
  }
}

template <class Shape>
__device__ __forceinline__ unsigned fused_tile_index(unsigned row, unsigned inner) {
  return (row << Shape::INNER_LOG) | (inner ^ (row & (Shape::INNER - 1)));
}

template <unsigned INNER>
__device__ __forceinline__ void hash_tile_leaf(const TileField* tile, unsigned row, uint32_t pad,
                                               uint64_t digest[4]) {
  uint64_t state[25] = {};
  unsigned lane = 0;
#pragma unroll
  for (unsigned f = 0; f < INNER; ++f) {
    const TileField val = tile[(row * INNER) | (f ^ (row & (INNER - 1)))];
    state[lane++] ^= val.lo;
    if (lane == bjc::SHA3_RATE) {
      bjc::whir::keccak_permute_compact(state);
      lane = 0;
    }
    state[lane++] ^= val.hi;
    if (lane == bjc::SHA3_RATE) {
      bjc::whir::keccak_permute_compact(state);
      lane = 0;
    }
  }
  state[lane] ^= pad;
  state[bjc::SHA3_RATE - 1] ^= 0x8000000000000000ull;
  bjc::whir::keccak_permute_compact(state);
#pragma unroll
  for (unsigned i = 0; i < bjc::whir::DIGEST_LANES; ++i) digest[i] = state[i];
}

__device__ __forceinline__ void hash_pair_digest(const uint64_t pair[8], uint32_t pad,
                                                 uint64_t digest[4]) {
  uint64_t state[25] = {};
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) state[i] = pair[i];
  state[8] = pad;
  state[bjc::SHA3_RATE - 1] = 0x8000000000000000ull;
  bjc::whir::keccak_permute_compact(state);
#pragma unroll
  for (unsigned i = 0; i < bjc::whir::DIGEST_LANES; ++i) digest[i] = state[i];
}

template <unsigned COUNT, unsigned INNER_LOG, bool FROM_MESSAGE = false>
__global__ void __launch_bounds__(FusedTile<COUNT, INNER_LOG>::THREADS,
                                  FusedTile<COUNT, INNER_LOG>::BLOCKS)
    binary_jolt_whir_transform_merkle(WhirTransformMerkleArgs args) {
  using Shape = FusedTile<COUNT, INNER_LOG>;
  extern __shared__ TileField tile_memory[];
  TileField* const tile = tile_memory;
  TileField* const twiddles = tile + Shape::ELEMENTS;
  uint64_t* const leaf_digests = reinterpret_cast<uint64_t*>(twiddles + (Shape::ROWS - 1));
  auto* const output = reinterpret_cast<TileField*>(args.codeword);
  const auto* const input = reinterpret_cast<const TileField*>(args.message);
  const bool nodes_aligned32 = bjc::whir::aligned_32(args.nodes);
  const uint64_t tiles = args.leaves >> COUNT;
  const unsigned inner = threadIdx.x & (Shape::INNER - 1);
  const unsigned thread_rows = threadIdx.x >> Shape::INNER_LOG;
  for (uint64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const uint64_t group = t;
    const uint64_t origin = (group << (COUNT + Shape::INNER_LOG)) | inner;
    if (threadIdx.x < COUNT) {
      const unsigned level = threadIdx.x;
      const F128* basis = args.bases + basis_offset(args.code_log, COUNT - 1 - level);
      const F128 outer = tile_twiddle(basis + level, group);
      const unsigned first = (1u << level) - 1;
      twiddles[first] = {outer.lo, outer.hi};
      if (level < Shape::PHASE_LAYERS) {
        for (unsigned m = 1; m <= first; ++m) {
          const F128 value = tile_twiddle(basis, m, outer);
          twiddles[first + m] = {value.lo, value.hi};
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned offset = 0; offset < Shape::ROWS - 1; offset += Shape::THREADS) {
      const unsigned i = threadIdx.x + offset;
      if (i < Shape::HEAD_TWIDDLES || i >= Shape::ROWS - 1) continue;
      const unsigned level = 31 - __clz(i + 1);
      const unsigned first = (1u << level) - 1;
      const unsigned m = i - first;
      if (m != 0) {
        const F128* basis = args.bases + basis_offset(args.code_log, COUNT - 1 - level);
        const auto outer = twiddles[first];
        const F128 value = tile_twiddle(basis, m, {outer.lo, outer.hi});
        twiddles[i] = {value.lo, value.hi};
      }
    }
#pragma unroll
    for (unsigned phase = 0; phase < Shape::PHASES; ++phase) {
      const unsigned end = COUNT - phase * Shape::PHASE_LAYERS;
      const unsigned low = end > Shape::PHASE_LAYERS ? end - Shape::PHASE_LAYERS : 0;
      const unsigned j0 = phase_row<Shape::PHASE_LAYERS>(thread_rows, low, 0);
      F128 v[Shape::PHASE_ROWS];
#pragma unroll
      for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
        const unsigned row = j0 | (k << low);
        if (phase == 0) {
          const uint64_t address = origin | (uint64_t(row) << Shape::INNER_LOG);
          const auto value = input[FROM_MESSAGE ? address & (args.message_len - 1) : address];
          v[k] = {value.lo, value.hi};
        } else {
          const auto value = tile[fused_tile_index<Shape>(row, inner)];
          v[k] = {value.lo, value.hi};
        }
      }
#pragma unroll
      for (unsigned local = Shape::PHASE_LAYERS; local-- > 0;) {
        const unsigned h = low + local;
        if (h >= end) continue;
        const unsigned first = (1u << (COUNT - 1 - h)) - 1;
#pragma unroll
        for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
          if ((k >> local) & 1) continue;
          const unsigned m = (j0 | (k << low)) >> (h + 1);
          const unsigned bottom = k | (1u << local);
          if (phase == 0 && (k >> (local + 1)) == 0 && group == 0) {
            v[bottom] = f128_add(v[bottom], v[k]);
          } else {
            const auto value = twiddles[first + m];
            butterfly(v[k], v[bottom], {value.lo, value.hi}, h < 2);
          }
        }
      }
#pragma unroll
      for (unsigned k = 0; k < Shape::PHASE_ROWS; ++k) {
        const unsigned row = j0 | (k << low);
        const TileField value{v[k].lo, v[k].hi};
        tile[fused_tile_index<Shape>(row, inner)] = value;
        if (phase + 1 == Shape::PHASES) {
          output[origin | (uint64_t(row) << Shape::INNER_LOG)] = value;
        }
      }
      __syncthreads();
    }
    for (unsigned row = threadIdx.x; row < Shape::ROWS; row += Shape::THREADS) {
      uint64_t digest[bjc::whir::DIGEST_LANES];
      hash_tile_leaf<Shape::INNER>(tile, row, args.digest_pad, digest);
      bjc::whir::store_global_digest(
          args.nodes + (((group << COUNT) | row) * bjc::whir::DIGEST_LANES), digest,
          nodes_aligned32);
#pragma unroll
      for (unsigned i = 0; i < bjc::whir::DIGEST_LANES; ++i) {
        leaf_digests[i * Shape::ROWS + row] = digest[i];
      }
    }
    __syncthreads();
    for (unsigned p = threadIdx.x; p < Shape::ROWS / 2; p += Shape::THREADS) {
      uint64_t pair[2 * bjc::whir::DIGEST_LANES], digest[bjc::whir::DIGEST_LANES];
#pragma unroll
      for (unsigned i = 0; i < bjc::whir::DIGEST_LANES; ++i) {
        pair[i] = leaf_digests[i * Shape::ROWS + 2 * p];
        pair[bjc::whir::DIGEST_LANES + i] = leaf_digests[i * Shape::ROWS + 2 * p + 1];
      }
      hash_pair_digest(pair, args.digest_pad, digest);
      bjc::whir::store_global_digest(
          args.nodes + ((args.leaves + (group << (COUNT - 1)) + p) * bjc::whir::DIGEST_LANES),
          digest, nodes_aligned32);
    }
    if (t + gridDim.x < tiles) __syncthreads();
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_zero(WhirZeroArgs args) {
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  if (reinterpret_cast<uintptr_t>(args.domain) % alignof(TileField) == 0) {
    auto* const domain = reinterpret_cast<TileField*>(args.domain);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.domain_len;
         i += step) {
      domain[i] = TileField{0, 0};
    }
    return;
  }
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < args.domain_len; i += step) {
    args.domain[i] = F128{0, 0};
  }
}

// The adjoint butterfly is (a + b, b + t * (a + b)); unlike the forward
// transform, its layers run from low to high. PCS Encoder::transpose owns this
// order; its layer_bases supplies the twiddles.
template <unsigned COUNT>
__device__ __forceinline__ void transpose_tile(F128 (&v)[1u << COUNT], const F128* bases,
                                                unsigned code_log, uint64_t base, unsigned lo) {
#pragma unroll
  for (unsigned h = 0; h < COUNT; ++h) {
    const unsigned layer = lo + h;
    const F128* basis = bases + basis_offset(code_log, layer);
    const F128 outer = twiddle(basis + (COUNT - 1 - h), base >> (lo + COUNT));
#pragma unroll
    for (unsigned j = 0; j < (1u << COUNT); ++j) {
      if ((j >> h) & 1) continue;
      const F128 t = inner_twiddle<COUNT>(outer, basis, h, j);
      const unsigned k = j | (1u << h);
      v[j] = f128_add(v[j], v[k]);
      v[k] = f128_add(v[k], twiddle_product(t, v[j], layer < 2));
    }
  }
}

// The zero pass covers empty tiles. Sorted positions give each occupied tile
// one writer, which can run the first adjoint layers without reading domain.
template <unsigned COUNT>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_scatter(WhirScatterArgs args) {
  constexpr unsigned ROWS = 1u << COUNT;
  constexpr uint64_t MASK = ROWS - 1;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.count; i += step) {
    const uint64_t position = args.positions[i];
    const uint64_t base = position & ~MASK;
    if (position >= args.domain_len || (i != 0 && (args.positions[i - 1] & ~MASK) == base))
      continue;
    F128 v[ROWS]{};
    uint64_t next = i;
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      if (next < args.count && args.positions[next] == base + j) v[j] = args.coefficients[next++];
    }
    transpose_tile<COUNT>(v, args.bases, args.code_log, base, 0);
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      args.domain[base + j] = v[j];
    }
  }
}

template <unsigned COUNT>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_transpose(WhirTransformArgs args) {
  constexpr unsigned ROWS = 1u << COUNT;
  const unsigned lo = args.high + 1 - COUNT;
  const uint64_t low_mask = (uint64_t(1) << lo) - 1;
  const uint64_t work = args.code_len >> COUNT;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t group = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       group < work; group += step) {
    const uint64_t base = (group & low_mask) | ((group >> lo) << (args.high + 1));
    F128 v[ROWS];
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      v[j] = args.codeword[base + (uint64_t(j) << lo)];
    }
    transpose_tile<COUNT>(v, args.bases, args.code_log, base, lo);
#pragma unroll
    for (unsigned j = 0; j < ROWS; ++j) {
      args.codeword[base + (uint64_t(j) << lo)] = v[j];
    }
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_merge(WhirMergeArgs args) {
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  const bool scaled = args.scale[0] != 1 || args.scale[1] != 0;
  const F128 scale{args.scale[0], args.scale[1]};
  const bool aligned = ((reinterpret_cast<uintptr_t>(args.domain) |
                         reinterpret_cast<uintptr_t>(args.weight)) %
                        alignof(TileField)) == 0;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < args.message_len; i += step) {
    F128 sum;
    if (aligned) {
      const TileField w = reinterpret_cast<const TileField*>(args.weight)[i];
      sum = {w.lo, w.hi};
    } else {
      sum = args.weight[i];
    }
    if (scaled) sum = f128_mul(sum, scale);
    if (aligned) {
      const auto* const domain = reinterpret_cast<const TileField*>(args.domain);
      for (uint64_t j = i; j < args.domain_len; j += args.message_len) {
        const TileField d = domain[j];
        sum = f128_add(sum, {d.lo, d.hi});
      }
      reinterpret_cast<TileField*>(args.weight)[i] = {sum.lo, sum.hi};
    } else {
      for (uint64_t j = i; j < args.domain_len; j += args.message_len) {
        sum = f128_add(sum, args.domain[j]);
      }
      args.weight[i] = sum;
    }
  }
}

// target[2z] = even[z] and target[2z + 1] = odd[z] for z < half, with zero
// past either source.
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_interleave(WhirInterleaveArgs args) {
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(args.target) |
                           reinterpret_cast<uintptr_t>(args.even) |
                           reinterpret_cast<uintptr_t>(args.odd)) %
                          alignof(TileField)) == 0;
  const bool target_aligned32 = bjc::whir::aligned_32(args.target);
  for (uint64_t z = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; z < args.half; z += step) {
    F128 e{}, o{};
    if (aligned16) {
      if (z < args.even_len) {
        const TileField v = reinterpret_cast<const TileField*>(args.even)[z];
        e = {v.lo, v.hi};
      }
      if (z < args.odd_len) {
        const TileField v = reinterpret_cast<const TileField*>(args.odd)[z];
        o = {v.lo, v.hi};
      }
    } else {
      e = z < args.even_len ? args.even[z] : F128{};
      o = z < args.odd_len ? args.odd[z] : F128{};
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (target_aligned32) {
      asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};"
                   :: "l"(args.target + 2 * z), "l"(e.lo), "l"(e.hi), "l"(o.lo), "l"(o.hi)
                   : "memory");
      continue;
    }
#else
    (void)target_aligned32;
#endif
    if (aligned16) {
      auto* const target = reinterpret_cast<TileField*>(args.target);
      target[2 * z] = {e.lo, e.hi};
      target[2 * z + 1] = {o.lo, o.hi};
    } else {
      args.target[2 * z] = e;
      args.target[2 * z + 1] = o;
    }
  }
}

static uint64_t grid_for(uint64_t work) {
  const uint64_t blocks = (work + THREADS - 1) / THREADS;
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}

static bool power_of_two(uint64_t value) { return value != 0 && (value & (value - 1)) == 0; }

template <unsigned COUNT, bool FROM_MESSAGE>
static void launch_tile(unsigned grid, cudaStream_t stream, const WhirTransformArgs& args) {
  if (args.high + 1 - COUNT < 2)
    binary_jolt_whir_transform_tile<COUNT, FROM_MESSAGE, true>
        <<<grid, Tile<COUNT>::THREADS, Tile<COUNT>::SHARED, stream>>>(args);
  else
    binary_jolt_whir_transform_tile<COUNT, FROM_MESSAGE>
        <<<grid, Tile<COUNT>::THREADS, Tile<COUNT>::SHARED, stream>>>(args);
}

template <unsigned COUNT>
static void launch_forward(cudaStream_t stream, const WhirTransformArgs& args) {
  if constexpr (COUNT > REGISTER_LAYERS) {
    const uint64_t tiles = args.code_len >> (COUNT + Tile<COUNT>::INNER_LOG);
    const unsigned grid = unsigned(tiles < MAX_TILE_GRID ? tiles : MAX_TILE_GRID);
    if (args.message != args.codeword) {
      launch_tile<COUNT, true>(grid, stream, args);
    } else {
      launch_tile<COUNT, false>(grid, stream, args);
    }
  } else {
    if (args.message != args.codeword) {
      binary_jolt_whir_transform<COUNT, true><<<args.blocks, THREADS, 0, stream>>>(args);
    } else {
      binary_jolt_whir_transform<COUNT, false><<<args.blocks, THREADS, 0, stream>>>(args);
    }
  }
}

extern "C" int binary_jolt_launch_whir_transform(cudaStream_t stream,
                                                 const WhirTransformArgs* args) {
  const uint64_t shift = uint64_t(args->code_log) + args->lanes_log;
  const bool tiled = args->count > REGISTER_LAYERS;
  const uintptr_t pointers = reinterpret_cast<uintptr_t>(args->codeword) |
                             reinterpret_cast<uintptr_t>(args->message);
  if (args->codeword == nullptr || args->bases == nullptr || args->message == nullptr ||
      args->codeword == args->bases || args->message == args->bases || args->count == 0 ||
      args->count > MAX_TILE_LAYERS || (tiled && args->lanes_log < TILE_INNER_LOG) ||
      (tiled && pointers % alignof(TileField) != 0) ||
      args->count > args->high + 1 || uint64_t(args->high) + 1 >= args->code_log || shift >= 64 ||
      args->code_len != uint64_t(1) << shift || args->stride != args->code_log - 1 ||
      basis_offset(args->code_log, args->high + 1) > args->bases_len ||
      args->blocks != grid_for(args->code_len >> args->count)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->message == args->codeword) {
    if (args->message_len != args->code_len) return int(cudaErrorInvalidValue);
  } else if (!power_of_two(args->message_len) || args->message_len >= args->code_len ||
             args->message_len != uint64_t(1) << (args->high + 1 + args->lanes_log)) {
    return int(cudaErrorInvalidValue);
  }
  switch (args->count) {
    case 1:
      launch_forward<1>(stream, *args);
      break;
    case 2:
      launch_forward<2>(stream, *args);
      break;
    case 3:
      launch_forward<3>(stream, *args);
      break;
    case 4:
      launch_forward<4>(stream, *args);
      break;
    case 5:
      launch_forward<5>(stream, *args);
      break;
    case 6:
      launch_forward<6>(stream, *args);
      break;
    case 7:
      launch_forward<7>(stream, *args);
      break;
    case 8:
      launch_forward<8>(stream, *args);
      break;
    default:
      launch_forward<9>(stream, *args);
      break;
  }
  return int(cudaGetLastError());
}

template <size_t SHARED, typename Kernel>
static cudaError_t configure_dynamic_smem(Kernel kernel) {
  if constexpr (SHARED > SM120_STATIC_SMEM) {
    cudaFuncAttributes attr{};
    cudaError_t status = cudaFuncGetAttributes(&attr, kernel);
    if (status != cudaSuccess) return status;
    if (attr.maxDynamicSharedSizeBytes < int(SHARED)) {
      return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SHARED));
    }
  }
  return cudaSuccess;
}

template <unsigned COUNT, unsigned INNER_LOG, bool FROM_MESSAGE>
static int launch_fused_tile(unsigned grid, cudaStream_t stream,
                             const WhirTransformMerkleArgs& args) {
  using Shape = FusedTile<COUNT, INNER_LOG>;
  cudaError_t status = configure_dynamic_smem<Shape::SHARED>(
      binary_jolt_whir_transform_merkle<COUNT, INNER_LOG, FROM_MESSAGE>);
  if (status != cudaSuccess) return int(status);
  binary_jolt_whir_transform_merkle<COUNT, INNER_LOG, FROM_MESSAGE>
      <<<grid, Shape::THREADS, Shape::SHARED, stream>>>(args);
  return int(cudaGetLastError());
}

template <unsigned COUNT, unsigned INNER_LOG>
static int launch_fused(cudaStream_t stream, const WhirTransformMerkleArgs& args) {
  const uint64_t tiles = args.leaves >> COUNT;
  const unsigned grid = unsigned(tiles < MAX_TILE_GRID ? tiles : MAX_TILE_GRID);
  if (args.message != args.codeword) {
    return launch_fused_tile<COUNT, INNER_LOG, true>(grid, stream, args);
  }
  return launch_fused_tile<COUNT, INNER_LOG, false>(grid, stream, args);
}

extern "C" int binary_jolt_launch_whir_transform_merkle(cudaStream_t stream,
                                                        const WhirTransformMerkleArgs* args) {
  if (args == nullptr) return int(cudaErrorInvalidValue);
  const uint64_t shift = uint64_t(args->code_log) + args->lanes_log;
  const uintptr_t pointers = reinterpret_cast<uintptr_t>(args->codeword) |
                             reinterpret_cast<uintptr_t>(args->message);
  const bool pad_ok = args->digest_pad == bjc::SHA3_PAD || args->digest_pad == bjc::KECCAK_PAD;
  const unsigned max_count = args->lanes_log == 5 ? 7 : 8;
  if (args->codeword == nullptr || args->bases == nullptr || args->message == nullptr ||
      args->nodes == nullptr || args->codeword == args->bases || args->message == args->bases ||
      reinterpret_cast<const void*>(args->codeword) == args->nodes ||
      reinterpret_cast<const void*>(args->message) == args->nodes ||
      reinterpret_cast<const void*>(args->bases) == args->nodes ||
      args->reserved != 0 || !pad_ok || args->lanes_log < 3 || args->lanes_log > 5 ||
      args->count < 5 || args->count > max_count || args->high + 1 != args->count ||
      args->count >= args->code_log || shift >= 64 ||
      pointers % alignof(TileField) != 0 ||
      args->code_len != (uint64_t(1) << shift) ||
      args->leaves != (uint64_t(1) << args->code_log) ||
      args->nodes_len > UINT64_MAX / (8 * bjc::whir::DIGEST_LANES) ||
      args->nodes_len != 2 * args->leaves - 1 ||
      args->stride != args->code_log - 1 ||
      basis_offset(args->code_log, args->count) > args->bases_len ||
      args->blocks != grid_for(args->code_len >> args->count)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->message == args->codeword) {
    if (args->message_len != args->code_len) return int(cudaErrorInvalidValue);
  } else if (!power_of_two(args->message_len) || args->message_len >= args->code_len ||
             args->message_len != (uint64_t(1) << (args->count + args->lanes_log))) {
    return int(cudaErrorInvalidValue);
  }
  switch (args->lanes_log) {
    case 3:
      switch (args->count) {
        case 5: return launch_fused<5, 3>(stream, *args);
        case 6: return launch_fused<6, 3>(stream, *args);
        case 7: return launch_fused<7, 3>(stream, *args);
        default: return launch_fused<8, 3>(stream, *args);
      }
    case 4:
      switch (args->count) {
        case 5: return launch_fused<5, 4>(stream, *args);
        case 6: return launch_fused<6, 4>(stream, *args);
        case 7: return launch_fused<7, 4>(stream, *args);
        default: return launch_fused<8, 4>(stream, *args);
      }
    default:
      switch (args->count) {
        case 5: return launch_fused<5, 5>(stream, *args);
        case 6: return launch_fused<6, 5>(stream, *args);
        default: return launch_fused<7, 5>(stream, *args);
      }
  }
}

extern "C" int binary_jolt_launch_whir_zero(cudaStream_t stream,
                                            const WhirZeroArgs* args) {
  if (args->domain == nullptr || !power_of_two(args->domain_len) ||
      args->blocks != grid_for(args->domain_len)) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_whir_zero<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_scatter(cudaStream_t stream,
                                               const WhirScatterArgs* args) {
  if (!args || !args->domain || !args->positions || !args->coefficients || !args->bases ||
      args->domain == args->coefficients || args->domain == args->bases ||
      reinterpret_cast<const void*>(args->domain) == args->positions ||
      reinterpret_cast<const void*>(args->coefficients) == args->positions ||
      reinterpret_cast<const void*>(args->bases) == args->positions ||
      args->bases == args->coefficients || args->code_log >= 64 ||
      args->domain_len != (uint64_t(1) << args->code_log) ||
      args->layers == 0 || args->layers > SCATTER_LAYERS || args->layers >= args->code_log ||
      args->stride != args->code_log - 1 ||
      basis_offset(args->code_log, args->layers) > args->bases_len ||
      args->count == 0 || args->count > args->domain_len ||
      args->blocks != grid_for(args->count)) {
    return int(cudaErrorInvalidValue);
  }
  switch (args->layers) {
    case 1: binary_jolt_whir_scatter<1><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    case 2: binary_jolt_whir_scatter<2><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    default: binary_jolt_whir_scatter<3><<<args->blocks, THREADS, 0, stream>>>(*args); break;
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_transpose(cudaStream_t stream,
                                                 const WhirTransformArgs* args) {
  if (args->codeword == nullptr || args->bases == nullptr || args->codeword == args->bases ||
      args->message != args->codeword || args->message_len != args->code_len ||
      args->lanes_log != 0 || args->code_log >= 64 || args->count == 0 ||
      args->count > REGISTER_LAYERS || uint64_t(args->high) + 1 >= args->code_log ||
      args->count > args->high + 1 || args->code_len != uint64_t(1) << args->code_log ||
      args->stride != args->code_log - 1 ||
      basis_offset(args->code_log, args->high + 1) > args->bases_len ||
      args->blocks != grid_for(args->code_len >> args->count)) {
    return int(cudaErrorInvalidValue);
  }
  switch (args->count) {
    case 1:
      binary_jolt_whir_transpose<1><<<args->blocks, THREADS, 0, stream>>>(*args);
      break;
    case 2:
      binary_jolt_whir_transpose<2><<<args->blocks, THREADS, 0, stream>>>(*args);
      break;
    case 3:
      binary_jolt_whir_transpose<3><<<args->blocks, THREADS, 0, stream>>>(*args);
      break;
    default:
      binary_jolt_whir_transpose<4><<<args->blocks, THREADS, 0, stream>>>(*args);
      break;
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_merge(cudaStream_t stream,
                                             const WhirMergeArgs* args) {
  if (args->domain == nullptr || args->weight == nullptr || args->domain == args->weight ||
      !power_of_two(args->domain_len) || !power_of_two(args->message_len) ||
      args->message_len > args->domain_len || args->blocks != grid_for(args->message_len)) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_whir_merge<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_interleave(cudaStream_t stream,
                                                  const WhirInterleaveArgs* args) {
  if (args->target == nullptr || args->even == nullptr || args->odd == nullptr ||
      args->target == args->even || args->target == args->odd || args->even == args->odd ||
      !power_of_two(args->half) || !power_of_two(args->even_len) ||
      !power_of_two(args->odd_len) || args->even_len > args->half ||
      args->odd_len > args->half || args->blocks != grid_for(args->half)) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_whir_interleave<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_whir_ntt() {
  cudaError_t status = binary_jolt_preload(
      binary_jolt_whir_transform<1>,
      binary_jolt_whir_transform<2>,
      binary_jolt_whir_transform<3>,
      binary_jolt_whir_transform<4>,
      binary_jolt_whir_transform_tile<5>,
      binary_jolt_whir_transform_tile<6>,
      binary_jolt_whir_transform_tile<7>,
      binary_jolt_whir_transform_tile<8>,
      binary_jolt_whir_transform_tile<9>,
      binary_jolt_whir_transform<1, true>,
      binary_jolt_whir_transform<2, true>,
      binary_jolt_whir_transform<3, true>,
      binary_jolt_whir_transform<4, true>,
      binary_jolt_whir_transform_tile<5, true>,
      binary_jolt_whir_transform_tile<6, true>,
      binary_jolt_whir_transform_tile<7, true>,
      binary_jolt_whir_transform_tile<8, true>,
      binary_jolt_whir_transform_tile<9, true>,
      binary_jolt_whir_transform_tile<5, false, true>,
      binary_jolt_whir_transform_tile<6, false, true>,
      binary_jolt_whir_transform_tile<7, false, true>,
      binary_jolt_whir_transform_tile<8, false, true>,
      binary_jolt_whir_transform_tile<9, false, true>,
      binary_jolt_whir_transform_tile<5, true, true>,
      binary_jolt_whir_transform_tile<6, true, true>,
      binary_jolt_whir_transform_tile<7, true, true>,
      binary_jolt_whir_transform_tile<8, true, true>,
      binary_jolt_whir_transform_tile<9, true, true>,
      binary_jolt_whir_transform_merkle<5, 3, false>,
      binary_jolt_whir_transform_merkle<6, 3, false>,
      binary_jolt_whir_transform_merkle<7, 3, false>,
      binary_jolt_whir_transform_merkle<8, 3, false>,
      binary_jolt_whir_transform_merkle<5, 3, true>,
      binary_jolt_whir_transform_merkle<6, 3, true>,
      binary_jolt_whir_transform_merkle<7, 3, true>,
      binary_jolt_whir_transform_merkle<8, 3, true>,
      binary_jolt_whir_transform_merkle<5, 4, false>,
      binary_jolt_whir_transform_merkle<6, 4, false>,
      binary_jolt_whir_transform_merkle<7, 4, false>,
      binary_jolt_whir_transform_merkle<8, 4, false>,
      binary_jolt_whir_transform_merkle<5, 4, true>,
      binary_jolt_whir_transform_merkle<6, 4, true>,
      binary_jolt_whir_transform_merkle<7, 4, true>,
      binary_jolt_whir_transform_merkle<8, 4, true>,
      binary_jolt_whir_transform_merkle<5, 5, false>,
      binary_jolt_whir_transform_merkle<6, 5, false>,
      binary_jolt_whir_transform_merkle<7, 5, false>,
      binary_jolt_whir_transform_merkle<5, 5, true>,
      binary_jolt_whir_transform_merkle<6, 5, true>,
      binary_jolt_whir_transform_merkle<7, 5, true>,
      binary_jolt_whir_zero,
      binary_jolt_whir_scatter<1>,
      binary_jolt_whir_scatter<2>,
      binary_jolt_whir_scatter<3>,
      binary_jolt_whir_transpose<1>,
      binary_jolt_whir_transpose<2>,
      binary_jolt_whir_transpose<3>,
      binary_jolt_whir_transpose<4>,
      binary_jolt_whir_merge,
      binary_jolt_whir_interleave);
  if (status != cudaSuccess) return int(status);
  // Opt in to >48 KiB dynamic shared memory before any graph capture.
  status = configure_dynamic_smem<FusedTile<7, 5>::SHARED>(
      binary_jolt_whir_transform_merkle<7, 5, false>);
  if (status != cudaSuccess) return int(status);
  status = configure_dynamic_smem<FusedTile<7, 5>::SHARED>(
      binary_jolt_whir_transform_merkle<7, 5, true>);
  if (status != cudaSuccess) return int(status);
  status = configure_dynamic_smem<FusedTile<8, 4>::SHARED>(
      binary_jolt_whir_transform_merkle<8, 4, false>);
  if (status != cudaSuccess) return int(status);
  status = configure_dynamic_smem<FusedTile<8, 4>::SHARED>(
      binary_jolt_whir_transform_merkle<8, 4, true>);
  return int(status);
}
