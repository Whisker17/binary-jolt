// The device `router.slots` batch: the five complete router folds from the
// expanded trace, then one launch per short round and one for the output
// claims. `src/device/schedule/router_slots.rs` builds every argument, and its
// tests model each kernel on a fake driver against the CPU fold and
// `RouterShortCore`.
//
// Bytecode-only contributions factor through the sum of the cycle weights
// at each bytecode row. Both fold passes scatter into shards and XOR the
// shards before the short rounds. In characteristic two this is the same
// sum as scattering each cycle directly into the corresponding fold entry.

#include <type_traits>

#include "launch.cuh"
#include "router_slots/selector.cuh"

namespace {

using bjg::F128;
using bjg::F128Mul;

constexpr unsigned kColumns = 32;
constexpr unsigned kDigitsPerWord = 8;
constexpr unsigned kSources = 16;
constexpr unsigned kFactors = 3;
constexpr unsigned kPasses = 6;
constexpr unsigned kShapes = 5;
constexpr unsigned kTraceWords = 8;
constexpr unsigned kRowStride = 6;
constexpr unsigned kFoldWarps = 8;
constexpr unsigned kFoldThreads = kFoldWarps * 32;
constexpr unsigned kMaxShards = 16;
constexpr unsigned kRoundThreads = 256;
constexpr unsigned kShapeBlocks = 256;
constexpr unsigned kMaxBlocks = kShapes * kShapeBlocks;
constexpr unsigned kStateFields = 5;
constexpr unsigned kNone = 0xffffffffu;
constexpr unsigned FULL = 0xffffffffu;

// Column rules and source kinds in the top byte, as in `program.rs`.
constexpr unsigned kTrace = 0, kBytecode = 1, kBits = 2, kCommittedBits = 4, kNextPc = 5;
// Round modes, as in `router_slots.rs`.
constexpr unsigned kBind = 1, kActive = 2, kTotal = 4;

}  // namespace

// `Pass` in `program.rs`.
struct RouterPass {
  uint32_t sources[kSources];
  uint32_t factors[kFactors];
  uint32_t source_count;
  uint32_t factor_count;
  uint32_t exit;
  uint32_t exit_selector;
  uint32_t src_offset;
  uint32_t sel_offset;
  uint32_t selectors;
  uint32_t static_sources;
  uint32_t dynamic_sources;
};

// `FoldArgs` in `program.rs`.
struct RouterFoldArgs {
  const uint64_t* words[kTraceWords];
  const uint32_t* index;
  const uint64_t* rows;
  const uint64_t* program;
  const F128* eq;
  F128* fold;
  F128* partials;
  unsigned* counter;
  uint64_t cycles;
  uint64_t bytecode_rows;
  uint64_t fold_fields;
  uint64_t luts;
  uint64_t indices;
  uint32_t lo_bits;
  uint32_t blocks;
  uint32_t column_count;
  uint32_t pass_count;
  uint32_t shards;
  uint32_t columns[kColumns];
  RouterPass passes[kPasses];
  uint32_t warp_only;
  uint32_t crossings_bound;
  uint32_t crossing_src[2];
  uint32_t crossing_pad;
  const uint64_t* crossings[2];
  const uint32_t* history_fault;
};

// `ShapeRound` and `RoundArgs` in `router_slots.rs`.
struct RouterShapeRound {
  const F128* fold_in;
  const F128* weight_in;
  F128* fold_out;
  F128* weight_out;
  uint64_t items;
  uint32_t first_block;
  uint32_t blocks;
  uint32_t mode;
  uint32_t pad;
};

struct RouterRoundArgs {
  RouterShapeRound shapes[kShapes];
  const F128* challenge;
  const F128* coefficient;
  F128* scratch;
  F128* out;
  uint32_t blocks;
  uint32_t first;
};

// `TerminalArgs` in `router_slots.rs`.
struct RouterTerminalArgs {
  const F128* folds[kShapes];
  const F128* challenge;
  F128* out;
  uint32_t first;
  uint32_t len;
  uint32_t bind;
  uint32_t pad;
};

struct RouterGatherRound {
  F128* pairs;
  F128* receipt;
  const F128* coefficient;
  const F128* challenge;
  F128* out;
  uint32_t count;
  uint32_t width;
  uint32_t round;
  uint32_t last;
  uint32_t members;
  uint32_t shares;
};

struct RouterGatherExit {
  const F128* pairs;
  const F128* ranges;
  F128* receipt;
  const F128* coefficient;
  const F128* challenge;
  F128* out;
  uint32_t members;
  uint32_t width;
  uint32_t shares;
  uint32_t first;
  uint32_t len;
  uint32_t pairs_count;
};

static_assert(sizeof(RouterPass) == 112);
static_assert(sizeof(RouterFoldArgs) ==
              15 * 8 + 5 * 8 + 6 * 4 + kColumns * 4 + kPasses * 112 + 4 * 4 + 3 * 8);
static_assert(sizeof(RouterRoundArgs) == kShapes * 56 + 4 * 8 + 2 * 4);
static_assert(sizeof(RouterTerminalArgs) == 7 * 8 + 4 * 4);
static_assert(sizeof(RouterGatherRound) == 5 * 8 + 6 * 4);
static_assert(sizeof(RouterGatherExit) == 6 * 8 + 6 * 4);

namespace {

template <unsigned Groups>
struct PackedDigits {
  uint64_t row;
  uint64_t words[Groups == 0 ? 1 : Groups];

  __device__ __forceinline__ unsigned at(unsigned column) const {
    uint64_t word = row;
    if constexpr (Groups == 1) {
      if (column >= kDigitsPerWord) word = words[0];
    } else if constexpr (Groups == 4) {
      if (column >= kDigitsPerWord) {
        const unsigned group = column / kDigitsPerWord - 1;
        word = group < 2 ? (group == 0 ? words[0] : words[1])
                         : (group == 2 ? words[2] : words[3]);
      }
    }
    return unsigned(word >> (8 * (column % kDigitsPerWord))) & 0xffu;
  }
};

__device__ __forceinline__ uint64_t pack_digits(const RouterFoldArgs& a, const uint32_t* columns,
                                                uint64_t cycle, unsigned first) {
  uint64_t packed = 0;
  for (unsigned c = first; c < first + kDigitsPerWord && c < a.column_count; ++c) {
    const uint64_t digit =
        bjg::router_selector::column_digit(a.rows, a.cycles, columns[c], cycle, 0);
    packed |= digit << (8 * (c - first));
  }
  return packed;
}

template <bool Statics, unsigned Groups>
__device__ __forceinline__ uint64_t source_word(const RouterFoldArgs& a, uint32_t source,
                                                uint64_t cycle, const uint64_t* row,
                                                const PackedDigits<Groups>& digits) {
  const unsigned kind = source >> 24;
  const uint32_t payload = source & 0xffffffu;
  if (kind == kNextPc) {
    const uint64_t predicted = row != nullptr ? row[payload >> 8] : 0;
    if constexpr (Statics) return predicted;
    return a.words[payload & 0xffu][cycle] ^ predicted;
  }
  if constexpr (!Statics) {
    if (kind == kTrace) return a.words[payload][cycle];
    if (kind == kCommittedBits) {
      const uint64_t* word = a.program + a.luts + payload;
      const unsigned y = unsigned(word[0]) * 64;
      const uint64_t* sheet = bjg::router_selector::sheet_row(a.rows, a.cycles, y, cycle);
      return (sheet[y % 256 / 64] & word[1]) | word[2];
    }
  }
  if (kind == kBytecode) return row != nullptr ? row[payload] : 0;
  if (kind != kBits) return 0;
  const uint64_t* luts = a.program + a.luts;
  const uint64_t* word = luts + payload;
  uint64_t value = word[0];
  const unsigned tables = unsigned(word[1]);
  for (unsigned t = 0; t < tables; ++t) {
    const uint64_t entry = word[2 + t];
    value |= luts[payload + (entry >> 8) + digits.at(unsigned(entry & 0xffu))];
  }
  return value;
}

template <unsigned Groups>
__device__ __forceinline__ unsigned selector(const RouterPass& pass, uint64_t flags,
                                             const PackedDigits<Groups>& digits) {
  if (pass.exit != 0) return (flags & 1) != 0 ? pass.exit_selector : kNone;
  unsigned value = 0;
  for (unsigned f = 0; f < pass.factor_count; ++f) {
    const uint32_t factor = pass.factors[f];
    const unsigned digit = digits.at(factor & 0xffu);
    if (digit == 0) return kNone;
    value |= (digit - 1) << (factor >> 8);
  }
  return value;
}

__device__ __forceinline__ F128 reduce_peers(uint32_t peers, F128 weight) {
  const uint32_t a = __reduce_xor_sync(peers, uint32_t(weight.lo));
  const uint32_t b = __reduce_xor_sync(peers, uint32_t(weight.lo >> 32));
  const uint32_t c = __reduce_xor_sync(peers, uint32_t(weight.hi));
  const uint32_t d = __reduce_xor_sync(peers, uint32_t(weight.hi >> 32));
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ void scatter(F128* fold, uint32_t at, F128 value) {
  if ((value.lo | value.hi) == 0) return;
  atomicXor(reinterpret_cast<unsigned long long*>(&fold[at].lo), value.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&fold[at].hi), value.hi);
}

// Exchange one cycle-index bit with the corresponding source-bit index.
template <unsigned delta, uint32_t mask>
__device__ __forceinline__ uint32_t transpose_step(uint32_t word, unsigned lane) {
  const uint32_t peer = __shfl_xor_sync(FULL, word, delta);
  return (lane & delta) == 0 ? (word & mask) | ((peer & mask) << delta)
                            : (word & ~mask) | ((peer >> delta) & mask);
}

__device__ __forceinline__ uint32_t transpose(uint32_t word, unsigned lane) {
  word = transpose_step<1, 0x55555555u>(word, lane);
  word = transpose_step<2, 0x33333333u>(word, lane);
  word = transpose_step<4, 0x0f0f0f0fu>(word, lane);
  word = transpose_step<8, 0x00ff00ffu>(word, lane);
  return transpose_step<16, 0x0000ffffu>(word, lane);
}

struct BitMasks {
  uint32_t low, high;
};

__device__ __forceinline__ BitMasks encode(uint64_t word, unsigned lane) {
  const uint32_t high = uint32_t(word >> 32);
  const uint32_t anchor = high & 1;
  const uint32_t residual = high ^ (0u - anchor);
  const uint32_t anchors = __ballot_sync(FULL, anchor != 0);
  const uint32_t upper = __any_sync(FULL, residual != 0) ? transpose(residual, lane) : 0;
  return {transpose(uint32_t(word), lane), lane == 0 ? anchors : upper};
}

struct BitSums {
  F128 low, high;

  __device__ __forceinline__ void accumulate(uint32_t group, BitMasks bits,
                                             const F128 (&weights)[32]) {
    const uint32_t lo = bits.low & group, hi = bits.high & group;
    if (__all_sync(FULL, hi == 0)) {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        if ((lo >> i) & 1) low = bjc::f128_add(low, weights[i]);
      }
    } else {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        const F128 w = weights[i];
        if ((lo >> i) & 1) low = bjc::f128_add(low, w);
        if ((hi >> i) & 1) high = bjc::f128_add(high, w);
      }
    }
  }

  __device__ __forceinline__ void emit(F128* fold, uint32_t at) const {
    scatter(fold, at, low);
    scatter(fold, at + 32, high);
  }
};

// One node per distinct selector in a warp. Its leader's thread index encodes
// both the tile containing the weights and a unique slot for the link. Only
// the first insertion queues a selector. No list exceeds kFoldWarps nodes.
struct Segments {
  static constexpr unsigned kKeys = 512;
  static constexpr unsigned kBatch = 3;
  unsigned head[kKeys], next[kFoldThreads], peers[kFoldThreads];
  unsigned keys[kFoldThreads], count, offsets[kBatch];
  uint32_t active[kBatch][kFoldWarps];
  BitMasks bits[kBatch][kFoldThreads];

  template <unsigned Groups>
  __device__ __forceinline__ void fold_pass(
      const RouterFoldArgs& a, const RouterPass& pass, const uint32_t* indices, F128* fold,
      uint64_t cycle, const uint64_t* row, const PackedDigits<Groups>& digits, unsigned h,
      const F128 (&weights)[kFoldWarps][32]) {
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (unsigned k = tid; k < pass.selectors; k += kFoldThreads) head[k] = kNone;
    if (tid == 0) count = 0;
    if (!__syncthreads_or(h != kNone)) return;
    const uint32_t same = __match_any_sync(FULL, h);
    if (h != kNone && lane == unsigned(__ffs(same) - 1)) {
      peers[tid] = same;
      next[tid] = atomicExch(&head[h], tid);
      if (next[tid] == kNone) keys[atomicAdd(&count, 1u)] = h;
    }

    unsigned remaining = pass.dynamic_sources;
    while (remaining != 0) {
      unsigned n = 0;
      for (; n < kBatch && remaining != 0; ++n, remaining &= remaining - 1) {
        const unsigned s = __ffs(remaining) - 1;
        if (tid == 0) offsets[n] = indices[pass.src_offset + s];
        const uint64_t word =
            h == kNone ? 0 : source_word<false>(a, pass.sources[s], cycle, row, digits);
        const uint32_t nonzero = __ballot_sync(FULL, word != 0);
        if (lane == 0) active[n][warp] = nonzero;
        if (nonzero != 0) bits[n][tid] = encode(word, lane);
      }
      __syncthreads();
      // A warp owns both halves of one (selector, source) at a time.
      for (unsigned task = warp; task < count * n; task += kFoldWarps) {
        static_assert(kBatch <= 3, "extend the constant divisors for larger source batches");
        const unsigned segment = n == 3 ? task / 3 : (n == 2 ? task / 2 : task);
        const unsigned slot = task - segment * n;
        const unsigned key = keys[segment];
        BitSums sums{};
        for (unsigned node = head[key]; node != kNone; node = next[node]) {
          const unsigned tile = node / 32;
          const uint32_t group = peers[node] & active[slot][tile];
          if (group != 0) {
            sums.accumulate(group, bits[slot][tile * 32 + lane], weights[tile]);
          }
        }
        const unsigned at = offsets[slot] + indices[pass.sel_offset + key];
        sums.emit(fold, at + lane);
      }
      // All readers finish before a later batch, pass or grid stride reuses storage.
      __syncthreads();
    }
  }
};

struct NoSegments {};

__device__ __forceinline__ F128* row_weights(const RouterFoldArgs& a) {
  return a.partials + a.fold_fields * a.shards;
}

template <unsigned Groups, bool Aggregate>
__device__ __forceinline__ void fold_tiles(const RouterFoldArgs& a, F128Mul mul) {
  constexpr bool Statics = Groups == 0;
  __shared__ RouterPass passes[kPasses];
  __shared__ uint32_t columns[kColumns];
  __shared__ F128 weights[kFoldWarps][32];
  __shared__ std::conditional_t<Aggregate, Segments, NoSegments> segments;
  for (unsigned i = threadIdx.x; i < kPasses; i += blockDim.x) passes[i] = a.passes[i];
  for (unsigned i = threadIdx.x; i < kColumns; i += blockDim.x) columns[i] = a.columns[i];
  __syncthreads();
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const unsigned shard = (blockIdx.x + warp) & (a.shards - 1);
  F128* fold = a.partials + shard * a.fold_fields;
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const F128* hi = a.eq + (uint64_t(1) << a.lo_bits);
  const uint64_t stride = uint64_t(gridDim.x) * kFoldThreads;
  const uint64_t buckets = a.bytecode_rows + 1;
  const uint64_t items = Statics ? buckets : a.cycles;
  bool has_statics = false;
  for (unsigned p = 0; p < a.pass_count; ++p) has_statics |= passes[p].static_sources != 0;
  for (uint64_t base = uint64_t(blockIdx.x) * kFoldThreads; base < items; base += stride) {
    const uint64_t i = base + threadIdx.x;
    F128 weight{0, 0};
    uint64_t index = a.bytecode_rows;
    if (i < items) {
      if constexpr (Statics) {
        index = i;
        for (unsigned s = 0; s < a.shards; ++s) {
          weight = bjc::f128_add(weight, row_weights(a)[s * buckets + index]);
        }
      } else {
        const uint64_t fetched = a.index[i];
        index = fetched < a.bytecode_rows ? fetched : a.bytecode_rows;
        weight = mul(a.eq[i & lo_mask], hi[i >> a.lo_bits]);
      }
    }
    const uint32_t live = __ballot_sync(FULL, (weight.lo | weight.hi) != 0);
    bool segmented = false;
    if constexpr (!Aggregate) {
      if (live == 0) continue;
    } else {
      // Repeated rows (including stall padding) rarely need cross-warp reduction.
      const unsigned first = __shfl_sync(FULL, unsigned(index), 0);
      segmented = __syncthreads_or(unsigned(index) != first);
    }
    weights[warp][lane] = weight;
    __syncwarp();

    if constexpr (!Statics) {
      if (has_statics) {
        const uint32_t peers = __match_any_sync(FULL, unsigned(index)) & live;
        if ((live >> lane) & 1) {
          const F128 contribution = (peers & (peers - 1)) == 0
              ? weight : reduce_peers(peers, weight);
          if (lane == unsigned(__ffs(peers) - 1)) {
            scatter(row_weights(a) + shard * buckets, unsigned(index), contribution);
          }
        }
      }
    }
    const uint64_t* row = index < a.bytecode_rows ? a.program + index * kRowStride : nullptr;
    const uint64_t row_digits = row != nullptr ? row[4] : 0;
    const uint64_t flags = Statics && row != nullptr ? row[5] : 0;
    const bool valid = (live >> lane) & 1;
    PackedDigits<Groups> digits{row_digits, {}};
    if constexpr (!Statics) {
      if (valid) {
#pragma unroll
        for (unsigned group = 0; group < Groups; ++group) {
          digits.words[group] = pack_digits(a, columns, i, group * kDigitsPerWord);
        }
      }
    }

    for (unsigned p = 0; p < a.pass_count; ++p) {
      const RouterPass& pass = passes[p];
      unsigned sources = Statics ? pass.static_sources : pass.dynamic_sources;
      const bool add_crossings = !Statics && p == 0 && a.crossings_bound != 0;
      if (sources == 0 && !add_crossings) continue;
      const unsigned h = valid ? selector(pass, flags, digits) : kNone;
      if constexpr (!Statics) {
        if (add_crossings && (a.history_fault == nullptr || *a.history_fault == 0)) {
          const unsigned sel = h != kNone ? indices[pass.sel_offset + h] : kNone;
          const uint32_t same = __match_any_sync(FULL, sel);
          for (unsigned f = 0; f < 2; ++f) {
            if (a.crossings[f] == nullptr) continue;
            const bool set =
                sel != kNone && ((a.crossings[f][i >> 6] >> (i & 63)) & 1ull) != 0;
            uint32_t left = __ballot_sync(FULL, set);
            while (left != 0) {
              const unsigned leader = __ffs(left) - 1;
              const uint32_t group = __shfl_sync(FULL, same, leader) & left;
              const unsigned at = a.crossing_src[f] + __shfl_sync(FULL, sel, leader);
              left &= ~group;
              if ((group >> lane) & 1) {
                const F128 total = (group & (group - 1)) == 0
                    ? weight : reduce_peers(group, weight);
                if (lane == leader) scatter(fold, at, total);
              }
            }
          }
        }
      }
      if (sources == 0) continue;
      if constexpr (Aggregate) {
        if (segmented && pass.selectors <= Segments::kKeys) {
          segments.fold_pass(a, pass, indices, fold, i, row, digits, h, weights);
          continue;
        }
      }
      const unsigned sel = h != kNone ? indices[pass.sel_offset + h] : kNone;
      const uint32_t present = __ballot_sync(FULL, sel != kNone);
      if (present == 0) continue;
      const uint32_t same = __match_any_sync(FULL, sel);
      for (; sources != 0; sources &= sources - 1) {
        const unsigned s = __ffs(sources) - 1;
        const uint64_t word =
            sel != kNone ? source_word<Statics>(a, pass.sources[s], i, row, digits) : 0;
        uint32_t left = __ballot_sync(FULL, word != 0);
        if (left == 0) continue;
        const uint32_t src = indices[pass.src_offset + s];
        if constexpr (!Statics) {
          const uint64_t first_word = __shfl_sync(FULL, word, 0);
          if (__all_sync(FULL, same == FULL && word == first_word)) {
            const F128 total = reduce_peers(FULL, weight);
            const uint32_t high = uint32_t(word >> 32);
            const uint32_t encoded = high ^ ((0u - (high & 1)) & ~1u);
            if ((word >> lane) & 1) scatter(fold, src + sel + lane, total);
            if ((encoded >> lane) & 1) scatter(fold, src + sel + lane + 32, total);
            continue;
          }
        }
        const BitMasks bits = encode(word, lane);
        while (left != 0) {
          const unsigned leader = __ffs(left) - 1;
          const uint32_t group = __shfl_sync(FULL, same, leader) & left;
          const unsigned at = src + __shfl_sync(FULL, sel, leader);
          left &= ~group;
          BitSums sums{};
          sums.accumulate(group, bits, weights[warp]);
          sums.emit(fold, at + lane);
        }
      }
    }
    __syncwarp();
  }
}

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads)
    router_fold(const __grid_constant__ RouterFoldArgs a, F128Mul mul) {
  fold_tiles<Groups, Groups != 0>(a, mul);
}

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads, 4)
    router_fold_warp(const __grid_constant__ RouterFoldArgs a, F128Mul mul) {
  fold_tiles<Groups, false>(a, mul);
}

__global__ void router_fold_merge(const __grid_constant__ RouterFoldArgs a) {
  for (uint64_t i = bjg::global_thread(); i < a.fold_fields; i += bjg::grid_stride()) {
    F128 value{0, 0};
    for (unsigned s = 0; s < a.shards; ++s) {
      value = bjc::f128_add(value, a.partials[s * a.fold_fields + i]);
    }
    // Bit slots are contiguous. Each high-half warp restores bits 33–63
    // from their residuals and the bit-32 value in lane 0.
    if ((i & 32) != 0) {
      const F128 anchor{__shfl_sync(FULL, value.lo, 0), __shfl_sync(FULL, value.hi, 0)};
      if ((i & 31) != 0) value = bjc::f128_add(value, anchor);
    }
    a.fold[i] = value;
  }
}

__device__ __forceinline__ F128 bind_pair(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return bjc::f128_add(low, mul(r, bjc::f128_add(high, low)));
}

__device__ __forceinline__ F128 add(F128 a, F128 b) { return bjc::f128_add(a, b); }

// One round over every shape: block `b` works for the shape whose block range
// holds it. The last block to finish turns the sums into the batched message.
__global__ void __launch_bounds__(kRoundThreads)
    router_round(const __grid_constant__ RouterRoundArgs a, F128Mul mul) {
  __shared__ bool last;
  __shared__ F128 totals[kShapes][3];
  unsigned shape = kShapes;
  for (unsigned s = 0; s < kShapes; ++s) {
    const RouterShapeRound& sh = a.shapes[s];
    if (blockIdx.x >= sh.first_block && blockIdx.x < sh.first_block + sh.blocks) shape = s;
  }
  F128 v[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (shape < kShapes) {
    const RouterShapeRound& sh = a.shapes[shape];
    const F128 r = (sh.mode & kBind) != 0 ? *a.challenge : F128{0, 0};
    const uint64_t stride = uint64_t(sh.blocks) * kRoundThreads;
    for (uint64_t i = uint64_t(blockIdx.x - sh.first_block) * kRoundThreads + threadIdx.x;
         i < sh.items; i += stride) {
      const F128* f = sh.fold_in;
      const F128* w = sh.weight_in;
      if ((sh.mode & kBind) != 0 && (sh.mode & kActive) != 0) {
        const F128 f0 = bind_pair(mul, f[4 * i], f[4 * i + 1], r);
        const F128 f1 = bind_pair(mul, f[4 * i + 2], f[4 * i + 3], r);
        const F128 w0 = bind_pair(mul, w[4 * i], w[4 * i + 1], r);
        const F128 w1 = bind_pair(mul, w[4 * i + 2], w[4 * i + 3], r);
        sh.fold_out[2 * i] = f0;
        sh.fold_out[2 * i + 1] = f1;
        sh.weight_out[2 * i] = w0;
        sh.weight_out[2 * i + 1] = w1;
        v[0] = add(v[0], mul(f0, w0));
        v[1] = add(v[1], mul(add(f0, f1), add(w0, w1)));
      } else if ((sh.mode & kBind) != 0) {
        sh.fold_out[i] = bind_pair(mul, f[2 * i], f[2 * i + 1], r);
        sh.weight_out[i] = bind_pair(mul, w[2 * i], w[2 * i + 1], r);
      } else {
        const F128 f0 = f[2 * i], f1 = f[2 * i + 1], w0 = w[2 * i], w1 = w[2 * i + 1];
        const F128 low = mul(f0, w0);
        if ((sh.mode & kActive) != 0) {
          v[0] = add(v[0], low);
          v[1] = add(v[1], mul(add(f0, f1), add(w0, w1)));
        }
        if ((sh.mode & kTotal) != 0) v[2] = add(v[2], add(low, mul(f1, w1)));
      }
    }
  }
  bjg::block_reduce<3>(v);
  F128* partials = a.scratch;
  unsigned* counter =
      reinterpret_cast<unsigned*>(a.scratch + 3 * kMaxBlocks + kShapes * kStateFields);
  if (threadIdx.x == 0) {
    for (int k = 0; k < 3; ++k) partials[blockIdx.x * 3 + k] = v[k];
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(*counter);
    last = count.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  if (threadIdx.x < kShapes * 3) {
    const unsigned s = threadIdx.x / 3, k = threadIdx.x % 3;
    const RouterShapeRound& sh = a.shapes[s];
    F128 sum = {0, 0};
    for (unsigned b = sh.first_block; b < sh.first_block + sh.blocks; ++b) {
      const ulonglong2 p = __ldcg(reinterpret_cast<const ulonglong2*>(&partials[b * 3 + k]));
      sum = add(sum, F128{p.x, p.y});
    }
    totals[s][k] = sum;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  const F128 one = {1, 0};
  const F128 r = a.first != 0 ? F128{0, 0} : *a.challenge;
  F128 message[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (unsigned s = 0; s < kShapes; ++s) {
    const unsigned mode = a.shapes[s].mode;
    F128* state = a.scratch + 3 * kMaxBlocks + s * kStateFields;
    F128 sum = totals[s][2], scalar = one;
    if (a.first == 0) {
      scalar = state[1];
      if ((mode & kBind) != 0) {
        sum = add(state[2], mul(r, add(state[3], mul(r, state[4]))));
      } else {
        sum = state[0];
        scalar = mul(scalar, add(one, r));
      }
    }
    F128 poly[3];
    if ((mode & kActive) != 0) {
      poly[0] = totals[s][0];
      poly[1] = add(sum, totals[s][1]);
      poly[2] = totals[s][1];
      for (int k = 0; k < 3; ++k) state[2 + k] = poly[k];
    } else {
      poly[0] = sum;
      poly[1] = sum;
      poly[2] = F128{0, 0};
    }
    state[0] = sum;
    state[1] = scalar;
    for (int k = 0; k < 3; ++k) message[k] = add(message[k], mul(scalar, poly[k]));
  }
  const F128 coefficient = *a.coefficient;
  a.out[0] = mul(coefficient, message[0]);
  a.out[1] = mul(coefficient, message[2]);
  a.out[2] = mul(coefficient, message[1]);
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(*counter);
  count.store(0, cuda::memory_order_relaxed);
}

// Each output binds the shape's last slot when it is occupied and reads entry 0.
__global__ void router_terminal(const __grid_constant__ RouterTerminalArgs a, F128Mul mul) {
  const unsigned t = threadIdx.x;
  if (t >= a.len) return;
  const unsigned s = a.first + t;
  const F128* fold = a.folds[s];
  a.out[t] = (a.bind >> s) & 1 ? bind_pair(mul, fold[0], fold[1], *a.challenge) : fold[0];
}

// Each thread owns its pair and binds into its low half in order, before
// reducing the slot polynomial with the other attached pairs.
__global__ void router_gather_round(const __grid_constant__ RouterGatherRound a, F128Mul mul) {
  const unsigned remaining = a.width >> a.round;
  const F128 r = a.round == 0 ? F128{0, 0} : *a.challenge;
  const F128 alpha = *a.coefficient;
  const F128* ranges = a.pairs - uint64_t(a.members) * (1 + a.shares);
  F128 terms[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (uint64_t j = threadIdx.x; j < a.count; j += blockDim.x) {
    F128* pair = a.pairs + j * (2 + 2 * a.width);
    const uint64_t member = pair[1].lo;
    if (pair[1].hi != 0 || member >= a.members) continue;
    const F128 member_range = ranges[member * (1 + a.shares)];
    if (j < member_range.lo || j >= member_range.hi) continue;
    F128* left = pair + 2;
    F128* right = left + a.width;
    F128 message[3] = {{0, 0}, {0, 0}, {0, 0}};
    for (unsigned i = 0; i < remaining; i += 2) {
      if (a.round != 0) {
        left[i] = bind_pair(mul, left[2 * i], left[2 * i + 1], r);
        left[i + 1] = bind_pair(mul, left[2 * i + 2], left[2 * i + 3], r);
        right[i] = bind_pair(mul, right[2 * i], right[2 * i + 1], r);
        right[i + 1] = bind_pair(mul, right[2 * i + 2], right[2 * i + 3], r);
      }
      const F128 p0 = mul(left[i], right[i]);
      const F128 p2 = mul(add(left[i], left[i + 1]), add(right[i], right[i + 1]));
      message[0] = add(message[0], p0);
      message[1] = add(message[1], p2);
      message[2] = add(message[2], add(add(p0, p2), mul(left[i + 1], right[i + 1])));
    }
    const F128 coefficient = mul(pair[0], alpha);
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) terms[i] = add(terms[i], mul(coefficient, message[i]));
  }
  bjg::block_reduce<3>(terms);
  if (threadIdx.x == 0) {
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
      if (a.last != 0) a.receipt[i] = a.out[i];
      a.out[i] = add(a.out[i], terms[i]);
    }
  }
}

__device__ F128 gather_value(const RouterGatherExit& a, unsigned member, F128 range, F128 r,
                             const F128Mul& mul) {
  if (range.lo > range.hi || range.hi > a.pairs_count) return {0, 0};
  F128 sum = {0, 0};
  for (uint64_t j = range.lo; j < range.hi; ++j) {
    const F128* pair = a.pairs + j * (2 + 2 * a.width);
    if (pair[1].hi != 0 || pair[1].lo != member) continue;
    const F128* left = pair + 2;
    const F128* right = left + a.width;
    sum = add(sum, mul(pair[0], mul(bind_pair(mul, left[0], left[1], r),
                                  bind_pair(mul, right[0], right[1], r))));
  }
  return sum;
}

__global__ void router_gather_exit(const __grid_constant__ RouterGatherExit a, F128Mul mul) {
  const F128 r = *a.challenge;
  const F128 alpha = *a.coefficient;
  if (a.first == 0) {
    for (unsigned m = threadIdx.x; m < a.members; m += blockDim.x) {
      a.receipt[3 + m] = gather_value(a, m, a.ranges[m * (1 + a.shares)], r, mul);
    }
  }
  for (unsigned t = threadIdx.x; t < a.len; t += blockDim.x) {
    const unsigned field = a.first + t;
    if (field == 0) {
      a.out[t] = add(a.receipt[0], mul(r, add(a.receipt[2], mul(r, a.receipt[1]))));
    } else {
      F128 sum = {0, 0};
      for (unsigned m = 0; m < a.members; ++m) {
        sum = add(sum, gather_value(a, m, a.ranges[m * (1 + a.shares) + field], r, mul));
      }
      a.out[t] = mul(alpha, sum);
    }
  }
}

}  // namespace

template <unsigned Groups>
static void launch_cycle_fold(const RouterFoldArgs& args, cudaStream_t stream) {
  if (args.warp_only) {
    router_fold_warp<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args, bjg::multiplier());
  } else {
    router_fold<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args, bjg::multiplier());
  }
}

// Zeroes the fold partials and the round counter, then runs the cycle grid.
extern "C" int bjg_router_slots_fold(const RouterFoldArgs* args, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (args->blocks == 0 || args->column_count > kColumns || args->pass_count > kPasses ||
      args->lo_bits >= 32 || args->shards == 0 || args->shards > kMaxShards ||
      (args->shards & (args->shards - 1)) != 0) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t fields = (args->fold_fields + args->bytecode_rows + 1) * args->shards;
  if (cudaError_t e = cudaMemsetAsync(args->partials, 0, fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  if (cudaError_t e = cudaMemsetAsync(args->counter, 0, sizeof(unsigned), s); e != cudaSuccess) {
    return int(e);
  }
  if (args->column_count <= kDigitsPerWord) {
    launch_cycle_fold<1>(*args, s);
  } else {
    launch_cycle_fold<4>(*args, s);
  }
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_fold_statics(const RouterFoldArgs* args, void* stream) {
  const unsigned blocks = bjg::grid_for(args->bytecode_rows + 1);
  router_fold<0><<<blocks, kFoldThreads, 0, cudaStream_t(stream)>>>(*args, bjg::multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_fold_merge(const RouterFoldArgs* args, void* stream) {
  router_fold_merge<<<bjg::grid_for(args->fold_fields), kFoldThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_round(const RouterRoundArgs* args, void* stream) {
  if (args->blocks == 0 || args->blocks > kMaxBlocks) return int(cudaErrorInvalidValue);
  router_round<<<args->blocks, kRoundThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                         bjg::multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_terminal(const RouterTerminalArgs* args, void* stream) {
  if (args->first + args->len > kShapes) return int(cudaErrorInvalidValue);
  router_terminal<<<1, 32, 0, cudaStream_t(stream)>>>(*args, bjg::multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_gather_round(const RouterGatherRound* args, void* stream) {
  router_gather_round<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args, bjg::multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_router_slots_gather_exit(const RouterGatherExit* args, void* stream) {
  router_gather_exit<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args, bjg::multiplier());
  return int(cudaGetLastError());
}
