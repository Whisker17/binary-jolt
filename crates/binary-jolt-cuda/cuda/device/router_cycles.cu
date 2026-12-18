// Folded `router.cycles` rounds: the five native weighted members lifted from the
// resident trace words, the message that combines them, and the terminal binds. `src/device/schedule/router_cycles.rs`
// declares the argument layouts and `router_cycles/model.rs` mirrors every kernel
// on the host for the fake-driver parity tests.
//
// Columns are the five sources in shape order, the eight selector factors in
// factor order, then the additive column. Round k pairs entries 2p and 2p + 1 of
// the column bound by k challenges; the decoded rounds (k <= first write) bind
// those challenges on the fly over 2^k cycles per entry, loading 32 consecutive
// cycles per warp for unit-stride coalesced global reads and staging 4 KiB
// nibble-lift and scaled-factor tables in shared memory.

#include "launch.cuh"
#include "router_slots/selector.cuh"

namespace bjg {

constexpr unsigned kRcThreads = 128;
constexpr unsigned kRcWarps = kRcThreads / 32;
constexpr int kShapes = 5;
constexpr int kFactors = 8;
constexpr int kColumns = kShapes + kFactors + 1;
constexpr int kMaxWords = 8;
constexpr int kMaxDigits = 32;
constexpr int kDecoded = 3;
constexpr int kReply = 5;
constexpr int kMaxLogT = 31;
constexpr int kOpeningsPerOp = 32;
constexpr int kBytecodeWords = 4;
constexpr int kEndpointWords = kMaxWords + kBytecodeWords;
constexpr int kScannedFields = kEndpointWords + 3;
constexpr int kEndpointRowStride = kBytecodeWords + 1;
constexpr int kFactorCacheLen = 257;
constexpr uint32_t kRcSmemFactors = 256;
constexpr uint64_t kEndpointSmemHist = 2048;
// `Failure::RoundSum` in the schedule receipt (`SchedulePlan::receipt`).
constexpr uint64_t kRoundSum = 2;

// Run-state fields, as `state` in `router_cycles.rs`.
constexpr int kScale = 0;
constexpr int kInverse = 8;
constexpr int kAdditive = 16;
constexpr int kActive = 18;
constexpr int kScalar = 19;
constexpr int kClaim = 20;
constexpr int kMessage = 21;
constexpr int kPartials = kMessage + 6;
constexpr int kFactorCache = kPartials + kReply * kMaxBlocks;
constexpr int kBivarFields = kReply * kReply;

// `ImageArgs` in `router_cycles/image.rs`.
struct RcImage {
  uint64_t bytes, coefficients, rows, row_count, endpoints, count_weights;
  uint64_t digit_tables[kMaxDigits];
  uint64_t factor_tables[kFactors];
  uint32_t digit_lens[kMaxDigits];
  uint32_t factor_lens[kFactors];
  uint32_t factor_digit[kFactors];
  uint32_t sources[kShapes];
  uint32_t columns[kFactors];
  uint32_t word_terms[kMaxWords], digit_shapes[kMaxDigits];
  uint32_t words, digits, additive, selectors[kMaxDigits], inc_word, pad;
};

// `RoundArgs` in `router_cycles.rs`.
struct RcRoundArgs {
  uint64_t words[kMaxWords];
  uint64_t index, digits, flags, rows, cycles, image, state, eq, read, write, r_cycle;
  uint64_t draws[kDecoded];
  uint64_t pairs, prefix_pairs, read_last, read_stride, write_stride, lo_offset, hi_offset;
  uint64_t crossings[2], history_fault;
  uint32_t lo_bits, bound, decoded, blocks;
  RcImage layout;
};

// `ConfigureArgs` in `router_cycles.rs`.
struct RcConfigureArgs {
  uint64_t state, claims, image;
  uint64_t coefficients[kShapes];
  uint64_t factor_tables[kFactors];
  uint32_t factor_lens[kFactors];
  uint32_t kind[kFactors];
  uint32_t sources[kShapes];
  uint32_t additive_role;
};

// `FinishArgs` in `router_cycles.rs`.
// `status` is the schedule's status field and `op` this round's op index: an
// inconsistent singular round fails the batch there, as the interpreter's own
// checks do.
struct RcFinishArgs {
  uint64_t state, r_cycle, out, bind, status, op;
  uint32_t blocks, round;
  uint64_t inv_a[2], inv_a1[2], a4[2];
};

// `EndpointArgs` in `router_cycles.rs`.
struct RcEndpointArgs {
  uint64_t words[kMaxWords], index, image, scratch, draws[kMaxLogT], cycles, prefix;
  uint64_t crossings[2], history_fault, hist, hist_cap;
  uint32_t words_len, blocks, log_t, pad;
  RcImage layout;
};

// `TerminalArgs` in `router_cycles.rs`.
struct RcTerminalArgs {
  uint64_t bank, state, out, bind, stride, endpoint, image;
  uint32_t first, len, codes[kOpeningsPerOp];
  RcImage layout;
};

static_assert(sizeof(RcImage) == (6 + kMaxDigits + kFactors) * 8 +
              (5 + kShapes + 3 * kFactors + kMaxWords + 3 * kMaxDigits) * 4,
              "RcImage layout");
static_assert(sizeof(RcRoundArgs) == 32 * 8 + 4 * 4 + sizeof(RcImage), "RcRoundArgs layout");
static_assert(sizeof(RcConfigureArgs) == (3 + kShapes + kFactors) * 8 + (14 + kFactors) * 4,
              "RcConfigureArgs layout");
static_assert(sizeof(RcFinishArgs) == 6 * 8 + 2 * 4 + 6 * 8, "RcFinishArgs layout");
static_assert(sizeof(RcTerminalArgs) == 7 * 8 + (2 + kOpeningsPerOp) * 4 + sizeof(RcImage),
              "RcTerminalArgs layout");
static_assert(sizeof(RcEndpointArgs) == (kMaxWords + 10 + kMaxLogT) * 8 + 4 * 4 + sizeof(RcImage),
              "RcEndpointArgs layout");

__device__ __forceinline__ bool is_zero(F128 x) { return (x.lo | x.hi) == 0; }

__device__ __forceinline__ F128 rc_bind(F128 lo, F128 hi, F128 r, F128Mul mul) {
  const F128 delta = f128_add(lo, hi);
  return is_zero(delta) ? lo : f128_add(lo, mul(r, delta));
}

// Multiply by the polynomial indeterminate modulo x^128 + x^7 + x^2 + x + 1.
__device__ __forceinline__ F128 rc_mul_alpha(F128 d) {
  const uint64_t carry = uint64_t(0) - (d.hi >> 63);
  return {(d.lo << 1) ^ (carry & 0x87ull), (d.hi << 1) | (d.lo >> 63)};
}

__device__ __forceinline__ F128 load(uint64_t base, uint64_t index) {
  return reinterpret_cast<const F128*>(base)[index];
}

__device__ __forceinline__ void store(uint64_t base, uint64_t index, F128 value) {
  reinterpret_cast<F128*>(base)[index] = value;
}

__device__ __forceinline__ void rc_atomic_xor_f128(F128* dst, F128 val) {
  if (val.lo != 0) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
              static_cast<unsigned long long>(val.lo));
  }
  if (val.hi != 0) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
              static_cast<unsigned long long>(val.hi));
  }
}

// The omitted suffix starts at 2^low_bits. Its complement fixes all high bits to zero.
template <typename Draw>
__device__ F128 rc_suffix_mass(uint32_t bits, uint32_t low_bits, Draw draw, F128Mul mul) {
  const F128 one = {1, 0};
  F128 prefix = one;
  for (uint32_t bit = low_bits; bit < bits; ++bit) {
    prefix = mul(prefix, f128_add(one, draw(bit)));
  }
  return f128_add(one, prefix);
}

// x^(2^128 - 2): the inverse of a nonzero x, and zero for zero.
__device__ F128 rc_inverse(F128 x, F128Mul mul) {
  F128 base = mul(x, x);
  F128 result = {1, 0};
  for (int i = 1; i < 128; ++i) {
    result = mul(result, base);
    base = mul(base, base);
  }
  return result;
}

// Sums each lane over a `kRcThreads`-thread block; thread 0 holds the totals afterwards.
template <int N>
__device__ __forceinline__ void rc_block_reduce(F128 (&v)[N]) {
  __shared__ F128 warp_sums[N][kRcWarps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < N; ++k) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v[k] = f128_add(v[k], shuffle_xor(v[k], offset));
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) warp_sums[k][warp] = v[k];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      F128 s = {0, 0};
      for (unsigned w = 0; w < kRcWarps; ++w) s = f128_add(s, warp_sums[k][w]);
      v[k] = s;
    }
  }
}

// Stages the 16x16 nibble lift table (4 KiB) from the linear 8x256 byte table.
__device__ __forceinline__ void rc_stage_nibble(F128* s_nibble, uint64_t image, uint64_t bytes) {
  for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) {
    const unsigned b = i >> 5;
    const unsigned hi = (i >> 4) & 1u;
    const unsigned v = i & 15u;
    s_nibble[i] = load(image, bytes + b * 256 + (hi ? (v << 4) : v));
  }
}

__device__ __forceinline__ F128 rc_lift_nibble(const F128* s_nibble, uint64_t word) {
  uint64_t lo = 0, hi = 0;
  if (uint32_t w0 = uint32_t(word)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const F128 e = s_nibble[16 * n + ((w0 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  if (uint32_t w1 = uint32_t(word >> 32)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const F128 e = s_nibble[128 + 16 * n + ((w1 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  return {lo, hi};
}

__device__ __forceinline__ uint32_t rc_digit(const RcRoundArgs& a, uint64_t cycle, uint32_t slot,
                                             uint64_t row_digits) {
  if (a.layout.endpoints) {
    return router_selector::column_digit(reinterpret_cast<const uint64_t*>(a.rows), a.cycles,
                                         a.layout.selectors[slot], cycle, row_digits);
  }
  const uint64_t at = cycle * a.layout.digits + slot;
  const uint64_t word = reinterpret_cast<const uint64_t*>(a.digits)[at >> 2];
  return uint32_t(word >> (16 * (at & 3))) & 0xffffu;
}

__device__ __forceinline__ uint64_t rc_endpoint_row(const RcImage& layout, uint32_t row) {
  return layout.endpoints + 1 + uint64_t(row) * kEndpointRowStride;
}

// The prefix ends with five recipes, each a constant and four word coefficients.
__global__ void rc_image(RcImage layout, const F128* program, F128* image, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  rc_stage_nibble(s_nibble, reinterpret_cast<uint64_t>(image), layout.bytes);
  __syncthreads();
  const F128* recipes = image + layout.rows - kShapes * kEndpointRowStride;
  for (uint64_t row = global_thread(); row < layout.row_count; row += grid_stride()) {
    const F128 a = program[3 * row], b = program[3 * row + 1];
    const uint64_t words[kBytecodeWords] = {a.lo, a.hi, b.lo, b.hi};
    const uint64_t base = rc_endpoint_row(layout, uint32_t(row));
    F128 lifted[kBytecodeWords];
#pragma unroll
    for (int w = 0; w < kBytecodeWords; ++w) {
      lifted[w] = rc_lift_nibble(s_nibble, words[w]);
      image[base + w] = lifted[w];
    }
    image[base + kBytecodeWords] = program[3 * row + 2];
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const F128* recipe = recipes + s * kEndpointRowStride;
      F128 value = recipe[0];
#pragma unroll
      for (int w = 0; w < kBytecodeWords; ++w) {
        if (!is_zero(recipe[w + 1])) value = f128_add(value, mul(recipe[w + 1], lifted[w]));
      }
      image[layout.rows + row * kShapes + s] = value;
    }
    if (row == 0) {
      const F128* variant = recipes + layout.sources[0] * kEndpointRowStride;
      image[layout.endpoints] = variant[0];
      const uint64_t end = layout.endpoints + 1 + layout.row_count * kEndpointRowStride;
#pragma unroll
      for (int w = 0; w < kBytecodeWords; ++w) image[end + w] = variant[w + 1];
    }
  }
}

// The entry at `index` of a register array, selected with constant indices so
// the array never spills to local memory.
__device__ __forceinline__ F128 rc_role(const F128 (&values)[kShapes], uint32_t index) {
  F128 out = {0, 0};
#pragma unroll
  for (int r = 0; r < kShapes; ++r) {
    if (index == uint32_t(r)) out = values[r];
  }
  return out;
}

struct RcRow {
  uint32_t index;
  uint64_t digits;
  bool exit;
};

__device__ __forceinline__ RcRow rc_row(const RcRoundArgs& a, uint64_t cycle) {
  const RcImage& L = a.layout;
  const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[cycle];
  const bool resident = L.endpoints && row < L.row_count;
  const uint64_t base = rc_endpoint_row(L, row);
  const F128 meta = resident ? load(a.image, base + kBytecodeWords) : F128{0, 0};
  const bool exit = L.additive && (L.endpoints
      ? (meta.hi & 1)
      : ((reinterpret_cast<const uint64_t*>(a.flags)[cycle >> 6] >> (cycle & 63)) & 1));
  return {row, meta.lo, exit};
}

__device__ __forceinline__ void rc_stage_factors(const RcRoundArgs& a, F128* s_factors,
                                                 uint32_t (&fac_off)[kFactors], bool by_role) {
  uint32_t total = 0;
#pragma unroll
  for (int i = 0; i < kFactors; ++i) {
    const uint32_t f = by_role ? a.layout.columns[i] : uint32_t(i);
    const uint32_t len = a.layout.factor_lens[f];
    if (len <= kFactorCacheLen && total + len <= kRcSmemFactors) {
      fac_off[i] = total;
      total += len;
    } else {
      fac_off[i] = 0xffffffffu;
    }
  }
#pragma unroll
  for (int i = 0; i < kFactors; ++i) {
    const uint32_t off = fac_off[i];
    if (off != 0xffffffffu) {
      const uint32_t f = by_role ? a.layout.columns[i] : uint32_t(i);
      const uint32_t len = a.layout.factor_lens[f];
      for (uint32_t e = threadIdx.x; e < len; e += blockDim.x) {
        s_factors[off + e] = load(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e);
      }
    }
  }
}

__device__ __forceinline__ F128 rc_factor_val(const RcRoundArgs& a, uint32_t f, uint32_t e,
                                              const F128* s_factors, uint32_t off, F128Mul mul) {
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0 || e >= len) return {0, 0};
  if (off != 0xffffffffu) return s_factors[off + e];
  return len <= kFactorCacheLen
      ? load(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e)
      : mul(load(a.image, a.layout.factor_tables[f] + e), load(a.state, kScale + f));
}

__device__ __forceinline__ F128 rc_factor_cached(const RcRoundArgs& a, uint64_t cycle, RcRow row,
                                                 uint32_t f, const F128* s_factors, uint32_t off,
                                                 F128Mul mul) {
  const uint32_t e = rc_digit(a, cycle, a.layout.factor_digit[f], row.digits);
  return rc_factor_val(a, f, e, s_factors, off, mul);
}

constexpr uint32_t kAllShapes = (1u << kShapes) - 1;

__device__ void rc_sources_regs(const RcRoundArgs& a, uint64_t cycle, RcRow row, uint32_t mask,
                                const F128* s_nibble, F128 (&v)[kShapes], F128Mul mul) {
  const RcImage& L = a.layout;
  const uint64_t img = a.image;
  uint32_t word_mask = 0;
#pragma unroll
  for (int s = 0; s < kShapes; ++s) {
    v[s] = {0, 0};
    if (mask & (1u << s)) {
      word_mask |= 3u << (2 * s);
      if (row.index < L.row_count) v[s] = load(img, L.rows + uint64_t(row.index) * kShapes + s);
    }
  }
  for (uint32_t w = 0; w < L.words && w < kMaxWords; ++w) {
    const uint32_t terms = L.word_terms[w] & word_mask;
    if (terms == 0) continue;
    const uint64_t word = reinterpret_cast<const uint64_t*>(a.words[w])[cycle];
    if (word == 0) continue;
    const F128 lifted = rc_lift_nibble(s_nibble, word);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const uint32_t term = (terms >> (2 * s)) & 3;
      if (term == 1) v[s] = f128_add(v[s], lifted);
      if (term == 2) v[s] = f128_add(v[s], mul(load(img, L.coefficients + s * L.words + w), lifted));
    }
  }
  for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
    const uint32_t len = L.digit_lens[k];
    const uint32_t shapes = L.digit_shapes[k] & mask;
    if (shapes == 0) continue;
    const uint32_t e = rc_digit(a, cycle, k, row.digits);
    if (e >= len) continue;
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (shapes & (1u << s)) {
        v[s] = f128_add(v[s], load(img, L.digit_tables[k] + uint64_t(s) * len + e));
      }
    }
  }
  if (L.count_weights != 0 && (mask & (1u << L.sources[0])) != 0 &&
      (a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0)) {
    const uint32_t variant = L.sources[0];
    F128 delta = {0, 0};
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      if (a.crossings[f] != 0 &&
          ((reinterpret_cast<const uint64_t*>(a.crossings[f])[cycle >> 6] >> (cycle & 63)) & 1ull) != 0) {
        delta = f128_add(delta, load(img, L.count_weights + f));
      }
    }
    if (!is_zero(delta)) {
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (variant == uint32_t(s)) v[s] = f128_add(v[s], delta);
      }
    }
  }
}

// Four consecutive fields of a later bind use separate 32-pair stripes.
__host__ __device__ __forceinline__ uint64_t rc_bank_index(uint64_t entry, uint64_t stride) {
  const uint64_t tile = stride < 128 ? stride : 128;
  const uint64_t mask = tile - 1;
  return tile < 4 ? entry : (entry & ~mask) + (entry & 3) * (tile / 4) + ((entry & mask) >> 2);
}

template <int bound>
__device__ __forceinline__ bool rc_need_q1(const RcRoundArgs& a) {
  // The finish kernel recovers q(1) from the running claim whenever l1 is nonzero.
  bool need_q1 = is_zero(load(a.r_cycle, 0)) || is_zero(load(a.state, kScalar));
  if constexpr (bound != 0) {
    constexpr int last = bound < 0 ? 0 : bound - 1;
    const F128 prev = load(a.r_cycle - sizeof(F128), 0);
    need_q1 |= is_zero(f128_add(f128_add(prev, F128{1, 0}), load(a.draws[last], 0)));
  }
  return need_q1;
}

__device__ __forceinline__ F128 rc_pair_weight(const RcRoundArgs& a, uint64_t p, uint64_t lo_mask,
                                               F128Mul mul, uint32_t first = 1) {
  return p == a.prefix_pairs
      ? rc_suffix_mass(__ffsll(a.pairs) - 1, __ffsll(p) - 1,
                       [&](uint32_t bit) { return load(a.r_cycle, first + bit); }, mul)
      : mul(load(a.eq, a.lo_offset + (p & lo_mask)), load(a.eq, a.hi_offset + (p >> a.lo_bits)));
}

template <int Halves>
__device__ __forceinline__ uint32_t rc_active_roles_warp(const F128 (*wb)[Halves], unsigned q,
                                                         const RcImage& L, uint32_t active) {
  auto present = [&](uint32_t col) {
    return !is_zero(wb[col][2 * q]) || !is_zero(wb[col][2 * q + 1]);
  };
  auto factor = [&](int f) { return present(kShapes + L.columns[f]); };
  if (!factor(0)) active &= ~1u;
  if (!factor(1)) active &= ~14u;
  if (!factor(2)) active &= ~6u;
  if (!factor(3)) active &= ~2u;
  if (!factor(4)) active &= ~4u;
  if (!factor(5)) active &= ~8u;
  if (!(factor(6) && factor(7)) && !(L.additive && present(kColumns - 1))) active &= ~16u;
  return active;
}

template <int Halves>
__device__ __forceinline__ F128 rc_at_warp(const F128 (*wb)[Halves], uint32_t col, unsigned q, int t) {
  const F128 l = wb[col][2 * q], h = wb[col][2 * q + 1];
  if (t == 0) return l;
  if (t == 1) return h;
  const F128 d = f128_add(l, h);
  const F128 at_alpha = f128_add(l, rc_mul_alpha(d));
  return t == 2 ? at_alpha : f128_add(at_alpha, d);
}

// One pair's reply slot `slot` in `{q(0), leading, q(α), q(α + 1), q(1)}`.
template <int Halves>
__device__ F128 rc_node_slot_warp(const F128 (*wb)[Halves], unsigned q, const RcImage& L,
                                  uint32_t active, unsigned slot, F128Mul mul) {
  if (slot == 1) {
    if (!(active & 6)) return {0, 0};
    auto slope = [&](uint32_t col) { return f128_add(wb[col][2 * q], wb[col][2 * q + 1]); };
    const F128 pair = mul(slope(kShapes + L.columns[1]), slope(kShapes + L.columns[2]));
    F128 trio = {0, 0};
    if (active & 2) trio = mul(slope(L.sources[1]), slope(kShapes + L.columns[3]));
    if (active & 4) trio = f128_add(trio, mul(slope(L.sources[2]), slope(kShapes + L.columns[4])));
    return mul(pair, trio);
  }
  const int t = slot == 0 ? 0 : (slot == 2 ? 2 : (slot == 3 ? 3 : 1));
  auto at = [&](uint32_t col) { return rc_at_warp(wb, col, q, t); };
  F128 total = {0, 0};
  if (active & 1) total = mul(at(L.sources[0]), at(kShapes + L.columns[0]));
  if (active & 14) {
    F128 inner = {0, 0};
    if (active & 6) {
      F128 trio = {0, 0};
      if (active & 2) trio = mul(at(L.sources[1]), at(kShapes + L.columns[3]));
      if (active & 4) trio = f128_add(trio, mul(at(L.sources[2]), at(kShapes + L.columns[4])));
      inner = mul(trio, at(kShapes + L.columns[2]));
    }
    if (active & 8) inner = f128_add(inner, mul(at(L.sources[3]), at(kShapes + L.columns[5])));
    total = f128_add(total, mul(inner, at(kShapes + L.columns[1])));
  }
  if (active & 16) {
    F128 selector = mul(at(kShapes + L.columns[6]), at(kShapes + L.columns[7]));
    if (L.additive) selector = f128_add(selector, at(kColumns - 1));
    total = f128_add(total, mul(at(L.sources[4]), selector));
  }
  return total;
}

__device__ __forceinline__ void rc_store_partials(const RcRoundArgs& a,
                                                  const F128 (&warp_sums)[kReply][kRcWarps]) {
  __syncthreads();
  if (threadIdx.x < kReply) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcWarps; ++w) s = f128_add(s, warp_sums[threadIdx.x][w]);
    store(a.state, kPartials + uint64_t(blockIdx.x) * kReply + threadIdx.x, s);
  }
}

__device__ __forceinline__ F128 rc_eval1_t(F128 a, F128 b, int t) {
  const F128 d = f128_add(a, b);
  const F128 endpoint = (t & 1) ? b : a;
  return (t & 2) ? f128_add(endpoint, rc_mul_alpha(d)) : (t == 4 ? d : endpoint);
}

__device__ __forceinline__ F128 rc_eval_bivar(const F128* base, int t0, int t1) {
  return rc_eval1_t(rc_eval1_t(base[0], base[1], t0), rc_eval1_t(base[2], base[3], t0), t1);
}

// For a cubic, the fourth finite value follows from the first three and its leading term.
__device__ __forceinline__ F128 rc_extend_cubic(F128 a, F128 b, F128 c, F128 lead) {
  const F128 d = rc_mul_alpha(lead);
  return f128_add(f128_add(a, b), f128_add(c, f128_add(d, rc_mul_alpha(d))));
}

__device__ __forceinline__ unsigned rc_grid_node(unsigned slot) {
  return slot == 1 ? 4 : (slot == 4 ? 1 : slot);
}

__device__ __forceinline__ uint32_t rc_ld_u32(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint64_t rc_ld_u64(const uint64_t* p) {
  uint64_t v;
  asm("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ F128 rc_ldg_f128(uint64_t base, uint64_t index) {
  const F128* p = reinterpret_cast<const F128*>(base) + index;
  uint64_t lo, hi;
  asm("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ void rc_st_f128(uint64_t base, uint64_t index, F128 v) {
  F128* p = reinterpret_cast<F128*>(base) + index;
  asm volatile("st.global.cs.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(v.lo), "l"(v.hi) : "memory");
}

__device__ __forceinline__ F128 rc_shfl_f128(F128 x, int src) {
  return {__shfl_sync(0xffffffffu, x.lo, src), __shfl_sync(0xffffffffu, x.hi, src)};
}

__device__ __forceinline__ RcRow rc_row_stream(const RcRoundArgs& a, uint64_t cycle) {
  const RcImage& L = a.layout;
  const uint32_t row = rc_ld_u32(reinterpret_cast<const uint32_t*>(a.index) + cycle);
  const bool resident = L.endpoints && row < L.row_count;
  const uint64_t base = rc_endpoint_row(L, row);
  const F128 meta = resident ? rc_ldg_f128(a.image, base + kBytecodeWords) : F128{0, 0};
  const bool exit = L.additive && (L.endpoints
      ? (meta.hi & 1)
      : ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.flags) + (cycle >> 6)) >>
          (cycle & 63)) & 1));
  return {row, meta.lo, exit};
}

__device__ __forceinline__ F128 rc_factor_ldg(const RcRoundArgs& a, uint32_t f, uint32_t e,
                                              F128Mul mul) {
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0u || e >= len) return {0, 0};
  return len <= kFactorCacheLen
      ? rc_ldg_f128(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e)
      : mul(rc_ldg_f128(a.image, a.layout.factor_tables[f] + e), rc_ldg_f128(a.state, kScale + f));
}

__device__ __forceinline__ F128 rc_pair_weight_ldg(const RcRoundArgs& a, uint64_t p,
                                                   uint64_t lo_mask, F128Mul mul,
                                                   uint32_t first = 1) {
  return p == a.prefix_pairs
      ? rc_suffix_mass(__ffsll(a.pairs) - 1, __ffsll(p) - 1,
                       [&](uint32_t bit) { return rc_ldg_f128(a.r_cycle, first + bit); }, mul)
      : mul(rc_ldg_f128(a.eq, a.lo_offset + (p & lo_mask)),
            rc_ldg_f128(a.eq, a.hi_offset + (p >> a.lo_bits)));
}

__device__ __forceinline__ unsigned rc_chunk_digit_fast(uint64_t value, unsigned bits) {
  if (value == 0ull) return 1u;
  if ((value & (value - 1ull)) == 0ull) {
    return unsigned(64 - __clzll(static_cast<long long>(value))) + 1u;
  }
  unsigned digit = 0;
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    if (i < bits) digit |= unsigned(__popcll(value & router_selector::digit_mask(i)) & 1) << i;
  }
  return digit + 1u;
}

struct RcSheet12 {
  uint64_t w1, w2;
};

__device__ __forceinline__ RcSheet12 rc_load_sheet12(const RcRoundArgs& a, uint64_t cycle) {
  const uint64_t* base = reinterpret_cast<const uint64_t*>(a.rows) + cycle * 4ull;
  return {rc_ld_u64(base + 1), rc_ld_u64(base + 2)};
}

__device__ __forceinline__ uint64_t rc_sheet12_stored(const RcSheet12& sr, uint32_t payload) {
  const unsigned start = (payload & 0xffffu) & 255u;
  const unsigned indicators = (1u << (payload >> 16)) - 1u;
  const unsigned offset = start & 63u;
  const unsigned word = start >> 6;
  uint64_t value = (word == 1u ? sr.w1 : sr.w2) >> offset;
  if (offset + indicators > 64u && word == 1u) value |= sr.w2 << (64u - offset);
  return value & ((uint64_t(1) << indicators) - 1ull);
}

__device__ __forceinline__ uint32_t rc_sheet12_digit(const RcSheet12& sr, uint32_t rule,
                                                     uint64_t row_digits) {
  const unsigned kind = rule >> 24;
  const uint32_t payload = rule & 0xffffffu;
  if (kind == router_selector::kRowDigit) return unsigned(row_digits >> (8u * payload)) & 0xffu;
  if (kind == router_selector::kFlag) {
    const unsigned col = payload & 255u;
    return unsigned(((col >> 6) == 1u ? sr.w1 : sr.w2) >> (col & 63u)) & 1u;
  }
  if (kind != router_selector::kChunk) return 0u;
  return rc_chunk_digit_fast(rc_sheet12_stored(sr, payload), payload >> 16);
}

// s_meta layout: [0]=used_words_mask, [1]=committed_digits_mask, [2]=row_digits_mask,
// [3]=flags (bit 0: single_sheet_12, bit 1: has_crossings).
__device__ __forceinline__ void rc_init_meta_and_base(uint32_t (&s_meta)[4],
                                                      F128 (&s_digit_base)[kShapes],
                                                      const RcRoundArgs& a) {
  if (threadIdx.x == 0u) {
    const RcImage& L = a.layout;
    uint32_t used_words = 0u, comm_digits = 0u, row_digits = 0u;
    bool sheet12 = (L.endpoints != 0ull);
    for (uint32_t w = 0; w < L.words && w < kMaxWords; ++w) {
      if (L.word_terms[w] != 0u) used_words |= 1u << w;
    }
    if (sheet12) {
      for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
        const uint32_t rule = L.selectors[k];
        const unsigned kind = rule >> 24;
        const uint32_t payload = rule & 0xffffffu;
        if (kind == router_selector::kFlag) {
          if (payload < 64u || payload >= 192u) sheet12 = false;
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 0u) comm_digits |= 1u << k;
        } else if (kind == router_selector::kChunk) {
          const unsigned start = payload & 0xffffu;
          const unsigned bits = payload >> 16;
          if (bits == 0u || bits > 6u) {
            sheet12 = false;
          } else {
            const unsigned end = start + ((1u << bits) - 1u);
            if (start < 64u || end > 192u) sheet12 = false;
          }
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 1u) comm_digits |= 1u << k;
        } else if (kind == router_selector::kRowDigit) {
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 0u) row_digits |= 1u << k;
        } else {
          sheet12 = false;
        }
      }
    }
    const bool has_cross = L.count_weights != 0 &&
        (a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0);
    s_meta[0] = used_words;
    s_meta[1] = comm_digits;
    s_meta[2] = row_digits;
    s_meta[3] = (sheet12 ? 1u : 0u) | (has_cross ? 2u : 0u);
  }
  __syncthreads();
  if (threadIdx.x < uint32_t(kShapes)) {
    F128 base = {0, 0};
    if (s_meta[3] & 1u) {
      const uint32_t s = threadIdx.x;
      uint32_t dm = s_meta[1];
      while (dm != 0u) {
        const uint32_t k = uint32_t(__ffs(int(dm)) - 1);
        dm &= dm - 1u;
        if ((a.layout.digit_shapes[k] & (1u << s)) == 0u) continue;
        const unsigned kind = a.layout.selectors[k] >> 24;
        const uint32_t zero_e = (kind == router_selector::kChunk) ? 1u : 0u;
        const uint32_t len = a.layout.digit_lens[k];
        base = f128_add(base, rc_ldg_f128(a.image, a.layout.digit_tables[k] + uint64_t(s) * len + zero_e));
      }
    }
    s_digit_base[threadIdx.x] = base;
  }
}

constexpr uint32_t kFacNzWords = 3;  // Covers factor_lens <= 96 (all RV64I factors: max 65).

__device__ __forceinline__ void rc_stage_fac_nz96(uint32_t (&s_fac_nz)[kFactors][kFacNzWords],
                                                  const RcRoundArgs& a) {
  for (uint32_t idx = threadIdx.x; idx < uint32_t(kFactors * kFacNzWords); idx += blockDim.x) {
    const uint32_t pos = idx / kFacNzWords;
    const uint32_t word = idx % kFacNzWords;
    const uint32_t f = a.layout.columns[pos];
    const uint32_t len = a.layout.factor_lens[f];
    uint32_t bits = 0u;
    if (len <= kFacNzWords * 32u) {
      const uint32_t base_e = word * 32u;
      for (uint32_t b = 0; b < 32u; ++b) {
        const uint32_t e = base_e + b;
        if (e > 0u && e < len &&
            !is_zero(rc_ldg_f128(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e))) {
          bits |= 1u << b;
        }
      }
    }
    s_fac_nz[pos][word] = bits;
  }
}

__device__ __forceinline__ bool rc_fac_is_nz96(const RcRoundArgs& a, int pos, uint32_t e,
                                               const uint32_t (&s_fac_nz)[kFactors][kFacNzWords],
                                               F128Mul mul) {
  const uint32_t f = a.layout.columns[pos];
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0u || e >= len) return false;
  if (len <= kFacNzWords * 32u) return ((s_fac_nz[pos][e >> 5] >> (e & 31u)) & 1u) != 0u;
  return !is_zero(rc_factor_ldg(a, f, e, mul));
}

__device__ void rc_sources_regs_sheet12(const RcRoundArgs& a, uint64_t cycle, RcRow row,
                                    const RcSheet12& sr, const uint32_t (&s_meta)[4],
                                    uint32_t mask, const F128* s_nibble,
                                    const F128 (&s_digit_base)[kShapes], F128 (&v)[kShapes],
                                    F128Mul mul) {
  const RcImage& L = a.layout;
  const uint64_t img = a.image;
  uint32_t word_mask = 0u;
#pragma unroll
  for (int s = 0; s < kShapes; ++s) {
    v[s] = {0, 0};
    if (mask & (1u << s)) {
      word_mask |= 3u << (2 * s);
      if (row.index < L.row_count) v[s] = rc_ldg_f128(img, L.rows + uint64_t(row.index) * kShapes + s);
    }
  }
  uint32_t wm = s_meta[0];
  while (wm != 0u) {
    const uint32_t w = uint32_t(__ffs(int(wm)) - 1);
    wm &= wm - 1u;
    const uint32_t terms = L.word_terms[w] & word_mask;
    if (terms == 0u) continue;
    const uint64_t word = rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[w]) + cycle);
    if (word == 0ull) continue;
    const F128 lifted = rc_lift_nibble(s_nibble, word);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const uint32_t term = (terms >> (2 * s)) & 3u;
      if (term == 1u) v[s] = f128_add(v[s], lifted);
      else if (term == 2u) {
        v[s] = f128_add(v[s], mul(rc_ldg_f128(img, L.coefficients + s * L.words + w), lifted));
      }
    }
  }
  const uint32_t flags = s_meta[3];
  if (flags & 1u) {
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (mask & (1u << s)) v[s] = f128_add(v[s], s_digit_base[s]);
    }
    if ((sr.w1 | sr.w2) != 0ull) {
      uint32_t dm = s_meta[1];
      while (dm != 0u) {
        const uint32_t k = uint32_t(__ffs(int(dm)) - 1);
        dm &= dm - 1u;
        const uint32_t shapes = L.digit_shapes[k] & mask;
        if (shapes == 0u) continue;
        const uint32_t rule = L.selectors[k];
        const unsigned kind = rule >> 24;
        const uint32_t payload = rule & 0xffffffu;
        const uint32_t len = L.digit_lens[k];
        uint32_t e = 0u, zero_e = 0u;
        if (kind == router_selector::kFlag) {
          const unsigned col = payload & 255u;
          if ((((col >> 6) == 1u ? sr.w1 : sr.w2) >> (col & 63u) & 1ull) == 0ull) continue;
          e = 1u;
          zero_e = 0u;
        } else {
          const uint64_t stored_val = rc_sheet12_stored(sr, payload);
          if (stored_val == 0ull) continue;
          e = rc_chunk_digit_fast(stored_val, payload >> 16);
          zero_e = 1u;
        }
        if (shapes == 1u) {
          const uint64_t base = L.digit_tables[k];
          v[0] = f128_add(v[0], rc_ldg_f128(img, base + zero_e));
          if (e < len) v[0] = f128_add(v[0], rc_ldg_f128(img, base + e));
        } else {
#pragma unroll
          for (int s = 0; s < kShapes; ++s) {
            if (shapes & (1u << s)) {
              const uint64_t base = L.digit_tables[k] + uint64_t(s) * len;
              v[s] = f128_add(v[s], rc_ldg_f128(img, base + zero_e));
              if (e < len) v[s] = f128_add(v[s], rc_ldg_f128(img, base + e));
            }
          }
        }
      }
    }
    uint32_t rdm = s_meta[2];
    while (rdm != 0u) {
      const uint32_t k = uint32_t(__ffs(int(rdm)) - 1);
      rdm &= rdm - 1u;
      const uint32_t shapes = L.digit_shapes[k] & mask;
      if (shapes == 0u) continue;
      const uint32_t len = L.digit_lens[k];
      const uint32_t e = unsigned(row.digits >> (8u * (L.selectors[k] & 0xffffffu))) & 0xffu;
      if (e >= len) continue;
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (shapes & (1u << s)) {
          v[s] = f128_add(v[s], rc_ldg_f128(img, L.digit_tables[k] + uint64_t(s) * len + e));
        }
      }
    }
  } else {
    for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
      const uint32_t len = L.digit_lens[k];
      const uint32_t shapes = L.digit_shapes[k] & mask;
      if (shapes == 0u) continue;
      const uint32_t e = rc_digit(a, cycle, k, row.digits);
      if (e >= len) continue;
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (shapes & (1u << s)) {
          v[s] = f128_add(v[s], rc_ldg_f128(img, L.digit_tables[k] + uint64_t(s) * len + e));
        }
      }
    }
  }
  if ((flags & 2u) && (mask & (1u << L.sources[0])) != 0u) {
    const uint32_t variant = L.sources[0];
    F128 delta = {0, 0};
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      if (a.crossings[f] != 0 &&
          ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.crossings[f]) + (cycle >> 6)) >>
            (cycle & 63)) & 1ull) != 0) {
        delta = f128_add(delta, rc_ldg_f128(img, L.count_weights + f));
      }
    }
    if (!is_zero(delta)) {
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (variant == uint32_t(s)) v[s] = f128_add(v[s], delta);
      }
    }
  }
}

__device__ __forceinline__ F128 rc_eval_quad1(F128 v0, F128 v1, F128 vinf, int t) {
  if (t == 0) return v0;
  if (t == 1) return v1;
  if (t == 4) return vinf;
  const F128 q1 = f128_add(f128_add(v0, v1), vinf);
  const F128 va = f128_add(v0, rc_mul_alpha(f128_add(q1, rc_mul_alpha(vinf))));
  return t == 2 ? va : f128_add(va, f128_add(q1, vinf));
}

__device__ __forceinline__ void rc_accum_quad9_inreg(F128* dst9, F128 a, F128 b, F128Mul mul) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned q_off = lane & 3u;
  F128 p0 = (!is_zero(a) && !is_zero(b)) ? mul(a, b) : F128{0, 0};
  const F128 ax = f128_add(a, shuffle_xor(a, 1));
  const F128 bx = f128_add(b, shuffle_xor(b, 1));
  const F128 ay = f128_add(a, shuffle_xor(a, 2));
  const F128 by = f128_add(b, shuffle_xor(b, 2));
  const F128 axy = f128_add(ax, shuffle_xor(ax, 2));
  const F128 bxy = f128_add(bx, shuffle_xor(bx, 2));
  const F128 ma = (q_off == 0u) ? ax : ((q_off == 1u) ? axy : ay);
  const F128 mb = (q_off == 0u) ? bx : ((q_off == 1u) ? bxy : by);
  F128 p1 = (!is_zero(ma) && !is_zero(mb)) ? mul(ma, mb) : F128{0, 0};
  F128 p2 = (q_off == 2u && !is_zero(ax) && !is_zero(bx)) ? mul(ax, bx) : F128{0, 0};
#pragma unroll
  for (int offset = 4; offset <= 16; offset <<= 1) {
    p0 = f128_add(p0, shuffle_xor(p0, offset));
    p1 = f128_add(p1, shuffle_xor(p1, offset));
    p2 = f128_add(p2, shuffle_xor(p2, offset));
  }
  if (lane == 0u) {
    dst9[0] = f128_add(dst9[0], p0);
    dst9[2] = f128_add(dst9[2], p1);
  } else if (lane == 1u) {
    dst9[1] = f128_add(dst9[1], p0);
    dst9[8] = f128_add(dst9[8], p1);
  } else if (lane == 2u) {
    dst9[3] = f128_add(dst9[3], p0);
    dst9[6] = f128_add(dst9[6], p1);
    dst9[5] = f128_add(dst9[5], p2);
  } else if (lane == 3u) {
    dst9[4] = f128_add(dst9[4], p0);
    dst9[7] = f128_add(dst9[7], p1);
  }
}

template <int Halves>
__device__ F128 rc_node_slot_warp_nz(const F128 (*wb)[Halves], unsigned q, const RcImage& L,
                                      uint32_t active, unsigned slot, F128Mul mul) {
  if (slot == 1) {
    if (!(active & 6)) return {0, 0};
    auto slope = [&](uint32_t col) { return f128_add(wb[col][2 * q], wb[col][2 * q + 1]); };
    const F128 f1 = slope(kShapes + L.columns[1]);
    const F128 f2 = slope(kShapes + L.columns[2]);
    if (is_zero(f1) || is_zero(f2)) return {0, 0};
    F128 trio = {0, 0};
    if (active & 2) {
      const F128 f3 = slope(kShapes + L.columns[3]);
      if (!is_zero(f3)) {
        const F128 s1 = slope(L.sources[1]);
        if (!is_zero(s1)) trio = mul(s1, f3);
      }
    }
    if (active & 4) {
      const F128 f4 = slope(kShapes + L.columns[4]);
      if (!is_zero(f4)) {
        const F128 s2 = slope(L.sources[2]);
        if (!is_zero(s2)) trio = f128_add(trio, mul(s2, f4));
      }
    }
    return is_zero(trio) ? F128{0, 0} : mul(mul(f1, f2), trio);
  }
  const int t = slot == 0 ? 0 : (slot == 2 ? 2 : (slot == 3 ? 3 : 1));
  auto at = [&](uint32_t col) { return rc_at_warp(wb, col, q, t); };
  F128 total = {0, 0};
  if (active & 1) {
    const F128 f0 = at(kShapes + L.columns[0]);
    if (!is_zero(f0)) {
      const F128 s0 = at(L.sources[0]);
      if (!is_zero(s0)) total = mul(s0, f0);
    }
  }
  if (active & 14) {
    const F128 f1 = at(kShapes + L.columns[1]);
    if (!is_zero(f1)) {
      F128 inner = {0, 0};
      if (active & 6) {
        const F128 f2 = at(kShapes + L.columns[2]);
        if (!is_zero(f2)) {
          F128 trio = {0, 0};
          if (active & 2) {
            const F128 f3 = at(kShapes + L.columns[3]);
            if (!is_zero(f3)) {
              const F128 s1 = at(L.sources[1]);
              if (!is_zero(s1)) trio = mul(s1, f3);
            }
          }
          if (active & 4) {
            const F128 f4 = at(kShapes + L.columns[4]);
            if (!is_zero(f4)) {
              const F128 s2 = at(L.sources[2]);
              if (!is_zero(s2)) trio = f128_add(trio, mul(s2, f4));
            }
          }
          if (!is_zero(trio)) inner = mul(trio, f2);
        }
      }
      if (active & 8) {
        const F128 f5 = at(kShapes + L.columns[5]);
        if (!is_zero(f5)) {
          const F128 s3 = at(L.sources[3]);
          if (!is_zero(s3)) inner = f128_add(inner, mul(s3, f5));
        }
      }
      if (!is_zero(inner)) total = f128_add(total, mul(inner, f1));
    }
  }
  if (active & 16) {
    const F128 f6 = at(kShapes + L.columns[6]);
    const F128 f7 = at(kShapes + L.columns[7]);
    F128 selector = (!is_zero(f6) && !is_zero(f7)) ? mul(f6, f7) : F128{0, 0};
    if (L.additive) selector = f128_add(selector, at(kColumns - 1));
    if (!is_zero(selector)) {
      const F128 s4 = at(L.sources[4]);
      if (!is_zero(s4)) total = f128_add(total, mul(s4, selector));
    }
  }
  return total;
}

// Bank A is scratch for the grid until the first bank write.
// A warp decodes eight quads using streaming reads, single-load sheet12 digits,
// in-register 9-point Role 0, compacted 2-wide 16-point cubics, and 25-point quartics.
__global__ void __launch_bounds__(kRcThreads, 5)
rc_round_r01_fused_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_digit_base[kShapes];
  __shared__ uint32_t s_fac_nz[kFactors][kFacNzWords];
  __shared__ uint32_t s_meta[4];
  __shared__ F128 s_r0_9[kRcWarps][9];
  __shared__ uint8_t s_qact[kRcWarps][8];
  __shared__ F128 quartic[kRcWarps][25];
  __shared__ union {
    F128 col[kRcWarps][6][32];
    struct {
      F128 w16[kRcWarps][16];
      F128 w25[kRcWarps][25];
      F128 b16[16];
      F128 b25[25];
    } red;
  } smem;

  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_init_meta_and_base(s_meta, s_digit_base, a);
  rc_stage_fac_nz96(s_fac_nz, a);
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  if (lane < 9u) s_r0_9[warp][lane] = {0, 0};
  if (lane < 25u) quartic[warp][lane] = {0, 0};
  __syncthreads();

  const bool need_q1 = rc_need_q1<0>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const F128 additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t work_1 = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t total_tiles = (work_1 + 7) >> 3;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcWarps;

  const unsigned q_off = lane & 3u, q_shift = lane & ~3u;
  const int half_warp = int(lane >> 4);
  const int pt16 = int(lane & 15u);
  const int t0_16 = ((pt16 & 3) == 3) ? 4 : (pt16 & 3);
  const int t1_16 = ((pt16 >> 2) == 3) ? 4 : (pt16 >> 2);
  const bool finite16 = (t0_16 != 4) && (t1_16 != 4);
  const int t0_25 = int(lane % 5u);
  const int t1_25 = int(lane / 5u);

  F128Accumulator acc16;
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_q = tile << 3;
    const uint64_t q_lane = base_q + (lane >> 2);
    const bool valid = q_lane < work_1;
    const uint64_t cycle = (base_q << 2) + lane;
    const RcRow row = valid ? rc_row_stream(a, cycle) : RcRow{0, 0, false};
    const bool sheet12 = (s_meta[3] & 1u) != 0u;
    const RcSheet12 sr = (valid && sheet12) ? rc_load_sheet12(a, cycle) : RcSheet12{0, 0};

    uint32_t e_pack[kFactors / 2] = {};
    uint32_t nz = 0u;
#pragma unroll
    for (int pos = 0; pos < kFactors; ++pos) {
      const uint32_t f = a.layout.columns[pos];
      const uint32_t slot = a.layout.factor_digit[f];
      const uint32_t e = valid
          ? (sheet12 ? rc_sheet12_digit(sr, a.layout.selectors[slot], row.digits)
                     : rc_digit(a, cycle, slot, row.digits))
          : 0u;
      e_pack[pos >> 1] |= (e & 0xffffu) << (16 * (pos & 1));
      if (rc_fac_is_nz96(a, pos, e, s_fac_nz, mul)) nz |= 1u << pos;
    }
    const bool is_exit = a.layout.additive && valid && row.exit && !is_zero(additive_scale);
    if (is_exit) nz |= 1u << kFactors;
    uint32_t quad_nz = nz | __shfl_xor_sync(0xffffffffu, nz, 1);
    quad_nz |= __shfl_xor_sync(0xffffffffu, quad_nz, 2);

    uint32_t quad_active = valid ? active : 0u;
    if (!(quad_nz & (1u << 0))) quad_active &= ~1u;
    if (!(quad_nz & (1u << 1))) quad_active &= ~14u;
    if (!(quad_nz & (1u << 2))) quad_active &= ~6u;
    if (!(quad_nz & (1u << 3))) quad_active &= ~2u;
    if (!(quad_nz & (1u << 4))) quad_active &= ~4u;
    if (!(quad_nz & (1u << 5))) quad_active &= ~8u;
    if (!((quad_nz & (1u << 6)) && (quad_nz & (1u << 7))) && !(quad_nz & (1u << kFactors))) {
      quad_active &= ~16u;
    }
    const uint32_t tile_active = __reduce_or_sync(0xffffffffu, quad_active);
    if (tile_active == 0u) continue;

    uint32_t shapes_mask = 0u;
#pragma unroll
    for (int role = 0; role < kShapes; ++role) {
      if (quad_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
    }
    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0u) {
      rc_sources_regs_sheet12(a, cycle, row, sr, s_meta, shapes_mask, s_nibble, s_digit_base, v,
                                mul);
    }

    F128 w_tmp = {0, 0};
    if (lane < 8u) {
      const uint64_t q = base_q + lane;
      if (q < work_1) w_tmp = rc_pair_weight_ldg(a, q, lo_mask, mul, 2);
    }
    const F128 w_q = rc_shfl_f128(w_tmp, int(lane >> 2));

    auto e_at = [&](int pos) -> uint32_t {
      return (e_pack[pos >> 1] >> (16 * (pos & 1))) & 0xffffu;
    };
    auto fac_at = [&](int pos) -> F128 {
      return rc_factor_ldg(a, a.layout.columns[pos], e_at(pos), mul);
    };

    // Role 0 (quadratic): zero-smem in-register 9-point {0, 1, ∞}².
    if (tile_active & 1u) {
      const F128 f0 = (quad_active & 1u) ? fac_at(0) : F128{0, 0};
      const F128 wf0 = is_zero(f0) ? F128{0, 0} : mul(w_q, f0);
      const F128 s0 = (quad_active & 1u) ? rc_role(v, a.layout.sources[0]) : F128{0, 0};
      rc_accum_quad9_inreg(s_r0_9[warp], s0, wf0, mul);
    }

    // Role 4 (branch): compacted 2-wide 16-point cubic with pre-scaled s4.
    if (tile_active & 16u) {
      const F128 s4 = (quad_active & 16u) ? rc_role(v, a.layout.sources[4]) : F128{0, 0};
      smem.col[warp][0][lane] = is_zero(s4) ? F128{0, 0} : mul(w_q, s4);
      smem.col[warp][1][lane] = (quad_active & 16u) ? fac_at(6) : F128{0, 0};
      smem.col[warp][2][lane] = (quad_active & 16u) ? fac_at(7) : F128{0, 0};
      smem.col[warp][3][lane] = is_exit ? additive_scale : F128{0, 0};
      __syncwarp();
      uint32_t r4_mask = __ballot_sync(0xffffffffu, q_off == 0u && (quad_active & 16u) != 0u);
      while (r4_mask != 0u) {
        const int q0 = (__ffs(int(r4_mask)) - 1) >> 2;
        r4_mask &= r4_mask - 1u;
        int q1 = -1;
        if (r4_mask != 0u) {
          q1 = (__ffs(int(r4_mask)) - 1) >> 2;
          r4_mask &= r4_mask - 1u;
        }
        const int q = half_warp == 0 ? q0 : q1;
        if (q >= 0) {
          const int off = 4 * q;
          const F128 f6_e = rc_eval_bivar(smem.col[warp][1] + off, t0_16, t1_16);
          const F128 f7_e = rc_eval_bivar(smem.col[warp][2] + off, t0_16, t1_16);
          F128 sel = (!is_zero(f6_e) && !is_zero(f7_e)) ? mul(f6_e, f7_e) : F128{0, 0};
          if (a.layout.additive && finite16) {
            sel = f128_add(sel, rc_eval_bivar(smem.col[warp][3] + off, t0_16, t1_16));
          }
          if (!is_zero(sel)) {
            const F128 ws4_e = rc_eval_bivar(smem.col[warp][0] + off, t0_16, t1_16);
            if (!is_zero(ws4_e)) acc16.add(ws4_e, sel, mul.zero);
          }
        }
      }
      __syncwarp();
    }

    // Roles 3 (Memory) and 1 & 2 (Shift/Compare) share pre-scaled factor 1.
    if (tile_active & 14u) {
      const uint32_t e1 = e_at(1);
      const uint32_t e1_0 = __shfl_sync(0xffffffffu, e1, int(q_shift));
      const bool f1_const = (((__ballot_sync(0xffffffffu, e1 != e1_0)) >> q_shift) & 0xfu) == 0u;
      const F128 f1 = (quad_active & 14u) ? fac_at(1) : F128{0, 0};
      const F128 wf1 = is_zero(f1) ? F128{0, 0} : mul(w_q, f1);

      // Role 3 (Memory): compacted 2-wide 16-pt cubic.
      if (tile_active & 8u) {
        const bool r3_has = (quad_active & 8u) != 0u;
        smem.col[warp][0][lane] = wf1;
        smem.col[warp][1][lane] = r3_has ? rc_role(v, a.layout.sources[3]) : F128{0, 0};
        smem.col[warp][2][lane] = r3_has ? fac_at(5) : F128{0, 0};
        __syncwarp();
        uint32_t r3_mask = __ballot_sync(0xffffffffu, q_off == 0u && r3_has);
        while (r3_mask != 0u) {
          const int q0 = (__ffs(int(r3_mask)) - 1) >> 2;
          r3_mask &= r3_mask - 1u;
          int q1 = -1;
          if (r3_mask != 0u) {
            q1 = (__ffs(int(r3_mask)) - 1) >> 2;
            r3_mask &= r3_mask - 1u;
          }
          const int q = half_warp == 0 ? q0 : q1;
          if (q >= 0) {
            const int off = 4 * q;
            const F128 f5_e = rc_eval_bivar(smem.col[warp][2] + off, t0_16, t1_16);
            if (!is_zero(f5_e)) {
              const F128 wf1_e = rc_eval_bivar(smem.col[warp][0] + off, t0_16, t1_16);
              if (!is_zero(wf1_e)) {
                const F128 s3_e = rc_eval_bivar(smem.col[warp][1] + off, t0_16, t1_16);
                if (!is_zero(s3_e)) acc16.add(wf1_e, mul(s3_e, f5_e), mul.zero);
              }
            }
          }
        }
        __syncwarp();
      }

      // Roles 1 & 2 (Shift/Compare): 1 staging, cubic when f1_const || f2_const, else quartic.
      if (tile_active & 6u) {
        const bool r12_has = (quad_active & 6u) != 0u;
        const uint32_t e2 = e_at(2);
        const uint32_t e2_0 = __shfl_sync(0xffffffffu, e2, int(q_shift));
        const bool f2_const =
            (((__ballot_sync(0xffffffffu, e2 != e2_0)) >> q_shift) & 0xfu) == 0u;
        const bool r12_cub = r12_has && (f1_const || f2_const);
        const bool r12_q4 = r12_has && !f1_const && !f2_const;

        if (q_off == 0u) s_qact[warp][lane >> 2] = uint8_t(quad_active);

        const F128 f2_val = r12_has ? fac_at(2) : F128{0, 0};
        smem.col[warp][0][lane] =
            r12_cub ? ((!is_zero(wf1) && !is_zero(f2_val)) ? mul(wf1, f2_val) : F128{0, 0}) : wf1;
        smem.col[warp][1][lane] = f2_val;
        if (tile_active & 2u) {
          smem.col[warp][2][lane] = rc_role(v, a.layout.sources[1]);
          smem.col[warp][3][lane] = fac_at(3);
        }
        if (tile_active & 4u) {
          smem.col[warp][4][lane] = rc_role(v, a.layout.sources[2]);
          smem.col[warp][5][lane] = fac_at(4);
        }
        __syncwarp();

        // Cubic r12 quads (f1_const || f2_const): 2-wide 16-pt into acc16.
        uint32_t deg3_mask = __ballot_sync(0xffffffffu, q_off == 0u && r12_cub);
        while (deg3_mask != 0u) {
          const int q0 = (__ffs(int(deg3_mask)) - 1) >> 2;
          deg3_mask &= deg3_mask - 1u;
          int q1 = -1;
          if (deg3_mask != 0u) {
            q1 = (__ffs(int(deg3_mask)) - 1) >> 2;
            deg3_mask &= deg3_mask - 1u;
          }
          const int q = half_warp == 0 ? q0 : q1;
          if (q >= 0) {
            const uint32_t qa = s_qact[warp][q];
            const int off = 4 * q;
            const F128 wf12_e = rc_eval_bivar(smem.col[warp][0] + off, t0_16, t1_16);
            if (!is_zero(wf12_e)) {
              F128 trio = {0, 0};
              if (qa & 2u) {
                const F128 f3_e = rc_eval_bivar(smem.col[warp][3] + off, t0_16, t1_16);
                if (!is_zero(f3_e)) {
                  const F128 s1_e = rc_eval_bivar(smem.col[warp][2] + off, t0_16, t1_16);
                  if (!is_zero(s1_e)) trio = mul(s1_e, f3_e);
                }
              }
              if (qa & 4u) {
                const F128 f4_e = rc_eval_bivar(smem.col[warp][5] + off, t0_16, t1_16);
                if (!is_zero(f4_e)) {
                  const F128 s2_e = rc_eval_bivar(smem.col[warp][4] + off, t0_16, t1_16);
                  if (!is_zero(s2_e)) trio = f128_add(trio, mul(s2_e, f4_e));
                }
              }
              if (!is_zero(trio)) acc16.add(wf12_e, trio, mul.zero);
            }
          }
        }

        // Full 25-point quartic quads.
        uint32_t deg4_m_mask = __ballot_sync(0xffffffffu, q_off == 0u && r12_q4);
        if (deg4_m_mask != 0u) {
          F128Accumulator acc25;
          while (deg4_m_mask != 0u) {
            const int q = (__ffs(int(deg4_m_mask)) - 1) >> 2;
            deg4_m_mask &= deg4_m_mask - 1u;
            if (lane < 25u) {
              const uint32_t qa = s_qact[warp][q];
              const int off = 4 * q;
              F128 trio = {0, 0};
              if (qa & 2u) {
                const F128 f3_e = rc_eval_bivar(smem.col[warp][3] + off, t0_25, t1_25);
                if (!is_zero(f3_e)) {
                  const F128 s1_e = rc_eval_bivar(smem.col[warp][2] + off, t0_25, t1_25);
                  if (!is_zero(s1_e)) trio = mul(s1_e, f3_e);
                }
              }
              if (qa & 4u) {
                const F128 f4_e = rc_eval_bivar(smem.col[warp][5] + off, t0_25, t1_25);
                if (!is_zero(f4_e)) {
                  const F128 s2_e = rc_eval_bivar(smem.col[warp][4] + off, t0_25, t1_25);
                  if (!is_zero(s2_e)) trio = f128_add(trio, mul(s2_e, f4_e));
                }
              }
              if (!is_zero(trio)) {
                const F128 wf1_e = rc_eval_bivar(smem.col[warp][0] + off, t0_25, t1_25);
                const F128 f2_e = rc_eval_bivar(smem.col[warp][1] + off, t0_25, t1_25);
                if (!is_zero(wf1_e) && !is_zero(f2_e)) {
                  acc25.add(mul(wf1_e, f2_e), trio, mul.zero);
                }
              }
            }
          }
          if (lane < 25u) quartic[warp][lane] = f128_add(quartic[warp][lane], acc25.reduce());
        }
        __syncwarp();
      }
    }
  }

  F128 v16 = acc16.reduce();
  v16 = f128_add(v16, shuffle_xor(v16, 16));
  const F128 v25 = (lane < 25u) ? quartic[warp][lane] : F128{0, 0};
  __syncthreads();
  if (lane < 16u) smem.red.w16[warp][lane] = v16;
  if (lane < 25u) smem.red.w25[warp][lane] = v25;
  __syncthreads();

  const unsigned t = threadIdx.x;
  if (t < 16u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcWarps; ++w) s = f128_add(s, smem.red.w16[w][t]);
    smem.red.b16[t] = s;
  }
  if (t < 25u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcWarps; ++w) s = f128_add(s, smem.red.w25[w][t]);
    smem.red.b25[t] = s;
  }
  if (t < 9u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcWarps; ++w) s = f128_add(s, s_r0_9[w][t]);
    s_r0_9[0][t] = s;
  }
  __syncthreads();

  if (t < 16u) {
    const int x = int(t & 3u), y = int(t >> 2);
    if (x < 3 && y < 3) {
      const F128 r0 = rc_eval_quad1(s_r0_9[0][0], s_r0_9[0][1], s_r0_9[0][2], x);
      const F128 r1 = rc_eval_quad1(s_r0_9[0][3], s_r0_9[0][4], s_r0_9[0][5], x);
      const F128 ri = rc_eval_quad1(s_r0_9[0][6], s_r0_9[0][7], s_r0_9[0][8], x);
      smem.red.b16[t] = f128_add(smem.red.b16[t], rc_eval_quad1(r0, r1, ri, y));
    }
  }
  __syncthreads();
  if (t < 4u) {
    F128* row = smem.red.b16 + 4 * t;
    row[3] = rc_extend_cubic(row[0], row[1], row[2], row[3]);
  }
  __syncthreads();
  if (t < 4u) {
    F128* col = smem.red.b16 + t;
    col[12] = rc_extend_cubic(col[0], col[4], col[8], col[12]);
  }
  __syncthreads();
  if (t < kBivarFields) {
    const unsigned x = t % kReply, y = t / kReply;
    F128 value = smem.red.b25[t];
    if (x < 4 && y < 4) value = f128_add(value, smem.red.b16[4 * y + x]);
    smem.red.b25[t] = value;
    store(a.read, blockIdx.x * kBivarFields + t, value);
  }
  __syncthreads();
  if (t < kReply) {
    const unsigned x = rc_grid_node(t);
    const F128 val = t == 4 && !need_q1 ? F128{0, 0}
        : rc_bind(smem.red.b25[x], smem.red.b25[kReply + x], load(a.r_cycle, 1), mul);
    store(a.state, kPartials + blockIdx.x * kReply + t, val);
  }
}

// P(X) = X(X+1)(X+α)(X+α+1) is monic with constant derivative α(α+1).
// Interpolate the four finite values and add leading * P at the transcript draw.
__global__ void rc_round_r1_from_bivar_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  const unsigned gid = blockIdx.x * kRcThreads + threadIdx.x;
  if (gid >= a.blocks * kReply) return;
  const unsigned slot = gid % kReply;
  if (slot == 4 && !rc_need_q1<1>(a)) {
    store(a.state, kPartials + gid, F128{0, 0});
    return;
  }
  const uint64_t base = (gid / kReply) * kBivarFields + kReply * rc_grid_node(slot);
  const F128 x = load(a.draws[0], 0);
  const F128 b = f128_add(x, F128{1, 0});
  const F128 c = f128_add(x, F128{2, 0});
  const F128 d = f128_add(x, F128{3, 0});
  const F128 ab = mul(x, b), cd = mul(c, d);
  const F128 inv_derivative = {0xffffffffffffffc1ull, 0x7fffffffffffffffull};
  F128Accumulator sum;
  sum.add(load(a.read, base), mul(b, cd), mul.zero);
  sum.add(load(a.read, base + 1), mul(x, cd), mul.zero);
  sum.add(load(a.read, base + 2), mul(d, ab), mul.zero);
  sum.add(load(a.read, base + 3), mul(c, ab), mul.zero);
  const F128 value = f128_add(mul(inv_derivative, sum.reduce()),
                              mul(load(a.read, base + 4), mul(ab, cd)));
  store(a.state, kPartials + gid, value);
}

// Decoded round 2: 1 warp processes 2 consecutive 32-cycle sub-tiles (16 halves = 8 pairs),
// binds each 4-cycle quad with streaming reads and single-load sheet12 digits, flushes Bank A
// in 32-lane 64-byte stripe bursts, and evaluates all 8 pairs x 4 reply slots across 32 lanes.
__global__ void __launch_bounds__(kRcThreads, 5)
rc_round_r2_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  constexpr int kHalves = 16;
  constexpr int kPairs = 8;
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_digit_base[kShapes];
  __shared__ uint32_t s_meta[4];
  __shared__ F128 warp_buf[kRcWarps][kColumns][kHalves];
  __shared__ F128 warp_sums[kReply][kRcWarps];

  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_init_meta_and_base(s_meta, s_digit_base, a);
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  if (lane == 0u) warp_sums[4][warp] = {0, 0};
  __syncthreads();

  const F128 draw0 = load(a.draws[0], 0);
  const F128 draw1 = load(a.draws[1], 0);
  const F128 w1 = mul(draw0, f128_add(draw1, F128{1, 0}));
  const F128 w2 = mul(f128_add(draw0, F128{1, 0}), draw1);
  const F128 w3 = mul(draw0, draw1);
  const bool need_q1 = rc_need_q1<2>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const F128 additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t total_tiles = (work + kPairs - 1) >> 3;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcWarps;
  const unsigned q_off = lane & 3u;
  const int quad_leader = int(lane & ~3u);
  const F128 lane_w = (q_off == 1u) ? w1 : ((q_off == 2u) ? w2 : ((q_off == 3u) ? w3 : F128{0, 0}));
  const unsigned q_eval = lane & 7u;
  const unsigned slot_eval = lane >> 3;
  const uint32_t n_cols = a.layout.additive ? uint32_t(kColumns) : uint32_t(kColumns - 1);
  const uint32_t half_lane = lane & 15u;
  const uint32_t col_off = lane >> 4;
  const uint32_t store_h = (half_lane & 3u) * 4u + (half_lane >> 2);

  auto bind_quad = [&](F128 x) {
    const F128 x0 = rc_shfl_f128(x, quad_leader);
    const F128 dx = f128_add(x, x0);
    if (__all_sync(0xffffffffu, is_zero(dx))) return x0;
    F128 t = (q_off == 0u) ? x0 : (is_zero(dx) ? F128{0, 0} : mul(lane_w, dx));
    t = f128_add(t, shuffle_xor(t, 1));
    return f128_add(t, shuffle_xor(t, 2));
  };

  F128 prod_sum = {0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_p = tile << 3;
    const bool sheet12 = (s_meta[3] & 1u) != 0u;
    for (int sub = 0; sub < 2; ++sub) {
      const uint64_t sub_base_p = base_p + uint64_t(sub * 4);
      if (sub_base_p >= work) break;
      const uint64_t p_lane = sub_base_p + (lane >> 3);
      const bool valid = p_lane < work;
      const bool write_half = (q_off == 0u) && valid;
      const uint32_t half_idx = uint32_t(sub * 8) + (lane >> 2);
      const uint64_t cycle = (sub_base_p << 3) + lane;
      const RcRow row = valid ? rc_row_stream(a, cycle) : RcRow{0, 0, false};
      const RcSheet12 sr = (valid && sheet12) ? rc_load_sheet12(a, cycle) : RcSheet12{0, 0};

#pragma unroll 1
      for (int f = 0; f < kFactors; ++f) {
        const uint32_t slot = a.layout.factor_digit[f];
        const uint32_t e = valid
            ? (sheet12 ? rc_sheet12_digit(sr, a.layout.selectors[slot], row.digits)
                       : rc_digit(a, cycle, slot, row.digits))
            : 0u;
        const uint32_t e0 = __shfl_sync(0xffffffffu, e, quad_leader);
        F128 bound_val;
        if (__all_sync(0xffffffffu, e == e0)) {
          bound_val = write_half ? rc_factor_ldg(a, f, e0, mul) : F128{0, 0};
        } else {
          const F128 raw = valid ? rc_factor_ldg(a, f, e, mul) : F128{0, 0};
          bound_val = bind_quad(raw);
        }
        if (write_half) warp_buf[warp][kShapes + f][half_idx] = bound_val;
      }
      if (a.layout.additive) {
        const bool ex = valid && row.exit;
        if (__all_sync(0xffffffffu, !ex)) {
          if (write_half) warp_buf[warp][kColumns - 1][half_idx] = {0, 0};
        } else {
          const F128 bound_val = bind_quad(ex ? additive_scale : F128{0, 0});
          if (write_half) warp_buf[warp][kColumns - 1][half_idx] = bound_val;
        }
      }
      F128 v[kShapes] = {};
      if (valid) {
        rc_sources_regs_sheet12(a, cycle, row, sr, s_meta, kAllShapes, s_nibble, s_digit_base,
                                     v, mul);
      }
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        const F128 bound_val = bind_quad(v[s]);
        if (write_half) warp_buf[warp][s][half_idx] = bound_val;
      }
    }
    __syncwarp();

    if (a.write != 0) {
      const bool valid_h = (base_p + (store_h >> 1)) < work;
      const uint64_t w_idx =
          valid_h ? rc_bank_index((base_p << 1) + store_h, a.write_stride) : 0;
#pragma unroll 1
      for (uint32_t c = 0; c < n_cols; c += 2) {
        const uint32_t col = c + col_off;
        if (valid_h && col < n_cols) {
          rc_st_f128(a.write, uint64_t(col) * a.write_stride + w_idx,
                              warp_buf[warp][col][store_h]);
        }
      }
    }

    const uint64_t p = base_p + q_eval;
    const uint32_t pair_active =
        p < work ? rc_active_roles_warp(warp_buf[warp], q_eval, a.layout, active) : 0u;
    const F128 w_mine = (slot_eval == 0u && pair_active != 0u)
        ? rc_pair_weight_ldg(a, p, lo_mask, mul) : F128{0, 0};
    const F128 weight = rc_shfl_f128(w_mine, int(q_eval));
    if (pair_active != 0u) {
      const F128 node =
          rc_node_slot_warp_nz(warp_buf[warp], q_eval, a.layout, pair_active, slot_eval, mul);
      if (!is_zero(node)) prod_sum = f128_add(prod_sum, mul(weight, node));
    }
    if (need_q1) {
      F128 q1_tile = (pair_active != 0u && slot_eval == 0u)
          ? mul(weight, rc_node_slot_warp_nz(warp_buf[warp], q_eval, a.layout, pair_active, 4, mul))
          : F128{0, 0};
#pragma unroll
      for (int offset = 1; offset < kPairs; offset <<= 1) {
        q1_tile = f128_add(q1_tile, shuffle_xor(q1_tile, offset));
      }
      if (lane == 0u) warp_sums[4][warp] = f128_add(warp_sums[4][warp], q1_tile);
    }
    __syncwarp();
  }

  F128 val = prod_sum;
#pragma unroll
  for (int offset = 1; offset < kPairs; offset <<= 1) val = f128_add(val, shuffle_xor(val, offset));
  if ((lane & (kPairs - 1)) == 0) warp_sums[slot_eval][warp] = val;
  rc_store_partials(a, warp_sums);
}

// Round 0: 1 warp loads 32 consecutive cycles (16 pairs). Even lanes hold lo
// and evaluate q(0), q(α), leading; odd lanes hold hi and evaluate q(1), q(α+1)
// via the characteristic-2 identity hi ^ α(lo ^ hi) = lo ^ (α + 1)(lo ^ hi).
template <bool sparse>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_round_r0_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_factors[kRcSmemFactors];
  __shared__ F128 warp_sums[kReply][kRcWarps];
  uint32_t fac_off[kFactors];
  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_stage_factors(a, s_factors, fac_off, true);
  __syncthreads();

  const bool need_q1 = rc_need_q1<0>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const F128 additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t total_tiles = (work + 15) >> 4;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcWarps;
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const bool is_odd = (lane & 1u) != 0;

  F128Accumulator acc_end, acc_mid, acc_lead;
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_p = tile << 4;
    const uint64_t p = base_p + (lane >> 1);
    const bool valid = p < work;
    const uint64_t cycle = (base_p << 1) + lane;
    const RcRow row = valid ? rc_row(a, cycle) : RcRow{0, 0, false};

    uint32_t e_pos[kFactors];
    uint32_t nz = 0;
#pragma unroll
    for (int pos = 0; pos < kFactors; ++pos) {
      const uint32_t f = a.layout.columns[pos];
      const uint32_t e = valid ? rc_digit(a, cycle, a.layout.factor_digit[f], row.digits) : 0u;
      e_pos[pos] = e;
      if (!is_zero(rc_factor_val(a, f, e, s_factors, fac_off[pos], mul))) nz |= 1u << pos;
    }
    const F128 add_v = (a.layout.additive && valid && row.exit) ? additive_scale : F128{0, 0};
    if (!is_zero(add_v)) nz |= 1u << kFactors;
    const uint32_t pair_nz = nz | __shfl_xor_sync(0xffffffffu, nz, 1);

    uint32_t pair_active = valid ? active : 0u;
    if (!(pair_nz & (1u << 0))) pair_active &= ~1u;
    if (!(pair_nz & (1u << 1))) pair_active &= ~14u;
    if (!(pair_nz & (1u << 2))) pair_active &= ~6u;
    if (!(pair_nz & (1u << 3))) pair_active &= ~2u;
    if (!(pair_nz & (1u << 4))) pair_active &= ~4u;
    if (!(pair_nz & (1u << 5))) pair_active &= ~8u;
    if (!((pair_nz & (1u << 6)) && (pair_nz & (1u << 7))) && !(pair_nz & (1u << kFactors))) {
      pair_active &= ~16u;
    }
    if constexpr (sparse) {
      if (__all_sync(0xffffffffu, pair_active == 0)) continue;
    }

    uint32_t shapes_mask = kAllShapes;
    if constexpr (sparse) {
      shapes_mask = 0;
#pragma unroll
      for (int role = 0; role < kShapes; ++role) {
        if (pair_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
      }
    }
    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0) rc_sources_regs(a, cycle, row, shapes_mask, s_nibble, v, mul);

    if (a.write != 0 && valid) {
      const uint64_t w_idx = rc_bank_index(cycle, a.write_stride);
#pragma unroll
      for (int s = 0; s < kShapes; ++s) store(a.write, uint64_t(s) * a.write_stride + w_idx, v[s]);
#pragma unroll
      for (int pos = 0; pos < kFactors; ++pos) {
        const uint32_t f = a.layout.columns[pos];
        store(a.write, uint64_t(kShapes + f) * a.write_stride + w_idx,
              rc_factor_val(a, f, e_pos[pos], s_factors, fac_off[pos], mul));
      }
      if (a.layout.additive) store(a.write, uint64_t(kColumns - 1) * a.write_stride + w_idx, add_v);
    }

    auto pair_eval = [](F128 mine, F128& mid, F128& slope) {
      const F128 other = shuffle_xor(mine, 1);
      slope = f128_add(mine, other);
      mid = f128_add(mine, rc_mul_alpha(slope));
    };
    auto fac_at = [&](int pos) {
      return rc_factor_val(a, a.layout.columns[pos], e_pos[pos], s_factors, fac_off[pos], mul);
    };

    F128 end_val = {0, 0}, mid_val = {0, 0}, lead_val = {0, 0};
    {
      const F128 s0 = rc_role(v, a.layout.sources[0]), f0 = fac_at(0);
      F128 s0_m, s0_d, f0_m, f0_d;
      pair_eval(s0, s0_m, s0_d);
      pair_eval(f0, f0_m, f0_d);
      if (pair_active & 1) {
        if (!is_odd || need_q1) end_val = mul(s0, f0);
        mid_val = mul(s0_m, f0_m);
      }
    }
    {
      const F128 s4 = rc_role(v, a.layout.sources[4]), f6 = fac_at(6), f7 = fac_at(7);
      F128 s4_m, s4_d, f6_m, f6_d, f7_m, f7_d, add_m, add_d;
      pair_eval(s4, s4_m, s4_d);
      pair_eval(f6, f6_m, f6_d);
      pair_eval(f7, f7_m, f7_d);
      pair_eval(add_v, add_m, add_d);
      if (pair_active & 16) {
        if (!is_odd || need_q1) {
          end_val = f128_add(end_val, mul(s4, f128_add(mul(f6, f7), add_v)));
        }
        mid_val = f128_add(mid_val, mul(s4_m, f128_add(mul(f6_m, f7_m), add_m)));
      }
    }
    {
      const F128 f1 = fac_at(1), f2 = fac_at(2);
      F128 f1_m, f1_d, f2_m, f2_d;
      pair_eval(f1, f1_m, f1_d);
      pair_eval(f2, f2_m, f2_d);
      F128 trio_end = {0, 0}, trio_mid = {0, 0}, trio_d = {0, 0};
      {
        const F128 s1 = rc_role(v, a.layout.sources[1]), f3 = fac_at(3);
        F128 s1_m, s1_d, f3_m, f3_d;
        pair_eval(s1, s1_m, s1_d);
        pair_eval(f3, f3_m, f3_d);
        if (pair_active & 2) {
          if (!is_odd || need_q1) trio_end = mul(s1, f3);
          trio_mid = mul(s1_m, f3_m);
          if (!is_odd) trio_d = mul(s1_d, f3_d);
        }
      }
      {
        const F128 s2 = rc_role(v, a.layout.sources[2]), f4 = fac_at(4);
        F128 s2_m, s2_d, f4_m, f4_d;
        pair_eval(s2, s2_m, s2_d);
        pair_eval(f4, f4_m, f4_d);
        if (pair_active & 4) {
          if (!is_odd || need_q1) trio_end = f128_add(trio_end, mul(s2, f4));
          trio_mid = f128_add(trio_mid, mul(s2_m, f4_m));
          if (!is_odd) trio_d = f128_add(trio_d, mul(s2_d, f4_d));
        }
      }
      F128 inner_end = {0, 0}, inner_mid = {0, 0};
      if (pair_active & 6) {
        if (!is_odd || need_q1) inner_end = mul(trio_end, f2);
        inner_mid = mul(trio_mid, f2_m);
        if (!is_odd) lead_val = mul(mul(f1_d, f2_d), trio_d);
      }
      {
        const F128 s3 = rc_role(v, a.layout.sources[3]), f5 = fac_at(5);
        F128 s3_m, s3_d, f5_m, f5_d;
        pair_eval(s3, s3_m, s3_d);
        pair_eval(f5, f5_m, f5_d);
        if (pair_active & 8) {
          if (!is_odd || need_q1) inner_end = f128_add(inner_end, mul(s3, f5));
          inner_mid = f128_add(inner_mid, mul(s3_m, f5_m));
        }
      }
      if (pair_active & 14) {
        if (!is_odd || need_q1) end_val = f128_add(end_val, mul(inner_end, f1));
        mid_val = f128_add(mid_val, mul(inner_mid, f1_m));
      }
    }

    if (pair_active != 0) {
      const F128 weight = rc_pair_weight(a, p, lo_mask, mul);
      if (!is_odd || need_q1) acc_end.add(weight, end_val, mul.zero);
      acc_mid.add(weight, mid_val, mul.zero);
      if (!is_odd && !is_zero(lead_val)) acc_lead.add(weight, lead_val, mul.zero);
    }
  }

  F128 r_end = acc_end.reduce(), r_mid = acc_mid.reduce(), r_lead = acc_lead.reduce();
#pragma unroll
  for (int offset = 16; offset >= 2; offset >>= 1) {
    r_end = f128_add(r_end, shuffle_xor(r_end, offset));
    r_mid = f128_add(r_mid, shuffle_xor(r_mid, offset));
    r_lead = f128_add(r_lead, shuffle_xor(r_lead, offset));
  }
  if (lane == 0) {
    warp_sums[0][warp] = r_end;
    warp_sums[1][warp] = r_lead;
    warp_sums[2][warp] = r_mid;
  } else if (lane == 1) {
    warp_sums[3][warp] = r_mid;
    warp_sums[4][warp] = r_end;
  }
  rc_store_partials(a, warp_sums);
}

// Decoded rounds 1 and 3: 1 warp loads 32 consecutive cycles (`32 >> (bound + 1)`
// pairs), binds `2^bound` cycles per half via warp shuffles, writes `a.write`
// when active, and evaluates pairs x reply slots in parallel across the warp.
template <int bound, bool sparse = false>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_round_warp_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  static_assert(bound == 1 || bound == kDecoded);
  constexpr int kCyclesPerHalf = 1 << bound;
  constexpr int kHalves = 32 / kCyclesPerHalf;
  constexpr int kPairs = kHalves / 2;
  constexpr int kPairLog = 4 - bound;
  constexpr int kCycleLog = bound + 1;

  __shared__ F128 s_nibble[256];
  __shared__ F128 s_factors[kRcSmemFactors];
  __shared__ F128 weights[bound == kDecoded ? (1 << kDecoded) : 1];
  __shared__ F128 warp_buf[kRcWarps][kColumns][kHalves];
  __shared__ F128 warp_sums[kReply][kRcWarps];
  uint32_t fac_off[kFactors];
  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_stage_factors(a, s_factors, fac_off, false);
  if constexpr (bound == kDecoded) {
    if (threadIdx.x < (1u << kDecoded)) {
      F128 w = {1, 0};
      for (uint32_t j = 0; j < kDecoded; ++j) {
        const F128 r = load(a.draws[j], 0);
        w = mul(w, ((threadIdx.x >> j) & 1) ? r : f128_add(r, F128{1, 0}));
      }
      weights[threadIdx.x] = w;
    }
  }
  __syncthreads();

  const F128 draw0 = bound < kDecoded ? load(a.draws[0], 0) : F128{0, 0};
  const bool need_q1 = rc_need_q1<bound>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const F128 additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t total_tiles = (work + kPairs - 1) >> kPairLog;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcWarps;
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const F128 lane_w = bound == kDecoded ? weights[lane & 7u] : F128{0, 0};
  const unsigned half_idx = lane >> bound;
  const unsigned q_lane = lane >> kCycleLog;
  const unsigned q_eval = lane & (kPairs - 1);
  const unsigned slot_eval = lane >> kPairLog;

  auto bind_half = [&](F128 x, bool write_half) {
    if constexpr (bound == 1) {
      const F128 x1 = shuffle_xor(x, 1);
      return write_half ? rc_bind(x, x1, draw0, mul) : F128{0, 0};
    } else {
      x = is_zero(x) ? x : mul(lane_w, x);
      x = f128_add(x, shuffle_xor(x, 1));
      x = f128_add(x, shuffle_xor(x, 2));
      return f128_add(x, shuffle_xor(x, 4));
    }
  };

  F128Accumulator prod;
  F128 q1_sum = {0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_p = tile << kPairLog;
    const uint64_t p_lane = base_p + q_lane;
    const bool valid = p_lane < work;
    const bool write_half = (lane & (kCyclesPerHalf - 1)) == 0 && valid;
    const uint64_t cycle = (base_p << kCycleLog) + lane;
    const uint64_t w_idx = (a.write != 0 && write_half)
        ? rc_bank_index((base_p << 1) + half_idx, a.write_stride)
        : 0;
    const RcRow row = valid ? rc_row(a, cycle) : RcRow{0, 0, false};

#pragma unroll 1
    for (int f = 0; f < kFactors; ++f) {
      const F128 raw = valid ? rc_factor_cached(a, cycle, row, f, s_factors, fac_off[f], mul) : F128{0, 0};
      const F128 bound_val = bind_half(raw, write_half);
      if (write_half) {
        warp_buf[warp][kShapes + f][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(kShapes + f) * a.write_stride + w_idx, bound_val);
      }
    }
    if (a.layout.additive) {
      const F128 bound_val = bind_half((valid && row.exit) ? additive_scale : F128{0, 0}, write_half);
      if (write_half) {
        warp_buf[warp][kColumns - 1][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(kColumns - 1) * a.write_stride + w_idx, bound_val);
      }
    }

    uint32_t shapes_mask = kAllShapes;
    if constexpr (sparse) {
      __syncwarp();
      const uint32_t pair_active =
          valid ? rc_active_roles_warp(warp_buf[warp], q_lane, a.layout, active) : 0u;
      if (__all_sync(0xffffffffu, pair_active == 0)) {
        __syncwarp();
        continue;
      }
      shapes_mask = 0;
#pragma unroll
      for (int role = 0; role < kShapes; ++role) {
        if (pair_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
      }
    }

    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0) rc_sources_regs(a, cycle, row, shapes_mask, s_nibble, v, mul);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const F128 bound_val = bind_half(v[s], write_half);
      if (write_half) {
        warp_buf[warp][s][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(s) * a.write_stride + w_idx, bound_val);
      }
    }
    __syncwarp();

    const uint64_t p = base_p + q_eval;
    const bool eval_lane = (bound == 1) ? true : (slot_eval < 4 || (slot_eval == 4 && need_q1));
    if (p < work && eval_lane) {
      const uint32_t pair_active = rc_active_roles_warp(warp_buf[warp], q_eval, a.layout, active);
      if (pair_active != 0) {
        const F128 weight = rc_pair_weight(a, p, lo_mask, mul);
        const F128 node = rc_node_slot_warp(warp_buf[warp], q_eval, a.layout, pair_active, slot_eval, mul);
        prod.add(weight, node, mul.zero);
        if constexpr (bound == 1) {
          if (need_q1 && slot_eval == 0) {
            const F128 n4 = rc_node_slot_warp(warp_buf[warp], q_eval, a.layout, pair_active, 4, mul);
            q1_sum = f128_add(q1_sum, mul(weight, n4));
          }
        }
      }
    }
    __syncwarp();
  }

  F128 val = prod.reduce();
#pragma unroll
  for (int offset = 1; offset < kPairs; offset <<= 1) val = f128_add(val, shuffle_xor(val, offset));
  if ((lane & (kPairs - 1)) == 0 && slot_eval < (bound == 1 ? 4u : uint32_t(kReply))) {
    warp_sums[slot_eval][warp] = val;
  }
  if constexpr (bound == 1) {
#pragma unroll
    for (int offset = 1; offset < kPairs; offset <<= 1) {
      q1_sum = f128_add(q1_sum, shuffle_xor(q1_sum, offset));
    }
    if (lane == 0) warp_sums[4][warp] = q1_sum;
  }
  rc_store_partials(a, warp_sums);
}

struct RcLine {
  F128 l, h, a, b, d;
};

__device__ __forceinline__ RcLine rc_line(F128 l, F128 h) {
  const F128 d = f128_add(l, h);
  const F128 a = f128_add(l, rc_mul_alpha(d));
  return {l, h, a, f128_add(a, d), d};
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_bank_round_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  const F128 draw0 = load(a.draws[0], 0);
  const bool need_q1 = rc_need_q1<-1>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const RcImage& L = a.layout;

  F128 sums[kReply] = {};
  for (uint64_t p = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; p < work;
       p += uint64_t(gridDim.x) * kRcThreads) {
    const uint64_t e0 = 2 * p, e1 = e0 + 1;
    const bool repeat0 = 2 * e0 >= a.read_last, repeat1 = 2 * e1 >= a.read_last;
    const uint64_t first0 = repeat0 ? a.read_last : 2 * e0;
    const uint64_t first1 = repeat1 ? a.read_last : 2 * e1;
    const uint64_t low0 = rc_bank_index(first0, a.read_stride);
    const uint64_t high0 = rc_bank_index(first0 + 1, a.read_stride);
    const uint64_t low1 = rc_bank_index(first1, a.read_stride);
    const uint64_t high1 = rc_bank_index(first1 + 1, a.read_stride);
    const uint64_t w0 = a.write != 0 ? rc_bank_index(e0, a.write_stride) : 0;
    const uint64_t w1 = a.write != 0 ? rc_bank_index(e1, a.write_stride) : 0;

    auto load_pair = [&](uint32_t col, F128& lo_out, F128& hi_out) {
      const uint64_t rcol = uint64_t(col) * a.read_stride;
      const F128 l0 = load(a.read, rcol + low0);
      lo_out = repeat0 ? l0 : rc_bind(l0, load(a.read, rcol + high0), draw0, mul);
      const F128 l1 = load(a.read, rcol + low1);
      hi_out = repeat1 ? l1 : rc_bind(l1, load(a.read, rcol + high1), draw0, mul);
      if (a.write != 0) {
        const uint64_t wcol = uint64_t(col) * a.write_stride;
        store(a.write, wcol + w0, lo_out);
        store(a.write, wcol + w1, hi_out);
      }
    };

    F128 q0 = {0, 0}, qa = {0, 0}, qb = {0, 0}, q1 = {0, 0}, leading = {0, 0};

    {
      F128 f1_lo, f1_hi, f2_lo, f2_hi;
      load_pair(kShapes + L.columns[1], f1_lo, f1_hi);
      load_pair(kShapes + L.columns[2], f2_lo, f2_hi);
      const bool f1_on = (active & 14) && (!is_zero(f1_lo) || !is_zero(f1_hi));
      const bool f2_on = f1_on && (active & 6) && (!is_zero(f2_lo) || !is_zero(f2_hi));

      // The shared quadratic needs only its endpoints and leading coefficient.
      F128Accumulator at_zero, at_one, slope;
#pragma unroll
      for (int role = 1; role <= 2; ++role) {
        F128 sl, sh, fl, fh;
        load_pair(L.sources[role], sl, sh);
        load_pair(kShapes + L.columns[role + 2], fl, fh);
        if (f2_on && (active & (1u << role)) && (!is_zero(fl) || !is_zero(fh))) {
          at_zero.add(sl, fl, mul.zero);
          at_one.add(sh, fh, mul.zero);
          slope.add(f128_add(sl, sh), f128_add(fl, fh), mul.zero);
        }
      }
      F128 u0 = {}, u1 = {}, ua = {}, cubic = {};
      if (f2_on) {
        const F128 t0 = at_zero.reduce(), t1 = at_one.reduce(), t2 = slope.reduce();
        const F128 linear = f128_add(f128_add(t0, t1), t2);
        const F128 ta = f128_add(t0, rc_mul_alpha(f128_add(linear, rc_mul_alpha(t2))));
        const RcLine f2 = rc_line(f2_lo, f2_hi);
        u0 = mul(t0, f2.l);
        u1 = mul(t1, f2.h);
        ua = mul(ta, f2.a);
        cubic = mul(t2, f2.d);
      }
      F128 sl, sh, fl, fh;
      load_pair(L.sources[3], sl, sh);
      load_pair(kShapes + L.columns[5], fl, fh);
      if (f1_on && (active & 8) && (!is_zero(fl) || !is_zero(fh))) {
        u0 = f128_add(u0, mul(sl, fl));
        u1 = f128_add(u1, mul(sh, fh));
        ua = f128_add(ua, mul(rc_line(sl, sh).a, rc_line(fl, fh).a));
      }
      if (f1_on) {
        const RcLine f1 = rc_line(f1_lo, f1_hi);
        q0 = mul(u0, f1.l);
        qa = mul(ua, f1.a);
        qb = mul(rc_extend_cubic(u0, u1, ua, cubic), f1.b);
        if (need_q1) q1 = mul(u1, f1.h);
        if (f2_on) leading = mul(cubic, f1.d);
      }
    }

    // Role 0 (variant).
    {
      F128 s_lo, s_hi, f_lo, f_hi;
      load_pair(L.sources[0], s_lo, s_hi);
      load_pair(kShapes + L.columns[0], f_lo, f_hi);
      if ((active & 1) && (!is_zero(f_lo) || !is_zero(f_hi))) {
        const RcLine s = rc_line(s_lo, s_hi), f = rc_line(f_lo, f_hi);
        q0 = f128_add(q0, mul(s.l, f.l));
        qa = f128_add(qa, mul(s.a, f.a));
        qb = f128_add(qb, mul(s.b, f.b));
        if (need_q1) q1 = f128_add(q1, mul(s.h, f.h));
      }
    }

    // Role 4 (branch).
    {
      F128 s_lo, s_hi, f6_lo, f6_hi, f7_lo, f7_hi, add_lo = {0, 0}, add_hi = {0, 0};
      load_pair(L.sources[4], s_lo, s_hi);
      load_pair(kShapes + L.columns[6], f6_lo, f6_hi);
      load_pair(kShapes + L.columns[7], f7_lo, f7_hi);
      if (L.additive) load_pair(kColumns - 1, add_lo, add_hi);
      const bool f6_nz = !is_zero(f6_lo) || !is_zero(f6_hi);
      const bool f7_nz = !is_zero(f7_lo) || !is_zero(f7_hi);
      const bool add_nz = L.additive && (!is_zero(add_lo) || !is_zero(add_hi));
      if ((active & 16) && ((f6_nz && f7_nz) || add_nz)) {
        const RcLine s = rc_line(s_lo, s_hi), f6 = rc_line(f6_lo, f6_hi), f7 = rc_line(f7_lo, f7_hi);
        const RcLine add = rc_line(add_lo, add_hi);
        q0 = f128_add(q0, mul(s.l, f128_add(mul(f6.l, f7.l), add.l)));
        qa = f128_add(qa, mul(s.a, f128_add(mul(f6.a, f7.a), add.a)));
        qb = f128_add(qb, mul(s.b, f128_add(mul(f6.b, f7.b), add.b)));
        if (need_q1) q1 = f128_add(q1, mul(s.h, f128_add(mul(f6.h, f7.h), add.h)));
      }
    }

    if (is_zero(q0) && is_zero(leading) && is_zero(qa) && is_zero(qb) && (!need_q1 || is_zero(q1))) {
      continue;
    }
    const F128 weight = rc_pair_weight(a, p, lo_mask, mul);
    sums[0] = f128_add(sums[0], mul(weight, q0));
    sums[1] = f128_add(sums[1], mul(weight, leading));
    sums[2] = f128_add(sums[2], mul(weight, qa));
    sums[3] = f128_add(sums[3], mul(weight, qb));
    if (need_q1) sums[4] = f128_add(sums[4], mul(weight, q1));
  }

  rc_block_reduce<kReply>(sums);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < kReply; ++k) store(a.state, kPartials + uint64_t(blockIdx.x) * kReply + k, sums[k]);
  }
}

__global__ void rc_configure_kernel(RcConfigureArgs a, F128Mul mul) {
  const F128 one = {1, 0};
  F128 shape[kShapes];
#pragma unroll
  for (int s = 0; s < kShapes; ++s) shape[s] = load(a.coefficients[s], 0);
  F128 coefficient[kShapes];
  uint32_t active = 0;
#pragma unroll
  for (int r = 0; r < kShapes; ++r) {
    coefficient[r] = rc_role(shape, a.sources[r]);
    if (!is_zero(coefficient[r])) active |= 1u << r;
  }
  // One block per factor keeps the scaled tables independent and immutable across rounds.
  if (blockIdx.x < kFactors) {
    const int f = blockIdx.x;
    const F128 c = rc_role(coefficient, a.kind[f]);
    const bool scaled = !is_zero(c);
    if (threadIdx.x == 0) {
      store(a.state, kScale + f, scaled ? c : one);
      store(a.state, kInverse + f, scaled ? rc_inverse(c, mul) : one);
    }
    const uint32_t len = a.factor_lens[f];
    if (len <= kFactorCacheLen) {
      for (uint32_t e = threadIdx.x; e < len; e += blockDim.x) {
        const F128 value = load(a.image, a.factor_tables[f] + e);
        store(a.state, kFactorCache + f * kFactorCacheLen + e, scaled ? mul(c, value) : value);
      }
    }
    return;
  }
  if (threadIdx.x != 0) return;
  const F128 c = rc_role(coefficient, a.additive_role);
  const bool scaled = !is_zero(c);
  store(a.state, kAdditive, scaled ? c : one);
  store(a.state, kAdditive + 1, scaled ? rc_inverse(c, mul) : one);
  store(a.state, kActive, F128{active, 0});
  store(a.state, kScalar, one);
  F128 claim = {0, 0};
#pragma unroll
  for (int s = 0; s < kShapes; ++s) claim = f128_add(claim, mul(shape[s], load(a.claims, s)));
  store(a.state, kClaim, claim);
  for (int k = 0; k < 6; ++k) store(a.state, kMessage + k, F128{0, 0});
}

__device__ F128 rc_evaluate(uint64_t state, int at, int len, F128 x, F128Mul mul) {
  F128 value = {0, 0};
  for (int k = len - 1; k >= 0; --k) value = f128_add(mul(value, x), load(state, at + k));
  return value;
}

// Every array below is indexed by unrolled constants so that it stays in registers.
__global__ void rc_finish_kernel(RcFinishArgs a, F128Mul mul) {
  const F128 one = {1, 0};
  F128 reply[kReply] = {};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += kRcThreads) {
#pragma unroll
    for (int k = 0; k < kReply; ++k) {
      reply[k] = f128_add(reply[k], load(a.state, kPartials + uint64_t(b) * kReply + k));
    }
  }
  rc_block_reduce<kReply>(reply);
  if (threadIdx.x != 0) return;
  F128 claim = load(a.state, kClaim), scalar = load(a.state, kScalar);
  if (a.round != 0) {
    const F128 r = load(a.bind, 0);
    claim = rc_evaluate(a.state, kMessage, 6, r, mul);
    scalar = mul(scalar, f128_add(f128_add(one, load(a.r_cycle, a.round - 1)), r));
  }
  const F128 l1 = mul(scalar, load(a.r_cycle, a.round));
  const F128 l0 = f128_add(scalar, l1);
  const F128 q0 = reply[0], leading = reply[1], qa = reply[2], qb = reply[3];
  F128 q1;
  if (!is_zero(l1)) {
    q1 = mul(f128_add(claim, mul(l0, q0)), rc_inverse(l1, mul));
  } else {
    // The endpoints must still sum to the claim. Otherwise fail the batch at
    // this round, unless an earlier op already failed it.
    q1 = reply[4];
    if (!is_zero(f128_add(mul(l0, q0), claim)) && load(a.status, 0).lo == 0) {
      store(a.status, 0, F128{a.op + 1, kRoundSum});
    }
  }
  const F128 alpha = {2, 0}, alpha1 = {3, 0};
  const F128 inv_a = {a.inv_a[0], a.inv_a[1]}, inv_a1 = {a.inv_a1[0], a.inv_a1[1]};
  const F128 a4 = {a.a4[0], a.a4[1]};
  // p(t) = q(t) - leading t^4 at 0, 1, α, α + 1; (α + 1)^4 = α^4 + 1.
  const F128 p0 = q0, p1 = f128_add(q1, leading);
  const F128 pa = f128_add(qa, mul(leading, a4));
  const F128 pb = f128_add(qb, mul(leading, f128_add(a4, one)));
  const F128 f01 = f128_add(p1, p0);
  const F128 f12 = mul(f128_add(pa, p1), inv_a1);
  const F128 f23 = f128_add(pb, pa);
  const F128 f012 = mul(f128_add(f12, f01), inv_a);
  const F128 f123 = mul(f128_add(f23, f12), inv_a);
  const F128 f0123 = mul(f128_add(f123, f012), inv_a1);
  const F128 q[5] = {p0, f128_add(f128_add(f01, f012), mul(alpha, f0123)), f128_add(f012, mul(alpha1, f0123)),
                     f0123, leading};
  const F128 slope = f128_add(l0, l1);
  F128 m[6] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    m[k] = f128_add(m[k], mul(q[k], l0));
    m[k + 1] = f128_add(m[k + 1], mul(q[k], slope));
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) store(a.state, kMessage + k, m[k]);
  store(a.state, kClaim, claim);
  store(a.state, kScalar, scalar);
  store(a.out, 0, m[0]);
#pragma unroll
  for (int k = 2; k < 6; ++k) store(a.out, k - 1, m[k]);
  store(a.out, 5, m[1]);
}

// Use PC histogram compression when the dead bank fits all program rows and
// the active cycle prefix amortizes the O(row_count) reduction pass.
__host__ __device__ __forceinline__ bool rc_use_endpoint_hist(const RcEndpointArgs& a) {
  const uint64_t rows = a.layout.row_count;
  return a.hist != 0 && rows > 0 && rows <= a.hist_cap && a.prefix >= 256 && a.prefix >= 4 * rows;
}

__device__ __forceinline__ void rc_hist_add(F128* hist, uint32_t row, F128 val) {
  const unsigned active = __activemask();
  const unsigned peers = __match_any_sync(active, row);
  const unsigned leader = __ffs(peers) - 1;
  const unsigned lane = threadIdx.x & 31u;
  if (peers != (1u << lane)) {
    uint64_t lo = val.lo, hi = val.hi;
    unsigned mask = peers & ~(1u << leader);
    while (mask != 0) {
      const unsigned src = __ffs(mask) - 1;
      const unsigned a_lo = __shfl_sync(peers, unsigned(val.lo), src);
      const unsigned b_lo = __shfl_sync(peers, unsigned(val.lo >> 32), src);
      const unsigned a_hi = __shfl_sync(peers, unsigned(val.hi), src);
      const unsigned b_hi = __shfl_sync(peers, unsigned(val.hi >> 32), src);
      if (lane == leader) {
        lo ^= uint64_t(a_lo) | (uint64_t(b_lo) << 32);
        hi ^= uint64_t(a_hi) | (uint64_t(b_hi) << 32);
      }
      mask &= mask - 1;
    }
    if (lane != leader) return;
    val = {lo, hi};
  }
  rc_atomic_xor_f128(hist + row, val);
}

__global__ void rc_endpoint_equality(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint32_t high_bits = a.log_t - low_bits;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t total = low_len + (uint64_t(1) << high_bits);
  const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = tid; i < total; i += stride) {
    const bool high = i >= low_len;
    const uint64_t index = high ? i - low_len : i;
    const uint32_t start = high ? low_bits : 0;
    const uint32_t bits = high ? high_bits : low_bits;
    F128 eq = {1, 0};
    for (uint32_t bit = 0; bit < bits; ++bit) {
      const F128 r = load(a.draws[start + bit], 0);
      eq = mul(eq, ((index >> bit) & 1) ? r : f128_add(r, F128{1, 0}));
    }
    store(a.scratch, kScannedFields + i, eq);
  }
  if (rc_use_endpoint_hist(a)) {
    if (blockIdx.x == 0 && threadIdx.x < kScannedFields) store(a.scratch, threadIdx.x, F128{0, 0});
    for (uint64_t k = tid; k < a.layout.row_count; k += stride) store(a.hist, k, F128{0, 0});
  }
}

constexpr uint32_t kEndpointWordGroup = 4;
static_assert(kMaxWords == 2 * kEndpointWordGroup);

template <bool Fetched, typename Product>
__device__ __forceinline__ bool rc_endpoint_visit(const RcEndpointArgs& a, uint64_t cycle,
                                                   uint32_t first_word, const F128* s_nibble,
                                                   Product product) {
  if constexpr (Fetched) {
    const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[cycle];
    if (row >= a.layout.row_count) return false;
    const uint64_t base = rc_endpoint_row(a.layout, row);
#pragma unroll
    for (uint32_t word = 0; word < kBytecodeWords; ++word) {
      const F128 value = load(a.image, base + word);
      if (!is_zero(value)) product(word, value);
    }
    return (load(a.image, base + kBytecodeWords).hi & 2) != 0;
  } else {
#pragma unroll
    for (uint32_t word = 0; word < kEndpointWordGroup; ++word) {
      const uint32_t slot = first_word + word;
      if (slot < a.words_len) {
        const uint64_t value = reinterpret_cast<const uint64_t*>(a.words[slot])[cycle];
        if (value != 0) product(word, rc_lift_nibble(s_nibble, value));
      }
    }
    return false;
  }
}

template <bool Fetched>
__device__ void rc_endpoint_scan_group(const RcEndpointArgs& a, uint32_t first_word,
                                       const F128* s_nibble, F128Mul mul) {
  constexpr uint32_t fields = Fetched ? (kBytecodeWords + 3) : kEndpointWordGroup;
  constexpr uint32_t products = Fetched ? kBytecodeWords : kEndpointWordGroup;
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t partials = kScannedFields + low_len + (uint64_t(1) << (a.log_t - low_bits));
  const uint64_t active_low = a.prefix < low_len ? a.prefix : low_len;
  const uint32_t low_blocks = (active_low + kRcThreads - 1) / kRcThreads;
  const bool history_ok =
      a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0;
  F128 sums[fields] = {};
  if (low_blocks != 0) {
    const uint32_t partitions = a.blocks / low_blocks;
    const uint64_t low = uint64_t(blockIdx.x % low_blocks) * kRcThreads + threadIdx.x;
    const uint32_t first_high = blockIdx.x / low_blocks;
    if (low < active_low && first_high < partitions) {
      F128Accumulator accum[products];
      F128 advice = {0, 0};
      F128 straddle[2] = {{0, 0}, {0, 0}};
      for (uint64_t high = first_high, cycle = low + high * low_len; cycle < a.prefix;
           high += partitions, cycle += partitions * low_len) {
        const F128 weight = load(a.scratch, kScannedFields + low_len + high);
        if (rc_endpoint_visit<Fetched>(a, cycle, first_word, s_nibble, [&](uint32_t field, F128 value) {
              accum[field].add(weight, value, mul.zero);
            })) {
          advice = f128_add(advice, weight);
        }
        if constexpr (Fetched) {
          if (history_ok) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
              if (a.crossings[f] != 0 &&
                  ((reinterpret_cast<const uint64_t*>(a.crossings[f])[cycle >> 6] >> (cycle & 63)) & 1ull) != 0) {
                straddle[f] = f128_add(straddle[f], weight);
              }
            }
          }
        }
      }
      const F128 weight = load(a.scratch, kScannedFields + low);
#pragma unroll
      for (uint32_t word = 0; word < products; ++word) sums[word] = mul(weight, accum[word].reduce());
      if constexpr (Fetched) {
        sums[kBytecodeWords] = mul(weight, advice);
        sums[kBytecodeWords + 1] = mul(weight, straddle[0]);
        sums[kBytecodeWords + 2] = mul(weight, straddle[1]);
      }
    }
  }
  // The representative of the repeated suffix carries the mass of the whole suffix.
  if (blockIdx.x == 0 && threadIdx.x == 0 && a.prefix < a.cycles) {
    const F128 weight = rc_suffix_mass(a.log_t, __ffsll(a.prefix) - 1,
                                     [&](uint32_t bit) { return load(a.draws[bit], 0); }, mul);
    if (rc_endpoint_visit<Fetched>(a, a.prefix, first_word, s_nibble, [&](uint32_t field, F128 value) {
          sums[field] = f128_add(sums[field], mul(weight, value));
        })) {
      if constexpr (Fetched) sums[kBytecodeWords] = f128_add(sums[kBytecodeWords], weight);
    }
    if constexpr (Fetched) {
      if (history_ok) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          if (a.crossings[f] != 0 &&
              ((reinterpret_cast<const uint64_t*>(a.crossings[f])[a.prefix >> 6] >> (a.prefix & 63)) & 1ull) != 0) {
            sums[kBytecodeWords + 1 + f] = f128_add(sums[kBytecodeWords + 1 + f], weight);
          }
        }
      }
    }
  }
  rc_block_reduce<fields>(sums);
  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t word = 0; word < fields; ++word) {
      store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + first_word + word, sums[word]);
    }
  }
}

__device__ void rc_endpoint_scan_fetched_hist(const RcEndpointArgs& a, F128* smem, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t partials = kScannedFields + low_len + (uint64_t(1) << (a.log_t - low_bits));
  const uint64_t active_low = a.prefix < low_len ? a.prefix : low_len;
  const uint32_t low_blocks = (active_low + kRcThreads - 1) / kRcThreads;
  const bool history_ok =
      a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0;
  const uint32_t row_count = uint32_t(a.layout.row_count);
  const bool use_smem = a.layout.row_count <= kEndpointSmemHist;
  F128* const global_hist = reinterpret_cast<F128*>(a.hist);
  F128* const target = use_smem ? smem : global_hist;
  if (use_smem) {
    for (uint32_t k = threadIdx.x; k < row_count; k += kRcThreads) smem[k] = {0, 0};
    __syncthreads();
  }

  F128 straddle[2] = {{0, 0}, {0, 0}};
  if (low_blocks != 0) {
    const uint32_t partitions = a.blocks / low_blocks;
    const uint64_t low = uint64_t(blockIdx.x % low_blocks) * kRcThreads + threadIdx.x;
    const uint32_t first_high = blockIdx.x / low_blocks;
    if (low < active_low && first_high < partitions) {
      const F128 eq_lo = load(a.scratch, kScannedFields + low);
      uint32_t cached_row = 0xffffffffu;
      F128 cached_hi = {0, 0};
      for (uint64_t high = first_high, cycle = low + high * low_len; cycle < a.prefix;
           high += partitions, cycle += partitions * low_len) {
        const F128 eq_hi = load(a.scratch, kScannedFields + low_len + high);
        const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[cycle];
        if (row < row_count) {
          if (row == cached_row) {
            cached_hi = f128_add(cached_hi, eq_hi);
          } else {
            if (cached_row < row_count && !is_zero(cached_hi)) {
              rc_hist_add(target, cached_row, mul(eq_lo, cached_hi));
            }
            cached_row = row;
            cached_hi = eq_hi;
          }
        }
        if (history_ok) {
#pragma unroll
          for (int f = 0; f < 2; ++f) {
            if (a.crossings[f] != 0 &&
                ((reinterpret_cast<const uint64_t*>(a.crossings[f])[cycle >> 6] >> (cycle & 63)) & 1ull) != 0) {
              straddle[f] = f128_add(straddle[f], eq_hi);
            }
          }
        }
      }
      if (cached_row < row_count && !is_zero(cached_hi)) {
        rc_hist_add(target, cached_row, mul(eq_lo, cached_hi));
      }
      straddle[0] = mul(eq_lo, straddle[0]);
      straddle[1] = mul(eq_lo, straddle[1]);
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && a.prefix < a.cycles) {
    const F128 weight = rc_suffix_mass(a.log_t, __ffsll(a.prefix) - 1,
                                     [&](uint32_t bit) { return load(a.draws[bit], 0); }, mul);
    const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[a.prefix];
    if (row < row_count) rc_atomic_xor_f128(target + row, weight);
    if (history_ok) {
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        if (a.crossings[f] != 0 &&
            ((reinterpret_cast<const uint64_t*>(a.crossings[f])[a.prefix >> 6] >> (a.prefix & 63)) & 1ull) != 0) {
          straddle[f] = f128_add(straddle[f], weight);
        }
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (uint32_t k = threadIdx.x; k < row_count; k += kRcThreads) {
      if (!is_zero(smem[k])) rc_atomic_xor_f128(global_hist + k, smem[k]);
    }
  }
  rc_block_reduce<2>(straddle);
  if (threadIdx.x == 0) {
    store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + kEndpointWords + 1, straddle[0]);
    store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + kEndpointWords + 2, straddle[1]);
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_endpoint_scan(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  extern __shared__ F128 smem[];
  if (blockIdx.y == 2) {
    if (rc_use_endpoint_hist(a)) {
      rc_endpoint_scan_fetched_hist(a, smem, mul);
    } else {
      rc_endpoint_scan_group<true>(a, kMaxWords, nullptr, mul);
    }
  } else {
    rc_stage_nibble(smem, a.image, a.layout.bytes);
    __syncthreads();
    rc_endpoint_scan_group<false>(a, blockIdx.y * kEndpointWordGroup, smem, mul);
  }
}

__global__ void rc_endpoint_reduce(RcEndpointArgs a) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t partials =
      kScannedFields + (uint64_t(1) << low_bits) + (uint64_t(1) << (a.log_t - low_bits));
  const uint32_t word = threadIdx.x;
  if (word >= kScannedFields) return;
  F128 sum = {0, 0};
  for (uint32_t b = 0; b < a.blocks; ++b) {
    sum = f128_add(sum, load(a.scratch, partials + uint64_t(b) * kScannedFields + word));
  }
  store(a.scratch, word, sum);
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_endpoint_reduce_hist(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t partials =
      kScannedFields + (uint64_t(1) << low_bits) + (uint64_t(1) << (a.log_t - low_bits));
  if (blockIdx.x == 0) {
    const uint32_t word = threadIdx.x;
    if (word < kMaxWords || (word >= kEndpointWords + 1 && word < kScannedFields)) {
      F128 sum = {0, 0};
      for (uint32_t b = 0; b < a.blocks; ++b) {
        sum = f128_add(sum, load(a.scratch, partials + uint64_t(b) * kScannedFields + word));
      }
      store(a.scratch, word, sum);
    }
  }
  F128Accumulator accum[kBytecodeWords];
  F128 advice = {0, 0};
  for (uint64_t k = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; k < a.layout.row_count;
       k += uint64_t(gridDim.x) * kRcThreads) {
    const F128 h = load(a.hist, k);
    if (is_zero(h)) continue;
    const uint64_t base = rc_endpoint_row(a.layout, uint32_t(k));
#pragma unroll
    for (uint32_t w = 0; w < kBytecodeWords; ++w) {
      const F128 value = load(a.image, base + w);
      if (!is_zero(value)) accum[w].add(h, value, mul.zero);
    }
    if ((load(a.image, base + kBytecodeWords).hi & 2) != 0) advice = f128_add(advice, h);
  }
  F128 sums[kBytecodeWords + 1];
#pragma unroll
  for (uint32_t w = 0; w < kBytecodeWords; ++w) sums[w] = accum[w].reduce();
  sums[kBytecodeWords] = advice;
  rc_block_reduce<kBytecodeWords + 1>(sums);
  if (threadIdx.x == 0) {
    F128* const dst = reinterpret_cast<F128*>(a.scratch) + kMaxWords;
#pragma unroll
    for (uint32_t w = 0; w < kBytecodeWords + 1; ++w) rc_atomic_xor_f128(dst + w, sums[w]);
  }
}

__global__ void rc_terminal_kernel(RcTerminalArgs a, F128Mul mul) {
  const uint32_t lane = threadIdx.x;
  if (lane >= a.len) return;
  uint32_t column = a.first + lane;
  const F128 r = load(a.bind, 0);
  const uint64_t high = rc_bank_index(1, a.stride);
  if (a.endpoint) {
    const uint32_t code = a.codes[lane];
    if (code == 0xffffffffu) return;
    if (code < kScannedFields) {
      store(a.out, lane, load(a.endpoint, code));
      return;
    }
    if (code == kScannedFields) {
      const uint32_t variant = a.layout.sources[0];
      const uint64_t source = uint64_t(variant) * a.stride;
      F128 value = rc_bind(load(a.bank, source), load(a.bank, source + high), r, mul);
      value = f128_add(value, load(a.image, a.layout.endpoints));
      for (uint32_t w = 0; w < a.layout.words; ++w) {
        if (w == a.layout.inc_word) continue;
        const F128 coefficient = load(a.image, a.layout.coefficients + variant * a.layout.words + w);
        value = f128_add(value, mul(coefficient, load(a.endpoint, w)));
      }
      // Bytecode words contribute linearly, so the original lift coefficients
      // adjust their sum after reducing them at the cycle point.
      const uint64_t coefficients = a.layout.endpoints + 1 + a.layout.row_count * kEndpointRowStride;
#pragma unroll
      for (uint32_t w = 0; w < kBytecodeWords; ++w) {
        value = f128_add(value, mul(load(a.image, coefficients + w), load(a.endpoint, kMaxWords + w)));
      }
      if (a.layout.count_weights != 0) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          value = f128_add(
              value, mul(load(a.image, a.layout.count_weights + f),
                         load(a.endpoint, kEndpointWords + 1 + f)));
        }
      }
      store(a.out, lane, value);
      return;
    }
    column = code - (kScannedFields + 1) + kShapes;
  }
  if (column >= uint32_t(kColumns)) return;
  F128 value = rc_bind(load(a.bank, column * a.stride), load(a.bank, column * a.stride + high), r, mul);
  if (column >= uint32_t(kShapes) && column < uint32_t(kShapes + kFactors)) {
    value = mul(value, load(a.state, kInverse + column - kShapes));
  } else if (column == uint32_t(kColumns - 1)) {
    value = mul(value, load(a.state, kAdditive + 1));
  }
  store(a.out, lane, value);
}
}  // namespace bjg

using namespace bjg;

extern "C" int bjg_router_cycles_image(const RcImage* args, const F128* program, F128* image,
                                        void* stream) {
  rc_image<<<grid_for(args->row_count), kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, program, image, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_configure(const RcConfigureArgs* args, void* stream) {
  rc_configure_kernel<<<kFactors + 1, kRcThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_round(const RcRoundArgs* args, void* stream) {
  const auto st = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->decoded && args->bound < 2 && args->cycles >= 8) {
    if (!args->read || args->blocks > kMaxBlocks ||
        args->blocks * kBivarFields > args->read_stride * kColumns) return cudaErrorInvalidValue;
    if (args->bound == 0) {
      rc_round_r01_fused_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
    } else {
      const unsigned grid = (args->blocks * kReply + kRcThreads - 1) / kRcThreads;
      rc_round_r1_from_bivar_kernel<<<grid, kRcThreads, 0, st>>>(*args, mul);
    }
    return cudaGetLastError();
  }
  switch (args->decoded ? int(args->bound) : -1) {
    case 0:
      if (args->write) rc_round_r0_kernel<false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      else rc_round_r0_kernel<true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      break;
    case 1:
      if (args->write) rc_round_warp_kernel<1, false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      else rc_round_warp_kernel<1, true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      break;
    case 2: rc_round_r2_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul); break;
    case kDecoded: rc_round_warp_kernel<kDecoded><<<args->blocks, kRcThreads, 0, st>>>(*args, mul); break;
    default: rc_bank_round_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul); break;
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_finish(const RcFinishArgs* args, void* stream) {
  rc_finish_kernel<<<1, kRcThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_endpoint(const RcEndpointArgs* args, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  const auto mul = multiplier();
  const bool use_hist = rc_use_endpoint_hist(*args);
  const uint64_t entries = (uint64_t(1) << (args->log_t / 2)) + (uint64_t(1) << ((args->log_t + 1) / 2));
  const uint64_t eq_work = use_hist && args->layout.row_count > entries ? args->layout.row_count : entries;
  uint64_t eq_blocks = (eq_work + kRcThreads - 1) / kRcThreads;
  if (eq_blocks == 0) eq_blocks = 1;
  if (eq_blocks > kMaxBlocks) eq_blocks = kMaxBlocks;
  rc_endpoint_equality<<<unsigned(eq_blocks), kRcThreads, 0, st>>>(*args, mul);
  int status = cudaGetLastError();
  if (status != 0) return status;
  const bool smem_hist = use_hist && args->layout.row_count <= kEndpointSmemHist;
  const size_t smem_fields = smem_hist && args->layout.row_count > 256 ? size_t(args->layout.row_count) : 256;
  rc_endpoint_scan<<<dim3(args->blocks, 3), kRcThreads, smem_fields * sizeof(F128), st>>>(*args, mul);
  status = cudaGetLastError();
  if (status != 0) return status;
  if (use_hist) {
    uint64_t rblocks = (args->layout.row_count + kRcThreads - 1) / kRcThreads;
    if (rblocks == 0) rblocks = 1;
    if (rblocks > 512) rblocks = 512;
    rc_endpoint_reduce_hist<<<unsigned(rblocks), kRcThreads, 0, st>>>(*args, mul);
  } else {
    rc_endpoint_reduce<<<1, 32, 0, st>>>(*args);
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_terminal(const RcTerminalArgs* args, void* stream) {
  rc_terminal_kernel<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

#include "router_cycles/hosted.cuh"
#include "router_cycles/bridge.cuh"
