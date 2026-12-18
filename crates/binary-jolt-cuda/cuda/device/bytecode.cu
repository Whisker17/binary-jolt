// Batch `memory.bytecode`, the address phase of bytecode read checking:
// `sum_k sum_p H_p[k] R_p[k] + selector(k) Valid[k]` over the bytecode rows,
// bound low variable first. `src/device/schedule/bytecode.rs` mirrors every
// argument layout and drives the launches.
//
// The scatter fills the four cycle weight tables R_router, R_read, R_val and
// R_pc. R_pc stays unscaled: a round reading it straight from the scatter
// (`raw`) multiplies by `next` and adds `entry` at cycle 0's row.

#include "launch.cuh"
#include "bytecode_public.cuh"

namespace bjg {

constexpr unsigned kPairs = 4;
constexpr unsigned kColumns = 2 * kPairs + 1;
constexpr unsigned kValid = 2 * kPairs;
constexpr unsigned kPcWeight = 2 * kPairs - 1;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kRoundBlocks = 1024;
constexpr unsigned kColumnBlocks = 64;
constexpr unsigned kSheetColumns = 256;
constexpr unsigned kRowWords = kSheetColumns / 64;
constexpr unsigned kTileBits = 8;
constexpr unsigned kSmallRows = 512;
constexpr unsigned kSmallThreads = 256;
constexpr unsigned kHashSlots = 512;
constexpr unsigned kHashThreads = 512;
constexpr uint64_t kMaxSmallBlocks = 512;
constexpr uint64_t kMaxMidBlocks = 340;
constexpr uint64_t kMaxHashBlocks = 1024;
constexpr uint32_t kNoRow = 0xffffffffu;
static_assert(kBlockThreads == kSheetColumns, "the terminal folds one column per thread");
static_assert(kBlockThreads == (1u << kTileBits), "the terminal splits equality at the tile");

// `ScatterArgs` in `src/device/schedule/bytecode.rs`.
struct BytecodeScatterArgs {
  const uint32_t* indices;
  const F128* eq;
  F128* weights;
  unsigned* counter;
  uint64_t cycles;
  uint64_t rows;
  uint32_t lo_bits;
  uint32_t chunk_bits;
};
static_assert(sizeof(BytecodeScatterArgs) == 56, "BytecodeScatterArgs layout");

// `RoundArgs` in `src/device/schedule/bytecode.rs`.
struct BytecodeRoundArgs {
  const F128* source[kColumns];
  F128* target[kColumns];
  const F128* bound[kMaxRounds];
  const F128* coefficient;
  F128* out;
  F128* partials;
  unsigned* counter;
  const uint32_t* indices;
  uint64_t pairs;
  uint64_t final_index;
  uint64_t kappa[2];
  uint64_t next[2];
  uint64_t entry[2];
  uint32_t round;
  uint32_t raw;
  uint32_t blocks;
  uint32_t reserved;
};
static_assert(sizeof(BytecodeRoundArgs) == 520, "BytecodeRoundArgs layout");

// `TerminalArgs` in `src/device/schedule/bytecode.rs`.
struct BytecodeTerminalArgs {
  const F128* source[2 * kPairs];
  const F128* bound[kMaxRounds];
  const uint64_t* rows;
  F128* partials;
  unsigned* counter;
  // The coalesced output absorb's destination: the address claim, then the
  // 256 static columns, which the last block writes directly.
  F128* outputs;
  const uint32_t* indices;
  uint64_t row_count;
  uint64_t next[2];
  uint64_t entry[2];
  uint32_t rounds;
  uint32_t raw;
  uint32_t blocks;
  uint32_t reserved;
};
static_assert(sizeof(BytecodeTerminalArgs) == 416, "BytecodeTerminalArgs layout");

__device__ __forceinline__ F128 bytecode_bind(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return f128_add(low, mul(r, f128_add(high, low)));
}

// `bit ? r : 1 + r`, the factor of one bound variable in an equality weight.
__device__ __forceinline__ F128 bytecode_factor(F128 r, uint64_t bit) {
  return bit ? r : F128{r.lo ^ 1, r.hi};
}

// Entry `k` of R_pc as the rounds read it from the unscaled AoS scatter (`weights[k][3]`).
__device__ __forceinline__ F128 bytecode_pc(const F128Mul& mul, const F128* raw, uint64_t k,
                                            F128 next, F128 entry, uint32_t entry_row) {
  const F128 scaled = mul(next, raw[kPairs * k]);
  return k == entry_row ? f128_add(scaled, entry) : scaled;
}

__device__ __forceinline__ F128 ldg_f128(const F128* p) {
  const ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(p));
  return {v.x, v.y};
}

__device__ __forceinline__ uint64_t bytecode_xor64(unsigned peers, uint64_t v) {
  return uint64_t(__reduce_xor_sync(peers, unsigned(v))) |
         (uint64_t(__reduce_xor_sync(peers, unsigned(v >> 32))) << 32);
}

__device__ __forceinline__ void smem_load_row(const uint64_t* words, unsigned slot,
                                              unsigned stride, F128 (&out)[kPairs]) {
#pragma unroll
  for (unsigned p = 0; p < kPairs; ++p) {
    out[p] = {words[2 * p * stride + slot], words[(2 * p + 1) * stride + slot]};
  }
}

__device__ __forceinline__ void smem_xor_row(uint64_t* words, unsigned slot, unsigned stride,
                                             const F128 (&v)[kPairs]) {
#pragma unroll
  for (unsigned p = 0; p < kPairs; ++p) {
    if (v[p].lo != 0)
      atomicXor(reinterpret_cast<unsigned long long*>(&words[2 * p * stride + slot]),
                static_cast<unsigned long long>(v[p].lo));
    if (v[p].hi != 0)
      atomicXor(reinterpret_cast<unsigned long long*>(&words[(2 * p + 1) * stride + slot]),
                static_cast<unsigned long long>(v[p].hi));
  }
}

// Deposits one row's four weights into contiguous AoS `weights[row][0..4]` (64 B = 2 sectors).
__device__ __forceinline__ void deposit_row(F128* weights, uint32_t row, const F128 (&v)[kPairs]) {
  F128* base = weights + uint64_t(row) * kPairs;
#pragma unroll
  for (unsigned p = 0; p < kPairs; ++p) {
    if (v[p].lo != 0)
      atomicXor(reinterpret_cast<unsigned long long*>(&base[p].lo),
                static_cast<unsigned long long>(v[p].lo));
    if (v[p].hi != 0)
      atomicXor(reinterpret_cast<unsigned long long*>(&base[p].hi),
                static_cast<unsigned long long>(v[p].hi));
  }
}

// Small bytecode tables (`rows <= 512`): each CTA owns a 1-to-1 bank-conflict-free
// SMEM tile buffer and persistent CTA accumulator. Within each `lo_len`-cycle tile,
// `t >> lo_bits` is constant so all inner-loop work is unscaled XORs (zero F128
// multiplies); scaling happens once per occupied row per tile, and global `atomicXor`
// runs once per CTA at kernel exit.
template <unsigned kThreads>
__global__ void __launch_bounds__(kThreads)
    bytecode_scatter_small(BytecodeScatterArgs a, F128Mul mul) {
  extern __shared__ uint64_t smem[];
  if (blockIdx.x == 0 && threadIdx.x == 0) *a.counter = 0;
  constexpr F128 zero = {0, 0};
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const unsigned rows = unsigned(a.rows);
  uint64_t* s_tile = smem;
  uint64_t* s_acc = smem + 8 * rows;

  for (unsigned idx = tid; idx < 16 * rows; idx += kThreads) smem[idx] = 0;
  __syncthreads();

  const uint64_t lo_len = uint64_t(1) << a.lo_bits, mask = lo_len - 1;
  const uint64_t hi_len = a.cycles >> a.lo_bits;
  const uint64_t num_tiles = (a.cycles + lo_len - 1) >> a.lo_bits;
  const F128* lo3 = a.eq;
  const F128* lo4 = lo3 + lo_len;
  const F128* lo5 = lo4 + lo_len;
  const F128* hi3 = lo5 + lo_len;
  const F128* hi4 = hi3 + hi_len;
  const F128* hi5 = hi4 + hi_len;

  for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const uint64_t tile_start = tile << a.lo_bits;
    const uint64_t tile_end =
        tile_start + lo_len < a.cycles ? tile_start + lo_len : a.cycles;
    const F128 h3 = ldg_f128(&hi3[tile]);
    const F128 h4 = ldg_f128(&hi4[tile]);
    const F128 h5 = ldg_f128(&hi5[tile]);

    if (tid == 0 && tile_start > 0) {
      const uint32_t r0 = __ldg(&a.indices[tile_start]);
      if (r0 < rows) {
        const uint64_t pt = tile_start - 1;
        const F128 prev_tail = mul(ldg_f128(&lo3[pt & mask]), ldg_f128(&hi3[pt >> a.lo_bits]));
        s_acc[6 * rows + r0] ^= prev_tail.lo;
        s_acc[7 * rows + r0] ^= prev_tail.hi;
      }
    }

    for (uint64_t step_base = tile_start; step_base < tile_end; step_base += kThreads) {
      const uint64_t t = step_base + tid;
      const bool active = t < tile_end;
      const uint32_t raw_row = active ? __ldg(&a.indices[t]) : kNoRow;
      const uint32_t row = raw_row < rows ? raw_row : kNoRow;
      const uint64_t low = t & mask;
      const F128 l3 = active ? ldg_f128(&lo3[low]) : zero;
      const F128 l4 = active ? ldg_f128(&lo4[low]) : zero;
      const F128 l5 = active ? ldg_f128(&lo5[low]) : zero;
      const F128 p3 = (active && t > tile_start) ? ldg_f128(&lo3[low - 1]) : zero;

      const unsigned peers = __match_any_sync(0xffffffffu, row);
      if (row != kNoRow) {
        F128 sums[kPairs] = {l3, l4, l5, p3};
        if ((peers & (peers - 1)) != 0) {
#pragma unroll
          for (unsigned p = 0; p < kPairs; ++p)
            sums[p] = {bytecode_xor64(peers, sums[p].lo), bytecode_xor64(peers, sums[p].hi)};
        }
        if (lane == unsigned(__ffs(peers) - 1)) smem_xor_row(s_tile, row, rows, sums);
      }
    }
    __syncthreads();

    for (unsigned r = tid; r < rows; r += kThreads) {
      F128 tv[kPairs];
      smem_load_row(s_tile, r, rows, tv);
      if ((tv[0].lo | tv[0].hi | tv[1].lo | tv[1].hi | tv[2].lo | tv[2].hi | tv[3].lo |
           tv[3].hi) != 0) {
        const F128 scaled[kPairs] = {mul(tv[0], h3), mul(tv[1], h4), mul(tv[2], h5),
                                     mul(tv[3], h3)};
#pragma unroll
        for (unsigned p = 0; p < kPairs; ++p) {
          s_acc[2 * p * rows + r] ^= scaled[p].lo;
          s_acc[(2 * p + 1) * rows + r] ^= scaled[p].hi;
          s_tile[2 * p * rows + r] = 0;
          s_tile[(2 * p + 1) * rows + r] = 0;
        }
      }
    }
    __syncthreads();
  }

  for (unsigned r = tid; r < rows; r += kThreads) {
    F128 acc[kPairs];
    smem_load_row(s_acc, r, rows, acc);
    if ((acc[0].lo | acc[0].hi | acc[1].lo | acc[1].hi | acc[2].lo | acc[2].hi | acc[3].lo |
         acc[3].hi) != 0) {
      deposit_row(a.weights, r, acc);
    }
  }
}

// Large bytecode tables (`rows > 512`): CTA-shared 512-slot hit-or-bypass SMEM
// table per `lo_len`-cycle tile. Slots claim once monotonically (`kNoRow -> row`)
// with zero evictions or thrashing; hits accumulate unscaled in SMEM and flush
// once at tile end, while colliding rows bypass directly to AoS global weights.
__global__ void __launch_bounds__(kHashThreads)
    bytecode_scatter_hash(BytecodeScatterArgs a, F128Mul mul) {
  __shared__ uint32_t s_key[kHashSlots];
  __shared__ uint64_t s_words[2 * kPairs * kHashSlots];
  if (blockIdx.x == 0 && threadIdx.x == 0) *a.counter = 0;
  constexpr F128 zero = {0, 0};
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;

  s_key[tid] = kNoRow;
#pragma unroll
  for (unsigned w = 0; w < 2 * kPairs; ++w) s_words[w * kHashSlots + tid] = 0;
  __syncthreads();

  const uint64_t lo_len = uint64_t(1) << a.lo_bits, mask = lo_len - 1;
  const uint64_t hi_len = a.cycles >> a.lo_bits;
  const uint64_t num_tiles = (a.cycles + lo_len - 1) >> a.lo_bits;
  const F128* lo3 = a.eq;
  const F128* lo4 = lo3 + lo_len;
  const F128* lo5 = lo4 + lo_len;
  const F128* hi3 = lo5 + lo_len;
  const F128* hi4 = hi3 + hi_len;
  const F128* hi5 = hi4 + hi_len;

  for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const uint64_t tile_start = tile << a.lo_bits;
    const uint64_t tile_end =
        tile_start + lo_len < a.cycles ? tile_start + lo_len : a.cycles;
    const F128 h3 = ldg_f128(&hi3[tile]);
    const F128 h4 = ldg_f128(&hi4[tile]);
    const F128 h5 = ldg_f128(&hi5[tile]);

    if (tid == 0 && tile_start > 0) {
      const uint32_t r0 = __ldg(&a.indices[tile_start]);
      if (r0 < a.rows) {
        const uint64_t pt = tile_start - 1;
        const F128 prev_tail = mul(ldg_f128(&lo3[pt & mask]), ldg_f128(&hi3[pt >> a.lo_bits]));
        F128* at = a.weights + uint64_t(r0) * kPairs + 3;
        if (prev_tail.lo != 0)
          atomicXor(reinterpret_cast<unsigned long long*>(&at->lo),
                    static_cast<unsigned long long>(prev_tail.lo));
        if (prev_tail.hi != 0)
          atomicXor(reinterpret_cast<unsigned long long*>(&at->hi),
                    static_cast<unsigned long long>(prev_tail.hi));
      }
    }

    for (uint64_t step_base = tile_start; step_base < tile_end; step_base += kHashThreads) {
      const uint64_t t = step_base + tid;
      const bool active = t < tile_end;
      const uint32_t raw_row = active ? __ldg(&a.indices[t]) : kNoRow;
      const uint32_t row = raw_row < a.rows ? raw_row : kNoRow;
      const uint64_t low = t & mask;
      const F128 l3 = active ? ldg_f128(&lo3[low]) : zero;
      const F128 l4 = active ? ldg_f128(&lo4[low]) : zero;
      const F128 l5 = active ? ldg_f128(&lo5[low]) : zero;
      const F128 p3 = (active && t > tile_start) ? ldg_f128(&lo3[low - 1]) : zero;

      const unsigned peers = __match_any_sync(0xffffffffu, row);
      if (row != kNoRow) {
        F128 sums[kPairs] = {l3, l4, l5, p3};
        if ((peers & (peers - 1)) != 0) {
#pragma unroll
          for (unsigned p = 0; p < kPairs; ++p)
            sums[p] = {bytecode_xor64(peers, sums[p].lo), bytecode_xor64(peers, sums[p].hi)};
        }
        if (lane == unsigned(__ffs(peers) - 1)) {
          const unsigned slot = row & (kHashSlots - 1);
          cuda::atomic_ref<uint32_t, cuda::thread_scope_block> key_ref(s_key[slot]);
          uint32_t cur = key_ref.load(cuda::memory_order_relaxed);
          if (cur == kNoRow) {
            cur = atomicCAS(&s_key[slot], kNoRow, row);
            if (cur == kNoRow) cur = row;
          }
          if (cur == row) {
            smem_xor_row(s_words, slot, kHashSlots, sums);
          } else {
            const F128 scaled[kPairs] = {mul(sums[0], h3), mul(sums[1], h4), mul(sums[2], h5),
                                         mul(sums[3], h3)};
            deposit_row(a.weights, row, scaled);
          }
        }
      }
    }
    __syncthreads();

    const uint32_t key = s_key[tid];
    if (key != kNoRow) {
      F128 v[kPairs];
      smem_load_row(s_words, tid, kHashSlots, v);
      const F128 scaled[kPairs] = {mul(v[0], h3), mul(v[1], h4), mul(v[2], h5), mul(v[3], h3)};
      deposit_row(a.weights, key, scaled);
      s_key[tid] = kNoRow;
#pragma unroll
      for (unsigned w = 0; w < 2 * kPairs; ++w) s_words[w * kHashSlots + tid] = 0;
    }
    __syncthreads();
  }
}

// One round over `pairs` adjacent pairs. A round after the first binds the
// previous variable with draw `round` while it reads, and stores the bound
// columns. When `Raw` is set, the four weight columns come from AoS
// `weights[rows][4]` (stride `kPairs`). Streaming one pair at a time keeps
// register pressure low and avoids reading `Valid` outside the selector in round 0.
template <bool Bind, bool Raw>
__global__ void bytecode_round(BytecodeRoundArgs a, F128Mul mul) {
  constexpr F128 zero = {0, 0};
  const F128 next = {a.next[0], a.next[1]}, entry = {a.entry[0], a.entry[1]};
  const uint32_t entry_row = Raw ? __ldg(&a.indices[0]) : kNoRow;
  const F128 r = Bind ? *a.bound[a.round - 1] : zero;
  const uint64_t selector = a.final_index >> a.round;
  F128Accumulator at_zero, at_one, leading;
  F128 extra[3] = {zero, zero, zero};
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
#pragma unroll
    for (unsigned p = 0; p < kPairs; ++p) {
      const F128* hcol = a.source[p];
      const F128* wcol = a.source[kPairs + p];
      auto load_w = [&](uint64_t k) {
        if constexpr (Raw) {
          return p == kPairs - 1 ? bytecode_pc(mul, wcol, k, next, entry, entry_row)
                                 : wcol[kPairs * k];
        } else {
          return wcol[k];
        }
      };
      F128 h0, h1, w0, w1;
      if constexpr (Bind) {
        h0 = bytecode_bind(mul, hcol[4 * i], hcol[4 * i + 1], r);
        h1 = bytecode_bind(mul, hcol[4 * i + 2], hcol[4 * i + 3], r);
        w0 = bytecode_bind(mul, load_w(4 * i), load_w(4 * i + 1), r);
        w1 = bytecode_bind(mul, load_w(4 * i + 2), load_w(4 * i + 3), r);
        a.target[p][2 * i] = h0;
        a.target[p][2 * i + 1] = h1;
        a.target[kPairs + p][2 * i] = w0;
        a.target[kPairs + p][2 * i + 1] = w1;
      } else {
        h0 = hcol[2 * i];
        h1 = hcol[2 * i + 1];
        w0 = load_w(2 * i);
        w1 = load_w(2 * i + 1);
      }
      at_zero.add(h0, w0, mul.zero);
      at_one.add(h1, w1, mul.zero);
      leading.add(f128_add(h0, h1), f128_add(w0, w1), mul.zero);
    }
    const bool at_selector = i == (selector >> 1);
    if constexpr (Bind) {
      const F128* vcol = a.source[kValid];
      const F128 v0 = bytecode_bind(mul, vcol[4 * i], vcol[4 * i + 1], r);
      const F128 v1 = bytecode_bind(mul, vcol[4 * i + 2], vcol[4 * i + 3], r);
      a.target[kValid][2 * i] = v0;
      a.target[kValid][2 * i + 1] = v1;
      if (at_selector) {
        F128 factor = {a.kappa[0], a.kappa[1]};
        for (uint32_t j = 0; j < a.round; ++j)
          factor = mul(factor, bytecode_factor(*a.bound[j], (a.final_index >> j) & 1));
        if (selector & 1)
          extra[1] = f128_add(extra[1], mul(factor, v1));
        else
          extra[0] = f128_add(extra[0], mul(factor, v0));
        extra[2] = f128_add(extra[2], mul(factor, f128_add(v0, v1)));
      }
    } else if (at_selector) {
      const F128* vcol = a.source[kValid];
      const F128 v0 = vcol[2 * i];
      const F128 v1 = vcol[2 * i + 1];
      const F128 factor = {a.kappa[0], a.kappa[1]};
      if (selector & 1)
        extra[1] = f128_add(extra[1], mul(factor, v1));
      else
        extra[0] = f128_add(extra[0], mul(factor, v0));
      extra[2] = f128_add(extra[2], mul(factor, f128_add(v0, v1)));
    }
  }
  F128 sums[3] = {f128_add(at_zero.reduce(), extra[0]), f128_add(at_one.reduce(), extra[1]),
                  f128_add(leading.reduce(), extra[2])};
  if (grid_xor<3>(sums, Scratch{a.partials, a.counter})) {
    const F128 c = *a.coefficient;
    a.out[0] = mul(c, sums[0]);
    a.out[1] = mul(c, sums[2]);
    a.out[2] = mul(c, f128_add(f128_add(sums[0], sums[1]), sums[2]));
  }
}

// Folds the static columns at the bound point and binds the last variable of
// the four products. Coalesced 128-bit tile loads feed 8 conflict-free lane
// banks; the last block sums the block partials and writes every output.
__global__ void bytecode_terminal(BytecodeTerminalArgs a, F128Mul mul) {
  __shared__ F128 weight[kBlockThreads];
  __shared__ F128 tile_weight;
  __shared__ uint32_t words[8][kBlockThreads + 1];
  __shared__ bool last;
  constexpr F128 zero = {0, 0};
  const unsigned y = threadIdx.x;
  const unsigned word = y >> 5;
  const unsigned lane = y & 31;
  const bool vec_aligned = (reinterpret_cast<uintptr_t>(a.rows) & 15) == 0;
  const unsigned low_bits = min(a.rounds, kTileBits);
  F128 low = bytecode_factor(*a.bound[0], y & 1);
  for (unsigned j = 1; j < low_bits; ++j)
    low = mul(low, bytecode_factor(*a.bound[j], (y >> j) & 1));
  weight[y] = low;
  F128 column = zero;
  for (uint64_t tile = uint64_t(blockIdx.x) * kBlockThreads; tile < a.row_count;
       tile += uint64_t(gridDim.x) * kBlockThreads) {
    const uint64_t remain = a.row_count - tile;
    const unsigned tile_rows = remain < kBlockThreads ? unsigned(remain) : kBlockThreads;
    if (y == 0 && a.rounds > kTileBits) {
      F128 high = bytecode_factor(*a.bound[kTileBits], (tile >> kTileBits) & 1);
      for (unsigned j = kTileBits + 1; j < a.rounds; ++j)
        high = mul(high, bytecode_factor(*a.bound[j], (tile >> j) & 1));
      tile_weight = high;
    }
    if (vec_aligned) {
      const auto* vecs = reinterpret_cast<const uint4*>(a.rows + kRowWords * tile);
      const unsigned total_vecs = 2 * tile_rows;
#pragma unroll
      for (unsigned c = 0; c < 2; ++c) {
        const unsigned idx = c * kBlockThreads + y;
        if (idx < total_vecs) {
          const uint4 v = vecs[idx];
          const unsigned r = idx >> 1;
          const unsigned half = (idx & 1) << 2;
          words[half][r] = v.x;
          words[half + 1][r] = v.y;
          words[half + 2][r] = v.z;
          words[half + 3][r] = v.w;
        }
      }
    } else {
      const auto* tile_words = a.rows + kRowWords * tile;
      const unsigned total_words = kRowWords * tile_rows;
#pragma unroll
      for (unsigned c = 0; c < kRowWords; ++c) {
        const unsigned idx = c * kBlockThreads + y;
        if (idx < total_words) {
          const uint64_t v = tile_words[idx];
          const unsigned r = idx >> 2;
          const unsigned w2 = (idx & 3) << 1;
          words[w2][r] = uint32_t(v);
          words[w2 + 1][r] = uint32_t(v >> 32);
        }
      }
    }
    __syncthreads();
    F128 tile_column = zero;
    for (unsigned j = 0; j < tile_rows; ++j) {
      const uint32_t bits = words[word][j];
      if (bits) {
        const uint64_t mask = -uint64_t((bits >> lane) & 1u);
        tile_column.lo ^= weight[j].lo & mask;
        tile_column.hi ^= weight[j].hi & mask;
      }
    }
    column = f128_add(column, a.rounds > kTileBits ? mul(tile_column, tile_weight) : tile_column);
    __syncthreads();
  }
  a.partials[uint64_t(blockIdx.x) * kSheetColumns + y] = column;
  __threadfence();
  __syncthreads();
  if (y == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*a.counter);
    last = counter.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  F128 total = zero;
  for (unsigned b = 0; b < gridDim.x; ++b) {
    const ulonglong2 partial =
        __ldcg(reinterpret_cast<const ulonglong2*>(&a.partials[uint64_t(b) * kSheetColumns + y]));
    total = f128_add(total, F128{partial.x, partial.y});
  }
  a.outputs[1 + y] = total;
  if (y != 0) return;
  const F128 r = *a.bound[a.rounds - 1];
  const F128 next = {a.next[0], a.next[1]}, entry = {a.entry[0], a.entry[1]};
  const uint32_t entry_row = a.raw ? a.indices[0] : kNoRow;
  const uint64_t stride = a.raw ? kPairs : 1;
  F128Accumulator claim;
#pragma unroll
  for (unsigned p = 0; p < kPairs; ++p) {
    const F128* h = a.source[p];
    const F128* weights = a.source[kPairs + p];
    const bool pc = kPairs + p == kPcWeight && a.raw;
    const F128 w0 = pc ? bytecode_pc(mul, weights, 0, next, entry, entry_row) : weights[0];
    const F128 w1 = pc ? bytecode_pc(mul, weights, 1, next, entry, entry_row) : weights[stride];
    claim.add(bytecode_bind(mul, h[0], h[1], r), bytecode_bind(mul, w0, w1, r), mul.zero);
  }
  a.outputs[0] = claim.reduce();
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*a.counter);
  counter.store(0, cuda::memory_order_relaxed);
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_bytecode_scatter(const BytecodeScatterArgs* args, void* stream) {
  if (args == nullptr || args->chunk_bits > args->lo_bits || args->cycles == 0)
    return int(cudaErrorInvalidValue);
  const BytecodeScatterArgs a = *args;
  const cudaStream_t s = cudaStream_t(stream);
  const uint64_t lo_len = uint64_t(1) << a.lo_bits;
  const uint64_t num_tiles = (a.cycles + lo_len - 1) >> a.lo_bits;
  if (a.rows > 0 && a.rows <= kSmallRows) {
    const size_t smem = size_t(a.rows) * 16 * sizeof(uint64_t);
    if (a.rows <= 256) {
      const unsigned blocks = unsigned(num_tiles < kMaxSmallBlocks ? num_tiles : kMaxSmallBlocks);
      bytecode_scatter_small<kSmallThreads><<<blocks, kSmallThreads, smem, s>>>(a, multiplier());
      return cudaGetLastError();
    }
    if (cudaFuncSetAttribute(bytecode_scatter_small<kHashThreads>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) ==
        cudaSuccess) {
      const unsigned blocks = unsigned(num_tiles < kMaxMidBlocks ? num_tiles : kMaxMidBlocks);
      bytecode_scatter_small<kHashThreads><<<blocks, kHashThreads, smem, s>>>(a, multiplier());
      return cudaGetLastError();
    }
    (void)cudaGetLastError();
  }
  const unsigned blocks = unsigned(num_tiles < kMaxHashBlocks ? num_tiles : kMaxHashBlocks);
  bytecode_scatter_hash<<<blocks, kHashThreads, 0, s>>>(a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_bytecode_round(const BytecodeRoundArgs* args, void* stream) {
  if (args == nullptr || args->blocks == 0 || args->blocks > kRoundBlocks ||
      args->round >= kMaxRounds)
    return int(cudaErrorInvalidValue);
  const BytecodeRoundArgs a = *args;
  const cudaStream_t s = cudaStream_t(stream);
  if (a.round > 0) {
    if (a.raw)
      bytecode_round<true, true><<<a.blocks, kBlockThreads, 0, s>>>(a, multiplier());
    else
      bytecode_round<true, false><<<a.blocks, kBlockThreads, 0, s>>>(a, multiplier());
  } else {
    if (a.raw)
      bytecode_round<false, true><<<a.blocks, kBlockThreads, 0, s>>>(a, multiplier());
    else
      bytecode_round<false, false><<<a.blocks, kBlockThreads, 0, s>>>(a, multiplier());
  }
  return cudaGetLastError();
}

extern "C" int bjg_bytecode_terminal(const BytecodeTerminalArgs* args, void* stream) {
  if (args == nullptr || args->blocks == 0 || args->blocks > kColumnBlocks || args->rounds == 0 ||
      args->rounds > kMaxRounds)
    return int(cudaErrorInvalidValue);
  bytecode_terminal<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}
