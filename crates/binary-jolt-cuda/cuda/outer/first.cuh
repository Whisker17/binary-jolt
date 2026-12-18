#pragma once

#include "lookup.cuh"
#include "resident_words.cuh"

// Folded one-lane row rounds of `spartan.outer` (`src/device/schedule/outer/rows.rs`).
// Row round `j` reads its bound challenges `r_0..r_{j-1}` and `tau` from device
// memory. Lane `X` of a cycle at row `x + 2^j (2y + b)`, bound in its low `j` bits,
// is `X_b(y) = sum_x eq(r, x) X[x + 2^j (2y + b)]`. Cycle `c` adds, at
// `w(c) eq(tau[j + 1..6], y)`, `A0 B0 + C0`, `(A0 + A1)(B0 + B1)` and `A1 B1 + C1`.
// A regular cycle's rows are the bits of its words plus `θ⁴` on row 0 of B and C by
// its flags. An irregular cycle reads zero here and adds its patch's field rows in
// `binary_jolt_outer_row_patches`, which runs after it. No row round writes a bank:
// the first two cycle rounds decode the lanes again at the full row point
// (`binary_jolt_outer_decode`), so no full-length endpoint bank is ever live.
constexpr uint32_t ROW_VARIABLES = 6;
constexpr uint32_t LANE_ROWS = 1u << ROW_VARIABLES;
// Entries of a row patch: the cycle index in the low limb, then 64 rows each of A, B, C.
constexpr uint64_t ROW_PATCH = 1 + 3 * LANE_ROWS;
constexpr uint64_t THETA_4 = 1u << 4;

struct OuterRowArgs {
  const uint64_t* words;
  const uint8_t* flags;
  const F128* patches;
  const F128* tau;
  const F128* bound[ROW_VARIABLES - 1];
  PackedEq eq;
  F128* partials;
  uint64_t cycles;
  uint64_t patch_count;
  uint32_t round;
  uint32_t blocks;
  uint32_t patch_blocks;
  uint32_t resident_words;
};
static_assert(sizeof(OuterRowArgs) == 160, "OuterRowArgs layout");

__device__ __forceinline__ void row_words(const uint64_t* words, uint64_t cycle, bool resident,
                                          uint64_t (&out)[3]) {
  if (resident) {
    const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(words) + cycle);
    out[0] = uint64_t(ab.x);
    out[1] = uint64_t(ab.y);
    out[2] = uint64_t(ab.x) & uint64_t(ab.y);
  } else {
    const uint64_t* src = words + 3 * cycle;
#pragma unroll
    for (int lane = 0; lane < 3; ++lane) out[lane] = ldg_u64(src + lane);
  }
}

// `low[x] = eq(r, x)` over the bound rows, `high[y] = eq(tau[j + 1..6], y)` over the
// rows above the round's, and `theta = θ⁴ low[0]`. Every thread must call it.
struct RowWeights {
  AlignedF128 low[LANE_ROWS / 2];
  AlignedF128 high[LANE_ROWS / 2];
  F128 theta;
};

__device__ __forceinline__ void row_weights(const OuterRowArgs& args, RowWeights& weights) {
  if (threadIdx.x == 0) {
    weights.low[0] = {1, 0};
    for (uint32_t k = 0; k < args.round; ++k) {
      const F128 r = *args.bound[k];
      for (uint32_t x = 0; x < (1u << k); ++x) {
        const F128 w = {weights.low[x].lo, weights.low[x].hi};
        const F128 hi = f128_mul(w, r);
        const F128 lo = f128_add(w, hi);
        weights.low[x + (1u << k)] = {hi.lo, hi.hi};
        weights.low[x] = {lo.lo, lo.hi};
      }
    }
    weights.high[0] = {1, 0};
    for (uint32_t k = 0; k + args.round + 1 < ROW_VARIABLES; ++k) {
      const F128 t = args.tau[args.round + 1 + k];
      for (uint32_t y = 0; y < (1u << k); ++y) {
        const F128 w = {weights.high[y].lo, weights.high[y].hi};
        const F128 hi = f128_mul(w, t);
        const F128 lo = f128_add(w, hi);
        weights.high[y + (1u << k)] = {hi.lo, hi.hi};
        weights.high[y] = {lo.lo, lo.hi};
      }
    }
    weights.theta = f128_mul(F128{weights.low[0].lo, weights.low[0].hi}, F128{THETA_4, 0});
  }
  __syncthreads();
}

// Adds `weight` times the three row moments of the endpoints `zero`, `one` to `sums`.
__device__ __forceinline__ void row_moments(F128 weight, const F128 (&zero)[3],
                                            const F128 (&one)[3], F128 (&sums)[3]) {
  sums[0] = f128_add(sums[0], f128_mul(weight, f128_add(f128_mul(zero[0], zero[1]), zero[2])));
  sums[1] = f128_add(sums[1], f128_mul(weight, f128_mul(f128_add(zero[0], one[0]),
                                                        f128_add(zero[1], one[1]))));
  sums[2] = f128_add(sums[2], f128_mul(weight, f128_add(f128_mul(one[0], one[1]), one[2])));
}

// Row round `ROUND`'s lookup tables (`lookup.cuh`) in 16-byte aligned `tables`
// for single `LDS.128` lookups. `high_theta` must be set before the call.
template <uint32_t ROUND>
__device__ __forceinline__ void row_tables(const RowWeights& weights, const F128& high_theta,
                                           AlignedF128* scaled, AlignedF128* tables,
                                           bool resident) {
  if constexpr (ROUND == 0) {
    for (uint32_t e = threadIdx.x; e < ROW_LOOKUP_FIELDS; e += blockDim.x) {
      const F128 v = high_byte_entry(weights.high, e);
      tables[e] = {v.lo, v.hi};
    }
  } else if constexpr (ROUND <= 3) {
    using P = RowPairs<ROUND>;
    for (uint32_t k = threadIdx.x; k < P::SCRATCH; k += blockDim.x) {
      const F128 v = pair_scratch_entry<ROUND>(weights.low, weights.high, k);
      scaled[k] = {v.lo, v.hi};
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < P::FIELDS; e += blockDim.x) {
      const F128 v = pair_entry<ROUND>(weights.low, scaled, high_theta, e, resident);
      tables[e] = {v.lo, v.hi};
    }
  } else if constexpr (ROUND == 4) {
    using C = RowChunks<4>;
    for (uint32_t row = threadIdx.x; row < LANE_ROWS / 2; row += blockDim.x) {
      const F128 v =
          f128_mul(load_table(weights.low, row % C::WIDTH), load_table(weights.high, row / C::WIDTH));
      scaled[row] = {v.lo, v.hi};
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < C::FIELDS; e += blockDim.x) {
      const F128 v = chunk_entry<4>(weights.low, scaled, e);
      tables[e] = {v.lo, v.hi};
    }
  } else {
    using C = RowChunks<5>;
    for (uint32_t e = threadIdx.x; e < C::FIELDS; e += blockDim.x) {
      const F128 v = chunk_entry<5>(weights.low, scaled, e);
      tables[e] = {v.lo, v.hi};
    }
  }
  __syncthreads();
}

// Checked resident round 0 only accumulates the leading moment, saving two
// accumulators (24 registers) and two thirds of the reductions.
__global__ void binary_jolt_outer_rows0_resident(OuterRowArgs args) {
  __shared__ RowWeights weights;
  __shared__ AlignedF128 tables[ROW_LOOKUP_FIELDS];
  __shared__ F128 high_theta;
  row_weights(args, weights);
  if (threadIdx.x == 0) high_theta = f128_mul(load_table(weights.high, 0), weights.theta);
  for (uint32_t e = threadIdx.x; e < ROW_LOOKUP_FIELDS; e += blockDim.x) {
    const F128 v = high_byte_entry(weights.high, e);
    tables[e] = {v.lo, v.hi};
  }
  __syncthreads();
  constexpr uint8_t skip = LANE_IRREGULAR | LANE_ZERO | LANE_CONSTANT_A | LANE_CONSTANT_B;
  F128 leading[1] = {{0, 0}};
  split_weighted_leading(
      args.eq, args.cycles, leading[0], [&](uint64_t c, F128 weight, F128Accumulator& sum) {
        const uint8_t flag = __ldg(args.flags + c);
        if (flag & skip) return;
        const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
        sum.add(weight,
                checked_row_leading(tables, high_theta, uint64_t(ab.x), uint64_t(ab.y),
                                    flag & LANE_RIGHT_KEY_BIT));
      });
  F128* out = args.partials + 3 * uint64_t(blockIdx.x);
  block_reduce<1>(leading, out + 1);
  if (threadIdx.x == 0) {
    out[0] = {0, 0};
    out[2] = {0, 0};
  }
}

// Row round `ROUND` over the regular cycles. Each cycle reads its words once
// and sums its moments from the 16-byte aligned shared lookup tables.
template <uint32_t ROUND>
__global__ void binary_jolt_outer_rows(OuterRowArgs args) {
  __shared__ RowWeights weights;
  __shared__ AlignedF128 scaled[row_scratch_fields(ROUND)];
  __shared__ AlignedF128 tables[row_table_fields(ROUND)];
  __shared__ F128 high_theta;
  row_weights(args, weights);
  if (threadIdx.x == 0) high_theta = f128_mul(load_table(weights.high, 0), weights.theta);
  // `row_tables` syncs before any thread reads `high_theta`.
  const bool resident = args.resident_words;
  row_tables<ROUND>(weights, high_theta, scaled, tables, resident);
  F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
  // When one checked operand is constant, C is that constant times the
  // other operand before and after binding, so every row moment vanishes.
  const uint8_t skip =
      LANE_IRREGULAR | (resident ? LANE_ZERO | LANE_CONSTANT_A | LANE_CONSTANT_B : 0);
  split_weighted_moments(
      args.eq, args.cycles, ROUND != 0 || !resident, values,
      [&](uint64_t c, F128 weight, F128Accumulator (&sums)[3]) {
        const uint8_t flag = __ldg(args.flags + c);
        if (flag & skip) return;
        uint64_t words[3];
        row_words(args.words, c, resident, words);
        const uint64_t a = words[0], b = words[1], cw = words[2];
        const bool right_key = flag & LANE_RIGHT_KEY_BIT, less_than = flag & LANE_LESS_THAN;
        F128 cycle[3];
        if constexpr (ROUND == 0) {
          row_cycle_first(tables, high_theta, a, b, cw, right_key, less_than, cycle);
        } else if constexpr (ROUND <= 3) {
          row_cycle_pairs<ROUND>(tables, high_theta, a, b, cw, right_key, less_than, cycle,
                                 resident);
        } else if constexpr (ROUND == 4) {
          row_cycle<4, false>(tables, tables + RowChunks<4>::SCALED, weights.theta, high_theta, a,
                              b, cw, right_key, less_than, cycle);
        } else {
          row_cycle<5, true>(tables, tables, weights.theta, weights.theta, a, b, cw, right_key,
                             less_than, cycle);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) sums[k].add(weight, cycle[k]);
      });
  block_reduce<3>(values, args.partials + 3 * uint64_t(blockIdx.x));
}

// Patch `p` binds its field rows as above; a patch naming a cycle at or past
// `cycles` is skipped. Its block partials follow the cycle grid's.
__global__ void binary_jolt_outer_row_patches(OuterRowArgs args) {
  __shared__ RowWeights weights;
  row_weights(args, weights);
  const bool patches_aligned = is_aligned16(args.patches);
  const uint32_t width = 1u << args.round, above = LANE_ROWS / 2 / width;
  F128Accumulator sums[3];
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < args.patch_count;
       p += stride) {
    const F128* patch = args.patches + ROW_PATCH * p;
    const uint64_t c = ldg_u64(&patch[0].lo);
    if (c >= args.cycles) continue;
    F128 cycle[3] = {{0, 0}, {0, 0}, {0, 0}};
    for (uint32_t y = 0; y < above; ++y) {
      F128 zero[3] = {{0, 0}, {0, 0}, {0, 0}}, one[3] = {{0, 0}, {0, 0}, {0, 0}};
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) {
        const F128* rows = patch + 1 + LANE_ROWS * lane + 2 * y * width;
        for (uint32_t x = 0; x < width; ++x) {
          const F128 lw = load_table(weights.low, x);
          zero[lane] = f128_add(zero[lane], f128_mul(lw, load_f128_nc(rows + x, patches_aligned)));
          one[lane] =
              f128_add(one[lane], f128_mul(lw, load_f128_nc(rows + width + x, patches_aligned)));
        }
      }
      row_moments(load_table(weights.high, y), zero, one, cycle);
    }
    const F128 weight = cycle_weight(args.eq, c);
#pragma unroll
    for (int k = 0; k < 3; ++k) sums[k].add(weight, cycle[k]);
  }
  F128 values[3] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce()};
  block_reduce<3>(values, args.partials + 3 * (uint64_t(args.blocks) + blockIdx.x));
}

// The cycle grid, then the patch grid when there are patches; stream order puts
// every patch's bank write after the zero its cycle wrote.
extern "C" int bjg_outer_rows(const OuterRowArgs* args, cudaStream_t stream) {
  if (args->round >= ROW_VARIABLES || args->blocks == 0) return int(cudaErrorInvalidValue);
  switch (args->round) {
    case 0:
      if (args->resident_words)
        binary_jolt_outer_rows0_resident<<<args->blocks, THREADS, 0, stream>>>(*args);
      else
        binary_jolt_outer_rows<0><<<args->blocks, THREADS, 0, stream>>>(*args);
      break;
    case 1: binary_jolt_outer_rows<1><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    case 2: binary_jolt_outer_rows<2><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    case 3: binary_jolt_outer_rows<3><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    case 4: binary_jolt_outer_rows<4><<<args->blocks, THREADS, 0, stream>>>(*args); break;
    default: binary_jolt_outer_rows<5><<<args->blocks, THREADS, 0, stream>>>(*args); break;
  }
  if (args->patch_blocks == 0) return int(cudaGetLastError());
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  binary_jolt_outer_row_patches<<<args->patch_blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

// Cycle rounds 0 and 1 of the folded run decode each cycle's lanes at the full
// bound row point `r_0..r_5` straight from the words, flags and patches, as
// `lane_value` does at one lane. Round 0 weighs pair `i` = cycles `(2i, 2i + 1)`
// and writes nothing unless `out` is set (only when it is the last cycle round).
// Round 1 binds cycle pairs `(4i, 4i + 1)` and `(4i + 2, 4i + 3)` at `challenge`
// and writes them to entries `2i`, `2i + 1` of `out`, the first half-length bank.
// Both add `w(i)` times `A0 B0 + C0`, `(A0 + A1)(B0 + B1)` and `A1 B1 + C1`.
struct OuterDecodeArgs {
  const uint64_t* words;
  const uint8_t* flags;
  const F128* patches;
  const F128* bound[ROW_VARIABLES];
  const F128* challenge;
  PackedEq eq;
  F128* partials;
  F128* out[3];
  uint64_t cycles;
  uint64_t patch_count;
  uint64_t pairs;
  uint32_t cycle;
  uint32_t blocks;
  uint32_t resident_words;
  uint32_t reserved;
};
static_assert(sizeof(OuterDecodeArgs) == 200, "OuterDecodeArgs layout");

// `low[x] = eq(r, x)` over all six row variables, `theta = θ⁴ low[0]` and the
// 16-byte aligned byte tables of `low` (`lookup.cuh`). Every thread must call it.
struct DecodeWeights {
  AlignedF128 low[LANE_ROWS];
  F128 theta;
  AlignedF128 bytes[DECODE_LOOKUP_FIELDS];
};

__device__ __forceinline__ void decode_weights(const OuterDecodeArgs& args,
                                               DecodeWeights& weights) {
  if (threadIdx.x == 0) {
    weights.low[0] = {1, 0};
    for (uint32_t k = 0; k < ROW_VARIABLES; ++k) {
      const F128 r = *args.bound[k];
      for (uint32_t x = 0; x < (1u << k); ++x) {
        const F128 w = {weights.low[x].lo, weights.low[x].hi};
        const F128 hi = f128_mul(w, r);
        const F128 lo = f128_add(w, hi);
        weights.low[x + (1u << k)] = {hi.lo, hi.hi};
        weights.low[x] = {lo.lo, lo.hi};
      }
    }
    weights.theta = f128_mul(F128{weights.low[0].lo, weights.low[0].hi}, F128{THETA_4, 0});
  }
  __syncthreads();
  for (uint32_t e = threadIdx.x; e < DECODE_LOOKUP_FIELDS; e += blockDim.x) {
    const F128 v = byte_entry(weights.low, e);
    weights.bytes[e] = {v.lo, v.hi};
  }
  __syncthreads();
}

// Cycle `c`'s lanes at the full row point. An irregular cycle contracts the patch
// that names it (found by binary search over the increasing patch cycles; zero if
// none); a regular cycle sums `low` over its word bits, eight `LDS.128` byte
// lookups per word, and adds `theta` to B and C by its flags.
template <bool PATCHES>
__device__ __forceinline__ void decode_cycle(const OuterDecodeArgs& args,
                                             const DecodeWeights& weights, bool patches_aligned,
                                             uint64_t c, uint8_t flag, F128 (&out)[3]) {
  if (PATCHES && (flag & LANE_IRREGULAR)) {
    uint64_t lo = 0, hi = args.patch_count;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      if (ldg_u64(&args.patches[ROW_PATCH * mid].lo) < c) lo = mid + 1;
      else hi = mid;
    }
    const bool found =
        lo < args.patch_count && ldg_u64(&args.patches[ROW_PATCH * lo].lo) == c;
#pragma unroll
    for (int lane = 0; lane < 3; ++lane) {
      F128 value = {0, 0};
      if (found) {
        const F128* rows = args.patches + ROW_PATCH * lo + 1 + LANE_ROWS * lane;
        for (uint32_t x = 0; x < LANE_ROWS; ++x)
          value = f128_add(
              value, f128_mul(load_table(weights.low, x), load_f128_nc(rows + x, patches_aligned)));
      }
      out[lane] = value;
    }
    return;
  }
  if (args.resident_words) {
    if (flag & LANE_ZERO) {
      out[0] = out[1] = out[2] = F128{};
      return;
    }
    const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
    lift_resident(weights.bytes, weights.theta, uint64_t(ab.x), uint64_t(ab.y), flag, out);
    return;
  }
  const uint64_t* words = args.words + 3 * c;
#pragma unroll
  for (int lane = 0; lane < 3; ++lane) out[lane] = lift64(weights.bytes, ldg_u64(words + lane));
  if (flag & LANE_RIGHT_KEY_BIT) out[1] = f128_add(out[1], weights.theta);
  if (flag & LANE_LESS_THAN) out[2] = f128_add(out[2], weights.theta);
}

__device__ __forceinline__ F128 decode_bind(F128 low, F128 high, F128 r) {
  return f128_add(low, f128_mul(r, f128_add(low, high)));
}

template <bool PATCHES>
__device__ __forceinline__ void decode_bound_pair(const OuterDecodeArgs& args,
                                                  const DecodeWeights& weights,
                                                  bool patches_aligned, uint64_t c, uint16_t flags,
                                                  F128 r, F128 (&out)[3]) {
  F128 right[3];
  decode_cycle<PATCHES>(args, weights, patches_aligned, c, uint8_t(flags), out);
  decode_cycle<PATCHES>(args, weights, patches_aligned, c + 1, uint8_t(flags >> 8), right);
#pragma unroll
  for (int lane = 0; lane < 3; ++lane) out[lane] = decode_bind(out[lane], right[lane], r);
}

template <bool BIND, bool PATCHES>
__global__ void binary_jolt_outer_decode(OuterDecodeArgs args) {
  __shared__ DecodeWeights weights;
  decode_weights(args, weights);
  const F128 r =
      BIND ? load_f128_nc(args.challenge, is_aligned16(args.challenge)) : F128{0, 0};
  const bool patches_aligned = PATCHES && is_aligned16(args.patches);
  const bool has_out = args.out[0] != nullptr;
  const bool aligned_out = has_out && is_aligned16(args.out[0]) && is_aligned16(args.out[1]) &&
                           is_aligned16(args.out[2]);
  F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
  split_weighted_moments(
      args.eq, args.pairs, true, values,
      [&](uint64_t i, F128 weight, F128Accumulator (&sums)[3]) {
        const uint64_t first = (BIND ? 4 : 2) * i;
        const uint8_t* source = args.flags + first;
        const uint32_t flags = BIND ? __ldg(reinterpret_cast<const uint32_t*>(source))
                                    : __ldg(reinterpret_cast<const uint16_t*>(source));
        constexpr uint32_t zero_mask = (BIND ? 0x01010101u : 0x0101u) * LANE_ZERO;
        const bool all_zero = args.resident_words && (flags & zero_mask) == zero_mask;
        F128 zero[3], one[3];
        if (all_zero) {
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) zero[lane] = one[lane] = F128{};
        } else if constexpr (BIND) {
          decode_bound_pair<PATCHES>(args, weights, patches_aligned, first, uint16_t(flags), r,
                                     zero);
          decode_bound_pair<PATCHES>(args, weights, patches_aligned, first + 2,
                                     uint16_t(flags >> 16), r, one);
        } else {
          decode_cycle<PATCHES>(args, weights, patches_aligned, first, uint8_t(flags), zero);
          decode_cycle<PATCHES>(args, weights, patches_aligned, first + 1, uint8_t(flags >> 8),
                                one);
        }
        if (has_out) {
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) {
            store_f128(args.out[lane] + 2 * i, zero[lane], aligned_out);
            store_f128(args.out[lane] + 2 * i + 1, one[lane], aligned_out);
          }
        }
        if (all_zero) return;
        sums[0].add(weight, f128_add(f128_mul(zero[0], zero[1]), zero[2]));
        sums[1].add(weight, f128_mul(f128_add(zero[0], one[0]), f128_add(zero[1], one[1])));
        sums[2].add(weight, f128_add(f128_mul(one[0], one[1]), one[2]));
      });
  block_reduce<3>(values, args.partials + 3 * uint64_t(blockIdx.x));
}

// Refuses a cycle other than 0 or 1, an empty grid, a pair count past the cycles,
// a missing round-1 challenge and a partial output set.
extern "C" int bjg_outer_decode(const OuterDecodeArgs* args, cudaStream_t stream) {
  const bool outputs = args->out[0] != nullptr;
  const bool complete = outputs == (args->out[1] != nullptr) && outputs == (args->out[2] != nullptr);
  if (args->cycle > 1 || args->blocks == 0 || !complete ||
      (args->cycle == 1 && args->challenge == nullptr) ||
      args->pairs << (args->cycle + 1) > args->cycles)
    return int(cudaErrorInvalidValue);
  if (args->cycle == 0) {
    if (args->patch_count == 0)
      binary_jolt_outer_decode<false, false><<<args->blocks, THREADS, 0, stream>>>(*args);
    else
      binary_jolt_outer_decode<false, true><<<args->blocks, THREADS, 0, stream>>>(*args);
  } else {
    if (args->patch_count == 0)
      binary_jolt_outer_decode<true, false><<<args->blocks, THREADS, 0, stream>>>(*args);
    else
      binary_jolt_outer_decode<true, true><<<args->blocks, THREADS, 0, stream>>>(*args);
  }
  return int(cudaGetLastError());
}
