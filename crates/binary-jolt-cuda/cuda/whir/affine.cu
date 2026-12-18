#include <cuda/atomic>
#include "open.cuh"

// Affine fold rounds of a Johnson level (`docs/book/src/02-commitment.md`),
// as `binary-jolt-pcs/src/affine.rs` runs them on the host. The message index is
// `w * lanes + u` over `K = 2^log_rows` rows; a fold pairs the lanes `2u, 2u + 1`
// of one row. Overflow row `s` holds `lanes` elements at `s * lanes`. `params`
// reserves two draw slots, then holds the completion counter in place of
// `κ̄_0 = 1`, and then `κ̄_1, …, κ̄_c`. Scheduled folds read draws from the transcript.
struct WhirAffineArgs {
  const F128* message;
  const F128* weight;
  const F128* overflow;
  F128* folded_message;
  F128* folded_weight;
  F128* folded_overflow;
  F128* partials;
  F128* record;
  F128* params;
  const F128* draws;
  uint64_t lanes;
  uint64_t held;
  uint64_t overflow_len;
  uint32_t log_rows;
  uint32_t blocks;
};
static_assert(sizeof(WhirAffineArgs) == 14 * 8, "WhirAffineArgs layout");

constexpr unsigned KAPPA = 2;

// N(v)[r] = κ̄_z·(v[r − 1] + v[r − 1 + 2^z]) for z = tz(r) reads the previous row
// and the last row of r's aligned block of 2^z rows. A tile is `rows` aligned rows
// of a slice of `lanes` lanes, with at most AFFINE_TILE items of `width` lanes
// (a lane pair, or a quad when fused). Every row after a tile's first reads only
// rows of the tile. Its first row t ≥ 1 reads row t − 1 and the far row
// f = t − 1 + 2^tz(t), the tile's last row when tz(t) = log rows and past the tile
// otherwise. A tile with t ≥ 1 has K > rows, so `rows` is AFFINE_TILE·width/lanes
// ≥ 8: then t − 1 and f are odd, and N reads x − 1 and x for both. The tile
// keeps v of its rows in shared memory beside the halo, v of rows t − 1 and f
// (when past the tile), and the fused kernel's v' of their folds.
// `AffineTiling::new` in `src/whir/affine.rs` mirrors this geometry.
constexpr uint64_t AFFINE_TILE = THREADS;
constexpr uint64_t AFFINE_SLICE = 64;

struct AffineTiling {
  uint64_t lanes, rows, slices, tiles;
};

// The tiling of `2^log_rows` rows of `lanes ≥ width` lanes, both powers of two.
__host__ __device__ __forceinline__ AffineTiling affine_tiling(uint64_t lanes, uint32_t log_rows,
                                                               uint64_t width) {
  const uint64_t rows = uint64_t(1) << log_rows;
  const uint64_t slice = lanes < AFFINE_SLICE ? lanes : AFFINE_SLICE;
  const uint64_t tile_rows = AFFINE_TILE * width / slice;
  const uint64_t used = tile_rows < rows ? tile_rows : rows;
  const uint64_t slices = lanes < AFFINE_SLICE ? 1 : lanes / AFFINE_SLICE;
  return {slice, used, slices, rows / used * slices};
}

// Tile `tile`'s first row t, first lane, far row f for t ≥ 1, and whether f lies past it.
struct AffineTile {
  uint64_t first, lane, far;
  bool far_halo;
};

// (1 + a)·e + a·o of a lane pair.
__device__ __forceinline__ F128 affine_pair(F128 even, F128 odd, F128 a) {
  return f128_add(even, f128_mul(a, f128_add(even, odd)));
}

__device__ __forceinline__ F128 affine_pair(const F128* pair, F128 a) {
  F128 values[2];
  affine_load_pair(pair, sector_aligned(pair), values);
  return affine_pair(values[0], values[1], a);
}

struct BankWeights {
  const F128* weight;
  const bool aligned;
  __device__ explicit BankWeights(const WhirAffineArgs& args)
      : weight(args.weight), aligned(sector_aligned(weight)) {}
  __device__ __forceinline__ void pair(uint64_t p, F128 (&w)[2]) const {
    affine_load_pair(weight + 2 * p, aligned, w);
  }
  __device__ __forceinline__ F128 fold(uint64_t p, F128 a) const {
    F128 values[2];
    pair(p, values);
    return affine_pair(values[0], values[1], a);
  }
};

__device__ __forceinline__ AffineTile affine_tile(const AffineTiling& tiling, uint64_t tile) {
  const uint64_t first = (tile >> (63 - __clzll(tiling.slices))) * tiling.rows;
  const uint64_t far = first ? first - 1 + (uint64_t(1) << trailing_zeros(first)) : 0;
  return {first, (tile & (tiling.slices - 1)) * tiling.lanes, far,
          first != 0 && far >= first + tiling.rows};
}

// The odd lanes o_p + o_q of lane pair `u` of rows p and q.
__device__ __forceinline__ F128 odd_sum(const F128* rows, uint64_t lanes, uint64_t p, uint64_t q,
                                        uint64_t u) {
  return f128_add(affine_load(rows + p * lanes + 2 * u + 1),
                  affine_load(rows + q * lanes + 2 * u + 1));
}

__device__ __forceinline__ F128 tile_sum(const AffineTile& tile, uint64_t tile_rows,
                                        const F128* tile_values, const F128* halo,
                                        uint64_t width, uint64_t local, uint64_t index,
                                        unsigned z) {
  if (local) {
    return f128_add(tile_values[(local - 1) * width + index],
                    tile_values[(local - 1 + (uint64_t(1) << z)) * width + index]);
  }
  return f128_add(halo[index], tile.far_halo ? halo[width + index]
                                           : tile_values[(tile_rows - 1) * width + index]);
}

__device__ __forceinline__ F128 tile_gather(const F128* kappa, const AffineTile& tile,
                                            uint64_t tile_rows, const F128* tile_values,
                                            const F128* halo, uint64_t width, uint64_t local,
                                            uint64_t index) {
  const unsigned z = trailing_zeros(tile.first + local);
  const F128 sum = tile_sum(tile, tile_rows, tile_values, halo, width, local, index, z);
  return z ? f128_mul(kappa[z], sum) : sum;
}

// Cache κ̄_1..κ̄_c in shared memory once per CTA (index 0 holds the completion
// counter and is never read here). The first tile barrier publishes them.
__device__ __forceinline__ void load_kappa(const WhirAffineArgs& args, F128* kappa) {
  if (threadIdx.x >= 1 && threadIdx.x <= args.log_rows) {
    kappa[threadIdx.x] = affine_load(args.params + KAPPA + threadIdx.x);
  }
}

// The fold uses b·N, so combine b with the scale once per row class and CTA.
// The first tile barrier also publishes these scales.
__device__ __forceinline__ void fold_scales(const WhirAffineArgs& args, F128* scales, F128 b) {
  if (threadIdx.x <= args.log_rows) {
    scales[threadIdx.x] =
        threadIdx.x ? f128_mul(b, affine_load(args.params + KAPPA + threadIdx.x)) : b;
  }
}

__device__ __forceinline__ void load_kappa_and_scales(const WhirAffineArgs& args, F128* kappa,
                                                      F128* scales, F128 b) {
  if (threadIdx.x <= args.log_rows) {
    if (threadIdx.x == 0) {
      scales[0] = b;
    } else {
      const F128 k = affine_load(args.params + KAPPA + threadIdx.x);
      kappa[threadIdx.x] = k;
      scales[threadIdx.x] = f128_mul(b, k);
    }
  }
}

// The halo of a pair tile: the odd lane o of lane pair p of row t − 1 into halo[p],
// and of row f, when past the tile, into halo[pairs + p]. `count <= 64 <= THREADS`.
__device__ __forceinline__ void halo_pairs(const WhirAffineArgs& args, const AffineTile& tile,
                                           uint64_t pairs, F128* halo) {
  const uint64_t count = tile.first ? (tile.far_halo ? 2 : 1) * pairs : 0;
  if (threadIdx.x < count) {
    const uint64_t h = threadIdx.x;
    const uint64_t row = h < pairs ? tile.first - 1 : tile.far;
    halo[h] = affine_load(args.message + row * args.lanes + tile.lane + 2 * (h & (pairs - 1)) + 1);
  }
}

// The halo of a fused tile: halo_pairs' odd lanes, and the odd lane o' of the fold
// of lane quad g of row x into halo_next[g] (x = t − 1) and halo_next[quads + g]
// (x = f). x is odd, so N(o)[x] = o[x − 1] + o[x]. `count <= 32 <= THREADS`.
__device__ __forceinline__ void halo_quads(const WhirAffineArgs& args, const AffineTile& tile,
                                           uint64_t quads, bool aligned, F128 a, F128 b, F128* halo,
                                           F128* halo_next) {
  const uint64_t count = tile.first ? (tile.far_halo ? 2 : 1) * quads : 0;
  if (threadIdx.x < count) {
    const uint64_t h = threadIdx.x;
    const uint64_t row = h < quads ? tile.first - 1 : tile.far;
    const F128* x = args.message + row * args.lanes + tile.lane + 4 * (h & (quads - 1));
    F128 pair[2];
    affine_load_pair(x + 2, aligned, pair);
    halo[2 * h] = affine_load(x + 1);
    halo[2 * h + 1] = pair[1];
    const F128 n = f128_add(affine_load(x - args.lanes + 3), pair[1]);
    F128Accumulator acc;
    acc.add(a, f128_add(pair[0], pair[1]));
    acc.add(b, n);
    halo_next[h] = f128_add(pair[0], acc.reduce());
  }
}

// Folded overflow lane `u` of row `s ≤ held`: (1 + a)·h_e + a·h_o + b·n, with
// n = κ̄_c·v_M[K − 1] at s = 0, which N drops from the message, and otherwise
// N's rule over the held rows without truncation at K.
__device__ __forceinline__ void fold_overflow(const WhirAffineArgs& args, uint64_t s, uint64_t u,
                                              F128 a, const F128* scales) {
  unsigned z;
  F128 n;
  if (s == 0) {
    const uint64_t last = (uint64_t(1) << args.log_rows) - 1;
    z = args.log_rows;
    n = affine_load(args.message + last * args.lanes + 2 * u + 1);
  } else {
    z = trailing_zeros(s);
    const uint64_t partner = s - 1 + (uint64_t(1) << z);
    n = partner < args.held ? odd_sum(args.overflow, args.lanes, s - 1, partner, u)
                            : affine_load(args.overflow + (s - 1) * args.lanes + 2 * u + 1);
  }
  F128 out;
  if (s < args.held) {
    F128 pair[2];
    const F128* src = args.overflow + s * args.lanes + 2 * u;
    affine_load_pair(src, sector_aligned(args.overflow), pair);
    F128Accumulator acc;
    acc.add(a, f128_add(pair[0], pair[1]));
    acc.add(scales[z], n);
    out = f128_add(pair[0], acc.reduce());
  } else {
    out = f128_mul(scales[z], n);
  }
  affine_store(args.folded_overflow + s * (args.lanes / 2) + u, out);
}

// The folded overflow rows, `held + 1` of `lanes / 2`, over the whole grid.
__device__ __forceinline__ void fold_overflow_rows(const WhirAffineArgs& args, F128 a,
                                                   const F128* scales) {
  const uint64_t half = args.lanes / 2;
  const unsigned log_half = 63 - __clzll(half);
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < (args.held + 1) * half;
       i += step) {
    fold_overflow(args, i >> log_half, i & (half - 1), a, scales);
  }
}

// The last CTA can read all partials after the acquire/release increments, then
// write the round record. No CTA waits for another.
__device__ __forceinline__ void finish_affine_record(const WhirAffineArgs& args,
                                                      F128 (&values)[4]) {
  if (gridDim.x == 1) {
    bjc::block_reduce<4>(values, args.record);
    return;
  }
  bjc::block_reduce<4>(values, args.partials + 4 * uint64_t(blockIdx.x));
  cuda::atomic_ref<uint64_t, cuda::thread_scope_device> completed(args.params[KAPPA].lo);
  __shared__ bool last;
  // Thread zero published the partial. The barrier shares its acquire with the CTA.
  if (threadIdx.x == 0) {
    last = completed.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;

#pragma unroll
  for (unsigned k = 0; k < 4; ++k) values[k] = {0, 0};
  for (uint64_t i = threadIdx.x; i < gridDim.x; i += THREADS) {
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) values[k] = f128_add(values[k], args.partials[4 * i + k]);
  }
  bjc::block_reduce<4>(values, args.record);
  // One stream owns the bank. Its next round can start from zero.
  if (threadIdx.x == 0) completed.store(0, cuda::memory_order_relaxed);
}

// Sums of u_0, u_2, e_0, e_1 over lane pairs. CTA b visits tiles b, b + blocks, ….
template <typename Weights>
__device__ __forceinline__ void affine_coefficients(WhirAffineArgs args, const Weights& weights) {
  __shared__ F128 tile_v[AFFINE_TILE];
  __shared__ F128 halo[AFFINE_SLICE];
  __shared__ F128 kappa[32];
  const AffineTiling tiling = affine_tiling(args.lanes, args.log_rows, 2);
  const uint64_t pairs = tiling.lanes / 2, items = tiling.rows * pairs;
  const unsigned log_pairs = 63 - __clzll(pairs);
  const bool aligned = sector_aligned(args.message);
  load_kappa(args, kappa);
  F128Accumulator sums[4];
  for (uint64_t t = blockIdx.x; t < tiling.tiles; t += gridDim.x) {
    const AffineTile tile = affine_tile(tiling, t);
    const uint64_t item = threadIdx.x, local = item >> log_pairs;
    // Issue halo global loads ahead of weight computation to hide DRAM latency.
    halo_pairs(args, tile, pairs, halo);
    F128 o[2];
    if (item < items) {
      const uint64_t at = (tile.first + local) * args.lanes + tile.lane +
                          2 * (item & (pairs - 1));
      F128 message[2];
      affine_load_pair(args.message + at, aligned, message);
      tile_v[item] = message[1];
      weights.pair(at / 2, o);
      sums[0].add(message[0], o[0]);
      sums[1].add(f128_add(message[0], message[1]), f128_add(o[0], o[1]));
    }
    __syncthreads();
    if (item < items && tile.first + local != 0) {
      const F128 n =
          tile_gather(kappa, tile, tiling.rows, tile_v, halo, pairs, local, item & (pairs - 1));
      sums[2].add(n, o[0]);
      sums[3].add(n, o[1]);
    }
    if (t + gridDim.x < tiling.tiles) __syncthreads();
  }
  F128 values[4] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce(), sums[3].reduce()};
  finish_affine_record(args, values);
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_affine_coefficients(WhirAffineArgs args) {
  affine_coefficients(args, BankWeights(args));
}

// The fold of message lane pairs, then of the held overflow and its new row.
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_affine_fold(WhirAffineArgs args) {
  const BankWeights weights(args);
  __shared__ F128 tile_v[AFFINE_TILE];
  __shared__ F128 halo[AFFINE_SLICE];
  __shared__ F128 scales[32];
  const F128 a = args.draws[0], b = args.draws[1];
  const AffineTiling tiling = affine_tiling(args.lanes, args.log_rows, 2);
  const uint64_t pairs = tiling.lanes / 2, items = tiling.rows * pairs, half = args.lanes / 2;
  const unsigned log_pairs = 63 - __clzll(pairs);
  const bool aligned = sector_aligned(args.message);
  fold_scales(args, scales, b);
  for (uint64_t t = blockIdx.x; t < tiling.tiles; t += gridDim.x) {
    const AffineTile tile = affine_tile(tiling, t);
    const uint64_t item = threadIdx.x, local = item >> log_pairs;
    const uint64_t row = tile.first + local, p = item & (pairs - 1);
    const uint64_t out = row * half + tile.lane / 2 + p;
    halo_pairs(args, tile, pairs, halo);
    F128 even, diff;
    if (item < items) {
      const F128* m = args.message + row * args.lanes + tile.lane + 2 * p;
      F128 pair[2];
      affine_load_pair(m, aligned, pair);
      even = pair[0];
      diff = f128_add(pair[0], pair[1]);
      tile_v[item] = pair[1];
      // Folded weight is independent of N(v); overlap its load/store with halo + tile sync.
      affine_store(args.folded_weight + out, weights.fold(out, a));
    }
    __syncthreads();
    if (item < items) {
      F128 folded;
      if (row) {
        const unsigned z = trailing_zeros(row);
        const F128 sum = tile_sum(tile, tiling.rows, tile_v, halo, pairs, local, p, z);
        F128Accumulator acc;
        acc.add(a, diff);
        acc.add(scales[z], sum);
        folded = f128_add(even, acc.reduce());
      } else {
        folded = f128_add(even, f128_mul(a, diff));
      }
      affine_store(args.folded_message + out, folded);
    }
    if (t + gridDim.x < tiling.tiles) __syncthreads();
  }
  fold_overflow_rows(args, a, scales);
}

// The fold with the next round's sums, fused, over lane quads: a quad folds to
// lanes 2g, 2g + 1 of its row, and e_0, e_1 gain N(o')[r]·ω'[r, 2g + {0, 1}], with
// the odd lanes o' gathered from the tile's folds and the halo's.
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_affine_fold_coefficients(
    WhirAffineArgs args) {
  const BankWeights weights(args);
  __shared__ F128 tile_v[2 * AFFINE_TILE];
  __shared__ F128 tile_next[AFFINE_TILE];
  __shared__ F128 halo[AFFINE_SLICE];
  __shared__ F128 halo_next[AFFINE_SLICE / 2];
  __shared__ F128 kappa[32];
  __shared__ F128 scales[32];
  const F128 a = args.draws[0], b = args.draws[1];
  const AffineTiling tiling = affine_tiling(args.lanes, args.log_rows, 4);
  const uint64_t quads = tiling.lanes / 4, pairs = 2 * quads, items = tiling.rows * quads;
  const uint64_t half = args.lanes / 2;
  const unsigned log_quads = 63 - __clzll(quads);
  const bool input_aligned = sector_aligned(args.message);
  const bool message_aligned = sector_aligned(args.folded_message);
  const bool weight_aligned = sector_aligned(args.folded_weight);
  F128Accumulator sums[4];
  load_kappa_and_scales(args, kappa, scales, b);
  for (uint64_t t = blockIdx.x; t < tiling.tiles; t += gridDim.x) {
    const AffineTile tile = affine_tile(tiling, t);
    const uint64_t item = threadIdx.x, local = item >> log_quads;
    const uint64_t row = tile.first + local, g = item & (quads - 1);
    const uint64_t out = row * half + tile.lane / 2 + 2 * g;
    halo_quads(args, tile, quads, input_aligned, a, b, halo, halo_next);
    F128 even[2], diff[2], w[2];
    if (item < items) {
      const F128* input = args.message + row * args.lanes + tile.lane + 4 * g;
#pragma unroll
      for (unsigned k = 0; k < 2; ++k) {
        F128 pair[2];
        affine_load_pair(input + 2 * k, input_aligned, pair);
        even[k] = pair[0];
        diff[k] = f128_add(pair[0], pair[1]);
        tile_v[2 * item + k] = pair[1];
      }
      w[0] = weights.fold(out, a);
      w[1] = weights.fold(out + 1, a);
      affine_store_pair(args.folded_weight + out, weight_aligned, w);
    }
    __syncthreads();
    if (item < items) {
      F128 m[2];
      if (row) {
        const unsigned z = trailing_zeros(row);
        const F128 scale = scales[z];
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
          const F128 sum = tile_sum(tile, tiling.rows, tile_v, halo, pairs, local, 2 * g + k, z);
          F128Accumulator acc;
          acc.add(a, diff[k]);
          acc.add(scale, sum);
          m[k] = f128_add(even[k], acc.reduce());
        }
      } else {
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
          m[k] = f128_add(even[k], f128_mul(a, diff[k]));
        }
      }
      affine_store_pair(args.folded_message + out, message_aligned, m);
      sums[0].add(m[0], w[0]);
      sums[1].add(f128_add(m[0], m[1]), f128_add(w[0], w[1]));
      tile_next[item] = m[1];
    }
    __syncthreads();
    if (item < items && row != 0) {
      const F128 n = tile_gather(kappa, tile, tiling.rows, tile_next, halo_next, quads, local, g);
      sums[2].add(n, w[0]);
      sums[3].add(n, w[1]);
    }
    if (t + gridDim.x < tiling.tiles) __syncthreads();
  }
  fold_overflow_rows(args, a, scales);
  F128 values[4] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce(), sums[3].reduce()};
  finish_affine_record(args, values);
}

static bool distinct(const void* const* banks, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    if (banks[i] == nullptr) continue;
    if (reinterpret_cast<uintptr_t>(banks[i]) % sizeof(F128)) return false;
    for (unsigned j = 0; j < i; ++j) {
      if (banks[i] == banks[j]) return false;
    }
  }
  return true;
}

// The input shape every affine kernel reads; `held < K` keeps κ̄_{tz(s)} in range.
static bool affine_input(const WhirAffineArgs* args, uint64_t lanes) {
  if (args == nullptr || args->message == nullptr || args->weight == nullptr ||
      args->params == nullptr || args->log_rows >= 32 || !power_of_two(args->lanes) ||
      args->lanes < lanes || args->lanes > (UINT64_MAX / 32) >> args->log_rows ||
      args->held >= (uint64_t(1) << args->log_rows))
    return false;
  const void* banks[9] = {args->message,        args->weight,        args->overflow,
                          args->folded_message, args->folded_weight, args->folded_overflow,
                          args->partials,       args->record,        args->params};
  return distinct(banks, 9);
}

// A fold's outputs and overflow: `held` rows of `lanes` in, `held + 1` of `lanes / 2` out.
static bool affine_folds(const WhirAffineArgs* args, uint64_t lanes) {
  return affine_input(args, lanes) && args->draws != nullptr &&
         args->folded_message != nullptr &&
         args->folded_weight != nullptr && args->folded_overflow != nullptr &&
         (args->held == 0 || args->overflow != nullptr) &&
         args->held * args->lanes <= args->overflow_len &&
         (args->held + 1) * (args->lanes / 2) <= args->overflow_len;
}

// One block per tile of `width`-lane items, at most MAX_BLOCKS; call after affine_input.
static bool tiled_grid(const WhirAffineArgs* args, uint64_t width) {
  const uint64_t tiles = affine_tiling(args->lanes, args->log_rows, width).tiles;
  return args->blocks == (tiles < MAX_BLOCKS ? tiles : MAX_BLOCKS);
}

static bool affine_record(const WhirAffineArgs* args) {
  return args->record != nullptr && (args->blocks == 1 || args->partials != nullptr);
}

extern "C" int binary_jolt_launch_whir_affine_coefficients(cudaStream_t stream,
                                                           const WhirAffineArgs* args) {
  if (!affine_input(args, 2) || !tiled_grid(args, 2) || !affine_record(args))
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_affine_coefficients<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_whir_affine_fold(cudaStream_t stream,
                                                   const WhirAffineArgs* args) {
  if (!affine_folds(args, 2) || !tiled_grid(args, 2))
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_affine_fold<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_whir_affine_fold_coefficients(cudaStream_t stream,
                                                                const WhirAffineArgs* args) {
  if (!affine_folds(args, 4) || !tiled_grid(args, 4) || !affine_record(args))
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_affine_fold_coefficients<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

template <unsigned POINTS>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_bridge_coefficients(
    WhirAffineArgs args, WhirBridgeArgs bridge) {
  __shared__ typename BridgeWeights<POINTS>::Subsets subsets;
  affine_coefficients(args, BridgeWeights<POINTS>(bridge, subsets));
}

extern "C" int binary_jolt_launch_whir_bridge_coefficients(cudaStream_t stream,
                                                            const WhirAffineArgs* args,
                                                            const WhirBridgeArgs* bridge) {
  if (!bridge_input(bridge) || !affine_input(args, 2) || !tiled_grid(args, 2) ||
      !affine_record(args) || args->held != 0 || args->folded_message ||
      args->weight != bridge->weight || (args->lanes << args->log_rows) != 2 * bridge->pairs)
    return int(cudaErrorInvalidValue);
  if (bridge->point_stride) {
    binary_jolt_whir_bridge_coefficients<2><<<args->blocks, THREADS, 0, stream>>>(*args, *bridge);
  } else {
    binary_jolt_whir_bridge_coefficients<1><<<args->blocks, THREADS, 0, stream>>>(*args, *bridge);
  }
  return int(cudaGetLastError());
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_sample_coefficients(
    WhirAffineArgs args, WhirSampleWeightArgs samples) {
  affine_coefficients(args, SampleWeights(samples));
}

extern "C" int binary_jolt_launch_whir_sample_coefficients(cudaStream_t stream,
                                                           const WhirAffineArgs* args,
                                                           const WhirSampleWeightArgs* samples) {
  if (!sample_weight_input(samples) || !affine_input(args, 2) || !tiled_grid(args, 2) ||
      !affine_record(args) || args->held || args->folded_message ||
      args->weight != samples->weight || (args->lanes << args->log_rows) != samples->len)
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_sample_coefficients<<<args->blocks, THREADS, 0, stream>>>(*args, *samples);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_whir_affine() {
  return binary_jolt_preload(
      binary_jolt_whir_affine_coefficients,
      binary_jolt_whir_affine_fold,
      binary_jolt_whir_affine_fold_coefficients,
      binary_jolt_whir_bridge_coefficients<1>,
      binary_jolt_whir_bridge_coefficients<2>,
      binary_jolt_whir_sample_coefficients);
}
