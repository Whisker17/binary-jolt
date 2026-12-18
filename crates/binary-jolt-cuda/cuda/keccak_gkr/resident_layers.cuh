// Included after the standalone arithmetic kernels and resident protocol callbacks.
#pragma once

#include <cooperative_groups.h>
#include "suffix.cuh"

namespace bjk {
namespace {

__host__ __device__ inline uint32_t layer_rows(const Resident& r) {
  return r.extent.segments * r.extent.groups.stored;
}

__host__ __device__ inline uint32_t stripes(uint32_t rows) {
  return rows < 1024 ? rows : 1024;
}

__device__ __forceinline__ uint64_t layer_address(const void* p) {
  return reinterpret_cast<uint64_t>(p);
}

__global__ void resident_prepare(Resident r, uint32_t layer) {
  if (*r.status) return;
  const uint32_t start = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  // Clear the product stripes as a separate interval from equality setup.
  auto grid = cooperative_groups::this_grid();
  const uint64_t begin = r.times && start == 0 ? timestamp() : 0;
  if (r.times) grid.sync();
  for (uint32_t i = start; i < PRODUCT_BITS * stripes(layer_rows(r)); i += stride)
    r.partials[i] = zero();
  if (r.times) grid.sync();
  if (r.times && start == 0) r.times[RESETS + 3 * layer] = timestamp() - begin;
  const uint32_t size = (1u << (r.y_vars - 3)) - 1;
  for (uint32_t index = start; index < size; index += stride) {
    const uint32_t remaining = size - index;
    const uint32_t len = 31 - __clz(remaining);
    const uint32_t i = (2u << len) - 1 - remaining;
    r.eq[index] = suffix_weight(r, r.y_vars - len, i);
  }
}

__global__ void __launch_bounds__(32 * PRODUCT_WARPS) resident_products(Resident r) {
  if (*r.status) return;
  F128* stripe = r.partials + PRODUCT_BITS * (blockIdx.x % stripes(layer_rows(r)));
  product_tile<true>({r.extent, layer_address(r.embed), layer_address(r.weights),
                      layer_address(r.point), layer_address(r.eq + suffix_offset(r.y_vars, 5)),
                      layer_address(stripe), r.ones, 0});
}

// The last weight window doubles as the first half's reduction scratch.
struct SkipStrip {
  uint64_t stage[ROW * WORDS];
  F128 powers[POWER_TABLE];
  uint32_t embed[EMBED_TABLE];
  F128 window[POINTS];
};
static_assert(sizeof(SkipStrip) <= 48 * 1024);

__global__ void __launch_bounds__(SKIP_THREADS) resident_skip(Resident r) {
  if (*r.status) return;
  __shared__ SkipStrip s;
  const uint32_t group = blockIdx.x, strip = blockIdx.y;
  const uint32_t t = threadIdx.x, point = t % POINTS, half = t / POINTS;
  const auto* words = slice(r.extent, group) + strip * ROW * WORDS;
  for (uint32_t i = t; i < ROW * WORDS; i += blockDim.x) s.stage[i] = words[i];
  for (uint32_t i = t; i < POWER_TABLE; i += blockDim.x) s.powers[i] = r.powers[i];
  for (uint32_t i = t; i < EMBED_TABLE; i += blockDim.x) s.embed[i] = r.embed[i];
  const bool active = t < 2 * POINTS;
  uint64_t masks[4];
  pack_masks(active ? point_packs(point) : 0, masks);
  const bool binary = point_binary(point);
  F128Accumulator acc;
  for (uint32_t x = 0; x < 5; ++x) {
    if (t < 64) s.window[t] = r.weights[strip * ROW + 64 * x + t];
    __syncthreads();
    if (active) {
      const uint64_t* row = s.stage + 4 * half;
      for (uint32_t z = 0; z < 64; ++z) {
        const auto* pos = row + z * WORDS;
        const uint32_t b = combine(pos + ((x + 1) % 5) * 64 * WORDS, masks);
        const uint32_t c = combine(pos + ((x + 2) % 5) * 64 * WORDS, masks);
        const uint32_t ec = embed(s.embed, c);
        uint64_t v = clmul24(embed(s.embed, b), ec);
        if (binary) {
          const uint32_t a = combine(pos + x * 64 * WORDS, masks);
          v ^= clmul24(r.ones, embed(s.embed, a) ^ ec);
        }
        acc.add(s.window[z], lookup_bytes(s.powers, v, 6));
      }
    }
    __syncthreads();
  }
  F128 sum = zero();
  if (active) {
    const F128 w = r.eq[2 * logical(r.extent.groups, group) + half];
    sum = bjc::f128_mul(acc.reduce(), w);
    if (half == 0) s.window[point] = sum;
  }
  __syncthreads();
  if (half == 1) {
    F128* stripe = r.partials + POINTS * (group % stripes(layer_rows(r)));
    xor_atomic(stripe + point, bjc::f128_add(sum, s.window[point]));
  }
}

__global__ void __launch_bounds__(ROW) resident_build(Resident r) {
  if (*r.status) return;
  F128* stripe = r.partials + ROUND_SUMS * (blockIdx.x % stripes(layer_rows(r)));
  build_tile<true>({r.extent, layer_address(r.nibbles), layer_address(r.weights),
                    layer_address(r.constants), layer_address(r.eq + suffix_offset(r.y_vars, 5)),
                    layer_address(r.rows[0]), layer_address(stripe)});
}

}  // namespace

// Called by one 256-thread block, before the product or skip transcript phase.
__device__ __forceinline__ void reduce_stripes(Resident r, uint32_t count) {
  __shared__ F128 partial[8][POINTS];
  const uint32_t t = threadIdx.x, lane = t % 32, warp = t / 32;
  const uint32_t n = stripes(layer_rows(r));
  for (uint32_t col = lane; col < count; col += 32) {
    F128 sum = zero();
    for (uint32_t row = warp; row < n; row += 8)
      sum = bjc::f128_add(sum, r.partials[row * count + col]);
    partial[warp][col] = sum;
  }
  __syncthreads();
  if (t < count) {
    F128 sum = zero();
    for (uint32_t w = 0; w < 8; ++w) sum = bjc::f128_add(sum, partial[w][t]);
    r.out[t] = sum;
  }
  if (r.times) __syncthreads();
}

namespace {

__device__ __forceinline__ void reduce_round(Resident r, uint32_t pairs) {
  F128 sums[ROUND_SUMS] = {};
  for (unsigned i = tid(); i < stripes(pairs); i += width()) {
#pragma unroll
    for (unsigned k = 0; k < ROUND_SUMS; ++k) {
      auto& term = r.partials[ROUND_SUMS * i + k];
      sums[k] = bjc::f128_add(sums[k], term);
      term = zero();
    }
  }
  local::sum_many(sums);
  if (!tid())
    for (unsigned k = 0; k < ROUND_SUMS; ++k) r.sums[k] = sums[k];
  sync();
}

__global__ void __launch_bounds__(ROW) resident_table(Resident r, uint32_t layer) {
  auto grid = cooperative_groups::this_grid();
  if (*r.status) return;
  if (grid.thread_rank() == 0) table_begin(r, layer);
  __shared__ RoundCache cache;
  const bool owner = blockIdx.x == 0 && !((r.ticked >> layer) & 1);
  __shared__ F128 sums[ROUND_SUMS];
  Resident local_job = owner ? cache.load(r) : r;
  local_job.sums = sums;
  Groups groups = r.extent.groups;
  uint32_t rows = 2 * groups.blocks * r.extent.segments;
  uint32_t pairs = layer_rows(r);
  grid.sync();
  for (uint32_t round = 4; round < r.y_vars; ++round) {
    if (blockIdx.x == 0) {
      reduce_round(local_job, pairs);
      table_round(local_job, layer, round);
      if (owner && (round + 1 == r.y_vars || *local_job.status)) cache.publish(r);
    }
    grid.sync();
    if (grid.thread_rank() == 0 && !((r.ticked >> layer) & 1))
      table_mark(r, layer, round, true);
    if (*r.status) return;
    const uint32_t src = (round - 4) % 2;
    const bool more = round + 1 < r.y_vars;
    const F128 rho = r.state->rho;
    FoldLaunch fold{layer_address(r.rows[src]), layer_address(r.rows[1 - src]),
                    layer_address(r.weights), layer_address(r.constants),
                    more ? layer_address(r.eq + suffix_offset(r.y_vars, round + 2)) : 0,
                    0, rho.lo, rho.hi, groups, folded_groups(groups), rows, uint32_t(more)};
    pairs = fold_pairs(fold);
    // Split the five independent chi rows only when the whole expanded
    // grid fits. Both warps in a strip XOR into the original pair stripe.
    const unsigned strips = pairs <= gridDim.x / 5 ? 5 : 1;
    for (unsigned tile = blockIdx.x; tile < strips * pairs; tile += gridDim.x) {
      const unsigned pair = tile / strips;
      fold.sums = layer_address(r.partials + ROUND_SUMS * (pair % stripes(pairs)));
      fold_tile<true>(fold, pair, strips);
    }
    rows /= 2;
    groups = fold.target;
    grid.sync();
  }
}

cudaError_t launch_walk(Resident r, uint32_t from, uint32_t to, cudaStream_t stream) {
  return launch_walk_tiles({r.extent, from, to}, r.status, stream);
}

cudaError_t launch_cooperative(void (*kernel)(Resident, uint32_t), Resident r, uint32_t layer,
                               uint32_t requested, uint32_t threads, cudaStream_t stream) {
  int device = 0, sms = 0, active = 0;
  auto result = cudaGetDevice(&device);
  if (result != cudaSuccess) return result;
  result = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (result != cudaSuccess) return result;
  result = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0);
  if (result != cudaSuccess) return result;
  if (active == 0 || sms == 0) return cudaErrorLaunchOutOfResources;
  const uint32_t limit = uint32_t(sms) * uint32_t(active);
  const uint32_t blocks = requested < limit ? requested : limit;
  void* args[] = {&r, &layer};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
                                     blocks, threads, args, 0, stream);
}

cudaError_t launch_prepare(Resident r, uint32_t layer, cudaStream_t stream) {
  const uint32_t eq = (1u << (r.y_vars - 3)) - 1;
  const uint32_t partials = PRODUCT_BITS * stripes(layer_rows(r));
  const uint32_t blocks = grid(eq > partials ? eq : partials, 256);
  return launch_cooperative(resident_prepare, r, layer, blocks, 256, stream);
}

cudaError_t launch_products(Resident r, cudaStream_t stream) {
  resident_products<<<layer_rows(r), 32 * PRODUCT_WARPS, 0, stream>>>(r);
  return cudaGetLastError();
}

cudaError_t launch_skip(Resident r, cudaStream_t stream) {
  int active = 0;
  const auto result = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, resident_skip, SKIP_THREADS, 0);
  if (result != cudaSuccess) return result;
  if (active == 0) return cudaErrorLaunchOutOfResources;
  resident_skip<<<dim3(layer_rows(r), 5), SKIP_THREADS, 0, stream>>>(r);
  return cudaGetLastError();
}

cudaError_t launch_build(Resident r, cudaStream_t stream) {
  resident_build<<<layer_rows(r), ROW, 0, stream>>>(r);
  return cudaGetLastError();
}

cudaError_t launch_table(Resident r, uint32_t layer, cudaStream_t stream) {
  return launch_cooperative(resident_table, r, layer, layer_rows(r), ROW, stream);
}

}  // namespace
}  // namespace bjk
