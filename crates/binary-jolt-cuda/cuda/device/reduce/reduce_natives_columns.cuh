// Included in reduce_natives.cu after the native argument and scratch layout.
#pragma once

__device__ __forceinline__ void add_column(F128* column, F128 v) {
  atomicXor(reinterpret_cast<unsigned long long*>(&column->lo), v.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&column->hi), v.hi);
}

__host__ __device__ inline bool tiled_columns(const Args& a) {
  return (1u << a.lo_bits) >= kBlockThreads;
}

__host__ __device__ inline unsigned columns_lo_splits(const Args& a) {
  const unsigned lo_len = 1u << a.lo_bits;
  const unsigned hi_len = 1u << (a.log_t - a.lo_bits);
  const unsigned sheet_groups = (hi_len + kWarps - 1u) / kWarps;
  unsigned splits = 1u;
  while (splits < 4u && (lo_len >> 6) >= (splits << 1) &&
         uint64_t(sheet_groups) * (splits << 1) <= a.blocks) {
    splits <<= 1;
  }
  return splits;
}

__host__ __device__ inline unsigned columns_blocks(const Args& a) {
  const unsigned hi_len = 1u << (a.log_t - a.lo_bits);
  const unsigned sheet_groups = (hi_len + kWarps - 1u) / kWarps;
  const uint64_t work = uint64_t(sheet_groups) * columns_lo_splits(a);
  return unsigned(work < a.blocks ? work : a.blocks);
}

__device__ __forceinline__ F128 shfl_f128(F128 v, int src_lane) {
  const uint32_t a = __shfl_sync(0xffffffffu, uint32_t(v.lo), src_lane);
  const uint32_t b = __shfl_sync(0xffffffffu, uint32_t(v.lo >> 32), src_lane);
  const uint32_t c = __shfl_sync(0xffffffffu, uint32_t(v.hi), src_lane);
  const uint32_t d = __shfl_sync(0xffffffffu, uint32_t(v.hi >> 32), src_lane);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ F128 ldg_f128(const F128* p) {
  const ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(p));
  return {v.x, v.y};
}

// Loads 8 rows x 8 columns for `lane` from `tile_u8` and transposes the 8x8
// bit matrix so byte c of (lo_w, hi_w) holds the 8-row bitmask of column 8*lane+c.
__device__ __forceinline__ void load_transpose8(const uint8_t* tile_u8, unsigned lane,
                                                uint32_t& lo_w, uint32_t& hi_w) {
  const uint8_t* p = tile_u8 + lane;
  uint32_t lo = uint32_t(p[0]) | (uint32_t(p[32]) << 8) | (uint32_t(p[64]) << 16) |
                (uint32_t(p[96]) << 24);
  uint32_t hi = uint32_t(p[128]) | (uint32_t(p[160]) << 8) | (uint32_t(p[192]) << 16) |
                (uint32_t(p[224]) << 24);
  uint32_t t = (lo ^ (lo >> 7)) & 0x00aa00aau;
  lo ^= t ^ (t << 7);
  t = (hi ^ (hi >> 7)) & 0x00aa00aau;
  hi ^= t ^ (t << 7);
  t = (lo ^ (lo >> 14)) & 0x0000ccccu;
  lo ^= t ^ (t << 14);
  t = (hi ^ (hi >> 14)) & 0x0000ccccu;
  hi ^= t ^ (t << 14);
  t = (lo ^ (hi << 4)) & 0xf0f0f0f0u;
  lo ^= t;
  hi ^= t >> 4;
  lo_w = lo;
  hi_w = hi;
}

__device__ __forceinline__ void accum_one(const F128* lut, uint32_t idx, F128& acc) {
  if (idx != 0u) {
    const F128 v = lut[idx];
    acc.lo ^= v.lo;
    acc.hi ^= v.hi;
  }
}

__device__ __forceinline__ void accum_eight(const F128* lut, uint32_t lo_w, uint32_t hi_w,
                                            F128& acc0, F128& acc1, F128& acc2, F128& acc3,
                                            F128& acc4, F128& acc5, F128& acc6, F128& acc7) {
  accum_one(lut, lo_w & 0xffu, acc0);
  accum_one(lut, (lo_w >> 8) & 0xffu, acc1);
  accum_one(lut, (lo_w >> 16) & 0xffu, acc2);
  accum_one(lut, lo_w >> 24, acc3);
  accum_one(lut, hi_w & 0xffu, acc4);
  accum_one(lut, (hi_w >> 8) & 0xffu, acc5);
  accum_one(lut, (hi_w >> 16) & 0xffu, acc6);
  accum_one(lut, hi_w >> 24, acc7);
}

__device__ __forceinline__ void emit_column(F128* dst, F128 acc, F128 h, F128Mul mul) {
  if (nonzero(acc)) add_column(dst, mul(acc, h));
}

// Each warp owns one sheet and accumulates 8 columns per lane using two shared
// 8-bit subset-XOR tables built from point_kernel's 4-bit low table.
__global__ void __launch_bounds__(kBlockThreads, 4) columns_kernel(const __grid_constant__ Args a,
                                                                  F128Mul mul) {
  static_assert(kBlockThreads == 256, "256 threads per block");
  static_assert(kWarps == 8, "eight sheets per block");
  __shared__ F128 lut[2][256];
  __shared__ ulonglong2 tile[kWarps][16];

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned warp = tid >> 5;
  const unsigned lo_nib = tid & 15u;
  const unsigned hi_nib = tid >> 4;
  const unsigned lo_len = 1u << a.lo_bits;
  const unsigned hi_len = 1u << (a.log_t - a.lo_bits);
  const unsigned lo_splits = columns_lo_splits(a);
  const unsigned lo_slice = lo_len / lo_splits;
  const unsigned sheet_groups = (hi_len + kWarps - 1u) / kWarps;
  const unsigned total_work = sheet_groups * lo_splits;

  const F128* const hi = a.scratch + kPoint + lo_len;
  const F128* const lo4 = equality_scratch(a);
  ulonglong2* const tile_u128 = tile[warp];
  const uint8_t* const tile_u8 = reinterpret_cast<const uint8_t*>(tile_u128);

  for (unsigned work_id = blockIdx.x; work_id < total_work; work_id += gridDim.x) {
    const unsigned split_idx = work_id & (lo_splits - 1u);
    const unsigned group_idx = work_id / lo_splits;
    const unsigned sheet = group_idx * kWarps + warp;
    const unsigned base_start = split_idx * lo_slice;
    const unsigned base_end = base_start + lo_slice;
    const bool active = sheet < hi_len;

    F128 acc0 = zero(), acc1 = zero(), acc2 = zero(), acc3 = zero();
    F128 acc4 = zero(), acc5 = zero(), acc6 = zero(), acc7 = zero();

    const ulonglong2* row_ptr = nullptr;
    ulonglong2 cur_v = {0, 0};
    if (active) {
      const uint64_t t0 = (uint64_t(sheet) << a.lo_bits) + base_start;
      row_ptr = reinterpret_cast<const ulonglong2*>(a.rows) + 2 * t0;
      cur_v = row_ptr[lane];
    }

    for (unsigned base = base_start; base < base_end; base += 16u) {
      const F128* const g0 = lo4 + uint64_t(base) * 4;
      lut[0][tid] = f128_add(ldg_f128(g0 + lo_nib), ldg_f128(g0 + 16u + hi_nib));
      lut[1][tid] = f128_add(ldg_f128(g0 + 32u + lo_nib), ldg_f128(g0 + 48u + hi_nib));
      __syncthreads();

      if (active) {
        if (lane < 16u) tile_u128[lane] = cur_v;
        __syncwarp();
        uint32_t lo_w, hi_w;
        load_transpose8(tile_u8, lane, lo_w, hi_w);
        accum_eight(lut[0], lo_w, hi_w, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
        __syncwarp();

        if (lane >= 16u) tile_u128[lane - 16u] = cur_v;
        row_ptr += 32;
        if (base + 16u < base_end) cur_v = row_ptr[lane];
        __syncwarp();
        load_transpose8(tile_u8, lane, lo_w, hi_w);
        accum_eight(lut[1], lo_w, hi_w, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
      }
      __syncthreads();
    }

    lut[0][tid] = zero();
    __syncthreads();
    if (active) {
      const F128 h = hi[sheet];
      F128* const dst = &lut[0][8u * lane];
      emit_column(dst + 0, acc0, h, mul);
      emit_column(dst + 1, acc1, h, mul);
      emit_column(dst + 2, acc2, h, mul);
      emit_column(dst + 3, acc3, h, mul);
      emit_column(dst + 4, acc4, h, mul);
      emit_column(dst + 5, acc5, h, mul);
      emit_column(dst + 6, acc6, h, mul);
      emit_column(dst + 7, acc7, h, mul);
    }
    __syncthreads();
    const F128 block_total = lut[0][tid];
    if (nonzero(block_total)) add_column(a.scratch + kColumns + tid, block_total);
    __syncthreads();
  }
}

// A low equality sheet with fewer than 256 rows uses the scalar warp fold.
__global__ void __launch_bounds__(kBlockThreads) columns_small_kernel(const __grid_constant__ Args a,
                                                                     F128Mul mul) {
  __shared__ F128 sums[kWarps][kColumnsPerSheet];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint64_t cycles = uint64_t(1) << a.log_t;
  const uint64_t lo_len = uint64_t(1) << a.lo_bits;
  const F128* lo = a.scratch + kPoint;
  const F128* hi = lo + lo_len;
  F128 acc[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) acc[m] = zero();
  const uint64_t warps = uint64_t(gridDim.x) * kWarps;
  for (uint64_t base = (uint64_t(blockIdx.x) * kWarps + warp) * 32; base < cycles;
       base += warps * 32) {
    const uint64_t t = base + lane;
    uint64_t w[4] = {0, 0, 0, 0};
    F128 e = zero();
    if (t < cycles) {
#pragma unroll
      for (int k = 0; k < 4; ++k) w[k] = a.rows[4 * t + k];
      e = mul(lo[t & (lo_len - 1)], hi[t >> a.lo_bits]);
    }
    for (int s = 0; s < 32; ++s) {
      uint64_t x[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) x[k] = __shfl_sync(0xffffffffu, w[k], s);
      const F128 es = {__shfl_sync(0xffffffffu, e.lo, s), __shfl_sync(0xffffffffu, e.hi, s)};
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const uint64_t select = uint64_t(0) - ((x[m >> 1] >> (lane + 32 * (m & 1))) & 1);
        acc[m] = F128{acc[m].lo ^ (es.lo & select), acc[m].hi ^ (es.hi & select)};
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) sums[warp][lane + 32 * m] = acc[m];
  __syncthreads();
  F128 v = zero();
#pragma unroll
  for (unsigned k = 0; k < kWarps; ++k) v = f128_add(v, sums[k][threadIdx.x]);
  add_column(a.scratch + kColumns + threadIdx.x, v);
}
