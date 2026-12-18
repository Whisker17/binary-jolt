// Compact on-device expansion of native `BitsRow`s and family-rectangle
// overlays during ingress.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxIngressChunks = 24;
constexpr uint64_t kMaxFillBlocks = 65535;

}  // namespace

struct IngressChunk {
  uint16_t col_start;
  uint8_t digit_shift;
  uint8_t digit_mask;
};
static_assert(sizeof(IngressChunk) == 4);

struct IngressExpandArgs {
  const uint64_t* inc;
  const uint64_t* digits;
  uint64_t* dst;
  uint64_t count;
  IngressChunk chunks[kMaxIngressChunks];
  uint8_t chunk_count;
  uint8_t sheet;
  uint8_t pos_shift;
  uint8_t keys_differ_shift;
  uint8_t should_branch_shift;
  uint8_t jalr_low_bit_shift;
  uint16_t pad;
};
static_assert(sizeof(IngressExpandArgs) == 136);

struct IngressFillArgs {
  uint64_t* dst;
  uint64_t count;
  uint64_t row[4];
};
static_assert(sizeof(IngressFillArgs) == 48);

struct IngressOverlayArgs {
  uint64_t* dst;
  const uint64_t* src;
  uint64_t count;
  uint32_t column;
  uint32_t width;
};
static_assert(sizeof(IngressOverlayArgs) == 32);

struct IngressExpandPackedArgs {
  const uint32_t* packed;
  uint64_t* dst;
  uint64_t count;
  IngressChunk chunks[kMaxIngressChunks];
  uint8_t chunk_count;
  uint8_t sheet;
  uint8_t pos_shift;
  uint8_t keys_differ_shift;
  uint8_t should_branch_shift;
  uint8_t jalr_low_bit_shift;
  uint8_t ram_shift;
  uint8_t ram_bits;
};
static_assert(sizeof(IngressExpandPackedArgs) == 128);

struct IngressOverlaySparseArgs {
  uint64_t* dst;
  const uint32_t* packed;
  uint64_t count;
  uint32_t active_blocks;
  uint32_t word_mask;
};
static_assert(sizeof(IngressOverlaySparseArgs) == 32);

namespace {

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_expand_tile(const __grid_constant__ IngressExpandArgs a) {
  const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= a.count) return;
  const uint64_t digit = a.digits[idx];
  uint64_t w0 = 0;
  uint64_t w1 = 0;
  uint64_t w2 = 0;
  uint64_t w3 = 0;
  if (a.sheet == 0) {
    w0 = a.inc[idx];
    const unsigned pos = unsigned(digit >> a.pos_shift) & 63u;
    const unsigned pos_lo = pos & 7u;
    const unsigned pos_hi = pos >> 3;
    if ((digit >> a.should_branch_shift) & 1ULL) w1 |= 1ULL;
    if ((digit >> a.jalr_low_bit_shift) & 1ULL) w1 |= 1ULL << 1;
    if (pos_lo != 0) w1 |= 1ULL << (pos_lo + 1);
    if (pos_hi != 0) w1 |= 1ULL << (pos_hi + 8);
    if ((digit >> a.keys_differ_shift) & 1ULL) w1 |= 1ULL << 16;
  }
  for (unsigned i = 0; i < a.chunk_count; ++i) {
    const IngressChunk c = a.chunks[i];
    const unsigned d = unsigned(digit >> c.digit_shift) & unsigned(c.digit_mask);
    if (d != 0) {
      const unsigned col = unsigned(c.col_start) + d - 1u;
      const uint64_t bit = 1ULL << (col & 63u);
      const unsigned word = col >> 6;
      if (word == 0) {
        w0 |= bit;
      } else if (word == 1) {
        w1 |= bit;
      } else if (word == 2) {
        w2 |= bit;
      } else {
        w3 |= bit;
      }
    }
  }
  uint64_t* out = a.dst + idx * 4;
  out[0] = w0;
  out[1] = w1;
  out[2] = w2;
  out[3] = w3;
}

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_fill_row(const __grid_constant__ IngressFillArgs a) {
  const uint64_t first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t idx = first; idx < a.count; idx += stride) {
    uint64_t* out = a.dst + idx * 4;
    out[0] = a.row[0];
    out[1] = a.row[1];
    out[2] = a.row[2];
    out[3] = a.row[3];
  }
}

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_overlay_rect(const __grid_constant__ IngressOverlayArgs a) {
  const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= a.count) return;
  uint64_t* out = a.dst + idx * 4;
  if (a.width <= 64u) {
    const unsigned word = a.column >> 6;
    const unsigned bit_off = a.column & 63u;
    const unsigned rows_per_word = 64u / a.width;
    const uint64_t packed = a.src[idx / rows_per_word];
    const unsigned slot = unsigned(idx % rows_per_word);
    const uint64_t mask = a.width == 64u ? ~0ULL : ((1ULL << a.width) - 1ULL);
    const uint64_t bits = (packed >> (slot * a.width)) & mask;
    if (bits != 0) out[word] |= bits << bit_off;
  } else if (a.width == 128u) {
    const unsigned word = a.column >> 6;
    const uint64_t v0 = a.src[idx * 2];
    const uint64_t v1 = a.src[idx * 2 + 1];
    if (v0 != 0) out[word] |= v0;
    if (v1 != 0) out[word + 1] |= v1;
  } else {
    const uint64_t v0 = a.src[idx * 4];
    const uint64_t v1 = a.src[idx * 4 + 1];
    const uint64_t v2 = a.src[idx * 4 + 2];
    const uint64_t v3 = a.src[idx * 4 + 3];
    if (v0 != 0) out[0] |= v0;
    if (v1 != 0) out[1] |= v1;
    if (v2 != 0) out[2] |= v2;
    if (v3 != 0) out[3] |= v3;
  }
}

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_expand_tile_packed(const __grid_constant__ IngressExpandPackedArgs a) {
  __shared__ uint32_t s_cnt[3][8];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned warp = tid >> 5;
  const uint64_t base = uint64_t(blockIdx.x) * kThreads;
  if (base >= a.count) return;
  const uint64_t rem = a.count - base;
  const unsigned rows = rem < kThreads ? unsigned(rem) : kThreads;
  const uint32_t* p = a.packed + a.packed[blockIdx.x];
  const uint32_t* m_ram = p + rows;
  const uint32_t* m_lo = m_ram + 8;
  const uint32_t* m_hi = m_lo + 8;
  const uint32_t rm = m_ram[warp];
  const uint32_t lm = m_lo[warp];
  const uint32_t hm = m_hi[warp];
  if (lane == 0) {
    s_cnt[0][warp] = unsigned(__popc(rm));
    s_cnt[1][warp] = unsigned(__popc(lm));
    s_cnt[2][warp] = unsigned(__popc(hm));
  }
  __syncthreads();
  unsigned base_ram = 0, tot_ram = 0;
  unsigned base_lo = 0, tot_lo = 0;
  unsigned base_hi = 0;
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    if (w < warp) {
      base_ram += s_cnt[0][w];
      base_lo += s_cnt[1][w];
      base_hi += s_cnt[2][w];
    }
    tot_ram += s_cnt[0][w];
    tot_lo += s_cnt[1][w];
  }
  if (tid >= rows) return;
  const unsigned below = (1u << lane) - 1u;
  const uint32_t* vals_ram = m_hi + 8;
  const uint32_t* vals_lo = vals_ram + tot_ram;
  const uint32_t* vals_hi = vals_lo + tot_lo;
  const uint32_t non_ram = p[tid];
  const uint32_t ram_val =
      (rm & (1u << lane)) ? vals_ram[base_ram + unsigned(__popc(rm & below))] : 0u;
  const uint32_t inc_lo =
      (lm & (1u << lane)) ? vals_lo[base_lo + unsigned(__popc(lm & below))] : 0u;
  const uint32_t inc_hi =
      (hm & (1u << lane)) ? vals_hi[base_hi + unsigned(__popc(hm & below))] : 0u;

  const uint64_t lo_mask = a.ram_shift == 0 ? 0ULL : ((1ULL << a.ram_shift) - 1ULL);
  const uint64_t digit = (uint64_t(non_ram) & lo_mask) |
                         ((uint64_t(non_ram) & ~lo_mask) << a.ram_bits) |
                         (uint64_t(ram_val) << a.ram_shift);
  uint64_t w0 = 0;
  uint64_t w1 = 0;
  uint64_t w2 = 0;
  uint64_t w3 = 0;
  if (a.sheet == 0) {
    w0 = uint64_t(inc_lo) | (uint64_t(inc_hi) << 32);
    const unsigned pos = unsigned(digit >> a.pos_shift) & 63u;
    const unsigned pos_lo = pos & 7u;
    const unsigned pos_hi = pos >> 3;
    if ((digit >> a.should_branch_shift) & 1ULL) w1 |= 1ULL;
    if ((digit >> a.jalr_low_bit_shift) & 1ULL) w1 |= 1ULL << 1;
    if (pos_lo != 0) w1 |= 1ULL << (pos_lo + 1);
    if (pos_hi != 0) w1 |= 1ULL << (pos_hi + 8);
    if ((digit >> a.keys_differ_shift) & 1ULL) w1 |= 1ULL << 16;
  }
  for (unsigned i = 0; i < a.chunk_count; ++i) {
    const IngressChunk c = a.chunks[i];
    const unsigned d = unsigned(digit >> c.digit_shift) & unsigned(c.digit_mask);
    if (d != 0) {
      const unsigned col = unsigned(c.col_start) + d - 1u;
      const uint64_t bit = 1ULL << (col & 63u);
      const unsigned word = col >> 6;
      if (word == 0) {
        w0 |= bit;
      } else if (word == 1) {
        w1 |= bit;
      } else if (word == 2) {
        w2 |= bit;
      } else {
        w3 |= bit;
      }
    }
  }
  uint64_t* out = a.dst + (base + tid) * 4;
  out[0] = w0;
  out[1] = w1;
  out[2] = w2;
  out[3] = w3;
}

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_overlay_sparse(const __grid_constant__ IngressOverlaySparseArgs a) {
  __shared__ uint32_t s_cnt[8][8];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned warp = tid >> 5;
  if (blockIdx.x >= a.active_blocks) return;
  unsigned words[4];
  unsigned k = 0;
#pragma unroll
  for (unsigned w = 0; w < 4; ++w) {
    if ((a.word_mask >> w) & 1u) words[k++] = w;
  }
  const uint32_t* p = a.packed + a.packed[blockIdx.x];
  const uint64_t row = uint64_t(p[0]) * kThreads + tid;
  const uint32_t* lo_masks = p + 1;
  const uint32_t* hi_masks = lo_masks + 8 * k;
  uint32_t lm[4], hm[4];
  for (unsigned j = 0; j < k; ++j) {
    lm[j] = lo_masks[8 * j + warp];
    hm[j] = hi_masks[8 * j + warp];
    if (lane == 0) {
      s_cnt[2 * j][warp] = unsigned(__popc(lm[j]));
      s_cnt[2 * j + 1][warp] = unsigned(__popc(hm[j]));
    }
  }
  __syncthreads();
  if (row >= a.count) return;
  const unsigned below = (1u << lane) - 1u;
  const uint32_t* vals = hi_masks + 8 * k;
  uint64_t* out = a.dst + row * 4;
  for (unsigned j = 0; j < k; ++j) {
    unsigned base_lo = 0, tot_lo = 0;
    unsigned base_hi = 0, tot_hi = 0;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < warp) {
        base_lo += s_cnt[2 * j][w];
        base_hi += s_cnt[2 * j + 1][w];
      }
      tot_lo += s_cnt[2 * j][w];
      tot_hi += s_cnt[2 * j + 1][w];
    }
    const uint32_t lo_val =
        (lm[j] & (1u << lane)) ? vals[base_lo + unsigned(__popc(lm[j] & below))] : 0u;
    vals += tot_lo;
    const uint32_t hi_val =
        (hm[j] & (1u << lane)) ? vals[base_hi + unsigned(__popc(hm[j] & below))] : 0u;
    vals += tot_hi;
    const uint64_t v = uint64_t(lo_val) | (uint64_t(hi_val) << 32);
    if (v != 0) out[words[j]] |= v;
  }
}

}  // namespace

extern "C" int bjg_ingress_expand_tile(const IngressExpandArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr || args->digits == nullptr ||
      (args->sheet == 0 && args->inc == nullptr) || args->sheet > 1 ||
      args->chunk_count > kMaxIngressChunks) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t blocks = (args->count + kThreads - 1) / kThreads;
  if (blocks == 0 || blocks > 0x7fffffffULL) return int(cudaErrorInvalidValue);
  binary_jolt_ingress_expand_tile<<<unsigned(blocks), kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_ingress_fill_row(const IngressFillArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t needed = (args->count + kThreads - 1) / kThreads;
  const unsigned blocks = unsigned(needed < kMaxFillBlocks ? needed : kMaxFillBlocks);
  binary_jolt_ingress_fill_row<<<blocks, kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_ingress_overlay_rect(const IngressOverlayArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr || args->src == nullptr ||
      args->width == 0 || args->width > 256u || (args->width & (args->width - 1u)) != 0 ||
      args->column >= 256u || (args->column & (args->width - 1u)) != 0) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t blocks = (args->count + kThreads - 1) / kThreads;
  if (blocks == 0 || blocks > 0x7fffffffULL) return int(cudaErrorInvalidValue);
  binary_jolt_ingress_overlay_rect<<<unsigned(blocks), kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_ingress_expand_tile_packed(const IngressExpandPackedArgs* args,
                                              cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr || args->packed == nullptr ||
      args->sheet > 1 || args->chunk_count > kMaxIngressChunks || args->ram_bits > 32 ||
      unsigned(args->ram_shift) + unsigned(args->ram_bits) > 64u) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t blocks = (args->count + kThreads - 1) / kThreads;
  if (blocks == 0 || blocks > 0x7fffffffULL) return int(cudaErrorInvalidValue);
  binary_jolt_ingress_expand_tile_packed<<<unsigned(blocks), kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_ingress_overlay_sparse(const IngressOverlaySparseArgs* args,
                                          cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr || args->packed == nullptr ||
      args->active_blocks == 0 || args->active_blocks > 0x7fffffffu || args->word_mask == 0 ||
      args->word_mask > 15u) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_ingress_overlay_sparse<<<args->active_blocks, kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
