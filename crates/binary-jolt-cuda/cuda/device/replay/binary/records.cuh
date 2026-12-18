#pragma once
#include "f128.cuh"

#ifdef __CUDACC__
#define BJC_BINARY_RECORD_INLINE __host__ __device__ __forceinline__
#else
#define BJC_BINARY_RECORD_INLINE inline
#endif

namespace bjc_binary_records {

struct Args {
  uint64_t digits, modes, counts, operands[6], records, groups, bits, recipe;
  uint64_t cycles, mode_rows, tiles, live, capacity, stride, full_rows, recipe_words;
  uint64_t index_mask, record_words;
  uint32_t index_shift, blocks, phase, kind;
};
static_assert(sizeof(Args) == 200, "binary record launch layout");

enum Phase : uint32_t { Count, Prefix, Pack, Place };
constexpr uint64_t Tile = 256;
constexpr unsigned GfMultiply = 1;
constexpr uint64_t Invalid = uint64_t(1) << 63;

BJC_BINARY_RECORD_INLINE uint64_t* bank(uint64_t address) {
  return reinterpret_cast<uint64_t*>(address);
}

BJC_BINARY_RECORD_INLINE uint64_t row(const Args& a, uint64_t cycle) {
  return (bank(a.digits)[cycle] >> a.index_shift) & a.index_mask;
}

BJC_BINARY_RECORD_INLINE uint64_t mode(const Args& a, uint64_t index) {
  return index < a.mode_rows ? bank(a.modes)[index] : 0;
}

BJC_BINARY_RECORD_INLINE uint64_t count_tile(const Args& a, uint64_t tile) {
  uint64_t count = 0;
  for (uint64_t cycle = tile * Tile; cycle < a.cycles && cycle < (tile + 1) * Tile; ++cycle) {
    const auto index = row(a, cycle);
    if (index >= a.mode_rows) return Invalid;
    if ((mode(a, index) & 0xff) == a.kind) ++count;
  }
  return count;
}

BJC_BINARY_RECORD_INLINE void prefix(const Args& a) {
  auto* counts = bank(a.counts);
  uint64_t total = 0, invalid = 0;
  for (uint64_t tile = 0; tile < a.tiles; ++tile) {
    const auto count = counts[tile + 2];
    counts[tile + 2] = total;
    total += count & ~Invalid;
    invalid |= count & Invalid;
  }
  counts[0] = total;
  counts[1] = invalid;
}

BJC_BINARY_RECORD_INLINE void pack_tile(const Args& a, uint64_t tile) {
  uint64_t record = bank(a.counts)[tile + 2];
  for (uint64_t cycle = tile * Tile; cycle < a.cycles && cycle < (tile + 1) * Tile; ++cycle) {
    const auto info = mode(a, row(a, cycle));
    if ((info & 0xff) != a.kind || record >= a.live) continue;
    auto* out = bank(a.records) + record++ * a.record_words;
    out[0] = cycle;
    out[1] = (info >> 8) & 3;
    if (a.kind == GfMultiply) {
      const auto left = (info >> 10) & 3, right = (info >> 12) & 3, extra = (info >> 14) & 3;
      const bjc::F128 x{bank(a.operands[left])[cycle], bank(a.operands[3 + left])[cycle]};
      const bjc::F128 y{bank(a.operands[right])[cycle], bank(a.operands[3 + right])[cycle]};
      const auto product = bjc::f128_mul(x, y);
      out[2] = x.lo; out[3] = x.hi;
      out[4] = y.lo; out[5] = y.hi;
      out[6] = product.lo; out[7] = product.hi;
      out[8] = bank(a.operands[3 + extra])[cycle];
    } else {
      const bjc::F128 x{bank(a.operands[0])[cycle], 0};
      const bjc::F128 y{bank(a.operands[1])[cycle], 0};
      // Degree at most 126, so field multiplication does not reduce this product.
      const auto product = bjc::f128_mul(x, y);
      out[2] = x.lo; out[3] = y.lo;
      out[4] = product.lo; out[5] = product.hi;
    }
  }
}

// The recipe contains the aux-group base, stored first digit, pointer chunk count,
// scatter run count, word limb destinations, flag columns, chunks, then runs.
constexpr unsigned RecipeHeader = 4;
constexpr unsigned Flags = 3;
constexpr unsigned CompactLimbs = 1;
constexpr unsigned ChunkWords = 3;
constexpr unsigned RunWords = 7;
constexpr uint64_t Hole = ~uint64_t(0);

BJC_BINARY_RECORD_INLINE void indicators(const uint64_t* recipe, uint64_t chunk_offset,
    uint64_t cycle, uint64_t* aux) {
  auto* chunk = recipe + chunk_offset;
  for (uint64_t i = 0; i < recipe[2]; ++i, chunk += ChunkWords) {
    const auto digit = (cycle >> chunk[0]) & chunk[1];
    if (digit < recipe[1]) continue;
    const uint64_t column = chunk[2] + digit - recipe[1];
    aux[column / 64] |= uint64_t(1) << (column % 64);
  }
}

BJC_BINARY_RECORD_INLINE void encode(const Args& a, uint64_t call) {
  auto* group = bank(a.groups) + call * a.stride;
  for (uint64_t i = 0; i < a.stride; ++i) group[i] = 0;
  const auto* recipe = bank(a.recipe);
  const auto limbs = a.record_words - 2;
  auto* aux = group + recipe[0];
  uint64_t cycle = 0;
  if (call < a.live) {
    const auto* in = bank(a.records) + call * a.record_words;
    cycle = in[0];
    for (unsigned limb = 0; limb < limbs; ++limb)
      group[recipe[RecipeHeader + limb]] = in[2 + limb];
    const auto flag = recipe[RecipeHeader + limbs + in[1]];
    aux[flag / 64] |= uint64_t(1) << (flag % 64);
  }
  indicators(recipe, RecipeHeader + limbs + Flags, cycle, aux);
}

BJC_BINARY_RECORD_INLINE uint64_t low_mask(unsigned bits) {
  return ~uint64_t(0) >> (64 - bits);
}

template <typename Store>
#ifdef __CUDACC__
__device__ __forceinline__
#else
inline
#endif
void scatter_run(const uint64_t* run, const uint64_t* group, uint64_t call, Store&& store) {
  // Each physical rectangle uses ranks relative to its own span.
  const auto span = run[1] >> 32;
  call -= run[0] >> 32;
  if (span && call >= span) return;
  unsigned count = unsigned(run[0]);
  uint64_t local = call * uint32_t(run[1]) + run[2];
  const auto source = run[3];
  const auto rect_mask = (uint64_t(1) << run[6]) - 1;
  unsigned source_bit = unsigned(source % 64);
  uint64_t word = source == Hole ? 0 : group[source / 64] >> source_bit;
  while (count) {
    const auto col = run[4] + (local & rect_mask);
    const auto row = run[5] + (local >> run[6]);
    const unsigned shift = unsigned(col % 64);
    unsigned take = count < 64 - shift ? count : 64 - shift;
    const unsigned rect_remaining = unsigned(rect_mask + 1 - (local & rect_mask));
    take = take < rect_remaining ? take : rect_remaining;
    const uint64_t mask = low_mask(take);
    store(row * 4 + col / 64, mask << shift, (word & mask) << shift);
    word = take == 64 ? 0 : word >> take;
    count -= take;
    local += take;
  }
}

template <typename Store>
#ifdef __CUDACC__
__device__ __forceinline__
#else
inline
#endif
void scatter(const Args& a, uint64_t call, Store store) {
  const auto* recipe = bank(a.recipe);
  const auto limbs = a.record_words - 2;
  auto* run = recipe + RecipeHeader + limbs + Flags + recipe[2] * ChunkWords;
  const auto* group = bank(a.groups) + call * a.stride;
  for (uint64_t i = 0; i < recipe[3]; ++i, run += RunWords) {
    scatter_run(run, group, call, store);
  }
}

struct Family {
  uint64_t offset, stride, live, capacity;
};

struct Scatter {
  uint64_t directory, compact, inc_hi, lows[3], inc, digits, modes;
  uint64_t cycles, recipe, bits, status, receipt, generation, output_words, class_offsets;
  Family families[2];
  uint32_t mode_rows, pitch;
};
static_assert(sizeof(Scatter) == 208, "binary compact launch ABI");

enum class Error : uint32_t { Directory = 1u << 20, Transition = 1u << 21, Contribution = 1u << 22 };

BJC_BINARY_RECORD_INLINE unsigned population(uint32_t bits) {
#ifdef __CUDA_ARCH__
  return __popc(bits);
#else
  return __builtin_popcount(bits);
#endif
}

// Maps class-local rank into the shared dyadic-tiled rank domain (largest
// power-of-two tile first, ties broken by class 0, 1, 2).
BJC_BINARY_RECORD_INLINE uint64_t dyadic_rank(
    const uint32_t* totals, unsigned flavour, uint64_t local) {
  const uint32_t diff = uint32_t(local) ^ totals[flavour];
#ifdef __CUDA_ARCH__
  const unsigned b = 31u - unsigned(__clz(int(diff)));
#else
  const unsigned b = 31u - unsigned(__builtin_clz(diff));
#endif
  const uint64_t high_mask = b == 31u ? 0 : (~uint64_t(0) << (b + 1));
  const uint64_t bit = uint64_t(1) << b;
  const uint64_t global_start =
      (uint64_t(totals[0]) & high_mask) + (uint64_t(totals[1]) & high_mask)
      + (uint64_t(totals[2]) & high_mask)
      + (flavour > 0 ? (uint64_t(totals[0]) & bit) : 0)
      + (flavour > 1 ? (uint64_t(totals[1]) & bit) : 0);
  return global_start + (local & (bit - 1));
}

BJC_BINARY_RECORD_INLINE void reject(const Scatter& a, Error error) {
  auto* status = reinterpret_cast<uint32_t*>(a.status);
#ifdef __CUDA_ARCH__
  atomicOr(status, uint32_t(error));
#else
  *status |= uint32_t(error);
#endif
}

BJC_BINARY_RECORD_INLINE unsigned slot_value(uint64_t word, unsigned slot) {
  return uint32_t(word >> (32 * slot));
}

BJC_BINARY_RECORD_INLINE bool check_tile(const Scatter& a, uint64_t tile, uint64_t masks,
    uint64_t bases) {
  if ((masks & (masks >> 32) & 0xffffffffu) != 0 || (tile == 0 && bases != 0)) return false;
  const auto remaining = a.cycles - 32 * tile;
  const bool last = remaining <= 32;
  const auto next = last ? 0 : bank(a.directory)[2 * tile + 3];
  for (unsigned slot = 0; slot < 2; ++slot) {
    const auto bits = slot_value(masks, slot);
    const uint64_t base = slot_value(bases, slot);
    const uint64_t end = base + population(bits);
    if (remaining < 32 && (bits >> remaining) != 0) return false;
    if (end > a.families[slot].live ||
        end != (last ? a.families[slot].live : slot_value(next, slot))) return false;
  }
  return true;
}

BJC_BINARY_RECORD_INLINE bool gather(const Scatter& a, unsigned slot, uint64_t rank,
    uint64_t cycle, uint64_t* group) {
  const auto& family = a.families[slot];
  const auto* recipe = bank(a.recipe) + family.offset;
  const auto* word = recipe + RecipeHeader;
  for (unsigned j = 0; j < family.stride; ++j) group[j] = 0;
  auto* aux = group + recipe[0];
  indicators(recipe, RecipeHeader + CompactLimbs, cycle, aux);
  if (rank >= family.live) return true;

  const auto index = reinterpret_cast<const uint32_t*>(a.digits)[cycle];
  if (index >= a.mode_rows) return false;
  const auto info = bank(a.modes)[index];
  const unsigned flavour = (info >> 8) & 3;
  if (flavour >= Flags) return false;
  const auto r = bank(a.lows[0])[cycle];
  const auto s = bank(a.lows[1])[cycle];
  const auto d = bank(a.lows[2])[cycle];
  const auto post = d ^ bank(a.inc)[cycle];
  if (slot == 1) {
    if (info != (4u | (flavour << 8))) return false;
    const auto lo = bjc::clmad_lo(r, s);
    const auto hi = bjc::clmad_hi(r, s);
    group[word[0]] = flavour == 0 ? hi : flavour == 1 ? lo : (lo & (~uint64_t(0) >> 1));
    return post == (flavour == 0 ? lo : flavour == 1 ? hi : (lo >> 63) | (hi << 1));
  }

  const bool horner = flavour == 2;
  const unsigned permutation = horner ? ((2u << 10) | (1u << 14)) : ((1u << 12) | (2u << 14));
  if (info != (GfMultiply | (flavour << 8) | permutation)) return false;
  const auto* plane = bank(a.compact) + rank;
  const auto g = family.live;
  const auto sh = plane[g], dh = plane[2 * g];
  const auto lo = plane[3 * g], hi = plane[4 * g];
  const auto add = horner ? s : flavour == 1 ? d : 0;
  const auto add_hi = horner ? sh : flavour == 1 ? dh : 0;
  const auto inc_hi = dh ^ hi ^ add_hi;
  group[word[0]] = inc_hi;
  return (lo ^ add) == post && inc_hi == bank(a.inc_hi)[rank];
}

BJC_BINARY_RECORD_INLINE void seal(const Scatter& a) {
  auto* receipt = bank(a.receipt);
  receipt[0] = a.generation;
  receipt[1] = *reinterpret_cast<const uint32_t*>(a.status);
}

#ifdef __CUDACC__
constexpr unsigned Threads = 128;
constexpr unsigned CompactScanThreads = 1024;

__global__ void count_tile_classes(Scatter a) {
  auto* status = reinterpret_cast<uint32_t*>(a.status);
  if (__shfl_sync(0xffffffffu, (threadIdx.x & 31) ? 0u : atomicAdd(status, 0u), 0)) return;
  const unsigned lane = threadIdx.x & 31;
  const uint64_t warp = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x / 32;
  const uint64_t tiles = (a.cycles + 31) / 32;
  const auto* dir = bank(a.directory);
  auto* counts = reinterpret_cast<uint32_t*>(a.class_offsets);
  for (uint64_t tile = warp; tile < tiles; tile += step) {
    const auto masks = dir[2 * tile], bases = dir[2 * tile + 1];
    if (!check_tile(a, tile, masks, bases)) {
      if (!lane) reject(a, Error::Directory);
      continue;
    }
    for (unsigned slot = 0; slot < 2; ++slot) {
      const uint32_t mask = slot_value(masks, slot);
      unsigned flavour = Flags;
      bool ok = true;
      if ((mask >> lane) & 1) {
        const uint64_t cycle = 32 * tile + lane;
        const auto index = reinterpret_cast<const uint32_t*>(a.digits)[cycle];
        if (index >= a.mode_rows) {
          ok = false;
        } else {
          flavour = unsigned((bank(a.modes)[index] >> 8) & 3);
          if (flavour >= Flags) ok = false;
        }
      }
      if (!__all_sync(0xffffffffu, ok)) {
        if (!lane) reject(a, Error::Transition);
        continue;
      }
      const uint32_t c0 = population(__ballot_sync(0xffffffffu, flavour == 0));
      const uint32_t c1 = population(__ballot_sync(0xffffffffu, flavour == 1));
      const uint32_t c2 = population(__ballot_sync(0xffffffffu, flavour == 2));
      if (!lane) {
        counts[6 * tile + 3 * slot + 0] = c0;
        counts[6 * tile + 3 * slot + 1] = c1;
        counts[6 * tile + 3 * slot + 2] = c2;
      }
    }
  }
}

__global__ void __launch_bounds__(CompactScanThreads) scan_tile_classes(Scatter a) {
  auto* status = reinterpret_cast<uint32_t*>(a.status);
  if (__shfl_sync(0xffffffffu, (threadIdx.x & 31) ? 0u : atomicAdd(status, 0u), 0)) return;
  __shared__ uint32_t warp_totals[6][CompactScanThreads / 32];
  const unsigned thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
  auto* counts = reinterpret_cast<uint32_t*>(a.class_offsets);
  const uint64_t tiles = (a.cycles + 31) / 32;
  const uint64_t run = (tiles + CompactScanThreads - 1) / CompactScanThreads;
  const uint64_t begin = uint64_t(thread) * run < tiles ? uint64_t(thread) * run : tiles;
  const uint64_t end = tiles - begin < run ? tiles : begin + run;
  uint32_t sum[6]{};
  for (uint64_t tile = begin; tile < end; ++tile) {
    for (unsigned k = 0; k < 6; ++k) sum[k] += counts[6 * tile + k];
  }
  uint32_t inclusive[6];
  for (unsigned k = 0; k < 6; ++k) {
    uint32_t value = sum[k];
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
      const uint32_t earlier = __shfl_up_sync(0xffffffffu, value, offset);
      if (lane >= offset) value += earlier;
    }
    inclusive[k] = value;
    if (lane == 31) warp_totals[k][warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    for (unsigned k = 0; k < 6; ++k) {
      const uint32_t total = warp_totals[k][lane];
      uint32_t scanned = total;
      for (unsigned offset = 1; offset < 32; offset <<= 1) {
        const uint32_t earlier = __shfl_up_sync(0xffffffffu, scanned, offset);
        if (lane >= offset) scanned += earlier;
      }
      warp_totals[k][lane] = scanned - total;
    }
  }
  __syncthreads();
  uint32_t base[6];
  for (unsigned k = 0; k < 6; ++k) base[k] = warp_totals[k][warp] + inclusive[k] - sum[k];
  for (uint64_t tile = begin; tile < end; ++tile) {
    for (unsigned k = 0; k < 6; ++k) {
      const uint32_t c = counts[6 * tile + k];
      counts[6 * tile + k] = base[k];
      base[k] += c;
    }
  }
  if (thread != CompactScanThreads - 1) return;
  for (unsigned k = 0; k < 6; ++k) counts[6 * tiles + k] = base[k];
  if (uint64_t(base[0]) + base[1] + base[2] != a.families[0].live ||
      uint64_t(base[3]) + base[4] + base[5] != a.families[1].live) {
    reject(a, Error::Directory);
  }
}

// Each warp compacts a mask into consecutive shared records, then distributes
// contiguous placement runs. The joint writer can consume the same masked runs.
template <typename Store>
__device__ __forceinline__ void contribute(const Scatter& a, unsigned slot, uint32_t mask,
    uint64_t base, uint64_t first, bool pad, const uint32_t* class_base,
    const uint32_t* totals, uint64_t* scratch, uint64_t* ranks, Store& store) {
  if (!mask) return;
  const unsigned lane = threadIdx.x & 31;
  const auto* recipe = bank(a.recipe) + a.families[slot].offset;
  bool valid = true;
  if (pad) {
    if ((mask >> lane) & 1) {
      const auto local = population(mask & ((1u << lane) - 1));
      ranks[local] = base + local;
      valid = gather(a, slot, base + local, 0, scratch + local * a.pitch);
    }
  } else {
    unsigned flavour = Flags;
    if ((mask >> lane) & 1) {
      const auto index = reinterpret_cast<const uint32_t*>(a.digits)[first + lane];
      if (index < a.mode_rows) flavour = unsigned((bank(a.modes)[index] >> 8) & 3);
    }
    const uint32_t m0 = __ballot_sync(0xffffffffu, flavour == 0);
    const uint32_t m1 = __ballot_sync(0xffffffffu, flavour == 1);
    const uint32_t m2 = __ballot_sync(0xffffffffu, flavour == 2);
    if ((mask >> lane) & 1) {
      const uint32_t before = (1u << lane) - 1;
      const auto local = population(mask & before);
      const uint32_t class_mask = flavour == 0 ? m0 : flavour == 1 ? m1 : m2;
      const uint64_t class_local =
          flavour < Flags ? uint64_t(class_base[flavour]) + population(class_mask & before) : 0;
      if (flavour >= Flags || class_local >= totals[flavour]) {
        valid = false;
      } else {
        ranks[local] = dyadic_rank(totals, flavour, class_local);
        valid = gather(a, slot, base + local, first + lane, scratch + local * a.pitch);
      }
    }
  }
  if (!__all_sync(0xffffffffu, valid)) {
    if (!lane) reject(a, Error::Transition);
    __syncwarp();
    return;
  }
  __syncwarp();
  const unsigned runs = recipe[3];
  const auto* table = recipe + RecipeHeader + CompactLimbs + recipe[2] * ChunkWords;
  for (unsigned i = lane; i < population(mask) * runs; i += 32) {
    const auto local = i / runs;
    scatter_run(table + (i % runs) * RunWords, scratch + local * a.pitch, ranks[local], store);
  }
  __syncwarp();
}

struct IsolatedWriter {
  unsigned long long* bits;

  __device__ explicit IsolatedWriter(const Scatter& a)
      : bits(reinterpret_cast<unsigned long long*>(a.bits)) {}
  __device__ void finish(const Scatter&, unsigned) const {}

  __device__ void operator()(uint64_t word, uint64_t mask, uint64_t value) const {
    if (mask == ~uint64_t(0)) {
      bits[word] = value;
    } else {
      atomicAnd(bits + word, static_cast<unsigned long long>(~mask));
      if (value) atomicOr(bits + word, static_cast<unsigned long long>(value));
    }
  }
};

// The exclusive S clock ends at the checked contribution. Keep every run
// observable with one digest per warp instead of executing the joint store.
struct AuditWriter {
  uint64_t words, digest = 0;
  bool valid = true;

  __device__ explicit AuditWriter(const Scatter& a) : words(a.output_words) {}

  __device__ void operator()(uint64_t word, uint64_t mask, uint64_t value) {
    valid &= word < words && !(value & ~mask);
    digest = ((digest << 7) | (digest >> 57)) ^ word ^ mask ^ value;
  }

  __device__ void finish(const Scatter& a, unsigned warp) {
    const bool ok = __all_sync(0xffffffffu, valid && warp < words);
    for (unsigned offset = 16; offset; offset >>= 1)
      digest ^= __shfl_down_sync(0xffffffffu, digest, offset);
    if (!(threadIdx.x & 31)) {
      if (ok) bank(a.bits)[warp] = digest;
      else reject(a, Error::Contribution);
    }
  }
};

template <typename Store>
__global__ void scatter_tiles(Scatter a) {
  auto* status = reinterpret_cast<uint32_t*>(a.status);
  if (__shfl_sync(0xffffffffu, (threadIdx.x & 31) ? 0u : atomicAdd(status, 0u), 0)) return;
  extern __shared__ uint64_t shared[];
  auto* scratch = shared + (threadIdx.x / 32) * 32 * (a.pitch + 1);
  auto* ranks = scratch + 32 * a.pitch;
  const auto warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const auto step = gridDim.x * blockDim.x / 32;
  const uint64_t tiles = (a.cycles + 31) / 32;
  const auto* dir = bank(a.directory);
  const auto* class_offsets = reinterpret_cast<const uint32_t*>(a.class_offsets);
  const auto* totals = class_offsets + 6 * tiles;
  Store store{a};
  for (uint64_t tile = warp; tile < tiles; tile += step) {
    const auto masks = dir[2 * tile], bases = dir[2 * tile + 1];
    if (!check_tile(a, tile, masks, bases)) {
      if (!(threadIdx.x & 31)) reject(a, Error::Directory);
      continue;
    }
    for (unsigned slot = 0; slot < 2; ++slot)
      contribute(a, slot, slot_value(masks, slot), slot_value(bases, slot), 32 * tile, false,
          class_offsets + 6 * tile + 3 * slot, totals + 3 * slot, scratch, ranks, store);
  }
  for (unsigned slot = 0; slot < 2; ++slot) {
    const auto& family = a.families[slot];
    for (auto base = family.live + 32 * warp; base < family.capacity; base += 32 * step) {
      const auto left = family.capacity - base;
      const uint32_t mask = left >= 32 ? 0xffffffffu : (1u << left) - 1;
      contribute(a, slot, mask, base, 0, true, nullptr, nullptr, scratch, ranks, store);
    }
  }
  store.finish(a, warp);
}

__global__ void seal_scatter(Scatter a) {
  seal(a);
}

extern "C" int binary_jolt_launch_compact_scatter(unsigned ordinal, uint64_t stream,
    const Scatter* args, unsigned blocks, unsigned phase, unsigned audit) {
  const auto status = cudaSetDevice(ordinal);
  if (status != cudaSuccess) return int(status);
  const auto queue = reinterpret_cast<cudaStream_t>(stream);
  if (phase == 0) {
    count_tile_classes<<<blocks, Threads, 0, queue>>>(*args);
  } else if (phase == 1) {
    scan_tile_classes<<<1, CompactScanThreads, 0, queue>>>(*args);
  } else if (phase == 2) {
    const auto bytes = Threads * (args->pitch + 1) * sizeof(uint64_t);
    if (audit) scatter_tiles<AuditWriter><<<blocks, Threads, bytes, queue>>>(*args);
    else scatter_tiles<IsolatedWriter><<<blocks, Threads, bytes, queue>>>(*args);
  } else if (phase == 3) {
    seal_scatter<<<1, 1, 0, queue>>>(*args);
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
#else
extern "C" void binary_jolt_host_compact_scatter(const Scatter* args) {
  const auto& a = *args;
  const auto* dir = bank(a.directory);
  auto* bits = bank(a.bits);
  const uint64_t tiles = (a.cycles + 31) / 32;
  uint32_t totals[2][3]{};
  for (uint64_t tile = 0; tile < tiles; ++tile) {
    const auto masks = dir[2 * tile], bases = dir[2 * tile + 1];
    if (!check_tile(a, tile, masks, bases)) {
      reject(a, Error::Directory);
      seal(a);
      return;
    }
    for (unsigned slot = 0; slot < 2; ++slot) {
      auto mask = slot_value(masks, slot);
      while (mask) {
        const uint64_t cycle = tile * 32 + unsigned(__builtin_ctz(mask));
        const auto index = reinterpret_cast<const uint32_t*>(a.digits)[cycle];
        if (index >= a.mode_rows) {
          reject(a, Error::Transition);
          seal(a);
          return;
        }
        const unsigned flavour = unsigned((bank(a.modes)[index] >> 8) & 3);
        if (flavour >= Flags) {
          reject(a, Error::Transition);
          seal(a);
          return;
        }
        ++totals[slot][flavour];
        mask &= mask - 1;
      }
    }
  }
  for (unsigned slot = 0; slot < 2; ++slot) {
    if (uint64_t(totals[slot][0]) + totals[slot][1] + totals[slot][2] != a.families[slot].live) {
      reject(a, Error::Directory);
      seal(a);
      return;
    }
  }
  const auto emit = [&](unsigned slot, uint64_t chron_rank, uint64_t target_rank, uint64_t cycle) {
    uint64_t group[23];
    if (!gather(a, slot, chron_rank, cycle, group)) {
      reject(a, Error::Transition);
      return;
    }
    const auto* recipe = bank(a.recipe) + a.families[slot].offset;
    const auto* table = recipe + RecipeHeader + CompactLimbs + recipe[2] * ChunkWords;
    for (unsigned i = 0; i < recipe[3]; ++i)
      scatter_run(table + i * RunWords, group, target_rank, [bits](uint64_t word, uint64_t mask,
          uint64_t value) { bits[word] = (bits[word] & ~mask) | value; });
  };
  uint32_t local[2][3]{};
  for (uint64_t tile = 0; tile < tiles; ++tile) {
    const auto masks = dir[2 * tile], bases = dir[2 * tile + 1];
    for (unsigned slot = 0; slot < 2; ++slot) {
      auto mask = slot_value(masks, slot);
      uint64_t rank = slot_value(bases, slot);
      while (mask) {
        const uint64_t cycle = tile * 32 + unsigned(__builtin_ctz(mask));
        const auto index = reinterpret_cast<const uint32_t*>(a.digits)[cycle];
        const unsigned flavour = unsigned((bank(a.modes)[index] >> 8) & 3);
        const uint64_t target = dyadic_rank(totals[slot], flavour, local[slot][flavour]++);
        emit(slot, rank++, target, cycle);
        mask &= mask - 1;
      }
    }
  }
  for (unsigned slot = 0; slot < 2; ++slot) {
    const auto& family = a.families[slot];
    for (uint64_t rank = family.live; rank < family.capacity; ++rank) emit(slot, rank, rank, 0);
  }
  seal(a);
}
#endif
}  // namespace bjc_binary_records

#undef BJC_BINARY_RECORD_INLINE
