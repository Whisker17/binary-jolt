// Grouped RAM history. Each phase sorts the chronological slots from scratch.
// A checkpoint block never crosses a high-address group and has <=4096 rows.
#include "f128.cuh"
#include "reduce.cuh"
#include "preload.cuh"
#include "../device/launch.cuh"
#include "../device/ram/wire.cuh"
#include <cooperative_groups.h>

#include <cstdint>
#include <cuda_runtime.h>
namespace bjg {
#include "../device/ram/history.cuh"
#include "../device/ram/cooperative.cuh"
}  // namespace bjg
#include "scan.cuh"
namespace bjg {
__global__ void ram_address_controls_kernel(const __grid_constant__ RamAddressControlArgs args, F128Mul mul) {
  address_controls(args,mul);
}

static_assert(sizeof(RamAddressControlArgs) == (32 + 7) * 8 + 6 * 4);

extern "C" int bjg_ram_address_controls(const RamAddressControlArgs* args, void* stream) {
  if (args->round >= args->address_bits || args->address_bits > 31 ||
      args->recent > args->round || args->ranges_count > 5)
    return int(cudaErrorInvalidValue);
  for (unsigned bit = 0; bit < args->round; ++bit)
    if (!args->draws[bit])
      return int(cudaErrorInvalidValue);
  const uint64_t bound = ram_split_size(args->round);
  const uint64_t suffix = args->q && args->ranges_count
      ? ram_split_size(args->address_bits - args->round - 1) : 0;
  const uint64_t work = bound > suffix ? bound : suffix;
  ram_address_controls_kernel<<<grid_for(work), kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, multiplier());
  return cudaGetLastError();
}

}  // namespace bjg

using namespace grouped_ram;
using bjc::block_reduce;

// A store can change a virtual value even at a different original word,
// since a later address bind can identify the two words. Between stores, all
// reads of a word use the same cells in every phase. Keep the first row and sum
// their cycle weights. Nonzero runs group within a warp step; idle runs span
// the chunk. I idle records require I idle rows and at least I-1 stores. M
// merged nonzero reads require at least 2M other rows, so I+M fits N/2 slots
// in the even-length chunk. f(17) holds the weights until the cycle rounds.
template <bool Ports>
__global__ void entries(const __grid_constant__ RamArgs a, const __grid_constant__ RawHistory raw) {
  if constexpr (Ports) {
    if (__syncthreads_or(raw.families.failed())) {
      if (!blockIdx.x && !threadIdx.x) reject_history(a,raw);
      for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<a.ports.entries; i+=uint64_t(gridDim.x)*blockDim.x)
        u(a,0)[i]=0;
      return;
    }
    occupied_entries(a, raw);
    return;
  }
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const unsigned below = (1u << lane) - 1;
  F128 *weights = f(a, 17);
  for (uint64_t chunk = uint64_t(blockIdx.x) * (blockDim.x / 32) + warp; chunk < a.n[1];
       chunk += uint64_t(gridDim.x) * (blockDim.x / 32)) {
    const uint64_t first = chunk * 4096;
    unsigned count = 0, weight_count = 0, open_weight = 0;
    bool open = false;
    uint64_t open_old = 0;
    F128 open_base = zero(), carry = zero();
    for (uint64_t at = first; at < first + 4096 && at < a.n[0]; at += 32) {
      const uint64_t c = at + lane;
      const bool active = c < a.n[0];
      const uint64_t native = active ? native_record(a, raw, c) : 0;
      const uint64_t address = record_address(a, native);
      const bool stored = record_store(native);
      const bool idle = active && !stored && address == 0;
      const F128 suffix = c + 1 == 4096 * a.n[1] ? a.suffix_mass : zero();
      const F128 e = idle ? f128_add(eq(a, 9, a.x[5], c), suffix) : zero();
      const F128 prefix = f128_add(carry, warp_prefix(e));
      const F128 before = f128_add(prefix, e);
      const unsigned stores = __ballot_sync(0xffffffffu, stored);
      const unsigned idles = __ballot_sync(0xffffffffu, idle);
      const unsigned prior = stores & below;
      const unsigned interval = prior ? 32 - __clz(prior) : 0;
      const unsigned since = ~((1u << interval) - 1);
      const unsigned between = idles & below & since;
      // Idle cycles before this step's first store join a row still open.
      const bool fresh = prior || !open;
      const bool idle_leader = idle && !between && fresh;
      const bool nonzero_read = active && address != 0 && !stored;
      const unsigned reads = __ballot_sync(0xffffffffu, nonzero_read);
      const unsigned peers = nonzero_read
          ? __match_any_sync(reads, static_cast<unsigned long long>((address << 5) | interval)) : 0;
      const bool merged = (peers & (peers - 1)) != 0;
      const bool read_leader = merged && !(peers & below);
      const bool weighted = idle_leader || read_leader;
      const bool emit = active && (weighted || (!idle && !merged));
      const unsigned emits = __ballot_sync(0xffffffffu, emit);
      const unsigned slot = count + __popc(emits & below);
      const unsigned leaders = __ballot_sync(0xffffffffu, weighted);
      const unsigned weight = weight_count + __popc(leaders & below);
      // A store closes the idle row opened in this step after the previous
      // store, or else (no earlier store in this step) the row still open.
      const unsigned opener = between ? __ffs(between) - 1 : lane;
      if (raw.native_old) {
        // Every compacted peer must agree with its representative. No store
        // intervenes, so the representative's later raw check covers the run.
        const uint64_t old = active ? native_old(raw, c) : 0;
        const unsigned source = merged ? __ffs(peers) - 1 : opener;
        const uint64_t leader = __shfl_sync(0xffffffffu, old, source);
        if ((merged || idle) && old != (idle && !fresh ? open_old : leader))
          reject_history(a, raw);
        if (weighted)
          reinterpret_cast<uint16_t *>(a.p[24])[first / 2 + weight] = uint16_t(c - first);
        const uint64_t last = __shfl_sync(0xffffffffu, old, idles ? 31 - __clz(idles) : lane);
        if (idles)
          open_old = last;
      }
      const unsigned opener_weight = __shfl_sync(0xffffffffu, weight, opener);
      const F128 opener_base = lane_value(before, opener);
      if (emit)
        u(a, 0)[first + slot] = record(a, weighted ? first / 2 + weight : c, address, stored, merged);
      if (merged) {
        const F128 sum = peer_weight(f128_add(eq(a, 9, a.x[5], c), suffix), peers);
        if (read_leader)
          weights[first / 2 + weight] = sum;
      }
      if (stored && between && fresh)
        weights[first / 2 + opener_weight] = f128_add(opener_base, prefix);
      else if (stored && !prior && open)
        weights[first / 2 + open_weight] = f128_add(open_base, prefix);
      if (stores) {
        const unsigned tail = idles & ~((2u << (31 - __clz(stores))) - 1);
        open = tail != 0;
        const unsigned l = tail ? __ffs(tail) - 1 : 0;
        const unsigned l_weight = __shfl_sync(0xffffffffu, weight, l);
        const F128 l_base = lane_value(before, l);
        if (open) {
          open_weight = l_weight;
          open_base = l_base;
        }
      } else if (!open && idles) {
        const unsigned l = __ffs(idles) - 1;
        open_weight = __shfl_sync(0xffffffffu, weight, l);
        open_base = lane_value(before, l);
        open = true;
      }
      count += __popc(emits);
      weight_count += __popc(leaders);
      carry = lane_value(prefix, 31);
    }
    if (lane == 0) {
      if (open)
        weights[first / 2 + open_weight] = f128_add(open_base, carry);
      chunk_rows(a)[chunk] = count;
    }
  }
}
#include "checkpoints.cuh"

__device__ __forceinline__ uint64_t lane_u64(uint64_t v, unsigned src) {
  return uint64_t(__shfl_sync(0xffffffffu, unsigned(v), src)) |
         (uint64_t(__shfl_sync(0xffffffffu, unsigned(v >> 32), src)) << 32);
}

// Compacts idle native runs and repeated nonzero reads in Ports mode on
// port-free 32-cycle steps. Only merged groups of >= 2 cycles allocate a
// `f(a, 17)` slot, keeping `weight_count <= chunk_cycles / 2` unconditionally.
__global__ void occupied_entries_stage(const __grid_constant__ RamArgs a,
                                       const __grid_constant__ RawHistory raw) {
  const uint64_t cycle_chunks = (a.n[0] + 4095) / 4096;
  uint32_t *counts_out = reinterpret_cast<uint32_t *>(a.p[6]);
  if (__syncthreads_or(raw.families.failed())) {
    if (!blockIdx.x && !threadIdx.x) reject_history(a, raw);
    for (uint64_t c = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; c < cycle_chunks;
         c += uint64_t(gridDim.x) * blockDim.x)
      counts_out[c] = 0;
    return;
  }
  constexpr unsigned full = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned below = (1u << lane) - 1;
  const uint32_t *directory = port_cycles(a);
  const auto *occurrences = reinterpret_cast<const uint32_t *>(a.ports.occurrences);
  const auto *writers = reinterpret_cast<const uint32_t *>(a.ports.writers);
  F128 *weights = f(a, 17);
  const uint64_t first_warp = uint64_t(blockIdx.x) * (blockDim.x >> 5) + warp;
  const uint64_t warps = uint64_t(gridDim.x) * (blockDim.x >> 5);
  for (uint64_t chunk = first_warp; chunk < cycle_chunks; chunk += warps) {
    const uint64_t first = chunk * 4096;
    const uint64_t chunk_end = first + 4096 < a.n[0] ? first + 4096 : a.n[0];
    const unsigned gs = lane == 0 ? find_port_cycle(directory, first, 0, a.ports.occupied_cycles) : 0;
    const uint64_t g_start = __shfl_sync(full, gs, 0);
    const unsigned ge = lane == 0 ? find_port_cycle(directory, chunk_end, g_start, a.ports.occupied_cycles) : 0;
    const uint64_t g_end = __shfl_sync(full, ge, 0);
    const uint64_t stage_base = first + uint64_t(directory[4ull * g_start + 1]) +
                                uint64_t(directory[4ull * g_start + 2]);
    const uint64_t weight_base = first >> 1;
    unsigned count = 0, weight_count = 0;
    bool open = false;
    unsigned open_slot = 0, open_len = 0;
    uint64_t open_first_c = 0;
    F128 open_weight = zero();
    uint64_t g_cur = g_start;

    auto close_open = [&]() {
      if (!open) return;
      if (open_len == 1) {
        if (lane == 0)
          u(a, 1)[stage_base + open_slot] = record(a, open_first_c, 0, false, false);
      } else {
        if (lane == 0) {
          weights[weight_base + weight_count] = open_weight;
          u(a, 1)[stage_base + open_slot] =
              record(a, weight_base + weight_count, 0, false, false) | COMPACT_ROW;
        }
        weight_count += 1;
      }
      open = false;
      open_len = 0;
      open_weight = zero();
    };

    for (uint64_t at = first; at < chunk_end; at += 32) {
      const uint64_t step_end = at + 32 < chunk_end ? at + 32 : chunk_end;
      if (g_cur < g_end && directory[4ull * g_cur] < step_end) {
        close_open();
        uint64_t j = at;
        while (g_cur < g_end) {
          const uint32_t *grp = directory + 4ull * g_cur;
          const uint32_t cyc = grp[0];
          if (cyc >= step_end) break;
          for (uint64_t c = j + lane; c < cyc; c += 32)
            u(a, 1)[stage_base + count + (c - j)] = native_record(a, raw, c);
          count += unsigned(cyc - j);
          const uint32_t r0 = grp[1], r1 = grp[5];
          for (uint64_t r = uint64_t(r0) + lane; r < r1; r += 32)
            u(a, 1)[stage_base + count + (r - r0)] =
                record(a, r, occurrences[2ull * r + 1], false, true);
          count += (r1 - r0);
          if (lane == 0)
            u(a, 1)[stage_base + count] = native_record(a, raw, cyc);
          count += 1;
          const uint32_t w0 = grp[2], w1 = grp[6];
          for (uint64_t w = uint64_t(w0) + lane; w < w1; w += 32)
            u(a, 1)[stage_base + count + (w - w0)] =
                record(a, w, occurrences[2ull * writers[w] + 1], true, true);
          count += (w1 - w0);
          j = uint64_t(cyc) + 1;
          g_cur += 1;
        }
        for (uint64_t c = j + lane; c < step_end; c += 32)
          u(a, 1)[stage_base + count + (c - j)] = native_record(a, raw, c);
        count += unsigned(step_end - j);
        continue;
      }

      const uint64_t c = at + lane;
      const bool active = c < chunk_end;
      const uint64_t native = active ? native_record(a, raw, c) : 0;
      const uint64_t address = record_address(a, native);
      const bool stored = active && record_store(native);
      const bool idle = active && !stored && address == 0;
      const bool nonzero_read = active && !stored && address != 0;
      const unsigned active_mask = __ballot_sync(full, active);
      const unsigned stores = __ballot_sync(full, stored);
      const unsigned idles = __ballot_sync(full, idle);

      if (!stores && idles == active_mask) {
        const F128 step_w = peer_weight(active ? eq(a, 9, a.x[5], c) : zero(), full);
        const unsigned n_act = unsigned(__popc(idles));
        if (!open) {
          open = true;
          open_slot = count;
          count += 1;
          open_first_c = at;
          open_len = n_act;
          open_weight = step_w;
        } else {
          open_len += n_act;
          open_weight = f128_add(open_weight, step_w);
        }
        continue;
      }

      const unsigned prior = stores & below;
      const unsigned interval = prior ? 32u - unsigned(__clz(prior)) : 0u;
      const unsigned tail_iv = stores ? 32u - unsigned(__clz(stores)) : 0u;
      const unsigned idle_peers = idle ? __match_any_sync(idles, interval) : 0u;
      const unsigned idle_cnt = idle ? unsigned(__popc(idle_peers)) : 0u;
      const F128 e_val = (idle || nonzero_read) ? eq(a, 9, a.x[5], c) : zero();
      const F128 idle_sum = idle ? peer_weight(e_val, idle_peers) : zero();

      const bool prior_open = open;
      const unsigned m0 = stores ? ((1u << (unsigned(__ffs(stores)) - 1u)) - 1u) : full;
      const unsigned idles0 = idles & m0;
      if (prior_open && idles0) {
        const unsigned l0 = unsigned(__ffs(idles0)) - 1u;
        open_len += __shfl_sync(full, idle_cnt, l0);
        open_weight = f128_add(open_weight, lane_value(idle_sum, l0));
      }
      if (prior_open && stores)
        close_open();

      const unsigned reads = __ballot_sync(full, nonzero_read);
      const unsigned read_peers = nonzero_read
          ? __match_any_sync(reads, static_cast<unsigned long long>((address << 5) | interval))
          : 0u;
      const bool merged_read = (read_peers & (read_peers - 1u)) != 0u;
      const bool read_leader = merged_read && !(read_peers & below);
      const bool read_single = nonzero_read && !merged_read;
      const F128 read_sum = merged_read ? peer_weight(e_val, read_peers) : zero();

      const bool joined_prior = (interval == 0u) && prior_open;
      const bool idle_leader = idle && !(idle_peers & below) && !joined_prior;
      const bool opens_tail = idle_leader && (interval == tail_iv);
      const bool closed_idle_leader = idle_leader && !opens_tail;
      const bool closed_idle_merged = closed_idle_leader && ((idle_peers & (idle_peers - 1u)) != 0u);
      const bool closed_idle_single = closed_idle_leader && !closed_idle_merged;

      const bool emit = stored || read_single || read_leader || closed_idle_single ||
                        closed_idle_merged || opens_tail;
      const bool weighted = read_leader || closed_idle_merged;
      const unsigned emits = __ballot_sync(full, emit);
      const unsigned slot = count + unsigned(__popc(emits & below));
      const unsigned leaders = __ballot_sync(full, weighted);
      const unsigned wslot = weight_count + unsigned(__popc(leaders & below));

      if (stored || read_single || closed_idle_single)
        u(a, 1)[stage_base + slot] = native;
      if (read_leader) {
        weights[weight_base + wslot] = read_sum;
        u(a, 1)[stage_base + slot] =
            record(a, weight_base + wslot, address, false, false) | COMPACT_ROW;
      }
      if (closed_idle_merged) {
        weights[weight_base + wslot] = idle_sum;
        u(a, 1)[stage_base + slot] =
            record(a, weight_base + wslot, 0, false, false) | COMPACT_ROW;
      }

      const unsigned openers = __ballot_sync(full, opens_tail);
      if (openers) {
        const unsigned ol = unsigned(__ffs(openers)) - 1u;
        open = true;
        open_slot = __shfl_sync(full, slot, ol);
        open_first_c = lane_u64(c, ol);
        open_len = __shfl_sync(full, idle_cnt, ol);
        open_weight = lane_value(idle_sum, ol);
      }

      count += unsigned(__popc(emits));
      weight_count += unsigned(__popc(leaders));
    }

    close_open();
    if (lane == 0) {
      counts_out[chunk] = count;
      u(a, 4)[chunk] = stage_base;
    }
  }
}

__global__ void occupied_entries_prefix(RamArgs a) {
  const uint64_t cycle_chunks = (a.n[0] + 4095) / 4096;
  uint32_t *counts_out = reinterpret_cast<uint32_t *>(a.p[6]);
  uint32_t sum = 0;
  for (uint64_t first = 0; first < cycle_chunks; first += blockDim.x) {
    const uint64_t chunk = first + threadIdx.x;
    const uint32_t count = chunk < cycle_chunks ? counts_out[chunk] : 0;
    uint32_t total;
    const uint32_t before = block_exclusive(count, total);
    if (chunk < cycle_chunks)
      counts_out[chunk] = sum + before;
    sum += total;
  }
  if (threadIdx.x == 0) {
    counts_out[cycle_chunks] = sum;
    u(a, 3)[1] = sum;
  }
}

__global__ void occupied_entries_copy(RamArgs a) {
  const uint64_t cycle_chunks = (a.n[0] + 4095) / 4096;
  const uint32_t *offsets = reinterpret_cast<const uint32_t *>(a.p[6]);
  for (uint64_t chunk = blockIdx.x; chunk < cycle_chunks; chunk += gridDim.x) {
    const uint64_t src = u(a, 4)[chunk];
    const uint32_t dst = offsets[chunk];
    const uint32_t cnt = offsets[chunk + 1] - dst;
    for (uint32_t j = threadIdx.x; j < cnt; j += blockDim.x)
      u(a, 0)[dst + j] = u(a, 1)[src + j];
  }
}

constexpr unsigned kScanThreads = bjc::REDUCE_THREADS;
constexpr unsigned kScanWarps = bjc::REDUCE_WARPS;
static_assert(kScanThreads == 256 && kScanWarps == 8);

constexpr unsigned kPairMoments = 9;
constexpr unsigned kTripleMoments = 27;
enum class ScanKind { Standard, Wide, Striped, Striped3 };

struct ScanLayout {
  ScanKind kind;
  unsigned projected;
  size_t bytes;
};

static ScanLayout scan_layout(const RamArgs& a, const RawHistory& raw) {
  const unsigned projected = 1u << (a.x[0] + a.x[1] - a.x[2]);
  const bool scheduled = occupied(a) && raw.status && !raw.native_old;
  if (scheduled && projected <= 64) {
    const size_t bytes = kScanWarps * (a.x[20] ? 3 : 2) * projected * sizeof(F128);
    if (a.x[3] == 2 && projected >= 8) {
      return {ScanKind::Striped3, projected, bytes + kScanWarps * kTripleMoments * sizeof(F128)};
    }
    return {ScanKind::Striped, projected, bytes};
  }
  const size_t bytes = projected * (a.x[20] ? 2 : 1) * sizeof(F128);
  if (scheduled && a.x[3]) {
    const size_t index = projected * sizeof(uint64_t) + kScanThreads * sizeof(F128);
    return {ScanKind::Wide, projected, bytes + index};
  }
  const size_t starts = raw.native_old && !a.x[2] ? projected * sizeof(uint64_t) : 0;
  return {ScanKind::Standard, projected, bytes + starts};
}

__device__ __forceinline__ F128 bind_checkpoint_cells(const F128* cells, const F128* b,
                                                      unsigned binds) {
  F128 v = cells[0];
  if (binds == 0) return v;
  v = bind_checkpoint(v, cells[1], b[0]);
  if (binds == 1) return v;
  v = bind_checkpoint(v, bind_checkpoint(cells[2], cells[3], b[0]), b[1]);
  if (binds == 2) return v;
  const F128 hi0 = bind_checkpoint(cells[4], cells[5], b[0]);
  const F128 hi1 = bind_checkpoint(cells[6], cells[7], b[0]);
  return bind_checkpoint(v, bind_checkpoint(hi0, hi1, b[1]), b[2]);
}

__device__ __forceinline__ unsigned slot3(unsigned own, unsigned d) {
  const unsigned t0 = (d & 1u) ? 2u : (own & 1u);
  const unsigned t1 = (d & 2u) ? 2u : ((own >> 1) & 1u);
  const unsigned t2 = (d & 4u) ? 2u : ((own >> 2) & 1u);
  return t0 + 3u * t1 + 9u * t2;
}

// A warp owns one chronological interval. Settle its internal store/read pairs
// locally, then shift its checkpoint by the deltas of all earlier intervals.
template <bool Packed>
__global__ void scan_stripes(const __grid_constant__ RamArgs a, const __grid_constant__ RawHistory raw,
                             unsigned projected) {
  if (__syncthreads_or(raw.families.failed() || (a.x[2] && failed_history(raw))))
    return;
  constexpr unsigned full = 0xffffffffu;
  constexpr unsigned corners = Packed ? 4 : 2;
  constexpr unsigned slots = Packed ? kPairMoments : 3;
  constexpr unsigned cross = Packed ? 7 : 1;
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const unsigned below = (1u << lane) - 1, above = ~((2u << lane) - 1);
  const unsigned span = kScanWarps * projected;
  extern __shared__ F128 scratch[];
  F128* later = scratch + warp * projected;
  F128* changes = later + span;
  F128* masked = a.x[20] ? changes + span : nullptr;
  F128 sums[slots] = {};
  bjc::F128Accumulator opposite;
  const uint64_t live = live_blocks(a);
  const uint64_t* records = sorted_records(a);
  for (uint64_t b = blockIdx.x; b < live; b += gridDim.x) {
    const uint64_t start = u(a, 4)[3 * b], end = u(a, 4)[3 * b + 1];
    const unsigned rows = unsigned(end - start);
    const unsigned first = (rows * warp) / kScanWarps;
    const unsigned last = (rows * (warp + 1)) / kScanWarps;
    for (unsigned y = lane; y < projected; y += 32) {
      later[y] = zero();
      changes[y] = zero();
      if (a.x[20]) masked[y] = zero();
    }
    __syncwarp();
    for (unsigned step = (last - first + 31) / 32; step-- > 0;) {
      const unsigned pos = first + step * 32 + lane;
      const bool active = pos < last;
      const uint64_t rec = active ? records[start + pos] : 0;
      const ScanRow row = fetch<true>(a, rec, active);
      const unsigned target = unsigned(record_address(a, rec) >> a.x[2]) & (projected - 1);
      const unsigned own = target & (corners - 1), base = target - own;
      const F128 addr = a.x[8] ? f128_mul(row.address_lo, row.address_hi) : row.address_hi;
      const F128 weight = a.x[2] ? f128_mul(row.cycle, addr) : row.cycle;
      const bool store = record_store(rec);
      const unsigned stores = __ballot_sync(full, store);
      const unsigned peers = __match_any_sync(full, active ? target : ~0u);
      const bool leader = active && !(peers & below);
      const F128 suffix = warp_suffix(weight, active, stores, active ? peers : 0, above);
      if (stores) {
        const F128 delta = store && a.x[2] ? f128_mul(row.inc, addr) : row.inc;
        const unsigned neighbours = __match_any_sync(full, active ? base : ~0u) & above;
        F128 after[4] = {};
#pragma unroll
        for (unsigned k = 0; k < corners; ++k) {
          const unsigned owners = __ballot_sync(full, own == k) & neighbours;
          const F128 tail = lane_value(suffix, owners ? __ffs(owners) - 1 : lane);
          if (store) after[k] = f128_add(later[base + k], owners ? tail : zero());
        }
        if (store) {
#pragma unroll
          for (unsigned d = 0; d < corners; ++d) {
            const unsigned k = own ^ d;
            const F128 term =
                k == 0 ? after[0] : k == 1 ? after[1] : k == 2 ? after[2] : after[3];
            if (d == corners - 1)
              opposite.add(delta, term);
            else
              route<true, Packed>(sums, Packed, d, own, f128_mul(delta, term));
          }
        }
        if (peers & stores) {
          const F128 change = peer_weight(delta, peers);
          if (leader) changes[target] = f128_add(changes[target], change);
          if (a.x[20]) {
            const F128 term = store && !(rec & TAGGED_ROW) ? f128_mul(row.inc, weight) : zero();
            const F128 total = peer_weight(term, peers);
            if (leader) masked[target] = f128_add(masked[target], total);
          }
        }
        __syncwarp();
      }
      if (leader) later[target] = f128_add(later[target], suffix);
      __syncwarp();
    }
    F128* checkpoint = f(a, 6) + b * 1024;
    const unsigned binds = a.x[7];
    F128 value = zero();
    if (tid < projected)
      value = bind_checkpoint_cells(checkpoint + (tid << binds), f(a, 11), binds);
    __syncthreads();
    if (binds && tid < projected) checkpoint[tid] = value;
    __syncthreads();
    for (unsigned y = lane; y < projected; y += 32) {
      F128 initial = checkpoint[y];
      for (unsigned w = 0; w < warp; ++w)
        initial = f128_add(initial, scratch[span + w * projected + y]);
      const unsigned own = y & (corners - 1), base = y - own;
      settle<true, Packed>(sums, corners, own, initial, [&](unsigned k) { return later[base + k]; });
      if (a.x[20]) {
        const F128 change = masked[y];
        if (change.lo | change.hi) {
          const uint64_t group = u(a, 4)[3 * b + 2] * projected;
          settle<true, Packed>(sums, corners, own, change,
                               [&](unsigned k) { return protected_mask(a, group + base + k); });
        }
      }
    }
    __syncthreads();
  }
  sums[cross] = f128_add(sums[cross], opposite.reduce());
  F128* out = f(a, 14) + uint64_t(blockIdx.x) * 32;
  block_reduce(sums, out);
  F128 pw[4] = {};
  protected_port_writes(a, raw, pw);
  block_reduce(pw, out + slots);
}

// Three-bit packed striped scan (`projected in {8, 16, 32, 64}`): computes 27 trilinear
// moments in per-warp SMEM plus one register F128Accumulator for `d == 7`, answering three
// consecutive address rounds from one pass over the sorted history.
__global__ void __launch_bounds__(kScanThreads, 2)
    scan_stripes3(const __grid_constant__ RamArgs a, const __grid_constant__ RawHistory raw,
                  unsigned projected) {
  if (__syncthreads_or(raw.families.failed() || (a.x[2] && failed_history(raw))))
    return;
  constexpr unsigned full = 0xffffffffu;
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const unsigned below = (1u << lane) - 1, above = ~((2u << lane) - 1);
  const unsigned span = kScanWarps * projected;
  extern __shared__ F128 scratch[];
  F128* later = scratch + warp * projected;
  F128* changes = later + span;
  F128* masked = a.x[20] ? changes + span : nullptr;
  F128* all_sums = scratch + (a.x[20] ? 3 : 2) * span;
  F128* warp_sums = all_sums + warp * kTripleMoments;
  if (lane < kTripleMoments) warp_sums[lane] = zero();
  __syncwarp();
  bjc::F128Accumulator cross_all;
  const uint64_t live = live_blocks(a);
  const uint64_t* records = sorted_records(a);
  for (uint64_t b = blockIdx.x; b < live; b += gridDim.x) {
    const uint64_t start = u(a, 4)[3 * b], end = u(a, 4)[3 * b + 1];
    const unsigned rows = unsigned(end - start);
    const unsigned first = (rows * warp) / kScanWarps;
    const unsigned last = (rows * (warp + 1)) / kScanWarps;
    for (unsigned y = lane; y < projected; y += 32) {
      later[y] = zero();
      changes[y] = zero();
      if (a.x[20]) masked[y] = zero();
    }
    __syncwarp();
    for (unsigned step = (last - first + 31) / 32; step-- > 0;) {
      const unsigned pos = first + step * 32 + lane;
      const bool active = pos < last;
      const uint64_t rec = active ? records[start + pos] : 0;
      const ScanRow row = fetch<true>(a, rec, active);
      const unsigned target = unsigned(record_address(a, rec) >> a.x[2]) & (projected - 1);
      const unsigned own = target & 7u, base = target - own;
      const F128 addr = a.x[8] ? f128_mul(row.address_lo, row.address_hi) : row.address_hi;
      const F128 weight = a.x[2] ? f128_mul(row.cycle, addr) : row.cycle;
      const bool store = record_store(rec);
      const unsigned stores = __ballot_sync(full, store);
      const unsigned peers = __match_any_sync(full, active ? target : ~0u);
      const bool leader = active && !(peers & below);
      const F128 suffix = warp_suffix(weight, active, stores, active ? peers : 0, above);
      if (stores) {
        const F128 delta = store && a.x[2] ? f128_mul(row.inc, addr) : row.inc;
        const bool nz_delta = store && ((delta.lo | delta.hi) != 0);
        const unsigned neighbours = __match_any_sync(full, active ? base : ~0u) & above;
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
          const unsigned owners = __ballot_sync(full, own == k) & neighbours;
          const F128 tail = lane_value(suffix, owners ? __ffs(owners) - 1 : lane);
          if (nz_delta) {
            const F128 after_k = f128_add(later[base + k], owners ? tail : zero());
            if (after_k.lo | after_k.hi) {
              const unsigned d = own ^ k;
              if (d == 7u)
                cross_all.add(delta, after_k);
              else
                xor_into_shared(warp_sums + slot3(own, d), f128_mul(delta, after_k));
            }
          }
        }
        if (peers & stores) {
          const F128 change = peer_weight(delta, peers);
          if (leader) changes[target] = f128_add(changes[target], change);
          if (a.x[20]) {
            const F128 term = store && !(rec & TAGGED_ROW) ? f128_mul(row.inc, weight) : zero();
            const F128 total = peer_weight(term, peers);
            if (leader) masked[target] = f128_add(masked[target], total);
          }
        }
        __syncwarp();
      }
      if (leader) later[target] = f128_add(later[target], suffix);
      __syncwarp();
    }
    F128* checkpoint = f(a, 6) + b * 1024;
    const unsigned binds = a.x[7];
    F128 value = zero();
    if (tid < projected)
      value = bind_checkpoint_cells(checkpoint + (tid << binds), f(a, 11), binds);
    __syncthreads();
    if (binds && tid < projected) checkpoint[tid] = value;
    __syncthreads();
    for (unsigned y = lane; y < projected; y += 32) {
      F128 initial = checkpoint[y];
      for (unsigned w = 0; w < warp; ++w)
        initial = f128_add(initial, scratch[span + w * projected + y]);
      const unsigned own = y & 7u, base = y - own;
      if (initial.lo | initial.hi) {
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
          const F128 lat = later[base + (own ^ d)];
          if (lat.lo | lat.hi) {
            if (d == 7u)
              cross_all.add(initial, lat);
            else
              xor_into_shared(warp_sums + slot3(own, d), f128_mul(initial, lat));
          }
        }
      }
      if (a.x[20]) {
        const F128 change = masked[y];
        if (change.lo | change.hi) {
          const uint64_t group = u(a, 4)[3 * b + 2] * projected;
#pragma unroll
          for (unsigned d = 0; d < 8; ++d) {
            const F128 pm = protected_mask(a, group + base + (own ^ d));
            if (pm.lo | pm.hi) {
              if (d == 7u)
                cross_all.add(change, pm);
              else
                xor_into_shared(warp_sums + slot3(own, d), f128_mul(change, pm));
            }
          }
        }
      }
    }
    __syncthreads();
  }
  F128 cross_v = cross_all.reduce();
  for (unsigned offset = 16; offset; offset >>= 1)
    cross_v = f128_add(cross_v, shuffle_xor(cross_v, offset));
  if (lane == 0) warp_sums[26] = f128_add(warp_sums[26], cross_v);
  __syncthreads();
  F128* out = f(a, 14) + uint64_t(blockIdx.x) * 32;
  if (tid < kTripleMoments) {
    F128 total = zero();
#pragma unroll
    for (unsigned w = 0; w < kScanWarps; ++w)
      total = f128_add(total, all_sums[w * kTripleMoments + tid]);
    out[tid] = total;
  }
  F128 pw[4] = {};
  protected_port_writes(a, raw, pw);
  block_reduce(pw, out + kTripleMoments);
}

template <bool Ports, bool Packed = false, bool WarpIndex = false>
__global__ void scan(const __grid_constant__ RamArgs a, const __grid_constant__ RawHistory raw) {
  extern __shared__ F128 later[];
  scan_cta<Ports, Packed, WarpIndex>(a, raw, later);
}

__global__ void port_writes_only(const __grid_constant__ RamArgs a,
                                 const __grid_constant__ RawHistory raw) {
  if (__syncthreads_or(raw.families.failed() || (a.x[2] && failed_history(raw))))
    return;
  __shared__ F128 warp_buf[8];
  F128 pw_sums[4] = {zero(), zero(), zero(), zero()};
  protected_port_writes(a, raw, pw_sums);
  __syncthreads();
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned nwarps = blockDim.x >> 5;
#pragma unroll
  for (unsigned slot = 0; slot < 4; slot++) {
    F128 v = pw_sums[slot];
    for (unsigned offset = 16; offset; offset >>= 1)
      v = f128_add(v, shuffle_xor(v, offset));
    if (lane == 0)
      warp_buf[warp] = v;
    __syncthreads();
    if (warp == 0) {
      F128 total = lane < nwarps ? warp_buf[lane] : zero();
      for (unsigned offset = 4; offset; offset >>= 1)
        total = f128_add(total, shuffle_xor(total, offset));
      if (lane == 0)
        f(a, 14)[32 * uint64_t(blockIdx.x) + slot] = total;
    }
    __syncthreads();
  }
}

static int launch_ram(cudaStream_t stream, const RamArgs &a, uint32_t kind,
                      const RawHistory &raw, const bjg::RamAddressControlArgs &controls,
                      PhaseLease lease) {
  const bool ports = occupied(a);
  if (ports && !valid_ports(a, kind, raw.families.count != 0))
    return int(cudaErrorInvalidValue);
  switch (kind) {
  case 0:
    if (ports_compact(a)) {
      occupied_entries_stage<<<a.x[9], 256, 0, stream>>>(a, raw);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      occupied_entries_prefix<<<1, 256, 0, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      occupied_entries_copy<<<a.x[9], 256, 0, stream>>>(a);
    } else if (ports) {
      entries<true><<<a.x[9], 256, 0, stream>>>(a, raw);
    } else {
      entries<false><<<a.x[9], 256, 0, stream>>>(a, raw);
    }
    break;
  case 1:
    counts<<<a.x[9], 256, 0, stream>>>(a);
    break;
  case 2:
    return bjg::resident_ram(stream, radix_prefix, sort_buckets(a), a);
  case 3:
    scatter<<<a.x[9], 256, 8 * size_t(sort_buckets(a)) * sizeof(uint32_t), stream>>>(a);
    break;
  case 4:
    return bjg::resident_ram(stream, phase_blocks, a.x[9], a, controls, bjg::multiplier(), raw, lease);
  case 5:
    deltas<<<a.x[9], 256, 0, stream>>>(a, raw, lease);
    break;
  case 6:
    return bjg::resident_ram(stream, phase_checkpoints, a.x[9], a, raw, lease);
  case 7: {
    const auto layout = scan_layout(a, raw);
    if ((a.x[3] == 2 && layout.kind != ScanKind::Striped3) ||
        (a.x[7] > 2 && layout.kind != ScanKind::Striped && layout.kind != ScanKind::Striped3))
      return int(cudaErrorInvalidValue);
    if (layout.kind == ScanKind::Striped3) {
      scan_stripes3<<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw, layout.projected);
    } else if (layout.kind == ScanKind::Striped) {
      if (a.x[3])
        scan_stripes<true><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw, layout.projected);
      else
        scan_stripes<false><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw, layout.projected);
    } else if (layout.kind == ScanKind::Wide) {
      scan<true, true, true><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw);
    } else if (ports) {
      if (a.x[3])
        scan<true, true><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw);
      else
        scan<true, false><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw);
    } else {
      scan<false, false><<<a.x[9], kScanThreads, layout.bytes, stream>>>(a, raw);
    }
    break;
  }
  case 8:
    // Phase 0 produces chunk-local moments. Phase 1 finishes the first
    // message and writes replay offsets. Phase 2 binds the first challenge.
    if (a.x[27] == 1) {
      initial_partials<<<a.x[9], 256, 0, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      if (ports)
        initial_scan<true><<<1, 256, 0, stream>>>(a);
      else
        initial_scan<false><<<1, 256, 0, stream>>>(a);
    } else if (a.x[27] == 2) {
      if (ports) {
        cycle_start<true, true><<<a.x[9], 32, 0, stream>>>(a);
        if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
          return int(e);
        port_cycle_moments<<<a.x[9], 256, 0, stream>>>(a);
      } else {
        cycle_start<true, false><<<a.x[9], 32, 0, stream>>>(a);
      }
    } else if (ports) {
      project_ports<<<a.x[9], 256, 0, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      cycle_start<false, true><<<a.x[9], 32, 0, stream>>>(a);
    } else {
      cycle_start<false, false><<<a.x[9], 32, 0, stream>>>(a);
    }
    break;
  case 9:
    cycle<<<a.x[9], 256, 0, stream>>>(a);
    if (ports) {
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      port_cycle_moments<<<a.x[9], 256, 0, stream>>>(a);
    }
    break;
  case 10:
    if (ports) {
      extract<true><<<1, 1, 0, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return int(e);
      const unsigned blocks = a.port_cycle.family_count < 4096 ? a.port_cycle.family_count : 4096;
      extract_port_families<<<blocks, 256, 0, stream>>>(a);
    } else {
      extract<false><<<1, 1, 0, stream>>>(a);
    }
    break;
  case 11:
    if (!ports)
      return int(cudaErrorInvalidValue);
    port_writes_only<<<a.x[9], 256, 0, stream>>>(a, raw);
    break;
  default:
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_ram(cudaStream_t stream, const RamArgs *ptr, uint32_t kind) {
  return launch_ram(stream, *ptr, kind, {}, {}, {});
}

static int address_stage(const AddressStage *stage, uint32_t kind, void *stream, PhaseLease lease) {
  const auto &a = stage->args;
  const auto &controls = stage->controls;
  const auto &raw = stage->raw;
  const bool indexed = raw.families.count != 0;
  if (indexed &&
      (raw.families.count > 16 || !raw.families.fault ||
       (!a.ports.writer_count && bool(a.ports.q) != bjg::declared_writer(raw.families)) ||
       raw.families.groups != a.ports.occupied_cycles ||
       bool(raw.records) != bool(raw.families.groups) ||
       reinterpret_cast<uint64_t>(raw.directory) != a.ports.cycles ||
       reinterpret_cast<uint64_t>(raw.occurrences) != a.ports.occurrences ||
       (a.ports.writer_count && reinterpret_cast<uint64_t>(raw.writers) != a.ports.writers)))
    return int(cudaErrorInvalidValue);
  if ((kind > 7 && kind != 11) || !raw.status || bool(raw.native_old) != bool(raw.native_inc) ||
      (raw.records && !indexed) || (indexed && (!occupied(a) || !raw.native_old)) ||
      (occupied(a) && indexed != bool(raw.native_old)) ||
      controls.address_bits != a.x[24] || reinterpret_cast<uint64_t>(controls.q) != a.ports.q ||
      controls.phase != a.x[0] || controls.round != a.x[2] || controls.phase > controls.round ||
      controls.round >= a.x[24] || a.x[24] > 31 || controls.recent != a.x[7] ||
      controls.recent > controls.round - controls.phase ||
      (kind == 4 && (controls.phase != controls.round || !controls.phase_eq ||
                     reinterpret_cast<uint64_t>(controls.phase_eq) != a.p[10])))
    return int(cudaErrorInvalidValue);
  if (kind == 4)
    for (unsigned bit = 0; bit < controls.phase; ++bit)
      if (!controls.draws[bit])
        return int(cudaErrorInvalidValue);
  return launch_ram(cudaStream_t(stream), a, kind, raw, controls, lease);
}

extern "C" int bjg_ram_address_stage(const AddressStage *stage, uint32_t kind, void *stream) {
  return address_stage(stage, kind, stream, {});
}

extern "C" int bjg_ram_resident_stage(const AddressStage *stage, uint32_t kind, void *stream,
                                     PhaseLease lease) {
  if (!lease.progress || !lease.invocation || !stage || !stage->raw.families.fault ||
      kind < 1 || kind > 6 || stage->controls.phase != stage->controls.round)
    return int(cudaErrorInvalidValue);
  return address_stage(stage, kind, stream, lease);
}

extern "C" int binary_jolt_preload_ram() {
  return binary_jolt_preload(
      entries<false>,
      entries<true>,
      occupied_entries_stage,
      occupied_entries_prefix,
      occupied_entries_copy,
      counts,
      radix_prefix,
      scatter,
      phase_blocks,
      deltas,
      phase_checkpoints,
      bjg::ram_address_controls_kernel,
      scan_stripes3,
      scan_stripes<true>,
      scan_stripes<false>,
      scan<false, false>,
      scan<true, false>,
      scan<true, true>,
      scan<true, true, true>,
      port_writes_only,
      initial_partials,
      initial_scan<false>,
      initial_scan<true>,
      project_ports,
      cycle_start<false, false>,
      cycle_start<true, false>,
      cycle_start<false, true>,
      cycle_start<true, true>,
      cycle,
      port_cycle_moments,
      extract<false>,
      extract<true>,
      extract_port_families);
}
