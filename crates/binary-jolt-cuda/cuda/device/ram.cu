// RAM member rounds for `src/device/schedule/ram.rs`: the two-column Gruen round
// of `ram_output_check` and the cycle rounds of `ram_read_checking`, the quartic
// value round of `ram_val_evaluation`, and their preparation and terminals.
//
// Every bound challenge is read from the schedule's draw slot on the device. A
// round is one launch: its last block reduces the block sums and writes the
// round message. A member's round 0 first clears the reduction counter in its
// scratch. Every point-table lookup checks its address against the table's bits
// and traps on a wider one, so an unchecked input faults the run instead of
// reading outside the table. `src/device/schedule/ram/host.rs` models each kernel.

#include "ram/wire.cuh"
#include <cooperative_groups.h>

namespace bjg {

constexpr unsigned kPerThread = 16;
constexpr uint64_t kChunk = uint64_t(kPerThread) * kBlockThreads;
constexpr uint64_t kPartials = 5 * kMaxBlocks;
constexpr uint64_t kState = kPartials + 1;
constexpr uint64_t kStore = uint64_t(1) << 63;
constexpr unsigned kMaxPointBits = 32;
constexpr uint32_t kCycle = 1;

enum : uint32_t { kDecode = 0, kDecodeBind = 1, kFused = 2, kDecodeBind2 = 3 };
enum : uint64_t { kScalar = 0, kAlpha = 1, kBeta = 2, kPw = 3, kBase = 4 };

// The structs below match `src/device/schedule/ram.rs` field for field.
struct PortHistory {
  uint32_t* directory;
  F128* groups;
  uint64_t count;
  const uint32_t* fault;
  __device__ bool failed() const { return fault && *fault; }
};

struct RamSource {
  const F128* words;
  const F128* extra;
  const F128* weights;
  F128* chunks;
  PortHistory ports;
  uint64_t entries, start, end;
  uint32_t point_lo, kind, point_bits, pad;
};

struct RamPairArgs {
  F128* a[2];
  F128* b[2];
  const F128* eq;
  F128* scratch;
  const F128* challenge;
  const F128* coefficient;
  const F128* point;
  F128* out;
  RamSource source;
  uint64_t lo_offset, hi_offset, pairs;
  uint32_t lo_bits, round, mode, write;
};

struct RamTerminalArgs {
  const F128* tables[3];
  const F128* challenge;
  F128* out;
  const F128* extra;
  uint32_t lanes, pad;
};

struct RamPointArgs {
  const F128* draws[kMaxPointBits];
  F128* table;
  const F128* ranges;
  const F128* gamma;
  F128* pw;
  uint32_t bits, lo_bits, range_count, pad;
};

struct RamWordsArgs {
  const F128* words;
  const F128* weights;
  const F128* table;
  F128* scratch;
  F128* dest;
  uint64_t count, start;
  uint32_t point_lo, dense, point_bits, pad;
};

struct RamChunkArgs {
  RamSource source;
  F128* scratch;
  uint64_t chunks;
  uint32_t scan, pad;
};

struct RamValueArgs {
  F128* a[3];
  F128* b[3];
  const F128* suffix;
  F128* scratch;
  const F128* challenge;
  const F128* coefficient;
  const F128* point;
  F128* out;
  const F128* params;
  const F128* trace;
  const F128* inc;
  const F128* weights;
  const F128* challenge0;
  const F128* shared_su[2];
  uint64_t entries, pairs, ea, eb;
  uint32_t la, lb, point_lo, point_bits, round, mode, write, pad;
};

struct RamResetArgs {
  F128* counter;
};

static_assert(sizeof(RamSource) == 104);
static_assert(sizeof(RamPairArgs) == 10 * 8 + sizeof(RamSource) + 3 * 8 + 4 * 4);
static_assert(sizeof(RamTerminalArgs) == 6 * 8 + 2 * 4);
static_assert(sizeof(RamPointArgs) == (kMaxPointBits + 4) * 8 + 4 * 4);
static_assert(sizeof(RamWordsArgs) == 7 * 8 + 4 * 4);
static_assert(sizeof(RamChunkArgs) == sizeof(RamSource) + 2 * 8 + 2 * 4);
static_assert(sizeof(RamValueArgs) == 19 * 8 + 4 * 8 + 8 * 4);
static_assert(sizeof(RamResetArgs) == 8);

__device__ __forceinline__ F128 add(F128 a, F128 b) { return f128_add(a, b); }

__device__ __forceinline__ F128 bind(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return add(low, mul(r, add(low, high)));
}

// Entry `i` of the `u64` words packed two per field, low first.
__device__ __forceinline__ uint64_t word_at(const F128* words, uint64_t i) {
  const F128 pair = words[i >> 1];
  return (i & 1) ? pair.hi : pair.lo;
}

__device__ __forceinline__ void xor_ram(unsigned long long* words, uint64_t entries,
                                        uint64_t address, uint64_t increment) {
  if (address >= entries) __trap();
  if (increment != 0) atomicXor(words + address, static_cast<unsigned long long>(increment));
}

// The initial word and every store's XOR increment commute, even when
// different blocks update the same address.
__global__ void ram_final_words_kernel(unsigned long long* words, const uint64_t* trace,
                                        const uint64_t* inc, const F128* initial, uint64_t cycles,
                                        uint64_t initial_count, uint64_t entries) {
  for (uint64_t i = global_thread(); i < initial_count; i += grid_stride()) {
    const F128 pair = initial[i];
    xor_ram(words, entries, pair.lo, pair.hi);
  }
  for (uint64_t i = global_thread(); i < cycles; i += grid_stride()) {
    const uint64_t raw = trace[i];
    if ((raw & kStore) != 0) xor_ram(words, entries, raw & ~kStore, inc[i]);
  }
}

extern "C" int bjg_ram_final_words(unsigned long long* words, const uint64_t* trace,
                                   const uint64_t* inc, const F128* initial, uint64_t cycles,
                                   uint64_t initial_count, uint64_t entries, void* stream) {
  const unsigned grid = grid_for(cycles > initial_count ? cycles : initial_count);
  ram_final_words_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(
      words, trace, inc, initial, cycles, initial_count, entries);
  return cudaGetLastError();
}

static_assert(kBlockThreads == 256);
static_assert(kWarps == 8);
static_assert(kMaxBlocks == 4096);

constexpr uint64_t kCompactMinBlockWords = 8192;

// Pass 1: count nonzero words in each contiguous block slice of the resident snapshot.
__global__ void ram_compact_count_kernel(const uint64_t* src, uint64_t word_count,
                                         uint64_t block_words, uint64_t* block_offsets) {
  __shared__ uint64_t warp_counts[kWarps];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31;
  const uint64_t start = uint64_t(blockIdx.x) * block_words;
  const uint64_t end = (start + block_words < word_count) ? (start + block_words) : word_count;
  uint64_t count = 0;
  for (uint64_t addr = start + tid; addr < end; addr += kBlockThreads) {
    count += (src[addr] != 0ULL) ? 1ULL : 0ULL;
  }
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    count += __shfl_down_sync(0xffffffffu, count, offset);
  }
  if (lane == 0) warp_counts[warp] = count;
  __syncthreads();
  if (tid == 0) {
    uint64_t total = 0;
#pragma unroll
    for (unsigned w = 0; w < kWarps; ++w) total += warp_counts[w];
    block_offsets[blockIdx.x] = total;
  }
}

// Pass 2: exclusive prefix scan over at most 4096 block counts; traps on count mismatch.
__global__ void ram_compact_scan_kernel(uint64_t* block_offsets, unsigned num_blocks,
                                        uint64_t expected_len) {
  __shared__ uint64_t warp_totals[kWarps];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31;
  uint64_t local[16];
  uint64_t thread_sum = 0;
  const unsigned base = tid * 16;
#pragma unroll
  for (unsigned i = 0; i < 16; ++i) {
    const unsigned idx = base + i;
    const uint64_t v = (idx < num_blocks) ? block_offsets[idx] : 0ULL;
    local[i] = thread_sum;
    thread_sum += v;
  }
  uint64_t w = thread_sum;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const uint64_t other = __shfl_up_sync(0xffffffffu, w, offset);
    if (lane >= offset) w += other;
  }
  if (lane == 31) warp_totals[warp] = w;
  __syncthreads();
  if (warp == 0) {
    const uint64_t orig = (lane < kWarps) ? warp_totals[lane] : 0ULL;
    uint64_t wt = orig;
#pragma unroll
    for (unsigned offset = 1; offset < kWarps; offset <<= 1) {
      const uint64_t other = __shfl_up_sync(0xffffffffu, wt, offset);
      if (lane >= offset) wt += other;
    }
    if (lane == kWarps - 1 && wt != expected_len) __trap();
    if (lane < kWarps) warp_totals[lane] = wt - orig;
  }
  __syncthreads();
  const uint64_t thread_prefix = warp_totals[warp] + (w - thread_sum);
#pragma unroll
  for (unsigned i = 0; i < 16; ++i) {
    const unsigned idx = base + i;
    if (idx < num_blocks) block_offsets[idx] = thread_prefix + local[i];
  }
}

// Pass 3: scatter nonzero (address, word) pairs in ascending address order as F128{addr, word}.
__global__ void ram_compact_scatter_kernel(const uint64_t* src, uint64_t word_count,
                                           uint64_t block_words, const uint64_t* block_offsets,
                                           F128* dst, uint64_t expected_len) {
  __shared__ unsigned warp_counts[kWarps];
  const unsigned b = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31;
  uint64_t base_out = block_offsets[b];
  const uint64_t block_end_out = (b + 1 < gridDim.x) ? block_offsets[b + 1] : expected_len;
  if (base_out == block_end_out) return;
  const uint64_t start = uint64_t(b) * block_words;
  const uint64_t end = (start + block_words < word_count) ? (start + block_words) : word_count;
  const unsigned lane_mask = (1u << lane) - 1u;
  for (uint64_t chunk = start; chunk < end; chunk += kBlockThreads) {
    const uint64_t addr = chunk + tid;
    const uint64_t word = (addr < end) ? src[addr] : 0ULL;
    const bool active = (word != 0ULL);
    const unsigned ballot = __ballot_sync(0xffffffffu, active);
    if (lane == 0) warp_counts[warp] = __popc(ballot);
    __syncthreads();
    unsigned warp_offset = 0;
    unsigned chunk_total = 0;
#pragma unroll
    for (unsigned w = 0; w < kWarps; ++w) {
      const unsigned c = warp_counts[w];
      if (w < warp) warp_offset += c;
      chunk_total += c;
    }
    if (active) {
      const uint64_t out_idx = base_out + warp_offset + __popc(ballot & lane_mask);
      if (out_idx >= expected_len) __trap();
      dst[out_idx] = F128{addr, word};
    }
    base_out += chunk_total;
    __syncthreads();
  }
}

extern "C" int bjg_ram_compact_initial(const uint64_t* src, uint64_t word_count,
                                       uint64_t expected_len, F128* dst, void* scratch,
                                       void* stream) {
  if (expected_len == 0) return cudaSuccess;
  if (word_count == 0 || src == nullptr || dst == nullptr || scratch == nullptr) {
    return cudaErrorInvalidValue;
  }
  uint64_t block_words = kCompactMinBlockWords;
  if (word_count > kMaxBlocks * block_words) {
    const uint64_t step = (word_count + kMaxBlocks - 1) / kMaxBlocks;
    block_words = ((step + kBlockThreads - 1) / kBlockThreads) * kBlockThreads;
  }
  const unsigned num_blocks = unsigned((word_count + block_words - 1) / block_words);
  auto* block_offsets = static_cast<uint64_t*>(scratch);
  const cudaStream_t s = cudaStream_t(stream);
  ram_compact_count_kernel<<<num_blocks, kBlockThreads, 0, s>>>(
      src, word_count, block_words, block_offsets);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  ram_compact_scan_kernel<<<1, kBlockThreads, 0, s>>>(block_offsets, num_blocks, expected_len);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  ram_compact_scatter_kernel<<<num_blocks, kBlockThreads, 0, s>>>(
      src, word_count, block_words, block_offsets, dst, expected_len);
  return cudaGetLastError();
}

// The XOR of the lift weights of the word's set bits.
__device__ __forceinline__ F128 lift(const F128* weights, uint64_t word) {
  F128 sum = F128{0, 0};
  while (word != 0) {
    sum = add(sum, weights[__ffsll(static_cast<long long>(word)) - 1]);
    word &= word - 1;
  }
  return sum;
}

// `eq(point, address)` from a point table over `bits` coordinates, `lo` of
// them low. An address of `bits` or more bits would index past the table, so
// the kernel traps and the run reports the launch failure.
__device__ __forceinline__ F128 point_weight_unchecked(const F128Mul& mul, const F128* table,
                                                       uint32_t lo, uint64_t address) {
  const uint64_t low = address & ((uint64_t(1) << lo) - 1);
  return mul(table[low], table[(uint64_t(1) << lo) + (address >> lo)]);
}

__device__ __forceinline__ F128 point_weight(const F128Mul& mul, const F128* table, uint32_t lo,
                                             uint32_t bits, uint64_t address) {
  if ((address >> bits) != 0) __trap();
  return point_weight_unchecked(mul, table, lo, address);
}

__device__ __forceinline__ F128 point_weight_cached(const F128Mul& mul, const F128* table,
                                                    uint32_t lo, uint32_t bits, uint64_t address,
                                                    F128 w_zero) {
  if (address == 0) return w_zero;
  if ((address >> bits) != 0) __trap();
  return point_weight_unchecked(mul, table, lo, address);
}

__device__ __forceinline__ F128 shuffle_up(F128 v, unsigned offset) {
  const unsigned a = __shfl_up_sync(0xffffffffu, unsigned(v.lo), offset);
  const unsigned b = __shfl_up_sync(0xffffffffu, unsigned(v.lo >> 32), offset);
  const unsigned c = __shfl_up_sync(0xffffffffu, unsigned(v.hi), offset);
  const unsigned d = __shfl_up_sync(0xffffffffu, unsigned(v.hi >> 32), offset);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ F128 shuffle_idx(F128 v, int src) {
  const unsigned a = __shfl_sync(0xffffffffu, unsigned(v.lo), src);
  const unsigned b = __shfl_sync(0xffffffffu, unsigned(v.lo >> 32), src);
  const unsigned c = __shfl_sync(0xffffffffu, unsigned(v.hi), src);
  const unsigned d = __shfl_sync(0xffffffffu, unsigned(v.hi >> 32), src);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

// Coalesced bind of 64 consecutive inputs `from[base .. base + 63]` into 32
// contiguous outputs `out[lane]` (`lane = 0..31`), zero SMEM.
__device__ __forceinline__ F128 bind_half_32(const F128Mul& mul, const F128* from, uint64_t base,
                                             F128 r, unsigned lane) {
  const F128 v0 = from[base + lane];
  const F128 v1 = from[base + 32 + lane];
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? v0 : v1, 1);
  const F128 lo = odd ? recv : v0;
  const F128 hi = odd ? v1 : recv;
  const F128 diff = add(lo, hi);
  F128 bound = lo;
  if (__any_sync(0xffffffffu, (diff.lo | diff.hi) != 0)) bound = add(lo, mul(r, diff));
  const int src = lane < 16 ? int(2 * lane) : int(2 * (lane - 16) + 1);
  return shuffle_idx(bound, src);
}

// Coalesced 2-level bind of 128 consecutive inputs `from[base .. base + 127]`
// by `r0` then `r1` into 32 contiguous outputs `out[lane]` (`lane = 0..31`), zero SMEM.
__device__ __forceinline__ F128 bind_quarter_32(const F128Mul& mul, const F128* from,
                                                uint64_t base, F128 r0, F128 r1, unsigned lane) {
  const F128 h0 = bind_half_32(mul, from, base, r0, lane);
  const F128 h1 = bind_half_32(mul, from, base + 64, r0, lane);
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? h0 : h1, 1);
  const F128 lo = odd ? recv : h0;
  const F128 hi = odd ? h1 : recv;
  const F128 diff = add(lo, hi);
  F128 bound = lo;
  if (__any_sync(0xffffffffu, (diff.lo | diff.hi) != 0)) bound = add(lo, mul(r1, diff));
  const int src = lane < 16 ? int(2 * lane) : int(2 * (lane - 16) + 1);
  return shuffle_idx(bound, src);
}

// Exchanges contiguous outputs `b0 = out[lane]`, `b1 = out[32 + lane]` across
// adjacent lanes so lane `j` gets pair `((j & 1) ? 16 : 0) + (j >> 1)`.
__device__ __forceinline__ void pair_32(F128 b0, F128 b1, unsigned lane, F128& x, F128& y) {
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? b0 : b1, 1);
  x = odd ? recv : b0;
  y = odd ? b1 : recv;
}

// The XOR of `v` over the block's earlier threads; `total` receives the CTA XOR.
// Every thread must call it.
__device__ F128 block_exclusive_total(F128 v, F128& total) {
  __shared__ F128 totals[kWarps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  F128 inclusive = v;
  if (__any_sync(0xffffffffu, (v.lo | v.hi) != 0)) {
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
      const F128 other = shuffle_up(inclusive, offset);
      if (lane >= offset) inclusive = add(inclusive, other);
    }
  }
  __syncthreads();
  if (lane == 31) totals[warp] = inclusive;
  __syncthreads();
  F128 prefix = add(inclusive, v);
  F128 sum = F128{0, 0};
#pragma unroll
  for (unsigned w = 0; w < kWarps; ++w) {
    if (w < warp) prefix = add(prefix, totals[w]);
    sum = add(sum, totals[w]);
  }
  total = sum;
  return prefix;
}

__device__ uint64_t port_lower_bound(const PortHistory& h, uint64_t cycle, uint64_t lo, uint64_t hi) {
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (h.directory[4 * mid] < cycle) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ F128* port_group_range(const PortHistory& h, uint64_t cycle, uint64_t lo, uint64_t hi) {
  if (h.failed() || lo >= hi) return nullptr;
  const uint64_t at = port_lower_bound(h, cycle, lo, hi);
  return at < hi && h.directory[4 * at] == cycle ? h.groups + 5 * at : nullptr;
}

__device__ __forceinline__ void output_pair(const RamSource& s, const F128* weights,
                                            uint64_t pair_idx, F128 (&x)[2], F128 (&y)[2]) {
  const F128 w = s.words[pair_idx];
  const uint64_t k0 = 2 * pair_idx, k1 = k0 + 1;
  const bool in0 = k0 >= s.start && k0 < s.end;
  const bool in1 = k1 >= s.start && k1 < s.end;
  const uint64_t io0 = in0 ? word_at(s.extra, k0 - s.start) : 0;
  const uint64_t io1 = in1 ? word_at(s.extra, k1 - s.start) : 0;
  x[0] = F128{in0 ? 1u : 0u, 0};
  x[1] = lift(weights, w.lo ^ io0);
  y[0] = F128{in1 ? 1u : 0u, 0};
  y[1] = lift(weights, w.hi ^ io1);
}

// The eq-weighted `[q0, leading, q1]` of the pairs' products.
struct PairSums {
  F128Accumulator zero, lead, one;

  __device__ __forceinline__ void add_pair(const F128Mul& mul, F128 w, const F128 (&x)[2],
                                           const F128 (&y)[2]) {
    const F128 wx0 = mul(w, x[0]);
    const F128 wy0 = mul(w, y[0]);
    zero.add(wx0, x[1], mul.zero);
    lead.add(add(wx0, wy0), add(x[1], y[1]), mul.zero);
    one.add(wy0, y[1], mul.zero);
  }
};

__device__ __forceinline__ F128 pair_weight(const F128Mul& mul, const RamPairArgs& args, uint64_t i) {
  const uint64_t low = i & ((uint64_t(1) << args.lo_bits) - 1);
  return mul(args.eq[args.lo_offset + low], args.eq[args.hi_offset + (i >> args.lo_bits)]);
}

// Coalesced decoding rounds: output pairs stream linearly across the grid;
// cycle chunks walk 512 (`kDecode`) or 1024 (`kDecodeBind`) cycles per step at
// 100% warp utilization using `v_start`-cancellation before the CTA prefix scan.
__device__ void decode_pairs(const RamPairArgs& args, const F128Mul& mul, F128 r, PairSums& sums) {
  const RamSource& s = args.source;
  if (s.kind != kCycle) {
    __shared__ F128 sw[64];
    if (threadIdx.x < 64) sw[threadIdx.x] = s.weights[threadIdx.x];
    __syncthreads();
    for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
      F128 x[2], y[2];
      if (args.mode == kDecode) {
        output_pair(s, sw, i, x, y);
      } else {
        F128 u[2], v[2];
        output_pair(s, sw, 2 * i, x, y);
        output_pair(s, sw, 2 * i + 1, u, v);
#pragma unroll
        for (int col = 0; col < 2; ++col) {
          x[col] = bind(mul, x[col], y[col], r);
          y[col] = bind(mul, u[col], v[col], r);
        }
      }
      if (args.write != 0) {
#pragma unroll
        for (int col = 0; col < 2; ++col) {
          args.a[col][2 * i] = x[col];
          args.a[col][2 * i + 1] = y[col];
        }
      }
      sums.add_pair(mul, pair_weight(mul, args, i), x, y);
    }
    return;
  }

  __shared__ uint64_t s_ports[2];
  const uint64_t chunks = (s.entries + kChunk - 1) / kChunk;
  const F128 pw = args.scratch[kState + kPw];
  const bool has_pw = (pw.lo | pw.hi) != 0;
  const bool failed = s.ports.failed();
  const F128 w_zero =
      failed ? F128{0, 0} : mul(s.weights[0], s.weights[uint64_t(1) << s.point_lo]);
  for (uint64_t c = blockIdx.x; c < chunks; c += gridDim.x) {
    const uint64_t chunk_start = c * kChunk;
    const uint64_t chunk_end = chunk_start + kChunk < s.entries ? chunk_start + kChunk : s.entries;
    uint64_t port_lo = 0, port_hi = 0;
    if (s.ports.count && !failed) {
      if (threadIdx.x == 0) {
        const uint64_t lo = port_lower_bound(s.ports, chunk_start, 0, s.ports.count);
        s_ports[0] = lo;
        s_ports[1] = port_lower_bound(s.ports, chunk_end, lo, s.ports.count);
      }
      __syncthreads();
      port_lo = s_ports[0];
      port_hi = s_ports[1];
    }
    auto decode_one = [&](uint64_t k, uint64_t w, F128& ra, F128& pw_term, F128& delta,
                          F128*& pgroup) {
      const bool is_store = (w & kStore) != 0;
      ra = point_weight_cached(mul, s.weights, s.point_lo, s.point_bits, w & ~kStore, w_zero);
      pw_term = F128{0, 0};
      delta = F128{0, 0};
      if (is_store) {
        const F128 inc = s.extra[k];
        delta = mul(ra, inc);
        if (has_pw) pw_term = mul(pw, inc);
      }
      pgroup = nullptr;
      if (port_lo < port_hi) {
        pgroup = port_group_range(s.ports, k, port_lo, port_hi);
        if (pgroup) delta = add(delta, pgroup[1]);
      }
    };
    auto decode_second = [&](uint64_t k, uint64_t prev_w, uint64_t w, F128 prev_ra, F128& ra,
                             F128& pw_term, F128& delta, F128*& pgroup) {
      if ((prev_w & ~kStore) == (w & ~kStore)) {
        ra = prev_ra;
        pw_term = F128{0, 0};
        delta = F128{0, 0};
        if ((w & kStore) != 0) {
          const F128 inc = s.extra[k];
          delta = mul(ra, inc);
          if (has_pw) pw_term = mul(pw, inc);
        }
        pgroup = nullptr;
        if (port_lo < port_hi) {
          pgroup = port_group_range(s.ports, k, port_lo, port_hi);
          if (pgroup) delta = add(delta, pgroup[1]);
        }
      } else {
        decode_one(k, w, ra, pw_term, delta, pgroup);
      }
    };
    F128 running = s.chunks[c];
    if (args.mode == kDecode) {
      const uint64_t pair_start = chunk_start >> 1, pair_end = chunk_end >> 1;
      for (uint64_t p_base = pair_start; p_base < pair_end; p_base += kBlockThreads) {
        const uint64_t i = p_base + threadIdx.x;
        const bool active = i < pair_end;
        F128 ra0{}, ra1{}, pw0{}, pw1{}, d0{}, d1{}, pair_delta{};
        F128 *pg0 = nullptr, *pg1 = nullptr;
        if (active && !failed) {
          const F128 tw = s.words[i];
          decode_one(2 * i, tw.lo, ra0, pw0, d0, pg0);
          decode_second(2 * i + 1, tw.lo, tw.hi, ra0, ra1, pw1, d1, pg1);
          pair_delta = add(d0, d1);
        }
        F128 step_total;
        const F128 before = block_exclusive_total(pair_delta, step_total);
        const F128 v_start = add(running, before);
        running = add(running, step_total);
        if (active) {
          const F128 val0 = add(v_start, pw0);
          const F128 val1 = add(v_start, add(d0, pw1));
          if (pg0) {
            pg0[3] = val0;
            pg0[4] = val1;
          }
          if (pg1) {
            pg1[3] = val0;
            pg1[4] = val1;
          }
          if (args.write != 0) {
            args.a[0][2 * i] = ra0;
            args.a[0][2 * i + 1] = ra1;
            args.a[1][2 * i] = val0;
            args.a[1][2 * i + 1] = val1;
          }
          const F128 x[2] = {ra0, val0};
          const F128 y[2] = {ra1, val1};
          sums.add_pair(mul, pair_weight(mul, args, i), x, y);
        }
      }
    } else {
      const uint64_t quad_start = chunk_start >> 2, quad_end = chunk_end >> 2;
      for (uint64_t q_base = quad_start; q_base < quad_end; q_base += kBlockThreads) {
        const uint64_t i = q_base + threadIdx.x;
        const bool active = i < quad_end;
        F128 x_ra{}, y_ra{}, x_val_rel{}, y_val_rel{}, quad_delta{};
        if (active && !failed) {
          const F128 tw0 = s.words[2 * i], tw1 = s.words[2 * i + 1];
          F128 ra0, ra1, pw0, pw1, d0, d1;
          F128 *pg0, *pg1;
          decode_one(4 * i, tw0.lo, ra0, pw0, d0, pg0);
          decode_second(4 * i + 1, tw0.lo, tw0.hi, ra0, ra1, pw1, d1, pg1);
          x_ra = (tw0.lo & ~kStore) == (tw0.hi & ~kStore) ? ra0 : bind(mul, ra0, ra1, r);
          const F128 d0_pw = add(d0, add(pw0, pw1));
          x_val_rel = (d0_pw.lo | d0_pw.hi) != 0 ? add(pw0, mul(r, d0_pw)) : pw0;
          const F128 d01 = add(d0, d1);

          F128 ra2, ra3, pw2, pw3, d2, d3;
          decode_one(4 * i + 2, tw1.lo, ra2, pw2, d2, pg0);
          decode_second(4 * i + 3, tw1.lo, tw1.hi, ra2, ra3, pw3, d3, pg1);
          y_ra = (tw1.lo & ~kStore) == (tw1.hi & ~kStore) ? ra2 : bind(mul, ra2, ra3, r);
          const F128 d2_pw = add(d2, add(pw2, pw3));
          const F128 y_local = (d2_pw.lo | d2_pw.hi) != 0 ? add(pw2, mul(r, d2_pw)) : pw2;
          y_val_rel = add(d01, y_local);
          quad_delta = add(d01, add(d2, d3));
        }
        F128 step_total;
        const F128 before = block_exclusive_total(quad_delta, step_total);
        const F128 v_start = add(running, before);
        running = add(running, step_total);
        if (active) {
          const F128 x[2] = {x_ra, add(v_start, x_val_rel)};
          const F128 y[2] = {y_ra, add(v_start, y_val_rel)};
          if (args.write != 0) {
            args.a[0][2 * i] = x[0];
            args.a[0][2 * i + 1] = y[0];
            args.a[1][2 * i] = x[1];
            args.a[1][2 * i + 1] = y[1];
          }
          sums.add_pair(mul, pair_weight(mul, args, i), x, y);
        }
      }
    }
  }
}

__device__ void pair_terms(const RamPairArgs& args, const F128Mul& mul, F128 r, F128 (&v)[3]) {
  PairSums sums;
  if (args.mode == kFused) {
    if (args.pairs >= 32 && (args.pairs & 31) == 0) {
      const unsigned lane = threadIdx.x & 31;
      const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
      const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
      const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
      for (uint64_t pair_base = warp_id * 32; pair_base < args.pairs;
           pair_base += total_warps * 32) {
        const uint64_t elem_base = 4 * pair_base;
        const uint64_t out_base = 2 * pair_base;
        F128 x[2], y[2];
#pragma unroll
        for (int col = 0; col < 2; ++col) {
          const F128 b0 = bind_half_32(mul, args.a[col], elem_base, r, lane);
          const F128 b1 = bind_half_32(mul, args.a[col], elem_base + 64, r, lane);
          args.b[col][out_base + lane] = b0;
          args.b[col][out_base + 32 + lane] = b1;
          pair_32(b0, b1, lane, x[col], y[col]);
        }
        sums.add_pair(mul, pair_weight(mul, args, pair_base + pair_offset), x, y);
      }
    } else {
      for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
        F128 x[2], y[2];
#pragma unroll
        for (int col = 0; col < 2; ++col) {
          const F128* from = args.a[col] + 4 * i;
          x[col] = bind(mul, from[0], from[1], r);
          y[col] = bind(mul, from[2], from[3], r);
          args.b[col][2 * i] = x[col];
          args.b[col][2 * i + 1] = y[col];
        }
        sums.add_pair(mul, pair_weight(mul, args, i), x, y);
      }
    }
  } else {
    decode_pairs(args, mul, r, sums);
  }
  v[0] = sums.zero.reduce();
  v[1] = sums.lead.reduce();
  v[2] = sums.one.reduce();
}

__device__ void pair_wire(const F128Mul& mul, const F128 (&v)[3], F128 s, F128 tau, F128* out) {
  const F128 b = add(add(v[0], v[2]), v[1]);
  const F128 l0 = mul(s, add(F128{1, 0}, tau));
  out[0] = mul(l0, v[0]);
  out[1] = add(mul(l0, v[1]), mul(s, b));
  out[2] = mul(s, v[1]);
  out[3] = add(mul(l0, b), mul(s, v[0]));
}

__global__ void pair_kernel(RamPairArgs args, F128Mul mul) {
  const F128 r = scalar(args.challenge, F128{0, 0});
  F128 v[3];
  pair_terms(args, mul, r, v);
  if (!grid_xor<3>(v, scratch_at(args.scratch, kPartials))) return;
  F128* state = args.scratch + kState;
  F128 s = F128{1, 0};
  if (args.round != 0) s = mul(state[kScalar], add(add(F128{1, 0}, args.point[args.round - 1]), r));
  state[kScalar] = s;
  const F128 coefficient = *args.coefficient;
  F128 message[4];
  pair_wire(mul, v, s, args.point[args.round], message);
#pragma unroll
  for (int k = 0; k < 4; ++k) args.out[k] = mul(message[k], coefficient);
}

__global__ void terminal_kernel(RamTerminalArgs args, F128Mul mul) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const F128 r = *args.challenge;
#pragma unroll
  for (uint32_t lane = 0; lane < 3; ++lane) {
    if (lane >= args.lanes) break;
    const F128* table = args.tables[lane];
    F128 value = bind(mul, table[0], table[1], r);
    if (lane + 1 == args.lanes && args.extra != nullptr) value = add(value, *args.extra);
    args.out[lane] = value;
  }
}

// `lt(a, end)` over `bits` coordinates: 1 when `end` is at least `2^bits`.
__device__ F128 less_than(const F128* draws, uint32_t bits, const F128Mul& mul, uint64_t end) {
  if (bits < 64 && (end >> bits) != 0) return F128{1, 0};
  F128 lt = F128{0, 0};
  for (uint32_t k = 0; k < bits; ++k) {
    const F128 a = draws[k];
    lt = ((end >> k) & 1) ? add(add(F128{1, 0}, a), mul(a, lt)) : mul(add(F128{1, 0}, a), lt);
  }
  return lt;
}

__device__ void prepare_point(const RamPointArgs& args, const F128Mul& mul) {
  __shared__ F128 s_draws[kMaxPointBits];
  if (threadIdx.x < args.bits) s_draws[threadIdx.x] = *args.draws[threadIdx.x];
  __syncthreads();
  const uint64_t low = uint64_t(1) << args.lo_bits;
  const uint64_t total = low + (uint64_t(1) << (args.bits - args.lo_bits));
  for (uint64_t index = global_thread(); index < total; index += grid_stride()) {
    const bool high = index >= low;
    const uint64_t x = high ? index - low : index;
    const uint32_t first = high ? args.lo_bits : 0, count = high ? args.bits - args.lo_bits : args.lo_bits;
    F128 value = F128{1, 0};
    for (uint32_t k = 0; k < count; ++k) {
      const F128 r = s_draws[first + k];
      value = mul(value, ((x >> k) & 1) ? r : add(F128{1, 0}, r));
    }
    args.table[index] = value;
  }
  if (args.pw != nullptr && global_thread() == 0) {
    F128 mask = F128{0, 0};
    for (uint32_t k = 0; k < args.range_count; ++k) {
      const F128 range = args.ranges[k];
      mask = add(mask, add(less_than(s_draws, args.bits, mul, range.hi),
                           less_than(s_draws, args.bits, mul, range.lo)));
    }
    *args.pw = args.range_count ? mul(*args.gamma, mask) : F128{};
  }
  __syncthreads();
}

__global__ void point_kernel(RamPointArgs args, F128Mul mul) {
  prepare_point(args, mul);
}

__device__ F128 word_sum(const RamWordsArgs& args, const F128Mul& mul) {
  __shared__ F128 sw[64];
  if (threadIdx.x < 64) sw[threadIdx.x] = args.weights[threadIdx.x];
  __syncthreads();
  F128Accumulator sum;
  for (uint64_t i = global_thread(); i < args.count; i += grid_stride()) {
    uint64_t address, word;
    if (args.dense != 0) {
      address = args.start + i;
      word = word_at(args.words, i);
    } else {
      address = args.words[i].lo;
      word = args.words[i].hi;
    }
    const F128 weight = point_weight(mul, args.table, args.point_lo, args.point_bits, address);
    sum.add(weight, lift(sw, word), mul.zero);
  }
  return sum.reduce();
}

__global__ void words_kernel(RamWordsArgs args, F128Mul mul) {
  F128 v[1] = {word_sum(args, mul)};
  if (grid_xor<1>(v, scratch_at(args.scratch, kPartials))) *args.dest = v[0];
}

__device__ void chunk_sums(const RamChunkArgs& args, const F128Mul& mul) {
  __shared__ uint64_t s_ports[2];
  const RamSource& s = args.source;
  const bool failed = s.ports.failed();
  const auto* trace_words = reinterpret_cast<const uint64_t*>(s.words);
  for (uint64_t c = blockIdx.x; c < args.chunks; c += gridDim.x) {
    F128 total[1] = {F128{0, 0}};
    if (!failed) {
      const uint64_t chunk_start = c * kChunk;
      const uint64_t chunk_end = chunk_start + kChunk < s.entries ? chunk_start + kChunk : s.entries;
      for (uint64_t k = chunk_start + threadIdx.x; k < chunk_end; k += kBlockThreads) {
        const uint64_t w = trace_words[k];
        const uint64_t addr = w & ~kStore;
        if ((w & kStore) != 0) {
          const F128 ra = point_weight(mul, s.weights, s.point_lo, s.point_bits, addr);
          total[0] = add(total[0], mul(ra, s.extra[k]));
        } else if ((addr >> s.point_bits) != 0) {
          __trap();
        }
      }
      if (s.ports.count) {
        if (threadIdx.x == 0) {
          const uint64_t lo = port_lower_bound(s.ports, chunk_start, 0, s.ports.count);
          s_ports[0] = lo;
          s_ports[1] = port_lower_bound(s.ports, chunk_end, lo, s.ports.count);
        }
        __syncthreads();
        for (uint64_t p = s_ports[0] + threadIdx.x; p < s_ports[1]; p += kBlockThreads)
          total[0] = add(total[0], s.ports.groups[5 * p + 1]);
      }
    }
    block_reduce<1>(total);
    if (threadIdx.x == 0) s.chunks[c] = total[0];
  }
}

__global__ void chunk_sums_kernel(RamChunkArgs args, F128Mul mul) {
  chunk_sums(args, mul);
}

// One block: each chunk's exclusive prefix of the chunk sums, plus the base,
// in coalesced 256-chunk tiles.
__device__ void chunk_scan(const RamChunkArgs& args) {
  F128* chunks = args.source.chunks;
  F128 running = args.scratch[kState + kBase];
  for (uint64_t base = 0; base < args.chunks; base += kBlockThreads) {
    const uint64_t c = base + threadIdx.x;
    const F128 sum = c < args.chunks ? chunks[c] : F128{0, 0};
    F128 tile_total;
    const F128 before = block_exclusive_total(sum, tile_total);
    if (c < args.chunks) chunks[c] = add(running, before);
    running = add(running, tile_total);
  }
}

__global__ void chunk_scan_kernel(RamChunkArgs args) {
  chunk_scan(args);
}

// The monomial coefficients of `x(X) y(X)` for linear `x`, `y` given at 0 and 1,
// specializing sparse/constant `x` (`S` in `ram_val_evaluation`) to two products.
__device__ __forceinline__ void quadratic(const F128Mul& mul, F128 x0, F128 x1, F128 y0, F128 y1,
                                          F128 (&out)[3]) {
  if ((x0.lo | x0.hi) == 0) {
    out[0] = F128{0, 0};
    out[1] = mul(x1, y0);
    out[2] = mul(x1, add(y0, y1));
  } else if ((x1.lo | x1.hi) == 0) {
    const F128 m0 = mul(x0, y0), m2 = mul(x0, add(y0, y1));
    out[0] = m0;
    out[1] = add(m0, m2);
    out[2] = m2;
  } else if (x0.lo == x1.lo && x0.hi == x1.hi) {
    out[0] = mul(x0, y0);
    out[1] = mul(x0, add(y0, y1));
    out[2] = F128{0, 0};
  } else {
    const F128 m0 = mul(x0, y0), m2 = mul(add(x0, x1), add(y0, y1));
    out[0] = m0;
    out[1] = add(add(mul(x1, y1), m0), m2);
    out[2] = m2;
  }
}

struct ValueConsts {
  F128 c_val, c_final, k1, kd, w0, weight;
  uint64_t low_mask, la_off, lb_off;
  bool has_weight;
};

__device__ __forceinline__ F128 bind_ra_pair(const RamValueArgs& args, const F128Mul& mul,
                                             uint64_t w0, uint64_t w1, F128 r, F128 w_zero) {
  const uint64_t a0 = w0 & ~kStore, a1 = w1 & ~kStore;
  if (((a0 | a1) >> args.point_bits) != 0) __trap();
  const F128 ra0 = a0 == 0 ? w_zero : point_weight_unchecked(mul, args.weights, args.point_lo, a0);
  if (a0 == a1) return ra0;
  const F128 ra1 = a1 == 0 ? w_zero : point_weight_unchecked(mul, args.weights, args.point_lo, a1);
  return bind(mul, ra0, ra1, r);
}

__device__ __forceinline__ F128 bind_store_pair(uint64_t w0, uint64_t w1, F128 r) {
  const uint64_t s0 = w0 >> 63, s1 = w1 >> 63;
  if (s0 == s1) return F128{s0, 0};
  return s0 != 0 ? F128{r.lo ^ 1, r.hi} : r;
}

__device__ __forceinline__ void value_quartic_su(const RamValueArgs& args, const ValueConsts& vc,
                                                 const F128Mul& mul, uint64_t i,
                                                 F128 ra0, F128 ra1, const F128 (&su)[3],
                                                 F128 (&sums)[5]) {
  const uint64_t low = i & vc.low_mask, high = i >> args.la;
  const F128 e_b = args.suffix[args.eb + high];
  const F128 e = mul(args.suffix[args.ea + low], e_b);
  const F128 lz = add(args.suffix[vc.lb_off + high],
                      mul(e_b, args.suffix[vc.la_off + low]));
  const F128 base_l = add(vc.c_final, mul(vc.c_val, lz));
  const F128 l1 = add(base_l, mul(vc.k1, e));
  const F128 l_diff = mul(vc.kd, e);
  const F128 l0 = add(l1, l_diff);
  F128 b[3];
  const F128 ra_diff = add(ra0, ra1);
  const bool ra_same = (ra_diff.lo | ra_diff.hi) == 0;
  b[0] = mul(l0, ra0);
  if (ra_same) {
    b[1] = mul(l_diff, ra0);
    b[2] = F128{0, 0};
  } else {
    b[2] = mul(l_diff, ra_diff);
    b[1] = add(add(mul(l1, ra1), b[0]), b[2]);
  }
  if (vc.has_weight) {
    b[0] = add(b[0], mul(vc.w0, e));
    b[1] = add(b[1], mul(vc.weight, e));
  }
  if (ra_same) {
    const F128 p0 = mul(su[0], b[0]), p1 = mul(su[1], b[1]);
    sums[0] = add(sums[0], p0);
    sums[1] = add(sums[1], add(add(mul(add(su[0], su[1]), add(b[0], b[1])), p0), p1));
    sums[2] = add(sums[2], add(p1, mul(su[2], b[0])));
    sums[3] = add(sums[3], mul(su[2], b[1]));
  } else if ((su[0].lo | su[0].hi) == 0) {
    const F128 p1 = mul(su[1], b[1]), p2 = mul(su[2], b[2]);
    sums[1] = add(sums[1], mul(su[1], b[0]));
    sums[2] = add(sums[2], add(p1, mul(su[2], b[0])));
    sums[3] = add(sums[3], add(add(mul(add(su[1], su[2]), add(b[1], b[2])), p1), p2));
    sums[4] = add(sums[4], p2);
  } else if ((su[2].lo | su[2].hi) == 0) {
    const F128 p0 = mul(su[0], b[0]), p1 = mul(su[1], b[1]);
    sums[0] = add(sums[0], p0);
    sums[1] = add(sums[1], add(add(mul(add(su[0], su[1]), add(b[0], b[1])), p0), p1));
    sums[2] = add(sums[2], add(p1, mul(su[0], b[2])));
    sums[3] = add(sums[3], mul(su[1], b[2]));
  } else {
    const F128 p0 = mul(su[0], b[0]), p1 = mul(su[1], b[1]), p2 = mul(su[2], b[2]);
    sums[0] = add(sums[0], p0);
    sums[1] = add(sums[1], add(add(mul(add(su[0], su[1]), add(b[0], b[1])), p0), p1));
    sums[2] = add(sums[2], add(add(add(mul(add(su[0], su[2]), add(b[0], b[2])), p0), p2), p1));
    sums[3] = add(sums[3], add(add(mul(add(su[1], su[2]), add(b[1], b[2])), p1), p2));
    sums[4] = add(sums[4], p2);
  }
}

__device__ void value_prefix(const F128Mul& mul, F128 r, F128 tau, F128& alpha, F128& beta) {
  const F128 factor = add(add(F128{1, 0}, tau), r);
  alpha = add(mul(add(F128{1, 0}, r), tau), mul(factor, alpha));
  beta = mul(factor, beta);
}

__device__ __forceinline__ ValueConsts make_value_consts(const RamValueArgs& args,
                                                         const F128Mul& mul, F128 alpha,
                                                         F128 beta) {
  const F128 c_val = args.params[0];
  const F128 weight = mul(args.params[2], beta);
  const F128 r_m = args.point[args.round];
  const F128 one_r = add(F128{1, 0}, r_m);
  const F128 k0 = mul(c_val, add(r_m, mul(alpha, one_r)));
  const F128 k1 = mul(c_val, mul(alpha, r_m));
  return {
      c_val,
      args.params[1],
      k1,
      add(k0, k1),
      mul(weight, one_r),
      weight,
      (uint64_t(1) << args.la) - 1,
      args.ea + (uint64_t(1) << args.la),
      args.eb + (uint64_t(1) << args.lb),
      (weight.lo | weight.hi) != 0,
  };
}

__device__ __forceinline__ void value_init(const RamValueArgs& args, const F128Mul& mul, F128& r,
                                           F128& alpha, F128& beta, ValueConsts& vc) {
  r = scalar(args.challenge, F128{0, 0});
  const F128* state = args.scratch + kState;
  alpha = F128{0, 0};
  beta = F128{1, 0};
  if (args.round != 0) {
    alpha = state[kAlpha];
    beta = state[kBeta];
    value_prefix(mul, r, args.point[args.round - 1], alpha, beta);
  }
  vc = make_value_consts(args, mul, alpha, beta);
}

__device__ __forceinline__ void value_finish(const RamValueArgs& args, const F128Mul& mul,
                                             F128 alpha, F128 beta, F128 (&sums)[5]) {
  if (!grid_xor<5>(sums, scratch_at(args.scratch, kPartials))) return;
  F128* state = args.scratch + kState;
  state[kAlpha] = alpha;
  state[kBeta] = beta;
  const F128 coefficient = *args.coefficient;
#pragma unroll
  for (int k = 0; k < 5; ++k) sums[k] = mul(sums[k], coefficient);
  wire::stage(args.out, sums, 4);
}

__device__ __forceinline__ F128 bind_if_diff(const F128Mul& mul, F128 lo, F128 hi, F128 r) {
  const F128 diff = add(lo, hi);
  if ((diff.lo | diff.hi) == 0) return lo;
  return add(lo, mul(r, diff));
}

// Round 0 (`kDecode`): per-warp SMEM ballot compaction over store-bearing pairs when
// `write == 0`, preserving the address-range trap check on every skipped cycle.
__global__ void __launch_bounds__(kBlockThreads, 2)
    value_decode0_kernel(RamValueArgs args, F128Mul mul) {
  F128 r, alpha, beta;
  ValueConsts vc;
  value_init(args, mul, r, alpha, beta, vc);
  F128 sums[5] = {};
  const F128 w_zero = mul(args.weights[0], args.weights[uint64_t(1) << args.point_lo]);
  if (args.write == 0) {
    __shared__ uint64_t q_idx[kWarps][64];
    __shared__ F128 q_trace[kWarps][64];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    auto flush = [&](unsigned count) {
      if (lane < count) {
        const uint64_t idx = q_idx[warp][lane];
        const F128 pair = q_trace[warp][lane];
        const uint64_t x_word = pair.lo, y_word = pair.hi;
        const bool xs = (x_word & kStore) != 0, ys = (y_word & kStore) != 0;
        const uint64_t a0 = x_word & ~kStore, a1 = y_word & ~kStore;
        const F128 ra0 =
            a0 == 0 ? w_zero : point_weight_unchecked(mul, args.weights, args.point_lo, a0);
        const F128 ra1 =
            a0 == a1 ? ra0
                     : (a1 == 0 ? w_zero
                                : point_weight_unchecked(mul, args.weights, args.point_lo, a1));
        const F128 u0 = args.inc[2 * idx], u1 = args.inc[2 * idx + 1];
        const F128 s0u0 = xs ? u0 : F128{0, 0};
        const F128 s1u1 = ys ? u1 : F128{0, 0};
        const F128 su2 = xs != ys ? add(u0, u1) : F128{0, 0};
        const F128 su[3] = {s0u0, add(add(s1u1, s0u0), su2), su2};
        value_quartic_su(args, vc, mul, idx, ra0, ra1, su, sums);
      }
    };
    unsigned queued = 0;
    for (uint64_t base = warp_id * 32; base < args.pairs; base += total_warps * 32) {
      const uint64_t i = base + lane;
      F128 pair = {0, 0};
      bool active = false;
      if (i < args.pairs) {
        pair = args.trace[i];
        const uint64_t a0 = pair.lo & ~kStore, a1 = pair.hi & ~kStore;
        if (((a0 | a1) >> args.point_bits) != 0) __trap();
        active = ((pair.lo | pair.hi) & kStore) != 0;
      }
      const unsigned mask = __ballot_sync(0xffffffffu, active);
      if (mask != 0) {
        const unsigned rank = __popc(mask & below);
        if (active) {
          q_idx[warp][queued + rank] = i;
          q_trace[warp][queued + rank] = pair;
        }
        queued += __popc(mask);
        __syncwarp();
        if (queued >= 32) {
          flush(32);
          __syncwarp();
          queued -= 32;
          if (lane < queued) {
            q_idx[warp][lane] = q_idx[warp][32 + lane];
            q_trace[warp][lane] = q_trace[warp][32 + lane];
          }
          __syncwarp();
        }
      }
    }
    if (queued > 0) flush(queued);
  } else {
    for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
      const F128 pair = args.trace[i];
      const uint64_t x_word = pair.lo, y_word = pair.hi;
      const bool xs = (x_word & kStore) != 0, ys = (y_word & kStore) != 0;
      const uint64_t a0 = x_word & ~kStore, a1 = y_word & ~kStore;
      const F128 ra0 =
          point_weight_cached(mul, args.weights, args.point_lo, args.point_bits, a0, w_zero);
      const F128 ra1 =
          a0 == a1
              ? ra0
              : point_weight_cached(mul, args.weights, args.point_lo, args.point_bits, a1, w_zero);
      const F128 u0 = args.inc[2 * i], u1 = args.inc[2 * i + 1];
      args.a[0][2 * i] = ra0;
      args.a[0][2 * i + 1] = ra1;
      args.a[1][2 * i] = F128{xs ? 1u : 0u, 0};
      args.a[1][2 * i + 1] = F128{ys ? 1u : 0u, 0};
      args.a[2][2 * i] = u0;
      args.a[2][2 * i + 1] = u1;
      if (!xs && !ys) continue;
      const F128 s0u0 = xs ? u0 : F128{0, 0};
      const F128 s1u1 = ys ? u1 : F128{0, 0};
      const F128 su2 = xs != ys ? add(u0, u1) : F128{0, 0};
      const F128 su[3] = {s0u0, add(add(s1u1, s0u0), su2), su2};
      value_quartic_su(args, vc, mul, i, ra0, ra1, su, sums);
    }
  }
  value_finish(args, mul, alpha, beta, sums);
}

// Round 1 (`kDecodeBind`): when `write == 0` (`rounds >= 3`), compacts store-bearing
// 4-cycle quads in per-warp SMEM, skipping `inc` loads and `weights` lookups on inactive quads.
__global__ void __launch_bounds__(kBlockThreads, 2)
    value_decode1_kernel(RamValueArgs args, F128Mul mul) {
  F128 r, alpha, beta;
  ValueConsts vc;
  value_init(args, mul, r, alpha, beta, vc);
  F128 sums[5] = {};
  const F128 w_zero = mul(args.weights[0], args.weights[uint64_t(1) << args.point_lo]);
  if (args.write == 0) {
    __shared__ uint64_t q_idx[kWarps][64];
    __shared__ F128 q_t0[kWarps][64];
    __shared__ F128 q_t1[kWarps][64];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    auto flush = [&](unsigned count) {
      if (lane < count) {
        const uint64_t idx = q_idx[warp][lane];
        const F128 t0 = q_t0[warp][lane], t1 = q_t1[warp][lane];
        const F128 ra0 = bind_ra_pair(args, mul, t0.lo, t0.hi, r, w_zero);
        const F128 ra1 = bind_ra_pair(args, mul, t1.lo, t1.hi, r, w_zero);
        const F128 s0 = bind_store_pair(t0.lo, t0.hi, r);
        const F128 s1 = bind_store_pair(t1.lo, t1.hi, r);
        const F128 u0 = bind_if_diff(mul, args.inc[4 * idx], args.inc[4 * idx + 1], r);
        const F128 u1 = bind_if_diff(mul, args.inc[4 * idx + 2], args.inc[4 * idx + 3], r);
        F128 su[3];
        quadratic(mul, s0, s1, u0, u1, su);
        value_quartic_su(args, vc, mul, idx, ra0, ra1, su, sums);
      }
    };
    unsigned queued = 0;
    for (uint64_t base = warp_id * 32; base < args.pairs; base += total_warps * 32) {
      uint64_t i;
      F128 t0 = {0, 0}, t1 = {0, 0};
      bool in_range;
      if (base + 32 <= args.pairs) {
        in_range = true;
        i = base + pair_offset;
        pair_32(args.trace[2 * base + lane], args.trace[2 * base + 32 + lane], lane, t0, t1);
      } else {
        i = base + lane;
        in_range = i < args.pairs;
        if (in_range) {
          t0 = args.trace[2 * i];
          t1 = args.trace[2 * i + 1];
        }
      }
      bool active = false;
      if (in_range) {
        const uint64_t a_or =
            (t0.lo & ~kStore) | (t0.hi & ~kStore) | (t1.lo & ~kStore) | (t1.hi & ~kStore);
        if ((a_or >> args.point_bits) != 0) __trap();
        active = ((t0.lo | t0.hi | t1.lo | t1.hi) & kStore) != 0;
      }
      const unsigned mask = __ballot_sync(0xffffffffu, active);
      if (mask != 0) {
        const unsigned rank = __popc(mask & below);
        if (active) {
          q_idx[warp][queued + rank] = i;
          q_t0[warp][queued + rank] = t0;
          q_t1[warp][queued + rank] = t1;
        }
        queued += __popc(mask);
        __syncwarp();
        if (queued >= 32) {
          flush(32);
          __syncwarp();
          queued -= 32;
          if (lane < queued) {
            q_idx[warp][lane] = q_idx[warp][32 + lane];
            q_t0[warp][lane] = q_t0[warp][32 + lane];
            q_t1[warp][lane] = q_t1[warp][32 + lane];
          }
          __syncwarp();
        }
      }
    }
    if (queued > 0) flush(queued);
  } else {
    for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
      const F128 p0 = args.trace[2 * i], p1 = args.trace[2 * i + 1];
      const F128 ra0 = bind_ra_pair(args, mul, p0.lo, p0.hi, r, w_zero);
      const F128 ra1 = bind_ra_pair(args, mul, p1.lo, p1.hi, r, w_zero);
      const F128 s0 = bind_store_pair(p0.lo, p0.hi, r);
      const F128 s1 = bind_store_pair(p1.lo, p1.hi, r);
      const F128 u0 = bind(mul, args.inc[4 * i], args.inc[4 * i + 1], r);
      const F128 u1 = bind(mul, args.inc[4 * i + 2], args.inc[4 * i + 3], r);
      args.a[0][2 * i] = ra0;
      args.a[0][2 * i + 1] = ra1;
      args.a[1][2 * i] = s0;
      args.a[1][2 * i + 1] = s1;
      args.a[2][2 * i] = u0;
      args.a[2][2 * i + 1] = u1;
      if ((s0.lo | s0.hi | s1.lo | s1.hi) == 0) continue;
      F128 su[3];
      quadratic(mul, s0, s1, u0, u1, su);
      value_quartic_su(args, vc, mul, i, ra0, ra1, su, sums);
    }
  }
  value_finish(args, mul, alpha, beta, sums);
}

// Round 2 (`kDecodeBind2`): materializes `b` at `T/4` from raw trace, reusing the register
// value member's already-bound `[Store, Inc]` banks when `shared_su[0] != nullptr`.
__global__ void __launch_bounds__(kBlockThreads, 2)
    value_decode2_kernel(RamValueArgs args, F128Mul mul) {
  F128 r1, alpha, beta;
  ValueConsts vc;
  value_init(args, mul, r1, alpha, beta, vc);
  const F128 r0 = *args.challenge0;
  const bool shared = args.shared_su[0] != nullptr;
  F128 sums[5] = {};
  const F128 w_zero = mul(args.weights[0], args.weights[uint64_t(1) << args.point_lo]);
  if (args.pairs >= 32 && (args.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    const int src = lane < 16 ? int(2 * lane) : int(2 * (lane - 16) + 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < args.pairs;
         pair_base += total_warps * 32) {
      const uint64_t out_base = 2 * pair_base;
      const uint64_t trace_base = 2 * out_base;
      F128 p0, p1, p2, p3;
      pair_32(args.trace[trace_base + lane], args.trace[trace_base + 32 + lane], lane, p0, p1);
      const F128 ra0_p =
          bind_if_diff(mul, bind_ra_pair(args, mul, p0.lo, p0.hi, r0, w_zero),
                       bind_ra_pair(args, mul, p1.lo, p1.hi, r0, w_zero), r1);
      const F128 ra0 = shuffle_idx(ra0_p, src);
      pair_32(args.trace[trace_base + 64 + lane], args.trace[trace_base + 96 + lane], lane, p2, p3);
      const F128 ra1_p =
          bind_if_diff(mul, bind_ra_pair(args, mul, p2.lo, p2.hi, r0, w_zero),
                       bind_ra_pair(args, mul, p3.lo, p3.hi, r0, w_zero), r1);
      const F128 ra1 = shuffle_idx(ra1_p, src);
      args.b[0][out_base + lane] = ra0;
      args.b[0][out_base + 32 + lane] = ra1;
      F128 s0, s1, u0, u1;
      if (shared) {
        s0 = args.shared_su[0][out_base + lane];
        s1 = args.shared_su[0][out_base + 32 + lane];
        if (__any_sync(0xffffffffu, (s0.lo | s0.hi | s1.lo | s1.hi) != 0)) {
          u0 = args.shared_su[1][out_base + lane];
          u1 = args.shared_su[1][out_base + 32 + lane];
          F128 x0, y0, x1, y1, x2, y2;
          pair_32(ra0, ra1, lane, x0, y0);
          pair_32(s0, s1, lane, x1, y1);
          pair_32(u0, u1, lane, x2, y2);
          if ((x1.lo | x1.hi | y1.lo | y1.hi) != 0) {
            F128 su[3];
            quadratic(mul, x1, y1, x2, y2, su);
            value_quartic_su(args, vc, mul, pair_base + pair_offset, x0, y0, su, sums);
          }
        }
      } else {
        const F128 s0_p =
            bind_if_diff(mul, bind_store_pair(p0.lo, p0.hi, r0),
                         bind_store_pair(p1.lo, p1.hi, r0), r1);
        const F128 s1_p =
            bind_if_diff(mul, bind_store_pair(p2.lo, p2.hi, r0),
                         bind_store_pair(p3.lo, p3.hi, r0), r1);
        s0 = shuffle_idx(s0_p, src);
        s1 = shuffle_idx(s1_p, src);
        const uint64_t elem_base = 8 * pair_base;
        u0 = bind_quarter_32(mul, args.inc, elem_base, r0, r1, lane);
        u1 = bind_quarter_32(mul, args.inc, elem_base + 128, r0, r1, lane);
        args.b[1][out_base + lane] = s0;
        args.b[1][out_base + 32 + lane] = s1;
        args.b[2][out_base + lane] = u0;
        args.b[2][out_base + 32 + lane] = u1;
        if (__any_sync(0xffffffffu, (s0.lo | s0.hi | s1.lo | s1.hi) != 0)) {
          F128 x0, y0, x1, y1, x2, y2;
          pair_32(ra0, ra1, lane, x0, y0);
          pair_32(s0, s1, lane, x1, y1);
          pair_32(u0, u1, lane, x2, y2);
          if ((x1.lo | x1.hi | y1.lo | y1.hi) != 0) {
            F128 su[3];
            quadratic(mul, x1, y1, x2, y2, su);
            value_quartic_su(args, vc, mul, pair_base + pair_offset, x0, y0, su, sums);
          }
        }
      }
    }
  } else {
    for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
      const F128 p0 = args.trace[4 * i], p1 = args.trace[4 * i + 1];
      const F128 p2 = args.trace[4 * i + 2], p3 = args.trace[4 * i + 3];
      const F128 ra0 =
          bind_if_diff(mul, bind_ra_pair(args, mul, p0.lo, p0.hi, r0, w_zero),
                       bind_ra_pair(args, mul, p1.lo, p1.hi, r0, w_zero), r1);
      const F128 ra1 =
          bind_if_diff(mul, bind_ra_pair(args, mul, p2.lo, p2.hi, r0, w_zero),
                       bind_ra_pair(args, mul, p3.lo, p3.hi, r0, w_zero), r1);
      args.b[0][2 * i] = ra0;
      args.b[0][2 * i + 1] = ra1;
      F128 s0, s1, u0, u1;
      if (shared) {
        s0 = args.shared_su[0][2 * i];
        s1 = args.shared_su[0][2 * i + 1];
        u0 = args.shared_su[1][2 * i];
        u1 = args.shared_su[1][2 * i + 1];
      } else {
        s0 = bind_if_diff(mul, bind_store_pair(p0.lo, p0.hi, r0),
                          bind_store_pair(p1.lo, p1.hi, r0), r1);
        s1 = bind_if_diff(mul, bind_store_pair(p2.lo, p2.hi, r0),
                          bind_store_pair(p3.lo, p3.hi, r0), r1);
        const uint64_t eb = 8 * i;
        u0 = bind_if_diff(mul, bind_if_diff(mul, args.inc[eb], args.inc[eb + 1], r0),
                          bind_if_diff(mul, args.inc[eb + 2], args.inc[eb + 3], r0), r1);
        u1 = bind_if_diff(mul, bind_if_diff(mul, args.inc[eb + 4], args.inc[eb + 5], r0),
                          bind_if_diff(mul, args.inc[eb + 6], args.inc[eb + 7], r0), r1);
        args.b[1][2 * i] = s0;
        args.b[1][2 * i + 1] = s1;
        args.b[2][2 * i] = u0;
        args.b[2][2 * i + 1] = u1;
      }
      if ((s0.lo | s0.hi | s1.lo | s1.hi) == 0) continue;
      F128 su[3];
      quadratic(mul, s0, s1, u0, u1, su);
      value_quartic_su(args, vc, mul, i, ra0, ra1, su, sums);
    }
  }
  value_finish(args, mul, alpha, beta, sums);
}

// Rounds `>= 3` (`kFused`): binds `Ra` from `a[0]` into `b[0]` and reuses already-bound
// `[Store, Inc]` banks when `shared_su[0] != nullptr` (else binds all three columns).
__global__ void __launch_bounds__(kBlockThreads, 2)
    value_fused_kernel(RamValueArgs args, F128Mul mul) {
  F128 r, alpha, beta;
  ValueConsts vc;
  value_init(args, mul, r, alpha, beta, vc);
  const bool shared = args.shared_su[0] != nullptr;
  F128 sums[5] = {};
  if (args.pairs >= 32 && (args.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < args.pairs;
         pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      const F128 ra0 = bind_half_32(mul, args.a[0], elem_base, r, lane);
      const F128 ra1 = bind_half_32(mul, args.a[0], elem_base + 64, r, lane);
      args.b[0][out_base + lane] = ra0;
      args.b[0][out_base + 32 + lane] = ra1;
      F128 s0, s1;
      if (shared) {
        s0 = args.shared_su[0][out_base + lane];
        s1 = args.shared_su[0][out_base + 32 + lane];
        if (__any_sync(0xffffffffu, (s0.lo | s0.hi | s1.lo | s1.hi) != 0)) {
          const F128 u0 = args.shared_su[1][out_base + lane];
          const F128 u1 = args.shared_su[1][out_base + 32 + lane];
          F128 x0, y0, x1, y1, x2, y2;
          pair_32(ra0, ra1, lane, x0, y0);
          pair_32(s0, s1, lane, x1, y1);
          pair_32(u0, u1, lane, x2, y2);
          if ((x1.lo | x1.hi | y1.lo | y1.hi) != 0) {
            F128 su[3];
            quadratic(mul, x1, y1, x2, y2, su);
            value_quartic_su(args, vc, mul, pair_base + pair_offset, x0, y0, su, sums);
          }
        }
      } else {
        s0 = bind_half_32(mul, args.a[1], elem_base, r, lane);
        s1 = bind_half_32(mul, args.a[1], elem_base + 64, r, lane);
        args.b[1][out_base + lane] = s0;
        args.b[1][out_base + 32 + lane] = s1;
        const F128 u0 = bind_half_32(mul, args.a[2], elem_base, r, lane);
        const F128 u1 = bind_half_32(mul, args.a[2], elem_base + 64, r, lane);
        args.b[2][out_base + lane] = u0;
        args.b[2][out_base + 32 + lane] = u1;
        if (__any_sync(0xffffffffu, (s0.lo | s0.hi | s1.lo | s1.hi) != 0)) {
          F128 x0, y0, x1, y1, x2, y2;
          pair_32(ra0, ra1, lane, x0, y0);
          pair_32(s0, s1, lane, x1, y1);
          pair_32(u0, u1, lane, x2, y2);
          if ((x1.lo | x1.hi | y1.lo | y1.hi) != 0) {
            F128 su[3];
            quadratic(mul, x1, y1, x2, y2, su);
            value_quartic_su(args, vc, mul, pair_base + pair_offset, x0, y0, su, sums);
          }
        }
      }
    }
  } else {
    for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
      const F128* ra_from = args.a[0] + 4 * i;
      const F128 ra0 = bind(mul, ra_from[0], ra_from[1], r);
      const F128 ra1 = bind(mul, ra_from[2], ra_from[3], r);
      args.b[0][2 * i] = ra0;
      args.b[0][2 * i + 1] = ra1;
      F128 s0, s1, u0, u1;
      if (shared) {
        s0 = args.shared_su[0][2 * i];
        s1 = args.shared_su[0][2 * i + 1];
        u0 = args.shared_su[1][2 * i];
        u1 = args.shared_su[1][2 * i + 1];
      } else {
        const F128* s_from = args.a[1] + 4 * i;
        const F128* u_from = args.a[2] + 4 * i;
        s0 = bind(mul, s_from[0], s_from[1], r);
        s1 = bind(mul, s_from[2], s_from[3], r);
        u0 = bind(mul, u_from[0], u_from[1], r);
        u1 = bind(mul, u_from[2], u_from[3], r);
        args.b[1][2 * i] = s0;
        args.b[1][2 * i + 1] = s1;
        args.b[2][2 * i] = u0;
        args.b[2][2 * i + 1] = u1;
      }
      if ((s0.lo | s0.hi | s1.lo | s1.hi) == 0) continue;
      F128 su[3];
      quadratic(mul, s0, s1, u0, u1, su);
      value_quartic_su(args, vc, mul, i, ra0, ra1, su, sums);
    }
  }
  value_finish(args, mul, alpha, beta, sums);
}

// Cooperative value round helper used by `ram/providers.cuh`.
__device__ void value_terms(const RamValueArgs& args, const F128Mul& mul, F128 r, F128 alpha,
                            F128 beta, F128 (&sums)[5]) {
  const ValueConsts vc = make_value_consts(args, mul, alpha, beta);
  const bool write = args.mode == kFused || args.write != 0;
  const F128 w_zero = mul(args.weights[0], args.weights[uint64_t(1) << args.point_lo]);
  for (uint64_t i = global_thread(); i < args.pairs; i += grid_stride()) {
    F128 zero[3], one[3];
    if (args.mode == kDecode) {
      const F128 pair = args.trace[i];
      const uint64_t x_word = pair.lo, y_word = pair.hi;
      const bool xs = (x_word & kStore) != 0, ys = (y_word & kStore) != 0;
      const uint64_t a0 = x_word & ~kStore, a1 = y_word & ~kStore;
      if (!write && !xs && !ys) {
        if (((a0 | a1) >> args.point_bits) != 0) __trap();
        continue;
      }
      zero[0] = point_weight_cached(mul, args.weights, args.point_lo, args.point_bits, a0, w_zero);
      one[0] = a0 == a1
                   ? zero[0]
                   : point_weight_cached(mul, args.weights, args.point_lo, args.point_bits, a1,
                                         w_zero);
      zero[1] = F128{xs ? 1u : 0u, 0};
      one[1] = F128{ys ? 1u : 0u, 0};
      zero[2] = args.inc[2 * i];
      one[2] = args.inc[2 * i + 1];
      if (write) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          args.a[c][2 * i] = zero[c];
          args.a[c][2 * i + 1] = one[c];
        }
      }
      if (!xs && !ys) continue;
    } else if (args.mode == kDecodeBind) {
      const F128 p0 = args.trace[2 * i], p1 = args.trace[2 * i + 1];
      zero[0] = bind_ra_pair(args, mul, p0.lo, p0.hi, r, w_zero);
      one[0] = bind_ra_pair(args, mul, p1.lo, p1.hi, r, w_zero);
      zero[1] = bind_store_pair(p0.lo, p0.hi, r);
      one[1] = bind_store_pair(p1.lo, p1.hi, r);
      zero[2] = bind(mul, args.inc[4 * i], args.inc[4 * i + 1], r);
      one[2] = bind(mul, args.inc[4 * i + 2], args.inc[4 * i + 3], r);
      if (write) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          args.a[c][2 * i] = zero[c];
          args.a[c][2 * i + 1] = one[c];
        }
      }
      if ((zero[1].lo | zero[1].hi | one[1].lo | one[1].hi) == 0) continue;
    } else {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const F128* from = args.a[c] + 4 * i;
        zero[c] = bind(mul, from[0], from[1], r);
        one[c] = bind(mul, from[2], from[3], r);
        args.b[c][2 * i] = zero[c];
        args.b[c][2 * i + 1] = one[c];
      }
      if ((zero[1].lo | zero[1].hi | one[1].lo | one[1].hi) == 0) continue;
    }
    F128 su[3];
    quadratic(mul, zero[1], one[1], zero[2], one[2], su);
    value_quartic_su(args, vc, mul, i, zero[0], one[0], su, sums);
  }
}

unsigned chunk_grid(uint64_t entries) {
  const uint64_t chunks = (entries + kChunk - 1) / kChunk;
  return unsigned(chunks == 0 ? 1 : (chunks < kMaxBlocks ? chunks : kMaxBlocks));
}

#include "ram/history.cuh"
#include "ram/prepare.cuh"
#include "ram/ports.cuh"
#include "ram/prefix.cuh"
#include "ram/weights.cuh"
#include "ram/rounds.cuh"
#include "ram/joint.cuh"
#include "ram/providers.cuh"

}  // namespace bjg

using namespace bjg;

// Clears the reduction counter before a member's first reduction, in stream order.
extern "C" int bjg_ram_reset(const RamResetArgs* args, void* stream) {
  return cudaMemsetAsync(args->counter, 0, sizeof(F128), cudaStream_t(stream));
}

extern "C" int bjg_ram_pair(const RamPairArgs* args, void* stream) {
  const unsigned grid = args->mode == kFused ? grid_for(args->pairs) : chunk_grid(args->source.entries);
  pair_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_terminal(const RamTerminalArgs* args, void* stream) {
  terminal_kernel<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_point(const RamPointArgs* args, void* stream) {
  const uint64_t total = (uint64_t(1) << args->lo_bits) + (uint64_t(1) << (args->bits - args->lo_bits));
  point_kernel<<<grid_for(total), kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_words(const RamWordsArgs* args, void* stream) {
  words_kernel<<<grid_for(args->count), kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_chunks(const RamChunkArgs* args, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (args->scan != 0) {
    chunk_scan_kernel<<<1, kBlockThreads, 0, s>>>(*args);
  } else {
    chunk_sums_kernel<<<chunk_grid(args->source.entries), kBlockThreads, 0, s>>>(*args, multiplier());
  }
  return cudaGetLastError();
}

extern "C" int bjg_ram_value(const RamValueArgs* args, void* stream) {
  const unsigned grid = grid_for(args->pairs);
  const cudaStream_t s = cudaStream_t(stream);
  const F128Mul m = multiplier();
  switch (args->mode) {
    case kDecode:
      value_decode0_kernel<<<grid, kBlockThreads, 0, s>>>(*args, m);
      break;
    case kDecodeBind:
      value_decode1_kernel<<<grid, kBlockThreads, 0, s>>>(*args, m);
      break;
    case kDecodeBind2:
      if (args->challenge0 == nullptr) return int(cudaErrorInvalidValue);
      value_decode2_kernel<<<grid, kBlockThreads, 0, s>>>(*args, m);
      break;
    case kFused:
      value_fused_kernel<<<grid, kBlockThreads, 0, s>>>(*args, m);
      break;
    default:
      return int(cudaErrorInvalidValue);
  }
  return cudaGetLastError();
}

namespace bjg {

struct RamAddressMessageArgs {
  const F128* partials;
  F128* state;
  const F128* previous;
  const F128* coefficient;
  F128* out;
  uint64_t initial_claim[2];
  const F128* status;
  uint32_t grid, mode;
  const F128* q;
  uint32_t round, pad;
};

static_assert(sizeof(RamAddressMessageArgs) == 11 * 8);

// RamEngine::port_address_message in ascending monomial order. The scan
// includes the suffix of eq(q, address). The draws supply its prefix.
__device__ void port_address_wire(const F128Mul& mul, F128* m, F128 prefix, F128* out) {
  for (unsigned i = 3; i < 7; ++i) m[i] = mul(prefix, m[i]);
  const F128 message[] = {add(m[0], m[3]), add(m[1], m[4]), add(add(m[2], m[1]), m[5]), m[6]};
  wire::stage(out, message, 3);
}

__global__ void ram_address_message_kernel(RamAddressMessageArgs args, F128Mul mul) {
  if (args.status->lo) {
    if (threadIdx.x < (args.mode >= 3 ? 4u : 3u)) args.out[threadIdx.x] = {};
    return;
  }
  __shared__ F128 warp_sums[kWarps][32];
  const unsigned width = args.mode == 6 ? 31
                       : args.mode == 4 ? 13
                       : args.mode == 3 ? 7
                       : (args.mode == 5 || args.mode == 7) ? 4
                       : args.mode == 1 ? 8
                       : args.mode == 0 ? 2 : 0;
  if (width != 0 && args.grid != 0) {
    // 32 contiguous slots per row = 512 B, coalesced across each warp.
    const unsigned slot = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    F128 sum = {};
    if (slot < width) {
      for (unsigned i = warp; i < args.grid; i += blockDim.x >> 5)
        sum = add(sum, args.partials[32 * uint64_t(i) + slot]);
    }
    warp_sums[warp][slot] = sum;
    __syncthreads();
  }
  if (threadIdx.x != 0) return;
  F128 moments[31] = {};
  if (width != 0 && args.grid != 0) {
    const unsigned nwarps = blockDim.x >> 5;
    for (unsigned s = 0; s < width; ++s) {
      F128 total = {};
      for (unsigned w = 0; w < nwarps; ++w) total = add(total, warp_sums[w][s]);
      moments[s] = total;
    }
  }
  const F128 coefficient = *args.coefficient;
  if (args.mode >= 3) {
    F128 prefix{1, 0};
    if (args.q && args.round != 0) {
      const F128 factor = add(F128{1, 0}, add(args.q[args.round - 1], *args.previous));
      prefix = mul(args.state[0], factor);
    }
    args.state[0] = prefix;
    F128 port_moments[7];
    if (args.mode == 3) {
      for (unsigned i = 0; i < 7; ++i) port_moments[i] = moments[i];
    } else if (args.mode == 4) {
      for (unsigned i = 0; i < 9; ++i) args.state[1 + i] = moments[i];
      wire::first_port_bit(moments, port_moments);
      for (unsigned i = 0; i < 4; ++i) port_moments[3 + i] = moments[9 + i];
    } else if (args.mode == 6) {
      for (unsigned i = 0; i < 27; ++i) args.state[1 + i] = moments[i];
      wire::first_port_bit_3(moments, port_moments);
      for (unsigned i = 0; i < 4; ++i) port_moments[3 + i] = moments[27 + i];
    } else if (args.mode == 7) {
      F128 contracted[9];
      wire::contract_port_bit_3(args.state + 1, *args.previous, mul, contracted);
      for (unsigned i = 0; i < 9; ++i) args.state[1 + i] = contracted[i];
      wire::first_port_bit(contracted, port_moments);
      for (unsigned i = 0; i < 4; ++i) port_moments[3 + i] = moments[i];
    } else {
      wire::second_port_bit(args.state + 1, *args.previous, mul, port_moments);
      for (unsigned i = 0; i < 4; ++i) port_moments[3 + i] = moments[i];
    }
    F128 message[4];
    port_address_wire(mul, port_moments, prefix, message);
    for (unsigned i = 0; i < 4; ++i) args.out[i] = mul(coefficient, message[i]);
    return;
  }
  F128 claim = mul(coefficient, F128{args.initial_claim[0], args.initial_claim[1]});
  if (args.previous != nullptr) {
    const F128 r = *args.previous;
    claim = wire::bind(mul, args.state + 8, 2, r);
  }
  F128 low = moments[0], cross = moments[1];
  if (args.mode == 1) {
    // D_00,D_10,D_01,EX0,EX1,EY0,EY1,CROSS from the four-corner scan.
    for (unsigned i = 0; i < 8; ++i) args.state[i] = moments[i];
    low = add(moments[0], moments[2]);
    cross = add(moments[3], moments[4]);
  } else if (args.mode == 2) {
    const F128 r = *args.previous;
    const F128 sq = mul(r, r);
    const F128* m = args.state;
    low = add(m[0], add(mul(r, m[3]), mul(sq, add(add(m[0], m[1]), m[3]))));
    cross = add(m[5], add(mul(r, m[7]), mul(sq, add(add(m[5], m[6]), m[7]))));
  }
  low = mul(coefficient, low);
  cross = mul(coefficient, cross);
  // The two Boolean endpoint evaluations sum to the current claim.
  // Staging order is constant, quadratic, then the omitted linear term.
  const F128 leading = add(claim, cross);
  args.out[0] = args.state[8] = low;
  args.out[1] = args.state[9] = leading;
  args.out[2] = args.state[10] = cross;
}

}  // namespace bjg

extern "C" int bjg_ram_address_message(const RamAddressMessageArgs* args, void* stream) {
  const unsigned threads =
      (args->mode == 2 || ((args->mode == 5 || args->mode == 7) && args->grid == 0))
          ? 32
          : kBlockThreads;
  ram_address_message_kernel<<<1, threads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

#include "ram/resident.cuh"
