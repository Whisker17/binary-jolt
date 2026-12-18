#pragma once

namespace bjg {
// The verifier draws q for each plan with a writer, even if the only
// populated stream is the crossing load (kind 1).
inline bool declared_writer(const HistoryStreams& streams) {
  for (unsigned i = 0; i < streams.count; ++i)
    if (streams.streams[i].kind != 1) return true;
  return false;
}

struct RamAddressControlArgs {
  const F128* draws[32];
  F128* phase_eq;
  F128* address_eq;
  F128* binds;
  F128* protection;
  const F128* ranges;
  const F128* gamma;
  const F128* q;
  uint32_t phase, round, recent, ranges_count, new_phase, address_bits;
};

__host__ __device__ inline uint64_t ram_split_size(unsigned bits) {
  return (uint64_t(1) << (bits / 2)) + (uint64_t(1) << (bits - bits / 2));
}

template <class Coordinate>
__device__ inline void ram_address_eq(const F128Mul& mul, Coordinate draw,
                               unsigned bits, F128* table) {
  __shared__ F128 s_coords[32];
  if (threadIdx.x < bits) s_coords[threadIdx.x] = draw(threadIdx.x);
  __syncthreads();
  const unsigned low = bits / 2;
  const uint64_t low_count = uint64_t(1) << low;
  const uint64_t total = ram_split_size(bits);
  for (uint64_t i = global_thread(); i < total; i += grid_stride()) {
    const bool high_half = i >= low_count;
    const unsigned first = high_half ? low : 0;
    const unsigned last = high_half ? bits : low;
    const uint64_t index = high_half ? i - low_count : i;
    F128 value{1, 0};
    for (unsigned bit = first; bit < last; ++bit) {
      const F128 x = s_coords[bit];
      const F128 factor = bjc::f128_add(x, F128{1u ^ ((index >> (bit - first)) & 1u), 0});
      value = mul(value, factor);
    }
    table[i] = value;
  }
  __syncthreads();
}

__device__ inline void address_controls(const RamAddressControlArgs& args, F128Mul mul) {
  ram_address_eq(mul, [&](unsigned bit) { return *args.draws[bit]; }, args.round, args.address_eq);
  // Checkpoints has consumed phase_eq. Its allocation now fits both halves
  // of the remaining protection suffix, including the zero-bit identity.
  if (args.q && args.ranges_count)
    ram_address_eq(mul, [&](unsigned bit) { return args.q[args.round + 1 + bit]; },
                   args.address_bits - args.round - 1, args.phase_eq);
  const uint64_t i = global_thread();
  if (i < args.recent) args.binds[i] = *args.draws[args.round - args.recent + i];
  if (args.ranges_count == 0) return;
  const F128 gamma = *args.gamma;
  if (i == 0) args.protection[0] = gamma;
  if (i >= 2u * args.ranges_count) return;
  // Restrict one boundary of the public word mask at the bound low bits.
  const F128 range = args.ranges[i / 2];
  uint64_t boundary = (i & 1) ? range.hi : range.lo;
  F128 low{0, 0};
  for (unsigned bit = 0; bit < args.round; ++bit) {
    const F128 x = *args.draws[bit];
    const F128 other = bjc::f128_add(F128{1, 0}, x);
    low = (boundary & 1) ? bjc::f128_add(other, mul(x, low)) : mul(other, low);
    boundary >>= 1;
  }
  args.protection[1 + 2 * i] = F128{boundary, 0};
  args.protection[2 + 2 * i] = mul(gamma, low);
}

}  // namespace bjg

namespace grouped_ram {
using bjg::RawHistory;

using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;
using bjc::shuffle_xor;
struct RamPortArgs {
  uint64_t cycles, occurrences, reads, writers, deltas, q;
  uint64_t entries, occupied_cycles, read_count, writer_count;
  F128 q_prefix;
};
struct RamPortCycleArgs {
  uint64_t groups, family_offsets, family_groups, projected;
  uint64_t group_reads, prefixes, writer_cycles, writer_weights;
  uint64_t group_count, family_count, writer_groups, writer_families;
  F128 eq_prefix, point;
};
struct RamArgs {
  uint64_t p[25];
  uint64_t n[13];
  uint32_t x[32];
  F128 suffix_mass;
  RamPortArgs ports;
  RamPortCycleArgs port_cycle;
};
static_assert(sizeof(RamArgs) == 672, "RamArgs ABI");

struct AddressStage {
  RamArgs args;
  RawHistory raw;
  bjg::RamAddressControlArgs controls;
};
static_assert(sizeof(AddressStage) == 1848);

// Read publishes the low draws only after successful binds. Blocks publishes
// a second stamp with the weight table. The stream orders both consumers
// before the driver can reuse that table for protection.
struct PhaseLease {
  uint64_t* progress;
  uint64_t generation, invocation;

  __device__ void begin() const {
    progress[0] = generation;
    progress[1] = invocation;
    progress[2] = 0;
    for (unsigned i = 3; i < 10; ++i) progress[i] = 0;
  }
  __device__ bool draws_ready(unsigned draws) const {
    return progress[0] == generation && progress[1] == invocation && progress[2] == draws;
  }
  __device__ void publish_weights(unsigned draws) const {
    progress[3] = generation;
    progress[4] = invocation;
    progress[5] = draws;
  }
  __device__ bool weights_ready(unsigned draws) const {
    return draws_ready(draws) && progress[3] == generation &&
           progress[4] == invocation && progress[5] == draws;
  }
};

namespace {
// All failures in the current enqueue have the same op index. The following
// message and interpreter kernels observe the status after the stream edge.
__device__ void reject_history(const RamArgs &a, const RawHistory &raw) {
  if (raw.families.fault) raw.families.reject();
  auto *fault = reinterpret_cast<unsigned long long *>(raw.status);
  if (atomicCAS(fault, 0ull, 1ull + a.x[21]) == 0)
    fault[1] = 4;
}
__device__ bool failed_history(const RawHistory &raw) {
  return raw.status && *reinterpret_cast<const uint64_t *>(raw.status);
}
__device__ uint64_t native_delta(const RawHistory &raw, uint64_t cycle) {
  return reinterpret_cast<const uint64_t *>(raw.native_inc)[cycle];
}
__device__ uint64_t native_old(const RawHistory &raw, uint64_t cycle) {
  return reinterpret_cast<const uint64_t *>(raw.native_old)[cycle];
}
__device__ F128 *f(const RamArgs &a, int i) {
  return reinterpret_cast<F128 *>(a.p[i]);
}
__device__ uint64_t *u(const RamArgs &a, int i) {
  return reinterpret_cast<uint64_t *>(a.p[i]);
}
__device__ F128 zero() { return {0, 0}; }
__device__ F128 eq(const RamArgs &a, int slot, uint32_t low, uint64_t index) {
  return f128_mul(f(a, slot)[index & ((1ull << low) - 1)],
                  f(a, slot)[(1ull << low) + (index >> low)]);
}
__device__ bool store(const RamArgs &a, uint64_t c) {
  return reinterpret_cast<const uint8_t *>(a.p[24])[c * a.x[15]] != 0;
}
__device__ __forceinline__ F128 lift(const RamArgs &a, uint64_t word) {
  const F128 *weights = f(a, 13);
  F128 sum = zero();
  while (word != 0) {
    sum = f128_add(sum, weights[__ffsll(static_cast<long long>(word)) - 1]);
    word &= word - 1;
  }
  return sum;
}
__device__ F128 lower(const RamArgs &a, uint64_t address) {
  return eq(a, 10, a.x[6], address & ((1ull << a.x[0]) - 1));
}
__device__ F128 global(const RamArgs &a, uint64_t address) {
  return eq(a, 12, a.x[8], address & ((1ull << a.x[2]) - 1));
}
__device__ uint64_t initial_address(const RamArgs &a, uint64_t i) { return a.x[31] ? i : u(a,7)[2*i]; }
__device__ uint64_t initial_word(const RamArgs &a, uint64_t i) { return u(a,7)[a.x[31] ? i : 2*i+1]; }
__device__ F128 lane_value(F128 v, unsigned lane) {
  return {uint64_t(__shfl_sync(0xffffffffu, unsigned(v.lo), lane)) |
              (uint64_t(__shfl_sync(0xffffffffu, unsigned(v.lo >> 32), lane)) << 32),
          uint64_t(__shfl_sync(0xffffffffu, unsigned(v.hi), lane)) |
              (uint64_t(__shfl_sync(0xffffffffu, unsigned(v.hi >> 32), lane)) << 32)};
}
__device__ F128 warp_prefix(F128 value) {
  unsigned lane = threadIdx.x & 31;
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    F128 previous = lane_value(value, lane >= offset ? lane - offset : 0);
    if (lane >= offset)
      value = f128_add(value, previous);
  }
  return value;
}
__device__ void xor_into(F128 *out, F128 value) {
  atomicXor(reinterpret_cast<unsigned long long *>(&out->lo),
            static_cast<unsigned long long>(value.lo));
  atomicXor(reinterpret_cast<unsigned long long *>(&out->hi),
            static_cast<unsigned long long>(value.hi));
}
__device__ __forceinline__ void xor_into_shared(F128 *out, F128 value) {
  if (value.lo)
    atomicXor(reinterpret_cast<unsigned long long *>(&out->lo),
              static_cast<unsigned long long>(value.lo));
  if (value.hi)
    atomicXor(reinterpret_cast<unsigned long long *>(&out->hi),
              static_cast<unsigned long long>(value.hi));
}

// The RAM index of cycle `c`, assembled from its decoded chunks. Chunk i's
// shift is byte i % 4 of x[16 + i / 4] (`RamArgs::shift_words`).
__device__ uint64_t decode(const RamArgs &a, uint64_t c) {
  uint64_t address = 0;
  for (unsigned i = 0; i < a.x[14]; i++)
    address |= uint64_t(reinterpret_cast<const uint8_t *>(a.p[23])[c * a.x[14] + i])
               << ((a.x[16 + i / 4] >> (8 * (i % 4))) & 0xffu);
  return address;
}
// Bits 0..30 hold a cycle or a compact weight index (N <= 2^31). Bit 31
// tags a merged nonzero read or, in the occupied layout, a port occurrence.
// Bits 32..62 hold the canonical word index.
constexpr uint64_t TAGGED_ROW = 1ull << 31;
// Bit 62 tags a compacted native idle/repeated-read weight in `f(a, 17)` when
// `ports_compact(a)` is active (`a.x[24] <= 30`, above all address bits).
constexpr uint64_t COMPACT_ROW = 1ull << 62;
// An indexed history with no occurrences still has a directory sentinel.
__host__ __device__ bool occupied(const RamArgs &a) {
  return a.ports.cycles != 0 || a.ports.read_count != 0;
}
__host__ __device__ bool ports_compact(const RamArgs &a) {
  return occupied(a) && a.x[22] != 0;
}
__device__ __forceinline__ uint64_t live_entries(const RamArgs &a) {
  return ports_compact(a) ? u(a, 3)[1] : a.ports.entries;
}
__device__ __forceinline__ uint64_t sort_chunks(const RamArgs &a) {
  return ports_compact(a) ? (u(a, 3)[1] + 4095) / 4096 : a.n[1];
}
__device__ __forceinline__ const uint64_t *sorted_records(const RamArgs &a) {
  return (a.x[30] == 0 && occupied(a)) ? u(a, 0) : u(a, 1);
}
__device__ uint64_t record(const RamArgs &a, uint64_t c, uint64_t address, bool stored,
                           bool tagged) {
  return c | (tagged ? TAGGED_ROW : 0) | ((address & ((1ull << a.x[24]) - 1)) << 32)
           | (uint64_t(stored) << 63);
}
__device__ uint64_t record_ref(uint64_t r) { return r & (TAGGED_ROW - 1); }
__device__ uint64_t record_address(const RamArgs &a, uint64_t r) { return (r >> 32) & ((1ull << a.x[24]) - 1); }
__device__ bool record_store(uint64_t r) { return r >> 63; }
__device__ F128 row_delta(const RamArgs &a, uint64_t r) {
  const F128 *deltas = occupied(a) && (r & TAGGED_ROW)
                           ? reinterpret_cast<const F128 *>(a.ports.deltas) : f(a, 8);
  return deltas[record_ref(r)];
}
__device__ uint64_t raw_delta(const RawHistory &raw, uint64_t r) {
  return raw.records && (r & TAGGED_ROW) ? raw.delta(record_ref(r))
                                         : native_delta(raw, record_ref(r));
}

__device__ uint64_t raw_old(const RamArgs &a, const RawHistory &raw, uint64_t r) {
  const uint64_t ref = record_ref(r);
  if (occupied(a))
    return r & TAGGED_ROW ? raw.old(ref) : native_old(raw, ref);
  if (!record_store(r) && (!record_address(a, r) || (r & TAGGED_ROW))) {
    const auto *representatives = reinterpret_cast<const uint16_t *>(a.p[24]);
    return native_old(raw, (ref / 2048) * 4096 + representatives[ref]);
  }
  return native_old(raw, ref);
}

// Native compaction leaves a per-chunk row count after the scan ticket word.
__device__ uint64_t *chunk_rows(const RamArgs &a) { return u(a, 3) + 1; }
__device__ bool slot_live(const RamArgs &a, uint64_t chunk, uint64_t slot) {
  if (occupied(a))
    return slot < live_entries(a);
  return a.x[29] ? slot < u(a, 3)[0]
                 : slot < a.n[0] && slot - chunk * 4096 < chunk_rows(a)[chunk];
}
__device__ const uint32_t *port_cycles(const RamArgs &a) {
  return reinterpret_cast<const uint32_t *>(a.ports.cycles);
}
__device__ uint64_t find_port_cycle(const uint32_t *directory, uint64_t cycle,
                                    uint64_t lo, uint64_t hi) {
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (directory[4 * mid] < cycle)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Scheduled Read borrows the packed expansion directly. Standalone launches
// still take the decoded trace from the numerical RAM API.
__device__ uint64_t native_record(const RamArgs &a, const RawHistory &raw, uint64_t c) {
  if (!raw.status)
    return record(a, c, decode(a, c), store(a, c), false);
  const uint64_t word = u(a, 23)[c];
  if ((word & ~(1ull << 63)) >> a.x[24])
    reject_history(a, raw);
  return record(a, c, word, word >> 63, false);
}

__device__ void occupied_entries(const RamArgs &a, const RawHistory &raw) {
  constexpr uint64_t tile = 256;
  const unsigned lane = threadIdx.x & 31;
  const uint64_t first_warp = uint64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  const uint64_t warps = uint64_t(gridDim.x) * (blockDim.x / 32);
  const auto *occurrences = reinterpret_cast<const uint32_t *>(a.ports.occurrences);
  const auto *writers = reinterpret_cast<const uint32_t *>(a.ports.writers);
  for (uint64_t first = first_warp * tile; first < a.n[0]; first += warps * tile) {
    const uint64_t end = first + tile < a.n[0] ? first + tile : a.n[0];
    const uint32_t *directory = port_cycles(a);
    const unsigned start = lane == 0 ? find_port_cycle(directory, first, 0, a.ports.occupied_cycles) : 0;
    const unsigned start_group = __shfl_sync(0xffffffffu, start, 0);
    const uint32_t *group = directory + 4ull * start_group;
    uint64_t j = first;
    for (;;) {
      const uint32_t cycle = group[0], first_read = group[1], first_writer = group[2];
      const uint64_t insertion = uint64_t(first_read) + first_writer;
      const uint64_t limit = cycle < end ? cycle : end;
      for (uint64_t c = j + lane; c < limit; c += 32)
        u(a, 0)[c + insertion] = native_record(a, raw, c);
      if (cycle >= end)
        break;
      uint64_t slot = cycle + insertion;
      for (uint64_t r = uint64_t(first_read) + lane; r < group[5]; r += 32)
        u(a, 0)[slot + r - first_read] = record(a, r, occurrences[2 * r + 1], false, true);
      slot += group[5] - first_read;
      if (lane == 0)
        u(a, 0)[slot] = native_record(a, raw, cycle);
      for (uint64_t w = uint64_t(first_writer) + lane; w < group[6]; w += 32)
        u(a, 0)[slot + 1 + w - first_writer] =
            record(a, w, occurrences[2ull * writers[w] + 1], true, true);
      j = uint64_t(cycle) + 1;
      group += 4;
    }
  }
}
__device__ __forceinline__ F128 peer_weight(F128 w, unsigned peers) {
  const uint64_t lo = uint64_t(__reduce_xor_sync(peers, unsigned(w.lo))) |
                      (uint64_t(__reduce_xor_sync(peers, unsigned(w.lo >> 32))) << 32);
  const uint64_t hi = uint64_t(__reduce_xor_sync(peers, unsigned(w.hi))) |
                      (uint64_t(__reduce_xor_sync(peers, unsigned(w.hi >> 32))) << 32);
  return {lo, hi};
}

__device__ __forceinline__ F128 bind_checkpoint(F128 even, F128 odd, F128 challenge) {
  return f128_add(even, f128_mul(f128_add(even, odd), challenge));
}
// Blocks holding rows; the later slots of the block triples are empty.
__device__ uint64_t live_blocks(const RamArgs &a) {
  return u(a, 5)[1ull << (a.x[24] - a.x[0] - a.x[1])];
}
// Address scan, in its dual form. A row with weight w = E * eq(address), E its
// stored cycle weight (one cycle's equality, or a merged row's sum),
// and corner c reads the four (packed) or two cells of its base into slot(c, own).
// Summing by cells instead of rows: a cell's final contribution is its checkpoint
// value times the weight of every row of the block that reads it, and a store
// adds its delta times the weight of the later rows that read its cell. Rows are
// walked backwards across all warps of the CTA (`blockDim.x` rows per step),
// sharing one per-target array in shared memory while partitioning carries and
// protection across warps. Address blocks after the first are taken from a
// ticket counter so no SM idles in a last partial wave.
// Adds `product` (row corner `own ^ d` reading cell corner `own`) to its slot.
template <bool Ports, bool Packed>
__device__ __forceinline__ void route(F128 *sums, bool packed, unsigned d,
                                      unsigned own, F128 product) {
  if constexpr (Ports && !Packed) {
    sums[d ? 1 : 2] = f128_add(sums[d ? 1 : 2], product);
    if (d == 0 && own == 0)
      sums[0] = f128_add(sums[0], product);
    return;
  }
  if (packed) {
    if (d == 0) {
      if (own == 0)
        sums[0] = f128_add(sums[0], product);
      else if (own == 1)
        sums[1] = f128_add(sums[1], product);
      else if (own == 2)
        sums[2] = f128_add(sums[2], product);
      else if constexpr (Ports && Packed)
        sums[8] = f128_add(sums[8], product);
    } else if (d == 1) {
      if (own < 2)
        sums[3] = f128_add(sums[3], product);
      else
        sums[4] = f128_add(sums[4], product);
    } else if (d == 2) {
      if (!(own & 1))
        sums[5] = f128_add(sums[5], product);
      else
        sums[6] = f128_add(sums[6], product);
    } else
      sums[7] = f128_add(sums[7], product);
  } else if (d == 1)
    sums[1] = f128_add(sums[1], product);
  else if (own == 0)
    sums[0] = f128_add(sums[0], product);
}
// `value` sits in cell corner `own`; `later(k)` is the row weight of target corner k.
template <bool Ports, bool Packed, class Later>
__device__ __forceinline__ void settle(F128 *sums, unsigned corners,
                                       unsigned own, F128 value, Later later) {
#pragma unroll
  for (unsigned d = 0; d < 4; d++)
    if (d < corners && (Ports || d != 0 || own + 1 < corners))
      route<Ports, Packed>(sums, corners == 4, d, own, f128_mul(value, later(own ^ d)));
}
// A row's table entries.
struct ScanRow {
  uint64_t record;
  F128 cycle, address_lo, address_hi, inc;
};
template <bool Ports>
__device__ ScanRow fetch(const RamArgs &a, uint64_t record, bool live) {
  if (!live)
    return {};
  const uint64_t c = record_ref(record);
  const uint64_t address = record_address(a, record);
  const bool stored = record_store(record);
  const uint64_t g = address & ((1ull << a.x[2]) - 1);
  const F128 *weights = f(a, 12);
  F128 cycle, inc;
  if constexpr (Ports) {
    const bool port = record & TAGGED_ROW;
    const bool compact = ports_compact(a) && !stored && !port && (record & COMPACT_ROW);
    cycle = port ? (stored ? zero() : reinterpret_cast<const F128 *>(a.ports.reads)[c])
                 : (compact ? f(a, 17)[c] : eq(a, 9, a.x[5], c));
    inc = stored ? row_delta(a, record) : zero();
  } else {
    const bool compact = !stored && (address == 0 || (record & TAGGED_ROW));
    cycle = compact ? f(a, 17)[c] : eq(a, 9, a.x[5], c);
    inc = stored ? f(a, 8)[c] : zero();
  }
  return {record, cycle,
          a.x[8] ? weights[g & ((1ull << a.x[8]) - 1)] : zero(),
          a.x[2] ? weights[(1ull << a.x[8]) + (g >> a.x[8])] : zero(),
          inc};
}
// Restricted gamma mask. Each bound contributes gamma below its high key
// and gamma times its low equality at the key (WordMask::at_suffix).
__device__ F128 protected_mask(const RamArgs &a, uint64_t key) {
  const F128 *controls = f(a, 10) + a.x[19];
  F128 sum = zero();
  for (unsigned b = 0; b < a.x[20]; b++) {
    const uint64_t high = controls[1 + 2 * b].lo;
    if (key < high)
      sum = f128_add(sum, controls[0]);
    else if (key == high)
      sum = f128_add(sum, controls[2 + 2 * b]);
  }
  return sum;
}
__device__ void protected_port_writes(const RamArgs &a, const RawHistory &raw, F128 (&pw)[4]) {
  if (!a.ports.q || !a.x[20])
    return;
  const auto *occurrences = reinterpret_cast<const uint32_t *>(a.ports.occurrences);
  const auto *writers = reinterpret_cast<const uint32_t *>(a.ports.writers);
  const auto *deltas = reinterpret_cast<const F128 *>(a.ports.deltas);
  const auto *q = reinterpret_cast<const F128 *>(a.ports.q);
  const unsigned bound = a.x[2];
  const F128 q_low = f128_add({1, 0}, q[bound]);
  for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < a.ports.writer_count;
       w += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t occurrence = 2ull * writers[w];
    const uint32_t owner = occurrences[occurrence], address = occurrences[occurrence + 1];
    const uint32_t cycle = raw.records ? port_cycles(a)[4ull * owner] : owner;
    F128 q_suffix;
    if (raw.status) {
      q_suffix = eq(a, 10, (a.x[24] - bound - 1) / 2, address >> (bound + 1));
    } else {
      q_suffix = a.ports.q_prefix;
      for (unsigned bit = bound + 1; bit < a.x[24]; bit++)
        q_suffix = f128_mul(q_suffix, f128_add(q[bit], {1u ^ ((address >> bit) & 1u), 0}));
    }
    const F128 weight = f128_mul(eq(a, 9, a.x[5], cycle), global(a, address));
    const F128 scale = f128_mul(deltas[w], f128_mul(weight, q_suffix));
    const uint32_t suffix = address >> bound, base = suffix & ~1u;
    const F128 mask_low = protected_mask(a, base);
    const F128 mask_diff = f128_add(mask_low, protected_mask(a, base + 1));
    const F128 coefficients[3] = {f128_mul(q_low, mask_low),
                                  f128_add(mask_low, f128_mul(q_low, mask_diff)), mask_diff};
#pragma unroll
    for (unsigned i = 0; i < 3; i++) {
      const F128 term = f128_mul(scale, coefficients[i]);
      if (!(suffix & 1))
        pw[i] = f128_add(pw[i], term);
      pw[1 + i] = f128_add(pw[1 + i], term);
    }
  }
}
// All warps of the CTA cooperatively validate a checkpoint block in forward
// `blockDim.x`-row steps. Warps without cross-warp write-to-read conflicts
// validate and commit in parallel; only conflicting warps serialize.
__device__ void validate_history(const RamArgs &a, const RawHistory &raw, uint64_t b,
                                 unsigned width, uint64_t *starts, F128 *carry,
                                 uint32_t *bucket_warps, uint8_t *warp_flags) {
  constexpr unsigned full = 0xffffffffu;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31, warp = tid >> 5;
  const unsigned nwarps = blockDim.x >> 5;
  const unsigned below = (1u << lane) - 1, above = ~((2u << lane) - 1);
  for (unsigned cell = tid; cell < width; cell += blockDim.x) {
    const uint64_t word = f(a, 6)[b * 1024 + cell].lo;
    starts[cell] = word;
    carry[cell].lo = word;
  }
  for (unsigned i = tid; i < 64; i += blockDim.x)
    bucket_warps[i] = 0;
  __syncthreads();
  bool mismatch = false;
  const uint64_t start = u(a, 4)[3 * b], end = u(a, 4)[3 * b + 1];
  const uint64_t *records = sorted_records(a);
  for (uint64_t at = start; at < end; at += blockDim.x) {
    const bool active = at + tid < end;
    const uint64_t r = active ? records[at + tid] : 0;
    const unsigned cell = record_address(a, r) & (width - 1);
    const uint64_t delta = (active && record_store(r)) ? raw_delta(raw, r) : 0;
    // A tagged writer has only a delta. Its separate read occurs before
    // the native entry, even when the cycle straddles two blocks.
    const bool check = active && !(occupied(a) && (r & TAGGED_ROW) && record_store(r));
    const uint64_t expected_old = check ? raw_old(a, raw, r) : 0;
    if (!__syncthreads_or(delta != 0)) {
      if (check)
        mismatch |= (carry[cell].lo != expected_old);
      continue;
    }
    const bool has_delta = __any_sync(full, delta != 0);
    unsigned peers = 0;
    uint64_t prefix = delta;
    if (has_delta) {
      const unsigned mask = __ballot_sync(full, active);
      peers = __match_any_sync(full, active ? cell : ~0u) & mask;
      unsigned previous = peers & below ? 31 - __clz(peers & below) : lane;
      unsigned present = previous != lane;
      const unsigned count = __reduce_max_sync(full, __popc(peers));
      for (unsigned span = 1; span < count; span <<= 1) {
        const uint64_t part = __shfl_sync(full, prefix, previous);
        const unsigned parent = __shfl_sync(full, previous, previous);
        const unsigned more = __shfl_sync(full, present, previous);
        if (present)
          prefix ^= part;
        previous = parent;
        present &= more;
      }
    }
    const bool is_writer = has_delta && active && !(peers & above) && prefix != 0;
    if (is_writer && warp + 1 < nwarps) {
      const unsigned bk = cell & 255;
      atomicOr(&bucket_warps[bk >> 2], 1u << ((bk & 3) * 8 + warp));
    }
    __syncthreads();
    bool conflict = false;
    if (check) {
      const unsigned bk = cell & 255;
      const unsigned wbits = (bucket_warps[bk >> 2] >> ((bk & 3) * 8)) & 0xffu;
      conflict = (wbits & ((1u << warp) - 1)) != 0;
      if (!conflict)
        mismatch |= ((carry[cell].lo ^ prefix ^ delta) != expected_old);
    }
    const bool warp_conflict = __any_sync(full, conflict);
    if (lane == 0)
      warp_flags[warp] = warp_conflict ? 1 : 0;
    __syncthreads();
    unsigned cmask = 0;
#pragma unroll
    for (unsigned w = 0; w < 8; w++)
      if (w < nwarps && warp_flags[w])
        cmask |= (1u << w);
    if (cmask == 0) {
      if (is_writer)
        atomicXor(reinterpret_cast<unsigned long long *>(&carry[cell].lo),
                  static_cast<unsigned long long>(prefix));
    } else {
      unsigned lo = 0;
      unsigned rem = cmask;
      while (rem) {
        const unsigned cw = __ffs(rem) - 1;
        rem &= rem - 1;
        if (warp >= lo && warp < cw && is_writer)
          atomicXor(reinterpret_cast<unsigned long long *>(&carry[cell].lo),
                    static_cast<unsigned long long>(prefix));
        __syncthreads();
        if (warp == cw && conflict)
          mismatch |= ((carry[cell].lo ^ prefix ^ delta) != expected_old);
        __syncthreads();
        lo = cw;
      }
      if (warp >= lo && is_writer)
        atomicXor(reinterpret_cast<unsigned long long *>(&carry[cell].lo),
                  static_cast<unsigned long long>(prefix));
    }
    for (unsigned i = tid; i < 64; i += blockDim.x)
      bucket_warps[i] = 0;
    __syncthreads();
  }
  if (__syncthreads_or(mismatch) && tid == 0)
    reject_history(a, raw);
}

__device__ __forceinline__ F128 warp_suffix(F128 weight, bool active, unsigned store_lanes,
                                              unsigned peers, unsigned above) {
  constexpr unsigned full = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31;
  // Inclusive suffix of the weights of this row's target within the warp.
  // Store-free warps only need the leader's total via hardware XOR reduction.
  F128 suffix = weight;
  const unsigned count = __reduce_max_sync(full, __popc(peers));
  if (count > 1) {
    if (!store_lanes) {
      if (active && (peers & (peers - 1)))
        suffix = peer_weight(weight, peers);
    } else {
      unsigned next_lane = peers & above ? __ffs(peers & above) - 1 : lane;
      unsigned has_next = (peers & above) != 0;
      for (unsigned offset = 1; offset < count; offset <<= 1) {
        const F128 tail = lane_value(suffix, next_lane);
        const unsigned next_next = __shfl_sync(full, next_lane, next_lane);
        const unsigned next_present = __shfl_sync(full, has_next, next_lane);
        if (has_next)
          suffix = f128_add(suffix, tail);
        next_lane = next_next;
        has_next &= next_present;
      }
    }
  }
  return suffix;
}

// Each nonzero byte names the first lane for this target in one later
// warp. Warp zero never contributes, so thread zero needs no encoding.
__device__ __forceinline__ F128 later_warps(uint64_t owners, unsigned warp,
                                           const F128* weights) {
  F128 sum = zero();
  owners &= ~((256ull << (8 * warp)) - 1);
  while (owners) {
    const unsigned shift = 56 - (__clzll(owners) & ~7u);
    sum = f128_add(sum, weights[owners >> shift]);
    owners &= (1ull << shift) - 1;
  }
  return sum;
}

template <bool Ports, bool Packed = false, bool WarpIndex = false>
__device__ void scan_cta(const RamArgs& a, const RawHistory& raw, F128* later) {
  if (__syncthreads_or(raw.families.failed() || (a.x[2] && failed_history(raw))))
    return;

  constexpr unsigned full = 0xffffffffu;
  constexpr unsigned kScanSlots = (Ports && Packed) ? 9 : (Ports ? 3 : 8);
  union ScanScratch {
    uint32_t bucket_warps[64];
    F128 warp_buf[8];
  };
  __shared__ ScanScratch scratch;
  __shared__ uint8_t warp_flags[8];
  __shared__ uint64_t shared_b;

  F128 sums[kScanSlots];
#pragma unroll
  for (unsigned slot = 0; slot < kScanSlots; slot++)
    sums[slot] = zero();
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31, warp = tid >> 5;
  const unsigned nwarps = blockDim.x >> 5;
  const unsigned projected = 1u << (a.x[0] + a.x[1] - a.x[2]);
  const bool protected_round = a.x[20] != 0;
  F128 *protected_changes = later + projected;
  const bool validate = !WarpIndex && raw.native_old && !a.x[2];
  uint64_t *starts = reinterpret_cast<uint64_t *>(later + projected * (protected_round ? 2 : 1));
  F128 *tails = WarpIndex ? reinterpret_cast<F128 *>(starts + projected) : nullptr;
  const unsigned corners = (Ports ? Packed : (a.x[3] != 0)) ? 4 : 2;
  const unsigned below = (1u << lane) - 1, above = ~((2u << lane) - 1);
  // Ticket counters, zeroed by `blocks`; the last block to finish rezeroes them.
  unsigned *tickets = reinterpret_cast<unsigned *>(a.p[3]);
  const uint64_t live = live_blocks(a);
  const bool fixed = WarpIndex || (Ports && raw.status && !raw.native_old);
  const bool distribute = !fixed && live > gridDim.x;
  for (uint64_t b = blockIdx.x; b < live;) {
    unsigned claim = 0;
    if (distribute && tid == 0)
      claim = atomicAdd(tickets, 1u);
    if (validate)
      validate_history(a, raw, b, projected, starts, later, scratch.bucket_warps, warp_flags);
    for (unsigned cell = tid; cell < projected; cell += blockDim.x) {
      later[cell] = zero();
      if constexpr (WarpIndex) starts[cell] = 0;
      if (protected_round)
        protected_changes[cell] = zero();
    }
    if constexpr (!WarpIndex)
      for (unsigned i = tid; i < 64; i += blockDim.x)
        scratch.bucket_warps[i] = 0;
    __syncthreads();
    const uint64_t start = u(a, 4)[3 * b], end = u(a, 4)[3 * b + 1];
    const uint64_t *records = sorted_records(a);
    const uint64_t step_width = blockDim.x;
    const uint64_t steps = (end - start + step_width - 1) / step_width;
    const auto record_at = [&](uint64_t step) {
      const uint64_t row = start + step_width * step + tid;
      return row < end ? records[row] : 0;
    };
    uint64_t ahead = steps ? record_at(steps - 1) : 0;
    for (uint64_t step = steps; step-- > 0;) {
      const uint64_t rec = ahead;
      if (step > 0)
        ahead = record_at(step - 1);
      const bool active = start + step_width * step + tid < end;
      const ScanRow row = fetch<Ports>(a, rec, active);
      const uint64_t address = record_address(a, row.record);
      const unsigned target = unsigned(address >> a.x[2]) & (projected - 1);
      const unsigned corner = target & (corners - 1), base = target - corner;
      const F128 address_weight = a.x[8] ? f128_mul(row.address_lo, row.address_hi) : row.address_hi;
      const F128 weight = a.x[2] ? f128_mul(row.cycle, address_weight) : row.cycle;
      const bool is_store = active && record_store(row.record);
      if (protected_round && is_store && (!Ports || !(row.record & TAGGED_ROW)))
        xor_into_shared(protected_changes + target, f128_mul(row.inc, weight));
      const unsigned store_lanes = __ballot_sync(full, is_store);
      const unsigned rows = __ballot_sync(full, active);
      const unsigned peers = __match_any_sync(full, active ? target : ~0u) & rows;
      const F128 suffix = warp_suffix(weight, active, store_lanes, peers, above);
      const bool is_leader = active && !(peers & below);
      if (!__syncthreads_or(is_store)) {
        if (is_leader)
          xor_into_shared(later + target, suffix);
        continue;
      }
      F128 after[4];
      if (store_lanes) {
        const unsigned neighbours =
            __match_any_sync(full, active ? base : ~0u) & rows & above;
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
          if (k < corners) {
            const unsigned owners =
                __ballot_sync(full, active && corner == k) & neighbours;
            const F128 tail = lane_value(suffix, owners ? __ffs(owners) - 1 : lane);
            after[k] = owners ? tail : zero();
          }
        }
      }
      if constexpr (WarpIndex) {
        uint8_t* owner = reinterpret_cast<uint8_t*>(starts + target) + warp;
        if (is_leader && warp) {
          *owner = uint8_t(tid);
          tails[tid] = suffix;
        }
        __syncthreads();
        if (is_store) {
#pragma unroll
          for (unsigned k = 0; k < corners; ++k) {
            const F128 extra = later_warps(starts[base + k], warp, tails);
            after[k] = f128_add(after[k], f128_add(later[base + k], extra));
          }
        }
        __syncthreads();
        if (is_leader) {
          if (warp) *owner = 0;
          xor_into_shared(later + target, suffix);
        }
      } else {
        if (is_leader && warp > 0) {
          const unsigned bk = (target >> 2) & 255;
          atomicOr(&scratch.bucket_warps[bk >> 2], 1u << ((bk & 3) * 8 + warp));
        }
        __syncthreads();
        bool conflict = false;
        if (is_store) {
          const unsigned bk = (base >> 2) & 255;
          const unsigned wbits = (scratch.bucket_warps[bk >> 2] >> ((bk & 3) * 8)) & 0xffu;
          conflict = (wbits >> (warp + 1)) != 0;
          if (!conflict) {
#pragma unroll
            for (unsigned k = 0; k < 4; k++)
              if (k < corners)
                after[k] = f128_add(later[base + k], after[k]);
          }
        }
        const bool warp_conflict = __any_sync(full, conflict);
        if (lane == 0)
          warp_flags[warp] = warp_conflict ? 1 : 0;
        if (!__syncthreads_or(conflict)) {
          if (is_leader)
            xor_into_shared(later + target, suffix);
        } else {
          unsigned cmask = 0;
#pragma unroll
          for (unsigned w = 0; w < 8; w++)
            if (w < nwarps && warp_flags[w])
              cmask |= (1u << w);
          unsigned hi = nwarps;
          unsigned rem = cmask;
          while (rem) {
            const unsigned cw = 31u - __clz(rem);
            rem &= ~(1u << cw);
            if (warp > cw && warp < hi && is_leader)
              xor_into_shared(later + target, suffix);
            __syncthreads();
            if (warp == cw && conflict) {
#pragma unroll
              for (unsigned k = 0; k < 4; k++)
                if (k < corners)
                  after[k] = f128_add(later[base + k], after[k]);
            }
            __syncthreads();
            hi = cw + 1;
          }
          if (warp < hi && is_leader)
            xor_into_shared(later + target, suffix);
        }
      }
      if (is_store) {
        const F128 delta = a.x[2] ? f128_mul(row.inc, address_weight) : row.inc;
        if (delta.lo | delta.hi) {
          settle<Ports, Packed>(sums, corners, corner, delta, [&](unsigned k) {
            return k == 0 ? after[0] : k == 1 ? after[1] : k == 2 ? after[2] : after[3];
          });
        }
      }
      if constexpr (!WarpIndex)
        for (unsigned i = tid; i < 64; i += blockDim.x)
          scratch.bucket_warps[i] = 0;
      // Next step hits `__syncthreads_or(is_store)` (or loop exit's `__syncthreads`)
      // before any thread touches `scratch`.
    }
    __syncthreads();
    // Each target now holds the cycle- and address-weighted sum of its stores.
    // Apply the mask to that sum once per corner by distributivity.
    if (protected_round && steps) {
      const uint64_t group = u(a, 4)[3 * b + 2] * projected;
      for (unsigned target = tid; target < projected; target += blockDim.x) {
        const F128 change = protected_changes[target];
        if (change.lo || change.hi) {
          const unsigned own = target & (corners - 1);
          const uint64_t base = group + target - own;
          settle<Ports, Packed>(sums, corners, own, change,
                                [&](unsigned k) { return protected_mask(a, base + k); });
        }
      }
    }
    F128 *checkpoint = f(a, 6) + b * 1024;
    const unsigned binds = a.x[7];
    const F128 bind0 = binds ? f(a, 11)[0] : zero();
    const F128 bind1 = binds == 2 ? f(a, 11)[1] : zero();
    for (unsigned first = 0; first < projected; first += blockDim.x) {
      const unsigned y = first + tid;
      F128 value = zero();
      if (y < projected) {
        const F128 *cells = checkpoint + (y << binds);
        const auto child = [&](unsigned index) {
          const F128 v = cells[index];
          return raw.native_old && a.x[2] == binds ? lift(a, v.lo) : v;
        };
        value = validate ? lift(a, starts[y]) : child(0);
        if (binds)
          value = bind_checkpoint(value, child(1), bind0);
        if (binds == 2)
          value = bind_checkpoint(value, bind_checkpoint(child(2), child(3), bind0), bind1);
      }
      if (binds) {
        // All threads load before any compacted write can overwrite a partner.
        // Increasing windows keep each write below the next window's reads.
        __syncthreads();
        if (y < projected)
          checkpoint[y] = value;
      }
      if (y < projected && (value.lo | value.hi)) {
        const unsigned own = y & (corners - 1), base = y - own;
        settle<Ports, Packed>(sums, corners, own, value,
                              [&](unsigned k) { return later[base + k]; });
      }
    }
    if (fixed) {
      __syncthreads();
      b += gridDim.x;
      continue;
    }
    if (!distribute)
      break;
    if (tid == 0)
      shared_b = gridDim.x + uint64_t(claim);
    __syncthreads();
    b = shared_b;
  }
  if (distribute && tid == 0) {
    __threadfence();
    if (atomicAdd(tickets + 1, 1u) == gridDim.x - 1) {
      atomicExch(tickets, 0u);
      atomicExch(tickets + 1, 0u);
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned slot = 0; slot < kScanSlots; slot++) {
    F128 v = sums[slot];
    for (unsigned offset = 16; offset; offset >>= 1)
      v = f128_add(v, shuffle_xor(v, offset));
    if (lane == 0)
      scratch.warp_buf[warp] = v;
    __syncthreads();
    if (warp == 0) {
      F128 total = lane < nwarps ? scratch.warp_buf[lane] : zero();
      for (unsigned offset = 4; offset; offset >>= 1)
        total = f128_add(total, shuffle_xor(total, offset));
      if (lane == 0)
        f(a, 14)[32 * uint64_t(blockIdx.x) + slot] = total;
    }
    __syncthreads();
  }
  if constexpr (Ports) {
    F128 pw_sums[4] = {zero(), zero(), zero(), zero()};
    protected_port_writes(a, raw, pw_sums);
    __syncthreads();
#pragma unroll
    for (unsigned slot = 0; slot < 4; slot++) {
      F128 v = pw_sums[slot];
      for (unsigned offset = 16; offset; offset >>= 1)
        v = f128_add(v, shuffle_xor(v, offset));
      if (lane == 0)
        scratch.warp_buf[warp] = v;
      __syncthreads();
      if (warp == 0) {
        F128 total = lane < nwarps ? scratch.warp_buf[lane] : zero();
        for (unsigned offset = 4; offset; offset >>= 1)
          total = f128_add(total, shuffle_xor(total, offset));
        if (lane == 0)
          f(a, 14)[32 * uint64_t(blockIdx.x) + kScanSlots + slot] = total;
      }
      __syncthreads();
    }
  }
}
}  // namespace
}  // namespace grouped_ram
