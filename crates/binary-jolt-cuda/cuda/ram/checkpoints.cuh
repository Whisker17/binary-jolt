// Stable ranks, segmented checkpoints and cycle replay for chronological RAM.
// Included by ram/ram.cu.

// Each stable radix pass reads chronological slots first, then the preceding
// rank bank. Counts and bases reuse the checkpoint arena as u32 (n <= 2^31).
__device__ uint32_t *sort_counts(const RamArgs &a) {
  return reinterpret_cast<uint32_t *>(a.p[6]);
}
__host__ __device__ unsigned sort_buckets(const RamArgs &a) { return 1u << a.x[28]; }
__device__ __forceinline__ uint64_t sort_record(const RamArgs &a, uint64_t c) {
  return a.x[29] ? u(a, 1)[c] : u(a, 0)[c];
}
__device__ __forceinline__ unsigned sort_key(const RamArgs &a, uint64_t c) {
  return unsigned(record_address(a, sort_record(a, c)) >> a.x[4]) & (sort_buckets(a) - 1);
}
// Exclusive prefix over the block in thread order (blockDim a multiple of 32);
// `total` receives the block sum.
__device__ uint32_t block_exclusive(uint32_t value, uint32_t &total) {
  __shared__ uint32_t warp_totals[32];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  uint32_t inclusive = value;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset)
      inclusive += below;
  }
  if (lane == 31)
    warp_totals[warp] = inclusive;
  __syncthreads();
  uint32_t before = 0;
  total = 0;
  for (unsigned w = 0; w < blockDim.x / 32; w++) {
    if (w < warp)
      before += warp_totals[w];
    total += warp_totals[w];
  }
  __syncthreads();
  return before + inclusive - value;
}
__global__ void counts(RamArgs a) {
  __shared__ uint32_t histogram[1024];
  const unsigned lane = threadIdx.x & 31, buckets = sort_buckets(a);
  const uint64_t chunks = sort_chunks(a);
  for (uint64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
    for (unsigned k = threadIdx.x; k < buckets; k += blockDim.x)
      histogram[k] = 0;
    __syncthreads();
    for (uint64_t c = chunk * 4096 + threadIdx.x; c < (chunk + 1) * 4096; c += blockDim.x) {
      const bool active = slot_live(a, chunk, c);
      const unsigned key = active ? sort_key(a, c) : ~0u;
      const unsigned peers = __match_any_sync(0xffffffffu, key);
      if (active && lane == unsigned(__ffs(peers)) - 1)
        atomicAdd(histogram + key, unsigned(__popc(peers)));
    }
    __syncthreads();
    for (unsigned k = threadIdx.x; k < buckets; k += blockDim.x)
      sort_counts(a)[uint64_t(k) * chunks + chunk] = histogram[k];
    __syncthreads();
  }
}
// One block per bucket: exclusive offsets over chunks; the totals follow the counts.
__device__ void bucket_scan(const RamArgs &a) {
  const unsigned buckets = sort_buckets(a);
  const uint64_t chunks = sort_chunks(a);
  for (uint64_t k = blockIdx.x; k < buckets; k += gridDim.x) {
    uint32_t *row = sort_counts(a) + k * chunks, sum = 0;
    for (uint64_t first = 0; first < chunks; first += blockDim.x) {
      const uint64_t chunk = first + threadIdx.x;
      const uint32_t count = chunk < chunks ? row[chunk] : 0;
      uint32_t total;
      const uint32_t before = block_exclusive(count, total);
      if (chunk < chunks)
        row[chunk] = sum + before;
      sum += total;
    }
    if (threadIdx.x == 0)
      sort_counts(a)[buckets * chunks + k] = sum;
  }
}
__global__ void radix_prefix(RamArgs a) {
  bucket_scan(a);
  cooperative_groups::this_grid().sync();
  if (blockIdx.x != 0)
    return;
  const unsigned buckets = sort_buckets(a);
  const uint64_t chunks = sort_chunks(a);
  uint32_t *totals = sort_counts(a) + buckets * chunks, sum = 0;
  for (unsigned first = 0; first < buckets; first += blockDim.x) {
    const unsigned k = first + threadIdx.x;
    const uint32_t count = k < buckets ? totals[k] : 0;
    uint32_t total;
    const uint32_t before = block_exclusive(count, total);
    if (k < buckets)
      totals[k] = sum + before;
    sum += total;
  }
  if (threadIdx.x == 0)
    u(a, 3)[0] = sum;
}
// Eight warps per 4096-row chunk, 512 consecutive rows each: per-warp bucket
// counts, then per-(warp, bucket) starts in cycle order, then stable placement.
__global__ void __launch_bounds__(256) scatter(RamArgs a) {
  extern __shared__ uint32_t starts[];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const unsigned buckets = sort_buckets(a);
  const uint64_t chunks = sort_chunks(a);
  const uint32_t *counts = sort_counts(a), *bases = counts + buckets * chunks;
  for (uint64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
    for (unsigned i = threadIdx.x; i < 8 * buckets; i += blockDim.x)
      starts[i] = 0;
    __syncthreads();
    const uint64_t first = chunk * 4096 + warp * 512;
    unsigned keys[16], peers[16];
#pragma unroll
    for (unsigned step = 0; step < 16; step++) {
      const uint64_t c = first + step * 32 + lane;
      keys[step] = slot_live(a, chunk, c) ? sort_key(a, c) : ~0u;
      peers[step] = __match_any_sync(0xffffffffu, keys[step]);
      if (keys[step] != ~0u && lane == unsigned(__ffs(peers[step])) - 1)
        starts[warp * buckets + keys[step]] += __popc(peers[step]);
      // The next step's leader for the same key may be another lane; `match_any`
      // is no memory barrier, so order this step's update before its read.
      __syncwarp();
    }
    __syncthreads();
    for (unsigned k = threadIdx.x; k < buckets; k += blockDim.x) {
      uint32_t running = counts[uint64_t(k) * chunks + chunk] + bases[k];
      for (unsigned w = 0; w < 8; w++) {
        const uint32_t count = starts[w * buckets + k];
        starts[w * buckets + k] = running;
        running += count;
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned step = 0; step < 16; step++) {
      const bool active = keys[step] != ~0u;
      if (active)
        u(a, 2)[starts[warp * buckets + keys[step]] +
                __popc(peers[step] & ((1u << lane) - 1))] = sort_record(a, first + step * 32 + lane);
      __syncwarp();
      if (active && lane == unsigned(__ffs(peers[step])) - 1)
        starts[warp * buckets + keys[step]] += __popc(peers[step]);
      __syncwarp();
    }
    __syncthreads();
  }
}
// Group bounds reuse the checkpoint arena until Deltas.
__device__ uint64_t *group_bounds(const RamArgs &a) { return u(a, 6); }
// Stable sorted order makes every high-address group one contiguous interval;
// the last prefix pass left the row count in p[3].
__device__ void bounds(const RamArgs &a) {
  const uint64_t groups = 1ull << (a.x[24] - a.x[0] - a.x[1]), rows = u(a, 3)[0];
  for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; g <= groups;
       g += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t lo = 0, hi = rows;
    while (lo < hi) {
      uint64_t mid = lo + (hi - lo) / 2;
      if ((record_address(a, u(a, 1)[mid]) >> (a.x[0] + a.x[1])) < g)
        lo = mid + 1;
      else
        hi = mid;
    }
    group_bounds(a)[g] = lo;
  }
}
// One CTA writes each group's first block, the live block count after
// them, and the scan ticket counters (p[3], free after `bounds`) zeroed.
__device__ void offsets(const RamArgs &a) {
  const uint64_t groups = 1ull << (a.x[24] - a.x[0] - a.x[1]);
  const uint64_t *bound = group_bounds(a);
  uint32_t sum = 0;
  for (uint64_t first = 0; first < groups; first += blockDim.x) {
    const uint64_t g = first + threadIdx.x;
    const uint32_t count = g < groups ? uint32_t((bound[g + 1] - bound[g] + 4095) / 4096) : 0;
    uint32_t total;
    const uint32_t before = block_exclusive(count, total);
    if (g < groups)
      u(a, 5)[g] = sum + before;
    sum += total;
  }
  if (threadIdx.x == 0) {
    u(a, 5)[groups] = sum;
    u(a, 3)[0] = 0;
  }
}
__device__ void triples(const RamArgs &a) {
  const uint64_t groups = 1ull << (a.x[24] - a.x[0] - a.x[1]);
  const uint64_t *bound = group_bounds(a), *offset = u(a, 5);
  const uint64_t rows = bound[groups];
  for (uint64_t b = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; b < a.n[2];
       b += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t start = rows, end = rows, group = 0;
    if (b < offset[groups]) {
      uint64_t lo = 0, hi = groups;
      while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (offset[mid + 1] <= b)
          lo = mid + 1;
        else
          hi = mid;
      }
      group = lo;
      start = bound[group] + (b - offset[group]) * 4096;
      end = start + 4096 < bound[group + 1] ? start + 4096 : bound[group + 1];
    }
    u(a, 4)[3 * b] = start;
    u(a, 4)[3 * b + 1] = end;
    u(a, 4)[3 * b + 2] = group;
  }
}
// Stamps are immutable throughout a consumer grid. A failed phase skips
// the entire grid, including all seed scans and their barriers.
__device__ bool phase_ready(const RamArgs &a, const RawHistory &raw,
                            PhaseLease lease, bool weights) {
  if (!lease.progress) return true;  // Standalone numerical launches.
  __shared__ bool active;
  if (!threadIdx.x) {
    const bool valid = weights ? lease.weights_ready(a.x[0]) : lease.draws_ready(a.x[0]);
    active = valid && !raw.families.failed();
    if (!valid && !blockIdx.x) reject_history(a, raw);
  }
  __syncthreads();
  return active;
}

__global__ void phase_blocks(RamArgs a, bjg::RamAddressControlArgs controls, bjg::F128Mul mul,
                             const __grid_constant__ RawHistory raw, PhaseLease lease) {
  auto grid = cooperative_groups::this_grid();
  if (!phase_ready(a, raw, lease, false)) return;
  if (a.x[30] == 0) {
    // No upper address bits above this phase (`groups == 1`): occupied layouts
    // are already dense in `u(a, 0)`, and native compaction prefixes `chunk_rows`
    // directly into `u(a, 1)` without a zero-bit radix pass.
    if (occupied(a)) {
      if (blockIdx.x == 0 && threadIdx.x == 0) {
        group_bounds(a)[0] = 0;
        group_bounds(a)[1] = live_entries(a);
      }
    } else {
      uint32_t *chunk_offsets = reinterpret_cast<uint32_t *>(u(a, 6) + 2);
      if (blockIdx.x == 0) {
        uint32_t sum = 0;
        for (uint64_t first = 0; first < a.n[1]; first += blockDim.x) {
          const uint64_t chunk = first + threadIdx.x;
          const uint32_t count = chunk < a.n[1] ? uint32_t(chunk_rows(a)[chunk]) : 0;
          uint32_t total;
          const uint32_t before = block_exclusive(count, total);
          if (chunk < a.n[1])
            chunk_offsets[chunk] = sum + before;
          sum += total;
        }
        if (threadIdx.x == 0) {
          group_bounds(a)[0] = 0;
          group_bounds(a)[1] = sum;
        }
      }
      grid.sync();
      for (uint64_t chunk = blockIdx.x; chunk < a.n[1]; chunk += gridDim.x) {
        const uint64_t base = chunk_offsets[chunk];
        const uint64_t count = chunk_rows(a)[chunk];
        const uint64_t first_slot = chunk * 4096;
        for (uint64_t j = threadIdx.x; j < count; j += blockDim.x)
          u(a, 1)[base + j] = u(a, 0)[first_slot + j];
      }
    }
  } else {
    bounds(a);
  }
  grid.sync();
  if (blockIdx.x == 0)
    offsets(a);
  grid.sync();
  triples(a);
  // Standalone numerical launches supply a prebuilt table. Scheduled Read
  // owns both halves, including the pair of identities in phase zero.
  if (controls.phase_eq)
    bjg::ram_address_eq(mul, [&](unsigned bit) { return *controls.draws[bit]; },
                        controls.phase, controls.phase_eq);
  grid.sync();
  if (lease.progress && !grid.thread_rank()) lease.publish_weights(controls.phase);
}

// Sorted records already reside in `sorted_records(a)` (direct-record radix
// sort or chronological `u(a, 0)` when `passes == 0`). A block's store sums go
// to the checkpoint slot of the next block of its group; a group's first slot
// starts at zero, and a group's last block needs no store accumulation.
__global__ void deltas(const __grid_constant__ RamArgs a, const __grid_constant__ RawHistory raw,
                       PhaseLease lease) {
  if (!phase_ready(a, raw, lease, true)) return;
  __shared__ F128 sums[1024];
  const unsigned width = 1u << a.x[1];
  const uint64_t live = live_blocks(a);
  const uint64_t *records = sorted_records(a);
  for (uint64_t b = blockIdx.x; b < live; b += gridDim.x) {
    const uint64_t g = u(a, 4)[3 * b + 2];
    const bool is_first = b == u(a, 5)[g];
    const bool has_next = b + 1 < u(a, 5)[g + 1];
    if (is_first) {
      for (unsigned cell = threadIdx.x; cell < width; cell += blockDim.x)
        f(a, 6)[b * 1024 + cell] = zero();
    }
    if (!has_next)
      continue;
    for (unsigned cell = threadIdx.x; cell < width; cell += blockDim.x)
      sums[cell] = zero();
    __syncthreads();
    const uint64_t start = u(a, 4)[3 * b], end = u(a, 4)[3 * b + 1];
    for (uint64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
      const uint64_t r = records[i];
      if (record_store(r)) {
        const uint64_t address = record_address(a, r);
        unsigned cell = (address >> a.x[0]) & (width - 1);
        const F128 inc = raw.native_old && !a.x[0] ? F128{raw_delta(raw, r), 0}
                                                   : row_delta(a, r);
        xor_into_shared(sums + cell, a.x[0] ? f128_mul(inc, lower(a, address)) : inc);
      }
    }
    __syncthreads();
    for (unsigned cell = threadIdx.x; cell < width; cell += blockDim.x)
      f(a, 6)[(b + 1) * 1024 + cell] = sums[cell];
    __syncthreads();
  }
}
// Checkpoints, the value of each cell before the first row of each block, in
// place over the arena `deltas` leaves: block b's store sums in slot b + 1 of
// its group and zero in the group's first slot. `seeds` adds every cell's
// initial words to that first slot; a segmented inclusive scan over the blocks
// of each group (one column per cell) then finishes the checkpoints.

__device__ uint64_t group_first(const RamArgs &a, uint64_t b) {
  return u(a, 5)[u(a, 4)[3 * b + 2]];
}
__device__ void seed_into(const RamArgs &a, uint64_t cell, F128 value) {
  if (cell != ~0ull && (value.lo | value.hi))
    xor_into(f(a, 6) + u(a, 5)[cell >> a.x[1]] * 1024 + (cell & ((1u << a.x[1]) - 1)),
             value);
}
// Each warp sums one contiguous span of the address-sorted initial words by
// cell (address >> x[0]): a segmented scan per step of 32 words, the open run
// carried across steps and added once per run end. Words of groups without
// blocks are never read.
__device__ void seeds(const RamArgs &a, bool raw) {
  const unsigned lane = threadIdx.x & 31;
  const uint64_t warps = uint64_t(gridDim.x) * (blockDim.x / 32);
  const uint64_t warp = uint64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  const uint64_t span = ((a.n[4] + warps - 1) / warps + 31) & ~31ull;
  uint64_t open = ~0ull;
  F128 carry = zero();
  for (uint64_t at = warp * span; at < (warp + 1) * span && at < a.n[4]; at += 32) {
    const uint64_t i = at + lane;
    uint64_t cell = ~0ull;
    F128 value = zero();
    if (i < a.n[4]) {
      const uint64_t address = initial_address(a, i);
      const uint64_t g = address >> (a.x[0] + a.x[1]);
      cell = address >> a.x[0];
      const uint64_t word = u(a, 5)[g] != u(a, 5)[g + 1] ? initial_word(a, i) : 0;
      if (word)
        value = raw ? F128{word, 0} : f128_mul(lift(a, word), lower(a, address));
    }
    // Cells never decrease, so equal end keys mean one run between them.
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
      const unsigned from = lane >= offset ? lane - offset : lane;
      const F128 before = lane_value(value, from);
      const uint64_t key = __shfl_sync(0xffffffffu, cell, from);
      if (lane >= offset && key == cell)
        value = f128_add(value, before);
    }
    if (cell == open)
      value = f128_add(value, carry);
    const uint64_t next = __shfl_down_sync(0xffffffffu, cell, 1);
    if (lane == 0 && cell != open)
      seed_into(a, open, carry);
    if (lane < 31 && next != cell)
      seed_into(a, cell, value);
    open = __shfl_sync(0xffffffffu, cell, 31);
    carry = lane_value(value, 31);
  }
  if (lane == 0)
    seed_into(a, open, carry);
}
// Level k of the scan has stride s = 32^k and entries j < live / s, entry j
// being block s (j + 1) - 1; level k + 1's entries end the tiles of 32 entries
// of level k. Up: a thread chains one cell over one tile, restarting at an entry
// whose group begins within its own stride, so each entry ends up holding the
// sum from the later of its group's start and its tile's start.
__device__ void prefix_up(const RamArgs &a, uint64_t stride) {
  const unsigned width = 1u << a.x[1];
  const uint64_t entries = live_blocks(a) / stride, tiles = (entries + 31) / 32;
  for (uint64_t item = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; item < tiles * width;
       item += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t tile = item >> a.x[1];
    const unsigned cell = item & (width - 1);
    F128 sum = zero();
    for (unsigned first = 0; first < 32; first += 8) {
      F128 value[8];
      uint64_t head[8];
#pragma unroll
      for (unsigned k = 0; k < 8; k++) {
        const uint64_t j = tile * 32 + first + k, b = stride * (j + 1) - 1;
        value[k] = j < entries ? f(a, 6)[b * 1024 + cell] : zero();
        head[k] = j < entries ? group_first(a, b) : 0;
      }
#pragma unroll
      for (unsigned k = 0; k < 8; k++) {
        const uint64_t j = tile * 32 + first + k, b = stride * (j + 1) - 1;
        if (j >= entries)
          break;
        if (first + k == 0 || head[k] + stride > b)
          sum = value[k];
        else {
          sum = f128_add(sum, value[k]);
          f(a, 6)[b * 1024 + cell] = sum;
        }
      }
    }
  }
}
// Down, from the top level: an entry that neither ends its tile nor lies in the
// first tile, whose group began before its tile, adds the finished value of the
// block just before the tile (an entry of the level above).
__device__ void prefix_down(const RamArgs &a, uint64_t stride) {
  const unsigned width = 1u << a.x[1];
  const uint64_t entries = live_blocks(a) / stride;
  for (uint64_t item = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; item < entries * width;
       item += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t j = item >> a.x[1], b = stride * (j + 1) - 1, start = stride * (j & ~31ull);
    const unsigned cell = item & (width - 1);
    if (j >= 32 && j % 32 != 31 && group_first(a, b) < start)
      f(a, 6)[b * 1024 + cell] =
          f128_add(f(a, 6)[b * 1024 + cell], f(a, 6)[(start - 1) * 1024 + cell]);
  }
}

__global__ void phase_checkpoints(RamArgs a, const __grid_constant__ RawHistory raw, PhaseLease lease) {
  auto grid = cooperative_groups::this_grid();
  if (!phase_ready(a, raw, lease, true)) return;
  seeds(a, raw.native_old && !a.x[0]);
  grid.sync();
  uint64_t stride = 1;
  do {
    prefix_up(a, stride);
    grid.sync();
    stride *= 32;
  } while (stride < a.n[2]);
  for (stride /= 32; stride > 1;) {
    stride /= 32;
    prefix_down(a, stride);
    grid.sync();
  }
}

bool valid_ports(const RamArgs &a, uint32_t kind, bool indexed) {
  const auto &p = a.ports;
  const uint32_t bits = a.x[24], phase = a.x[0], width = a.x[1], bound = a.x[2];
  const uint64_t cycles = a.n[0];
  const bool address_kind = kind <= 7 || kind == 11;
  if (kind > 11 || bits == 0 || bits > 31 || phase >= bits || width == 0 || width > 10 ||
      width > bits - phase || bound < phase || bound > phase + width || cycles < 2 ||
      cycles > TAGGED_ROW || (cycles & (cycles - 1)) || p.read_count > TAGGED_ROW ||
      p.writer_count > p.read_count || bool(p.occupied_cycles) != bool(p.read_count) ||
      (!p.occupied_cycles && (!indexed || !address_kind)) ||
      p.occupied_cycles > cycles || p.occupied_cycles > p.read_count ||
      p.entries != cycles + p.read_count + p.writer_count || p.entries > UINT32_MAX)
    return false;
  const uint64_t chunks = (p.entries + 4095) / 4096;
  const uint64_t cycle_chunks = (cycles + 4095) / 4096;
  const uint64_t groups = 1ull << (bits > 10 ? bits - 10 : 0);
  if (a.n[1] != (address_kind ? chunks : cycle_chunks) || a.n[2] != chunks + groups ||
      a.n[3] != groups || (1ull << (bits - phase - width)) > a.n[3] ||
      a.n[5] < 1024 * a.n[2] || a.x[9] == 0 || a.x[9] > 4096 ||
      a.x[9] > a.n[6] / 32 || !p.cycles || (p.read_count && (!p.occurrences || !p.reads)) ||
      (p.writer_count != 0) != bool(p.writers && p.deltas) ||
      (!p.writer_count && (p.writers || p.deltas || (!indexed && p.q))) ||
      (p.writer_count && a.x[20] && !p.q))
    return false;
  if (a.x[22] > 1 || (a.x[22] && (bits > 30 || !a.p[17] || indexed)))
    return false;
  if (kind >= 1 && kind <= 3 &&
      (a.x[28] > 10 || a.x[4] > bits || (1ull << a.x[28]) * (chunks + 1) > 4 * a.n[5]))
    return false;
  if (kind <= 7)
    return kind != 7 || (bound < phase + width &&
                         (a.x[3] == 0 || (a.x[3] == 1 && bound + 2 <= phase + width) ||
                          (a.x[3] == 2 && bound + 3 <= phase + width)) &&
                         a.x[7] <= 3 && a.x[7] <= bound - phase);
  if (kind == 11)
    return bound < phase + width && a.x[3] == 0 && a.x[7] == 0;
  const auto &c = a.port_cycle;
  const uint32_t binds = a.x[10];
  if (bound != bits || binds >= 31 || (1ull << binds) >= cycles || !a.p[15] || a.n[12] < 10 ||
      !c.groups || !c.family_offsets || !c.family_groups || !c.projected || !c.group_reads || !c.prefixes ||
      c.group_count < p.occupied_cycles || c.group_count > p.read_count || !c.family_count ||
      c.family_count > c.group_count || c.writer_groups > p.writer_count ||
      c.writer_groups > c.group_count || c.writer_families > c.family_count ||
      c.writer_families > c.writer_groups || bool(c.writer_groups) != bool(p.writer_count) ||
      bool(c.writer_families) != bool(c.writer_groups) ||
      bool(c.writer_cycles) != bool(c.writer_groups) || bool(c.writer_weights) != bool(c.writer_groups))
    return false;
  if (kind == 8)
    return a.x[27] <= 2 && (a.x[27] == 2 ? binds == 1 : binds == 0 && 10 * cycle_chunks <= a.n[5]);
  if (kind == 9)
    return binds > 1;
  const uint64_t reply_entries = 4 + c.family_count + (p.q ? c.writer_families : 0);
  return (2ull << binds) == cycles && reply_entries <= a.n[12];
}

__device__ const uint32_t *cycle_groups(const RamArgs &a) {
  return reinterpret_cast<const uint32_t *>(a.port_cycle.groups);
}
__device__ bool group_writes(const uint32_t *group) { return group[1] < group[5]; }

__global__ void project_ports(RamArgs a) {
  const auto *directory = port_cycles(a);
  const auto *occurrences = reinterpret_cast<const uint32_t *>(a.ports.occurrences);
  const auto *reads = reinterpret_cast<const F128 *>(a.ports.reads);
  const auto *writers = reinterpret_cast<const uint32_t *>(a.ports.writers);
  const auto *deltas = reinterpret_cast<const F128 *>(a.ports.deltas);
  auto *projected = reinterpret_cast<F128 *>(a.port_cycle.projected);
  auto *group_reads = reinterpret_cast<F128 *>(a.port_cycle.group_reads);
  auto *prefixes = reinterpret_cast<F128 *>(a.port_cycle.prefixes);
  auto *writer_cycles = reinterpret_cast<uint32_t *>(a.port_cycle.writer_cycles);
  auto *writer_weights = reinterpret_cast<F128 *>(a.port_cycle.writer_weights);
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.ports.occupied_cycles;
       i += uint64_t(gridDim.x) * blockDim.x) {
    const uint32_t *cycle = directory + 4 * i;
    F128 read = zero(), write = zero();
    for (uint64_t j = cycle[3]; j < cycle[7]; j++) {
      const uint32_t *group = cycle_groups(a) + 4 * j;
      F128 r = zero(), w = zero();
      for (uint64_t k = group[0]; k < group[4]; k++)
        r = f128_add(r, f128_mul(global(a, occurrences[2 * k + 1]), reads[k]));
      for (uint64_t k = group[1]; k < group[5]; k++)
        w = f128_add(w, f128_mul(global(a, occurrences[2ull * writers[k] + 1]), deltas[k]));
      if (group_writes(group)) {
        writer_cycles[group[2]] = cycle[0];
        writer_weights[group[2]] = w;
      }
      group_reads[j] = r;
      prefixes[j] = {1, 0};
      read = f128_add(read, r);
      write = f128_add(write, w);
    }
    projected[2 * i] = read;
    projected[2 * i + 1] = write;
  }
}

// Partial `b` of the initial-value pass: block `b`'s grid-stride share of the
// initial words, each lifted and weighted by its address equality.
__global__ void initial_partials(RamArgs a) {
  F128 initial[1] = {zero()};
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.n[4];
       i += uint64_t(gridDim.x) * blockDim.x)
    initial[0] = f128_add(
        initial[0], f128_mul(lift(a, initial_word(a,i)),
                             global(a, initial_address(a,i))));
  block_reduce<1>(initial, f(a, 14) + blockIdx.x);
}
__device__ uint64_t active_cycles(const RamArgs &a) {
  const uint64_t rows = a.n[1] * 4096;
  return rows < a.n[0] ? rows : a.n[0];
}
__device__ void add_suffix_moments(const RamArgs &a, F128 (&sums)[3]) {
  const F128 *tail = f(a, 15) + 6;
  const F128 constant = f128_mul(a.suffix_mass, f128_mul(tail[0], tail[1]));
  sums[0] = f128_add(sums[0], constant);
  sums[2] = f128_add(sums[2], constant);
}
// One block: XORs the x[9] partials of `initial_partials` (any order gives the
// same sum) and scans the chunk sums of pass 0 from that initial sum into the
// chunk offsets O_k (the value of every word before chunk k). It then answers the
// first cycle round from pass 0's chunk sums: the true value of a cycle is its
// chunk-local value plus O_k, so
//   s(0) = sum_k (S0_k + O_k Z0_k), s(1 + 0) = sum_k S1_k, s(1) = sum_k (S2_k + O_k Z1_k),
// written to the mailbox f(15)[0..3]. The offsets cancel in S1, a sum of pair sums.
template <bool Ports>
__global__ void initial_scan(RamArgs a) {
  unsigned lane = threadIdx.x & 31;
  F128 initial[1] = {zero()};
  for (unsigned b = threadIdx.x; b < a.x[9]; b += blockDim.x)
    initial[0] = f128_add(initial[0], f(a, 14)[b]);
  block_reduce<1>(initial, f(a, 15));
  __syncthreads();
  F128 sum = f(a, 15)[0];
  F128 reply[Ports ? 6 : 3]{};
  __shared__ F128 warp_totals[8];
  for (uint64_t first = 0; first < a.n[1]; first += blockDim.x) {
    uint64_t chunk = first + threadIdx.x;
    F128 delta = chunk < a.n[1] ? f(a, 21)[chunk] : zero();
    F128 prefix = warp_prefix(delta);
    if (lane == 31)
      warp_totals[threadIdx.x / 32] = prefix;
    __syncthreads();
    F128 before = sum, total = zero();
    for (unsigned warp = 0; warp < 8; warp++) {
      if (warp < threadIdx.x / 32)
        before = f128_add(before, warp_totals[warp]);
      total = f128_add(total, warp_totals[warp]);
    }
    if (chunk < a.n[1]) {
      const F128 offset = f128_add(before, f128_add(prefix, delta));
      const F128 *local = f(a, 6) + (Ports ? 10 : 5) * chunk;
      f(a, 21)[chunk] = offset;
      reply[0] = f128_add(reply[0], f128_add(local[0], f128_mul(offset, local[3])));
      reply[1] = f128_add(reply[1], local[1]);
      reply[2] = f128_add(reply[2], f128_add(local[2], f128_mul(offset, local[4])));
      if constexpr (Ports) {
        reply[3] = f128_add(reply[3], f128_add(local[5], f128_mul(offset, local[8])));
        reply[4] = f128_add(reply[4], f128_add(local[6], f128_mul(offset, local[9])));
        reply[5] = f128_add(reply[5], local[7]);
      }
    }
    sum = f128_add(sum, total);
    __syncthreads();
  }
  if constexpr (!Ports) {
    if (threadIdx.x == 0 && active_cycles(a) < a.n[0]) {
      // The final checkpoint includes every initial word and every live store.
      f(a, 15)[6] = global(a, decode(a, active_cycles(a) - 1));
      f(a, 15)[7] = sum;
      add_suffix_moments(a, reply);
    }
  }
  block_reduce(reply, f(a, 15));
}
__device__ uint64_t reverse(uint64_t v, unsigned bits) {
  return bits ? __brevll(v) >> (64 - bits) : 0;
}
__device__ F128 cycle_challenge(const RamArgs &a) {
  return {a.n[11], uint64_t(a.x[25]) | (uint64_t(a.x[26]) << 32)};
}

__device__ F128 pair_weight(const RamArgs &a, uint64_t pair) {
  const F128 *halves = f(a, 22);
  const uint64_t low_mask = (1ull << a.x[11]) - 1;
  return f128_mul(halves[reverse(pair & low_mask, a.x[11])],
                  halves[a.x[13] + reverse(pair >> a.x[11], a.x[12])]);
}

__device__ F128 boolean_weight(F128 point, bool high) {
  return f128_add(point, {uint64_t(!high), 0});
}

__device__ F128 protected_cycle_scale(const RamArgs &a) {
  return a.ports.q ? f128_mul(f(a, 10)[a.x[19]], f128_mul(a.ports.q_prefix, a.port_cycle.eq_prefix))
                   : zero();
}

__device__ void add_port_read(F128 *sums, F128 read, F128 own, F128 other, bool high) {
  if (!high)
    sums[0] = f128_add(sums[0], f128_mul(read, own));
  sums[1] = f128_add(sums[1], f128_mul(read, other));
  sums[2] = f128_add(sums[2], f128_mul(read, f128_add(own, other)));
}

__device__ void add_port_write(const RamArgs &a, F128 *sums, F128 write,
                              F128 protection, uint64_t pair, bool high) {
  if (!(write.lo | write.hi) || !(protection.lo | protection.hi))
    return;
  const F128 weight = f128_mul(protection, f128_mul(write, pair_weight(a, pair)));
  // Multiply the remaining Eq factor by the writer's Boolean basis (1+x or x).
  const F128 constant = f128_mul(weight, boolean_weight(a.port_cycle.point, false));
  if (!high)
    sums[0] = f128_add(sums[0], constant);
  sums[1] = f128_add(sums[1], high ? constant : f128_add(constant, weight));
  sums[2] = f128_add(sums[2], weight);
}

static __device__ void accumulate_pair(F128 (&sums)[3], F128 a0, F128 a1, F128 v0,
                                       F128 v1, F128 weight) {
  sums[0] = f128_add(sums[0], f128_mul(weight, f128_mul(a0, v0)));
  sums[1] = f128_add(sums[1], f128_mul(weight, f128_mul(f128_add(a0, a1),
                                                       f128_add(v0, v1))));
  sums[2] = f128_add(sums[2], f128_mul(weight, f128_mul(a1, v1)));
}

// A warp replays one 4096-cycle chunk. For the first message, factor the
// unknown chunk-initial value out of the two endpoint sums. The chunk prefix
// supplies that value; it cancels from the leading moment. On the first bind
// replay with the known prefix and write only the bound N/2 selector and value
// banks, while accumulating the next round.
__device__ __forceinline__ F128 *cycle_moment_output(const RamArgs &a) {
  return gridDim.x == 1 ? f(a, 15) : f(a, 14) + 32 * uint64_t(blockIdx.x);
}

constexpr unsigned SAVED_PORT_PAIRS = 6;

template <bool Bind, bool Ports>
__global__ void __launch_bounds__(32) cycle_start(RamArgs a) {
  const unsigned lane = threadIdx.x;
  const F128 *halves = f(a, 22);
  const uint64_t low_mask = (1ull << a.x[11]) - 1;
  const F128 challenge = cycle_challenge(a);
  const F128 port_protection = Ports && !Bind ? protected_cycle_scale(a) : zero();
  F128 bound_sums[3]{};
  for (uint64_t chunk = blockIdx.x; chunk < a.n[1]; chunk += gridDim.x) {
    F128 sum = zero();
    F128 own = zero(), cross = zero(), mass = zero();
    F128 own_total = zero(), cross_total = zero(), mass_total = zero();
    uint64_t key = ~0ull;
    const auto flush = [&]() {
      if (key != ~0ull) {
        const F128 high = halves[a.x[13] + reverse(key, a.x[12])];
        own_total = f128_add(own_total, f128_mul(high, own));
        cross_total = f128_add(cross_total, f128_mul(high, cross));
        mass_total = f128_add(mass_total, f128_mul(high, mass));
      }
      own = cross = mass = zero();
    };
    const F128 offset = Bind ? f(a, 21)[chunk] : zero();
    const uint32_t *directory = port_cycles(a);
    const auto *projected = reinterpret_cast<const F128 *>(a.port_cycle.projected);
    uint64_t next_port = 0, port_end = 0;
    F128 port_summary[5]{};
    if constexpr (Ports) {
      const unsigned begin = lane == 0 ? find_port_cycle(directory, chunk * 4096, 0, a.ports.occupied_cycles) : 0;
      next_port = __shfl_sync(0xffffffffu, begin, 0);
      const unsigned end = lane == 0 ? find_port_cycle(directory, (chunk + 1) * 4096, next_port,
                                                       a.ports.occupied_cycles) : 0;
      port_end = __shfl_sync(0xffffffffu, end, 0);
    }
    for (uint64_t first = chunk * 4096;
         first < (chunk + 1) * 4096 && first < a.n[0]; first += 32) {
      const uint64_t c = first + lane;
      const bool active = c < a.n[0];
      const F128 weight = active ? global(a, decode(a, c)) : zero();
      const bool stored = active && store(a, c);
      const F128 inc = stored ? f(a, 8)[c] : zero();
      F128 delta = stored ? f128_mul(weight, inc) : zero();
      F128 port_read = zero(), port_write = zero();
      bool has_port = false;
      if constexpr (Ports) {
        if (next_port < port_end) {
          const uint64_t at = find_port_cycle(directory, c, next_port, port_end);
          has_port = at < port_end && directory[4 * at] == c;
          // The last lane establishes the directory start for the next warp step.
          next_port = __shfl_sync(0xffffffffu, unsigned(at + has_port), 31);
          if (has_port) {
            if constexpr (!Bind)
              port_read = projected[2 * at];
            port_write = projected[2 * at + 1];
            delta = f128_add(delta, port_write);
          }
        }
      }
      const F128 prefix = warp_prefix(delta);
      F128 local = f128_add(sum, f128_add(prefix, delta));
      if (stored && a.x[20])
        local = f128_add(local, f128_mul(f(a, 10)[a.x[19]], inc));
      sum = f128_add(sum, lane_value(prefix, 31));
      const F128 partner = shuffle_xor(local, 1);
      if constexpr (Bind) {
        const F128 other_weight = shuffle_xor(weight, 1);
        F128 selector = zero(), value = zero();
        if (active && (lane & 1) == 0) {
          selector = bind_checkpoint(weight, other_weight, challenge);
          value = f128_add(bind_checkpoint(local, partner, challenge), offset);
          f(a, 18)[c >> 1] = selector;
          f(a, 19)[c >> 1] = value;
        }
        const F128 next_selector = shuffle_xor(selector, 2);
        const F128 next_value = shuffle_xor(value, 2);
        if (active && (lane & 3) == 0)
          accumulate_pair(bound_sums, selector, next_selector, value, next_value,
                          pair_weight(a, c >> 2));
      } else if (active) {
        if (a.n[0] == 2) {
          constexpr unsigned saved = Ports ? SAVED_PORT_PAIRS : 3;
          f(a, 15)[saved + c] = weight;
          f(a, 15)[saved + 2 + c] = local;
        }
        const uint64_t pair = c >> 1;
        if constexpr (Ports) {
          if (has_port) {
            const bool high = lane & 1;
            add_port_read(port_summary, port_read, local, partner, high);
            add_port_write(a, port_summary, port_write, port_protection, pair, high);
            if (!high)
              port_summary[3] = f128_add(port_summary[3], port_read);
            port_summary[4] = f128_add(port_summary[4], port_read);
          }
        }
        if ((pair >> a.x[11]) != key) {
          flush();
          key = pair >> a.x[11];
        }
        const F128 u = f128_mul(halves[reverse(pair & low_mask, a.x[11])], weight);
        own = f128_add(own, f128_mul(u, local));
        cross = f128_add(cross, f128_mul(u, partner));
        mass = f128_add(mass, u);
      }
    }
    if constexpr (!Bind) {
      flush();
      for (unsigned offset = 16; offset > 1; offset >>= 1) {
        own_total = f128_add(own_total, shuffle_xor(own_total, offset));
        mass_total = f128_add(mass_total, shuffle_xor(mass_total, offset));
      }
      for (unsigned offset = 16; offset; offset >>= 1)
        cross_total = f128_add(cross_total, shuffle_xor(cross_total, offset));
      const F128 odd = lane_value(own_total, 1);
      F128 *out = f(a, 6) + (Ports ? 10 : 5) * chunk;
      if constexpr (Ports) {
#pragma unroll
        for (unsigned i = 0; i < 5; i++) {
          for (unsigned shift = 16; shift; shift >>= 1)
            port_summary[i] = f128_add(port_summary[i], shuffle_xor(port_summary[i], shift));
          if (lane == 0)
            out[5 + i] = port_summary[i];
        }
      }
      if (lane == 0) {
        out[0] = own_total;
        out[1] = f128_add(f128_add(own_total, odd), cross_total);
        out[3] = mass_total;
        f(a, 21)[chunk] = sum;
      } else if (lane == 1) {
        out[2] = own_total;
        out[4] = mass_total;
      }
    }
  }
  if constexpr (Bind) {
    if (blockIdx.x == 0 && lane == 0 && active_cycles(a) < a.n[0])
      add_suffix_moments(a, bound_sums);
    for (unsigned k = 0; k < 3; k++) {
      for (unsigned offset = 16; offset; offset >>= 1)
        bound_sums[k] = f128_add(bound_sums[k], shuffle_xor(bound_sums[k], offset));
      if (lane == 0)
        cycle_moment_output(a)[k] = bound_sums[k];
    }
  }
}

__global__ void cycle(RamArgs a) {
  F128 sums[3]{};
  const uint64_t active = active_cycles(a);
  const uint64_t width = 1ull << (a.x[10] - 1);
  const uint64_t inputs = (active + width - 1) / width;
  const uint64_t pairs = (inputs + 3) / 4;
  const F128 challenge = cycle_challenge(a);
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < pairs;
       p += uint64_t(gridDim.x) * blockDim.x) {
    F128 v[2][2];
    for (unsigned t = 0; t < 2; t++) {
      const F128 *input = f(a, 16 + t) + 4 * p;
      F128 *output = f(a, 18 + t) + 2 * p;
      if (4 * p + 3 < inputs) {
        v[t][0] = output[0] = bind_checkpoint(input[0], input[1], challenge);
        v[t][1] = output[1] = bind_checkpoint(input[2], input[3], challenge);
      } else {
        const F128 tail = f(a, 15)[6 + t];
        for (unsigned s = 0; s < 2; s++) {
          const uint64_t first = 4 * p + 2 * s;
          v[t][s] = tail;
          if (first < inputs) {
            const F128 other = first + 1 < inputs ? input[2 * s + 1] : tail;
            v[t][s] = output[s] = bind_checkpoint(input[2 * s], other, challenge);
          }
        }
      }
    }
    accumulate_pair(sums, v[0][0], v[0][1], v[1][0], v[1][1], pair_weight(a, p));
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && active < a.n[0])
    add_suffix_moments(a, sums);
  block_reduce<3>(sums, cycle_moment_output(a));
}

__global__ void port_cycle_moments(RamArgs a) {
  F128 sums[3]{};
  const auto *directory = port_cycles(a);
  const auto *reads = reinterpret_cast<const F128 *>(a.port_cycle.group_reads);
  const auto *writes = reinterpret_cast<const F128 *>(a.port_cycle.writer_weights);
  auto *prefixes = reinterpret_cast<F128 *>(a.port_cycle.prefixes);
  const F128 *bound_z = f(a, 19);
  const F128 challenge = cycle_challenge(a);
  const F128 protection = protected_cycle_scale(a);
  const unsigned binds = a.x[10];
  for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < a.port_cycle.group_count;
       j += uint64_t(gridDim.x) * blockDim.x) {
    const uint32_t *group = cycle_groups(a) + 4 * j;
    const uint32_t cycle = directory[4ull * group[3]], suffix = cycle >> binds;
    const F128 prefix = f128_mul(prefixes[j], boolean_weight(challenge, (cycle >> (binds - 1)) & 1));
    prefixes[j] = prefix;
    add_port_read(sums, f128_mul(prefix, reads[j]), bound_z[suffix], bound_z[suffix ^ 1], suffix & 1);
    if (a.ports.q && group_writes(group))
      add_port_write(a, sums, f128_mul(prefix, writes[group[2]]), protection, suffix >> 1, suffix & 1);
  }
  block_reduce(sums, cycle_moment_output(a) + 3);
}

template <bool Ports>
__global__ void extract(RamArgs a) {
  if (threadIdx.x || blockIdx.x)
    return;
  constexpr unsigned saved = Ports ? SAVED_PORT_PAIRS : 3;
  for (unsigned t = 0; t < 2; t++)
    for (unsigned s = 0; s < 2; s++)
      f(a, 15)[2 * t + s] = a.x[10] != 0
          ? ((uint64_t(s) << a.x[10]) < active_cycles(a)
              ? f(a, 16 + t)[s] : f(a, 15)[6 + t])
          : f128_add(f(a, 15)[saved + 2 * t + s], t == 1 ? f(a, 21)[0] : zero());
}

__global__ void extract_port_families(RamArgs a) {
  const auto *offsets = reinterpret_cast<const uint32_t *>(a.port_cycle.family_offsets);
  const auto *indices = reinterpret_cast<const uint32_t *>(a.port_cycle.family_groups);
  const auto *directory = port_cycles(a);
  const auto *reads = reinterpret_cast<const F128 *>(a.port_cycle.group_reads);
  const auto *writes = reinterpret_cast<const F128 *>(a.port_cycle.writer_weights);
  const auto *prefixes = reinterpret_cast<const F128 *>(a.port_cycle.prefixes);
  const F128 challenge = cycle_challenge(a);
  __shared__ F128 reply[2];
  for (uint64_t family = blockIdx.x; family < a.port_cycle.family_count; family += gridDim.x) {
    const uint32_t *range = offsets + 2 * family;
    const bool has_write_share = range[1] < range[3];
    F128 sums[2]{};
    for (uint64_t i = uint64_t(range[0]) + threadIdx.x; i < range[2]; i += blockDim.x) {
      const uint32_t j = indices[i];
      const uint32_t *group = cycle_groups(a) + 4ull * j;
      const uint32_t cycle = directory[4ull * group[3]];
      const F128 eq = f128_mul(prefixes[j], boolean_weight(challenge, (cycle >> a.x[10]) & 1));
      sums[0] = f128_add(sums[0], f128_mul(eq, reads[j]));
      if (has_write_share && group_writes(group))
        sums[1] = f128_add(sums[1], f128_mul(eq, writes[group[2]]));
    }
    block_reduce(sums, reply);
    if (threadIdx.x == 0) {
      f(a, 15)[4 + family] = reply[0];
      if (has_write_share)
        f(a, 15)[4 + a.port_cycle.family_count + range[1]] = reply[1];
    }
    __syncthreads();
  }
}
