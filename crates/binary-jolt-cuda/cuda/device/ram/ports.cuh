// Included by ram.cu in namespace bjg.
struct FlatBuild {
  const uint64_t *events, *raw_deltas, *trace, *inc, *rd_pre;
  F128* lift;
  const uint32_t* rules;
  uint32_t *cycles, *occurrences, *writers;
  uint64_t* records;
  F128 *deltas, *blocks;
  uint32_t count, words, writes, rules_count, log_t, address_bits, raw_count, writer_groups;
  uint64_t* seen;
};
static_assert(sizeof(FlatBuild) == 14 * 8 + 8 * 4);
struct PortBuild : FlatBuild { IndexedPack indexed; };

struct CompactStream {
  uint64_t headers;
  uint64_t words;
  uint32_t capacity;
  uint32_t kind;
};
static_assert(sizeof(CompactStream) == 24);

struct CompactScatter {
  CompactStream streams[ranked::MaxStreams];
  uint32_t* meta;
  uint64_t invocation;
  uint64_t generation;
  uint32_t slot_count;
  uint32_t enabled;

  __device__ void latch_fault() const {
    if (meta) atomicOr(meta + 2u * slot_count, 1u);
  }
};
static_assert(sizeof(CompactScatter) == ranked::MaxStreams * 24 + 3 * 8 + 2 * 4);

inline bool valid_compact_scatter(const CompactScatter& c, uint32_t log_t) {
  if (!c.enabled) return true;
  if (!c.meta || !c.slot_count || c.slot_count > ranked::MaxStreams ||
      !c.invocation || !c.generation || !log_t || log_t > 26)
    return false;
  const uint32_t max_cap = 1u << log_t;
  for (uint32_t s = 0; s < c.slot_count; ++s) {
    const auto& cs = c.streams[s];
    if (cs.kind == 0) {
      if (cs.headers || cs.words || cs.capacity) return false;
    } else if (cs.kind >= ranked::Load && cs.kind <= ranked::Sponge) {
      if (cs.capacity > max_cap) return false;
      if (cs.capacity != 0 && (!cs.headers || !cs.words)) return false;
      if (cs.capacity == 0 && (cs.headers || cs.words)) return false;
    } else {
      return false;
    }
  }
  return true;
}

__device__ void compact_init_meta(const CompactScatter& c) {
  if (!c.enabled || !c.meta) return;
  const uint32_t n = c.slot_count;
  for (uint32_t s = 0; s < n; ++s) {
    c.meta[s] = 0u;
    c.meta[n + s] = 0u;
  }
  c.meta[2u * n + 0u] = 0u;
  c.meta[2u * n + 1u] = n;
  c.meta[2u * n + 2u] = uint32_t(c.invocation);
  c.meta[2u * n + 3u] = uint32_t(c.invocation >> 32);
  c.meta[2u * n + 4u] = uint32_t(c.generation);
  c.meta[2u * n + 5u] = uint32_t(c.generation >> 32);
}

__global__ void compact_init_zero_kernel(CompactScatter c) {
  if (!global_thread()) compact_init_meta(c);
}

inline bool valid_port_counts(const FlatBuild& a) {
  return a.log_t && a.log_t <= 31 && a.address_bits && a.address_bits <= 31 &&
         a.count <= (1u << a.log_t) &&
         bool(a.count) == bool(a.words) && a.count <= a.words && a.words <= (1u << 31) &&
         a.writer_groups <= a.count && a.writer_groups <= a.writes && a.writes <= a.words &&
         (1ull << a.log_t) + a.words + a.writes <= UINT32_MAX;
}

// Even when all family streams are empty the directory has one sentinel,
// and the lift and failure word are inputs to the native RAM scan.
inline bool valid_indexed_build(const PortBuild& a) {
  return valid_port_counts(a) && a.log_t <= 26 && a.address_bits <= 25 &&
         a.indexed.families.valid(a.rules_count, 1u << a.log_t) &&
         a.indexed.families.groups == a.count && !a.events && !a.raw_count && a.indexed.bit &&
         a.indexed.bases && a.cycles && a.lift && a.trace && a.inc && a.rd_pre && a.rules &&
         bool(a.indexed.local) == bool(a.count) && bool(a.records) == bool(a.count) &&
         (!a.count || (a.occurrences && a.blocks && a.seen)) &&
         (!a.writes || (a.writers && a.deltas));
}

struct PortPrefix {
  uint32_t words, writes, loads, stores, writer_groups;

  __device__ void append(PortPrefix other) {
    // A malformed stream must not wrap around and reuse an earlier output slot.
    if (other.words > UINT32_MAX - words) __trap();
    words += other.words;
    writes += other.writes;
    loads += other.loads;
    stores += other.stores;
    writer_groups += other.writer_groups;
  }

  __device__ F128 packed() const {
    return {words | (uint64_t(writes) << 32), loads | (uint64_t(stores) << 32)};
  }
};

__device__ PortPrefix port_unpack(F128 v, uint32_t groups = 0) {
  return {uint32_t(v.lo), uint32_t(v.lo >> 32), uint32_t(v.hi), uint32_t(v.hi >> 32), groups};
}

// Counts use integer addition, unlike the XOR scan for RAM values.
__device__ PortPrefix port_exclusive(PortPrefix v) {
  __shared__ PortPrefix totals[kWarps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  PortPrefix prefix{};
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const F128 other = shuffle_up(v.packed(), offset);
    const unsigned groups = __shfl_up_sync(0xffffffffu, v.writer_groups, offset);
    if (lane >= offset) {
      const PortPrefix prior = port_unpack(other, groups);
      v.append(prior);
      prefix.append(prior);
    }
  }
  __syncthreads();
  if (lane == 31) totals[warp] = v;
  __syncthreads();
  for (unsigned w = 0; w < warp; ++w) prefix.append(totals[w]);
  return prefix;
}

__device__ unsigned port_rule(const PortBuild& a, uint64_t header) {
  // Advice codes overlap some (offset, kind) pairs. Only calls set bit 63.
  const bool call = header >> 63;
  const unsigned code = unsigned((header & ~(1ull << 63)) >> 32);
  for (unsigned i = 0; i < a.rules_count; ++i) {
    const uint32_t* rule = a.rules + 8ull * i;
    if (rule[0] == code && (rule[2] == 0) == call) return i;
  }
  __trap();
  return 0;
}

__device__ PortPrefix port_count(const uint32_t* rule) {
  PortPrefix count{};
  count.loads = rule[2] == 1;
  count.stores = rule[2] == 2;
  for (unsigned p = 0; p < 3; ++p) {
    const unsigned port = rule[4 + p];
    count.words += port & 255;
    if (port & 256) count.writes += port & 255;
  }
  count.writer_groups = count.writes != 0;
  return count;
}

__device__ void port_check_straddle(const PortBuild& a, const uint64_t* event, const uint32_t* rule) {
  const uint32_t cycle = uint32_t(event[0]);
  const bool store = rule[2]==ranked::Store;
  if ((a.trace[cycle] & ~kStore) != event[1] || bool(a.trace[cycle] & kStore) != store) __trap();
  if (store) {
    const auto delta = ranked::store_delta(rule,event[2],event[3],a.rd_pre[cycle]);
    if (!delta.matches(event[4],event[5])) __trap();
  } else if (event[4] || event[5]) __trap();
}

__device__ unsigned packed_rule(const PortBuild& a, unsigned i) {
  if (!a.indexed.local) return port_rule(a,a.events[6ull*i]);
  const uint64_t key=a.records[i];
  const auto& s=a.indexed.families.at(key>>48);
  const unsigned index=stream_rule(s,uint32_t(key),a.rules);
  const uint32_t* rule=a.rules+8ull*index;
  if (rule[1]!=(key>>48) || rule[7]!=uint16_t(key>>32)) __trap();
  return index;
}

__device__ unsigned packed_cycle(const PortBuild& a, unsigned i) {
  if (!a.indexed.local) return uint32_t(a.events[6ull*i]);
  const uint64_t key=a.records[i];
  return a.indexed.families.at(key>>48).cycle(uint32_t(key));
}

__device__ const uint64_t* packed_event(const PortBuild& a, unsigned i, const uint32_t* rule,
                                        uint64_t (&words)[6]) {
  if (!a.indexed.local) return a.events+6ull*i;
  const auto& s=a.indexed.families.at(rule[1]);
  const unsigned r=uint32_t(a.records[i]);
  words[0]=s.cycle(r) | (uint64_t(rule[0])<<32) | (uint64_t(!s.crossing())<<63);
  words[1]=s.base(r,0);
  if (s.crossing()) {
    words[2]=s.old(r,0);
    words[3]=s.old(r,1);
    words[4]=s.kind==2 ? s.delta(r,0) : 0;
    words[5]=s.kind==2 ? s.delta(r,1) : 0;
  } else {
    words[2]=s.base(r,1);
    words[3]=s.base(r,2);
    words[4]=0;
    words[5]=r;
  }
  return words;
}

constexpr unsigned kLoadPairs = 26u;
constexpr unsigned kStorePairs = 11u;
constexpr unsigned kStraddleClasses = kLoadPairs + kStorePairs;

__device__ uint32_t* class_tiles_ptr(const PortBuild& a, unsigned tiles) {
  return reinterpret_cast<uint32_t*>(a.seen + 2ull * a.count + tiles);
}

__device__ uint32_t straddle_public_rank(const uint32_t* totals, unsigned kind,
                                         unsigned local, uint32_t k) {
  const unsigned base = kind == ranked::Store ? kLoadPairs : 0u;
  const unsigned count = kind == ranked::Store ? kStorePairs : kLoadPairs;
  if (local >= count) __trap();
  const uint32_t c = totals[base + local];
  if (k >= c) __trap();
  // Highest differing bit between c and k is the dyadic tile log_size containing k.
  const unsigned b = 31u - unsigned(__clz(c ^ k));
  const uint32_t wider_mask = b >= 31u ? 0u : (~0u << (b + 1u));
  const uint32_t same_bit = 1u << b;
  uint32_t global_start = 0u;
  for (unsigned j = 0; j < count; ++j) {
    const uint32_t cj = totals[base + j];
    global_start += cj & wider_mask;
    if (j < local) global_start += cj & same_bit;
  }
  return global_start + (k & (same_bit - 1u));
}

__device__ void port_scatter_compact(const PortBuild& a, const CompactScatter& compact,
                                     const uint32_t* rule, const uint64_t* event, uint32_t cycle,
                                     uint64_t record, PortPrefix count) {
  if (!compact.enabled) return;
  const uint32_t slot = rule[1];
  if (slot >= compact.slot_count) { compact.latch_fault(); return; }
  const CompactStream& cs = compact.streams[slot];
  if (cs.kind == 0) return;
  if (record >= cs.capacity || !cs.headers || !cs.words) { compact.latch_fault(); return; }
  const uint32_t local = rule[7];
  if (cs.kind == ranked::Load || cs.kind == ranked::Store) {
    const uint32_t max_local = cs.kind == ranked::Load ? 26u : 11u;
    const uint32_t expected_writes = cs.kind == ranked::Store ? 2u : 0u;
    if (rule[2] != cs.kind || count.writes != expected_writes || event[1] >= (1ull << 25) ||
        local >= max_local) {
      compact.latch_fault();
      return;
    }
    auto* keys = reinterpret_cast<uint64_t*>(cs.headers);
    auto* words = reinterpret_cast<uint64_t*>(cs.words);
    keys[record] = uint64_t(cycle) | (event[1] << 32) | (uint64_t(local) << 57);
    words[2ull * record + 0] = event[4];
    words[2ull * record + 1] = event[5];
  } else if (cs.kind == ranked::Short || cs.kind == ranked::Sponge) {
    const unsigned delta_words = cs.kind == ranked::Sponge ? 25u : 4u;
    if (rule[2] != 0 || count.writes != delta_words || cycle >= (1u << 26) || local >= 2u ||
        event[4] > a.raw_count || delta_words > a.raw_count - event[4]) {
      compact.latch_fault();
      return;
    }
    auto* headers = reinterpret_cast<uint32_t*>(cs.headers);
    auto* deltas = reinterpret_cast<uint64_t*>(cs.words);
    headers[4ull * record + 0] = cycle | (local << 26);
    headers[4ull * record + 1] = (rule[4] & 255u) ? uint32_t(event[1]) : 0u;
    headers[4ull * record + 2] = (rule[5] & 255u) ? uint32_t(event[2]) : 0u;
    headers[4ull * record + 3] =
        cs.kind == ranked::Short && (rule[6] & 255u) ? uint32_t(event[3]) : 0u;
    for (unsigned lane = 0; lane < delta_words; ++lane) {
      deltas[uint64_t(delta_words) * record + lane] = a.raw_deltas[event[4] + lane];
    }
  } else {
    compact.latch_fault();
    return;
  }
  atomicMax(compact.meta + slot, uint32_t(record + 1));
  atomicAdd(compact.meta + compact.slot_count + slot, 1u);
}

__device__ void port_emit(const PortBuild& a, unsigned i, unsigned index, PortPrefix start,
                          PortPrefix count, uint32_t straddle_rank,
                          const CompactScatter& compact = {}) {
  const uint32_t* rule = a.rules + 8ull * index;
  uint64_t gathered[6];
  const auto* event = packed_event(a,i,rule,gathered);
  const uint32_t cycle = uint32_t(event[0]);
  if (cycle >= (1u << a.log_t) || (i && cycle <= packed_cycle(a,i-1)) ||
      start.words > a.words || count.words > a.words - start.words ||
      start.writes > a.writes || count.writes > a.writes - start.writes) { a.indexed.families.reject(); return; }
  if ((a.trace[cycle] & kStore) && a.inc[cycle] != 0) __trap();
  const bool straddle = rule[2] != 0;
  if (straddle) {
    port_check_straddle(a, event, rule);
  } else if (!a.indexed.local && count.writes && (event[4] > a.raw_count || count.writes > a.raw_count - event[4])) {
    __trap();
  }
  const uint64_t record = straddle ? uint64_t(straddle_rank) : event[5];
  if (rule[3] > 31 || record >= (1ull << rule[3])) __trap();
  // One record per family and index, across all flavours. The projected
  // claims are not live until the address pass has consumed this directory.
  const unsigned long long key = (uint64_t(rule[1]) << 32) | (record + 1);
  const uint64_t slots = 2ull * a.count;
  const uint64_t hash = key * 0x9e3779b97f4a7c15ULL;
  uint64_t slot = __umul64hi(hash, slots);
  for (;;) {
    const auto prior = atomicCAS(reinterpret_cast<unsigned long long*>(a.seen + slot), 0ULL, key);
    if (!prior) break;
    if (prior == key) __trap();
    if (++slot == slots) slot = 0;
  }
  const uint64_t packed = record | (uint64_t(rule[7]) << 32) | (uint64_t(rule[1]) << 48);
  if (a.indexed.local) {
    if (packed != a.records[i]) { a.indexed.families.reject(); return; }
  } else a.records[i] = packed;
  uint32_t* row = a.cycles + 4ull * i;
  row[0] = cycle;
  row[1] = start.words;
  row[2] = start.writes;
  row[3] = index;
  const uint64_t limit = 1ull << a.address_bits;
  unsigned occurrence = start.words, writer = start.writes;
  for (unsigned p = 0; p < 3; ++p) {
    const unsigned port = rule[4 + p], width = port & 255;
    if (!width) continue;
    const uint64_t base = event[1 + p];
    if (base >= limit || width > limit - base) __trap();
    for (unsigned lane = 0; lane < width; ++lane, ++occurrence) {
      a.occurrences[2ull * occurrence] = a.indexed.local ? i : cycle;
      a.occurrences[2ull * occurrence + 1] = uint32_t(base + lane);
      if (port & 256) {
        const unsigned w = writer - start.writes;
        const uint64_t raw = straddle ? event[4 + w] : a.indexed.local ?
             a.indexed.families.at(rule[1]).delta(uint32_t(record),w) : a.raw_deltas[event[4] + w];
        a.writers[writer] = occurrence;
        a.deltas[writer++] = lift(a.lift, raw);
      }
    }
  }
  if (compact.enabled && !a.indexed.local) {
    port_scatter_compact(a, compact, rule, event, cycle, record, count);
  }
}

template <bool Emit>
__device__ void port_tiles(const PortBuild& a, unsigned tiles,
                           const CompactScatter& compact = {}) {
  __shared__ uint8_t warp_cls[kWarps][kStraddleClasses];
  __shared__ uint32_t s_totals[kStraddleClasses];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const bool flat_classes = !a.indexed.local && (Emit || tiles > 1u);
  if constexpr (Emit) {
    if (!a.indexed.local && tiles > 1u) {
      if (threadIdx.x < kStraddleClasses) {
        s_totals[threadIdx.x] =
            class_tiles_ptr(a, tiles)[uint64_t(tiles) * kStraddleClasses + threadIdx.x];
      }
      __syncthreads();
    }
  }
  for (unsigned tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const unsigned i = tile * kBlockThreads + threadIdx.x;
    unsigned index = 0;
    unsigned cls = kStraddleClasses;
    PortPrefix count{};
    if (i < a.count) {
      index = packed_rule(a,i);
      const uint32_t* rule = a.rules + 8ull * index;
      count = port_count(rule);
      if (!count.words || rule[2]>ranked::Store || (rule[2] && !ranked::valid_crossing(rule))) __trap();
      if (rule[2] == ranked::Load) {
        if (rule[7] >= kLoadPairs) __trap();
        cls = rule[7];
      } else if (rule[2] == ranked::Store) {
        if (rule[7] >= kStorePairs) __trap();
        cls = kLoadPairs + rule[7];
      }
    }
    PortPrefix start = port_exclusive(count);
    uint32_t straddle_rank = 0u;
    if (flat_classes) {
      const unsigned active_mask = __match_any_sync(0xffffffffu, cls);
      const unsigned in_warp_rank = __popc(active_mask & ((1u << lane) - 1u));
      const unsigned warp_count = __popc(active_mask);
      for (unsigned idx = threadIdx.x; idx < kWarps * kStraddleClasses; idx += kBlockThreads) {
        warp_cls[idx / kStraddleClasses][idx % kStraddleClasses] = 0u;
      }
      __syncthreads();
      if (cls < kStraddleClasses && in_warp_rank == 0u) {
        warp_cls[warp][cls] = uint8_t(warp_count);
      }
      __syncthreads();
      if constexpr (Emit) {
        if (tiles == 1u) {
          if (threadIdx.x < kStraddleClasses) {
            uint32_t sum = 0u;
#pragma unroll
            for (unsigned w = 0; w < kWarps; ++w) sum += warp_cls[w][threadIdx.x];
            s_totals[threadIdx.x] = sum;
          }
          __syncthreads();
        }
        if (cls < kStraddleClasses) {
          uint32_t in_tile = in_warp_rank;
          for (unsigned w = 0; w < warp; ++w) in_tile += warp_cls[w][cls];
          const uint32_t base_k =
              tiles > 1u ? class_tiles_ptr(a, tiles)[uint64_t(tile) * kStraddleClasses + cls]
                         : 0u;
          const uint32_t* rule = a.rules + 8ull * index;
          straddle_rank = straddle_public_rank(s_totals, rule[2], rule[7], base_k + in_tile);
        }
      } else if (threadIdx.x < kStraddleClasses) {
        uint32_t sum = 0u;
#pragma unroll
        for (unsigned w = 0; w < kWarps; ++w) sum += warp_cls[w][threadIdx.x];
        class_tiles_ptr(a, tiles)[uint64_t(tile) * kStraddleClasses + threadIdx.x] = sum;
      }
      __syncthreads();
    }
    if constexpr (Emit) {
      if (i < a.count) {
        start.append(port_unpack(a.blocks[tile]));
        if (a.indexed.local) {
          straddle_rank = count.stores ? start.stores : start.loads;
        }
        port_emit(a, i, index, start, count, straddle_rank, compact);
      }
    } else if (threadIdx.x == kBlockThreads - 1) {
      start.append(count);
      a.blocks[tile] = start.packed();
      a.seen[2ull*a.count+tile] = start.writer_groups;
    }
  }
}

__device__ void port_scan_tiles(const PortBuild& a, unsigned tiles,
                                const CompactScatter& compact = {}) {
  if (compact.enabled && threadIdx.x == 0) compact_init_meta(compact);
  const unsigned per = (tiles + kBlockThreads - 1) / kBlockThreads;
  const unsigned first = threadIdx.x * per, end = first + per < tiles ? first + per : tiles;
  PortPrefix total{};
  for (unsigned i = first; i < end; ++i) total.append(port_unpack(a.blocks[i], a.seen[2ull*a.count+i]));
  PortPrefix prefix = port_exclusive(total);
  for (unsigned i = first; i < end; ++i) {
    const PortPrefix next = port_unpack(a.blocks[i], a.seen[2ull*a.count+i]);
    a.blocks[i] = prefix.packed();
    prefix.append(next);
  }
  if (!a.indexed.local && tiles > 1u && threadIdx.x < kStraddleClasses) {
    uint32_t* ct = class_tiles_ptr(a, tiles);
    uint32_t* totals = ct + uint64_t(tiles) * kStraddleClasses;
    uint32_t acc = 0u;
    for (unsigned t = 0; t < tiles; ++t) {
      const uint64_t idx = uint64_t(t) * kStraddleClasses + threadIdx.x;
      const uint32_t val = ct[idx];
      ct[idx] = acc;
      acc += val;
    }
    totals[threadIdx.x] = acc;
  }
  if (threadIdx.x == kBlockThreads - 1) {
    if (prefix.words != a.words || prefix.writes != a.writes ||
        prefix.writer_groups != a.writer_groups) { a.indexed.families.reject(); return; }
    uint32_t* end_row = a.cycles + 4ull * a.count;
    end_row[0] = 1u << a.log_t;
    end_row[1] = a.words;
    end_row[2] = a.writes;
    end_row[3] = 0;
  }
}

__device__ void pack_rows(const PortBuild& a, unsigned tiles, F128Mul mul, const F128* bit,
                          const CompactScatter& compact = {}) {
  const auto grid=cooperative_groups::this_grid();
  if (compact.enabled && (a.indexed.local || a.indexed.families.count)) {
    if (!global_thread()) compact.latch_fault();
    return;
  }
  for (uint64_t i=global_thread();i<2ull*a.count;i+=grid_stride()) a.seen[i]=0;
  if (a.indexed.families.count) {
    const auto& indexed=a.indexed;
    const unsigned last=((1u<<a.log_t)+255)/256;
    if (indexed.bases[last]!=a.count || indexed.bases[0]!=0) indexed.families.reject();
    if (global_thread()<6) {
      const unsigned j=global_thread();
      const F128 expected=bit[j];
      if (expected.lo!=indexed.bit[j].lo || expected.hi!=indexed.bit[j].hi)
        indexed.families.reject();
    }
    for (unsigned i=global_thread();i<=a.count;i+=grid_stride())
      for (unsigned j=0;j<4;++j) a.cycles[4ull*i+j]=0;
    for (unsigned i=global_thread();i<a.count;i+=grid_stride()) a.records[i]=UINT64_MAX;
    if (global_thread()<64) {
      F128 weight{1,0};
      for (unsigned j=0;j<6;++j)
        weight=mul(weight,add(indexed.bit[j],F128{1u^((global_thread()>>j)&1u),0}));
      a.lift[global_thread()]=weight;
    }
    grid.sync();
    for (unsigned i=global_thread();i<a.count;i+=grid_stride()) {
      if (indexed.families.failed()) break;
      const unsigned slot=indexed.families.owner(i);
      const auto& s=indexed.families.at(slot);
      const unsigned r=i-s.start, c=s.cycle(r);
      if (c>=(1u<<a.log_t)) { indexed.families.reject(); continue; }
      const unsigned tile=c>>8, base=indexed.bases[tile];
      const unsigned rank=base+indexed.local[i];
      if (base>=a.count || rank>=a.count || rank>=indexed.bases[tile+1]) { indexed.families.reject(); continue; }
      const unsigned j=stream_rule(s,r,a.rules);
      if (j==UINT32_MAX) { indexed.families.reject(); continue; }
      const auto* rule=a.rules+8ull*j;
      if (rule[1]!=slot || rule[7]>65535) { indexed.families.reject(); continue; }
      const uint64_t packed=r | (uint64_t(rule[7])<<32) | (uint64_t(slot)<<48);
      if (atomicCAS(reinterpret_cast<unsigned long long*>(a.records+rank),~0ull,packed)!=~0ull)
        { indexed.families.reject(); continue; }
    }
  }
  grid.sync();
  if (!a.indexed.families.failed()) port_tiles<false>(a,tiles,compact);
  grid.sync();
  if (!blockIdx.x && !__syncthreads_or(a.indexed.families.failed())) port_scan_tiles(a,tiles,compact);
  grid.sync();
  if (!__syncthreads_or(a.indexed.families.failed())) port_tiles<true>(a,tiles,compact);
  grid.sync();
  if (a.indexed.families.failed())
    for (unsigned i=global_thread();i<=a.count;i+=grid_stride())
      for (unsigned j=0;j<4;++j) a.cycles[4ull*i+j]=0;
}

__global__ void pack_ports(PortBuild a, unsigned tiles, F128Mul mul, const F128* bit) {
  pack_rows(a, tiles, mul, bit);
}

__global__ void pack_ports_compact(PortBuild a, CompactScatter compact, unsigned tiles,
                                   F128Mul mul, const F128* bit) {
  pack_rows(a, tiles, mul, bit, compact);
}

extern "C" int bjg_ram_ports_build(const FlatBuild* a, const CompactScatter* compact,
                                   void* stream) {
  if (!a || !valid_port_counts(*a)) return cudaErrorInvalidValue;
  const bool scatter = compact && compact->enabled;
  if (scatter && !valid_compact_scatter(*compact, a->log_t)) return cudaErrorInvalidValue;
  if (!a->count) {
    if (scatter) {
      compact_init_zero_kernel<<<1, 1, 0, cudaStream_t(stream)>>>(*compact);
      return cudaGetLastError();
    }
    return cudaSuccess;
  }
  if (!a->events || !a->trace || !a->inc || !a->rd_pre ||
      !a->rules || !a->rules_count || !a->cycles || !a->occurrences || !a->records ||
      !a->blocks || !a->seen || (a->raw_count && !a->raw_deltas) ||
      (a->writes && (!a->writers || !a->deltas || !a->lift)))
    return cudaErrorInvalidValue;
  const unsigned tiles = (a->count + kBlockThreads - 1) / kBlockThreads;
  if (scatter) {
    return resident_ram(cudaStream_t(stream), pack_ports_compact, tiles, PortBuild{*a, {}},
                        *compact, tiles, multiplier(), static_cast<const F128*>(nullptr));
  }
  return resident_ram(cudaStream_t(stream), pack_ports, tiles, PortBuild{*a, {}}, tiles,
                      multiplier(), static_cast<const F128*>(nullptr));
}

__global__ void port_final_words(FlatBuild a, unsigned long long* words) {
  for (uint64_t i = global_thread(); i < a.count; i += grid_stride()) {
    const uint64_t* event = a.events + 6 * i;
    const uint32_t* row = a.cycles + 4 * i;
    if (row[3] >= a.rules_count || row[2] > row[6] || row[6] > a.writes) __trap();
    const uint32_t* rule = a.rules + 8ull * row[3];
    if (row[6] - row[2] != port_count(rule).writes) __trap();
    for (unsigned w = row[2]; w < row[6]; ++w) {
      const unsigned occurrence = a.writers[w], lane = w - row[2];
      if (occurrence >= a.words || occurrence < row[1] || occurrence >= row[5]) __trap();
      if (rule[2] ? lane >= 2 : (event[4] >= a.raw_count || lane >= a.raw_count - event[4]))
        __trap();
      const uint64_t raw = rule[2] ? event[4 + lane] : a.raw_deltas[event[4] + lane];
      xor_ram(words, 1ull << a.address_bits, a.occurrences[2ull * occurrence + 1], raw);
    }
  }
}

extern "C" int bjg_ram_ports_final(const FlatBuild* a, unsigned long long* words, void* stream) {
  if (!a || !a->address_bits || a->address_bits > 31) return cudaErrorInvalidValue;
  if (!a->writes) return cudaSuccess;
  if (!a->events || !a->rules || !a->cycles || !a->occurrences || !a->writers || !words ||
      (a->raw_count && !a->raw_deltas))
    return cudaErrorInvalidValue;
  port_final_words<<<grid_for(a->count), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, words);
  return cudaGetLastError();
}
