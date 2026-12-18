struct HistoryPrepare {
  HistoryDirectory<HistorySlot<uint32_t,uint64_t>> families;
  const uint64_t *incoming, *trace, *inc, *rd_pre, *old;
  uint64_t* initial;
  unsigned long long *out, *presence, *masks[2];
  uint32_t* bases;
  uint8_t* local;
  uint32_t* summaries;
  uint32_t cycles, entries, words, tiles;
  uint32_t* rules;
  uint32_t expected[128];
  const uint64_t* completion;
  uint64_t generation, invocation;
};
static_assert(sizeof(HistoryPrepare) == 1448);

#include "cooperative.cuh"

template<class Slot>
__device__ unsigned stream_rule(const Slot& s, unsigned r, const uint32_t* rules) {
  const unsigned code = s.code(r);
  for (unsigned j = s.first_rule; j < s.first_rule + s.rule_count; ++j) {
    const auto* rule = rules + 8ull*j;
    if (rule[2] == s.category() && code == (s.crossing() ? rule[7] : rule[6]>>16)) return j;
  }
  return UINT32_MAX;
}

template<class T>
__device__ void history_clear(T* ptr, uint64_t n) {
  for (uint64_t i=global_thread(); i<n; i+=grid_stride()) ptr[i]=0;
}

struct HistoryRules { uint32_t words[128*8]; };
__global__ void history_init(HistoryPrepare a, HistoryRules rules, unsigned count) {
  const bool failed = a.completion[2]!=0x5a32444f4e45ull || a.completion[0]!=a.generation ||
                      a.completion[1] || !a.invocation || a.completion[3]!=a.invocation;
  if (global_thread()<=128) a.families.fault[global_thread()]=
      !global_thread() && (failed || ((a.words&1) && a.incoming[a.words]));
  // Failure can leave any subset of the reused arena unwritten. Public readers
  // can inspect these tables after preparation even when the proof is rejected.
  if (failed) {
    for (unsigned slot=0; slot<a.families.count; ++slot) {
      const auto& s=a.families.streams[slot];
      const uint64_t n=s.live;
      history_clear(s.headers,n*s.header_width());
      history_clear(s.payload,n*s.stride);
      if (s.changes) history_clear(s.changes,n*s.delta_width);
    }
  }
  for (unsigned i=global_thread(); i<8*count; i+=grid_stride()) a.rules[i]=rules.words[i];
  for (unsigned i = global_thread(); i < a.entries; i += grid_stride()) {
    const uint64_t word = i < a.words ? a.incoming[i] : 0;
    a.initial[i] = word;
    a.out[i] = word;
  }
  for (unsigned i = global_thread(); i < (a.cycles+63)/64; i += grid_stride()) {
    a.presence[i] = 0;
    if (a.masks[0]) a.masks[0][i] = 0;
    if (a.masks[1]) a.masks[1][i] = 0;
  }
}

// A collision between two families is an error even if both changes are zero.
__global__ void history_mark(HistoryPrepare a) {
  if (a.families.failed()) return;
  for (unsigned i = global_thread(); i < a.families.groups; i += grid_stride()) {
    const unsigned slot = a.families.owner(i);
    const auto& s = a.families.at(slot);
    const unsigned r = i - s.start, c = s.cycle(r);
    if (c >= a.cycles || (r && s.cycle(r-1) >= c)) { a.families.reject(); return; }
    const unsigned long long bit = 1ull << (c & 63);
    if (atomicOr(a.presence + c/64, bit) & bit) { a.families.reject(); return; }
    const unsigned j=stream_rule(s,r,a.rules);
    if (j==UINT32_MAX) { a.families.reject(); return; }
    const uint32_t* rule = a.rules+8ull*j;
    const unsigned peers=__match_any_sync(__activemask(),j);
    if ((threadIdx.x&31)==unsigned(__ffs(peers)-1)) atomicAdd(a.families.fault+1+j,__popc(peers));
    if (rule[1] != slot || r >= (1ull << rule[3])) { a.families.reject(); return; }
    if (s.crossing()) {
      const unsigned base = s.base(r,0);
      if (base + 1 >= a.entries || (a.trace[c] & ~kStore) != base ||
          bool(a.trace[c] & kStore) != (s.kind == 2) || a.old[c] != s.old(r,0)) { a.families.reject(); return; }
      if (s.kind == 2) {
        const auto delta = ranked::store_delta(rule,s.old(r,0),s.old(r,1),a.rd_pre[c]);
        if (a.inc[c] || !delta.matches(s.delta(r,0),s.delta(r,1))) { a.families.reject(); return; }
      }
      atomicOr(a.masks[s.kind-1] + c/64, bit);
    } else {
      if (a.trace[c] & kStore) { a.families.reject(); return; }
      unsigned used=0;
      for (unsigned p=0; p<3; ++p) {
        const unsigned n = rule[4+p] & 255, base = s.base(r,p);
        used+=n;
        if (n ? (base >= a.entries || n > a.entries-base) : base != 0) { a.families.reject(); return; }
      }
      for (;used<s.old_count();++used)
        if (s.old(r,used)) { a.families.reject(); return; }
    }
  }
}

__device__ unsigned history_mask(const HistoryPrepare& a, unsigned word) {
  return word < (a.cycles+63)/64 ? __popcll(a.presence[word]) : 0;
}

__global__ void history_counts(HistoryPrepare a) {
  const auto j=global_thread();
  if (j<128 && a.families.fault[1+j]!=a.expected[j]) a.families.reject();
  for (unsigned i=global_thread(); i<a.tiles; i+=grid_stride()) {
    unsigned count=0;
    for (unsigned w=0; w<4; ++w) count+=history_mask(a,4*i+w);
    a.bases[i]=count;
  }
}

// Each level stores exclusive local bases in place and one total per CTA.
__device__ void history_level(unsigned* data, unsigned n, unsigned* totals) {
  __shared__ unsigned warps[kWarps];
  const unsigned lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
  for (unsigned tile=blockIdx.x; tile*kBlockThreads<n; tile+=gridDim.x) {
    const unsigned i = tile*kBlockThreads+threadIdx.x;
    const unsigned x = i<n ? data[i] : 0;
    unsigned sum = x;
    for (unsigned d=1; d<32; d*=2) {
      const unsigned y=__shfl_up_sync(0xffffffffu,sum,d);
      if (lane>=d) sum+=y;
    }
    if (lane==31) warps[warp]=sum;
    __syncthreads();
    for (unsigned w=0; w<warp; ++w) sum+=warps[w];
    if (i<n) data[i]=sum-x;
    if (threadIdx.x==kBlockThreads-1) totals[tile]=sum;
    __syncthreads();
  }
  cooperative_groups::this_grid().sync();
}

__global__ void history_scan(HistoryPrepare a) {
  const unsigned n = (a.tiles+255)/256, m=(n+255)/256;
  unsigned* middle=a.summaries;
  unsigned* top=middle+n;
  history_level(a.bases,a.tiles,middle);
  history_level(middle,n,top);
  history_level(top,m,a.bases+a.tiles);
  if (a.bases[a.tiles] != a.families.groups) a.families.reject();
  for (unsigned i=global_thread(); i<n; i+=grid_stride()) middle[i]+=top[i/256];
  cooperative_groups::this_grid().sync();
  for (unsigned i=global_thread(); i<a.tiles; i+=grid_stride()) a.bases[i]+=middle[i/256];
}

__global__ void history_ordinals(HistoryPrepare a) {
  if (a.families.failed()) return;
  for (unsigned i=global_thread(); i<a.families.groups; i+=grid_stride()) {
    const auto& s=a.families.at(a.families.owner(i));
    const unsigned c=s.cycle(i-s.start), word=c/64, tile=c/256;
    unsigned local=__popcll(a.presence[word] & ((1ull<<(c&63))-1));
    for (unsigned w=4*tile; w<word; ++w) local+=history_mask(a,w);
    if (local>=256 || a.bases[tile]+local>=a.bases[tile+1]) { a.families.reject(); return; }
    a.local[i]=uint8_t(local);
  }
}

__device__ void history_xor(HistoryPrepare a, unsigned address, uint64_t change) {
  if (address>=a.entries) { a.families.reject(); return; }
  const unsigned mask=__activemask();
  const unsigned peers=__match_any_sync(mask,address);
  const uint64_t delta=uint64_t(__reduce_xor_sync(peers,unsigned(change))) |
                       (uint64_t(__reduce_xor_sync(peers,unsigned(change>>32)))<<32);
  if ((threadIdx.x&31)==unsigned(__ffs(peers)-1)) xor_ram(a.out,a.entries,address,delta);
}

__global__ void history_update(HistoryPrepare a) {
  if (a.families.failed()) return;
  for (unsigned c=global_thread(); c<a.cycles; c+=grid_stride()) {
    const uint64_t x=a.trace[c];
    if ((x & ~kStore)>=a.entries) { a.families.reject(); return; }
    if ((x & kStore) && a.inc[c]) history_xor(a,unsigned(x),a.inc[c]);
  }
  for (unsigned i=global_thread(); i<a.families.groups; i+=grid_stride()) {
    const auto& s=a.families.at(a.families.owner(i));
    const unsigned r=i-s.start;
    const auto* rule=a.rules+8ull*stream_rule(s,r,a.rules);
    unsigned writer=0;
    for (unsigned p=0;p<3;++p) {
      const unsigned port=rule[4+p];
      if (!(port&256)) continue;
      for (unsigned w=0;w<(port&255);++w) history_xor(a,s.base(r,p)+w,s.delta(r,writer++));
    }
  }
}

// Even when there are no ranks, history_counts checks every recipe.
static bool history_layout(const HistoryPrepare& a, const uint32_t* rules, unsigned count) {
  const auto& families = a.families;
  if (!families.valid(count, a.cycles) || bool(a.local) != bool(families.groups)) return false;
  for (unsigned slot = 0; slot < families.count; ++slot) {
    const auto& s = families.streams[slot];
    if (s.kind <= 2 && !a.masks[s.kind-1]) return false;
    unsigned live = 0;
    for (unsigned j = s.first_rule; j < s.first_rule + s.rule_count; ++j) {
      const auto* rule = rules + 8*j;
      if (!s.accepts(rule,slot) ||
          rule[3] > 31 || a.expected[j] > s.live - live) return false;
      live += a.expected[j];
      if (live > (1u << rule[3])) return false;
    }
    if (live != s.live) return false;
  }
  return true;
}

extern "C" int bjg_ram_history(const HistoryPrepare* args, const uint32_t* rules, unsigned count, void* stream) {
  if (!args || !args->completion || !rules || !count || count > 128 ||
      args->words>args->entries || (args->words && !args->incoming) ||
      !history_layout(*args,rules,count)) return cudaErrorInvalidValue;
  HistoryRules compiled{};
  for (unsigned i=0; i<8*count; ++i) compiled.words[i]=rules[i];
  const auto s=cudaStream_t(stream);
  const auto& a=*args;
  const auto groups=grid_for(a.families.groups);
  history_init<<<grid_for(a.entries),kBlockThreads,0,s>>>(a,compiled,count);
  if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
  history_mark<<<groups,kBlockThreads,0,s>>>(a);
  if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
  history_counts<<<grid_for(a.tiles),kBlockThreads,0,s>>>(a);
  if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
  if (auto err=resident_ram(s,history_scan,grid_for(a.tiles),a)) return err;
  history_ordinals<<<groups,kBlockThreads,0,s>>>(a);
  if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
  history_update<<<grid_for(a.cycles),kBlockThreads,0,s>>>(a);
  return cudaGetLastError();
}
