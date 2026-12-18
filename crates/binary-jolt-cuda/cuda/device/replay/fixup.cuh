constexpr U DEVICE_TRACE_FACTS_MODE=U(1)<<63;
constexpr unsigned DEVICE_TRACE_FACT_WORDS=11,DEVICE_TRACE_FACT_META=12;
DEVICE_TRACE_FN U fact_form(const U* code,U offset,const U* source) {
  U value=0;
  const U count=code[offset];
  for(U k=0;k<count;++k) {
    const U term=code[offset+1+k];
    const unsigned from=unsigned(term>>8)&255,to=unsigned(term>>16)&255,len=unsigned(term>>24)&255;
    const U mask=~U(0)>>(64-len),word=source[term&255]>>from;
    value^=(((term>>32)&1)?(U(0)-(word&1))&mask:word&mask)<<to;
  }
  return value;
}
DEVICE_TRACE_FN void fact_bit(U* bits,unsigned position,U value) {
  if(value)bits[position/64]|=U(1)<<(position%64);
}
DEVICE_TRACE_FN void fact_indicators(U* bits,U value,const DeviceTraceGeometry& g,unsigned begin,unsigned count) {
  for(unsigned k=begin;k<begin+count;++k) {
    const unsigned start=unsigned(g.chunks[2*k]),width=unsigned(g.chunks[2*k+1]);
    const U digit=value&((U(1)<<width)-1);
    if(digit)fact_bit(bits,start+unsigned(digit-1),1);
    value>>=width;
  }
}
DEVICE_TRACE_FN U fact_row(const DeviceTraceLaunch& a,U row,U& zero) {
  const U* facts=reinterpret_cast<const U*>(a.payload)+DEVICE_TRACE_FACT_WORDS*row;
  const U* code=reinterpret_cast<const U*>(a.code);
  const U index=facts[0];
  if(index>=a.capacity)return 1;
  const U* meta=code+DEVICE_TRACE_FACT_META*index;
  const U flags=meta[4];
  if(!(flags&128))return 2;
  const bool memory=flags&1,store=flags&2,plane=flags&4;
  U relative=0,ramidx=0,pos=0;
  if(memory) {
    relative=facts[plane?1:2]+meta[0];
    if(relative>=(U(8)<<a.g.kr))return 4;
    if(!plane && (relative&(meta[11]-1)))return 4;
    ramidx=relative>>3;
    if(ramidx!=facts[5])return 4;
    pos=relative&7;
  }
  const U inc=store?facts[6]^facts[7]:facts[3]^facts[4];
  const U ram=memory?facts[6]:zero;
  U source[20]={facts[1],facts[2],facts[4],meta[0],meta[1],meta[2],meta[3],facts[8],inc,
    ram,relative,pos,0,0,0,1,facts[3],facts[9],facts[10],a.g.lowest};
  if(flags&32)pos=fact_form(code,meta[10],source)&meta[7];
  U different=0,should=0;
  if(flags&16) {
    const U left=fact_form(code,meta[8],source),right=fact_form(code,meta[9],source),diff=left^right;
    different=diff!=0;
    if(different)pos=msb(diff);
    const U less=different&((right>>pos)&1);
    switch(meta[6]) {
      case 1: should=1-different;break;
      case 2: should=different;break;
      case 3: should=less;break;
      case 4: should=1-less;break;
      default: break;
    }
  }
  const U low=(flags&8)?((facts[2]+meta[0])&1):0,shift=a.g.kb+a.g.kr;
  const U replay[6]={facts[1],facts[2],facts[3],ram,facts[8],inc};
  for(unsigned k=0;k<6;++k)reinterpret_cast<U*>(a.replay)[U(k)*a.g.T+row]=replay[k];
  reinterpret_cast<U*>(a.digits)[row]=index|(ramidx<<a.g.kb)|(pos<<shift)|(different<<(shift+6))
    |(should<<(shift+7))|(low<<(shift+8))|(meta[5]<<(shift+9));
  U bits[8]{};bits[0]=inc;
  fact_bit(bits,unsigned(a.g.keys),different);fact_bit(bits,unsigned(a.g.branch),should);fact_bit(bits,unsigned(a.g.jalr),low);
  fact_indicators(bits,index,a.g,0,unsigned(a.g.nb));
  fact_indicators(bits,ramidx,a.g,unsigned(a.g.nb),unsigned(a.g.nr));
  fact_indicators(bits,pos,a.g,unsigned(a.g.nb+a.g.nr),unsigned(a.g.np));
  for(U sheet=0;sheet<(U(1)<<a.log_base);++sheet)
    for(unsigned k=0;k<4;++k)reinterpret_cast<U*>(a.bits)[4*(sheet*a.g.T+row)+k]=bits[4*sheet+k];
  if(store && !ramidx)zero=facts[7];
  return 0;
}
DEVICE_TRACE_FN void fact_relayout(const DeviceTraceLaunch& a,U row) {
  const U digit=reinterpret_cast<const U*>(a.digits)[row];
  const U* previous=reinterpret_cast<const U*>(a.payload)+4*row;
  U bits[8]{};bits[0]=previous[0];bits[1]=previous[1]&((U(1)<<17)-1);
  fact_indicators(bits,digit&((U(1)<<a.g.kb)-1),a.g,0,unsigned(a.g.nb));
  fact_indicators(bits,(digit>>a.g.kb)&((U(1)<<a.g.kr)-1),a.g,unsigned(a.g.nb),unsigned(a.g.nr));
  for(U sheet=0;sheet<(U(1)<<a.log_base);++sheet)
    for(unsigned k=0;k<4;++k)reinterpret_cast<U*>(a.bits)[4*(sheet*a.g.T+row)+k]=bits[4*sheet+k];
}
DEVICE_TRACE_FN void fact_chunk(const DeviceTraceLaunch& a,U chunk) {
  U* status=reinterpret_cast<U*>(a.status);
  const U phase=a.g.mode&~DEVICE_TRACE_FACTS_MODE;
  if(phase==1) {
    if(chunk)return;
    U zero=*reinterpret_cast<const U*>(a.first);
    for(U k=0;k<a.lanes;++k) {
      const U last=status[a.lanes+k];
      status[a.lanes+k]=zero;
      if(status[2*a.lanes+k])zero=last;
    }
    return;
  }
  const U begin=chunk*a.C,end=(begin+a.C<a.rows)?begin+a.C:a.rows;
  U zero=phase==2?status[a.lanes+chunk]:0,error=0,written=0;
  for(U row=begin;row<end;++row) {
    if(phase==3) { fact_relayout(a,row);continue; }
    if(phase==2) { const U code=fact_row(a,row,zero);if(!error)error=code;continue; }
    const U* facts=reinterpret_cast<const U*>(a.payload)+DEVICE_TRACE_FACT_WORDS*row;
    if(facts[0]>=a.capacity) { error=1;continue; }
    const U flags=reinterpret_cast<const U*>(a.code)[DEVICE_TRACE_FACT_META*facts[0]+4];
    if((flags&2) && !facts[5]) { zero=facts[7];written=1; }
  }
  status[chunk]=error;
  if(phase==0) { status[a.lanes+chunk]=zero;status[2*a.lanes+chunk]=written; }
}

// zicclsm fixup. Every chunk replays from zero hidden registers, so the first
// row of a chunk that writes x32, x34 or x36 records old value zero; every
// later hidden read in the chunk follows a write in it. That row's old value
// is the last one any earlier chunk wrote: an ordered last-writer scan over
// the lane summaries, run once after the last window. Each such row then takes
// the value as its old destination (word 2) and folds it into Inc (word 5 and
// Bits word 0, which holds Inc alone).
struct DeviceTraceFixup { U summary, aggregates, replay, bits, lanes, blocks, T; };
static_assert(sizeof(DeviceTraceFixup)==56, "DeviceTrace fixup ABI");
// Lanes per block, and earlier-block aggregates folded per warp step.
constexpr unsigned FIXUP_THREADS=1024, FIXUP_BATCH=32;
// The hidden registers a run of lanes wrote and the last value of each; the
// value of a register outside the mask is the one before the run.
struct DeviceTraceHiddenWrites { U mask, v[3]; };
DEVICE_TRACE_FN DeviceTraceHiddenWrites fixup_combine(const DeviceTraceHiddenWrites& a,const DeviceTraceHiddenWrites& b) {
  DeviceTraceHiddenWrites out{a.mask|b.mask,{}};
  for(unsigned k=0;k<3;++k)out.v[k]=choose(a.v[k],b.v[k],(b.mask>>k)&1);
  return out;
}
DEVICE_TRACE_FN DeviceTraceHiddenWrites fixup_lane(const DeviceTraceFixup& a,U lane) {
  DeviceTraceHiddenWrites h{};
  if(lane<a.lanes) {
    const U* s=reinterpret_cast<const U*>(a.summary)+SUMMARY_WORDS*lane;
    h.mask=s[6]&7;
    for(unsigned k=0;k<3;++k)h.v[k]=s[3+k];
  }
  return h;
}
// Completes the first-write rows of `lane` from the values before it.
DEVICE_TRACE_FN void fixup_patch(const DeviceTraceFixup& a,U lane,const DeviceTraceHiddenWrites& before) {
  if(lane>=a.lanes)return;
  const U* s=reinterpret_cast<const U*>(a.summary)+SUMMARY_WORDS*lane;
  U* replay=reinterpret_cast<U*>(a.replay);
  U* bits=reinterpret_cast<U*>(a.bits);
  for(unsigned k=0;k<3;++k) if((s[6]>>k)&1) {
    U r=s[k],v=before.v[k];
    replay[2*a.T+r]=v;replay[5*a.T+r]^=v;bits[4*r]^=v;
  }
}
#ifdef DEVICE_TRACE_HOST_ONLY
// The kernels' grouping, in order: blocks of FIXUP_THREADS lanes and batches
// of FIXUP_BATCH earlier aggregates. Each group folds sequentially, not by
// CUDA's shuffle tree and shared-memory barriers, so a mock run checks the
// grouping and the shared lane, combine and patch helpers only.
extern "C" void binary_jolt_device_trace_host_fixup(const DeviceTraceFixup* a) {
  DeviceTraceHiddenWrites* aggregates=reinterpret_cast<DeviceTraceHiddenWrites*>(a->aggregates);
  for(U b=0;b<a->blocks;++b) {
    DeviceTraceHiddenWrites total{};
    for(U i=0;i<FIXUP_THREADS;++i)total=fixup_combine(total,fixup_lane(*a,b*FIXUP_THREADS+i));
    aggregates[b]=total;
  }
  for(U b=0;b<a->blocks;++b) {
    DeviceTraceHiddenWrites before{};
    for(U base=0;base<b;base+=FIXUP_BATCH)
      for(U j=0;j<FIXUP_BATCH && base+j<b;++j)before=fixup_combine(before,aggregates[base+j]);
    for(U i=0;i<FIXUP_THREADS;++i) {
      U lane=b*FIXUP_THREADS+i;
      fixup_patch(*a,lane,before);
      before=fixup_combine(before,fixup_lane(*a,lane));
    }
  }
}
#else
__device__ __forceinline__ DeviceTraceHiddenWrites fixup_shuffle(const DeviceTraceHiddenWrites& h,unsigned offset,bool up) {
  DeviceTraceHiddenWrites out;
  out.mask=up?__shfl_up_sync(~0u,h.mask,offset):__shfl_down_sync(~0u,h.mask,offset);
  #pragma unroll
  for(unsigned k=0;k<3;++k)out.v[k]=up?__shfl_up_sync(~0u,h.v[k],offset):__shfl_down_sync(~0u,h.v[k],offset);
  return out;
}
// The warp's ordered fold, at lane 0.
__device__ __forceinline__ DeviceTraceHiddenWrites fixup_warp_total(DeviceTraceHiddenWrites h) {
  #pragma unroll
  for(unsigned offset=1;offset<32;offset<<=1)h=fixup_combine(h,fixup_shuffle(h,offset,false));
  return h;
}
// The warp's inclusive ordered scan.
__device__ __forceinline__ DeviceTraceHiddenWrites fixup_warp_scan(DeviceTraceHiddenWrites h,unsigned lane) {
  #pragma unroll
  for(unsigned offset=1;offset<32;offset<<=1) {
    DeviceTraceHiddenWrites lower=fixup_shuffle(h,offset,true);
    if(lane>=offset)h=fixup_combine(lower,h);
  }
  return h;
}
// The warp's exclusive ordered scan from its inclusive one.
__device__ __forceinline__ DeviceTraceHiddenWrites fixup_exclusive(const DeviceTraceHiddenWrites& inclusive,unsigned lane) {
  DeviceTraceHiddenWrites before=fixup_shuffle(inclusive,1,true);
  if(!lane)before=DeviceTraceHiddenWrites{};
  return before;
}
// A1: one aggregate per block of FIXUP_THREADS lanes.
__global__ __launch_bounds__(FIXUP_THREADS) void device_trace_fixup_reduce(DeviceTraceFixup a) {
  __shared__ DeviceTraceHiddenWrites warps[FIXUP_THREADS/32];
  unsigned lane=threadIdx.x&31,w=threadIdx.x>>5;
  DeviceTraceHiddenWrites h=fixup_warp_total(fixup_lane(a,U(blockIdx.x)*FIXUP_THREADS+threadIdx.x));
  if(!lane)warps[w]=h;
  __syncthreads();
  if(!w) {
    h=fixup_warp_total(warps[lane]);
    if(!lane)reinterpret_cast<DeviceTraceHiddenWrites*>(a.aggregates)[blockIdx.x]=h;
  }
}
// A2 and A3: warp 0 folds the earlier blocks' aggregates FIXUP_BATCH at a
// time, then the block scans its lanes from that prefix and patches them.
__global__ __launch_bounds__(FIXUP_THREADS) void device_trace_fixup_apply(DeviceTraceFixup a) {
  __shared__ DeviceTraceHiddenWrites warps[FIXUP_THREADS/32];
  __shared__ DeviceTraceHiddenWrites prefix;
  unsigned lane=threadIdx.x&31,w=threadIdx.x>>5;
  if(!w) {
    const DeviceTraceHiddenWrites* aggregates=reinterpret_cast<const DeviceTraceHiddenWrites*>(a.aggregates);
    DeviceTraceHiddenWrites before{};
    for(U base=0;base<blockIdx.x;base+=FIXUP_BATCH) {
      DeviceTraceHiddenWrites h{};
      if(base+lane<blockIdx.x)h=aggregates[base+lane];
      before=fixup_combine(before,fixup_warp_total(h));
    }
    if(!lane)prefix=before;
  }
  U id=U(blockIdx.x)*FIXUP_THREADS+threadIdx.x;
  DeviceTraceHiddenWrites inclusive=fixup_warp_scan(fixup_lane(a,id),lane);
  if(lane==31)warps[w]=inclusive;
  __syncthreads();
  if(!w) {
    DeviceTraceHiddenWrites total=fixup_warp_scan(warps[lane],lane);
    warps[lane]=fixup_combine(prefix,fixup_exclusive(total,lane));
  }
  __syncthreads();
  fixup_patch(a,id,fixup_combine(warps[w],fixup_exclusive(inclusive,lane)));
}
extern "C" int binary_jolt_device_trace_fixup(unsigned ordinal,U stream,const DeviceTraceFixup* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  e=binary_jolt_preload(device_trace_fixup_reduce,device_trace_fixup_apply);if(e!=cudaSuccess)return int(e);
  cudaStream_t s=reinterpret_cast<cudaStream_t>(stream);
  device_trace_fixup_reduce<<<unsigned(a->blocks),FIXUP_THREADS,0,s>>>(*a);
  e=cudaGetLastError();if(e!=cudaSuccess)return int(e);
  device_trace_fixup_apply<<<unsigned(a->blocks),FIXUP_THREADS,0,s>>>(*a);
  return int(cudaGetLastError());
}
#endif
