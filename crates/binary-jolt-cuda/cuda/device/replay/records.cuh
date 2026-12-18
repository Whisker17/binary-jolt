#pragma once
#include "device_trace_records_generated.cuh"

// Launch mode bit 62 selects this producer. The three phases reuse one checked
// launch: census, exclusive tile prefixes with a 14-word packet, then scatter.
// payload/replay are rs1/rs2; g.entry/g.lowest are rd-pre/increment.
// first is 13 u64s per tile. wrap_upper selects the canonical mode table.
// chunks holds opcode-ordered logical offsets, pointer offsets and packed
// (class-major base, count) pairs. During scatter, g.kb and g.kr locate the
// references and advice in bits, and g.keys bounds the class-major index.
// g.nb maps each opcode to the planner's catalog order in packed four-bit digits.
static constexpr U DEVICE_TRACE_RECORDS_MODE=U(1)<<62;
static constexpr U DEVICE_TRACE_RECORD_PREBOUND=U(1)<<2;
static constexpr U DEVICE_TRACE_RECORD_RAW_MIRROR=U(1)<<3;
static constexpr unsigned DEVICE_TRACE_RECORD_TILE=256;
static constexpr unsigned DEVICE_TRACE_RECORD_CLASSES=13;
static constexpr U DEVICE_TRACE_RECORD_RAW_WORDS=5;
static constexpr U DEVICE_TRACE_RECORD_RAW_BYTES=DEVICE_TRACE_RECORD_RAW_WORDS*sizeof(U);

DEVICE_TRACE_FN void device_trace_record_error(const DeviceTraceLaunch& a,U code) {
#ifdef DEVICE_TRACE_HOST_ONLY
  reinterpret_cast<U*>(a.status)[0]|=code;
  if(a.g.branch) *reinterpret_cast<uint32_t*>(a.g.branch)|=uint32_t(a.g.jalr);
#else
  atomicOr(reinterpret_cast<unsigned long long*>(a.status),code);
  if(a.g.branch) atomicOr(reinterpret_cast<uint32_t*>(a.g.branch),uint32_t(a.g.jalr));
#endif
}
DEVICE_TRACE_FN unsigned device_trace_record_class(const DeviceTraceLaunch& a,U row) {
  U index=a.g.wrap_upper==2
      ? U(reinterpret_cast<const uint32_t*>(a.digits)[row])
      : ((reinterpret_cast<const U*>(a.digits)[row]>>a.C)&a.log_base);
  if(index>=a.capacity) { device_trace_record_error(a,1);return 13; }
  unsigned kind;
  if(a.g.wrap_upper==1 || a.g.wrap_upper==2) {
    kind=reinterpret_cast<const uint8_t*>(a.code)[index];
  } else {
    const auto& instruction=reinterpret_cast<const DeviceTraceInstruction*>(a.code)[index];
    kind=instruction.rd?((instruction.flags>>26)&31):0;
  }
  if(kind>13) { device_trace_record_error(a,2);return 13; }
  return kind?kind-1:13;
}
DEVICE_TRACE_FN void device_trace_record_check_prebound(const DeviceTraceLaunch& a,unsigned kind,U total) {
  if((a.g.mode&DEVICE_TRACE_RECORD_PREBOUND) && total!=uint32_t(a.g.chunks[26+kind])) {
    device_trace_record_error(a,32);
  }
}
DEVICE_TRACE_FN void device_trace_record_prefix(const DeviceTraceLaunch& a,unsigned kind) {
  U* tiles=reinterpret_cast<U*>(a.first);
  U total=0;
  for(U tile=0;tile<a.lanes;++tile) {
    U count=tiles[13*tile+kind];
    tiles[13*tile+kind]=total;
    if(count>a.rows-total) { device_trace_record_error(a,4);count=0; }
    total+=count;
  }
  device_trace_record_check_prebound(a,kind,total);
  unsigned catalog=unsigned((a.g.nb>>(4*kind))&15);
  if(catalog>=13)device_trace_record_error(a,8);
  else reinterpret_cast<U*>(a.status)[1+catalog]=total;
}
DEVICE_TRACE_FN void device_trace_record_write(const DeviceTraceLaunch& a,U row,unsigned kind,U ordinal) {
  U span=a.g.chunks[26+kind], count=uint32_t(span), first=span>>32;
  U logical=a.g.chunks[kind], pointers=a.g.chunks[13+kind];
  unsigned stride=device_trace_record_stride(kind);
  if(ordinal>=count || first+ordinal>=a.g.keys || logical>a.logs || pointers>a.logs ||
      count>(a.logs-logical)/stride || count>(a.logs-pointers)/sizeof(uint32_t)) {
    device_trace_record_error(a,16);return;
  }
  U rs1=reinterpret_cast<const U*>(a.payload)[row];
  U rs2=reinterpret_cast<const U*>(a.replay)[row];
  U rd_pre=reinterpret_cast<const U*>(a.g.entry)[row];
  U rd=rd_pre^reinterpret_cast<const U*>(a.g.lowest)[row];
  auto record=binary_jolt_m::encode(kind,rs1,rs2);
  uint8_t* out=reinterpret_cast<uint8_t*>(a.bits);
  device_trace_record_pack(kind,rs1,rs2,rd,record,out+logical+ordinal*stride);
  reinterpret_cast<uint32_t*>(out+pointers)[ordinal]=uint32_t(row);
  reinterpret_cast<uint32_t*>(out+a.g.kb)[row]=uint32_t(first+ordinal+1);
  reinterpret_cast<U*>(out+a.g.kr)[first+ordinal]=record.advice;
  if(a.g.mode&DEVICE_TRACE_RECORD_RAW_MIRROR) {
    if(!a.g.nr || a.g.keys>a.g.np/DEVICE_TRACE_RECORD_RAW_BYTES) {
      device_trace_record_error(a,16);
    } else {
      const U flags=U(record.position)
          |(U(record.zero_divisor)<<8)
          |(U(record.overflow)<<9)
          |(U(record.keys_differ)<<10)
          |(U(uint32_t(row))<<32);
      U* raw=reinterpret_cast<U*>(a.g.nr)+DEVICE_TRACE_RECORD_RAW_WORDS*(first+ordinal);
      raw[0]=rs1;
      raw[1]=rs2;
      raw[2]=rd;
      raw[3]=record.advice;
      raw[4]=flags;
    }
  }
  if(ordinal==0) {
    U end=logical+count*stride;
    for(U byte=end;byte<pointers;++byte)out[byte]=0;
    end=pointers+count*sizeof(uint32_t);
    U padded=(end+15)&~U(15);
    if(padded>a.logs)padded=a.logs;
    for(U byte=end;byte<padded;++byte)out[byte]=0;
  }
}

DEVICE_TRACE_FN void device_trace_record_absent(const DeviceTraceLaunch& a,U row) {
  reinterpret_cast<uint32_t*>(a.bits+a.g.kb)[row]=0;
}

DEVICE_TRACE_FN void device_trace_record_clear_advice_padding(const DeviceTraceLaunch& a) {
  uint8_t* out=reinterpret_cast<uint8_t*>(a.bits);
  for(U byte=a.g.kb+a.g.T*sizeof(uint32_t);byte<a.g.kr;++byte)out[byte]=0;
}

#ifdef DEVICE_TRACE_HOST_ONLY
DEVICE_TRACE_FN void device_trace_records_host(const DeviceTraceLaunch* args) {
  const auto& a=*args;
  if((a.g.mode&3)==0) {
    std::memset(reinterpret_cast<void*>(a.status),0,14*sizeof(U));
    for(U tile=0;tile<a.lanes;++tile) {
      U* counts=reinterpret_cast<U*>(a.first)+13*tile;
      for(unsigned kind=0;kind<13;++kind)counts[kind]=0;
      U end=(tile+1)*DEVICE_TRACE_RECORD_TILE;
      if(end>a.rows)end=a.rows;
      for(U row=tile*DEVICE_TRACE_RECORD_TILE;row<end;++row) {
        unsigned kind=device_trace_record_class(a,row);
        if(kind<13)++counts[kind];
      }
    }
  } else if((a.g.mode&3)==1) {
    for(unsigned kind=0;kind<13;++kind)device_trace_record_prefix(a,kind);
  } else if((a.g.mode&3)==2) {
    device_trace_record_clear_advice_padding(a);
    for(U tile=0;tile<(a.g.T+DEVICE_TRACE_RECORD_TILE-1)/DEVICE_TRACE_RECORD_TILE;++tile) {
      U ranks[13]{};
      U end=(tile+1)*DEVICE_TRACE_RECORD_TILE;
      if(end>a.g.T)end=a.g.T;
      for(U row=tile*DEVICE_TRACE_RECORD_TILE;row<end;++row) {
        unsigned kind=row<a.rows?device_trace_record_class(a,row):13;
        if(kind<13)device_trace_record_write(a,row,kind,
            reinterpret_cast<const U*>(a.first)[13*tile+kind]+ranks[kind]++);
        else device_trace_record_absent(a,row);
      }
    }
  }
}
#else
__global__ void device_trace_records_census(DeviceTraceLaunch a) {
  __shared__ unsigned counts[13];
  unsigned thread=threadIdx.x;
  if(thread<13)counts[thread]=0;
  __syncthreads();
  U row=U(blockIdx.x)*DEVICE_TRACE_RECORD_TILE+thread;
  if(row<a.rows) {
    unsigned kind=device_trace_record_class(a,row);
    if(kind<13)atomicAdd(counts+kind,1);
  }
  __syncthreads();
  if(thread<13)reinterpret_cast<U*>(a.first)[13*U(blockIdx.x)+thread]=counts[thread];
}
// One block per class. Each thread sums a contiguous run of tiles, the block
// scans the run sums, and each thread then writes its run's exclusive offsets.
// Counts are nonnegative, so some running total exceeds `rows` exactly when the
// class total does, which is the serial prefix's error condition.
static constexpr unsigned DEVICE_TRACE_RECORD_SCAN_THREADS=1024;
__global__ void __launch_bounds__(DEVICE_TRACE_RECORD_SCAN_THREADS)
device_trace_records_prefix(DeviceTraceLaunch a) {
  __shared__ U warp_totals[DEVICE_TRACE_RECORD_SCAN_THREADS/32];
  const unsigned kind=blockIdx.x,thread=threadIdx.x,lane=thread&31,warp=thread>>5;
  U* tiles=reinterpret_cast<U*>(a.first);
  const U run=(a.lanes+blockDim.x-1)/blockDim.x;
  const U begin=U(thread)*run<a.lanes?U(thread)*run:a.lanes;
  const U end=a.lanes-begin<run?a.lanes:begin+run;
  U sum=0;
  for(U tile=begin;tile<end;++tile)sum+=tiles[13*tile+kind];
  U inclusive=sum;
  for(unsigned offset=1;offset<32;offset<<=1) {
    U value=__shfl_up_sync(0xffffffff,inclusive,offset);
    if(lane>=offset)inclusive+=value;
  }
  if(lane==31)warp_totals[warp]=inclusive;
  __syncthreads();
  if(warp==0) {
    U total=warp_totals[lane],scanned=total;
    for(unsigned offset=1;offset<32;offset<<=1) {
      U value=__shfl_up_sync(0xffffffff,scanned,offset);
      if(lane>=offset)scanned+=value;
    }
    warp_totals[lane]=scanned-total;
  }
  __syncthreads();
  U total=warp_totals[warp]+inclusive-sum;
  for(U tile=begin;tile<end;++tile) {
    U count=tiles[13*tile+kind];
    tiles[13*tile+kind]=total;
    total+=count;
  }
  if(thread!=blockDim.x-1)return;
  if(total>a.rows)device_trace_record_error(a,4);
  device_trace_record_check_prebound(a,kind,total);
  unsigned catalog=unsigned((a.g.nb>>(4*kind))&15);
  if(catalog>=13)device_trace_record_error(a,8);
  else reinterpret_cast<U*>(a.status)[1+catalog]=total;
}
__global__ void device_trace_records_scatter(DeviceTraceLaunch a) {
  __shared__ unsigned counts[8*13];
  unsigned thread=threadIdx.x,lane=thread&31,warp=thread>>5;
  U row=U(blockIdx.x)*DEVICE_TRACE_RECORD_TILE+thread;
  unsigned kind=row<a.rows?device_trace_record_class(a,row):13;
  unsigned same=0;
  for(unsigned candidate=0;candidate<13;++candidate) {
    unsigned votes=__ballot_sync(0xffffffff,kind==candidate);
    if(lane==0)counts[13*warp+candidate]=__popc(votes);
    if(kind==candidate)same=votes;
  }
  __syncthreads();
  if(kind<13) {
    U rank=__popc(same&((unsigned(1)<<lane)-1));
    for(unsigned preceding=0;preceding<warp;++preceding)rank+=counts[13*preceding+kind];
    U ordinal=reinterpret_cast<const U*>(a.first)[13*U(blockIdx.x)+kind]+rank;
    device_trace_record_write(a,row,kind,ordinal);
  } else if(row<a.g.T)device_trace_record_absent(a,row);
  if(row==0)device_trace_record_clear_advice_padding(a);
}
static int launch_device_trace_records(U stream,const DeviceTraceLaunch* a) {
  auto cuda_stream=reinterpret_cast<cudaStream_t>(stream);
  if((a->g.mode&3)==0) {
    auto error=cudaMemsetAsync(reinterpret_cast<void*>(a->status),0,14*sizeof(U),cuda_stream);
    if(error!=cudaSuccess)return int(error);
    device_trace_records_census<<<unsigned(a->lanes),256,0,cuda_stream>>>(*a);
  } else if((a->g.mode&3)==1) {
    device_trace_records_prefix<<<DEVICE_TRACE_RECORD_CLASSES,DEVICE_TRACE_RECORD_SCAN_THREADS,0,cuda_stream>>>(*a);
  } else if((a->g.mode&3)==2) {
    device_trace_records_scatter<<<unsigned((a->g.T+DEVICE_TRACE_RECORD_TILE-1)/DEVICE_TRACE_RECORD_TILE),256,0,cuda_stream>>>(*a);
  } else return int(cudaErrorInvalidValue);
  return int(cudaGetLastError());
}
#endif
