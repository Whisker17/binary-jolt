#pragma once
#include "projection.cuh"

namespace bjc_projection {

// The common driver brackets message and reduce with grid barriers. Each
// callback takes the same 128-thread block and up to 1,024 physical blocks.
constexpr unsigned Threads = 128;
struct Scratch {
  F128 columns[32*50];
  F128 sums[4][7][16];
  F128 equalities[16];
  F128 bound;
};

struct Gather {
  F128* columns;
  const F128* binds;
  unsigned depth, first, lane;

  struct Sink {
    const Gather& gather;
    unsigned column;

    __host__ __device__ void operator=(F128 x) const {
#ifdef __CUDA_ARCH__
      const Gather& g = gather;
      for (unsigned i=0;i<g.depth;++i) {
        const F128 other = bjc::shuffle_xor(x,1u<<i);
        if (!(g.lane & ((2u<<i)-1))) x=line(x,other,g.binds[i]);
      }
      if (!(g.lane & ((1u<<g.depth)-1)))
        g.columns[32*column+g.first+(g.lane>>g.depth)]=x;
#endif
    }
  };
  __host__ __device__ Sink operator[](unsigned col) const { return {*this,col}; }
};

__device__ inline unsigned block_count(const View& v, unsigned round) {
  const unsigned tiles=(v.pairs(round)+15)/16;
  const unsigned blocks=gridDim.x<1024 ? gridDim.x : 1024;
  return tiles<blocks ? tiles : blocks;
}

// A warp reads one 32-record stripe once. The sinks reduce siblings before
// they reach shared memory. Each dense step reads the other bank only.
__device__ inline void load_tile(const View& v, unsigned r, unsigned row,
                                 unsigned rows, Scratch& s) {
  const unsigned t=threadIdx.x, lane=t%32;
  if (r<=v.p.depth) {
    for (unsigned stripe=t/32; stripe*32 < (rows<<r); stripe+=Threads/32) {
      const unsigned offset=stripe*32+lane;
      const auto* bits=offset<(rows<<r) ? v.a.bits : nullptr;
      decode(v.recipe,v.lut,bits,(row<<r)+offset,
             Gather{s.columns,v.binds,r,(stripe*32)>>r,lane});
    }
    __syncthreads();
    if (r>=v.p.depth || r+1==v.p.n) {
      for (unsigned j=t;j<v.p.width*rows;j+=Threads) {
        const unsigned col=j/rows, index=j%rows;
        store(v,r,col,row+index,s.columns[32*col+index]);
      }
    }
  } else {
    for (unsigned j=t;j<v.p.width*rows;j+=Threads) {
      const unsigned col=j/rows,index=j%rows;
      const F128* in=v.bank(r-1,col)+2*(row+index);
      const F128 value=line(in[0],in[1],v.binds[r-1]);
      s.columns[32*col+index]=value;
      store(v,r,col,row+index,value);
    }
  }
}

__device__ inline bool supported(const Args& a, unsigned common) {
  if (blockDim.x==Threads && blockDim.y==1 && blockDim.z==1 &&
      gridDim.y==1 && gridDim.z==1 && common<a.rounds) return true;
  if (!(blockIdx.x|blockIdx.y|blockIdx.z|threadIdx.x|threadIdx.y|threadIdx.z))
    for (unsigned i=0;i<a.count;++i) a.out[a.packets[i].checks]={a.generation,~U(0)};
  return false;
}

// A callback reads only the previous slot. The following grid barrier
// publishes this slot and all producers' stores together.
__device__ inline bool enter(const View& v, unsigned from, bool leader) {
  const bool ready=v.ready(from);
  if (leader) {
    F128& progress=v.a.out[v.p.checks];
    if (ready && progress.lo==v.a.generation && progress.hi==from) {
      ++progress.hi;
      v.publish(from+1);
    } else {
      progress={v.a.generation,~U(0)};
    }
  }
  return ready;
}

__device__ inline void message(const Args& a, unsigned common, Scratch& s) {
  if (!supported(a,common)) return;
  const unsigned t=threadIdx.x,node=t%16;
  for (unsigned i=0;i<a.count;++i) {
    const View v(a,i);
    if (common<v.p.start) continue;
    const unsigned r=common-v.p.start;
    const unsigned blocks=block_count(v,r);
    if (blockIdx.x>=blocks) continue;
    F128 sums[7]{};
    if (!enter(v,2*r,!t && !blockIdx.x)) continue;
    if (!t) s.bound=prefix(v,r);
    __syncthreads();
    for (unsigned pair=16*blockIdx.x;pair<v.pairs(r);pair+=16*blocks) {
      const unsigned count=v.pairs(r)-pair < 16 ? v.pairs(r)-pair : 16;
      if (t<count) s.equalities[t]=suffix(v,r,pair+t,s.bound);
      load_tile(v,r,2*pair,2*count,s);
      __syncthreads();
      for (unsigned j=t/16; j<count && node<v.p.d+3; j+=Threads/16) {
        const F128 eq=f128_mul(s.equalities[j],f128_add(v.link[r],F128{node^1u,0}));
        evaluate(v,Pair{s.columns+2*j,32,node},eq,sums);
      }
      __syncthreads();
    }
    for (unsigned m=0;m<v.members();++m) {
      const F128 both=f128_add(sums[m],bjc::shuffle_xor(sums[m],16));
      if (!(t&16)) s.sums[t/32][m][node]=both;
    }
    __syncthreads();
    if (t<16*v.members()) {
      F128 value{};
      for (unsigned warp=0;warp<Threads/32;++warp)
        value=f128_add(value,s.sums[warp][t/16][node]);
      v.partial(blockIdx.x,t/16)[node]=value;
    }
    __syncthreads();
  }
}

__device__ inline void reduce(const Args& a,unsigned common,Scratch& s) {
  if (!supported(a,common)) return;
  const unsigned t=threadIdx.x,node=t%16;
  for (unsigned i=0;i<a.count;++i) {
    const View v(a,i);
    if (common<v.p.start) continue;
    const unsigned r=common-v.p.start;
    if (!enter(v,2*r+1,!t && !blockIdx.x)) continue;
    for (unsigned m=blockIdx.x; m<v.members(); m+=gridDim.x) {
      F128 sum{};
      for (unsigned j=t/16;j<block_count(v,r);j+=Threads/16)
        sum=f128_add(sum,v.partial(j,m)[node]);
      s.columns[t]=sum;
      __syncthreads();
      if (t<16) {
        for (unsigned j=16;j<Threads;j+=16)
          s.columns[t]=f128_add(s.columns[t],s.columns[t+j]);
      }
      __syncthreads();
      if (t<16)
        a.out[v.p.messages+16*(r*v.members()+m)+t]=coefficient(v,m,t,s.columns);
      __syncthreads();
    }
  }
}
} // namespace bjc_projection
