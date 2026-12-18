#pragma once
#include "driver.cuh"
#include <cooperative_groups.h>

namespace bjc_projection {
__global__ void prepare(Args a) {
  View v(a,blockIdx.y);
  const unsigned t=threadIdx.x;
  if (blockIdx.x) {
    split_table(v,256*(blockIdx.x-1)+t);
    return;
  }
  if (t<=v.sent()+v.p.width) v.stamps()[t]={};
  setup(v.recipe,v.draws,v.lut,t,256);
  __syncthreads();
  if (!t) {
    initial(v);
    v.publish(0);
    a.out[v.p.checks]={a.generation,0};
  }
}

__global__ void bind_last(Args a) {
  View v(a,blockIdx.x);
  if (!v.p.n || !enter(v,2*v.p.n,!threadIdx.x)) return;
  if (threadIdx.x<v.p.width) last_bind(v,threadIdx.x);
}

__global__ void send(Args a) {
  View v(a,blockIdx.x);
  if (enter(v,v.sent()-1,!threadIdx.x)) terminal(v,threadIdx.x);
  else if (threadIdx.x<v.p.width) a.out[v.p.sender+threadIdx.x]={};
}

__device__ inline void write_tensor(Args const& a) {
  View v(a,blockIdx.y);
  const unsigned output=blockIdx.x;
  if (output>=v.p.width || !v.ready(v.sent())) return;
  tensor(v,output,threadIdx.x,blockDim.x);
  __syncthreads();
  if (!threadIdx.x) v.publish(v.sent()+1+output);
}

__global__ void write_tensors(Args a) {
  write_tensor(a);
}

__global__ void validate(Args a) {
  View v(a,blockIdx.x);
  const unsigned t=threadIdx.x;
  const bool sent=v.ready(v.sent());
  const bool written=t>=v.p.width || v.ready(v.sent()+1+t);
  const bool bad=__syncthreads_or(!sent || !written || !valid(v,t));
  if (!sent) {
    // No uninitialized suffix may escape through the diagnostic result.
    for (unsigned i=v.p.messages+t;i<v.p.checks;i+=blockDim.x) a.out[i]={};
  } else if (!written) {
    F128* out=a.out+tensor_offset(v,t);
    const unsigned width=width_of(v,t);
    for (unsigned i=0;i<=width;++i) out[i]={};
  }
  if (!t) {
    F128& stamp=a.out[v.p.checks];
    const bool ok=!bad && stamp.lo==a.generation && stamp.hi==v.sent();
    stamp={a.generation,(U(ok ? 1 : 2)<<32) | v.p.gf};
  }
}

__global__ void fixture_without_a(Args a) {
  if (blockIdx.x!=3) write_tensor(a);
}

extern "C" int binary_jolt_launch_projection_missing_tensor(const Args* a,void* stream) {
  fixture_without_a<<<dim3(50,a->count),256,0,static_cast<cudaStream_t>(stream)>>>(*a);
  return int(cudaGetLastError());
}

// Only the native oracle supplies a frozen challenge tape. In the proof the
// Bytecode interpreter calls message and reduce in its own cooperative loop.
__global__ void fixture(Args a, bool omit_last) {
  __shared__ Scratch s;
  auto grid=cooperative_groups::this_grid();
  for (unsigned r=0;r<a.rounds;++r) {
    if (!omit_last || r+1<a.rounds) message(a,r,s);
    grid.sync();
    reduce(a,r,s);
    grid.sync();
  }
}

extern "C" int binary_jolt_launch_projection_fixture(const Args* args,void* stream,unsigned sms,bool omit_last) {
  Args a=*args;
  void* params[]={&a,&omit_last};
  return int(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(fixture),
      sms<1024 ? sms : 1024,Threads,params,0,static_cast<cudaStream_t>(stream)));
}

extern "C" int binary_jolt_launch_projection_job(const Args* a,void* stream,unsigned phase) {
  const auto s=static_cast<cudaStream_t>(stream);
  switch (phase) {
    case 0: prepare<<<dim3(13,a->count),256,0,s>>>(*a); break;
    case 1: bind_last<<<a->count,64,0,s>>>(*a); break;
    case 2: send<<<a->count,64,0,s>>>(*a); break;
    case 3: write_tensors<<<dim3(50,a->count),256,0,s>>>(*a); break;
    case 4: validate<<<a->count,64,0,s>>>(*a); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
} // namespace bjc_projection
