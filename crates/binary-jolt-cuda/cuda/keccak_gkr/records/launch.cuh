#pragma once
namespace bjk::k2::records {
#ifdef __CUDACC__
// Thread zero clears the K-local latch in the projection grid. Invalid
// descriptors mark their own slot, so no other CTA races that reset.
__global__ void headers(const __grid_constant__ Records j, unsigned* status) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (!row) k2::begin(j,status);
  if (k2::replay_status(j)) return;
  const auto rows = population(j);
  if (row < rows.live[0] + rows.live[1]) project(j,rows.live[0],row);
}

__global__ void checkpoints(const __grid_constant__ Records j, unsigned* status) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (k2::replay_status(j)) return;
  const auto rows = population(j);
  if (row < rows.live[0] + rows.live[1]) checkpoint(j,rows.live[0],row,status);
}

__global__ void draw_low(Resident r, const __grid_constant__ Records j, F128* eq) {
  low(r,j,population(j),eq);
}
__global__ void __launch_bounds__(BLOCK) seed_groups(Resident r, const __grid_constant__ Records j, const F128* eq) {
  if (*r.status) return;
  __shared__ uint32_t tile[1024];
  __shared__ F128 scratch[16];
  seed(r,j,population(j),eq,blockIdx.x,tid(),tile,scratch);
}
__global__ void publish(Resident r, const __grid_constant__ Records j) {
  if (block_failed(r.status)) return;
  top(r,j);
  if (!block_failed(r.status)) initialize_native(r);
}

extern "C" int bjk_cuda_records(const Binding* b, const Records* j, uint64_t stream, unsigned op) {
  const auto s = stream_of(stream);
  const auto r = bind_job(*b);
  auto* windows = at<F128>(b->control + (5 << 20));
  if (op == 0) {
    const unsigned blocks = (j->live[0]+j->live[1]+255)/256;
    headers<<<blocks ? blocks : 1,256,0,s>>>(*j,r.status);
    if (auto e = cudaGetLastError()) return int(e);
    if (blocks) checkpoints<<<blocks,256,0,s>>>(*j,r.status);
    return int(cudaGetLastError());
  }
  draw_low<<<1,256,0,s>>>(r,*j,windows);
  if (auto e = cudaGetLastError()) return int(e);
  seed_groups<<<r.extent.groups.stored,BLOCK,0,s>>>(r,*j,windows);
  if (auto e = cudaGetLastError()) return int(e);
  publish<<<1,256,0,s>>>(r,*j);
  if (auto e = cudaGetLastError()) return int(e);
  Graph untimed;
  return int(phase(*b,Head,0,s,untimed,true));
}
#else
extern "C" void bjk_host_records(const Binding* b, const Records* j, unsigned op) {
  const auto r = bind_job(*b);
  if (op == 0) k2::begin(*j,r.status);
  if (*r.status) return;
  const auto rows = population(*j);
  if (op == 0) {
    for (unsigned i=0; i<rows.live[0]+rows.live[1]; ++i) {
      project(*j,rows.live[0],i);
      checkpoint(*j,rows.live[0],i,r.status);
    }
    return;
  }
  auto* eq = at<F128>(b->control + (5 << 20));
  low(r,*j,rows,eq);
  if (*r.status) return;
  for (unsigned g=0; g<r.extent.groups.stored; ++g)
    for (unsigned t=0; t<BLOCK; ++t) seed(r,*j,rows,eq,g,t,nullptr,nullptr);
  top(r,*j);
}
#endif
} // namespace bjk::k2::records
