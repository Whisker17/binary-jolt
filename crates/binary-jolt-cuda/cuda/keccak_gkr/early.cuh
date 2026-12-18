#pragma once
#include "early/checks.cuh"

namespace bjk::early {

// Z installs the hooks from the same device image. A CTA calls open for each
// protected vector and address append, mix once after all inputs, bind for
// every hosted round (including peer-only rounds), and close on validated
// endpoints in partition order. Every hook uses the proof's failure latch.
struct Driver {
  void* context;
  void (*open)(void*,const Plan&,F128,F128*,uint32_t*);
  void (*mix)(void*,const Batch&);
  void (*bind)(void*,const Batch&,unsigned,F128*);
  void (*close)(void*,const Batch&);
};

constexpr unsigned malformed = 0x4b020001, mismatch = 0x4b020002, missing = 0x4b020003;

BJK_LOCAL void complete_samples(const Part& p) {
  auto& s = scratch(p);
  for (unsigned m=tid(); m<members; m+=width())
    s.samples[m][1] = f128_add(s.samples[m][0],s.claims[m]);
}

BJK_LOCAL void publish(const Batch& b, unsigned t, F128 x) {
  for (unsigned i=0; i<b.count; ++i) {
    const Part& p = b.parts[i];
    if (t >= p.plan.offset && t-p.plan.offset < p.plan.records) {
      const unsigned k = t-p.plan.offset;
      if (!tid()) p.result->point[k] = x;
      sync();
      interpolate(b,p,k);
      if (!tid()) k2::early_round(b.receipt,p.plan.corner);
    }
  }
}

BJK_LOCAL void begin(const Batch& b) {
  if (*b.status) return;
  k2::begin_early(b.receipt,b.invocation,b.status);
  if (*b.status) return;
  if (b.receipt && b.count == 1 && k2::live(b.receipt,1-b.parts[0].plan.corner)) {
    *b.status = malformed; return;
  }
  for (unsigned i=0; i<b.count; ++i)
    if (!valid_input(b,b.parts[i])) { *b.status = malformed; return; }
}

BJK_LOCAL void open_members(const Batch& b) {
  auto* driver = at<Driver>(b.driver);
  if (!driver || !driver->open || !driver->mix || !driver->bind || !driver->close) {
    if (!tid()) *b.status = missing;
    return;
  }
  for (unsigned i=0; i<b.count; ++i) {
    const Part& p = b.parts[i];
    auto& r = *p.result;
    driver->open(driver->context,p.plan,r.address,r.draws,b.status);
    sync();
    if (block_failed(b.status)) return;
    tables(p);
  }
  driver->mix(driver->context,b);
}

BJK_LOCAL void bind_members(const Batch& b, unsigned t, F128* x) {
  auto* driver = at<Driver>(b.driver);
  driver->bind(driver->context,b,t,x);
  sync();
  if (!block_failed(b.status)) publish(b,t,*x);
}

BJK_LOCAL void close_members(const Batch& b) {
  if (!tid())
    for (unsigned i=0; i<b.count; ++i)
      if (!finish(b.parts[i])) *b.status = mismatch;
  sync();
  if (block_failed(b.status)) return;
  auto* driver = at<Driver>(b.driver);
  driver->close(driver->context,b);
  sync();
  if (block_failed(b.status)) return;
  if (!tid()) {
    for (unsigned i=0; i<b.count; ++i) k2::member(b.receipt,b.parts[i].plan.corner);
    k2::end_early(b.receipt,b.invocation,b.status);
  }
}

BJK_LOCAL void write_member(const Batch& b, unsigned m, const F128* weight, F128* out) {
  const Part& p = b.parts[0];
  if (weight) {
    const unsigned d = p.plan.degrees[m];
    F128 c[degree+1];
    coefficients(b,p,m,c);
    for (unsigned j=0; j<=d; ++j)
      out[j] = f128_mul(*weight,c[j == 0 ? 0 : (j == d ? 1 : j+1)]);
  } else {
    if (!finish(p)) *b.status = mismatch;
    for (unsigned j=0; j<p.plan.columns; ++j) out[j] = p.result->wire[j];
  }
}

BJK_LOCAL void reply(const Batch& b, unsigned m, unsigned k,
                     const F128* previous, const F128* weight, F128* out) {
  if (k && !weight) publish(b,b.parts[0].plan.offset+k-1,*previous);
  sync();
  if (!tid()) write_member(b,m,weight,out);
  if (!weight) {
    sync();
    tables(b.parts[0]);
  }
}

struct Z2HeaderPart {
  const uint32_t* src;
  uint32_t live;
  uint32_t dst_offset;
  uint32_t call0;
  uint32_t call1;
};

struct Z2HeaderBatch {
  Z2HeaderPart parts[2];
  k2::Header* dst;
  uint32_t* status;
  uint32_t count;
  uint32_t trace_bits;
};

BJK_LOCAL void check_z2(const uint64_t* done, const uint32_t* failure, uint64_t generation,
                        uint64_t magic, uint64_t invocation, uint32_t* status) {
  if (*failure || done[0] != generation || done[1] || done[2] != magic ||
      !invocation || done[3] != invocation) *status = malformed;
}

BJK_LOCAL void project_z2_row(const Z2HeaderBatch& b, unsigned part_idx, unsigned i) {
  const auto& p = b.parts[part_idx];
  const uint32_t* row = p.src + uint64_t(i) * 4u;
  const uint32_t w0 = row[0];
  const uint32_t cycle = w0 & ((1u << 26) - 1u);
  const uint32_t call = w0 >> 26;
  const uint32_t f = call != p.call0 ? 1u : 0u;
  const uint32_t expected_call = f ? p.call1 : p.call0;
  const bool cycle_ok = (b.trace_bits <= 26u) && (cycle < (1u << b.trace_bits));
  const bool mono_ok = (i == 0u) || ((p.src[uint64_t(i - 1u) * 4u] & ((1u << 26) - 1u)) < cycle);
  if (!cycle_ok || !mono_ok || call != expected_call) {
#ifdef __CUDACC__
    atomicCAS(b.status, 0u, malformed);
#else
    if (!*b.status) *b.status = malformed;
#endif
    return;
  }
  b.dst[p.dst_offset + i] = k2::Header{cycle | (1u << (30u + f)), {row[1], row[2], row[3]}};
}

#ifdef __CUDACC__
namespace cg = cooperative_groups;

__global__ void check_z2_receipt(const uint64_t* done, const uint32_t* failure,
                                 uint64_t generation, uint64_t magic, uint64_t invocation,
                                 uint32_t* status) {
  check_z2(done,failure,generation,magic,invocation,status);
}

__global__ void project_z2_headers(const __grid_constant__ Z2HeaderBatch b) {
  if (__syncthreads_or(!tid() && atomicAdd(b.status,0u))) return;
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned stride = gridDim.x * blockDim.x;
  for (unsigned p = 0; p < b.count; ++p) {
    for (unsigned i = id; i < b.parts[p].live; i += stride) {
      project_z2_row(b, p, i);
    }
  }
}

template<bool KeepDraws>
BJK_LOCAL void shares_body(const Batch& b) {
  const unsigned id = blockIdx.x * width()+tid(), stride = gridDim.x * width();
  const auto grid = cg::this_grid();
  if (!id) begin(b);
  grid.sync();
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    setup(p,id,stride,KeepDraws);
    grid.sync();
    F128 sum = zero();
    bool ok = true;
    for (unsigned j=id; j<p.input->live; j+=stride) ok &= address(p,j,sum);
    if (!ok) atomicCAS(b.status,0u,malformed);
    sum = local::warp_sum(sum);
    if (!(tid() & 31)) xor_atomic(&p.result->address,sum);
  }
}

__global__ void shares(const __grid_constant__ Batch b) { shares_body<false>(b); }

__global__ void shares_preloaded(const __grid_constant__ Batch b) { shares_body<true>(b); }

__global__ void prepare(const __grid_constant__ Batch b) {
  if (!block_failed(b.status)) open_members(b);
}

__global__ void prepare_tables(const __grid_constant__ Batch b) {
  if (block_failed(b.status)) return;
  for (unsigned i=0; i<b.count; ++i) {
    tables(b.parts[i]);
    sync();
  }
}

// Z can call this operation inside its own cooperative grid. Each active
// partition contributes one set of five evaluations to the common bind.
BJK_LOCAL void round_samples(const Batch& b, unsigned t) {
  const unsigned id = blockIdx.x * width()+tid(), stride = gridDim.x * width();
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    const unsigned k = t - p.plan.offset;
    if (k >= p.plan.records) continue;
    const unsigned pairs = rows(p.input->live,k+1);
    if (blockIdx.x * width() >= pairs) continue;
    Samples sum{};
    for (unsigned j=id; j<pairs; j+=stride) pair(p,k,j,sum);
    local::sum_many(sum.value);
    if (!tid()) {
      auto* dest = scratch(p).partial[blockIdx.x%stripes];
      for (unsigned m=0; m<members; ++m)
        for (unsigned j=0; j<=p.plan.degrees[m]; ++j)
          if (j != 1) xor_atomic(dest+m*(degree+1)+j,sum.value[j*members+m]);
    }
  }
  cg::this_grid().sync();
  if (!blockIdx.x) {
    for (unsigned i=0; i<b.count; ++i) {
      const auto& p = b.parts[i];
      const unsigned k = t - p.plan.offset;
      if (k >= p.plan.records) continue;
      const unsigned active = (rows(p.input->live,k+1)+width()-1)/width();
      auto& work = scratch(p);
      for (unsigned j=tid(); j<slots; j+=width()) {
        F128 v = zero();
        for (unsigned l=0; l<stripes && l<active; ++l) {
          v = f128_add(v,work.partial[l][j]);
          work.partial[l][j] = zero();
        }
        work.samples[j/9][j%9] = v;
      }
      sync();
      complete_samples(p);
    }
    sync();
  }
}

__global__ void rounds(const __grid_constant__ Batch b) {
  __shared__ F128 x;
  const auto grid = cg::this_grid();
  for (unsigned t=0; t<b.rounds; ++t) {
    const bool failed = *b.status != 0;
    grid.sync();
    if (failed) return;
    round_samples(b,t);
    if (!blockIdx.x) bind_members(b,t,&x);
    grid.sync();
  }
}

__global__ void endpoints(const __grid_constant__ Batch b) {
  if (!block_failed(b.status)) close_members(b);
}

#ifdef BJK_TEST_UTILS
__global__ void finish_joint(const __grid_constant__ Batch b) {
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i)
    if (!finish(b.parts[i])) *b.status = mismatch;
}

extern "C" int bjk_early_finish_cuda(uint64_t stream, const Batch* batch) {
  finish_joint<<<1,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(*batch);
  return int(cudaGetLastError());
}
#endif

template<class K>
inline cudaError_t blocks(K kernel, int& n) {
  int device, sms, per;
  auto e = cudaGetDevice(&device);
  if (!e) e = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
  if (!e) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,kernel,128,0);
  if (e) return e;
  n = sms * per;
  return n ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

// The scheduler visits the five members in order. The first one folds all
// columns. GroupFlags finishes the partition and resets it for joint replay.
__global__ void project_round(const __grid_constant__ Batch b, unsigned k, const F128* previous) {
  const unsigned t = b.parts[0].plan.offset + k;
  if (k && !blockIdx.x) publish(b,t-1,*previous);
  cg::this_grid().sync();
  round_samples(b,t);
}

__global__ void project_reply(const __grid_constant__ Batch b, unsigned m, unsigned k,
                              const F128* previous, const F128* weight, F128* out) {
  reply(b,m,k,previous,weight,out);
}

extern "C" int bjk_early_member_cuda(uint64_t stream, const Batch* batch, unsigned m, unsigned k,
                                     const F128* previous, const F128* weight, F128* out) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  auto b = *batch;
  if (!m && weight) {
    int n;
    auto e = blocks(project_round,n);
    if (e) return int(e);
    void* args[] = {&b,&k,&previous};
    e = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(project_round),n,128,args,0,s);
    if (e) return int(e);
  }
  project_reply<<<1,weight ? 1 : 128,0,s>>>(b,m,k,previous,weight,out);
  return int(cudaGetLastError());
}

extern "C" int bjk_early_addresses_cuda(uint64_t stream, const Batch* batch) {
  int n;
  auto e = blocks(shares,n);
  if (e) return int(e);
  auto b = *batch;
  void* args[] = {&b};
  return int(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(shares),n,128,args,0,
                                         reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int bjk_early_check_z2_cuda(uint64_t stream, const uint64_t* done, const uint32_t* failure,
                                       uint64_t generation, uint64_t magic, uint64_t invocation,
                                       uint32_t* status) {
  check_z2_receipt<<<1,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      done,failure,generation,magic,invocation,status);
  return int(cudaGetLastError());
}

extern "C" int bjk_early_project_z2_headers_cuda(uint64_t stream, const Z2HeaderBatch* batch) {
  auto b = *batch;
  unsigned max_live = 0;
  for (unsigned p = 0; p < b.count && p < 2u; ++p) {
    if (b.parts[p].live > max_live) max_live = b.parts[p].live;
  }
  if (max_live == 0) return 0;
  const unsigned grid = (max_live + 127u) / 128u;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  project_z2_headers<<<grid, 128, 0, s>>>(b);
  return int(cudaGetLastError());
}

extern "C" int bjk_early_prepare_cuda(uint64_t stream, const Batch* batch) {
  int address_grid;
  auto e = blocks(shares_preloaded,address_grid);
  if (!e) e = cudaGetLastError();
  if (e) return int(e);
  auto b = *batch;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  void* args[] = {&b};
  e = cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(shares_preloaded),address_grid,128,args,0,s);
  if (e) return int(e);
  prepare_tables<<<1,128,0,s>>>(b);
  return int(cudaGetLastError());
}

extern "C" int bjk_early_cuda(uint64_t stream, const Batch* batch) {
  int address_grid, round_grid;
  auto e = blocks(shares,address_grid);
  if (!e) e = blocks(rounds,round_grid);
  if (!e) e = cudaGetLastError();
  if (e) return int(e);
  auto b = *batch;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  void* args[] = {&b};
  e = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(shares),address_grid,128,args,0,s);
  if (e) return int(e);
  prepare<<<1,128,0,s>>>(b);
  if ((e = cudaGetLastError())) return int(e);
  e = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(rounds),round_grid,128,args,0,s);
  if (e) return int(e);
  endpoints<<<1,128,0,s>>>(b);
  return int(cudaGetLastError());
}

#else
extern "C" int bjk_early_check_z2_host(uint64_t, const uint64_t* done, const uint32_t* failure,
                                       uint64_t generation, uint64_t magic, uint64_t invocation,
                                       uint32_t* status) {
  check_z2(done,failure,generation,magic,invocation,status);
  return 0;
}

extern "C" void bjk_early_project_z2_headers_host(const Z2HeaderBatch* batch) {
  const Z2HeaderBatch& b = *batch;
  if (*b.status) return;
  for (unsigned p = 0; p < b.count && p < 2u; ++p) {
    for (unsigned i = 0; i < b.parts[p].live; ++i) {
      project_z2_row(b, p, i);
    }
  }
}

inline void prepare_shares(const Batch* batch, bool preloaded) {
  const Batch& b = *batch;
  begin(b);
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    setup(p,0,1,preloaded);
    for (unsigned j=0; j<p.input->live; ++j)
      if (!address(p,j,p.result->address)) { *b.status = malformed; return; }
    if (preloaded) tables(p);
  }
}

extern "C" void bjk_early_prepare_host(const Batch* batch) { prepare_shares(batch,true); }
extern "C" void bjk_early_addresses_host(const Batch* batch) { prepare_shares(batch,false); }

extern "C" void bjk_early_round_samples_host(const Batch* batch, unsigned t) {
  const Batch& b = *batch;
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    const unsigned k = t - p.plan.offset;
    if (k >= p.plan.records) continue;
    Samples sum{};
    for (unsigned j=0; j<rows(p.input->live,k+1); ++j) pair(p,k,j,sum);
    for (unsigned m=0; m<members; ++m)
      for (unsigned j=0; j<=p.plan.degrees[m]; ++j)
        scratch(p).samples[m][j] = sum.value[j*members+m];
    complete_samples(p);
  }
}

extern "C" int bjk_early_member_host(uint64_t, const Batch* batch, unsigned m, unsigned k,
                                     const F128* previous, const F128* weight, F128* out) {
  const Batch& b = *batch;
  const unsigned t = b.parts[0].plan.offset+k;
  if (!m && weight) {
    if (k) publish(b,t-1,*previous);
    bjk_early_round_samples_host(batch,t);
  }
  reply(b,m,k,previous,weight,out);
  return 0;
}

extern "C" void bjk_early_publish_host(const Batch* batch, unsigned t, uint64_t lo, uint64_t hi) {
  const Batch& b = *batch;
  if (!*b.status) publish(b, t, F128{lo, hi});
}

extern "C" void bjk_early_finish_host(const Batch* batch) {
  const Batch& b = *batch;
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i)
    if (!finish(b.parts[i])) *b.status = mismatch;
}

extern "C" void bjk_early_host(const Batch* batch) {
  const Batch& b = *batch;
  begin(b);
  if (*b.status) return;
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    setup(p,0,1);
    for (unsigned j=0; j<p.input->live; ++j)
      if (!address(p,j,p.result->address)) { *b.status = malformed; return; }
  }
  open_members(b);
  for (unsigned t=0; t<b.rounds && !*b.status; ++t) {
    for (unsigned i=0; i<b.count; ++i) {
      const auto& p = b.parts[i];
      const unsigned k = t - p.plan.offset;
      if (k >= p.plan.records) continue;
      Samples sum{};
      for (unsigned j=0; j<rows(p.input->live,k+1); ++j) pair(p,k,j,sum);
      for (unsigned m=0; m<members; ++m)
        for (unsigned j=0; j<=p.plan.degrees[m]; ++j)
          scratch(p).samples[m][j] = sum.value[j*members+m];
      complete_samples(p);
    }
    F128 x{};
    bind_members(b,t,&x);
  }
  if (!*b.status) close_members(b);
}
#endif
} // namespace bjk::early

#if !defined(__CUDACC__) || defined(BJK_TEST_UTILS)
#include "early/fixture.cuh"
#endif
