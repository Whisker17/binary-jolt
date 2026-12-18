#pragma once

// After the column gap each live bank has one logical column. A shared
// challenge arrives only after the peer sees the first reply. Keep the
// second reply as four polynomials in that challenge until the bind.
template<unsigned A>
__device__ __forceinline__ void forest_next_reply(const F128* tile, unsigned groups,
                                                  const F128* point, unsigned remaining,
                                                  F128* coefficients) {
  if (groups == 2) {
    if (threadIdx.x < A) {
      auto* p = coefficients+5*threadIdx.x;
      p[0] = tile[threadIdx.x];
      p[1] = f128_add(p[0],tile[A+threadIdx.x]);
      p[2] = p[3] = p[4] = {};
    }
    return;
  }

  // Pair along the next axis first. Each child at that evaluation node
  // is affine in the pending draw, so the product has degree at most A.
  const unsigned width = blockDim.x/A;
  const unsigned h = threadIdx.x/width;
  const F128 x{h ? h+1 : unsigned(batch_equal(*point,{})),0};
  bjc::F128Accumulator sum[A+1];
  for (unsigned i = threadIdx.x%width; i < groups/4; i += width) {
    const auto* rows = tile+4*A*i;
    F128 p[A+1]{BatchOne};
    #pragma unroll
    for (unsigned child = 0; child < A; ++child) {
      const auto lo = fold(rows[child],rows[2*A+child],x);
      const auto hi = fold(rows[A+child],rows[3*A+child],x);
      const auto slope = f128_add(lo,hi);
      #pragma unroll
      for (unsigned k = A; k > 0; --k)
        p[k] = f128_add(f128_mul(p[k],lo),f128_mul(p[k-1],slope));
      p[0] = f128_mul(p[0],lo);
    }
    p[0].lo ^= 1;
    const auto weight = batch_weight(point+1,remaining,i);
    #pragma unroll
    for (unsigned k = 0; k <= A; ++k) sum[k].add(weight,p[k]);
  }
  __shared__ F128 lanes[5][bjc::REDUCE_WARPS];
  #pragma unroll
  for (unsigned k = 0; k <= A; ++k) {
    const auto value = bjc::warp_reduce_xor(sum[k].reduce());
    if (!(threadIdx.x%32)) lanes[k][threadIdx.x/32] = value;
  }
  __syncthreads();
  if (threadIdx.x < 5*A) {
    const unsigned k = threadIdx.x/A, node = threadIdx.x%A;
    F128 value{};
    if (k <= A) {
      for (unsigned i = 0; i < width/32; ++i)
        value = f128_add(value,lanes[k][node*(width/32)+i]);
      if (!k) value.lo ^= 1;
    }
    coefficients[5*node+k] = value;
  }
}

template<unsigned A, bool Bind>
__device__ __forceinline__ void forest_rows(ForestWriter& w, unsigned f, bool pair, F128* tile) {
  auto& b = w.b;
  const auto& bank = w.banks[f];
  const auto r = bank.geometry(b);
  const auto rho = b.leaf_point[b.next-1];
  const auto* source = bank.bank[1-r.side];
  auto* dst = bank.bank[r.side];
  auto* reply = w.node.output+4*f;
  auto* coefficients = reinterpret_cast<F128*>(w.args.split[2])+20*f;
  for (unsigned i = threadIdx.x; i < r.groups*A; i += blockDim.x) {
    const unsigned j = 2*(i/A)*A+i%A;
    const auto value = r.current.work ? fold(source[j],source[j+A],rho) : BatchOne;
    if (r.current.work) dst[i] = value;
    if constexpr (!Bind) tile[i] = value;
  }
  __syncthreads();
  if constexpr (Bind) {
    if (threadIdx.x < A)
      reply[threadIdx.x] = batch_polynomial(coefficients+5*threadIdx.x,rho);
    return;
  }
  if (b.next == r.stop) {
    if (threadIdx.x < A) reply[threadIdx.x] = tile[threadIdx.x];
    return;
  }
  bjc::F128Accumulator sum[A];
  for (unsigned i = threadIdx.x; i < r.groups/2; i += blockDim.x) {
    F128 raw[4];
    evals<A>(batch_equal(b.point[b.next],{}),tile+2*A*i,tile+2*A*i+A,raw);
    const auto weight = batch_weight(b.point+b.next+1,r.stop-b.next-1,i);
    #pragma unroll
    for (unsigned h = 0; h < A; ++h) sum[h].add(weight,f128_add(raw[h],BatchOne));
  }
  F128 values[A];
  #pragma unroll
  for (unsigned h = 0; h < A; ++h)
    values[h] = f128_add(sum[h].reduce(),threadIdx.x ? F128{} : BatchOne);
  bjc::block_reduce(values,reply);
  if (pair)
    forest_next_reply<A>(tile,unsigned(r.groups),b.point+b.next+1,r.groups > 2 ? r.stop-b.next-2 : 0,coefficients);
}

template<bool Bind>
BJC_BATCH bool forest_row_step(ForestWriter& w, unsigned* fault, F128* tile) {
  const auto& b = w.b;
  const bool pair = b.next < b.axes[b.layer];
  for (unsigned f = 0; f < b.forests; ++f) {
    if (!forest_active(b,f)) continue;
    const auto r = w.banks[f].geometry(b);
    const unsigned arity = batch_arity(b,f);
    if (b.next <= b.columns || r.k <= r.first || r.groups*arity > 2048 ||
        r.current.work > 1 || (arity != 2 && arity != 4)) {
      if (!threadIdx.x) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
      return false;
    }
    if (arity == 4) forest_rows<4,Bind>(w,f,pair,tile);
    else forest_rows<2,Bind>(w,f,pair,tile);
    __syncthreads();
  }
  return forest_publish(w,fault);
}

__global__ void forest_row_pair(ForestWriter* w, unsigned* fault, uint64_t index, F128 rho,
                                unsigned count) {
  __shared__ F128 tile[2048];
  if (!forest_admit(*w,fault,index,rho) || !forest_row_step<false>(*w,fault,tile)) return;
  if (count == 2) {
    __syncthreads();
    if (forest_admit(*w,fault,index+1,{})) forest_row_step<true>(*w,fault,nullptr);
  }
}

__global__ void forest_bind_publish(ForestWriter* w, unsigned* fault, uint64_t index, F128 rho) {
  if (forest_admit(*w,fault,index,rho)) forest_row_step<true>(*w,fault,nullptr);
}

__global__ void forest_slot_suffix(ForestWriter* w, unsigned* fault, uint64_t index, F128 rho,
                                   unsigned count) {
  __shared__ F128 tile[4*16];
  for (unsigned i = 0; i < count; ++i) {
    if (!forest_admit(*w,fault,index+i,rho)) return;
    const auto& b = w->b;
    if (b.next <= b.axes[b.layer]) {
      if (!threadIdx.x) bjc_records::latch(fault,unsigned(BatchStatus::Order));
      return;
    }
    if (!i && threadIdx.x < 4*b.forests) tile[threadIdx.x] = b.slots[threadIdx.x];
    __syncthreads();
    if (!forest_publish(*w,fault,tile,i+1 == count)) return;
    __syncthreads();
  }
}
