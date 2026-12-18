#pragma once
// Every participating CTA stays in the cooperative grid through the last
// reduction, including CTAs beyond a short forest's occupied prefix.
#ifdef BJC_TREE_HOST
inline unsigned forest_rank() { return 0; }
inline unsigned forest_size() { return 1; }
inline void forest_sync() {}
#else
BJC_BATCH unsigned forest_rank() { return blockIdx.x * blockDim.x + threadIdx.x; }
BJC_BATCH unsigned forest_size() { return gridDim.x * blockDim.x; }
BJC_BATCH void forest_sync() { cooperative_groups::this_grid().sync(); }
#endif

template<int N>
BJC_BATCH bool forest_sum(F128 (&sums)[N], F128* scratch, uint64_t capacity, uint64_t jobs, F128* out) {
  const auto planned = jobs ? (jobs+255)/256 : 1;
#ifdef BJC_TREE_HOST
  if (!scratch || capacity < N || !planned) return false;
  for (int i = 0; i < N; ++i) out[i] = scratch[i] = sums[i];
#else
  const unsigned active = planned < gridDim.x ? unsigned(planned) : gridDim.x;
  if (!scratch || capacity < N*active) return false;
  if (blockIdx.x < active) bjc::block_reduce(sums,scratch+N*blockIdx.x);
  forest_sync();
  if (!blockIdx.x) {
    F128 total[N]{};
    for (unsigned j = threadIdx.x; j < active; j += blockDim.x)
      for (int h = 0; h < N; ++h)
        total[h] = f128_add(total[h],scratch[N*j+h]);
    bjc::block_reduce(total,out);
  }
  forest_sync();
#endif
  return true;
}

// Device addresses and field capacities come from one replay lease per table.
struct ForestLease {
  uint64_t p[15], n[15];
};
static_assert(sizeof(ForestLease) == 240);
