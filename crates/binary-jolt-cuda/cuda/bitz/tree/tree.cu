#include "tree.cuh"
#include "half.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_tree;
constexpr unsigned TREE_THREADS = 256;

#include "folded_batch.cuh"

// Flattens the layer's rectangles into shared memory, so each compact bit read
// is one dependent load past the staged descriptor. Every thread must call it.
__device__ const uint64_t* stage_runs(const BitzTreeArgs& a, uint64_t* runs) {
  if (staged(a)) {
    const BitzBitViewArgs view = bit_view(a);
    for (uint64_t i = threadIdx.x; i < a.rectangles; i += blockDim.x)
      bjc::bitz_run(view, i, runs + bjc::BITZ_RUN_WORDS * i);
  }
  __syncthreads();
  return staged(a) ? runs : nullptr;
}

#include "stripes.cuh"

constexpr unsigned BUCKET_GROUPS = 4;

// Four lanes visit one column pair. The first two lanes read one column each,
// taking all of the tile's adjacent groups in a single slice per column.
// Each lane extracts its own group's A bits from both slices.
template <unsigned A>
__device__ void bucket_sums(const BitzTreeStep& s, uint64_t first_unit, uint64_t stride,
                            const uint64_t* runs, F128* buckets, F128 (&sums)[4]) {
  const BitzTreeArgs& a = s.a;
  const uint64_t columns = a.n[2] / 2, inner = a.n[6], units = a.n[5];
  const uint64_t span = inner < columns ? inner : columns;
  const uint64_t group_tiles = units >> (log2_exact(columns) - log2_exact(span));
  const unsigned group_tile_log = log2_exact(group_tiles);
  const uint64_t groups_per_tile = (a.n[1] / A) >> group_tile_log;
  const unsigned inner_log = log2_exact(inner);
  const bool at_one = round_at_one(s);
  constexpr unsigned count = 1u << (2 * A);
  const F128* eq = fields(a.p[2]) + s.equality;
  const BitzBitViewArgs view = bit_view(a);
  bjc::BitzBitReader reader{runs, ~uint64_t(0)};
  const unsigned group_lane = threadIdx.x % BUCKET_GROUPS;
  const unsigned helper_lane = (threadIdx.x & 31) - group_lane;
  const bool skip_zero = span == inner;
  // The all-zero leaf pattern evaluates to one at every node. The complete
  // equality table sums to one, so accumulate differences from one and add
  // the constant contribution once across all blocks of this layer.
  if (skip_zero && !first_unit && !threadIdx.x)
    for (unsigned k = 0; k < A; ++k) sums[k].lo ^= 1;

  for (uint64_t unit = first_unit; unit < units; unit += stride) {
    const uint64_t first_group = (unit & (group_tiles - 1)) * groups_per_tile;
    const uint64_t first_column = (unit >> group_tile_log) * span;
    const uint64_t end_column = first_column + span;
    for (unsigned i = threadIdx.x; i < groups_per_tile * count; i += blockDim.x)
      buckets[i] = {};
    __syncthreads();

    for (uint64_t base = first_column; base < end_column; base += blockDim.x / BUCKET_GROUPS) {
      const uint64_t column = base + threadIdx.x / BUCKET_GROUPS;
      unsigned bits = 0;
      if (column < end_column && group_lane < 2) {
        const uint64_t position = (2 * column + group_lane) * a.n[1] + first_group * A;
        bits = unsigned(bjc::bitz_bits(view, position, unsigned(groups_per_tile) * A, reader));
      }
      const unsigned lo = __shfl_sync(0xffffffffu, bits, helper_lane) >> (group_lane * A);
      const unsigned hi = __shfl_sync(0xffffffffu, bits, helper_lane + 1) >> (group_lane * A);
      if (column < end_column && group_lane < groups_per_tile) {
        const unsigned lane_mask = (1u << A) - 1u;
        const unsigned lo_bits = lo & lane_mask, hi_bits = hi & lane_mask;
        if (!skip_zero || (lo_bits | hi_bits)) {
          unsigned bucket = 0;
          for (unsigned h = 0; h < A; ++h) {
            bucket |= ((lo_bits >> h) & 1u) << (2 * h);
            bucket |= ((hi_bits >> h) & 1u) << (2 * h + 1);
          }
          const uint64_t pair = (first_group + group_lane) * columns + column;
          const F128 w = eq[pair & (inner - 1)];
          auto* words = reinterpret_cast<unsigned long long*>(&buckets[group_lane * count + bucket]);
          atomicXor(words, w.lo);
          atomicXor(words + 1, w.hi);
        }
      }
    }
    __syncthreads();

    for (unsigned g = 0; g < groups_per_tile; ++g) {
      const uint64_t group = first_group + g;
      F128 terms[4]{};
      if (threadIdx.x < count) {
        const F128 weight = buckets[g * count + threadIdx.x];
        if (weight.lo || weight.hi) {
          F128 eval[4];
          bucket_evals<A>(a, at_one, threadIdx.x, group, eval);
          for (unsigned k = 0; k < A; ++k) {
            eval[k].lo ^= uint64_t(skip_zero);
            terms[k] = f128_mul(weight, eval[k]);
          }
        }
      }
      // Only lane zero writes the reduction and consumes it below.
      F128 reduced[4];
      bjc::block_reduce<4>(terms, reduced);
      if (!threadIdx.x) {
        const uint64_t pair = group * columns + first_column;
        const F128 outer = eq[inner + (pair >> inner_log)];
        for (unsigned k = 0; k < A; ++k)
          sums[k] = f128_add(sums[k], f128_mul(outer, reduced[k]));
      }
      // Finish warp zero's reads before the next block_reduce reuses its warp slots.
      __syncthreads();
    }
  }
}

struct PairRange {
  uint64_t first, end, stride;
  uint64_t outer_index = 0;
  bool factored = false;

  // Partition the grid by the outer equality coordinate when all threads in
  // a block can share that coordinate for every grid-stride visit.
  __device__ static PairRange assigned(uint64_t count, uint64_t inner, uint64_t blocks,
                                       uint64_t block) {
    if (inner >= TREE_THREADS && !(blocks & (blocks - 1))) {
      const unsigned inner_log = log2_exact(inner);
      const uint64_t outer = count >> inner_log;
      if (outer <= blocks) {
        const uint64_t group = blocks >> log2_exact(outer);
        const uint64_t outer_index = block >> log2_exact(group);
        const uint64_t first = outer_index << inner_log;
        return {first + (block & (group - 1)) * TREE_THREADS, first + inner,
                group * TREE_THREADS, outer_index, true};
      }
    }
    return {block * TREE_THREADS, count, blocks * TREE_THREADS};
  }
};

template <unsigned A, bool Packed = false, bool DenseOnly = false,
          DenseBindMode Mode = DenseBindMode::Any>
__device__ void step_sums(const BitzTreeStep& t, PairRange range, bjc::BitzBitReader& reader,
                          F128* sums, const F128* inner = nullptr) {
  const BitzTreeArgs& a = t.a;
  const F128 rho = Mode == DenseBindMode::None ? F128{} : bind_challenge(t);
  const bool at_one = A != 1 && round_at_one(t);
  const bool subtract_unit = Packed || (!DenseOnly && A != 1 && t.bind == BIND_MATERIALIZE);
  bjc::F128Accumulator terms[A];
  for (uint64_t visit = range.first + threadIdx.x; visit < range.end; visit += range.stride) {
    const uint64_t pair = DenseOnly ? visit : visit_order(t, visit);
    F128 lo[A], hi[A], e[4];
    if constexpr (Packed) {
      if (!packed_factors<A, true>(t, rho, pair, lo, hi, reader)) continue;
    } else {
      if (!dense_factors<A, DenseOnly, Mode>(t, rho, pair, lo, hi, reader)) continue;
    }
    evals<A>(at_one, lo, hi, e);
    const F128 w = DenseOnly && inner ? inner[pair & (a.n[6] - 1)] : step_weight(t, pair);
    for (unsigned k = 0; k < A; ++k) {
      e[k].lo ^= uint64_t(subtract_unit);
      terms[k].add(w, e[k]);
    }
  }
  // The all-zero patterns use only table entry zero, which remains one
  // under every bind. The full equality table sums to one.
  for (unsigned k = 0; k < A; ++k) {
    sums[k] = terms[k].reduce();
    sums[k].lo ^= uint64_t(subtract_unit && !range.first && !threadIdx.x);
  }
}

template <unsigned A, DenseBindMode Mode = DenseBindMode::Any>
__device__ void dense_step(const BitzTreeStep& t, uint64_t block, F128* reply) {
  const BitzTreeArgs& a = t.a;
  const bool warp = a.n[0] <= 32 && a.n[7] == 1;
  if (warp && threadIdx.x >= 32) return;
  const uint64_t inner = a.n[6], blocks = a.n[7];
  const PairRange range = PairRange::assigned(a.n[0], inner, blocks, block);
  const F128* equality = range.factored ? fields(a.p[2]) + t.equality : nullptr;

  bjc::BitzBitReader reader{nullptr, ~uint64_t(0)};
  F128 sums[A]{};
  step_sums<A, false, true, Mode>(t, range, reader, sums, equality);
  if (warp) {
    for (unsigned k = 0; k < A; ++k)
      for (int offset = 16; offset; offset >>= 1)
        sums[k] = f128_add(sums[k], bjc::shuffle_xor(sums[k], offset));
    if (!threadIdx.x)
      for (unsigned k = 0; k < A; ++k) reply[k] = sums[k];
    return;
  }

  __shared__ F128 reduced[A];
  bjc::block_reduce<A>(sums, reduced);
  if (!threadIdx.x) {
    for (unsigned k = 0; k < A; ++k) {
      const F128 sum = equality ? f128_mul(reduced[k], equality[inner + range.outer_index]) : reduced[k];
      if (blocks == 1) {
        reply[k] = sum;
      } else {
        auto* words = reinterpret_cast<unsigned long long*>(reply + k);
        atomicXor(words, sum.lo);
        atomicXor(words + 1, sum.hi);
      }
    }
  }
}

__device__ __forceinline__ const BitzTreeStep& select_step(const BitzTreeSteps& s) {
  if (!blockIdx.x && !s.binds)
    for (unsigned i = threadIdx.x; i < s.capacity; i += blockDim.x)
      reinterpret_cast<F128*>(s.cleared)[i] = {};
  unsigned layer = 0;
  while (layer + 1 < s.count && blockIdx.x >= s.step[layer + 1].first_block) ++layer;
  return s.step[layer];
}

__device__ __forceinline__ void emit_pattern_bind(const BitzTreeStep& t, uint64_t block,
                                                  bjc::BitzBitReader& reader) {
  const F128 rho = bind_challenge(t);
  const uint64_t threads = t.a.n[7] * TREE_THREADS;
  for (uint64_t i = block * TREE_THREADS + threadIdx.x; i < t.written; i += threads)
    reinterpret_cast<F128*>(t.a.p[3])[i] = bound_value(t, rho, i, reader);
}

__device__ __forceinline__ void reduce_and_emit(F128 (&sums)[4], F128* reply, unsigned arity) {
  __shared__ F128 reduced[4];
  bjc::block_reduce<4>(sums, reduced);
  __syncthreads();
  if (threadIdx.x < arity) {
    auto* words = reinterpret_cast<unsigned long long*>(reply + threadIdx.x);
    atomicXor(words, reduced[threadIdx.x].lo);
    atomicXor(words + 1, reduced[threadIdx.x].hi);
  }
}

__device__ __forceinline__ void packed_or_dense_body(const BitzTreeStep& t, uint64_t block,
                                                     bjc::BitzBitReader& reader, F128 (&sums)[4]) {
  const PairRange range{block * TREE_THREADS, t.a.n[0], t.a.n[7] * TREE_THREADS};
  if (t.round == ROUND_PACKED) {
    if (t.a.arity == 2) step_sums<2, true>(t, range, reader, sums);
    else step_sums<4, true>(t, range, reader, sums);
  } else {
    if (t.a.arity == 1) step_sums<1>(t, range, reader, sums);
    else if (t.a.arity == 2) step_sums<2>(t, range, reader, sums);
    else step_sums<4>(t, range, reader, sums);
  }
}

// Whole-batch specialized kernels preserve single-launch forest concurrency while
// sizing static shared memory to the highest-footprint step present in the round.
__global__ void __launch_bounds__(TREE_THREADS)
binary_jolt_bitz_tree_binds(const __grid_constant__ BitzTreeSteps s) {
  extern __shared__ uint64_t runs[];
  const BitzTreeStep& t = select_step(s);
  const uint64_t block = blockIdx.x - t.first_block;
  if (t.round == ROUND_CHILDREN) {
    bjc::BitzBitReader reader{stage_runs(t.a, runs), ~uint64_t(0)};
    if (threadIdx.x < t.a.arity)
      reinterpret_cast<F128*>(s.replies)[t.slot + threadIdx.x] =
          bound_value(t, bind_challenge(t), threadIdx.x, reader);
    return;
  }
  if (t.bind == BIND_PATTERN) {
    bjc::BitzBitReader reader{nullptr, ~uint64_t(0)};
    emit_pattern_bind(t, block, reader);
  }
}

template <DenseBindMode Mode>
__global__ void __launch_bounds__(TREE_THREADS, 2)
binary_jolt_bitz_tree_steps_dense(const __grid_constant__ BitzTreeSteps s) {
  const BitzTreeStep& t = select_step(s);
  F128* reply = reinterpret_cast<F128*>(s.replies) + t.slot;
  if (t.round == ROUND_CHILDREN) {
    if (threadIdx.x < t.a.arity) reply[threadIdx.x] = dense_bound_value(t, bind_challenge(t), threadIdx.x);
    return;
  }
  const uint64_t block = blockIdx.x - t.first_block;
  if (t.a.arity == 1) dense_step<1, Mode>(t, block, reply);
  else if (t.a.arity == 2) dense_step<2, Mode>(t, block, reply);
  else dense_step<4, Mode>(t, block, reply);
}

enum class MixedMode : unsigned { Packed, Buckets, Half };

template <MixedMode Mode>
__global__ void __launch_bounds__(TREE_THREADS, 2)
binary_jolt_bitz_tree_steps_mixed(const __grid_constant__ BitzTreeSteps s) {
  extern __shared__ uint64_t runs[];
  const BitzTreeStep& t = select_step(s);
  const BitzTreeArgs& a = t.a;
  F128* reply = reinterpret_cast<F128*>(s.replies) + t.slot;
  const uint64_t block = blockIdx.x - t.first_block;
  bjc::BitzBitReader reader{stage_runs(a, runs), ~uint64_t(0)};
  if (t.round == ROUND_CHILDREN) {
    if (threadIdx.x < a.arity) reply[threadIdx.x] = bound_value(t, bind_challenge(t), threadIdx.x, reader);
    return;
  }
  if (t.bind == BIND_PATTERN) emit_pattern_bind(t, block, reader);
  F128 sums[4]{};
  if constexpr (Mode == MixedMode::Half) {
    __shared__ union {
      F128 buckets[BUCKET_GROUPS * 256];
      HalfBucketScratch halves;
    } scratch;
    const bool half = uses_half_buckets(t);
    if (!threadIdx.x) {
      if (t.round == ROUND_BUCKETS) scratch.buckets[0].lo = 0;
      else if (half) scratch.halves.upper[0][0][0] = 0;
    }
    __syncthreads();
    if (t.round == ROUND_BUCKETS) {
      if (a.arity == 2) bucket_sums<2>(t, block, a.n[7], reader.runs, scratch.buckets, sums);
      else bucket_sums<4>(t, block, a.n[7], reader.runs, scratch.buckets, sums);
    } else if (half) {
      half_bucket_sums(t, block, reader, scratch.halves, sums);
    } else {
      packed_or_dense_body(t, block, reader, sums);
    }
  } else if constexpr (Mode == MixedMode::Buckets) {
    __shared__ F128 buckets[BUCKET_GROUPS * 256];
    if (t.round == ROUND_BUCKETS) {
      if (a.arity == 2) bucket_sums<2>(t, block, a.n[7], reader.runs, buckets, sums);
      else bucket_sums<4>(t, block, a.n[7], reader.runs, buckets, sums);
    } else {
      packed_or_dense_body(t, block, reader, sums);
    }
  } else {
    packed_or_dense_body(t, block, reader, sums);
  }
  reduce_and_emit(sums, reply, a.arity);
}

__global__ void __launch_bounds__(TREE_THREADS) binary_jolt_bitz_tree_nodes(BitzTreeArgs a) {
  extern __shared__ uint64_t runs[];
  bjc::BitzBitReader reader{stage_runs(a, runs), ~uint64_t(0)};
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.n[0];
       i += uint64_t(gridDim.x) * blockDim.x)
    node_task(a, i, reader);
}

__global__ void __launch_bounds__(TREE_THREADS) binary_jolt_bitz_tree_tasks(BitzTreeArgs a) {
  for (uint64_t i = uint64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < a.n[0];
       i += uint64_t(gridDim.x)*blockDim.x) task(a, i);
}

__global__ void __launch_bounds__(TREE_THREADS) binary_jolt_bitz_tree_subsets(BitzTreeArgs a) {
  __shared__ F128 table[256];
  for (uint64_t group = blockIdx.x; group < a.n[0]; group += gridDim.x) {
    if (!threadIdx.x) table[0] = {1,0};
    __syncthreads();
    for (unsigned bit = 0; bit < a.n[1]; ++bit) {
      const unsigned mask = 1u << bit;
      if (threadIdx.x < mask)
        table[mask+threadIdx.x] = f128_mul(table[threadIdx.x], fields(a.p[0])[group*a.n[1]+bit]);
      __syncthreads();
    }
    if (threadIdx.x < (1u << a.n[1])) output(a)[(group << a.n[1])+threadIdx.x] = table[threadIdx.x];
    __syncthreads();
  }
}

template <unsigned A>
__device__ void sum_root(const BitzTreeArgs& a) {
  const uint64_t inner = a.n[1];
  const PairRange range = PairRange::assigned(a.n[0], inner, a.n[7], blockIdx.x);
  bjc::F128Accumulator terms;
  for (uint64_t column = range.first + threadIdx.x; column < range.end; column += range.stride)
    terms.add(column_product<A>(a, column), root_weight(a, column, range.factored));
  F128 sums[1]{terms.reduce()};
  __shared__ F128 reduced[1];
  bjc::block_reduce<1>(sums, reduced);
  if (!threadIdx.x) {
    const F128 sum = reduced[0];
    output(a)[a.n[2] + blockIdx.x] = range.factored
        ? f128_mul(sum, fields(a.p[2])[inner + range.outer_index]) : sum;
  }
}

__global__ void __launch_bounds__(TREE_THREADS) binary_jolt_bitz_tree_root(BitzTreeArgs a) {
  if (a.arity == 2) sum_root<2>(a);
  else sum_root<4>(a);
}

static bool power_of_two(uint64_t n) { return n && !(n & (n - 1)); }

extern "C" int binary_jolt_launch_bitz_tree(cudaStream_t stream, const BitzTreeArgs* a) {
  const bool stripes = a && a->operation == 12;
  if (!a || a->operation > 12 || !(stripes ? a->p[1] : a->p[0]) || !a->p[4] || !a->n[0] ||
      (a->arity != 2 && a->arity != 4) || (a->operation == 3 && !power_of_two(a->n[2])))
    return int(cudaErrorInvalidValue);
  const unsigned blocks = unsigned((a->n[0]+TREE_THREADS-1)/TREE_THREADS < 4096 ?
                                   (a->n[0]+TREE_THREADS-1)/TREE_THREADS : 4096);
  if (a->operation == 0) {
    const unsigned groups = unsigned(a->n[0] < 4096 ? a->n[0] : 4096);
    binary_jolt_bitz_tree_subsets<<<groups,TREE_THREADS,0,stream>>>(*a);
  } else if (a->operation == 3) {
    binary_jolt_bitz_tree_nodes<<<blocks,TREE_THREADS,size_t(staged_runs_bytes(*a)),stream>>>(*a);
  } else if (a->operation == 10) {
    binary_jolt_bitz_tree_root<<<unsigned(a->n[7]),TREE_THREADS,0,stream>>>(*a);
  } else if (stripes) {
    binary_jolt_bitz_tree_stripes<<<blocks,TREE_THREADS,size_t(staged_runs_bytes(*a)),stream>>>(*a);
  } else binary_jolt_bitz_tree_tasks<<<blocks,TREE_THREADS,0,stream>>>(*a);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_bitz_tree_steps(cudaStream_t stream, const BitzTreeSteps* s) {
  if (!s || !s->replies || !s->cleared || !s->count || s->count > BITZ_TREE_STEPS || !s->blocks)
    return int(cudaErrorInvalidValue);
  bool dense = !s->binds;
  bool any_bind = false, any_overlap = false, any_buckets = false, any_half = false;
  size_t runs_bytes = 0;
  for (unsigned i = 0; i < s->count; ++i) {
    const auto& step = s->step[i];
    if (!step_slots_valid(step)) return int(cudaErrorInvalidValue);
    dense &= step.round <= ROUND_DENSE && step.bind <= BIND_DENSE;
    any_bind |= step.bind != BIND_NONE;
    any_overlap |= step.bind == BIND_DENSE && !step.a.p[3] && !step.dense_shift;
    any_buckets |= step.round == ROUND_BUCKETS;
    any_half |= uses_half_buckets(step);
    if (!s->binds || step.round == ROUND_CHILDREN) {
      const size_t bytes = size_t(staged_runs_bytes(step.a));
      if (bytes > runs_bytes) runs_bytes = bytes;
    }
  }
  if (s->binds) {
    binary_jolt_bitz_tree_binds<<<s->blocks, TREE_THREADS, runs_bytes, stream>>>(*s);
  } else if (dense) {
    if (!any_bind)
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::None><<<s->blocks, TREE_THREADS, 0, stream>>>(*s);
    else if (!any_overlap)
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::Disjoint><<<s->blocks, TREE_THREADS, 0, stream>>>(*s);
    else
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::Overlap><<<s->blocks, TREE_THREADS, 0, stream>>>(*s);
  } else if (any_half) {
    binary_jolt_bitz_tree_steps_mixed<MixedMode::Half><<<s->blocks, TREE_THREADS, runs_bytes, stream>>>(*s);
  } else if (any_buckets) {
    binary_jolt_bitz_tree_steps_mixed<MixedMode::Buckets><<<s->blocks, TREE_THREADS, runs_bytes, stream>>>(*s);
  } else {
    binary_jolt_bitz_tree_steps_mixed<MixedMode::Packed><<<s->blocks, TREE_THREADS, runs_bytes, stream>>>(*s);
  }
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_preload_bitz_tree() {
  const auto status = binary_jolt_preload(binary_jolt_bitz_tree_binds,
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::None>,
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::Disjoint>,
      binary_jolt_bitz_tree_steps_dense<DenseBindMode::Overlap>,
      binary_jolt_bitz_tree_steps_mixed<MixedMode::Packed>,
      binary_jolt_bitz_tree_steps_mixed<MixedMode::Buckets>,
      binary_jolt_bitz_tree_steps_mixed<MixedMode::Half>,
      binary_jolt_bitz_tree_nodes, binary_jolt_bitz_tree_root,
      binary_jolt_bitz_tree_tasks, binary_jolt_bitz_tree_subsets, binary_jolt_bitz_tree_stripes,
      binary_jolt_bitz_tree_batch);
  if (status != cudaSuccess) return int(status);
  // Carve out max SM shared memory so two 36 KiB half-bucket blocks fit per SM on SM120.
  if (cudaFuncSetAttribute(binary_jolt_bitz_tree_steps_mixed<MixedMode::Half>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
    (void)cudaGetLastError();
  }
  return int(cudaSuccess);
}
