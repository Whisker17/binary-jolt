#include "aux.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_aux;

__global__ void binary_jolt_aux_project(Args a) {
  const U tasks = a.projection.rows / ByteBits * a.tiles;
  for (U task = blockIdx.x; task < tasks; task += gridDim.x) {
    F128 sums[ByteBits]{};
    project_byte(a, task, threadIdx.x, Threads, sums);
    bjc::block_reduce(sums, fields(a.p[5]) + ByteBits * task);
    __syncthreads();
  }
}

template <Op OpCode>
__global__ void binary_jolt_aux_write(Args a) {
  for (U i = U(blockIdx.x) * Threads + threadIdx.x; i < a.count; i += U(gridDim.x) * Threads) {
    if constexpr (OpCode == Assemble) assemble(a, i);
    if constexpr (OpCode == Partials) fields(a.p[6])[i] = projected(a, i);
    if constexpr (OpCode == CompactWeights) compact_weight(a, i);
    if constexpr (OpCode == Expand) expand(a, i);
  }
}

template <bool Bind, unsigned Width = 2>
__global__ void binary_jolt_aux_round(Args a) {
  F128 sums[Width]{};
  const FoldLayout layout(a);
  for (U i = U(blockIdx.x) * Threads + threadIdx.x; i < a.count; i += a.tiles * Threads) {
    if constexpr (Bind) {
      const auto fold = fold_pairs(a, layout, i);
      if (!a.depth) {
        const unsigned mask = a.count >= WarpLanes ? ~0u : (1u << a.count) - 1;
        __syncwarp(mask);
      }
      store_fold(a, layout.target, i, fold);
      evaluate(fold.low, fold.high, sums);
    } else {
      const auto* row = entries(a.p[4]) + 2 * i;
      evaluate(row[0], row[1], sums);
    }
  }
  auto* destination = a.tiles == 1 ? fields(a.p[6]) : fields(a.p[5]) + Width * blockIdx.x;
  bjc::block_reduce(sums, destination);
}

template <unsigned Width>
__global__ void binary_jolt_aux_reduce(Args a) {
  F128 sums[Width]{};
  sum_tiles(a, threadIdx.x, Threads, sums);
  bjc::block_reduce(sums, fields(a.p[6]));
}

extern "C" int binary_jolt_launch_bitz_aux_reduce(cudaStream_t stream, const Args* request) {
  const auto a = *request;
  if (!valid_challenge_source(a)) return int(cudaErrorInvalidValue);
  const auto blocks = [](U items) { return unsigned(items < 4096 ? items : 4096); };
  const unsigned writes = blocks((a.count + Threads - 1) / Threads);
  switch (a.operation) {
    case Project:
      if (!is_power_of_two(a.projection.low)) return int(cudaErrorInvalidValue);
      binary_jolt_aux_project<<<blocks(a.projection.rows / ByteBits * a.tiles), Threads, 0, stream>>>(a);
      break;
    case Assemble: binary_jolt_aux_write<Assemble><<<writes, Threads, 0, stream>>>(a); break;
    case Partials: binary_jolt_aux_write<Partials><<<writes, Threads, 0, stream>>>(a); break;
    case CompactWeights: binary_jolt_aux_write<CompactWeights><<<writes, Threads, 0, stream>>>(a); break;
    case Expand: binary_jolt_aux_write<Expand><<<writes, Threads, 0, stream>>>(a); break;
    case Round: binary_jolt_aux_round<false><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case BindRound: binary_jolt_aux_round<true><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case Reduce: binary_jolt_aux_reduce<2><<<1, Threads, 0, stream>>>(a); break;
  }
  return int(cudaGetLastError());
}

__global__ void binary_jolt_aux_lift(const __grid_constant__ LiftArgs a, bool indirect) {
  __shared__ F128 weights[ByteBits], point[7];
  if (threadIdx.x < 7) {
    const auto value = a.point[threadIdx.x];
    point[threadIdx.x] = indirect ? *fields(value.lo) : value;
  }
  __syncthreads();
  if (threadIdx.x < ByteBits) weights[threadIdx.x] = equality(point, 7, blockIdx.x * ByteBits + threadIdx.x);
  __syncthreads();
  F128 subset{};
  for (U i = 0; i < ByteBits; ++i)
    if ((threadIdx.x >> i) & 1) subset = f128_add(subset, weights[i]);
  fields(a.output)[blockIdx.x * 256 + threadIdx.x] = subset;
}

extern "C" int binary_jolt_launch_bitz_aux_lift(cudaStream_t stream, const LiftArgs* args) {
  binary_jolt_aux_lift<<<SymbolBytes, 256, 0, stream>>>(*args, false);
  return int(cudaGetLastError());
}

__global__ void binary_jolt_aux_weights(const __grid_constant__ WeightArgs a, bool indirect) {
  __shared__ F128 point[64];
  if (indirect) {
    if (threadIdx.x < a.low_log + a.high_log) point[threadIdx.x] = *fields(a.point[threadIdx.x].lo);
    __syncthreads();
  }
  produce_weights(a, U(blockIdx.x) * Threads + threadIdx.x, U(gridDim.x) * Threads,
                  indirect ? point : a.point);
}

static int launch_weights(cudaStream_t stream, const WeightArgs* args, bool indirect) {
  if (args->width ? !is_power_of_two(args->width) : args->prefix != 0)
    return int(cudaErrorInvalidValue);
  const U eq = (U(1) << args->low_log) + (U(1) << args->high_log);
  const U rows = args->width << args->prefix;
  const U blocks = ((eq > rows ? eq : rows) + Threads - 1) / Threads;
  binary_jolt_aux_weights<<<unsigned(blocks < 4096 ? blocks : 4096), Threads, 0, stream>>>(*args, indirect);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_aux_weights(cudaStream_t stream, const WeightArgs* args) {
  return launch_weights(stream, args, false);
}

extern "C" int binary_jolt_launch_bitz_aux_indirect(cudaStream_t stream, const WeightArgs* args) {
  if (args->prefix || args->width || args->low_log + args->high_log > 64) return int(cudaErrorInvalidValue);
  return launch_weights(stream, args, true);
}

extern "C" int binary_jolt_launch_bitz_aux_indirect_lift(cudaStream_t stream, const LiftArgs* args) {
  binary_jolt_aux_lift<<<SymbolBytes, 256, 0, stream>>>(*args, true);
  return int(cudaGetLastError());
}

__global__ void binary_jolt_bitz_aux_scale(const F128* source, const F128* coefficient, F128* out) {
  if (threadIdx.x < 3) out[threadIdx.x] = f128_mul(source[threadIdx.x], *coefficient);
}

extern "C" int binary_jolt_launch_bitz_aux_scale_round(cudaStream_t stream, const F128* source,
                                                const F128* coefficient, F128* out) {
  binary_jolt_bitz_aux_scale<<<1, 32, 0, stream>>>(source, coefficient, out);
  return int(cudaGetLastError());
}

struct SplitArgs {
  U pointers[6], terms, tasks;
};
struct SplitWindow {
  U tiles, end;
};
static_assert(sizeof(SplitArgs) == 64 && sizeof(SplitWindow) == 16,
              "auxiliary split launch ABI");

__global__ void binary_jolt_aux_split_tiles(SplitArgs batch) {
  const auto* terms = reinterpret_cast<const Projection*>(batch.pointers[1]);
  const auto* windows = reinterpret_cast<const SplitWindow*>(terms + batch.terms);
  auto* partials = fields(batch.pointers[3]);
  U term = 0, first = 0;
  for (U task = blockIdx.x; task < batch.tasks; task += gridDim.x) {
    while (task >= windows[term].end) first = windows[term++].end;
    const auto t = windows[term];
    Args a{};
    a.p[0] = batch.pointers[0];
    a.p[2] = batch.pointers[2];
    a.projection = terms[term];
    a.tiles = t.tiles;
    const U local = task - first;
    F128 sums[ByteBits]{};
    project_byte(a, local, threadIdx.x, Threads, sums);
    bjc::block_reduce(sums, partials + ByteBits * task);
    __syncthreads();
  }
}

__global__ void binary_jolt_aux_split_reduce(SplitArgs batch) {
  const auto* projections = reinterpret_cast<const Projection*>(batch.pointers[1]);
  const auto* terms = reinterpret_cast<const SplitWindow*>(projections + batch.terms);
  const U term = blockIdx.x;
  const U first = term ? terms[term - 1].end : 0;
  const auto t = projections[term];
  Args a{};
  a.p[5] = batch.pointers[3] + first * ByteBits * sizeof(F128);
  a.tiles = terms[term].tiles;
  const auto* weights = fields(batch.pointers[2]) + t.row_base;
  auto* marginals = fields(batch.pointers[5]) + t.row_base;
  bjc::F128Accumulator sum;
  for (U i = threadIdx.x; i < t.rows; i += Threads) {
    const auto value = projected(a, i);
    marginals[i] = value;
    sum.add(weights[i], value);
  }
  F128 reply[] = {sum.reduce()};
  bjc::block_reduce(reply, fields(batch.pointers[4]) + term);
}

extern "C" int binary_jolt_launch_bitz_aux_split_tiles(cudaStream_t stream, const SplitArgs* args) {
  const unsigned blocks = unsigned(args->tasks < 4096 ? args->tasks : 4096);
  binary_jolt_aux_split_tiles<<<blocks, Threads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_aux_split_reduce(cudaStream_t stream, const SplitArgs* args) {
  binary_jolt_aux_split_reduce<<<unsigned(args->terms), Threads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_aux_folded_round(cudaStream_t stream, const Args* args) {
  const auto a = *args;
  if (!valid_challenge_source(a)) return int(cudaErrorInvalidValue);
  switch (a.operation) {
    case Round: binary_jolt_aux_round<false, 3><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case BindRound: binary_jolt_aux_round<true, 3><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case Reduce: binary_jolt_aux_reduce<3><<<1, Threads, 0, stream>>>(a); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_aux_reduce() {
  return int(binary_jolt_preload(binary_jolt_aux_project, binary_jolt_aux_write<Assemble>,
      binary_jolt_aux_write<Partials>, binary_jolt_aux_write<CompactWeights>, binary_jolt_aux_write<Expand>,
      binary_jolt_aux_round<false>, binary_jolt_aux_round<true>, binary_jolt_aux_reduce<2>,
      binary_jolt_aux_round<false, 3>, binary_jolt_aux_round<true, 3>, binary_jolt_aux_reduce<3>,
      binary_jolt_bitz_aux_scale, binary_jolt_aux_lift, binary_jolt_aux_weights, binary_jolt_aux_split_tiles, binary_jolt_aux_split_reduce));
}
