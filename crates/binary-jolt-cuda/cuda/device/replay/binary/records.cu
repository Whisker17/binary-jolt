#include "records.cuh"
#include "preload.cuh"
#include "pair.cuh"
#include "jobs.cuh"

namespace {
using namespace bjc_binary_records;

struct Store {
  unsigned long long* bits;

  __device__ void operator()(uint64_t word, uint64_t mask, uint64_t value) const {
    if (mask == ~uint64_t(0)) {
      bits[word] = value;
    } else {
      atomicAnd(bits + word, static_cast<unsigned long long>(~mask));
      if (value) atomicOr(bits + word, static_cast<unsigned long long>(value));
    }
  }
};

constexpr unsigned ScanThreads = 1024;

// One block computes `prefix`: each thread sums a contiguous run of tile
// counts, the block scans the run sums, and each thread then writes its run's
// exclusive offsets. Totals and the invalid bit match the serial scan.
__global__ void __launch_bounds__(ScanThreads) binary_records_prefix(Args args) {
  __shared__ uint64_t warp_totals[ScanThreads / 32];
  const unsigned thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
  auto* counts = bank(args.counts) + 2;
  const uint64_t run = (args.tiles + ScanThreads - 1) / ScanThreads;
  const uint64_t begin = thread * run < args.tiles ? thread * run : args.tiles;
  const uint64_t end = args.tiles - begin < run ? args.tiles : begin + run;
  uint64_t sum = 0, invalid = 0;
  for (uint64_t tile = begin; tile < end; ++tile) {
    sum += counts[tile] & ~Invalid;
    invalid |= counts[tile] & Invalid;
  }
  uint64_t inclusive = sum;
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const uint64_t value = __shfl_up_sync(0xffffffff, inclusive, offset);
    if (lane >= offset) inclusive += value;
  }
  if (lane == 31) warp_totals[warp] = inclusive;
  const bool any_invalid = __syncthreads_or(invalid != 0);
  if (warp == 0) {
    const uint64_t total = warp_totals[lane];
    uint64_t scanned = total;
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
      const uint64_t value = __shfl_up_sync(0xffffffff, scanned, offset);
      if (lane >= offset) scanned += value;
    }
    warp_totals[lane] = scanned - total;
  }
  __syncthreads();
  uint64_t total = warp_totals[warp] + inclusive - sum;
  for (uint64_t tile = begin; tile < end; ++tile) {
    const uint64_t count = counts[tile];
    counts[tile] = total;
    total += count & ~Invalid;
  }
  if (thread != blockDim.x - 1) return;
  bank(args.counts)[0] = total;
  bank(args.counts)[1] = any_invalid ? Invalid : 0;
}

__global__ void binary_records(Args args) {
  const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  if (args.phase == Count) {
    for (uint64_t tile = thread; tile < args.tiles; tile += step)
      bank(args.counts)[tile + 2] = count_tile(args, tile);
  } else if (args.phase == Pack) {
    for (uint64_t tile = thread; tile < args.tiles; tile += step) pack_tile(args, tile);
  } else {
    auto* bits = reinterpret_cast<unsigned long long*>(args.bits);
    for (uint64_t call = thread; call < args.capacity; call += step) {
      encode(args, call);
      scatter(args, call, Store{bits});
    }
  }
}
}  // namespace

extern "C" int binary_jolt_launch_binary_records(
    unsigned ordinal, uint64_t stream, const bjc_binary_records::Args* args) {
  const auto status = cudaSetDevice(ordinal);
  if (status != cudaSuccess) return int(status);
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (args->phase == Prefix) {
    binary_records_prefix<<<1, ScanThreads, 0, cuda_stream>>>(*args);
  } else {
    binary_records<<<args->blocks, 256, 0, cuda_stream>>>(*args);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_binary_records() {
  return binary_jolt_preload(binary_records, binary_records_prefix,
      bjc_binary_pair::setup, bjc_binary_pair::project, bjc_projection::prepare,
      bjc_projection::bind_last, bjc_projection::send, bjc_projection::write_tensors,
      bjc_projection::validate, bjc_projection::fixture);
}
