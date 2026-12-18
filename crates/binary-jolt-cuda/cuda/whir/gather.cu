// Copy retained leaves and tree digests in PCS query order.

#include <cstdint>
#include <cuda_runtime.h>

#include "preload.cuh"

constexpr unsigned THREADS = 256;
constexpr uint64_t MAX_BLOCKS = 4096;
constexpr uint64_t DIGEST_WORDS = 4;

struct WhirGatherArgs {
  const uint64_t* source;
  const uint64_t* indices;
  uint64_t* output;
  uint64_t source_len;
  uint64_t indices_len;
  uint64_t output_len;
  uint64_t index_offset;
  uint64_t output_offset;
  uint64_t count;
  uint32_t blocks;
  uint32_t item_words;
};

static_assert(sizeof(WhirGatherArgs) == 10 * 8, "WhirGatherArgs layout");

// Output word `output_offset + WIDTH i + j` is source word `WIDTH indices[index_offset + i] + j`;
// an index past the source writes nothing.
template <uint64_t WIDTH>
__device__ __forceinline__ void whir_gather(const WhirGatherArgs& args) {
  const uint64_t items = args.source_len / WIDTH;
  const uint64_t words = args.count * WIDTH;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t word = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; word < words;
       word += step) {
    const uint64_t item = args.indices[args.index_offset + word / WIDTH];
    if (item < items) args.output[args.output_offset + word] = args.source[item * WIDTH + word % WIDTH];
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_digest_gather(WhirGatherArgs args) {
  whir_gather<DIGEST_WORDS>(args);
}

template <uint64_t WIDTH>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_oracle_gather(WhirGatherArgs leaves,
                                                                        WhirGatherArgs digests) {
  whir_gather<WIDTH>(leaves);
  whir_gather<DIGEST_WORDS>(digests);
}

static uint64_t grid_for(uint64_t work) {
  const uint64_t blocks = work / THREADS + (work % THREADS != 0);
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}

static bool gatherable(const WhirGatherArgs* args, uint64_t width) {
  return args->source != nullptr && args->indices != nullptr && args->output != nullptr &&
         args->item_words == width && args->source_len % width == 0 &&
         args->index_offset <= args->indices_len &&
         args->count <= args->indices_len - args->index_offset &&
         args->count <= UINT64_MAX / width && args->output_offset <= args->output_len &&
         args->count * width <= args->output_len - args->output_offset;
}

extern "C" int binary_jolt_launch_whir_digest_gather(cudaStream_t stream,
                                                     const WhirGatherArgs* args) {
  if (args->count == 0 || !gatherable(args, DIGEST_WORDS) ||
      args->blocks != grid_for(args->count * DIGEST_WORDS)) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_whir_digest_gather<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_oracle_gather(cudaStream_t stream,
                                                     const WhirGatherArgs* leaves,
                                                     const WhirGatherArgs* digests) {
  const unsigned width = leaves->item_words;
  if (width < 2 || width > 64 || (width & (width - 1)) != 0 || leaves->count == 0 ||
      !gatherable(leaves, width) || !gatherable(digests, DIGEST_WORDS)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t leaf_words = leaves->count * width, digest_words = digests->count * DIGEST_WORDS;
  const unsigned blocks = leaves->blocks;
  if (blocks != grid_for(leaf_words > digest_words ? leaf_words : digest_words)) {
    return int(cudaErrorInvalidValue);
  }
  switch (width) {
    case 2: binary_jolt_whir_oracle_gather<2><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    case 4: binary_jolt_whir_oracle_gather<4><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    case 8: binary_jolt_whir_oracle_gather<8><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    case 16: binary_jolt_whir_oracle_gather<16><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    case 32: binary_jolt_whir_oracle_gather<32><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    case 64: binary_jolt_whir_oracle_gather<64><<<blocks, THREADS, 0, stream>>>(*leaves, *digests); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_whir_gather() {
  return binary_jolt_preload(
      binary_jolt_whir_digest_gather,
      binary_jolt_whir_oracle_gather<2>,
      binary_jolt_whir_oracle_gather<4>,
      binary_jolt_whir_oracle_gather<8>,
      binary_jolt_whir_oracle_gather<16>,
      binary_jolt_whir_oracle_gather<32>,
      binary_jolt_whir_oracle_gather<64>);
}
