#include "merkle.cuh"
#include "preload.cuh"

using namespace bjc::whir;

constexpr unsigned TAIL_CHILDREN = 64;
constexpr unsigned TAIL_THREADS = TAIL_CHILDREN / 2;

static bool power_of_two(uint64_t n) { return n && !(n & (n - 1)); }

static uint64_t grid_for(uint64_t work, uint64_t tile_size) {
  const uint64_t blocks = (work + tile_size - 1) / tile_size;
  return blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS;
}

static bool known_pad(uint32_t pad) { return pad == bjc::SHA3_PAD || pad == bjc::KECCAK_PAD; }

template <uint8_t PAD>
static int launch_bottom(cudaStream_t stream, const WhirMerkleBottomArgs& args) {
  switch (args.leaf_words) {
    case 2: binary_jolt_whir_merkle_bottom<2, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    case 4: binary_jolt_whir_merkle_bottom<4, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    case 8: binary_jolt_whir_merkle_bottom<8, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    case 16: binary_jolt_whir_merkle_bottom<16, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    case 32: binary_jolt_whir_merkle_bottom<32, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    case 64: binary_jolt_whir_merkle_bottom<64, PAD, KeepWhirRoot><<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{}); break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_merkle_bottom(cudaStream_t stream,
                                                   const WhirMerkleBottomArgs* args) {
  if (args == nullptr) return int(cudaErrorInvalidValue);
  const unsigned words = args->leaf_words;
  if (words < 2 || words > 64 || !power_of_two(words) || !known_pad(args->digest_pad) ||
      args->reserved != 0 ||
      args->codeword == nullptr || args->nodes == nullptr || args->codeword == args->nodes ||
      !power_of_two(args->leaves) || args->nodes_len > UINT64_MAX / (8 * DIGEST_LANES) ||
      args->leaves > (UINT64_MAX / 8) / words || args->nodes_len != 2 * args->leaves - 1 ||
      args->code_len != args->leaves * (words / 2) ||
      args->blocks != grid_for(args->leaves, LEAVES_PER_TILE)) {
    return int(cudaErrorInvalidValue);
  }
  return args->digest_pad == bjc::SHA3_PAD ? launch_bottom<bjc::SHA3_PAD>(stream, *args)
                                           : launch_bottom<bjc::KECCAK_PAD>(stream, *args);
}

// Keep shrinking layers in disjoint parts of one warp's shared memory and
// materialize each parent at its canonical offset for sibling gathers.
template <uint8_t PAD>
__global__ void __launch_bounds__(TAIL_THREADS) binary_jolt_whir_merkle_tail(
    WhirMerkleBandArgs args) {
  __shared__ uint64_t inner[(TAIL_CHILDREN - 2) * DIGEST_LANES];
  unsigned width = unsigned(args.children);
  uint64_t parent = args.nodes_len + 1 - width;
  const uint64_t* layer = args.nodes + (parent - width) * DIGEST_LANES;
  unsigned out = 0;
  while (width > 1) {
    width /= 2;
    if (threadIdx.x < width) {
      uint64_t digest[DIGEST_LANES];
      bjc::sha3_256<2 * DIGEST_LANES, PAD>(layer + 2 * threadIdx.x * DIGEST_LANES, digest);
      store_digest(args.nodes + (parent + threadIdx.x) * DIGEST_LANES, digest);
      if (width > 1) store_digest(inner + (out + threadIdx.x) * DIGEST_LANES, digest);
    }
    if (width == 1) return;
    __syncwarp();
    layer = inner + out * DIGEST_LANES;
    out += width;
    parent += width;
  }
}

template <uint8_t PAD>
static void launch_band(cudaStream_t stream, const WhirMerkleBandArgs& args) {
  if (args.children > 4 && args.children <= TAIL_CHILDREN) {
    binary_jolt_whir_merkle_tail<PAD><<<1, TAIL_THREADS, 0, stream>>>(args);
  } else {
    binary_jolt_whir_merkle_band<PAD, KeepWhirRoot>
        <<<args.blocks, THREADS, 0, stream>>>(args, KeepWhirRoot{});
  }
}

extern "C" int binary_jolt_launch_whir_merkle_band(cudaStream_t stream,
                                                 const WhirMerkleBandArgs* args) {
  if (args == nullptr || args->nodes == nullptr || args->nodes_len > UINT64_MAX / (8 * DIGEST_LANES) ||
      !known_pad(args->digest_pad) ||
      !power_of_two(args->nodes_len + 1) || !power_of_two(args->children) ||
      args->children < 2 || args->children > (args->nodes_len + 1) / 4 ||
      args->blocks != grid_for(args->children == 2 ? 1 : args->children / 4, THREADS)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->digest_pad == bjc::SHA3_PAD) {
    launch_band<bjc::SHA3_PAD>(stream, *args);
  } else {
    launch_band<bjc::KECCAK_PAD>(stream, *args);
  }
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_whir_merkle() {
  return binary_jolt_preload(
      binary_jolt_whir_merkle_bottom<2, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<4, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<8, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<16, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<32, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<64, bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_band<bjc::SHA3_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_tail<bjc::SHA3_PAD>,
      binary_jolt_whir_merkle_bottom<2, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<4, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<8, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<16, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<32, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_bottom<64, bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_band<bjc::KECCAK_PAD, KeepWhirRoot>,
      binary_jolt_whir_merkle_tail<bjc::KECCAK_PAD>);
}
