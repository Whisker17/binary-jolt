#include "../launch.cuh"
#include "validate_pack.cuh"

namespace bjc_continuation {

__global__ void validate_checkpoints_kernel(ValidateArgs a) {
  if (!validate_header(a)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  for (uint64_t i = bjg::global_thread(); i < a.checkpoint_count; i += bjg::grid_stride()) {
    validate_and_convert_one(a, i);
  }
}

__global__ void pack_snapshot_kernel(PackSnapshotArgs a) {
  if (!validate_pack_header(a)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  const uint64_t total = a.ram_words > a.snapshot_words ? a.ram_words : a.snapshot_words;
  uint64_t local_max = 0;
  for (uint64_t i = bjg::global_thread(); i < total; i += bjg::grid_stride()) {
    const uint64_t word = i < a.ram_words ? a.final_ram[i] : 0ull;
    if (i < a.snapshot_words) {
      a.packed_rows[i] = word;
    } else if (word != 0) {
      latch_fail(a.failure_latch, a.failure_bit);
    }
    if (word != 0) {
      const uint64_t extent = i + 1;
      if (extent > local_max) local_max = extent;
    }
  }
  __shared__ uint64_t warp_max[bjg::kWarps];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xffffffffu, local_max, offset);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) warp_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    uint64_t v = lane < bjg::kWarps ? warp_max[lane] : 0ull;
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, v, offset);
      if (other > v) v = other;
    }
    if (lane == 0 && v > 0) {
      atomicMax(reinterpret_cast<unsigned long long*>(a.out_used_words),
                static_cast<unsigned long long>(v));
    }
  }
}

__global__ void check_snapshot_extent_kernel(PackSnapshotArgs a) {
  if (!validate_pack_header(a)) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  const uint64_t used = *a.out_used_words;
  const uint32_t actual_exp = word_exponent_for_extent(used);
  if (used > a.snapshot_words || actual_exp != a.expected_exponent) {
    latch_fail(a.failure_latch, a.failure_bit);
  }
}

__global__ void pack_advice_kernel(AdvicePackArgs a) {
  if (a.framed_bytes == nullptr || a.packed_rows == nullptr || a.byte_length == 0 ||
      a.padded_words < (1ull << kMinSnapshotExponent) ||
      (a.padded_words & (a.padded_words - 1)) != 0 ||
      ((a.byte_length + 7) / 8) > a.padded_words) {
    if (blockIdx.x == 0 && threadIdx.x == 0) latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  for (uint64_t i = bjg::global_thread(); i < a.padded_words; i += bjg::grid_stride()) {
    a.packed_rows[i] = pack_advice_word(a.framed_bytes, a.byte_length, i);
  }
}

}  // namespace bjc_continuation

extern "C" int bjg_c2_validate_checkpoints(const bjc_continuation::ValidateArgs* args, void* stream) {
  if (args == nullptr) return cudaErrorInvalidValue;
  const bjc_continuation::ValidateArgs a = *args;
  const unsigned blocks = bjg::grid_for(a.checkpoint_count == 0 ? 1 : a.checkpoint_count);
  bjc_continuation::validate_checkpoints_kernel<<<blocks, bjg::kBlockThreads, 0, cudaStream_t(stream)>>>(a);
  return cudaGetLastError();
}

extern "C" int bjg_c2_pack_snapshot(const bjc_continuation::PackSnapshotArgs* args, void* stream) {
  if (args == nullptr) return cudaErrorInvalidValue;
  const bjc_continuation::PackSnapshotArgs a = *args;
  const auto s = cudaStream_t(stream);
  if (a.out_used_words != nullptr) {
    const cudaError_t status = cudaMemsetAsync(a.out_used_words, 0, sizeof(uint64_t), s);
    if (status != cudaSuccess) return status;
  }
  const uint64_t total = a.ram_words > a.snapshot_words ? a.ram_words : a.snapshot_words;
  const unsigned blocks = bjg::grid_for(total == 0 ? 1 : total);
  bjc_continuation::pack_snapshot_kernel<<<blocks, bjg::kBlockThreads, 0, s>>>(a);
  const cudaError_t first = cudaGetLastError();
  if (first != cudaSuccess) return first;
  bjc_continuation::check_snapshot_extent_kernel<<<1, 1, 0, s>>>(a);
  return cudaGetLastError();
}

extern "C" int bjg_c2_pack_advice(const bjc_continuation::AdvicePackArgs* args, void* stream) {
  if (args == nullptr) return cudaErrorInvalidValue;
  const bjc_continuation::AdvicePackArgs a = *args;
  const unsigned blocks = bjg::grid_for(a.padded_words == 0 ? 1 : a.padded_words);
  bjc_continuation::pack_advice_kernel<<<blocks, bjg::kBlockThreads, 0, cudaStream_t(stream)>>>(a);
  return cudaGetLastError();
}
