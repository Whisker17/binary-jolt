#pragma once
#include "launch.cuh"
#include "keccak.cuh"

namespace bjg {

// Byte cursors match LaneKeccak. At absorb_pos == 128 the lanes already include
// the pending permutation, as in EndState.
struct Sponge {
  uint64_t lanes[25];
  uint32_t absorb_pos, squeeze_pos;
};
static_assert(sizeof(Sponge) == 208, "schedule sponge arena layout");

constexpr unsigned kSpongeRate = 128;
static __device__ __forceinline__ uint64_t load_lane(const Sponge& sponge, unsigned lane) {
  return lane < 25 ? sponge.lanes[lane] : 0;
}

static __device__ __forceinline__ uint64_t message_word(const uint64_t* input, uint64_t index) {
  return input[index];
}

static __device__ __forceinline__ uint64_t message_word(const F128* input, uint64_t index) {
  const F128 pair = input[index / 2];
  return index & 1 ? pair.hi : pair.lo;
}

// One warp absorbs any number of little-endian words into the overwrite duplex.
template <typename T>
static __device__ __forceinline__ void sponge_absorb(Sponge& sponge, const T* input,
                                                    uint64_t count) {
  if (count == 0) return;
  const unsigned lane = threadIdx.x & 31;
  unsigned pos = lane_read(lane == 0 ? sponge.absorb_pos : 0, 0);
  if (pos == kSpongeRate) pos = 0;
  uint64_t word = load_lane(sponge, lane);
  uint64_t offset = 0;
  while (count != 0) {
    const unsigned space = (kSpongeRate - pos) / 8;
    const unsigned step = count < space ? unsigned(count) : space;
    const unsigned start = pos / 8;
    if (lane >= start && lane < start + step) word = message_word(input, offset + lane - start);
    offset += step;
    count -= step;
    pos += step * 8;
    if (pos == kSpongeRate) {
      word = permute_sponge(word, lane);
      if (count != 0) pos = 0;
    }
  }
  if (lane < 25) sponge.lanes[lane] = word;
  if (lane == 0) {
    sponge.absorb_pos = pos;
    sponge.squeeze_pos = kSpongeRate;
  }
  __syncwarp();
}

// One warp squeezes one check word or two scalar words.
static __device__ __forceinline__ F128 sponge_squeeze(Sponge& sponge, unsigned words) {
  if (words == 0) return {0, 0};
  const unsigned lane = threadIdx.x & 31;
  unsigned pos = lane_read(lane == 0 ? sponge.squeeze_pos : 0, 0);
  uint64_t word = load_lane(sponge, lane);
  const bool permutes = pos + 8 * words > kSpongeRate;
  const bool normalized = lane_read(lane == 0 ? sponge.absorb_pos : 0, 0) == kSpongeRate;
  F128 result{0, 0};
  for (unsigned i = 0; i < words; ++i) {
    if (pos == kSpongeRate) {
      if (!normalized) word = permute_sponge(word, lane);
      pos = 0;
    }
    const uint64_t next = lane_read(word, pos / 8);
    if (i == 0) result.lo = next;
    else result.hi = next;
    pos += 8;
  }
  if (permutes && !normalized && lane < 25) sponge.lanes[lane] = word;
  if (lane == 0) {
    sponge.absorb_pos = 0;
    sponge.squeeze_pos = pos;
  }
  __syncwarp();
  return result;
}

static __device__ __forceinline__ void sponge_snapshot(const Sponge& sponge, F128* out) {
  const unsigned lane = threadIdx.x & 31;
  if (lane < 13) {
    const uint64_t high = lane == 12
        ? uint64_t(sponge.absorb_pos) | (uint64_t(sponge.squeeze_pos) << 32)
        : sponge.lanes[2 * lane + 1];
    out[lane] = {sponge.lanes[2 * lane], high};
  }
}

}  // namespace bjg
