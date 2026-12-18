// The standalone hosted record rounds of `src/device/schedule/hosted_records.rs`.
//
// `meta` is the lowered image's `u32` metadata (`hosted_records/lower.rs`): leaf
// levels (`HostedLevel`), each round's column views (`HostedView`), the product
// terms with their factor lists, each round's fold jobs (`HostedJob`), the
// endpoint columns or the indicator bank, and the indexed levels' bytes. A level
// is a prefix followed by a power-of-two period indexed by the absolute row; an
// indexed prefix reads its lookup through a byte per row.
//
// Every challenge is a device read of the schedule's draw, so a round never
// waits on the host. A round message is `[c0, c2, ..., cd, c1]` of the batching
// coefficient times the member's round polynomial, with zeros past its width.

#include <type_traits>
#include "launch.cuh"
#include "port_limits.cuh"

namespace bjg {
namespace hosted {

constexpr uint32_t kNone = 0xffffffffu;
constexpr unsigned kMaxFactors = 4;
constexpr unsigned kMaxWidth = 16;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kGroup = 8;
constexpr unsigned kLevelWords = 8;
constexpr unsigned kViewWords = 4 + 2 * kMaxFactors;
static_assert(kMaxRounds == 32 && kMaxFactors == 4 && kViewWords == 12);
static_assert(kMaxWidth == 16 && kLevelWords == 8 && kGroup == 8);
// CUDA's `gridDim.y` limit. The fold and indicator kernels stride their grid
// rows over the jobs or groups, so a launch caps its rows here.
constexpr uint32_t kMaxGridRows = 65535;

inline unsigned grid_rows(uint32_t work) {
  return work == 0 ? 1u : (work < kMaxGridRows ? work : kMaxGridRows);
}

// The argument structs mirror `src/device/schedule/hosted_records.rs`.
struct HostedFoldArgs {
  const F128* inputs;
  const uint32_t* meta;
  F128* levels;
  const F128* challenge;
  uint32_t jobs_at, jobs, widest, level_at;
};

struct HostedRoundArgs {
  const F128* inputs;
  const uint32_t* meta;
  const F128* levels;
  F128* partials;
  uint64_t pairs;
  uint32_t level_at, view_at, terms_at, terms, width, blocks;
};

struct HostedReplyArgs {
  const F128* partials;
  const F128* coefficient;
  F128* out;
  uint32_t blocks, width, degree, reserved;
};

struct HostedEndpointArgs {
  const F128* inputs;
  const uint32_t* meta;
  const F128* levels;
  F128* out;
  uint32_t level_at, view_at, columns_at, len;
};

struct HostedIndicatorArgs {
  const uint32_t* meta;
  F128* partials;
  const F128* point[kMaxRounds];
  uint64_t records;
  uint32_t bank_at, words, count, rounds, blocks, groups;
};

struct HostedCollectArgs {
  const F128* partials;
  F128* out;
  uint32_t blocks, first, len, reserved;
};

static_assert(sizeof(HostedFoldArgs) == 48);
static_assert(sizeof(HostedRoundArgs) == 64);
static_assert(sizeof(HostedReplyArgs) == 40);
static_assert(sizeof(HostedEndpointArgs) == 48);
static_assert(sizeof(HostedIndicatorArgs) == 35 * 8 + 24);
static_assert(sizeof(HostedCollectArgs) == 32);

// The tables a level read needs.
struct Image {
  const F128* inputs;
  const uint32_t* meta;
  const F128* levels;
  uint32_t level_at;
};

// Row `row` of level `level`: `[store, prefix, len, period, period_mask,
// lookup, indices, 0]`, where store 0 is the inputs and 1 the folded levels.
__device__ __forceinline__ F128 level_at(const Image& image, uint32_t level, uint64_t row) {
  const uint32_t* w = image.meta + image.level_at + kLevelWords * level;
  const F128* base = w[0] == 0 ? image.inputs : image.levels;
  if (row < w[2]) {
    if (w[5] != kNone) {
      const uint8_t index = reinterpret_cast<const uint8_t*>(image.meta)[w[6] + row];
      return image.inputs[w[5] + index];
    }
    return base[w[1] + row];
  }
  return base[w[3] + (row & w[4])];
}

// The column-local index of pair coordinate `x`: the bits at the view's
// varying positions, contiguous (`shift | count << 16`) or gathered.
__device__ __forceinline__ uint64_t gather(const uint32_t* view, uint64_t x) {
  if (view[2] != kNone) {
    const uint32_t shift = view[2] & 0xffff, count = view[2] >> 16;
    return (x >> shift) & ((uint64_t(1) << count) - 1);
  }
  uint64_t mask = uint64_t(view[0]) | uint64_t(view[1]) << 32, local = 0;
  for (unsigned k = 0; mask != 0; ++k, mask &= mask - 1) local |= ((x >> (__ffsll(mask) - 1)) & 1) << k;
  return local;
}

// The column of `view` at pair coordinate `x`: the product of its tensor factors,
// each `[level, low | bits << 16]` reading its own bits of the local index.
__device__ __forceinline__ F128 column_at(const Image& image, const uint32_t* view, uint64_t x,
                                          F128Mul mul) {
  const uint64_t local = gather(view, x);
  F128 value{1, 0};
  for (uint32_t k = 0; k < view[3] && k < kMaxFactors; ++k) {
    const uint32_t shape = view[5 + 2 * k];
    const uint64_t row = (local >> (shape & 0xffff)) & ((uint64_t(1) << (shape >> 16)) - 1);
    const F128 factor = level_at(image, view[4 + 2 * k], row);
    value = k == 0 ? factor : mul(value, factor);
  }
  return value;
}

__device__ __forceinline__ F128 fold_pair(F128 low, F128 high, F128 r, F128Mul mul) {
  return f128_add(low, mul(r, f128_add(low, high)));
}

// Each job `[src, dst, prefix, period]` of the range writes level `dst`: its
// prefix folds rows of `src` pairwise, reading `src`'s period past its prefix,
// and its period is `src`'s when that has one field and folds it otherwise.
// Grid rows stride over the jobs.
__global__ void fold_kernel(HostedFoldArgs a, F128Mul mul) {
  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  const F128 r = *a.challenge;
  for (uint32_t j = blockIdx.y; j < a.jobs; j += gridDim.y) {
    const uint32_t* job = a.meta + a.jobs_at + uint64_t(4) * j;
    const uint32_t* src = a.meta + a.level_at + uint64_t(kLevelWords) * job[0];
    const uint32_t* dst = a.meta + a.level_at + uint64_t(kLevelWords) * job[1];
    const uint64_t prefix = job[2], period = job[3];
    for (uint64_t i = global_thread(); i < prefix + period; i += grid_stride()) {
      if (i < prefix) {
        a.levels[dst[1] + i] =
            fold_pair(level_at(image, job[0], 2 * i), level_at(image, job[0], 2 * i + 1), r, mul);
      } else {
        const uint64_t p = i - prefix;
        const F128* base = src[0] == 0 ? a.inputs : a.levels;
        const F128* from = base + src[3];
        a.levels[dst[3] + p] = src[4] == 0 ? from[0] : fold_pair(from[2 * p], from[2 * p + 1], r, mul);
      }
    }
  }
}

// Sums every term's product of linear factors `lo + (lo + hi) X` over the pairs
// into one `W`-coefficient partial per block, at stride `kMaxWidth`.
template <int W>
__global__ void __launch_bounds__(kBlockThreads, 1) round_kernel(HostedRoundArgs a, F128Mul mul) {
  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  const uint32_t* views = a.meta + a.view_at;
  F128 acc[W];
#pragma unroll
  for (int k = 0; k < W; ++k) acc[k] = {0, 0};
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    for (uint32_t t = 0; t < a.terms; ++t) {
      const uint32_t* term = a.meta + a.terms_at + 4 * t;
      F128 p[W];
      p[0] = a.inputs[term[0]];
#pragma unroll
      for (int k = 1; k < W; ++k) p[k] = {0, 0};
      int degree = 0;
      for (uint32_t f = 0; f < term[2]; ++f) {
        const uint32_t* view = views + kViewWords * a.meta[term[1] + f];
        const F128 lo = column_at(image, view, 2 * i, mul);
        if ((view[0] & 1) == 0) {
#pragma unroll
          for (int k = 0; k < W; ++k)
            if (k <= degree) p[k] = mul(p[k], lo);
          continue;
        }
        const F128 d = f128_add(lo, column_at(image, view, 2 * i + 1, mul));
#pragma unroll
        for (int k = W - 1; k >= 1; --k)
          if (k <= degree + 1) p[k] = f128_add(mul(p[k], lo), mul(p[k - 1], d));
        p[0] = mul(p[0], lo);
        ++degree;
      }
#pragma unroll
      for (int k = 0; k < W; ++k) acc[k] = f128_add(acc[k], p[k]);
    }
  }
  block_reduce<W>(acc);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < W; ++k)
      if (k < int(a.width)) a.partials[uint64_t(blockIdx.x) * kMaxWidth + k] = acc[k];
  }
}

// One block: sums the partials and writes the weighted wire message.
__global__ void reply_kernel(HostedReplyArgs a, F128Mul mul) {
  __shared__ F128 sums[kMaxWidth][kBlockThreads / kMaxWidth];
  __shared__ F128 c[kMaxWidth];
  const unsigned k = threadIdx.x % kMaxWidth, lane = threadIdx.x / kMaxWidth;
  F128 s{0, 0};
  if (k < a.width)
    for (uint32_t b = lane; b < a.blocks; b += kBlockThreads / kMaxWidth)
      s = f128_add(s, a.partials[uint64_t(b) * kMaxWidth + k]);
  sums[k][lane] = s;
  __syncthreads();
  if (threadIdx.x < kMaxWidth) {
    F128 total{0, 0};
    for (unsigned l = 0; l < kBlockThreads / kMaxWidth; ++l) total = f128_add(total, sums[threadIdx.x][l]);
    c[threadIdx.x] = total;
  }
  __syncthreads();
  const F128 coefficient = *a.coefficient;
  for (uint32_t j = threadIdx.x; j <= a.degree; j += blockDim.x) {
    const uint32_t from = j == 0 ? 0 : (j == a.degree ? 1 : j + 1);
    a.out[j] = from < a.width ? mul(c[from], coefficient) : F128{0, 0};
  }
}

// The listed columns at row 0 once every round is bound.
__global__ void endpoint_kernel(HostedEndpointArgs a, F128Mul mul) {
  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  for (uint32_t i = threadIdx.x; i < a.len; i += blockDim.x) {
    const uint32_t* view = a.meta + a.view_at + kViewWords * a.meta[a.columns_at + i];
    a.out[i] = column_at(image, view, 0, mul);
  }
}

// Each group sums `eq(point, r)` over the records whose bank bits set each of
// its eight indicators, one partial per block and indicator. Grid rows stride
// over the groups; the loop is uniform per block, so every thread reaches each
// group's block reduction.
__global__ void __launch_bounds__(kBlockThreads) indicator_kernel(HostedIndicatorArgs a, F128Mul mul) {
  __shared__ F128 point[kMaxRounds];
#pragma unroll
  for (unsigned k = 0; k < kMaxRounds; ++k)
    if (threadIdx.x == k && k < a.rounds) point[k] = *a.point[k];
  __syncthreads();
  const uint64_t* bank = reinterpret_cast<const uint64_t*>(a.meta + a.bank_at);
  for (uint32_t group = blockIdx.y; group < a.groups; group += gridDim.y) {
    F128 acc[kGroup];
#pragma unroll
    for (unsigned k = 0; k < kGroup; ++k) acc[k] = {0, 0};
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      const uint64_t word = bank[r * a.words + group / kGroup];
      const unsigned bits = unsigned(word >> (kGroup * (group % kGroup))) & 0xff;
      if (bits == 0) continue;
      F128 weight{1, 0};
      for (uint32_t k = 0; k < a.rounds; ++k) {
        const F128 x = point[k];
        weight = mul(weight, (r >> k) & 1 ? x : F128{x.lo ^ 1, x.hi});
      }
#pragma unroll
      for (unsigned k = 0; k < kGroup; ++k)
        if ((bits >> k) & 1 && uint64_t(group) * kGroup + k < a.count) acc[k] = f128_add(acc[k], weight);
    }
    block_reduce<kGroup>(acc);
    if (threadIdx.x == 0) {
#pragma unroll
      for (unsigned k = 0; k < kGroup; ++k)
        a.partials[(uint64_t(group) * a.blocks + blockIdx.x) * kGroup + k] = acc[k];
    }
  }
}

// One block: indicator `first + i` sums its group's block partials into `out[i]`.
__global__ void collect_kernel(HostedCollectArgs a) {
  for (uint32_t i = threadIdx.x; i < a.len; i += blockDim.x) {
    const uint64_t c = uint64_t(a.first) + i, group = c / kGroup;
    F128 s{0, 0};
    for (uint32_t b = 0; b < a.blocks; ++b)
      s = f128_add(s, a.partials[(uint64_t(group) * a.blocks + b) * kGroup + c % kGroup]);
    a.out[i] = s;
  }
}

// Checked stride-32 port reply reduction (256 threads/block, paired with
// `cuda/device/hosted_records/compact_ports.cu`). The 16-wide generic path above is unchanged.
constexpr unsigned kPortStride = bjc::compact_ports::kCompactPortStride;
constexpr unsigned kPortLanes = kBlockThreads / kPortStride;

static_assert(kBlockThreads == 256);
static_assert(kPortLanes == 8);

struct HostedPortReplyArgs {
  const F128* partials;
  const F128* interpolation;
  const F128* coefficient;
  F128* out;
  F128* claim_poly;
  const F128* prev_challenge;
  uint32_t blocks, width, degree, prev_width;
  uint32_t skip_sample_one, reserved;
};

static_assert(sizeof(HostedPortReplyArgs) == 72);

// Reduces stride-32 sample partials, optionally reconstructs `p(1) = claim ^ p(0)` from the
// running unscaled member polynomial, interpolates in the polynomial basis, scales by the
// batching coefficient, and writes the scheduled wire order `[c0, c2..cd, c1]`.
__global__ void __launch_bounds__(kBlockThreads)
    port_reply_kernel(HostedPortReplyArgs a, F128Mul mul) {
  __shared__ F128 sums[kPortStride][kPortLanes];
  __shared__ F128 raw[kPortStride];
  __shared__ F128 samples[kPortStride];
  __shared__ F128 claim_shared;
  const unsigned k = threadIdx.x & (kPortStride - 1);
  const unsigned lane = threadIdx.x >> 5;
  const uint32_t eval_width = (a.skip_sample_one != 0u && a.width >= 2u) ? (a.width - 1u) : a.width;
  F128 s{0, 0};
  if (k < eval_width) {
    for (uint32_t b = lane; b < a.blocks; b += kPortLanes)
      s = f128_add(s, a.partials[uint64_t(b) * kPortStride + k]);
  }
  sums[k][lane] = s;
  __syncthreads();
  if (threadIdx.x < kPortStride) {
    F128 total{0, 0};
#pragma unroll
    for (unsigned l = 0; l < kPortLanes; ++l) total = f128_add(total, sums[threadIdx.x][l]);
    raw[threadIdx.x] = total;
  }
  if (a.skip_sample_one != 0u && threadIdx.x == 0u) {
    F128 claim = a.claim_poly[0];
    if (a.prev_challenge != nullptr) {
      const F128 r = *a.prev_challenge;
      claim = a.claim_poly[a.prev_width - 1u];
      for (uint32_t idx = a.prev_width - 1u; idx > 0u; --idx) {
        claim = f128_add(mul(claim, r), a.claim_poly[idx - 1u]);
      }
    }
    claim_shared = claim;
  }
  __syncthreads();
  if (threadIdx.x < kPortStride) {
    if (a.skip_sample_one != 0u && a.width >= 2u) {
      if (threadIdx.x == 0u) {
        samples[0] = raw[0];
      } else if (threadIdx.x == 1u) {
        samples[1] = f128_add(claim_shared, raw[0]);
      } else if (threadIdx.x < a.width) {
        samples[threadIdx.x] = raw[threadIdx.x - 1u];
      } else {
        samples[threadIdx.x] = {0, 0};
      }
    } else {
      samples[threadIdx.x] = raw[threadIdx.x];
    }
  }
  __syncthreads();
  const F128 coefficient = *a.coefficient;
  for (uint32_t j = threadIdx.x; j <= a.degree; j += blockDim.x) {
    const uint32_t from = j == 0 ? 0 : (j == a.degree ? 1 : j + 1);
    F128 unscaled{0, 0};
    if (from < a.width) {
      for (uint32_t i = 0; i < a.width; ++i)
        unscaled = f128_add(unscaled, mul(samples[i], a.interpolation[i * kPortStride + from]));
    }
    if (a.skip_sample_one != 0u) {
      a.claim_poly[from] = unscaled;
    }
    a.out[j] = (from < a.width) ? mul(unscaled, coefficient) : F128{0, 0};
  }
}

}  // namespace hosted
}  // namespace bjg

using namespace bjg;
using namespace bjg::hosted;

extern "C" int bjg_hosted_records_fold(const HostedFoldArgs* a, void* stream) {
  const dim3 grid(grid_for(a->widest), grid_rows(a->jobs));
  fold_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_round(const HostedRoundArgs* a, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (a->width <= 4) {
    round_kernel<4><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  } else if (a->width <= 8) {
    round_kernel<8><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  } else if (a->width <= kMaxWidth) {
    round_kernel<16><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_reply(const HostedReplyArgs* a, void* stream) {
  reply_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_endpoint(const HostedEndpointArgs* a, void* stream) {
  endpoint_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_indicators(const HostedIndicatorArgs* a, void* stream) {
  const dim3 grid(a->blocks, grid_rows(a->groups));
  indicator_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_collect(const HostedCollectArgs* a, void* stream) {
  collect_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int bjg_hosted_ports_reply(const HostedPortReplyArgs* a, void* stream) {
  if (a == nullptr || a->width == 0 || a->width > kPortStride || a->degree >= kPortStride ||
      a->width > a->degree + 1 || a->blocks == 0 || a->partials == nullptr ||
      a->interpolation == nullptr || a->coefficient == nullptr || a->out == nullptr ||
      a->skip_sample_one > 1u ||
      (a->skip_sample_one != 0u &&
       (a->claim_poly == nullptr ||
        (a->prev_challenge != nullptr && (a->prev_width == 0u || a->prev_width > kPortStride))))) {
    return cudaErrorInvalidValue;
  }
  port_reply_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}
