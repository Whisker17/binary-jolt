// Dense WHIR arithmetic, commit sample answers and later-level sample weights.

#include "open.cuh"

struct WhirOpeningArgs {
  uint64_t banks[6];
  uint64_t offsets[6];
  uint64_t len;
  uint64_t low_len;
  uint64_t high_len;
  uint32_t blocks;
  uint32_t reserved;
};
static_assert(sizeof(WhirOpeningArgs) == 16 * 8, "WhirOpeningArgs layout");

template <class T>
__device__ __forceinline__ T* bank(const WhirOpeningArgs& args, unsigned slot) {
  return reinterpret_cast<T*>(args.banks[slot] + args.offsets[slot] * 8);
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_dense_fold(WhirOpeningArgs args) {
  const F128 challenge = bank<const F128>(args, 4)[0];
  const F128* src0 = bank<const F128>(args, 0);
  const F128* src1 = bank<const F128>(args, 1);
  F128* dst0 = bank<F128>(args, 2);
  F128* dst1 = bank<F128>(args, 3);
  const bool s0_16 = element_aligned(src0), s0_32 = sector_aligned(src0);
  const bool s1_16 = element_aligned(src1), s1_32 = sector_aligned(src1);
  const bool d0_16 = element_aligned(dst0), d1_16 = element_aligned(dst1);
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.len / 2; i += step) {
    F128 p0[2], p1[2];
    if (s0_16) {
      affine_load_pair(src0 + 2 * i, s0_32, p0);
    } else {
      p0[0] = src0[2 * i];
      p0[1] = src0[2 * i + 1];
    }
    if (s1_16) {
      affine_load_pair(src1 + 2 * i, s1_32, p1);
    } else {
      p1[0] = src1[2 * i];
      p1[1] = src1[2 * i + 1];
    }
    const F128 f0 = f128_add(p0[0], f128_mul(challenge, f128_add(p0[0], p0[1])));
    const F128 f1 = f128_add(p1[0], f128_mul(challenge, f128_add(p1[0], p1[1])));
    if (d0_16) affine_store(dst0 + i, f0);
    else dst0[i] = f0;
    if (d1_16) affine_store(dst1 + i, f1);
    else dst1[i] = f1;
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_dense_fold_coefficients(WhirOpeningArgs args) {
  const F128 challenge = bank<const F128>(args, 4)[0];
  const F128* src[2] = {bank<const F128>(args, 0), bank<const F128>(args, 1)};
  F128* dst[2] = {bank<F128>(args, 2), bank<F128>(args, 3)};
  const bool src_16[2] = {element_aligned(src[0]), element_aligned(src[1])};
  const bool src_32[2] = {sector_aligned(src[0]), sector_aligned(src[1])};
  const bool dst_16[2] = {element_aligned(dst[0]), element_aligned(dst[1])};
  const bool dst_32[2] = {sector_aligned(dst[0]), sector_aligned(dst[1])};
  F128Accumulator sums[2];
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.len / 4; i += step) {
    F128 folded[2][2];
#pragma unroll
    for (unsigned lane = 0; lane < 2; ++lane) {
#pragma unroll
      for (unsigned pair = 0; pair < 2; ++pair) {
        F128 p[2];
        if (src_16[lane]) {
          affine_load_pair(src[lane] + 4 * i + 2 * pair, src_32[lane], p);
        } else {
          p[0] = src[lane][4 * i + 2 * pair];
          p[1] = src[lane][4 * i + 2 * pair + 1];
        }
        folded[lane][pair] = f128_add(p[0], f128_mul(challenge, f128_add(p[0], p[1])));
      }
      if (dst_16[lane]) {
        affine_store_pair(dst[lane] + 2 * i, dst_32[lane], folded[lane]);
      } else {
        dst[lane][2 * i] = folded[lane][0];
        dst[lane][2 * i + 1] = folded[lane][1];
      }
    }
    sums[0].add(folded[0][0], folded[1][0]);
    sums[1].add(f128_add(folded[0][0], folded[0][1]),
                f128_add(folded[1][0], folded[1][1]));
  }
  F128 values[2] = {sums[0].reduce(), sums[1].reduce()};
  bjc::block_reduce<2>(values, bank<F128>(args, 5) + 2 * blockIdx.x);
}

struct ScalarWeights {
  const F128* values;
  const bool aligned16;
  const bool aligned32;

  __device__ explicit ScalarWeights(const F128* ptr)
      : values(ptr), aligned16(element_aligned(ptr)), aligned32(sector_aligned(ptr)) {}

  __device__ __forceinline__ void pair(uint64_t i, F128 (&weight)[2]) const {
    if (aligned16) {
      affine_load_pair(values + 2 * i, aligned32, weight);
    } else {
      weight[0] = values[2 * i];
      weight[1] = values[2 * i + 1];
    }
  }
};

template <class Weights>
__device__ __forceinline__ void scalar_coefficients(const WhirOpeningArgs& args,
                                                    const Weights& weights) {
  const F128* message = bank<const F128>(args, 0);
  const bool msg16 = element_aligned(message), msg32 = sector_aligned(message);
  F128Accumulator sums[2];
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.len / 2; i += step) {
    F128 m[2];
    if (msg16) {
      affine_load_pair(message + 2 * i, msg32, m);
    } else {
      m[0] = message[2 * i];
      m[1] = message[2 * i + 1];
    }
    F128 weight[2];
    weights.pair(i, weight);
    sums[0].add(m[0], weight[0]);
    sums[1].add(f128_add(m[0], m[1]), f128_add(weight[0], weight[1]));
  }
  F128 values[2] = {sums[0].reduce(), sums[1].reduce()};
  bjc::block_reduce<2>(values, bank<F128>(args, 2) + 2 * blockIdx.x);
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_coefficients(WhirOpeningArgs args) {
  scalar_coefficients(args, ScalarWeights(bank<const F128>(args, 1)));
}

template <unsigned POINTS>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_scalar_bridge_coefficients(
    WhirOpeningArgs args, WhirBridgeArgs bridge) {
  __shared__ typename BridgeWeights<POINTS>::Subsets subsets;
  scalar_coefficients(args, BridgeWeights<POINTS>(bridge, subsets));
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_reduce(WhirOpeningArgs args) {
  const F128* partials = bank<const F128>(args, 0);
  F128 values[2] = {{0, 0}, {0, 0}};
  for (uint64_t i = threadIdx.x; i < args.len; i += THREADS) {
    values[0] = f128_add(values[0], partials[2 * i]);
    values[1] = f128_add(values[1], partials[2 * i + 1]);
  }
  bjc::block_reduce<2>(values, bank<F128>(args, 1));
}

static bool opening_banks(const WhirOpeningArgs* args, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    if (!args->banks[i]) return false;
    for (unsigned j = 0; j < i; ++j) {
      if (args->banks[i] == args->banks[j]) return false;
    }
  }
  return true;
}

static bool scalar_input(const WhirOpeningArgs* args) {
  return args && opening_banks(args, 3) && args->len >= 2 && power_of_two(args->len) &&
         args->blocks == grid_for(args->len / 2);
}

extern "C" int binary_jolt_launch_whir_dense_fold(cudaStream_t stream, const WhirOpeningArgs* args) {
  if (!opening_banks(args, 5) || args->len < 2 || !power_of_two(args->len) ||
      args->blocks != grid_for(args->len / 2)) return int(cudaErrorInvalidValue);
  binary_jolt_whir_dense_fold<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_whir_dense_fold_coefficients(cudaStream_t stream, const WhirOpeningArgs* args) {
  if (!opening_banks(args, 6) || args->len < 4 || !power_of_two(args->len) ||
      args->blocks != grid_for(args->len / 4)) return int(cudaErrorInvalidValue);
  binary_jolt_whir_dense_fold_coefficients<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_whir_coefficients(cudaStream_t stream, const WhirOpeningArgs* args) {
  if (!scalar_input(args)) return int(cudaErrorInvalidValue);
  binary_jolt_whir_coefficients<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_launch_whir_reduce(cudaStream_t stream, const WhirOpeningArgs* args) {
  if (!opening_banks(args, 2) || !args->len || args->len > MAX_BLOCKS || args->blocks != 1)
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_reduce<<<1, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_whir_scalar_bridge_coefficients(
    cudaStream_t stream, const WhirOpeningArgs* args, const WhirBridgeArgs* bridge) {
  if (!scalar_input(args) || !bridge_input(bridge) || args->len / 2 != bridge->pairs ||
      args->offsets[1] > (UINT64_MAX - args->banks[1]) / 8 ||
      args->banks[1] + args->offsets[1] * 8 != reinterpret_cast<uintptr_t>(bridge->weight))
    return int(cudaErrorInvalidValue);
  if (bridge->point_stride) {
    binary_jolt_whir_scalar_bridge_coefficients<2><<<args->blocks, THREADS, 0, stream>>>(*args, *bridge);
  } else {
    binary_jolt_whir_scalar_bridge_coefficients<1><<<args->blocks, THREADS, 0, stream>>>(*args, *bridge);
  }
  return int(cudaGetLastError());
}

// Per point, block zero builds the paired Φ columns and the remaining
// blocks expand the split equality tables, including the final face bit.
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_bridge_tables(
    const F128* inputs, F128* tables, unsigned log_rows) {
  const unsigned low_bits = log_rows / 2, high_bits = log_rows - low_bits;
  const unsigned low = 1u << low_bits, high = 1u << high_bits;
  const F128* input = inputs + blockIdx.y * (log_rows + 3);
  F128* output = tables + blockIdx.y * (256 + low + high);
  const unsigned i = threadIdx.x;
  if (!blockIdx.x) {
    __shared__ F128 powers[128];
    if (i < 128) {
      F128 factor = input[0], power = input[1];
#pragma unroll
      for (unsigned bit = 0; bit < 7; ++bit) {
        if ((i >> bit) & 1) power = f128_mul(power, factor);
        factor = f128_mul(factor, factor);
      }
      powers[i] = power;
    }
    __syncthreads();
    if (i < 128) {
      const uint64_t mask = uint64_t(1) << (i & 63);
      const F128 basis = {i < 64 ? mask : 0, i < 64 ? 0 : mask};
      const F128 rx = f128_mul(input[2], basis);
      F128 second = {0, 0};
      for (unsigned j = 0; j < 128; ++j) {
        const uint64_t limb = j < 64 ? rx.lo : rx.hi;
        if ((limb >> (j & 63)) & 1) second = f128_add(second, powers[j]);
      }
      output[2 * i] = powers[i];
      output[2 * i + 1] = second;
    }
    return;
  }
  const unsigned index = (blockIdx.x - 1) * THREADS + i;
  if (index >= low + high) return;
  const bool upper = index >= low;
  const unsigned value = upper ? index - low : index;
  const unsigned bits = upper ? high_bits : low_bits;
  const F128* point = input + 3 + (upper ? low_bits : 0);
  F128 eq = {1, 0};
  for (unsigned j = 0; j < bits; ++j) {
    F128 factor = point[j];
    factor.lo ^= 1 ^ ((value >> j) & 1);
    eq = j ? f128_mul(eq, factor) : factor;
  }
  output[256 + index] = eq;
}

extern "C" int binary_jolt_launch_whir_bridge_tables(cudaStream_t stream, uint64_t inputs,
                                                    uint64_t tables, uint32_t log_rows,
                                                    uint32_t points) {
  if (!inputs || !tables || inputs == tables || !log_rows || log_rows > 32 ||
      !points || points > 2) return int(cudaErrorInvalidValue);
  const unsigned entries = (1u << (log_rows / 2)) + (1u << ((log_rows + 1) / 2));
  const dim3 grid(1 + (entries + THREADS - 1) / THREADS, points);
  binary_jolt_whir_bridge_tables<<<grid, THREADS, 0, stream>>>(
      reinterpret_cast<const F128*>(inputs), reinterpret_cast<F128*>(tables), log_rows);
  return int(cudaGetLastError());
}

struct WhirExpandSampleArgs {
  const F128* factors;
  F128* high_tables;
  uint64_t lower;
  uint64_t upper;
  uint32_t samples;
  uint32_t blocks;
};
static_assert(sizeof(WhirExpandSampleArgs) == 5 * 8, "WhirExpandSampleArgs layout");

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_expand_samples(WhirExpandSampleArgs args) {
  const uint64_t size = args.lower * args.upper;
  const unsigned low_bits = trailing_zeros(args.lower), bits = trailing_zeros(size);
  const F128* upper = args.factors + args.samples * args.lower;
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < args.samples * size;
       i += step) {
    const uint64_t sample = i >> bits;
    const uint64_t lo = i & (args.lower - 1), hi = (i & (size - 1)) >> low_bits;
    args.high_tables[i] = f128_mul(args.factors[sample * args.lower + lo],
                                  upper[sample * args.upper + hi]);
  }
}

extern "C" int binary_jolt_launch_whir_expand_samples(cudaStream_t stream,
                                                       const WhirExpandSampleArgs* args) {
  if (!args || !args->factors || !args->high_tables || !power_of_two(args->lower) ||
      !power_of_two(args->upper) || args->upper < 2 ||
      args->lower > UINT64_MAX / args->upper / SAMPLES ||
      !args->samples || args->samples > SAMPLES ||
      args->blocks != grid_for(args->samples * args->lower * args->upper)) {
    return int(cudaErrorInvalidValue);
  }
  binary_jolt_whir_expand_samples<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

template <unsigned POINTS>
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_bridge_weight(WhirBridgeArgs args) {
  __shared__ typename BridgeWeights<POINTS>::Subsets subsets;
  const BridgeWeights<POINTS> weights(args, subsets);
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < args.pairs; k += step) {
    F128 pair[2];
    weights.pair(k, pair);
  }
}

extern "C" int binary_jolt_launch_whir_bridge_weight(cudaStream_t stream,
                                                     const WhirBridgeArgs* args) {
  if (!bridge_input(args)) return int(cudaErrorInvalidValue);
  if (args->point_stride) {
    binary_jolt_whir_bridge_weight<2><<<args->blocks, THREADS, 0, stream>>>(*args);
  } else {
    binary_jolt_whir_bridge_weight<1><<<args->blocks, THREADS, 0, stream>>>(*args);
  }
  return int(cudaGetLastError());
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_sample_weight(WhirSampleWeightArgs args) {
  const SampleWeights weights(args);
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < args.len; t += step)
    weights.update(t);
}

extern "C" int binary_jolt_launch_whir_sample_weight(cudaStream_t stream,
                                                     const WhirSampleWeightArgs* args) {
  if (!sample_weight_input(args)) return int(cudaErrorInvalidValue);
  binary_jolt_whir_sample_weight<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

// Univariate out-of-domain samples of a Johnson level (`docs/book/src/02-commitment.md`),
// as `binary-jolt-pcs/src/sample.rs` splits them: `banks[1]` holds the low tables
// L_0, L_1 of `low_len` entries, then the high tables H_0, H_1 of `high_len`, and
// X_t(z_s) = L_s[t mod low_len]·H_s[t / low_len]. A thread's indices are its
// thread index modulo THREADS, a multiple of `low_len`, so its low entry is fixed:
// L multiplies the thread's sums once, and each value costs one product per sample.

// Per-block sums of ĝ(z_s) = Σ_t g[t]·X_t(z_s) for both samples, in one pass over g.
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_sample_answers(WhirOpeningArgs args) {
  const F128* message = bank<const F128>(args, 0);
  const F128* low = bank<const F128>(args, 1);
  const F128* high = low + SAMPLES * args.low_len;
  const bool msg16 = element_aligned(message);
  const unsigned log_low = trailing_zeros(args.low_len);
  F128Accumulator sums[SAMPLES];
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < args.len; t += step) {
    const F128 g = msg16 ? affine_load(message + t) : message[t];
    const uint64_t h = t >> log_low;
#pragma unroll
    for (unsigned s = 0; s < SAMPLES; ++s) sums[s].add(g, high[s * args.high_len + h]);
  }
  const uint64_t l = threadIdx.x & (args.low_len - 1);
  F128 values[SAMPLES];
#pragma unroll
  for (unsigned s = 0; s < SAMPLES; ++s)
    values[s] = f128_mul(sums[s].reduce(), low[s * args.low_len + l]);
  bjc::block_reduce<SAMPLES>(values, bank<F128>(args, 2) + SAMPLES * uint64_t(blockIdx.x));
}

static bool sample_shape(const WhirOpeningArgs* args, unsigned banks) {
  return args != nullptr && opening_banks(args, banks) && power_of_two(args->low_len) &&
         args->low_len <= THREADS && power_of_two(args->high_len) &&
         args->high_len <= UINT64_MAX / args->low_len &&
         args->len == args->low_len * args->high_len && args->blocks == grid_for(args->len);
}

extern "C" int binary_jolt_launch_whir_sample_answers(cudaStream_t stream,
                                                      const WhirOpeningArgs* args) {
  if (!sample_shape(args, 3)) return int(cudaErrorInvalidValue);
  binary_jolt_whir_sample_answers<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
// Level-zero leaf regeneration for the folded arena (`src/device/whir.rs`): leaf
// `x` of a 32-lane code is `Σ_w m[32w + j]·Π_{l ∈ bits(w)} Ŵ_l(x)` for lane `j`,
// the definition `binary_jolt_verifier::whir::code::encode_by_definition` uses,
// with `Ŵ_0(x) = x` and `Ŵ_{l+1} = κ_l·(Ŵ_l^2 + Ŵ_l)`.
//
// In the direct sum, a block covers 32 queries and one slab of high position bits.
// Warp `v` holds queries `4v..4v+3` of the group, and thread lane `j` sums lane
// `j` of every message row in the slab. Every warp of a block reads the same
// rows, so the rows come from DRAM once per group rather than once per query,
// and blocks of one slab are adjacent in launch order so the groups share them
// through L2. Each row index `w = (high, b, a)` splits into the low 4 bits `a`,
// the next `min(c, 8) - 4` bits `b` and the remaining high bits; the basis
// product factors into three tabulated subset products (`a`, `b`, and the low
// 4 bits of `high`) times the product over the upper high bits, which changes
// once per 16 high values. The two inner sums stay unreduced. Slabs XOR their
// lane sums into the zeroed leaves, so they add in any order.
struct WhirRegenerateArgs {
  const F128* message;
  F128* tables;
  uint64_t table_bytes;
  const F128* steps;
  const uint64_t* positions;
  uint64_t* leaves;
  uint64_t domain;
  uint32_t log_positions;
  uint32_t queries;
  uint32_t slabs;
  uint32_t blocks;
};
static_assert(sizeof(WhirRegenerateArgs) == 9 * 8, "WhirRegenerateArgs layout");

constexpr unsigned REGENERATE_LANES = 32;
constexpr unsigned REGENERATE_WARPS = THREADS / REGENERATE_LANES;
constexpr unsigned REGENERATE_PER_WARP = 4;
constexpr unsigned REGENERATE_GROUP = REGENERATE_WARPS * REGENERATE_PER_WARP;
constexpr unsigned REGENERATE_LOW = 8;
constexpr unsigned REGENERATE_SPLIT = 4;
constexpr unsigned REGENERATE_TABLE = 1u << REGENERATE_SPLIT;
constexpr unsigned REGENERATE_MAX_LOG = 33;

// The product of `coordinates[first + b]` over the set bits `b` of `bits`; one
// for no bits. The first factor is copied rather than multiplied by one: ptxas
// 13.4 miscompiles `clmad` with a constant operand on sm_120 (see `build.rs`),
// so no product in this kernel takes a compile-time constant.
__device__ __forceinline__ F128 regenerate_subset(const F128* coordinates, uint64_t bits,
                                                  unsigned first) {
  F128 product = {1, 0};
  bool empty = true;
  for (unsigned b = 0; bits != 0; ++b, bits >>= 1) {
    if (!(bits & 1)) continue;
    product = empty ? coordinates[first + b] : f128_mul(product, coordinates[first + b]);
    empty = false;
  }
  return product;
}

__device__ __forceinline__ F128 regenerate_load(const F128* at) {
  const ulonglong2 value = __ldg(reinterpret_cast<const ulonglong2*>(at));
  return {value.x, value.y};
}

__device__ __forceinline__ F128 next_coordinate(F128 w, F128 step) {
  return f128_mul(step, f128_add(f128_mul(w, w), w));
}

__device__ __forceinline__ void add_leaf(uint64_t* leaves, unsigned query, unsigned lane,
                                         F128 value) {
  auto* leaf = reinterpret_cast<unsigned long long*>(leaves) +
               2 * (uint64_t(query) * REGENERATE_LANES + lane);
  atomicXor(leaf, (unsigned long long)value.lo);
  atomicXor(leaf + 1, (unsigned long long)value.hi);
}

// At rate 1/2 each stripe has two cosets. Share its upper NTT layers across
// queries, then evaluate only the requested rows against the low coordinates.
constexpr unsigned TOP_BITS = 8;
constexpr unsigned TOP_ROWS = 1u << TOP_BITS;
constexpr unsigned TOP_TWIDDLES = 2 * (TOP_ROWS - 1);
constexpr unsigned STRIPE = 8;
static_assert(REGENERATE_LANES % STRIPE == 0 && (TOP_ROWS / 2 * STRIPE) % THREADS == 0);

__global__ void binary_jolt_whir_query_tables(WhirRegenerateArgs args) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < TOP_TWIDDLES) {
    // Heap node n has floor(log2(n)) fixed row bits above its butterfly.
    // Its twiddle is the normalized coordinate at the start of that run.
    const unsigned n = i % (TOP_ROWS - 1) + 1;
    const unsigned depth = 31 - __clz(n);
    const unsigned layer = args.log_positions - 1 - depth;
    const unsigned run = ((i / (TOP_ROWS - 1)) << depth) | (n - (1u << depth));
    F128 w{uint64_t(run) << (layer + 1), 0};
    for (unsigned l = 0; l < layer; ++l) w = next_coordinate(w, args.steps[l]);
    args.tables[i] = w;
  } else {
    const unsigned q = i - TOP_TWIDDLES;
    if (q >= args.queries) return;
    F128 w{args.positions[q], 0};
    for (unsigned l = 0; l < args.log_positions - TOP_BITS; ++l) {
      args.tables[TOP_TWIDDLES + l * args.queries + q] = w;
      w = next_coordinate(w, args.steps[l]);
    }
  }
}

__global__ void __launch_bounds__(THREADS, 2)
binary_jolt_whir_query_tiles(WhirRegenerateArgs args) {
  __shared__ bjc::F128Lanes<16> tile[TOP_ROWS][STRIPE];
  const unsigned low = args.log_positions - TOP_BITS;
  const unsigned coset = blockIdx.x & 1;
  const unsigned stripe = blockIdx.x / 2;
  const unsigned column = threadIdx.x % STRIPE;
  const unsigned lane = (stripe * STRIPE) % REGENERATE_LANES + column;
  const unsigned index = stripe / (REGENERATE_LANES / STRIPE);
  const auto* twiddles = args.tables + coset * (TOP_ROWS - 1);
#pragma unroll
  for (unsigned depth = 0; depth < TOP_BITS; ++depth) {
    const unsigned half = TOP_ROWS >> (depth + 1);
    const unsigned first = (1u << depth) - 1;
#pragma unroll
    for (unsigned pair = threadIdx.x / STRIPE; pair < TOP_ROWS / 2; pair += THREADS / STRIPE) {
      const unsigned run = pair / half;
      const unsigned row = pair + run * half;
      F128 a, b;
      if (depth == 0) {
        const uint64_t at = ((uint64_t(row) << low) + index) * REGENERATE_LANES + lane;
        a = regenerate_load(args.message + at);
        b = regenerate_load(args.message + at + (uint64_t(half) << low) * REGENERATE_LANES);
      } else {
        const auto x = tile[row][column], y = tile[row + half][column];
        a = {x.lo, x.hi};
        b = {y.lo, y.hi};
      }
      a = f128_add(a, f128_mul(twiddles[first + run], b));
      b = f128_add(a, b);
      tile[row][column] = {a.lo, a.hi};
      tile[row + half][column] = {b.lo, b.hi};
    }
    // Pairs partition the tile within a layer. The next layer changes owners.
    __syncthreads();
  }
  for (unsigned q = threadIdx.x / STRIPE; q < args.queries; q += THREADS / STRIPE) {
    const uint64_t x = args.positions[q];
    if ((x >> args.log_positions) != coset) continue;
    const auto selected = tile[(x >> low) & (TOP_ROWS - 1)][column];
    F128 value{selected.lo, selected.hi};
    for (unsigned bits = index; bits; bits &= bits - 1) {
      const unsigned l = __ffs(bits) - 1;
      value = f128_mul(value, args.tables[TOP_TWIDDLES + l * args.queries + q]);
    }
    add_leaf(args.leaves, q, lane, value);
  }
}

__global__ void __launch_bounds__(THREADS) binary_jolt_whir_regenerate(WhirRegenerateArgs args) {
  __shared__ F128 coordinates[REGENERATE_GROUP][REGENERATE_MAX_LOG];
  // Subset products over bits `[0, a)`, `[a, low)` and `[low, low + h)` per query.
  __shared__ F128 tables[3][REGENERATE_GROUP][REGENERATE_TABLE];
  const unsigned groups = (args.queries + REGENERATE_GROUP - 1) / REGENERATE_GROUP;
  const unsigned group = blockIdx.x % groups;
  const unsigned slab = blockIdx.x / groups;
  const unsigned c = args.log_positions;
  const unsigned low_log = c < REGENERATE_LOW ? c : REGENERATE_LOW;
  const unsigned a_bits = low_log < REGENERATE_SPLIT ? low_log : REGENERATE_SPLIT;
  const unsigned b_bits = low_log - a_bits;
  const unsigned high_log = c - low_log;
  const unsigned h_bits = high_log < REGENERATE_SPLIT ? high_log : REGENERATE_SPLIT;
  const unsigned first = group * REGENERATE_GROUP;
  if (threadIdx.x < REGENERATE_GROUP) {
    const unsigned query = first + threadIdx.x;
    // Padding queries repeat the group's first query and write nothing.
    F128 w = {args.positions[query < args.queries ? query : first], 0};
    coordinates[threadIdx.x][0] = w;
    for (unsigned l = 1; l < c; ++l) {
      w = next_coordinate(w, args.steps[l - 1]);
      coordinates[threadIdx.x][l] = w;
    }
  }
  __syncthreads();
  for (unsigned i = threadIdx.x; i < 3 * REGENERATE_GROUP * REGENERATE_TABLE; i += THREADS) {
    const unsigned kind = i / (REGENERATE_GROUP * REGENERATE_TABLE);
    const unsigned query = (i / REGENERATE_TABLE) % REGENERATE_GROUP;
    const unsigned entry = i % REGENERATE_TABLE;
    const unsigned from = kind == 0 ? 0 : kind == 1 ? a_bits : low_log;
    const unsigned width = kind == 0 ? a_bits : kind == 1 ? b_bits : h_bits;
    tables[kind][query][entry] = (entry >> width) != 0
                                     ? F128{0, 0}
                                     : regenerate_subset(coordinates[query], entry, from);
  }
  __syncthreads();
  const unsigned lane = threadIdx.x % REGENERATE_LANES;
  const unsigned base = (threadIdx.x / REGENERATE_LANES) * REGENERATE_PER_WARP;
  const uint64_t per_slab = (uint64_t(1) << high_log) / args.slabs;
  const uint64_t start = slab * per_slab;
  const uint64_t h_mask = (uint64_t(1) << h_bits) - 1;
  F128 total[REGENERATE_PER_WARP];
  F128 upper[REGENERATE_PER_WARP];
#pragma unroll
  for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) {
    total[k] = F128{0, 0};
    upper[k] = regenerate_subset(coordinates[base + k], start >> h_bits, low_log + h_bits);
  }
  for (uint64_t high = start; high < start + per_slab; ++high) {
    if (high != start && (high & h_mask) == 0) {
#pragma unroll
      for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) {
        upper[k] = regenerate_subset(coordinates[base + k], high >> h_bits, low_log + h_bits);
      }
    }
    const F128* rows = args.message + ((high << low_log) * REGENERATE_LANES + lane);
    F128Accumulator outer[REGENERATE_PER_WARP];
    for (unsigned b = 0; b < (1u << b_bits); ++b) {
      F128Accumulator inner[REGENERATE_PER_WARP];
#pragma unroll 4
      for (unsigned a = 0; a < (1u << a_bits); ++a) {
        const F128 value = regenerate_load(rows + ((b << a_bits) | a) * REGENERATE_LANES);
#pragma unroll
        for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) inner[k].add(value, tables[0][base + k][a]);
      }
#pragma unroll
      for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) {
        outer[k].add(inner[k].reduce(), tables[1][base + k][b]);
      }
    }
#pragma unroll
    for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) {
      const F128 factor = f128_mul(upper[k], tables[2][base + k][high & h_mask]);
      total[k] = f128_add(total[k], f128_mul(outer[k].reduce(), factor));
    }
  }
#pragma unroll
  for (unsigned k = 0; k < REGENERATE_PER_WARP; ++k) {
    const unsigned query = first + base + k;
    if (query >= args.queries || args.positions[query] >= args.domain) continue;
    add_leaf(args.leaves, query, lane, total[k]);
  }
}

extern "C" int binary_jolt_launch_whir_regenerate(cudaStream_t stream,
                                                 const WhirRegenerateArgs* args) {
  if (args == nullptr || !args->message || !args->steps || !args->positions || !args->leaves ||
      reinterpret_cast<uintptr_t>(args->message) % sizeof(ulonglong2) != 0 ||
      args->log_positions == 0 || args->log_positions > REGENERATE_MAX_LOG ||
      args->queries == 0 || !power_of_two(args->slabs) || args->domain == 0) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned c = args->log_positions;
  const unsigned low_log = c < REGENERATE_LOW ? c : REGENERATE_LOW;
  const uint64_t groups = (uint64_t(args->queries) + REGENERATE_GROUP - 1) / REGENERATE_GROUP;
  if (uint64_t(args->slabs) > (uint64_t(1) << (c - low_log)) ||
      uint64_t(args->blocks) != groups * args->slabs) {
    return int(cudaErrorInvalidValue);
  }
  if (c > TOP_BITS && args->domain == (uint64_t(2) << c) && args->queries >= REGENERATE_GROUP) {
    const uint64_t entries = TOP_TWIDDLES + uint64_t(args->queries) * (c - TOP_BITS);
    if (entries <= args->table_bytes / sizeof(F128)) {
      if (!args->tables || entries > UINT32_MAX) return int(cudaErrorInvalidValue);
      const unsigned blocks =
          unsigned((TOP_TWIDDLES + uint64_t(args->queries) + THREADS - 1) / THREADS);
      binary_jolt_whir_query_tables<<<blocks, THREADS, 0, stream>>>(*args);
      const auto status = cudaGetLastError();
      if (status != cudaSuccess) return int(status);
      const unsigned tiles = (2 * (REGENERATE_LANES / STRIPE)) << (c - TOP_BITS);
      binary_jolt_whir_query_tiles<<<tiles, THREADS, 0, stream>>>(*args);
      return int(cudaGetLastError());
    }
  }
  binary_jolt_whir_regenerate<<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_whir_open() {
  return binary_jolt_preload(
      binary_jolt_whir_dense_fold,
      binary_jolt_whir_dense_fold_coefficients,
      binary_jolt_whir_coefficients,
      binary_jolt_whir_scalar_bridge_coefficients<1>,
      binary_jolt_whir_scalar_bridge_coefficients<2>,
      binary_jolt_whir_reduce,
      binary_jolt_whir_bridge_tables,
      binary_jolt_whir_bridge_weight<1>,
      binary_jolt_whir_bridge_weight<2>,
      binary_jolt_whir_expand_samples,
      binary_jolt_whir_sample_weight,
      binary_jolt_whir_sample_answers,
      binary_jolt_whir_query_tables,
      binary_jolt_whir_query_tiles,
      binary_jolt_whir_regenerate);
}
