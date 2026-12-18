#include <cuda/atomic>
#include "grind.cuh"
#include "preload.cuh"

constexpr unsigned THREADS = 256;
constexpr unsigned WARP_THREADS = 32;
constexpr unsigned FULL_WARP = 0xffffffffu;
constexpr unsigned TRACE_WORDS = 2 * 25;

// Control is [cursor, minimum, checks]. A warp claims contiguous nonces, and
// each lane visits its share in ascending order. A stale minimum can only
// cause extra checks because every update lowers it to a verified hit.
template <bool CountHashes, bool Trace>
struct WhirGrindSearch {
  const WhirGrindArgs& args;
  uint64_t* trace;
  uint64_t start;
  unsigned long long hashes = 0;

  __device__ __forceinline__ auto cursor() const {
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(args.control[0]);
  }

  __device__ __forceinline__ auto minimum() const {
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(args.control[1]);
  }

  __device__ __forceinline__ bjc::GrindBatch claim() {
    auto* next = reinterpret_cast<unsigned long long*>(args.control);
    const unsigned lane = threadIdx.x % WARP_THREADS;
    const uint64_t span = uint64_t(args.batch) * WARP_THREADS;
    uint64_t begin = 0, size = 0;
    if (lane == 0) {
      const uint64_t seen = minimum().load(cuda::memory_order_relaxed);
      const uint64_t limit = args.bound < seen ? args.bound : seen;
      if (cursor().load(cuda::memory_order_relaxed) < limit) {
        begin = atomicAdd(next, static_cast<unsigned long long>(span));
        const uint64_t fresh = minimum().load(cuda::memory_order_relaxed);
        const uint64_t cap = args.bound < fresh ? args.bound : fresh;
        const uint64_t remaining = begin < cap ? cap - begin : 0;
        size = span < remaining ? span : remaining;
      }
    }
    return {__shfl_sync(FULL_WARP, begin, 0), __shfl_sync(FULL_WARP, size, 0),
            lane, WARP_THREADS};
  }

  template <unsigned Offset>
  __device__ __forceinline__ void trace_state(uint64_t nonce, const uint64_t (&state)[25]) {
    if constexpr (Trace) {
      uint64_t* words = trace + (nonce - start) * TRACE_WORDS + Offset;
#pragma unroll
      for (unsigned i = 0; i < 25; ++i) words[i] = state[i];
    }
    if constexpr (CountHashes && Offset == 25) ++hashes;
  }

  __device__ __forceinline__ void hit(uint64_t nonce) {
    minimum().fetch_min(nonce, cuda::memory_order_relaxed);
  }
};

template <bool CountHashes, bool Trace = false>
__device__ __forceinline__ void grind(WhirGrindArgs args, uint64_t* trace = nullptr,
                                      uint64_t start = 0) {
  __shared__ uint64_t seed[25];
  __shared__ bool exhausted;
  if (threadIdx.x < 25) {
    seed[threadIdx.x] = args.predicate[threadIdx.x];
  } else if (threadIdx.x == 25) {
    const uint64_t cur =
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(args.control[0])
            .load(cuda::memory_order_relaxed);
    const uint64_t seen =
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(args.control[1])
            .load(cuda::memory_order_relaxed);
    exhausted = cur >= (args.bound < seen ? args.bound : seen);
  }
  __syncthreads();
  if (exhausted) return;

  WhirGrindSearch<CountHashes, Trace> search{args, trace, start};
  const unsigned lane = threadIdx.x % WARP_THREADS;
  bool stop = false;
  while (!stop) {
    const auto batch = search.claim();
    if (batch.size == 0) break;
    uint64_t limit_size = batch.size;
    for (uint64_t step = 0; step < limit_size; step += WARP_THREADS) {
      if (step != 0) {
        uint64_t seen = 0;
        if (lane == 0) seen = search.minimum().load(cuda::memory_order_relaxed);
        seen = __shfl_sync(FULL_WARP, seen, 0);
        if (batch.base + step >= seen) {
          stop = true;
          break;
        }
        const uint64_t remaining = seen - batch.base;
        if (remaining < limit_size) limit_size = remaining;
      }
      const uint64_t offset = step + lane;
      bool found = false;
      if (offset < limit_size) {
        const uint64_t nonce = batch.base + offset;
        uint64_t state[25];
#pragma unroll
        for (unsigned i = 0; i < bjc::DUPLEX_RATE_LANES; ++i) {
          state[i] = i == args.nonce_word ? nonce : seed[i];
        }
#pragma unroll
        for (unsigned i = bjc::DUPLEX_RATE_LANES; i < 25; ++i) state[i] = seed[i];
        search.template trace_state<0>(nonce, state);
        uint64_t digest;
        if constexpr (Trace) {
          bjc::keccak_f1600(state);
          digest = state[0];
        } else {
          digest = bjc::grind_digest(state);
        }
        search.template trace_state<25>(nonce, state);
        found = (digest & args.mask) == 0;
      }
      const uint32_t hits = __ballot_sync(FULL_WARP, found);
      if (hits != 0) {
        const unsigned winner = unsigned(__ffs(int(hits)) - 1);
        if (lane == winner) search.hit(batch.base + step + winner);
        stop = true;
        break;
      }
    }
  }
  if constexpr (CountHashes) {
    // An empty claim or observed hit ends the search for every lane of the warp.
    auto* checks = reinterpret_cast<unsigned long long*>(args.control + 2);
    auto hashes = search.hashes;
#pragma unroll
    for (unsigned offset = WARP_THREADS / 2; offset; offset >>= 1)
      hashes += __shfl_xor_sync(FULL_WARP, hashes, offset);
    if (lane == 0 && hashes) atomicAdd(checks, hashes);
  }
}

template <bool CountHashes>
__global__ void __launch_bounds__(THREADS, 2) binary_jolt_whir_grind(WhirGrindArgs args) {
  grind<CountHashes>(args);
}

static bool grind_shape(const WhirGrindArgs* args) {
  return args != nullptr && args->predicate != nullptr && args->control != nullptr &&
         args->predicate != args->control && args->bound != 0 && args->bound <= (1ull << 32) &&
         args->mask != 0 && args->mask <= ((1ull << 25) - 1) &&
         (args->mask & (args->mask + 1)) == 0 && args->nonce_word < bjc::DUPLEX_RATE_LANES &&
         args->count_hashes <= 1 && args->blocks != 0 && args->blocks <= 1024 &&
         args->batch != 0 && args->batch <= 256;
}

// Every nonce below the final minimum is tested before stream completion.
// Claims are contiguous and a lane skips only candidates above its own hit or
// at or above a minimum already observed by its warp. A 64-bit bound can
// represent exhaustion after UINT32_MAX.
extern "C" int binary_jolt_launch_whir_grind(cudaStream_t stream, const WhirGrindArgs* args) {
  if (!grind_shape(args)) return int(cudaErrorInvalidValue);
  if (args->count_hashes)
    binary_jolt_whir_grind<true><<<args->blocks, THREADS, 0, stream>>>(*args);
  else
    binary_jolt_whir_grind<false><<<args->blocks, THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

// Both entrypoints accept the same prepared duplex request and share the
// kernel, admission checks and least-nonce semantics.
extern "C" cudaError_t binary_jolt_whir_grind(cudaStream_t stream,
                                            const WhirGrindArgs* args) {
  return cudaError_t(binary_jolt_launch_whir_grind(stream, args));
}

#ifdef BINARY_JOLT_WHIR_GRIND_TRACE
__global__ void __launch_bounds__(THREADS) binary_jolt_whir_grind_trace(
    WhirGrindArgs args, uint64_t* trace, uint64_t start) {
  grind<true, true>(args, trace, start);
}

// The checked test caller seeds the control cursor to start. Atomic claims give
// each attempted nonce a unique slot in [start, bound).
extern "C" int binary_jolt_launch_whir_grind_trace(
    cudaStream_t stream, const WhirGrindArgs* args,
    uint64_t* trace, uint64_t start, uint64_t words) {
  if (!grind_shape(args) || args->count_hashes != 1 || trace == nullptr ||
      trace == args->predicate || trace == args->control || start >= args->bound ||
      words != (args->bound - start) * TRACE_WORDS)
    return int(cudaErrorInvalidValue);
  binary_jolt_whir_grind_trace<<<args->blocks, THREADS, 0, stream>>>(*args, trace, start);
  return int(cudaGetLastError());
}
#endif

extern "C" int binary_jolt_preload_whir_grind() {
  return binary_jolt_preload(binary_jolt_whir_grind<true>, binary_jolt_whir_grind<false>);
}
