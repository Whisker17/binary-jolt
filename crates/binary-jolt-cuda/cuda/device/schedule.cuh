#include <cooperative_groups.h>
#include <cstddef>

#include "prime/prime.cuh"
#include "sponge.cu"
#include "whir/grind.cuh"

namespace bjg {

enum Op : uint32_t { Label, Absorb, Round, Digest, Grind, Squeeze, Indices, Skip, Finish,
                     SqueezeFq, Word };
enum Failure : uint64_t { Nonce = 1, RoundWidth = 3 };

// These layouts match the Rust launch arguments.
struct Command {
  Op tag;
  uint32_t a, b, out;
  uint64_t limit;
  uint64_t words[4];
};
static_assert(sizeof(Command) == 56);
static_assert(alignof(Command) == 8 && offsetof(Command, limit) == 16 && offsetof(Command, words) == 24);

struct DenseTail {
  const F128 *left, *right;
  struct Pair { F128 *left, *right; } halves[2];
  uint64_t n;
  const F128* challenge;

  __host__ __device__ RoundBind advance() {
    const RoundBind bind = {challenge, 0, 0, halves[0].left, halves[0].right};
    left = bind.left;
    right = bind.right;
    n = (n + 1) / 2;
    halves[0] = halves[1];
    halves[1] = {bind.left, bind.right};
    return bind;
  }
};
static_assert(sizeof(DenseTail) == 64);

constexpr uint32_t kAbsent = UINT32_MAX;

__device__ void init_sponge(Sponge& sponge, const F128* data) {
  const unsigned t = threadIdx.x;
  const F128* seed = data + 1;
  if (t < 25) sponge.lanes[t] = message_word(seed, t);
  if (t == 0) {
    sponge.absorb_pos = uint32_t(seed[12].hi);
    sponge.squeeze_pos = uint32_t(seed[12].hi >> 32);
  }
  __syncthreads();
}

__device__ void squeeze_fq(const Command& op, F128* data, Sponge& sponge) {
  if (op.b == 0) return;
  bjc::PrimeConstants prime{{op.words[0], op.words[1]}, {}, {op.words[2], op.words[3]}, op.limit};
  const bool writer = threadIdx.x == 0;
  if (writer) prime.r = bjc::prime_decode(prime.r2, prime);
  for (uint64_t i = 0; i < op.b; ++i) {
    const F128 low = sponge_squeeze(sponge, 2);
    const F128 high = sponge_squeeze(sponge, 2);
    const F128 head = sponge_squeeze(sponge, 1);
    if (writer) {
      const bjc::PrimeWide wide{{low.lo, low.hi}, {high.lo, high.hi}, head.lo};
      const auto canonical = bjc::prime_challenge(wide, prime);
      const auto montgomery = bjc::prime_encode(canonical, prime);
      data[op.a + i] = data[op.out + i] = {canonical.lo, canonical.hi};
      data[op.out + op.b + i] = {montgomery.lo, montgomery.hi};
    }
  }
}

__device__ void execute_op(const Command& op, uint32_t index, F128* data, Sponge& sponge,
                           const F128* round, uint32_t native_width) {
  const unsigned t = threadIdx.x;
  switch (op.tag) {
    case Label:
      if (t < 32) sponge_absorb(sponge, op.words, 4);
      break;
    case Word:
      if (t < 32) sponge_absorb(sponge, op.words, 1);
      if (t == 0) data[op.out] = {op.words[0], 0};
      break;
    case Absorb: {
      const F128* message = data + op.a;
      if (op.out != kAbsent) {
        message = data + op.out;
        for (uint64_t i = t; i < op.b; i += blockDim.x) data[op.a + i] = message[i];
      }
      // Finish overwrites these ordered half-open slot ranges after the last absorb.
      uint32_t next = op.a;
      const auto end = op.a + op.b;
      for (unsigned i = 0; i < sizeof(Sponge) / sizeof(uint64_t) && next < end; ++i) {
        const auto range = message_word(data + op.limit, i);
        const auto first = uint32_t(range);
        const auto last = uint32_t(range >> 32);
        if (!range || first >= end) break;
        if (last <= next) continue;
        if (t < 32 && first > next)
          sponge_absorb(sponge, message + (next - op.a), 2ull * (first - next));
        next = last;
      }
      if (t < 32 && next < end)
        sponge_absorb(sponge, message + (next - op.a), 2ull * (end - next));
      break;
    }
    case Round:
      if (op.limit != 0 && native_width != op.b) {
        if (t == 0) data[0] = {uint64_t(index) + 1, RoundWidth};
        break;
      }
      if (t == 0) {
        for (uint32_t i = op.b; i < native_width; ++i) {
          const F128 coefficient = round[i];
          if ((coefficient.lo | coefficient.hi) != 0) {
            data[0] = {uint64_t(index) + 1, RoundWidth};
            break;
          }
        }
        data[op.a + op.b] = round[native_width];
      }
      for (unsigned i = t; i < op.b; i += blockDim.x)
        data[op.a + i] = i < native_width ? round[i] : F128{0, 0};
      __syncthreads();
      if (t < 32 && data[0].lo == 0)
        sponge_absorb(sponge, data + op.a, 2ull * op.b);
      break;
    case Digest:
      if (t < 32) sponge_absorb(sponge, data + op.a, 4);
      break;
    case Squeeze:
      if (t < 32) {
        for (uint64_t i = 0; i < op.b; ++i) {
          const F128 r = sponge_squeeze(sponge, 2);
          if (t == 0) data[op.a + i] = data[op.out + i] = r;
        }
      }
      break;
    case SqueezeFq:
      if (t < 32) squeeze_fq(op, data, sponge);
      break;
    case Indices:
      if (t < 32) {
        const uint64_t mask = (uint64_t(1) << op.limit) - 1;
        for (uint64_t i = 0; i < op.b; i += 4) {
          const F128 draw = sponge_squeeze(sponge, 2);
          const uint64_t bits = t < 2 ? draw.lo : draw.hi;
          if (t < 4 && i + t < op.b)
            data[op.a + i + t] = data[op.out + i + t] = {(bits >> (32 * (t & 1))) & mask, 0};
        }
      }
      break;
    case Grind:
    case Skip: break;
    case Finish:
      if (t < 32) sponge_snapshot(sponge, data + op.out);
      break;
  }
}

__global__ void run_schedule(const Command* ops, uint32_t begin, uint32_t end, F128* data,
                             Sponge* sponge, F128* wire, uint32_t native_width,
                             DenseTail dense, F128Mul mul) {
  if (begin == 0) init_sponge(*sponge, data);
  if (__syncthreads_or(threadIdx.x == 0 && data[0].lo != 0)) return;
  for (uint32_t i = begin; i < end; ++i) {
    const Command& op = ops[i];
    if (op.tag == Round && dense.left != nullptr) {
      native_width = 2;
      const DenseTail before = dense;
      const Quadratic round = dense.challenge == nullptr
          ? accumulate_round(dense.left, dense.right, dense.n, mul)
          : accumulate_bound_round(before.left, before.right, before.n, dense.advance(), mul);
      F128 sums[3] = {round.at_zero.reduce(), round.at_one.reduce(), round.leading.reduce()};
      block_reduce(sums);
      if (threadIdx.x == 0) round.write(sums, mul, wire, true);
      __syncthreads();
    }
    execute_op(op, i, data, *sponge, wire, native_width);
    if (__syncthreads_or(threadIdx.x == 0 && data[0].lo != 0)) return;
    if (op.tag == Squeeze && op.limit != 0) dense.challenge = data + op.out;
  }
}

struct GrindMinimum {
  unsigned long long nonce;
  unsigned found_max;
};

__host__ __device__ constexpr uint64_t grind_chunk(uint32_t bits) {
  return uint64_t(1) << (bits < 17 ? bits : 17);
}

struct ScheduleGrindSearch {
  cooperative_groups::grid_group grid;
  GrindMinimum* minima;
  uint64_t rank, limit, chunk;
  uint64_t base = 0, nonce = UINT64_MAX;
  unsigned slot = 0;
  bool found = false;

  __device__ __forceinline__ bjc::GrindBatch claim() const {
    const uint64_t remaining = limit - base;
    return {base, remaining < chunk ? remaining + 1 : chunk, rank, chunk};
  }

  template <unsigned>
  __device__ __forceinline__ void trace_state(uint64_t, const uint64_t (&)[25]) const {}

  __device__ __forceinline__ void hit(uint64_t candidate) {
    auto& best = minima[slot];
    atomicMin(&best.nonce, static_cast<unsigned long long>(candidate));
    if (candidate == UINT64_MAX) best.found_max = 1;
  }

  __device__ __forceinline__ bool finish_batch() {
    grid.sync();
    const auto& best = minima[slot];
    nonce = __ldcg(&best.nonce);
    found = nonce != UINT64_MAX || __ldcg(&best.found_max) != 0;
    if (found || limit - base < chunk) return true;
    base += chunk;
    // The next chunk must not overwrite a result while late blocks still read it.
    slot ^= 1;
    return false;
  }
};

static __device__ __forceinline__ bool bounded_least_nonce(
    cooperative_groups::grid_group grid, const Sponge& sponge, uint32_t bits, uint64_t limit,
    GrindMinimum* minima, uint64_t& nonce) {
  const uint64_t rank = grid.thread_rank();
  const unsigned pos = sponge.absorb_pos % kSpongeRate / 8;
  const uint64_t target = grind_chunk(bits);
  const uint64_t chunk = target < grid.size() ? target : grid.size();
  const uint64_t mask = bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
  __shared__ uint64_t seed[25];
  if (threadIdx.x < 25) seed[threadIdx.x] = sponge.lanes[threadIdx.x];
  if (rank < 2) minima[rank] = {UINT64_MAX, 0};
  grid.sync();

  ScheduleGrindSearch search{grid, minima, rank, limit, chunk};
  bjc::grind_nonces(search, seed, pos, mask);
  nonce = search.nonce;
  return search.found;
}

static __device__ __forceinline__ bool sponge_grind(
    Sponge& sponge, uint32_t bits, uint64_t limit, void* scratch, uint64_t& nonce) {
  auto grid = cooperative_groups::this_grid();
  auto* minima = static_cast<GrindMinimum*>(scratch);
  const uint64_t rank = grid.thread_rank();
  const unsigned pos = sponge.absorb_pos % kSpongeRate / 8;
  const bool found = bounded_least_nonce(grid, sponge, bits, limit, minima, nonce);
  if (found && rank < 32) {
    const auto lane = unsigned(rank);
    const uint64_t word = lane == pos ? nonce : load_lane(sponge, lane);
    const uint64_t output = permute_sponge(word, lane);
    if (lane < 25) sponge.lanes[lane] = output;
    if (lane == 0) {
      sponge.absorb_pos = 0;
      sponge.squeeze_pos = 8;
    }
  }
  return found;
}

constexpr unsigned kGrindThreads = 128;
constexpr unsigned kGrindBlocksPerSm = 4;

__global__ __launch_bounds__(kGrindThreads, kGrindBlocksPerSm)
void grind_bounded_kernel(Sponge* sponge, uint32_t bits, uint64_t limit, void* scratch,
                          F128* out_nonce, uint32_t* failure_latch, uint32_t failure_bit) {
  // Zero difficulty draws no nonce and must never advance the sponge.
  if (bits == 0 || (failure_latch != nullptr && *failure_latch != 0)) return;
  uint64_t nonce = UINT64_MAX;
  const bool found = sponge_grind(*sponge, bits, limit, scratch, nonce);
  if (global_thread() == 0) {
    if (found && out_nonce != nullptr) out_nonce[0] = {nonce, 1};
    else if (!found && failure_latch != nullptr) atomicOr(failure_latch, failure_bit);
  }
}

// Grinds at op `index` after block 0 runs ops `begin..index` as an interpreter
// launch would; a failed op skips the rest and the search.
__global__ __launch_bounds__(kGrindThreads, kGrindBlocksPerSm)
void grind_schedule(const Command* ops, uint32_t begin, uint32_t index, F128* data,
                    Sponge* sponge, const F128* round, uint32_t native_width, void* scratch) {
  if (begin == 0 || begin < index) {
    if (blockIdx.x == 0) {
      if (begin == 0) init_sponge(*sponge, data);
      for (uint32_t i = begin; i < index; ++i) {
        if (__syncthreads_or(threadIdx.x == 0 && data[0].lo != 0)) break;
        execute_op(ops[i], i, data, *sponge, round, native_width);
      }
    }
    cooperative_groups::this_grid().sync();
  }
  if (data[0].lo != 0) return;
  const Command& op = ops[index];
  uint64_t nonce;
  const bool found = sponge_grind(*sponge, op.a, op.limit, scratch, nonce);
  if (global_thread() == 0) {
    if (found) data[op.out] = {nonce, 1};
    else data[0] = {uint64_t(index) + 1, Nonce};
  }
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_round(const void*, const void*, uint64_t, const RoundBind*, void*, uint64_t,
                         void*, void*, bool, const void*);

extern "C" int bjg_schedule_round(DenseTail* dense, void* scratch, uint64_t partials,
                                  void* out, void* stream) {
  const DenseTail before = *dense;
  RoundBind binding;
  if (before.challenge != nullptr) binding = dense->advance();
  return bjg_round(before.left, before.right, before.n,
      before.challenge == nullptr ? nullptr : &binding, scratch, partials, out, stream, true,
      nullptr);
}

extern "C" int bjg_schedule(const Command* ops, uint32_t begin, uint32_t end, F128* data,
                            Sponge* sponge, F128* round, uint32_t native_width,
                            const DenseTail* dense, void* stream) {
  run_schedule<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(
      ops, begin, end, data, sponge, round, native_width,
      dense != nullptr ? *dense : DenseTail{}, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_schedule_grind(const Command* ops, uint32_t begin, uint32_t index, F128* data,
                                  Sponge* sponge, const F128* round, uint32_t native_width,
                                  void* scratch, uint32_t sms, uint32_t bits, void* stream) {
  void* args[] = {&ops, &begin, &index, &data, &sponge, &round, &native_width, &scratch};
  const unsigned work = unsigned((grind_chunk(bits) + kGrindThreads - 1) / kGrindThreads);
  const uint64_t resident = uint64_t(sms) * kGrindBlocksPerSm;
  const unsigned blocks = work < resident ? work : unsigned(resident);
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(grind_schedule),
      blocks, kGrindThreads, args, 0, cudaStream_t(stream));
}

extern "C" int bjg_schedule_grind_bounded(Sponge* sponge, uint32_t bits, uint64_t limit,
                                          void* scratch, F128* out_nonce, uint32_t* failure_latch,
                                          uint32_t failure_bit, uint32_t sms, void* stream) {
  if (bits == 0) return int(cudaSuccess);
  void* args[] = {&sponge, &bits, &limit, &scratch, &out_nonce, &failure_latch, &failure_bit};
  const unsigned work = unsigned((grind_chunk(bits) + kGrindThreads - 1) / kGrindThreads);
  const uint64_t resident = uint64_t(sms) * kGrindBlocksPerSm;
  const unsigned blocks = work < resident ? work : unsigned(resident);
  if (blocks == 0) return int(cudaErrorInvalidConfiguration);
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(grind_bounded_kernel),
      blocks, kGrindThreads, args, 0, cudaStream_t(stream));
}
