// The family reduction rounds (`mext.reduce_cycles`) as a job program. The host
// lowers the member's banks once into job records (`reduce_family/program.rs`);
// each round runs at most four launches over a range of them: bind, rows,
// tables and finish. `reduce_family/model.rs` is the host model of every job
// kind. Field addition is XOR, so block reductions and atomic XORs give the
// model's values in any order.

#include "launch.cuh"

namespace bjg {
namespace family {

// `FamilyArgs` in `src/device/schedule/reduce_family.rs`.
struct FamilyArgs {
  const uint64_t* rows;
  const uint64_t* jobs;
  const F128* consts;
  F128* work;
  const F128* challenge;
  const F128* coefficient;
  F128* out;
  uint64_t first, end, chunks, eq_hi, generated, dense_at;
};

// Kinds and flags in `reduce_family/program.rs`.
enum Kind : uint64_t {
  kFill = 1,
  kEqExtend = 2,
  kFold = 3,
  kBankState = 4,
  kSlots = 5,
  kContract = 6,
  kSibling = 7,
  kBasis = 8,
  kPairs = 9,
  kDot = 10,
  kFinishSlots = 11,
  kFinishPairs = 12,
  kFinishCollapsed = 13,
  kEqWindow = 14,
};

constexpr uint64_t kInConsts = 1ull << 8;
constexpr uint64_t kOne = 1ull << 9;
constexpr uint64_t kScaleStep = 1ull << 10;
constexpr uint64_t kCenterStep = 1ull << 11;
constexpr uint64_t kOdd = 1ull << 12;
constexpr uint64_t kInit = 1ull << 13;
constexpr uint64_t kContractAdd = 1ull << 14;

constexpr unsigned kJobWords = 16;
constexpr unsigned kRowWords = 4;
constexpr uint64_t kChunk = 1024;
constexpr unsigned kItems = kChunk / kBlockThreads;
constexpr unsigned kEqLoBits = 12;
constexpr unsigned kStateFields = 8;
constexpr unsigned kStateScale = 0, kStateCenter = 1, kStateSibling = 2;

enum Launch : unsigned { kBind = 0, kRows = 1, kTables = 2, kFinish = 3, kPrepare = 4 };

static_assert(kChunk % kBlockThreads == 0);

struct Job {
  uint64_t head, count, chunk;
  const uint64_t* op;

  __device__ __forceinline__ uint64_t kind() const { return head & 0xff; }
  __device__ __forceinline__ bool flag(uint64_t f) const { return (head & f) != 0; }
};

__device__ __forceinline__ Job job_at(const uint64_t* jobs, uint64_t index) {
  const uint64_t* record = jobs + index * kJobWords;
  return Job{record[0], record[1], record[2], record + 3};
}

__device__ __forceinline__ F128 zero() { return F128{0, 0}; }

__device__ __forceinline__ void atomic_xor(F128* at, F128 value) {
  atomicXor(reinterpret_cast<unsigned long long*>(&at->lo), (unsigned long long)value.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&at->hi), (unsigned long long)value.hi);
}

__device__ __forceinline__ F128 bind_pair(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return f128_add(low, mul(r, f128_add(high, low)));
}

// `eq(r_{<j}, z)` from the low and high prefix tables.
__device__ __forceinline__ F128 prefix_eq(const FamilyArgs& a, const F128Mul& mul, uint64_t z) {
  const F128 lo = a.work[z & ((1u << kEqLoBits) - 1)];
  const F128 hi = a.work[a.eq_hi + (z >> kEqLoBits)];
  return mul(lo, hi);
}

// `eq(point, y)` from the split window in operands 5..7.
__device__ __forceinline__ F128 window(const FamilyArgs& a, const F128Mul& mul, const Job& job,
                                       uint64_t y) {
  const uint64_t lo = job.op[5], lo_bits = job.op[6], hi = job.op[7];
  return mul(a.work[lo + (y & ((1ull << lo_bits) - 1))], a.work[hi + (y >> lo_bits)]);
}

__device__ __forceinline__ const F128* table(const FamilyArgs& a, const Job& job, unsigned operand) {
  return job.flag(kInConsts) ? a.consts + job.op[operand] : a.work + job.op[operand];
}

__device__ __forceinline__ uint64_t word(const FamilyArgs& a, uint64_t row, uint64_t w) {
  return a.rows[row * kRowWords + w];
}

// `<coefficients, bits>` over the set bits of one word.
__device__ __forceinline__ F128 contract(const F128* coefficients, uint64_t bits) {
  F128 sum = zero();
  while (bits != 0) {
    const int k = __ffsll((long long)bits) - 1;
    sum = f128_add(sum, coefficients[k]);
    bits &= bits - 1;
  }
  return sum;
}

// The row point is already factored out into EqWindow. Sheet coordinates
// above it and fixed selectors below it still contribute to phi.
__device__ F128 read_weight(const F128* read, const F128Mul& mul, uint64_t x,
                            uint64_t free_begin, uint64_t free_end) {
  F128 weight = read[0];
  const F128* cursor = read + 2;
  uint64_t shift = 0;
  for (uint64_t i = 0; i < read[1].lo; ++i) {
    const F128 window = *cursor++;
    const uint64_t bits = window.hi;
    if (window.lo == 0) {
      const uint64_t count = 1ull << bits;
      weight = mul(weight, cursor[(x >> shift) & (count - 1)]);
      cursor += count;
    } else {
      const F128 constant = window.lo == 2 ? *cursor++ : zero();
      F128 eq{1, 0};
      for (uint64_t j = 0; j < bits; ++j) {
        const uint64_t bit = shift + j;
        if (bit >= free_begin && bit < free_end) continue;
        eq = mul(eq, f128_add(cursor[j], F128{1 ^ ((x >> bit) & 1), 0}));
      }
      weight = mul(weight, f128_add(eq, constant));
      cursor += bits;
    }
    shift += bits;
  }
  return weight;
}

// Four fields per bank and two per term, as packed by reduce_family/recipes.rs.
__global__ void prepare_kernel(FamilyArgs a, F128Mul mul) {
  for (uint64_t at = blockIdx.x * blockDim.x + threadIdx.x; at < a.chunks;
       at += gridDim.x * blockDim.x) {
    uint64_t lo = 0, hi = a.end - 1;
    while (lo < hi) {
      const uint64_t mid = (lo + hi + 1) / 2;
      if (a.consts[4 * mid].lo <= at)
        lo = mid;
      else
        hi = mid - 1;
    }
    const F128* bank = a.consts + 4 * lo;
    const uint64_t item = at - bank[0].lo, s = bank[0].hi, n = bank[1].hi;
    const uint64_t fields = 64ull << s;
    F128 value = zero();
    if (item >= fields) {
      const uint64_t j = item - fields;
      value = j < n ? a.consts[bank[1].lo + j] : F128{(bank[2].lo >> (j - n)) & 1, 0};
    } else {
      const uint64_t bit = item & 63, slot = item >> 6;
      for (uint64_t i = 0; i < bank[3].hi; ++i) {
        const F128* term = a.consts + bank[3].lo + 2 * i;
        if (((term[0].hi >> bit) & 1) == 0) continue;
        const uint64_t width = term[1].hi, x = term[1].lo + bit + (slot << width);
        const F128* read = a.consts + term[0].lo;
        value = f128_add(value, read_weight(read, mul, x, width + s, width + s + n));
      }
    }
    a.work[a.dense_at + at] = value;
  }
}

// ---- bind launch: elementwise jobs ----

__device__ void bind_item(const FamilyArgs& a, const F128Mul& mul, const Job& job, uint64_t item,
                          F128 r) {
  const uint64_t* op = job.op;
  switch (job.kind()) {
    case kFill:
      a.work[op[0] + item] = job.flag(kOne) ? F128{1, 0} : zero();
      break;
    case kEqExtend: {
      const F128 v = a.work[op[0] + item];
      a.work[op[0] + job.count + item] = mul(v, r);
      a.work[op[0] + item] = mul(v, f128_add(F128{1, 0}, r));
      break;
    }
    case kEqWindow: {
      F128 value{1, 0};
      for (uint64_t bit = 0; bit < op[2]; ++bit) {
        const F128 coordinate = a.consts[op[1] + bit];
        value = mul(value, f128_add(coordinate, F128{1 ^ ((item >> bit) & 1), 0}));
      }
      a.work[op[0] + item] = value;
      break;
    }
    case kFold: {
      const uint64_t width = op[2], i = item / width, k = item % width;
      const F128* source = table(a, job, 0);
      a.work[op[1] + item] =
          bind_pair(mul, source[2 * i * width + k], source[(2 * i + 1) * width + k], r);
      break;
    }
    case kBankState: {
      F128* state = a.work + op[0];
      if (job.flag(kInit)) {
        state[kStateScale] = F128{1, 0};
        for (unsigned k = 1; k < kStateFields; ++k) state[k] = zero();
        break;
      }
      if (job.flag(kScaleStep)) {
        const F128 step = f128_add(f128_add(F128{1, 0}, a.consts[op[3]]), r);
        state[kStateScale] = mul(state[kStateScale], step);
      }
      if (job.flag(kCenterStep)) {
        const F128 center = a.work[op[1]], sibling = state[kStateSibling];
        const bool odd = job.flag(kOdd);
        state[kStateCenter] = bind_pair(mul, odd ? sibling : center, odd ? center : sibling, r);
      }
      for (unsigned k = kStateSibling; k < kStateFields; ++k) state[k] = zero();
      break;
    }
    default:
      break;
  }
}

// ---- rows launch: committed-word jobs ----

struct RowsShared {
  F128 phi[64];
  F128 eq[kChunk];
  uint64_t words[kChunk];
  F128 part[kItems][64];
};

// Sums `value` over aligned groups of `group` lanes (a power of two up to 32);
// the group's first lane holds the sum. Every lane of the warp must call it.
__device__ __forceinline__ F128 group_sum(F128 value, unsigned group) {
  for (unsigned offset = 1; offset < group; offset <<= 1)
    value = f128_add(value, shuffle_xor(value, int(offset)));
  return value;
}

__device__ void rows_chunk(const FamilyArgs& a, const F128Mul& mul, const Job& job, uint64_t base) {
  __shared__ RowsShared shared;
  const uint64_t* op = job.op;
  const unsigned t = threadIdx.x;
  switch (job.kind()) {
    case kSlots: {
      const uint64_t row = op[0], w = op[1], j = op[2], s = op[3];
      const F128* phi = table(a, job, 4);
      F128 c[3] = {zero(), zero(), zero()};
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t x = base + t + i * kBlockThreads;
        if (x >= job.count) continue;
        const uint64_t z = x & ((1ull << j) - 1), bit = (x >> j) & 1;
        const uint64_t slot = (x >> (j + 1)) & ((1ull << (s - j - 1)) - 1);
        const F128 suffix = window(a, mul, job, x >> s);
        const F128 weight = j == 0 ? suffix : mul(prefix_eq(a, mul, z), suffix);
        const uint64_t bits = word(a, row + x, w);
        const F128 v0 = mul(weight, contract(phi + 2 * slot * 64, bits));
        const F128 v1 = mul(weight, contract(phi + (2 * slot + 1) * 64, bits));
        if (bit == 0) {
          c[0] = f128_add(c[0], v0);
          c[1] = f128_add(c[1], v1);
        } else {
          c[1] = f128_add(c[1], v0);
        }
        c[2] = f128_add(c[2], f128_add(v0, v1));
      }
      block_reduce<3>(c);
      if (t == 0)
        for (unsigned k = 0; k < 3; ++k) atomic_xor(a.work + op[8] + k, c[k]);
      break;
    }
    case kContract: {
      const uint64_t row = op[0], w = op[1], s = op[2];
      __syncthreads();
      if (t < 64) shared.phi[t] = table(a, job, 4)[t];
      __syncthreads();
      const unsigned group = 1u << (s < 5 ? s : 5);
      const unsigned lane = t & 31;
      const bool add = job.flag(kContractAdd);
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t x = base + t + i * kBlockThreads;
        const bool valid = x < job.count;
        F128 value = zero();
        if (valid) {
          value = contract(shared.phi, word(a, row + x, w));
          if (s != 0) value = mul(prefix_eq(a, mul, x & ((1ull << s) - 1)), value);
        }
        value = group_sum(value, group);
        if (valid && (lane & (group - 1)) == 0) {
          F128* out = a.work + op[8] + (x >> s);
          // The program sets kContractAdd only when multiple warp groups write this field.
          if (add)
            atomic_xor(out, value);
          else
            *out = value;
        }
      }
      break;
    }
    case kSibling: {
      const uint64_t row = op[0], w = op[1];
      __syncthreads();
      if (t < 64) shared.phi[t] = table(a, job, 4)[t];
      __syncthreads();
      F128 sum[1] = {zero()};
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t x = base + t + i * kBlockThreads;
        if (x >= job.count) continue;
        const F128 value = mul(prefix_eq(a, mul, x), contract(shared.phi, word(a, row + x, w)));
        sum[0] = f128_add(sum[0], value);
      }
      block_reduce<1>(sum);
      if (t == 0) atomic_xor(a.work + op[8], sum[0]);
      break;
    }
    case kBasis: {
      // A chunk lies in one basis block and one low equality tile. Its high weight
      // factors out of every bit sum.
      const uint64_t row = op[0], w = op[1], cut = op[2];
      const uint64_t low_mask = (1ull << kEqLoBits) - 1;
      __syncthreads();
      for (unsigned i = 0; i < kItems; ++i) {
        const unsigned r = t + i * kBlockThreads;
        const uint64_t x = base + r;
        const bool valid = x < job.count;
        shared.eq[r] = valid ? a.work[x & low_mask] : zero();
        shared.words[r] = valid ? word(a, row + x, w) : 0;
      }
      __syncthreads();
      const unsigned k = t & 63, q = t >> 6;
      F128 acc = zero();
      for (unsigned r = q; r < kChunk; r += kItems) {
        const uint64_t mask = 0ull - ((shared.words[r] >> k) & 1);
        acc = f128_add(acc, F128{shared.eq[r].lo & mask, shared.eq[r].hi & mask});
      }
      shared.part[q][k] = acc;
      __syncthreads();
      if (t < 64) {
        F128 sum = zero();
        for (unsigned p = 0; p < kItems; ++p) sum = f128_add(sum, shared.part[p][t]);
        if (cut > kEqLoBits) {
          const uint64_t high = (base & ((1ull << cut) - 1)) >> kEqLoBits;
          sum = mul(sum, a.work[a.eq_hi + high]);
        }
        atomic_xor(a.work + op[8] + 64 * (base >> cut) + t, sum);
      }
      break;
    }
    default:
      break;
  }
}

// ---- tables launch: bound-table jobs ----

__device__ void tables_chunk(const FamilyArgs& a, const F128Mul& mul, const Job& job, uint64_t base) {
  const uint64_t* op = job.op;
  const unsigned t = threadIdx.x;
  switch (job.kind()) {
    case kPairs: {
      F128Accumulator acc[2];
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t y = base + t + i * kBlockThreads;
        if (y >= job.count) continue;
        const F128 weight = window(a, mul, job, y);
        acc[0].add(weight, a.work[op[0] + 2 * y], mul.zero);
        acc[1].add(weight, a.work[op[0] + 2 * y + 1], mul.zero);
      }
      F128 s[2] = {acc[0].reduce(), acc[1].reduce()};
      block_reduce<2>(s);
      if (t == 0) {
        atomic_xor(a.work + op[8], s[0]);
        atomic_xor(a.work + op[8] + 1, s[1]);
      }
      break;
    }
    case kDot: {
      F128 sum[1] = {zero()};
      const F128* basis = a.work + op[0] + 64 * op[1];
      const F128* phi = table(a, job, 4);
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t k = base + t + i * kBlockThreads;
        if (k < job.count) sum[0] = f128_add(sum[0], mul(phi[k], basis[k]));
      }
      block_reduce<1>(sum);
      if (t == 0) atomic_xor(a.work + op[8], sum[0]);
      break;
    }
    default:
      break;
  }
}

// The job owning chunk `c`: the last in `first..end` whose first chunk is at most `c`.
__device__ __forceinline__ uint64_t owner(const FamilyArgs& a, uint64_t c) {
  uint64_t lo = a.first, hi = a.end - 1;
  while (lo < hi) {
    const uint64_t mid = (lo + hi + 1) / 2;
    if (a.jobs[mid * kJobWords + 2] <= c)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

template <unsigned L>
__global__ void __launch_bounds__(kBlockThreads) jobs_kernel(FamilyArgs a, F128Mul mul) {
  const F128 r = scalar(a.challenge, zero());
  for (uint64_t c = blockIdx.x; c < a.chunks; c += gridDim.x) {
    const Job job = job_at(a.jobs, owner(a, c));
    const uint64_t base = (c - job.chunk) * kChunk;
    if constexpr (L == kBind) {
      for (unsigned i = 0; i < kItems; ++i) {
        const uint64_t item = base + threadIdx.x + i * kBlockThreads;
        if (item < job.count) bind_item(a, mul, job, item, r);
      }
    } else if constexpr (L == kRows) {
      rows_chunk(a, mul, job, base);
    } else {
      tables_chunk(a, mul, job, base);
    }
  }
}

// One block sums every bank's round polynomial and writes `coefficient · [c0, c2, c1]`.
__global__ void __launch_bounds__(kBlockThreads) finish_kernel(FamilyArgs a, F128Mul mul) {
  F128 c[3] = {zero(), zero(), zero()};
  for (uint64_t index = a.first + threadIdx.x; index < a.end; index += kBlockThreads) {
    const Job job = job_at(a.jobs, index);
    const uint64_t* op = job.op;
    F128 lin[2], quad[2];
    switch (job.kind()) {
      case kFinishSlots:
        for (unsigned k = 0; k < 3; ++k) c[k] = f128_add(c[k], a.work[op[8] + k]);
        continue;
      case kFinishPairs: {
        const F128 scale = a.work[op[0]], p = a.consts[op[3]];
        const F128 s0 = a.work[op[8]], s1 = a.work[op[8] + 1];
        lin[0] = mul(scale, f128_add(F128{1, 0}, p));
        lin[1] = scale;
        quad[0] = s0;
        quad[1] = f128_add(s0, s1);
        break;
      }
      case kFinishCollapsed: {
        const F128 scale = a.work[op[0]], center = a.work[op[1]], sibling = a.work[op[2]];
        const bool odd = job.flag(kOdd);
        const F128 low = odd ? sibling : center, high = odd ? center : sibling;
        lin[0] = odd ? zero() : scale;
        lin[1] = scale;
        quad[0] = low;
        quad[1] = f128_add(low, high);
        break;
      }
      default:
        continue;
    }
    c[0] = f128_add(c[0], mul(lin[0], quad[0]));
    c[1] = f128_add(c[1], f128_add(mul(lin[0], quad[1]), mul(lin[1], quad[0])));
    c[2] = f128_add(c[2], mul(lin[1], quad[1]));
  }
  block_reduce<3>(c);
  if (threadIdx.x == 0) {
    const F128 coefficient = *a.coefficient;
    a.out[0] = mul(coefficient, c[0]);
    a.out[1] = mul(coefficient, c[2]);
    a.out[2] = mul(coefficient, c[1]);
  }
}

}  // namespace family
}  // namespace bjg

using bjg::family::FamilyArgs;

extern "C" int bjg_reduce_family(const FamilyArgs* args, unsigned kernel, void* stream) {
  using namespace bjg;
  using namespace bjg::family;
  const cudaStream_t s = cudaStream_t(stream);
  FamilyArgs a = *args;
  if (kernel == kPrepare) {
    prepare_kernel<<<grid_for(a.chunks), kBlockThreads, 0, s>>>(a, multiplier());
    return cudaGetLastError();
  }
  if (a.generated) a.consts = a.work + a.dense_at;
  if (kernel == kFinish) {
    finish_kernel<<<1, kBlockThreads, 0, s>>>(a, multiplier());
    return cudaGetLastError();
  }
  if (a.chunks == 0) return cudaSuccess;
  const unsigned blocks = unsigned(a.chunks < kMaxBlocks ? a.chunks : kMaxBlocks);
  switch (kernel) {
    case kBind:
      jobs_kernel<kBind><<<blocks, kBlockThreads, 0, s>>>(a, multiplier());
      break;
    case kRows:
      jobs_kernel<kRows><<<blocks, kBlockThreads, 0, s>>>(a, multiplier());
      break;
    case kTables:
      jobs_kernel<kTables><<<blocks, kBlockThreads, 0, s>>>(a, multiplier());
      break;
    default:
      return int(cudaErrorInvalidValue);
  }
  return cudaGetLastError();
}
