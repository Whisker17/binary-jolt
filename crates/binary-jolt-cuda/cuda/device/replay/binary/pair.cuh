#pragma once
#include "f128.cuh"

#ifdef __CUDACC__
#define BJC_PAIR_INLINE __device__ __forceinline__
#else
#define BJC_PAIR_INLINE inline
#endif

namespace bjc_binary_pair {
using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

constexpr unsigned WordEntries = 2048, Variants = 64, Registers = 32;
constexpr unsigned KindBase = 4 * WordEntries;
constexpr unsigned RegBase = KindBase + 2 * Variants;

struct VariantMap {
  uint8_t digits[3], present, branch, store, access, straddle;
};

struct Recipe {
  uint64_t pc_base, halt[3];
  uint32_t rows, extent, upper[2], high[4], variants, lanes[8];
  uint32_t bit, reg, coeff, selectors[4][2];
  uint32_t exit, pair, reflected[4], advice, advice_variant, straddle, aperture, occupied, crossing, check_halt;
  VariantMap map[Variants];
};

struct Args {
  Recipe r;
  const uint64_t* face;
  const F128* draws;
  F128* lookup;
  F128* output;
};
static_assert(sizeof(Recipe) == 712 && sizeof(Args) == 744, "Pair static adapter ABI");

BJC_PAIR_INLINE F128 weighted(const F128* point, unsigned width, unsigned i, F128 x) {
  for (unsigned j = 0; j < width; ++j) {
    F128 factor = point[j];
    factor.lo ^= 1 ^ ((i >> j) & 1);
    x = f128_mul(x, factor);
  }
  return x;
}

BJC_PAIR_INLINE F128 bit_weight(const Args& a, unsigned byte, unsigned bit) {
  const unsigned word = byte / 8;
  const F128 scale = word ? a.draws[a.r.coeff + word - 1] : F128{1,0};
  return weighted(a.draws + a.r.bit, 6, 8 * (byte % 8) + bit, scale);
}

BJC_PAIR_INLINE F128 lookup_entry(const F128* basis, unsigned value) {
  F128 sum{};
#pragma unroll
  for (unsigned bit = 0; bit < 8; ++bit)
    if (value & (1 << bit)) sum = f128_add(sum, basis[bit]);
  return sum;
}

BJC_PAIR_INLINE void selectors(const Args& a, unsigned i) {
  const Recipe& r = a.r;
  const F128* c = a.draws + r.coeff;
  if (i < Variants) {
    F128 router{}, store{};
    if (i < r.variants) {
      const VariantMap& v = r.map[i];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        if (j && !(v.present & (1 << (j-1)))) continue;
        const unsigned digit = j ? v.digits[j-1] : i;
        router = f128_add(router, weighted(a.draws + r.selectors[j][0],
            r.selectors[j][1], digit, c[4+j]));
      }
      if (v.branch) router = f128_add(router, c[8]);
      if (v.store) store = c[13];
      if (i == r.advice_variant) router = f128_add(router, c[r.advice]);
      if (r.crossing && v.straddle)
        router = f128_add(router, f128_mul(c[r.straddle], F128{v.straddle,0}));
    }
    a.lookup[KindBase + i] = router;
    a.lookup[KindBase + Variants + i] = store;
  } else {
    const unsigned slot = (i - Variants) / Registers, name = i % Registers;
    const F128* address = a.draws + r.reg;
    F128 x = weighted(address, 5, name, c[9+slot]);
    if (r.occupied)
      x = f128_add(x, weighted(address, 5, name ^ 1, c[r.reflected[slot]]));
    a.lookup[RegBase + i - Variants] = x;
  }
}

BJC_PAIR_INLINE F128 lift(const F128* table, uint64_t word) {
  F128 x{};
#pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    x = f128_add(x, table[256 * j + ((word >> (8 * j)) & 255)]);
  return x;
}

BJC_PAIR_INLINE uint64_t lanes(const uint64_t* face, unsigned first, unsigned n) {
  const unsigned shift = first % 64;
  const uint64_t hi = shift + n > 64 ? face[first / 64 + 1] << (64 - shift) : 0;
  return (hi | (face[first / 64] >> shift)) & (~uint64_t(0) >> (64 - n));
}

BJC_PAIR_INLINE unsigned first_set(uint64_t bits) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll(bits) - 1);
#else
  return unsigned(__builtin_ctzll(bits));
#endif
}

// Register zero is the omitted column. Keep the lane extension linear even
// if a diagnostic input changes an indicator in the committed face.
BJC_PAIR_INLINE F128 reg_value(const F128* lut, unsigned bits, unsigned valid, unsigned& name) {
  F128 x = valid ? lut[0] : F128{};
  name = 0;
  for (; bits; bits &= bits - 1) {
    const unsigned slot = first_set(bits) + 1;
    x = f128_add(x, f128_add(lut[slot],lut[0]));
    name ^= slot;
  }
  return x;
}

BJC_PAIR_INLINE void row(const Args& a, unsigned i) {
  const Recipe& r = a.r;
  const F128* c = a.draws + r.coeff;
  const uint64_t* face = a.face + 4 * i;
  const uint64_t pc = r.pc_base + 4 * uint64_t(i) + (r.aperture && i >= r.extent);
  const F128 hpc = lift(a.lookup, pc);
  F128 router = f128_add(f128_mul(hpc, c[3]), lift(a.lookup + 2 * WordEntries, pc + 4));
  F128 val{};
  unsigned valid = 0, access = 0, halt = 0;
  for (uint64_t bits = lanes(face, 0, r.variants); bits; bits &= bits - 1) {
    const unsigned v = first_set(bits);
    valid ^= 1;
    access ^= r.map[v].access;
    halt ^= unsigned((r.halt[0] >> v) & 1);
    router = f128_add(router, a.lookup[KindBase + v]);
    val = f128_add(val, a.lookup[KindBase + Variants + v]);
  }
  const uint64_t imm = lanes(face, r.lanes[3], 32);
  uint32_t hi = lanes(face, r.lanes[4], 1) ? ~uint32_t(0) : 0;
  if (access) hi ^= r.upper[0];
  if (lanes(face, r.lanes[4] + 1, 1)) hi ^= r.upper[1];
  router = f128_add(router, lift(a.lookup + WordEntries, imm | (uint64_t(hi) << 32)));
  const uint64_t target = lanes(face, r.lanes[5], 32);
  hi = valid ? r.high[0] : 0;
#pragma unroll
  for (unsigned j = 0; j < 3; ++j)
    if (lanes(face, r.lanes[5] + 32 + j, 1)) hi ^= r.high[0] ^ r.high[j+1];
  router = f128_add(router, lift(a.lookup + 3 * WordEntries, target | (uint64_t(hi) << 32)));
  if (r.aperture && lanes(face, r.lanes[6], 1)) router = f128_add(router, c[r.exit]);

  const F128* reg = a.lookup + RegBase;
  unsigned rs1, rs2, rd;
  const unsigned rd_bits = unsigned(lanes(face, r.lanes[2], 31));
  F128 read = reg_value(reg, unsigned(lanes(face, r.lanes[0], 31)), valid, rs1);
  read = f128_add(read, reg_value(reg + Registers, unsigned(lanes(face, r.lanes[1], 31)), valid, rs2));
  read = f128_add(read, reg_value(reg + 2 * Registers, rd_bits, valid, rd));
  if (r.occupied && lanes(face, r.lanes[7], 1)) read = f128_add(read, c[r.pair]);
  val = f128_add(val, reg_value(reg + 3 * Registers, rd_bits, valid, rd));
  const uint64_t membership = r.check_halt
      ? halt | (imm << r.halt[1]) | (uint64_t(rs1 ^ rs2) << r.halt[2]) : valid;
  a.output[i] = router;
  a.output[r.rows + i] = read;
  a.output[2*r.rows + i] = val;
  a.output[3*r.rows + i] = hpc;
  a.output[4*r.rows + i] = F128{membership,0};
}

#ifdef __CUDACC__
__global__ void setup(Args a) {
  if (blockIdx.x == 32) {
    if (threadIdx.x < Variants + 4 * Registers) selectors(a, threadIdx.x);
    return;
  }
  __shared__ F128 basis[8];
  if (threadIdx.x < 8) basis[threadIdx.x] = bit_weight(a, blockIdx.x, threadIdx.x);
  __syncthreads();
  a.lookup[256 * blockIdx.x + threadIdx.x] = lookup_entry(basis, threadIdx.x);
}

__global__ void project(Args a) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < a.r.rows; i += blockDim.x * gridDim.x)
    row(a, i);
}

extern "C" int binary_jolt_launch_pair_rows(const Args* a, void* stream, unsigned phase) {
  const auto s = static_cast<cudaStream_t>(stream);
  if (phase == 0) {
    setup<<<33, 256, 0, s>>>(*a);
  } else if (phase == 1) {
    const unsigned blocks = (a->r.rows + 255) / 256;
    project<<<blocks < 4096 ? blocks : 4096, 256, 0, s>>>(*a);
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
#else
extern "C" void binary_jolt_pair_rows_host(const Args* a) {
  for (unsigned byte = 0; byte < 32; ++byte) {
    F128 basis[8];
    for (unsigned b = 0; b < 8; ++b) basis[b] = bit_weight(*a, byte, b);
    for (unsigned i = 0; i < 256; ++i) a->lookup[256*byte+i] = lookup_entry(basis, i);
  }
  for (unsigned i = 0; i < Variants + 4 * Registers; ++i) selectors(*a, i);
  for (unsigned i = 0; i < a->r.rows; ++i) row(*a, i);
}
#endif
} // namespace bjc_binary_pair

#undef BJC_PAIR_INLINE
