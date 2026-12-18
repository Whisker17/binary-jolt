// Shared host/device ABI and numerical helpers for sparse-to-compact Xbigint `router.cycles`
// producers and parallel `z_link` class-link target evaluation.

#pragma once
#include <cstdint>

#include "../../f128.cuh"
#include "ports.cuh"

#ifdef __CUDACC__
#define BJC_BC_INLINE __host__ __device__ __forceinline__
#else
#define BJC_BC_INLINE inline
#endif

namespace bjc {
namespace bigint_cycles {

constexpr uint32_t kDenseRound = 4;
constexpr uint32_t kNumSources = 6;
constexpr uint32_t kMaxBigintClasses = 32;
constexpr uint32_t kRoundThreads = 128;
constexpr uint32_t kMaxRoundBlocks = 4096;
constexpr uint32_t kTermBlocks = 128;

// Native `router_cycles.cu` word and endpoint layout constants.
constexpr uint32_t kEndpointWordRs1 = 0;
constexpr uint32_t kEndpointWordRs2 = 1;
constexpr uint32_t kEndpointWordRdPre = 2;
constexpr uint32_t kEndpointWordInc = 5;
constexpr uint32_t kEndpointWordImm = 8;
constexpr uint32_t kEndpointAdvice = 12;
constexpr uint32_t kScannedFields = 15;
constexpr uint32_t kEndpointRowStride = 5;

// `config` buffer layout (array of `F128`s).
constexpr uint32_t kConfigHeaderFields = 16;
constexpr uint32_t kClassDescFields = 10;

// `partials` buffer layout (array of `F128`s).
constexpr uint64_t kRoundPartialsFields = uint64_t(kMaxRoundBlocks) * 3ull;

BJC_BC_INLINE uint64_t term_partials_offset() { return kRoundPartialsFields; }

BJC_BC_INLINE uint64_t term_cache_offset(uint32_t num_classes) {
  return kRoundPartialsFields + uint64_t(kTermBlocks) * 3ull * uint64_t(num_classes);
}

BJC_BC_INLINE uint64_t k_scalars_offset(uint32_t num_classes) {
  return term_cache_offset(num_classes) + 3ull * uint64_t(num_classes);
}

BJC_BC_INLINE uint64_t partials_fields(uint32_t num_classes) {
  return k_scalars_offset(num_classes) + 6ull * uint64_t(num_classes);
}

BJC_BC_INLINE uint64_t split_eq_fields(uint32_t bits) {
  const uint32_t lo = bits / 2;
  const uint32_t hi = bits - lo;
  return (uint64_t(1) << lo) + (uint64_t(1) << hi);
}

struct BigintZLinkArgs {
  const uint32_t* headers;
  const F128* r_bit;
  const F128* r_link;
  const F128* reg_alphas;
  F128* split_eq;
  F128* partials;
  uint32_t* fault;
  F128* out;
  uint64_t lowest_address;
  uint32_t live;
  uint32_t ports;
  uint32_t words;
  uint32_t record_bits;
  uint32_t log_t;
  uint32_t address_bits;
  uint32_t expected_flavour;
  uint32_t blocks;
};

struct BigintCyclesTraceArgs {
  // Device pointers to `Inc`, `Rs1`, `Rs2`, `RdPre` word arrays (`uint64_t[cycles]`).
  uint64_t words[4];
  uint64_t index;
  uint64_t image;
  uint64_t image_bytes;
  uint64_t image_endpoints;
  uint64_t row_count;
  uint64_t cycles;
  uint64_t prefix;
  uint32_t log_t;
  uint32_t pad;
};

struct BigintCyclesSetupArgs {
  uint64_t config;
  uint64_t split_eq;
  uint64_t partials;
  uint64_t fault;
  uint64_t cyc_coeff_draw;
  uint64_t link_coeff_draws[kMaxBigintClasses];
  uint32_t num_classes;
  uint32_t total_live;
};

struct BigintCyclesValidateArgs {
  uint64_t config;
  uint64_t fault;
  uint32_t num_classes;
  uint32_t total_live;
  uint32_t log_t;
  uint32_t address_bits;
};

struct BigintCyclesSparseArgs {
  BigintCyclesTraceArgs trace;
  uint64_t config;
  uint64_t split_eq;
  uint64_t partials;
  uint64_t fault;
  uint64_t draws[kDenseRound];
  uint32_t round;
  uint32_t num_classes;
  uint32_t total_live;
  uint32_t blocks;
};

struct BigintCyclesFinishArgs {
  uint64_t partials;
  uint64_t fault;
  uint64_t out;
  uint32_t blocks;
  uint32_t pad;
};

struct BigintCyclesZeroArgs {
  uint64_t bank;
  uint64_t stride;
};

struct BigintCyclesScatterArgs {
  uint64_t config;
  uint64_t split_eq;
  uint64_t partials;
  uint64_t bank;
  uint64_t fault;
  uint64_t draws[kDenseRound];
  uint64_t stride;
  uint32_t num_classes;
  uint32_t total_live;
  uint32_t log_t;
  uint32_t pad;
};

struct BigintCyclesMaterializeArgs {
  BigintCyclesTraceArgs trace;
  uint64_t bank;
  uint64_t partials;
  uint64_t fault;
  uint64_t draws[kDenseRound];
  uint64_t stride;
  uint32_t blocks;
  uint32_t pad;
};

struct BigintCyclesDenseArgs {
  uint64_t read_bank;
  uint64_t write_bank;
  uint64_t partials;
  uint64_t fault;
  uint64_t challenge;
  uint64_t read_stride;
  uint64_t write_stride;
  uint64_t pairs;
  uint32_t blocks;
  uint32_t pad;
};

struct BigintCyclesTerminalArgs {
  uint64_t config;
  uint64_t split_eq;
  uint64_t endpoint;
  uint64_t partials;
  uint64_t fault;
  uint32_t num_classes;
  uint32_t total_live;
  uint32_t log_t;
  uint32_t blocks;
};

struct BigintCyclesCopyArgs {
  uint64_t config;
  uint64_t endpoint;
  uint64_t partials;
  uint64_t fault;
  uint64_t out;
  uint32_t role;       // 0 = ClassLink, 1 = BigintCycle
  uint32_t class_idx;  // used when role == 0
  uint32_t first;
  uint32_t len;
  uint32_t offset;
  uint32_t num_classes;
};

static_assert(sizeof(BigintZLinkArgs) == 104, "BigintZLinkArgs ABI size");
static_assert(sizeof(BigintCyclesTraceArgs) == 96, "BigintCyclesTraceArgs ABI size");
static_assert(sizeof(BigintCyclesSetupArgs) == 304, "BigintCyclesSetupArgs ABI size");
static_assert(sizeof(BigintCyclesValidateArgs) == 32, "BigintCyclesValidateArgs ABI size");
static_assert(sizeof(BigintCyclesSparseArgs) == 176, "BigintCyclesSparseArgs ABI size");
static_assert(sizeof(BigintCyclesFinishArgs) == 32, "BigintCyclesFinishArgs ABI size");
static_assert(sizeof(BigintCyclesZeroArgs) == 16, "BigintCyclesZeroArgs ABI size");
static_assert(sizeof(BigintCyclesScatterArgs) == 96, "BigintCyclesScatterArgs ABI size");
static_assert(sizeof(BigintCyclesMaterializeArgs) == 168, "BigintCyclesMaterializeArgs ABI size");
static_assert(sizeof(BigintCyclesDenseArgs) == 72, "BigintCyclesDenseArgs ABI size");
static_assert(sizeof(BigintCyclesTerminalArgs) == 56, "BigintCyclesTerminalArgs ABI size");
static_assert(sizeof(BigintCyclesCopyArgs) == 64, "BigintCyclesCopyArgs ABI size");

struct ClassDesc {
  const uint32_t* headers;
  uint32_t live;
  uint32_t record_bits;
  uint32_t ports;
  uint32_t words;
  uint32_t expected_flavour;
  uint32_t reg_mask;
  uint32_t has_link;
  uint32_t class_offset;
  uint32_t r_link_off;
  uint32_t tau_off;
  uint32_t eq_link_off;
  uint32_t eq_tau_off;
  F128 alpha_inc;
  F128 alpha_rs1;
  F128 alpha_rs2;
  F128 alpha_rd_pre;
  F128 s_adv;
  F128 s_imm;
};

template <typename T>
BJC_BC_INLINE const T* ptr_ro(uint64_t addr) {
  return reinterpret_cast<const T*>(static_cast<uintptr_t>(addr));
}

template <typename T>
BJC_BC_INLINE T* ptr_rw(uint64_t addr) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
}

BJC_BC_INLINE ClassDesc read_class_desc(const F128* config, uint32_t c) {
  const F128* base = config + kConfigHeaderFields + uint64_t(c) * kClassDescFields;
  const F128 f0 = base[0];
  const F128 f1 = base[1];
  const F128 f2 = base[2];
  ClassDesc d{};
  d.headers = ptr_ro<uint32_t>(f0.lo);
  d.live = static_cast<uint32_t>(f0.hi);
  d.record_bits = static_cast<uint32_t>(f0.hi >> 32);
  d.ports = static_cast<uint32_t>(f1.lo & 0xffffull);
  d.words = static_cast<uint32_t>((f1.lo >> 16) & 0xffffull);
  d.expected_flavour = static_cast<uint32_t>((f1.lo >> 32) & 0xffull);
  d.reg_mask = static_cast<uint32_t>((f1.lo >> 40) & 0xffull);
  d.has_link = static_cast<uint32_t>((f1.lo >> 48) & 0xffull);
  d.class_offset = static_cast<uint32_t>(f1.hi);
  d.r_link_off = static_cast<uint32_t>(f2.lo);
  d.tau_off = static_cast<uint32_t>(f2.lo >> 32);
  d.eq_link_off = static_cast<uint32_t>(f2.hi);
  d.eq_tau_off = static_cast<uint32_t>(f2.hi >> 32);
  d.alpha_inc = base[3];
  d.alpha_rs1 = base[4];
  d.alpha_rs2 = base[5];
  d.alpha_rd_pre = base[6];
  d.s_adv = base[7];
  d.s_imm = base[8];
  return d;
}

BJC_BC_INLINE void build_nibble_from_bit_eq(const F128 eq_bit[64], F128 nibble[256]) {
  for (uint32_t n = 0; n < 16; ++n) {
    const uint32_t b0 = 4 * n;
    for (uint32_t v = 0; v < 16; ++v) {
      F128 acc{0, 0};
      if (v & 1u) acc = f128_add(acc, eq_bit[b0 + 0]);
      if (v & 2u) acc = f128_add(acc, eq_bit[b0 + 1]);
      if (v & 4u) acc = f128_add(acc, eq_bit[b0 + 2]);
      if (v & 8u) acc = f128_add(acc, eq_bit[b0 + 3]);
      nibble[16 * n + v] = acc;
    }
  }
}

BJC_BC_INLINE void stage_nibble_from_image_host(const F128* image, uint64_t bytes_off,
                                                F128 nibble[256]) {
  for (uint32_t i = 0; i < 256; ++i) {
    const uint32_t b = i >> 5;
    const uint32_t hi = (i >> 4) & 1u;
    const uint32_t v = i & 15u;
    nibble[i] = image[bytes_off + uint64_t(b) * 256ull + (hi ? (v << 4) : v)];
  }
}

BJC_BC_INLINE F128 lift_nibble(const F128* nibble, uint64_t word) {
  uint64_t lo = 0, hi = 0;
  if (uint32_t w0 = static_cast<uint32_t>(word)) {
    for (int n = 0; n < 8; ++n) {
      const F128 e = nibble[16 * n + ((w0 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  if (uint32_t w1 = static_cast<uint32_t>(word >> 32)) {
    for (int n = 0; n < 8; ++n) {
      const F128 e = nibble[128 + 16 * n + ((w1 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  return {lo, hi};
}

BJC_BC_INLINE F128 eval_split_eq(const F128* table, uint32_t bits, uint32_t index,
                                 uint64_t zero = 0) {
  if (bits == 0) return {1, 0};
  const uint32_t lo_bits = bits / 2;
  const uint32_t lo_len = 1u << lo_bits;
  const uint32_t lo_mask = lo_len - 1u;
  return f128_mul(table[index & lo_mask], table[lo_len + (index >> lo_bits)], zero);
}

BJC_BC_INLINE uint32_t locate_class(const F128* config, uint32_t num_classes, uint32_t idx,
                                    ClassDesc* out_desc) {
  for (uint32_t c = 0; c < num_classes; ++c) {
    const ClassDesc d = read_class_desc(config, c);
    if (idx >= d.class_offset && idx < d.class_offset + d.live) {
      *out_desc = d;
      return c;
    }
  }
  return num_classes;
}

BJC_BC_INLINE void load_trace_sources(const BigintCyclesTraceArgs& trace, const F128* nibble,
                                      uint64_t raw_cycle, F128 out[kNumSources]) {
  const uint64_t cycle = raw_cycle < trace.prefix ? raw_cycle : trace.prefix;
  for (int w = 0; w < 4; ++w) {
    const uint64_t word = ptr_ro<uint64_t>(trace.words[w])[cycle];
    out[w] = lift_nibble(nibble, word);
  }
  const uint32_t row = ptr_ro<uint32_t>(trace.index)[cycle];
  if (uint64_t(row) < trace.row_count) {
    const F128* img = ptr_ro<F128>(trace.image);
    const uint64_t base = trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;
    out[4] = ((img[base + 4].hi & 2ull) != 0ull) ? F128{1, 0} : F128{0, 0};
    out[5] = img[base + 0];
  } else {
    out[4] = {0, 0};
    out[5] = {0, 0};
  }
}

BJC_BC_INLINE uint32_t reg_endpoint_index(uint32_t reg_mask, uint32_t reg_slot) {
  uint32_t seen = 0;
  for (uint32_t bit = 0; bit < 3; ++bit) {
    if ((reg_mask >> bit) & 1u) {
      if (seen == reg_slot) return bit;  // Rs1=0, Rs2=1, RdPre=2
      ++seen;
    }
  }
  return 0;
}

}  // namespace bigint_cycles
}  // namespace bjc

#undef BJC_BC_INLINE
