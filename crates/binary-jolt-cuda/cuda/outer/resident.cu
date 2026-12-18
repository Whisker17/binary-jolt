// LaneSplit from the expanded trace and the first committed sheet.
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include "preload.cuh"
#include "resident_words.cuh"

namespace {

constexpr unsigned THREADS = 256;
constexpr unsigned MAX_BLOCKS = 4096;
constexpr unsigned WARP = 32;
constexpr unsigned WARPS = THREADS / WARP;
constexpr unsigned TILE = 512;
constexpr unsigned SMEM_TAIL_WORDS = 3072;
constexpr unsigned ROW_WORDS = 4;
constexpr unsigned LANE_ROWS = 64;
constexpr unsigned ROW_PATCH_FIELDS = 1 + 3 * LANE_ROWS;
constexpr unsigned BYTECODE_WORDS = 5;
constexpr unsigned LINE_WORDS = 9;
constexpr unsigned MAX_CHUNKS = 12;

static_assert(TILE % WARP == 0 && THREADS % WARP == 0);

enum Rail : unsigned { NONE, ADDER, AND, COMPARE };
constexpr unsigned RAIL_MASK = 3;
constexpr unsigned VALID = 1 << 2;
constexpr unsigned STORE = 1 << 3;
constexpr unsigned BRANCH = 1 << 4;
constexpr unsigned STORE_FORM = 1 << 5;
constexpr unsigned DIRECT_PC = 1 << 6;
constexpr unsigned IDENTITY_RD = 1 << 7;
constexpr unsigned IDENTITY_NEXT_PC = 1 << 8;
constexpr unsigned STATIC_NEXT_PC_SHIFT = 9;
constexpr unsigned NEEDS_POSITION = 1 << 11;
constexpr unsigned CROSSING_MASK_SHIFT = 12;
constexpr uint64_t DIRECT_FORM = uint64_t(1) << 63;

// Sources in binary_jolt_arith::decode::Source declaration order.
enum Source : unsigned {
  RS1, RS2, RD_WRITE, IMM, FALL_THROUGH, TARGET, PC, NEXT_PC, INC, RAM_READ,
  RAM_ADDRESS, POS, KEYS_DIFFER, SHOULD_BRANCH, JALR_LOW_BIT, ONE, RD_PRE,
  PREV_ADDRESS, PREV_FT2, LOWEST_ADDRESS,
};

struct Buffers {
  const uint64_t* rows;
  const uint64_t* trace[8];
  const uint32_t* index;
  const uint64_t* descriptor;
  uint64_t* words;
  uint8_t* flags;
  ulonglong2* status;
  ulonglong2* patches;
};

struct Args {
  Buffers buffers;
  uint64_t cycles;
  uint64_t bytecode_rows;
  uint64_t lowest_address;
  uint64_t branch;
  uint64_t control_mask;
  uint32_t delayed;
  uint32_t keys_differ;
  uint32_t should_branch;
  uint32_t jalr_low_bit;
  uint32_t ram_chunks;
  uint32_t ram[MAX_CHUNKS];
  uint32_t pos[2];
  uint32_t patch_limit;
  uint32_t variants;
  uint32_t descriptor_words;
  uint32_t crossing_bit;
  uint32_t crossings_bound;
  const uint32_t* crossings[2];
  const uint32_t* history_fault;
};

struct Bytecode {
  uint64_t variant_exit;
  uint64_t imm;
  uint64_t fall_through;
  uint64_t target;
  uint64_t pc;
};

struct Line {
  uint64_t tags;
  uint64_t left;
  uint64_t right;
  uint64_t out;
  uint64_t rd;
  uint64_t next_pc;
  uint64_t control;
  uint64_t shift;
  uint64_t access;
};

static_assert(sizeof(Args) == 280 && sizeof(ulonglong2) == 16);
static_assert(sizeof(Bytecode) == BYTECODE_WORDS * sizeof(uint64_t));
static_assert(sizeof(Line) == LINE_WORDS * sizeof(uint64_t));

__host__ __device__ __forceinline__ unsigned resident_blocks(uint64_t cycles) {
  const uint64_t total_steps = (cycles + THREADS - 1) / THREADS;
  return unsigned(total_steps < MAX_BLOCKS ? total_steps : MAX_BLOCKS);
}

__host__ __device__ __forceinline__ uint64_t resident_steps_per_block(uint64_t cycles,
                                                                      unsigned blocks) {
  const uint64_t total_steps = (cycles + THREADS - 1) / THREADS;
  return (total_steps + blocks - 1) / blocks;
}

__device__ __forceinline__ uint64_t ldg64(const uint64_t* p) {
  return uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(p)));
}

__device__ __forceinline__ uint64_t desc_read(const uint64_t* descriptor, const uint64_t* smem_tail,
                                              uint64_t tail_base, uint32_t smem_tail_len,
                                              uint64_t idx) {
  const uint64_t rel = idx - tail_base;
  if (smem_tail && rel < smem_tail_len) return smem_tail[rel];
  return ldg64(descriptor + idx);
}

__device__ __forceinline__ uint64_t bit(const uint64_t* row, unsigned column) {
  return (ldg64(row + (column / 64)) >> (column % 64)) & 1u;
}

__device__ __forceinline__ uint64_t indicators(const uint64_t* row, uint32_t chunk) {
  const unsigned start = chunk & 255;
  const unsigned offset = start % 64;
  const unsigned column = start / 64;
  const unsigned count = (1u << (chunk >> 16)) - 1;
  uint64_t bits = ldg64(row + column) >> offset;
  if (offset + count > 64 && column + 1 < ROW_WORDS) bits |= ldg64(row + column + 1) << (64 - offset);
  return bits & ((uint64_t(1) << count) - 1);
}

// For zero or one stored indicator, this is the layout's XOR-linear digit.
__device__ __forceinline__ unsigned digit(uint64_t stored) {
  return 64 - __clzll(stored);
}

__device__ __forceinline__ bool multiple(uint64_t stored) {
  return (stored & (stored - 1)) != 0;
}

struct CycleSources {
  const Args& args;
  const uint64_t* smem_tail;
  uint64_t tail_base;
  uint32_t smem_tail_len;
  const uint64_t* row;
  const uint64_t* code_words;
  uint64_t cycle;
  unsigned pos;
  bool store;
  bool& malformed;

  __device__ __forceinline__ uint64_t ram_address() const {
    uint64_t index = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < args.ram_chunks; ++i) {
      const uint32_t chunk = args.ram[i];
      const uint64_t stored = indicators(row, chunk);
      malformed |= multiple(stored);
      index |= uint64_t(digit(stored)) << shift;
      shift += chunk >> 16;
    }
    return (index << 3) ^ (pos & 7);
  }

  __device__ __forceinline__ uint64_t get(unsigned source) const {
    switch (source) {
      case RS1: return ldg64(args.buffers.trace[0] + cycle);
      case RS2: return ldg64(args.buffers.trace[1] + cycle);
      case RD_WRITE:
        return ldg64(args.buffers.trace[2] + cycle) ^
               (store ? 0 : ldg64(args.buffers.trace[5] + cycle));
      case IMM: return ldg64(code_words + 1);
      case FALL_THROUGH: return ldg64(code_words + 2);
      case TARGET: return ldg64(code_words + 3);
      case PC: return ldg64(code_words + 4);
      case NEXT_PC: return ldg64(args.buffers.trace[4] + cycle);
      case INC: return ldg64(row);
      case RAM_READ: return ldg64(args.buffers.trace[3] + cycle);
      case RAM_ADDRESS: return ram_address();
      case POS: return pos;
      case KEYS_DIFFER: return bit(row, args.keys_differ);
      case SHOULD_BRANCH: return bit(row, args.should_branch);
      case JALR_LOW_BIT: return bit(row, args.jalr_low_bit);
      case ONE: return 1;
      case RD_PRE: return ldg64(args.buffers.trace[2] + cycle);
      case PREV_ADDRESS: return args.delayed ? ldg64(args.buffers.trace[6] + cycle) : 0;
      case PREV_FT2: return args.delayed ? ldg64(args.buffers.trace[7] + cycle) : 0;
      case LOWEST_ADDRESS: return args.lowest_address;
      default: malformed = true; return 0;
    }
  }
};

__device__ __forceinline__ uint64_t eval(const CycleSources& sources, uint64_t form) {
  if (!form) return 0;
  if (form & DIRECT_FORM) {
    if ((form ^ DIRECT_FORM) > LOWEST_ADDRESS) {
      sources.malformed = true;
      return 0;
    }
    return sources.get(uint8_t(form));
  }
  const uint64_t start = uint32_t(form);
  const unsigned count = unsigned(form >> 32);
  if (start + count > sources.args.descriptor_words) {
    sources.malformed = true;
    return 0;
  }
  uint64_t value = 0;
  for (unsigned i = 0; i < count; ++i) {
    const uint64_t term = desc_read(sources.args.buffers.descriptor, sources.smem_tail,
                                    sources.tail_base, sources.smem_tail_len, start + i);
    const uint64_t source = sources.get(uint8_t(term));
    // A whole-word XOR term has zero offsets, length 64 and no fill.
    if ((term >> 8) == (64u << 16)) {
      value ^= source;
      continue;
    }
    const unsigned from = uint8_t(term >> 8);
    const unsigned to = uint8_t(term >> 16);
    const unsigned len = uint8_t(term >> 24);
    const uint64_t fill = term >> 32;
    if (!len || to + len > 64 || from >= 64 || (!fill && from + len > 64) || fill > 1) {
      sources.malformed = true;
      return 0;
    }
    const uint64_t word = source >> from;
    const uint64_t mask = ~uint64_t(0) >> (64 - len);
    value ^= ((fill ? 0 - (word & 1) : word) & mask) << to;
  }
  return value;
}

enum Class { REGULAR, IRREGULAR, MALFORMED };

// Pass 1 evaluator: reads `Line` and forms from `smem_tail`, folds residuals
// sequentially into one 64-bit word, and returns `(flags, a, b)` for warp-coalesced stores.
__device__ __forceinline__ Class pack_regular(const Args& args, const uint64_t* smem_tail,
                                              uint64_t tail_base, uint32_t smem_tail_len,
                                              uint64_t cycle, unsigned placed, uint8_t& out_flags,
                                              uint64_t& out_a, uint64_t& out_b) {
  const Buffers& buffers = args.buffers;
  const unsigned index = __ldg(buffers.index + cycle);
  if (index >= args.bytecode_rows) return MALFORMED;
  const uint64_t* code_words = buffers.descriptor + uint64_t(index) * BYTECODE_WORDS;
  const uint64_t variant_exit = ldg64(code_words);
  const uint64_t variant = variant_exit >> 1;
  if (!variant || variant > args.variants) return MALFORMED;
  const uint64_t line_base = tail_base + (variant - 1) * LINE_WORDS;
  auto line_word = [&](unsigned field) {
    return desc_read(buffers.descriptor, smem_tail, tail_base, smem_tail_len, line_base + field);
  };
  const unsigned tags = unsigned(line_word(0));
  if (!(tags & VALID) || line_word(7) > args.descriptor_words - 64 ||
      line_word(8) > args.descriptor_words - 8)
    return MALFORMED;

  const uint64_t next_pc_val = ldg64(buffers.trace[4] + cycle);
  // A line with only RdWrite = 0 and NextPC = PC has no committed source.
  if (!placed && (tags & DIRECT_PC) && !(variant_exit & 1) &&
      ldg64(buffers.trace[2] + cycle) == ldg64(buffers.trace[5] + cycle) &&
      next_pc_val == ldg64(code_words + 4)) {
    out_flags = LANE_ZERO;
    return REGULAR;
  }

  const uint64_t* row = buffers.rows + cycle * ROW_WORDS;
  unsigned pos = 0;
  if (tags & NEEDS_POSITION) {
    const uint64_t low = indicators(row, args.pos[0]);
    const uint64_t high = indicators(row, args.pos[1]);
    if (multiple(low) || multiple(high)) return MALFORMED;
    pos = digit(low) | (digit(high) << 3);
  }
  bool malformed = false;
  const CycleSources sources{
      args, smem_tail, tail_base, smem_tail_len, row, code_words, cycle, pos, bool(tags & STORE),
      malformed};

  uint64_t residual = 0;
  {
    uint64_t next_pc = 0;
    if (!(tags & IDENTITY_NEXT_PC)) {
      const unsigned pc = (tags >> STATIC_NEXT_PC_SHIFT) & 3;
      const uint64_t expected = pc ? ldg64(code_words + pc + 1) : eval(sources, line_word(5));
      next_pc = next_pc_val ^ expected;
    }
    if ((variant_exit & 1) != ((tags & BRANCH) && bit(row, args.should_branch))) {
      next_pc ^= eval(sources, args.branch);
    }
    residual |= next_pc;
  }
  {
    const unsigned expected_crossing = (tags >> (CROSSING_MASK_SHIFT + (pos & 7))) & 1;
    const uint64_t control_form = eval(sources, line_word(6));
    const unsigned crossing = (expected_crossing ^ placed) * args.crossing_bit;
    residual |= (control_form ^ crossing) & args.control_mask;
  }
  {
    uint64_t rd = (tags & IDENTITY_RD) ? 0 : (sources.get(RD_WRITE) ^ eval(sources, line_word(4)));
    uint64_t ram = (tags & STORE) ? ldg64(row) : 0;
    const uint64_t shift_base = line_word(7);
    if (shift_base) {
      const uint64_t sf =
          desc_read(buffers.descriptor, smem_tail, tail_base, smem_tail_len, shift_base + pos);
      rd ^= eval(sources, sf);
    }
    const uint64_t access_base = line_word(8);
    if (access_base) {
      const uint64_t af = desc_read(buffers.descriptor, smem_tail, tail_base, smem_tail_len,
                                    access_base + (pos & 7));
      const uint64_t access = eval(sources, af);
      if (tags & STORE_FORM) ram ^= access;
      else rd ^= access;
    }
    residual |= rd | ram;
  }
  const bool bad_residual = (residual != 0);

  uint64_t a = 0, b = 0, c = 0;
  unsigned right_bit = 0, less_than = 0;
  const auto rail = Rail(tags & RAIL_MASK);
  if (rail != NONE) {
    const uint64_t left = eval(sources, line_word(1));
    const uint64_t right = eval(sources, line_word(2));
    const uint64_t out = eval(sources, line_word(3));
    if (rail == ADDER) {
      const uint64_t low_bits = ~uint64_t(0) >> 1;
      const uint64_t carry = left ^ right ^ out;
      a = (right ^ out) & low_bits;
      b = left ^ out;
      c = (carry & low_bits) ^ (carry >> 1) ^ ((carry & 1) << 63);
    } else if (rail == AND) {
      a = left;
      b = right;
      c = out;
    } else {
      const uint64_t hot = uint64_t(1) << pos;
      c = left ^ right;
      a = 0 - bit(row, args.keys_differ);
      b = (c & (hot - 1)) ^ hot;
      right_bit = unsigned((right >> pos) & 1);
      less_than = unsigned(out & 1);
    }
  }
  if (malformed) return MALFORMED;
  const bool irregular = bad_residual || ((a & b) ^ c) || ((a & right_bit) ^ less_than) ||
                         (right_bit && a != 0 && a != ~uint64_t(0));
  if (irregular) {
    out_flags = LANE_IRREGULAR;
    return IRREGULAR;
  }
  out_flags = resident_flags(a, b, right_bit, less_than);
  out_a = a;
  out_b = b;
  return REGULAR;
}

// Pass 2 patch writer: runs only on rare irregular cycles.
__device__ __noinline__ void pack_write(const Args& args, uint64_t cycle, unsigned placed,
                                        uint64_t slot) {
  const Buffers& buffers = args.buffers;
  const unsigned index = __ldg(buffers.index + cycle);
  if (index >= args.bytecode_rows) return;
  const uint64_t* code_words = buffers.descriptor + uint64_t(index) * BYTECODE_WORDS;
  const uint64_t variant_exit = ldg64(code_words);
  const uint64_t variant = variant_exit >> 1;
  if (!variant || variant > args.variants) return;
  const uint64_t tail_base = args.bytecode_rows * BYTECODE_WORDS;
  const auto* lines = reinterpret_cast<const Line*>(buffers.descriptor + tail_base);
  const Line line = lines[variant - 1];
  const unsigned tags = unsigned(line.tags);
  if (!(tags & VALID) || line.shift > args.descriptor_words - 64 ||
      line.access > args.descriptor_words - 8)
    return;

  const uint64_t* row = buffers.rows + cycle * ROW_WORDS;
  unsigned pos = 0;
  if (tags & NEEDS_POSITION) {
    const uint64_t low = indicators(row, args.pos[0]);
    const uint64_t high = indicators(row, args.pos[1]);
    if (multiple(low) || multiple(high)) return;
    pos = digit(low) | (digit(high) << 3);
  }
  bool malformed = false;
  const CycleSources sources{
      args, nullptr, tail_base, 0, row, code_words, cycle, pos, bool(tags & STORE), malformed};
  uint64_t rd = (tags & IDENTITY_RD) ? 0 : sources.get(RD_WRITE) ^ eval(sources, line.rd);
  uint64_t next_pc = 0;
  if (!(tags & IDENTITY_NEXT_PC)) {
    const unsigned pc = (tags >> STATIC_NEXT_PC_SHIFT) & 3;
    const uint64_t expected = pc ? ldg64(code_words + pc + 1) : eval(sources, line.next_pc);
    next_pc = sources.get(NEXT_PC) ^ expected;
  }
  uint64_t ram = (tags & STORE) ? sources.get(INC) : 0;
  if (line.shift) rd ^= eval(sources, ldg64(buffers.descriptor + line.shift + pos));
  if (line.access) {
    const uint64_t access = eval(sources, ldg64(buffers.descriptor + line.access + (pos & 7)));
    if (tags & STORE_FORM) ram ^= access;
    else rd ^= access;
  }
  if ((variant_exit & 1) != ((tags & BRANCH) && sources.get(SHOULD_BRANCH))) {
    next_pc ^= eval(sources, args.branch);
  }
  const unsigned expected_crossing = (tags >> (CROSSING_MASK_SHIFT + (pos & 7))) & 1;
  const uint64_t control_form = eval(sources, line.control);
  const unsigned crossing = (expected_crossing ^ placed) * args.crossing_bit;
  const uint64_t control = (control_form ^ crossing) & args.control_mask;
  const uint64_t residual = rd | ram | next_pc | control;

  uint64_t a = 0, b = 0, c = 0;
  unsigned right_bit = 0, less_than = 0;
  const auto rail = Rail(tags & RAIL_MASK);
  if (rail != NONE) {
    const uint64_t left = eval(sources, line.left);
    const uint64_t right = eval(sources, line.right);
    const uint64_t out = eval(sources, line.out);
    if (rail == ADDER) {
      const uint64_t low_bits = ~uint64_t(0) >> 1;
      const uint64_t carry = left ^ right ^ out;
      a = (right ^ out) & low_bits;
      b = left ^ out;
      c = (carry & low_bits) ^ (carry >> 1) ^ ((carry & 1) << 63);
    } else if (rail == AND) {
      a = left;
      b = right;
      c = out;
    } else {
      const uint64_t hot = uint64_t(1) << pos;
      c = left ^ right;
      a = 0 - sources.get(KEYS_DIFFER);
      b = (c & (hot - 1)) ^ hot;
      right_bit = unsigned((right >> pos) & 1);
      less_than = unsigned(out & 1);
    }
  }
  if (malformed) return;
  const bool irregular = residual || ((a & b) ^ c) || ((a & right_bit) ^ less_than) ||
                         (right_bit && a != 0 && a != ~uint64_t(0));
  if (!irregular) return;

  auto* patch = buffers.patches + slot * ROW_PATCH_FIELDS;
  patch[0] = make_ulonglong2(cycle, 0);
  const uint64_t small = (control << 1) | less_than;
#pragma unroll 4
  for (unsigned r = 0; r < LANE_ROWS; ++r) {
    const uint64_t bv = ((b >> r) & 1) | (uint64_t(r == 0 && right_bit) << 4);
    const uint64_t cv = ((c >> r) & 1) | (((rd >> r) & 1) << 1) | (((ram >> r) & 1) << 2) |
                        (((next_pc >> r) & 1) << 3) | (((small >> r) & 1) << 4);
    patch[1 + r] = make_ulonglong2((a >> r) & 1, 0);
    patch[1 + LANE_ROWS + r] = make_ulonglong2(bv, 0);
    patch[1 + 2 * LANE_ROWS + r] = make_ulonglong2(cv, 0);
  }
}

__device__ __forceinline__ uint64_t* counts(const Args& args) {
  return args.buffers.words + 2 * args.cycles;
}

// Both halves of each little-endian u64 belong to consecutive warps.
__device__ __forceinline__ unsigned placement(const uint32_t* map, uint64_t cycle,
                                               uint64_t cycles) {
  if (!map) return 0;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned bits = (lane == 0 && cycle < cycles) ? __ldg(map + cycle / WARP) : 0;
  return (__shfl_sync(0xffffffffu, bits, 0) >> lane) & 1u;
}

__device__ __forceinline__ unsigned warp_sum_u32(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
#endif
}

template <bool PATCHES>
__global__ __launch_bounds__(THREADS, 4) void binary_jolt_outer_resident(
    const __grid_constant__ Args args) {
  // Failed replay may have cleared both maps, including on a Keccak-only cut.
  // A patch scan must receive a fresh count for every block, even on failure.
  if (args.history_fault && *args.history_fault) {
    if (!threadIdx.x) {
      if constexpr (PATCHES) counts(args)[blockIdx.x] = blockIdx.x ? 0 : (1ull << 32);
      else if (!blockIdx.x) args.buffers.status->x = 1ull << 32;
    }
    return;
  }

  __shared__ uint64_t smem_tail[SMEM_TAIL_WORDS];
  const uint64_t tail_base = args.bytecode_rows * BYTECODE_WORDS;
  const uint64_t tail_words = uint64_t(args.descriptor_words) - tail_base;
  const uint32_t smem_tail_len =
      uint32_t(tail_words < SMEM_TAIL_WORDS ? tail_words : SMEM_TAIL_WORDS);
  for (uint32_t i = threadIdx.x; i < smem_tail_len; i += THREADS) {
    smem_tail[i] = ldg64(args.buffers.descriptor + tail_base + i);
  }
  __syncthreads();

  const uint64_t steps_per_block = resident_steps_per_block(args.cycles, gridDim.x);
  const uint64_t start_cycle = uint64_t(blockIdx.x) * steps_per_block * THREADS;
  const uint64_t limit_cycle = start_cycle + steps_per_block * THREADS;
  const uint64_t end_cycle = limit_cycle < args.cycles ? limit_cycle : args.cycles;

  uint32_t local_irr = 0;
  uint32_t local_bad = 0;

  for (uint64_t step_start = start_cycle; step_start < end_cycle; step_start += THREADS) {
    const uint64_t cycle = step_start + threadIdx.x;
    const bool valid_cycle = cycle < end_cycle;
    const unsigned load = placement(args.crossings[0], cycle, args.cycles);
    const unsigned store = placement(args.crossings[1], cycle, args.cycles);
    Class kind = REGULAR;
    uint8_t flags = LANE_ZERO;
    uint64_t a = 0, b = 0;
    if (valid_cycle) {
      kind = (load && store)
                 ? MALFORMED
                 : pack_regular(args, smem_tail, tail_base, smem_tail_len, cycle, load ^ store,
                                flags, a, b);
    }
    const bool write_word = valid_cycle && kind == REGULAR && flags != LANE_ZERO;
    if (__any_sync(0xffffffffu, write_word)) {
      if (valid_cycle && kind == REGULAR) {
        reinterpret_cast<ulonglong2*>(args.buffers.words)[cycle] =
            write_word ? make_ulonglong2(a, b) : make_ulonglong2(0, 0);
      }
    }
    if (valid_cycle) {
      if (kind == IRREGULAR && (args.crossings[0] || args.crossings[1])) {
        args.buffers.words[2 * cycle] = load ^ store;
      }
      if (kind != MALFORMED) args.buffers.flags[cycle] = flags;
      if (kind == IRREGULAR) ++local_irr;
      else if (kind == MALFORMED) local_bad = 1u;
    }
  }

  const unsigned warp_irr = warp_sum_u32(local_irr);
  const unsigned warp_bad = __any_sync(0xffffffffu, local_bad != 0u) ? 1u : 0u;
  if constexpr (!PATCHES) {
    if ((threadIdx.x & 31u) == 0u && (warp_irr || warp_bad)) {
      atomicAdd(&args.buffers.status->x, (static_cast<unsigned long long>(warp_bad) << 32) | warp_irr);
    }
    return;
  }
  // Reuse `smem_tail[0..WARPS-1]` after all threads finish reading the descriptor tail.
  __syncthreads();
  if ((threadIdx.x & 31u) == 0u) {
    smem_tail[threadIdx.x >> 5] = (uint64_t(warp_bad) << 32) | warp_irr;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    uint32_t total_irr = 0;
    uint32_t any_bad = 0;
#pragma unroll
    for (unsigned w = 0; w < WARPS; ++w) {
      const uint64_t entry = smem_tail[w];
      total_irr += uint32_t(entry);
      any_bad |= uint32_t(entry >> 32);
    }
    counts(args)[blockIdx.x] = (uint64_t(any_bad != 0u) << 32) | total_irr;
  }
}

__global__ void scan_tiles(const __grid_constant__ Args args, unsigned blocks) {
  using Scan = cub::BlockScan<uint64_t, TILE>;
  __shared__ Scan::TempStorage temp;
  const unsigned i = blockIdx.x * TILE + threadIdx.x;
  uint64_t* entries = counts(args);
  const uint64_t value = i < blocks ? entries[i] : 0;
  uint64_t offset, sum;
  Scan(temp).ExclusiveSum(value, offset, sum);
  if (i < blocks) entries[i] = (value << 32) | uint32_t(offset);
  if (threadIdx.x == 0) entries[blocks + blockIdx.x] = sum;
}

// A short grid is its own tile. Otherwise only tile totals cross this block.
__global__ void patch_offsets(const __grid_constant__ Args args, unsigned blocks) {
  using Scan = cub::BlockScan<uint64_t, THREADS>;
  __shared__ Scan::TempStorage temp;
  const bool tiled = blocks > TILE;
  uint64_t* entries = counts(args) + (tiled ? blocks : 0);
  const unsigned length = tiled ? (blocks + TILE - 1) / TILE : blocks;
  uint64_t total = 0;
  for (unsigned start = 0; start < length; start += THREADS) {
    const unsigned i = start + threadIdx.x;
    const uint64_t value = i < length ? entries[i] : 0;
    uint64_t offset, sum;
    Scan(temp).ExclusiveSum(value, offset, sum);
    if (i < length) entries[i] = (value << 32) | uint32_t(total + offset);
    total += sum;
    __syncthreads();
  }
  if (threadIdx.x == 0) *args.buffers.status = make_ulonglong2(total, 0);
}

__global__ void patch_rows(const __grid_constant__ Args args, unsigned blocks) {
  const uint64_t total = args.buffers.status->x;
  if (!total || total > args.patch_limit) return;
  const uint64_t entry = counts(args)[blockIdx.x];
  if ((entry >> 32) == 0) return;

  const uint64_t steps_per_block = resident_steps_per_block(args.cycles, blocks);
  const uint64_t start_cycle = uint64_t(blockIdx.x) * steps_per_block * THREADS;
  const uint64_t limit_cycle = start_cycle + steps_per_block * THREADS;
  const uint64_t end_cycle = limit_cycle < args.cycles ? limit_cycle : args.cycles;
  unsigned base = (blocks > TILE ? uint32_t(counts(args)[blocks + blockIdx.x / TILE]) : 0u) +
                  uint32_t(entry);

  using Scan = cub::BlockScan<unsigned, THREADS>;
  __shared__ Scan::TempStorage temp;
  for (uint64_t step_start = start_cycle; step_start < end_cycle; step_start += THREADS) {
    const uint64_t cycle = step_start + threadIdx.x;
    const unsigned irregular =
        (cycle < end_cycle && args.buffers.flags[cycle] == LANE_IRREGULAR) ? 1u : 0u;
    if (__syncthreads_count(irregular) == 0) continue;
    unsigned rank = 0;
    unsigned step_total = 0;
    Scan(temp).ExclusiveSum(irregular, rank, step_total);
    if (irregular) {
      const unsigned placed =
          (args.crossings[0] || args.crossings[1]) ? unsigned(args.buffers.words[2 * cycle]) : 0u;
      pack_write(args, cycle, placed, base + rank);
    }
    base += step_total;
    __syncthreads();
  }
}

}  // namespace

extern "C" int bjg_outer_resident(const Args* args, cudaStream_t stream) {
  if (!args->cycles || args->cycles > UINT32_MAX || !args->bytecode_rows ||
      args->crossings_bound != args->delayed || bool(args->history_fault) != bool(args->delayed) ||
      (!args->delayed && (args->crossings[0] || args->crossings[1])) ||
      !args->variants || args->ram_chunks > MAX_CHUNKS || args->patch_limit > args->cycles ||
      args->descriptor_words < 64 || args->bytecode_rows > args->descriptor_words / BYTECODE_WORDS ||
      args->bytecode_rows * BYTECODE_WORDS + uint64_t(args->variants) * LINE_WORDS >
          args->descriptor_words) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned blocks = resident_blocks(args->cycles);
  if (!args->patch_limit) {
    const auto clear = cudaMemsetAsync(args->buffers.status, 0, sizeof(ulonglong2), stream);
    if (clear != cudaSuccess) return int(clear);
    binary_jolt_outer_resident<false><<<blocks, THREADS, 0, stream>>>(*args);
    return int(cudaGetLastError());
  }
  binary_jolt_outer_resident<true><<<blocks, THREADS, 0, stream>>>(*args);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return int(error);
  if (blocks > TILE) {
    scan_tiles<<<(blocks + TILE - 1) / TILE, TILE, 0, stream>>>(*args, blocks);
    if (auto error = cudaGetLastError(); error != cudaSuccess) return int(error);
  }
  patch_offsets<<<1, THREADS, 0, stream>>>(*args, blocks);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return int(error);
  patch_rows<<<blocks, THREADS, 0, stream>>>(*args, blocks);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_outer_resident() {
  return binary_jolt_preload(binary_jolt_outer_resident<false>, binary_jolt_outer_resident<true>,
                             scan_tiles, patch_offsets, patch_rows);
}
