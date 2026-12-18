// Trace expansion on the proof arena: the six (Zicclsm: eight) trace words and
// the bytecode index of every cycle, decoded from the resident committed rows,
// a static bytecode table, per-segment register checkpoints, a RAM-read tape
// and a patch list. `src/device/expand/host.rs` builds the inputs and holds the
// same algorithm as `run_reference`, which the host-model tests compare with
// the CPU's trace words.
//
// One warp expands one segment of `segment` cycles, 32 cycles per step. Within
// a step the register file and the word-0 RAM carry are chained through shared
// memory: a lane reads register `r` as the segment state XOR the `Inc` of every
// earlier lane of the step that writes `r`, which is the sequential replay.

#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kExpandWarps = 8;
constexpr unsigned kExpandThreads = kExpandWarps * 32;
constexpr unsigned kRegisters = 32;
constexpr unsigned kNoWrite = kRegisters;
constexpr unsigned kCheckpointWords = kRegisters + 2;
constexpr unsigned kMaxChunks = 12;
constexpr unsigned kWords = 8;
constexpr unsigned kSheetColumns = 256;
constexpr unsigned kPatchThreads = 256;
constexpr unsigned FULL = 0xffffffffu;

}  // namespace

// `ExpandArgs` in `src/device/ffi.rs`. Chunks pack `start | bits << 16`, the
// start being the absolute committed column of the chunk's first indicator.
struct ExpandArgs {
  const uint64_t* rows;
  const uint64_t* statics;
  uint64_t* checkpoints;
  const uint64_t* explicit_bits;
  const uint64_t* tape;
  const uint64_t* patches;
  uint64_t* words[kWords];
  uint32_t* index;
  uint64_t* ram_trace;
  uint64_t cycles;
  uint64_t statics_rows;
  uint64_t tape_len;
  uint64_t patch_count;
  uint64_t last_next_pc;
  uint32_t segment;
  uint32_t word_count;
  uint32_t bytecode_chunks;
  uint32_t ram_chunks;
  uint32_t bytecode[kMaxChunks];
  uint32_t ram[kMaxChunks];
  uint32_t pos[2];
  uint32_t blocks;
  uint32_t patch_blocks;
  uint64_t prefix;
  uint64_t suffix_words[kWords];
  uint32_t suffix_index;
  uint32_t suffix_pad;
  const uint64_t* checkpoint_updates;
};
static_assert(sizeof(ExpandArgs) == 384);

namespace {

// Bit `k - 1` of the result is stored indicator `k` (`Chunk::stored`).
__device__ __forceinline__ uint64_t stored(const uint64_t* row, uint32_t chunk) {
  const unsigned start = (chunk & 0xffffu) % kSheetColumns;
  const unsigned bits = chunk >> 16;
  const unsigned indicators = (1u << bits) - 1;
  const unsigned offset = start % 64;
  const unsigned word = start / 64;
  uint64_t value = row[word] >> offset;
  if (offset + indicators > 64 && word + 1 < 4) value |= row[word + 1] << (64 - offset);
  return value & ((uint64_t(1) << indicators) - 1);
}

// `Chunk::mask`: bit `k - 1` is set when digit `k` has digit bit `i`.
__device__ __forceinline__ uint64_t digit_mask(unsigned i) {
  switch (i) {
    case 0: return 0x5555555555555555ull;
    case 1: return 0x6666666666666666ull;
    case 2: return 0x7878787878787878ull;
    case 3: return 0x7f807f807f807f80ull;
    case 4: return 0x7fff80007fff8000ull;
    case 5: return 0x7fffffff80000000ull;
    default: return 0;
  }
}

// The parity decode of `Layout::bytecode_index` and its kin, with each chunk
// read from its own sheet's row of cycle `cycle`. The loops unroll so that the
// chunk table stays in the parameter bank.
template <unsigned N>
__device__ __forceinline__ uint64_t decode(const ExpandArgs& a, uint64_t cycle,
                                           const uint32_t (&chunks)[N], uint32_t count) {
  uint64_t out = 0;
  unsigned from = 0;
#pragma unroll
  for (unsigned c = 0; c < N; ++c) {
    if (c < count) {
      const uint32_t chunk = chunks[c];
      const uint64_t sheet = (chunk & 0xffffu) / kSheetColumns;
      const uint64_t value = stored(a.rows + (sheet * a.cycles + cycle) * 4, chunk);
      const unsigned bits = chunk >> 16;
      if ((value & (value - 1)) == 0) {
        out |= uint64_t(64 - __clzll(value)) << from;
      } else {
#pragma unroll
        for (unsigned i = 0; i < 6; ++i) {
          if (i < bits) out |= uint64_t(__popcll(value & digit_mask(i)) & 1) << (from + i);
        }
      }
      from += bits;
    }
  }
  return out;
}

struct Static {
  uint64_t pc;
  uint64_t fall_through;
  uint64_t registers;
};

__device__ __forceinline__ Static fetch(const ExpandArgs& a, uint64_t index) {
  if (index >= a.statics_rows) return {0, 0, 0};
  const uint64_t* row = a.statics + 3 * index;
  return {row[0], row[1], row[2]};
}

// Two cycles per field, with the store flag in bit 63 of each word.
__device__ __forceinline__ uint64_t packed_ram(uint64_t index, bool store) {
  return index | (uint64_t(store) << 63);
}

// The RAM address router source `ram_index << 3 ^ pos & 7` of `cycle`.
__device__ __forceinline__ uint64_t address(const ExpandArgs& a, uint64_t cycle) {
  return (decode(a, cycle, a.ram, a.ram_chunks) << 3) ^ (decode(a, cycle, a.pos, 2) & 7);
}

__device__ __forceinline__ uint64_t fall_through(const ExpandArgs& a, uint64_t cycle) {
  return fetch(a, decode(a, cycle, a.bytecode, a.bytecode_chunks)).fall_through;
}

struct WarpShared {
  uint64_t state[kRegisters];
  uint64_t inc[32];
  uint64_t value[32];
  uint32_t writers[kRegisters];
};

// The XOR of `inc` over the lanes in `lanes`.
__device__ __forceinline__ uint64_t xor_lanes(const WarpShared& s, uint32_t lanes) {
  uint64_t x = 0;
  while (lanes != 0) {
    x ^= s.inc[__ffs(lanes) - 1];
    lanes &= lanes - 1;
  }
  return x;
}

__device__ __forceinline__ uint64_t read_register(const WarpShared& s, unsigned r,
                                                  uint32_t before) {
  if (r == 0) return 0;
  return s.state[r] ^ xor_lanes(s, s.writers[r] & before);
}

template <bool Delayed>
__global__ void __launch_bounds__(kExpandThreads)
    binary_jolt_expand(const __grid_constant__ ExpandArgs a) {
  __shared__ WarpShared shared[kExpandWarps];
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;
  WarpShared& s = shared[warp];
  const uint64_t segment = uint64_t(blockIdx.x) * kExpandWarps + warp;
  const uint64_t begin = segment * a.segment;
  if (begin >= a.prefix) return;
  const uint64_t end = begin + a.segment < a.prefix ? begin + a.segment : a.prefix;
  uint64_t* checkpoint = a.checkpoints + segment * kCheckpointWords;
  if (a.checkpoint_updates != nullptr) {
    // One bit per mutable word, from x1 through the RAM carry and tape offset.
    const uint64_t header = a.checkpoint_updates[segment];
    const uint64_t offset = header >> (kCheckpointWords - 1);
    for (unsigned bit = lane; bit < kCheckpointWords - 1; bit += 32) {
      const uint64_t flag = uint64_t(1) << bit;
      if (header & flag) {
        const unsigned rank = __popcll(header & (flag - 1));
        checkpoint[bit + 1] = a.checkpoint_updates[offset + rank];
      }
    }
    __syncwarp();
  }
  s.state[lane] = lane == 0 ? 0 : checkpoint[lane];
  uint64_t carry = checkpoint[kRegisters];
  uint64_t offset = checkpoint[kRegisters + 1];
  // Cycle `begin - 1`'s address and fall-through PC, and `begin - 2`'s.
  uint64_t previous_address = Delayed && begin >= 1 ? address(a, begin - 1) : 0;
  uint64_t previous_ft1 = Delayed && begin >= 1 ? fall_through(a, begin - 1) : 0;
  uint64_t previous_ft2 = Delayed && begin >= 2 ? fall_through(a, begin - 2) : 0;
  const uint32_t before = (1u << lane) - 1;
  for (uint64_t base = begin; base < end; base += 32) {
    const uint64_t cycle = base + lane;
    const bool valid = cycle < end;
    uint64_t inc = 0, ram_index = 0, pos = 0, bytecode = 0;
    if (valid) {
      inc = a.rows[cycle * 4];
      bytecode = decode(a, cycle, a.bytecode, a.bytecode_chunks);
      ram_index = decode(a, cycle, a.ram, a.ram_chunks);
      if constexpr (Delayed) pos = decode(a, cycle, a.pos, 2);
    }
    const Static fetched = fetch(a, bytecode);
    const unsigned rs1 = unsigned(fetched.registers) & 31;
    const unsigned rs2 = unsigned(fetched.registers >> 8) & 31;
    const unsigned rd = unsigned(fetched.registers >> 16) & 31;
    const bool store = (fetched.registers >> 24) & 1;
    const unsigned target = (valid && !store && rd != 0) ? rd : kNoWrite;

    s.inc[lane] = inc;
    s.writers[lane] = 0;
    __syncwarp();
    // Lanes that write the same register compute the same mask, and only the
    // lowest of them stores it, so no two lanes write one shared word.
    const uint32_t same = __match_any_sync(FULL, target);
    if (target != kNoWrite && unsigned(__ffs(same) - 1) == lane) s.writers[target] = same;
    __syncwarp();
    const uint64_t rs1_value = read_register(s, rs1, before);
    const uint64_t rs2_value = read_register(s, rs2, before);
    const uint64_t rd_pre = read_register(s, rd, before);

    // RAM read: an explicit cycle takes the next tape word; any other cycle
    // reads the word-0 value that the latest earlier index-0 cycle read.
    const bool explicit_read =
        valid && ((a.explicit_bits[cycle / 64] >> (cycle % 64)) & 1);
    const uint32_t explicit_lanes = __ballot_sync(FULL, explicit_read);
    const uint64_t at = offset + __popc(explicit_lanes & before);
    const uint64_t taped = explicit_read && at < a.tape_len ? a.tape[at] : 0;
    const bool word_zero = valid && ram_index == 0;
    const uint32_t zero_lanes = __ballot_sync(FULL, word_zero);
    const uint32_t explicit_zero = __ballot_sync(FULL, word_zero && explicit_read);
    s.value[lane] = taped;
    __syncwarp();
    const uint32_t earlier = explicit_zero & before;
    const uint64_t carried = earlier != 0 ? s.value[31 - __clz(earlier)] : carry;
    const uint64_t ram_read = explicit_read ? taped : carried;

    // NextPC: the next cycle's fetched PC, or the final PC after the trace.
    uint64_t next_pc = __shfl_down_sync(FULL, fetched.pc, 1);
    if (valid && (lane == 31 || cycle + 1 == end)) {
      next_pc = cycle + 1 < a.cycles
                    ? fetch(a, decode(a, cycle + 1, a.bytecode, a.bytecode_chunks)).pc
                    : a.last_next_pc;
    }
    if constexpr (Delayed) {
      const uint64_t own_address = (ram_index << 3) ^ (pos & 7);
      const uint64_t shifted_address = __shfl_up_sync(FULL, own_address, 1);
      const uint64_t shifted_ft2 = __shfl_up_sync(FULL, fetched.fall_through, 2);
      const uint64_t prev_address = lane == 0 ? previous_address : shifted_address;
      const uint64_t prev_ft2 = lane == 0 ? previous_ft2 : lane == 1 ? previous_ft1 : shifted_ft2;
      if (valid) {
        a.words[6][cycle] = cycle >= 1 ? prev_address : 0;
        a.words[7][cycle] = cycle >= 2 ? prev_ft2 : 0;
      }
      previous_address = __shfl_sync(FULL, own_address, 31);
      previous_ft2 = __shfl_sync(FULL, fetched.fall_through, 30);
      previous_ft1 = __shfl_sync(FULL, fetched.fall_through, 31);
    }

    if (valid) {
      a.words[0][cycle] = rs1_value;
      a.words[1][cycle] = rs2_value;
      a.words[2][cycle] = rd_pre;
      a.words[3][cycle] = ram_read;
      a.words[4][cycle] = next_pc;
      a.words[5][cycle] = inc;
      a.index[cycle] = uint32_t(bytecode);
      if (a.ram_trace != nullptr) {
        a.ram_trace[cycle] = packed_ram(ram_index, store);
      }
    }

    // Advance the segment state past the step.
    if (zero_lanes != 0) carry = __shfl_sync(FULL, ram_read, 31 - __clz(zero_lanes));
    offset += __popc(explicit_lanes);
    const uint64_t written = xor_lanes(s, s.writers[lane]);
    __syncwarp();
    if (lane != 0) s.state[lane] ^= written;
    __syncwarp();
  }
}

__global__ void binary_jolt_expand_suffix(const __grid_constant__ ExpandArgs a) {
  __shared__ uint64_t ram_word;
  if (a.ram_trace != nullptr) {
    if (threadIdx.x == 0) {
      const bool store = (fetch(a, a.suffix_index).registers >> 24) & 1;
      ram_word = packed_ram(decode(a, a.prefix, a.ram, a.ram_chunks), store);
    }
    __syncthreads();
  }
  const uint64_t first = a.prefix + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t cycle = first; cycle < a.cycles; cycle += stride) {
#pragma unroll
    for (unsigned word = 0; word < kWords; ++word) {
      if (word < a.word_count) a.words[word][cycle] = a.suffix_words[word];
    }
    a.index[cycle] = a.suffix_index;
    if (a.ram_trace != nullptr) a.ram_trace[cycle] = ram_word;
  }
}

// Each patch is `(cycle << 3 | word, value)` and overwrites one expanded word.
__global__ void __launch_bounds__(kPatchThreads)
    binary_jolt_expand_patches(const ExpandArgs a) {
  const uint64_t i = uint64_t(blockIdx.x) * kPatchThreads + threadIdx.x;
  if (i >= a.patch_count) return;
  const uint64_t key = a.patches[2 * i];
  const uint64_t cycle = key >> 3;
  const unsigned word = unsigned(key & 7);
  if (cycle < a.cycles && word < a.word_count) a.words[word][cycle] = a.patches[2 * i + 1];
}

}  // namespace

// The expansion grid, then the patch grid when there are patches; stream order
// puts every patch after the word it replaces.
extern "C" int bjg_expand(const ExpandArgs* args, cudaStream_t stream) {
  if (args->blocks == 0 || args->segment == 0 ||
      args->prefix == 0 || args->prefix > args->cycles ||
      (args->segment % 32 != 0 && args->segment != args->cycles) ||
      args->bytecode_chunks > kMaxChunks || args->ram_chunks > kMaxChunks ||
      (args->word_count != 6 && args->word_count != kWords)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->word_count == kWords) {
    binary_jolt_expand<true><<<args->blocks, kExpandThreads, 0, stream>>>(*args);
  } else {
    binary_jolt_expand<false><<<args->blocks, kExpandThreads, 0, stream>>>(*args);
  }
  if (args->prefix < args->cycles) {
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
    const uint64_t needed = (args->cycles - args->prefix + kExpandThreads - 1) / kExpandThreads;
    const unsigned blocks = unsigned(needed < 4096 ? needed : 4096);
    binary_jolt_expand_suffix<<<blocks, kExpandThreads, 0, stream>>>(*args);
  }
  if (args->patch_blocks != 0) {
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
    binary_jolt_expand_patches<<<args->patch_blocks, kPatchThreads, 0, stream>>>(*args);
  }
  return int(cudaGetLastError());
}
