#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BJC_CONT_FN __host__ __device__ __forceinline__
#else
#define BJC_CONT_FN inline
#endif

namespace bjc_continuation {

constexpr uint64_t kMaxCheckpoints = 65539;
constexpr uint64_t kProdMaxSegmentRows = 1024;
constexpr uint32_t kMinSnapshotExponent = 5;
constexpr uint32_t kMaxSnapshotExponent = 31;

// 320-byte source checkpoint: 288-byte Checkpoint (x1..x32, pc, row,
// tape_cursor, word_zero) plus 32-byte cursor/state metadata.
struct SourceCheckpoint {
  uint64_t registers[32];  // x1..x31 at [0..31), x32 at [31].
  uint64_t pc;
  uint64_t row;
  uint64_t tape_cursor;
  uint64_t word_zero;
  uint64_t port_cursor;
  uint64_t post_cursor;
  uint64_t output_len;
  uint64_t flags;  // bit 0: panic latch; upper bits must be zero.
};
static_assert(sizeof(SourceCheckpoint) == 320, "SourceCheckpoint ABI");

// 272-byte CUDA core checkpoint consumed by device replay.
struct CoreCheckpoint {
  uint64_t registers[32];  // x0=0 at [0], x1..x31 at [1..32).
  uint64_t word_zero;
  uint64_t tape_offset;  // tape_cursor - cut_tape_origin.
};
static_assert(sizeof(CoreCheckpoint) == 272, "CoreCheckpoint ABI");

// 32-byte per-checkpoint validation summary kept in C scratch [256, 288) MiB.
struct ValidationSummary {
  uint64_t x32;
  uint64_t abs_row;
  uint64_t rebased_port;
  uint64_t rebased_post;
};
static_assert(sizeof(ValidationSummary) == 32, "ValidationSummary ABI");

struct ValidateArgs {
  const SourceCheckpoint* source;
  const SourceCheckpoint* replacements;
  CoreCheckpoint* cores;
  ValidationSummary* summaries;
  uint32_t* failure_latch;
  uint64_t checkpoint_count;
  uint64_t interior_count;
  uint64_t cut_row_origin;
  uint64_t cut_tape_origin;
  uint64_t cut_port_origin;
  uint64_t cut_post_origin;
  uint64_t cut_rows_end;
  uint64_t cut_tape_end;
  uint64_t cut_port_end;
  uint64_t cut_post_end;
  uint64_t expected_entry_x32;
  uint64_t expected_exit_x32;
  uint64_t max_segment_rows;
  uint32_t replacement_index[2];
  uint32_t replacement_count;
  uint32_t failure_bit;
};
static_assert(sizeof(ValidateArgs) == 160, "ValidateArgs ABI");

struct PackSnapshotArgs {
  const uint64_t* final_ram;
  uint64_t* packed_rows;
  uint64_t* out_used_words;
  uint32_t* failure_latch;
  uint64_t ram_words;
  uint64_t snapshot_words;
  uint32_t expected_exponent;
  uint32_t failure_bit;
};
static_assert(sizeof(PackSnapshotArgs) == 56, "PackSnapshotArgs ABI");

struct AdvicePackArgs {
  const uint8_t* framed_bytes;
  uint64_t* packed_rows;
  uint32_t* failure_latch;
  uint64_t byte_length;
  uint64_t padded_words;
  uint32_t failure_bit;
  uint32_t pad;
};
static_assert(sizeof(AdvicePackArgs) == 48, "AdvicePackArgs ABI");

BJC_CONT_FN void latch_fail(uint32_t* latch, uint32_t bit) {
  if (latch == nullptr) return;
#if defined(__CUDA_ARCH__)
  atomicOr(latch, bit);
#else
  *latch |= bit;
#endif
}

BJC_CONT_FN bool validate_header(const ValidateArgs& a) {
  if (a.checkpoint_count == 0 || a.checkpoint_count > kMaxCheckpoints) return false;
  if (a.replacement_count > 2) return false;
  if (a.interior_count + a.replacement_count != a.checkpoint_count) return false;
  if (a.interior_count > 0 && a.source == nullptr) return false;
  if (a.replacement_count > 0 && a.replacements == nullptr) return false;
  if (a.cores == nullptr || a.max_segment_rows == 0) return false;
  if (a.cut_rows_end < a.cut_row_origin || a.cut_tape_end < a.cut_tape_origin ||
      a.cut_port_end < a.cut_port_origin || a.cut_post_end < a.cut_post_origin) {
    return false;
  }
  for (uint32_t k = 0; k < a.replacement_count; ++k) {
    if (uint64_t(a.replacement_index[k]) >= a.checkpoint_count) return false;
  }
  if (a.replacement_count == 2 && a.replacement_index[0] >= a.replacement_index[1]) {
    return false;
  }
  return true;
}

BJC_CONT_FN const SourceCheckpoint& resolve_checkpoint(const ValidateArgs& a, uint64_t index) {
  uint64_t skipped = 0;
  for (uint32_t k = 0; k < a.replacement_count; ++k) {
    const uint64_t r = a.replacement_index[k];
    if (index == r) return a.replacements[k];
    if (index > r) ++skipped;
  }
  return a.source[index - skipped];
}

BJC_CONT_FN void validate_and_convert_one(const ValidateArgs& a, uint64_t index) {
  const SourceCheckpoint& cp = resolve_checkpoint(a, index);
  bool ok = true;
  if ((cp.pc & 3ull) != 0) ok = false;
  if ((cp.flags & ~1ull) != 0) ok = false;
  if (cp.row < a.cut_row_origin || cp.row > a.cut_rows_end) ok = false;
  if (cp.tape_cursor < a.cut_tape_origin || cp.tape_cursor > a.cut_tape_end) ok = false;
  if (cp.port_cursor < a.cut_port_origin || cp.port_cursor > a.cut_port_end) ok = false;
  if (cp.post_cursor < a.cut_post_origin || cp.post_cursor > a.cut_post_end) ok = false;

  if (index == 0) {
    if (cp.row != a.cut_row_origin || cp.tape_cursor != a.cut_tape_origin ||
        cp.port_cursor != a.cut_port_origin || cp.post_cursor != a.cut_post_origin ||
        cp.registers[31] != a.expected_entry_x32) {
      ok = false;
    }
  }
  if (index + 1 == a.checkpoint_count) {
    if (cp.row != a.cut_rows_end || cp.tape_cursor != a.cut_tape_end ||
        cp.port_cursor != a.cut_port_end || cp.post_cursor != a.cut_post_end ||
        cp.registers[31] != a.expected_exit_x32) {
      ok = false;
    }
  } else {
    const SourceCheckpoint& next = resolve_checkpoint(a, index + 1);
    if ((cp.flags & 1ull) != 0) ok = false;
    if (next.row < cp.row || (next.row - cp.row) > a.max_segment_rows) ok = false;
    if (next.tape_cursor < cp.tape_cursor || next.port_cursor < cp.port_cursor ||
        next.post_cursor < cp.post_cursor || next.output_len < cp.output_len) {
      ok = false;
    }
  }

  CoreCheckpoint core{};
  core.registers[0] = 0;
  for (unsigned r = 0; r < 31; ++r) {
    core.registers[r + 1] = cp.registers[r];
  }
  core.word_zero = cp.word_zero;
  core.tape_offset = cp.tape_cursor >= a.cut_tape_origin ? (cp.tape_cursor - a.cut_tape_origin) : 0;
  a.cores[index] = core;

  if (a.summaries != nullptr) {
    ValidationSummary s{};
    s.x32 = cp.registers[31];
    s.abs_row = cp.row;
    s.rebased_port = cp.port_cursor >= a.cut_port_origin ? (cp.port_cursor - a.cut_port_origin) : 0;
    s.rebased_post = cp.post_cursor >= a.cut_post_origin ? (cp.post_cursor - a.cut_post_origin) : 0;
    a.summaries[index] = s;
  }

  if (!ok) latch_fail(a.failure_latch, a.failure_bit);
}

// Mirrors binary_jolt_pcs::snapshot::Snapshot::word_exponent_for_extent.
BJC_CONT_FN uint32_t word_exponent_for_extent(uint64_t used_words) {
  if (used_words <= (1ull << kMinSnapshotExponent)) return kMinSnapshotExponent;
  uint64_t v = used_words - 1;
  uint32_t bits = 0;
  while (v != 0) {
    v >>= 1;
    ++bits;
  }
  return bits;
}

BJC_CONT_FN bool validate_pack_header(const PackSnapshotArgs& a) {
  if (a.expected_exponent < kMinSnapshotExponent || a.expected_exponent > kMaxSnapshotExponent) {
    return false;
  }
  const uint64_t expected_words = 1ull << a.expected_exponent;
  if (a.snapshot_words != expected_words) return false;
  if (a.packed_rows == nullptr || a.out_used_words == nullptr) return false;
  if (a.ram_words > 0 && a.final_ram == nullptr) return false;
  return true;
}

BJC_CONT_FN uint64_t pack_advice_word(const uint8_t* bytes, uint64_t byte_length, uint64_t word_idx) {
  const uint64_t start = word_idx * 8;
  if (start >= byte_length) return 0;
  uint64_t remaining = byte_length - start;
  if (remaining > 8) remaining = 8;
  uint64_t word = 0;
  for (uint64_t b = 0; b < remaining; ++b) {
    word |= uint64_t(bytes[start + b]) << (8 * b);
  }
  return word;
}

}  // namespace bjc_continuation
