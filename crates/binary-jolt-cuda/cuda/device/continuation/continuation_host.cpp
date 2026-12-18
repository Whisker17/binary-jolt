#include "validate_pack.cuh"

extern "C" void bjg_c2_validate_checkpoints_host(const bjc_continuation::ValidateArgs* args) {
  using namespace bjc_continuation;
  if (args == nullptr) return;
  const ValidateArgs& a = *args;
  if (!validate_header(a)) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  for (uint64_t i = 0; i < a.checkpoint_count; ++i) {
    validate_and_convert_one(a, i);
  }
}

extern "C" void bjg_c2_pack_snapshot_host(const bjc_continuation::PackSnapshotArgs* args) {
  using namespace bjc_continuation;
  if (args == nullptr) return;
  const PackSnapshotArgs& a = *args;
  if (!validate_pack_header(a)) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  const uint64_t total = a.ram_words > a.snapshot_words ? a.ram_words : a.snapshot_words;
  uint64_t used = 0;
  for (uint64_t i = 0; i < total; ++i) {
    const uint64_t word = i < a.ram_words ? a.final_ram[i] : 0ull;
    if (i < a.snapshot_words) {
      a.packed_rows[i] = word;
    } else if (word != 0) {
      latch_fail(a.failure_latch, a.failure_bit);
    }
    if (word != 0 && (i + 1) > used) {
      used = i + 1;
    }
  }
  *a.out_used_words = used;
  const uint32_t actual_exp = word_exponent_for_extent(used);
  if (used > a.snapshot_words || actual_exp != a.expected_exponent) {
    latch_fail(a.failure_latch, a.failure_bit);
  }
}

extern "C" void bjg_c2_pack_advice_host(const bjc_continuation::AdvicePackArgs* args) {
  using namespace bjc_continuation;
  if (args == nullptr) return;
  const AdvicePackArgs& a = *args;
  if (a.framed_bytes == nullptr || a.packed_rows == nullptr || a.byte_length == 0 ||
      a.padded_words < (1ull << kMinSnapshotExponent) ||
      (a.padded_words & (a.padded_words - 1)) != 0 ||
      ((a.byte_length + 7) / 8) > a.padded_words) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  for (uint64_t i = 0; i < a.padded_words; ++i) {
    a.packed_rows[i] = pack_advice_word(a.framed_bytes, a.byte_length, i);
  }
}
