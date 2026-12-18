#pragma once

#include <cstddef>
#include <cstdint>

#include "f128.cuh"
#ifdef __CUDACC__
#include "device/sponge.cu"
#include "whir/grind.cuh"
#define BJT_INLINE static __device__ __forceinline__
#define BJT_FUNC static __device__
#else
#define BJT_INLINE static inline
#define BJT_FUNC static inline
#endif

namespace bjc_ticks {

using bjc::F128;
using bjc::f128_add;
using bjc::f128_mul;

constexpr uint32_t kMaxCommands = 1024;
constexpr uint32_t kMaxForests = 16;
constexpr uint32_t kMaxBitzLayers = 6;
constexpr uint32_t kMaxBitzRounds = 35;
constexpr uint32_t kMaxPowBits = 25;
constexpr uint32_t kArity = 4;
constexpr uint32_t kAbsentLayer = 0xffu;

// Arena subrange budgets inside T's 1 MiB schedule lease (256-byte aligned).
constexpr uint64_t kPlanBytes = 64ull * 1024;
constexpr uint64_t kControlBytes = 16ull * 1024;
constexpr uint64_t kLedgerBytes = 32ull * 1024;
constexpr uint64_t kDrainBytes = 64ull * 1024;
constexpr uint64_t kDiagnosticsBytes = 128ull * 1024;
constexpr uint64_t kLeaseLimitBytes = 1024ull * 1024;

// Fixed offsets inside T's 16 KiB control subrange.
constexpr uint64_t kControlStatusOffset = 0;
constexpr uint64_t kControlContextOffset = 64;
constexpr uint64_t kControlCursorsOffset = 256;
constexpr uint64_t kControlStateOffset = 512;
constexpr uint64_t kControlGrindOffset = 2048;
constexpr uint64_t kControlChallengesOffset = 4096;

// First-error latch codes; zero indicates success.
enum TickError : uint32_t {
  TICK_OK = 0,
  TICK_ERR_ORDER = 0x54000001u,
  TICK_ERR_CLAIM = 0x54000002u,
  TICK_ERR_GRIND = 0x54000003u,
  TICK_ERR_BOUNDS = 0x54000004u,
  TICK_ERR_POLY = 0x54000005u,
  TICK_ERR_GENERATION = 0x54000006u,
  TICK_ERR_UPSTREAM = 0x54000007u,
};

// Matches Rust `joint::abi::OP_*` constants one-to-one.
enum TickOp : uint32_t {
  OP_BITZ_HEAD = 0,
  OP_COLUMNS = 1,
  OP_ROOTS = 2,
  OP_SLOTS = 3,
  OP_KECCAK_HEAD = 4,
  OP_KECCAK_LAYER = 5,
  OP_BEGIN_LAYER = 6,
  OP_BIND_INPUT = 7,
  OP_PROLOGUE = 8,
  OP_ROUND = 9,
  OP_CHILDREN = 10,
  OP_TERMINALS = 11,
  OP_CHECK = 12,
  OP_SELECTOR = 13,
  OP_BETA = 14,
  OP_LEAVES = 15,
  OP_NORMALIZE = 16,
  OP_KECCAK_TAIL = 17,
  OP_SPLIT = 18,
  OP_BIGINT_REGISTRATION = 19,
  OP_REGISTER_RAM = 20,
  OP_OUTER = 21,
};

enum TickStep : uint32_t {
  STEP_ACTIVE = 0,
  STEP_LAST = 1,
  STEP_PAD = 2,
  STEP_ABSENT = 3,
};

enum TickWriter : uint32_t {
  WRITER_BITZ = 0,
  WRITER_SHARED = 1,
};

enum TickStage : uint32_t {
  STAGE_IDLE = 0,
  STAGE_HEAD_DONE = 1,
  STAGE_LAYER_ENTERED = 2,
  STAGE_PROLOGUE_DONE = 3,
  STAGE_IN_ROUNDS = 4,
  STAGE_CHILDREN_READY = 5,
  STAGE_TERMINALS_READY = 6,
  STAGE_CHECKED = 7,
  STAGE_SELECTOR_DRAWN = 8,
  STAGE_BETA_DONE = 9,
  STAGE_LEAVES_DONE = 10,
  STAGE_NORMALIZED = 11,
  STAGE_TAIL_DONE = 12,
  STAGE_SPLIT_DONE = 13,
  STAGE_REGISTERED = 14,
  STAGE_RAM_REGISTERED = 15,
  STAGE_FINISHED = 16,
};

// Matches Rust `DeviceCommand` (`#[repr(C)]`, 64 bytes).
struct TickCommand {
  uint32_t op;
  uint8_t bitz_layer;
  uint8_t keccak_layer;
  uint8_t writer;
  uint8_t step_bits;  // low 4 bits = bitz TickStep, high 4 bits = keccak TickStep
  uint32_t arg0;      // round index, BeginLayer start, or KeccakLayer rounds
  uint32_t arg1;      // round degree or BeginLayer len
  uint32_t bits;      // PoW difficulty bits (0 => no grind, no nonce slot)
  uint32_t fields_start;
  uint32_t fields_len;
  uint32_t nonces_start;
  uint32_t nonces_len;
  uint32_t challenges_start;
  uint32_t challenges_len;
  uint32_t vectors_start;
  uint32_t vectors_len;
  uint32_t reserved[3];
};
static_assert(sizeof(TickCommand) == 64, "TickCommand ABI must fit 64 bytes");

// Matches Rust `DeviceReceipt` (`#[repr(C)]`, 32 bytes).
struct TickReceipt {
  uint64_t generation;
  uint32_t command_index;
  uint32_t op;
  uint32_t layer;
  uint32_t round;
  uint32_t status;
  uint32_t count;
};
static_assert(sizeof(TickReceipt) == 32, "TickReceipt ABI must fit 32 bytes");

// Matches Rust `DeviceHeader` (`#[repr(C)]`, 80 bytes). Rebound per invocation
// outside the structural capture key.
struct TickHeader {
  uint64_t proof_generation;
  uint64_t layout_generation;
  uint64_t cut_id;
  uint64_t invocation_id;
  uint32_t expected_commands;
  uint32_t expected_bitz_fields;
  uint32_t expected_bitz_nonces;
  uint32_t expected_shared_fields;
  uint32_t expected_shared_nonces;
  uint32_t expected_challenges;
  uint32_t expected_vectors;
  uint32_t expected_layers;
  uint32_t ticked_mask;
  uint32_t flags;
  uint32_t reserved[2];
};
static_assert(sizeof(TickHeader) == 80, "TickHeader ABI");

// Matches `bjg::GrindMinimum` in `cuda/device/schedule.cuh`.
struct GrindMinimum {
  unsigned long long nonce;
  unsigned found_max;
};

#ifndef __CUDACC__
struct Sponge {
  uint64_t lanes[25];
  uint32_t absorb_pos, squeeze_pos;
};
static_assert(sizeof(Sponge) == 208, "Sponge layout matches LaneKeccak/bjg::Sponge");
#else
using Sponge = bjg::Sponge;
#endif

// Live scalar state inside T's 16 KiB control region.
struct TickMixState {
  F128 claims[2];
  F128 weights[2];
  F128 suffix[2];
  F128 bitz_prefix;
  F128 bitz_raw[5];
  F128 bitz_local_claim;
  F128 bitz_children[kArity];
  F128 keccak_terminals[3];
  F128 keccak_old_eq;
  F128 keccak_weight_at_pos;
  F128 keccak_kappa;
  F128 last_rho;
  F128 selector[2];
  uint32_t layer_index;
  uint32_t round_cursor;
  uint32_t cmd_cursor;
  uint32_t bitz_bound;
  uint32_t keccak_bound;
  uint32_t bitz_final_bound;
  uint32_t keccak_final_bound;
  uint32_t stage;
  // Callback and grind scratch in `t.control` so `tick_keccak_bind` adds 0 B of `__shared__`.
  TickCommand cb_cmd;
  F128 cb_wire[kArity + 1];
  F128 cb_b_poly[kArity + 2];
  F128 cb_k_poly[4];
  F128 cb_rho;
  uint64_t cb_nonce;
  uint64_t absorb_words[2u * (kArity + 1u)];
  uint64_t grind_seed[25];
};
static_assert(sizeof(TickMixState) <= kControlGrindOffset - kControlStateOffset,
              "TickMixState must fit before kControlGrindOffset");

// Matches Rust `DeviceCursorCounts` (`#[repr(C)]`, 28 bytes). Placed at offset 0
// of `TickCursors` so the single completion drain reads actual device endpoints.
struct TickCursorCounts {
  uint32_t bitz_fields;
  uint32_t bitz_nonces;
  uint32_t shared_fields;
  uint32_t shared_nonces;
  uint32_t challenges;
  uint32_t vectors;
  uint32_t receipts;
};
static_assert(sizeof(TickCursorCounts) == 28, "TickCursorCounts ABI");

struct TickCursors {
  TickCursorCounts counts;
  uint32_t bitz_fields_cap;
  uint32_t bitz_nonces_cap;
  uint32_t shared_fields_cap;
  uint32_t shared_nonces_cap;
  uint32_t challenges_cap;
  uint32_t vectors_cap;
  uint32_t receipts_cap;
  uint32_t* status;
  F128* bitz_field_out;
  uint32_t* bitz_nonce_out;
  F128* shared_field_out;
  uint32_t* shared_nonce_out;
  F128* challenge_out;
  TickReceipt* ledger;
};

// Resident context passed via `bjk::JointDriver::context` during shared ticks.
// Matches Rust `joint::device::DeviceTickContext` (`#[repr(C)]`, 80 bytes).
struct TickContext {
  const TickCommand* commands;
  const TickHeader* header;
  TickMixState* state;
  TickCursors* cursors;
  const F128* bitz_point;      // current layer's B equality point (columns || rows || slots)
  const F128* bitz_global;     // folded_batch global[0..6]: claim + 5 raw quartic coeffs
  GrindMinimum* grind_minima;  // two slots for ping-pong batch minimum search
  uint32_t bitz_point_len;
  uint32_t k_y_vars;
  uint32_t k_rounds;
  uint32_t active_bitz_layer;
  uint32_t active_keccak_layer;
  uint32_t reserved;
};
static_assert(sizeof(TickContext) == 80, "TickContext ABI must match Rust DeviceTickContext");

constexpr F128 kZero{0, 0};
constexpr F128 kOne{1, 0};

BJT_INLINE bool f128_eq(F128 a, F128 b) { return a.lo == b.lo && a.hi == b.hi; }

BJT_INLINE TickStep bitz_step(const TickCommand& cmd) {
  return static_cast<TickStep>(cmd.step_bits & 0x0fu);
}

BJT_INLINE TickStep keccak_step(const TickCommand& cmd) {
  return static_cast<TickStep>((cmd.step_bits >> 4) & 0x0fu);
}

// Overflow-free half-open range bounds check rejecting wrapping u32 offsets.
BJT_INLINE bool range_in_bounds(uint32_t start, uint32_t len, uint32_t cap) {
  return len <= cap && start <= cap - len;
}

// Canonical receipt layer and round matching Rust `DeviceCommand::expected_receipt_*`.
BJT_INLINE uint32_t expected_receipt_layer(const TickCommand& cmd) {
  if (cmd.op == OP_KECCAK_LAYER || cmd.op == OP_PROLOGUE || cmd.op == OP_TERMINALS ||
      cmd.op == OP_BETA) {
    return cmd.keccak_layer;
  }
  if (cmd.op == OP_ROUND && cmd.keccak_layer != kAbsentLayer) {
    return cmd.keccak_layer;
  }
  if (cmd.bitz_layer != kAbsentLayer) {
    return cmd.bitz_layer;
  }
  return cmd.keccak_layer;
}

BJT_INLINE uint32_t expected_receipt_round(const TickCommand& cmd) {
  return cmd.op == OP_ROUND ? cmd.arg0 : 0u;
}

// Latch the first nonzero error without clobbering an earlier fault.
BJT_INLINE void latch_error(uint32_t* status, uint32_t code) {
  if (!status || code == TICK_OK) return;
#ifdef __CUDACC__
  atomicCAS(status, 0u, code);
#else
  if (*status == TICK_OK) *status = code;
#endif
}

BJT_INLINE bool block_failed(const uint32_t* status) {
#ifdef __CUDACC__
  return __syncthreads_or(status != nullptr && *status != TICK_OK);
#else
  return status != nullptr && *status != TICK_OK;
#endif
}

BJT_INLINE F128 eval_poly(const F128* coeffs, uint32_t degree, F128 x) {
  F128 acc = coeffs[degree];
  for (uint32_t k = degree; k != 0; --k) acc = f128_add(f128_mul(acc, x), coeffs[k - 1]);
  return acc;
}

// Evaluate a compressed round wire omitting c1, matching jolt_poly::eval_round_wire.
BJT_INLINE F128 eval_compressed_wire(const F128* wire, uint32_t degree, F128 claim, F128 rho) {
  if (degree == 0) return kZero;
  if (degree == 1) return f128_add(wire[0], f128_mul(claim, rho));
  // wire = [c0, c2, ..., c_degree]; c1 = claim + c2 + ... + c_degree in F_2^128.
  F128 c1 = claim;
  for (uint32_t i = 1; i < degree; ++i) c1 = f128_add(c1, wire[i]);
  F128 acc = wire[degree - 1];
  for (uint32_t i = degree - 1; i >= 2; --i) acc = f128_add(f128_mul(acc, rho), wire[i - 1]);
  acc = f128_add(f128_mul(acc, rho), c1);
  return f128_add(f128_mul(acc, rho), wire[0]);
}

// Recover constant term q0 for a standalone degree-4 EqFactored wire [q1..q4],
// matching jolt_poly::eval_round_wire(WireFormat::EqFactored { tau }, ...).
BJT_INLINE F128 eq_factored_q0(const F128* wire, F128 claim, F128 tau) {
  F128 tail = kZero;
  for (uint32_t i = 0; i < kArity; ++i) tail = f128_add(tail, wire[i]);
  return f128_add(claim, f128_mul(tau, tail));
}

BJT_INLINE F128 eval_eq_factored_wire(const F128* wire, F128 claim, F128 tau, F128 rho) {
  const F128 q0 = eq_factored_q0(wire, claim, tau);
  F128 acc = wire[kArity - 1u];
  for (uint32_t i = kArity - 1u; i > 0u; --i) acc = f128_add(f128_mul(acc, rho), wire[i - 1u]);
  return f128_add(f128_mul(acc, rho), q0);
}

// Combine arity-4 BitZ children at selector [s0, s1], matching verifier combine_children.
BJT_INLINE F128 combine_bitz_children(const F128 children[kArity], const F128 selector[2]) {
  const F128 lo =
      f128_add(children[0], f128_mul(selector[0], f128_add(children[0], children[1])));
  const F128 hi =
      f128_add(children[2], f128_mul(selector[0], f128_add(children[2], children[3])));
  return f128_add(lo, f128_mul(selector[1], f128_add(lo, hi)));
}

// Division-free equality weighting: multiplies `raw[0..raw_len)` by
// `prefix * ((1 + tau) + X)`. Valid at tau = 0 and tau = 1.
BJT_INLINE void weight_equality(const F128* raw, uint32_t raw_len, F128 prefix, F128 tau,
                                F128* out) {
  const F128 one_plus_tau = f128_add(kOne, tau);
  F128 prev = kZero;
  for (uint32_t i = 0; i < raw_len; ++i) {
    const F128 cur = raw[i];
    out[i] = f128_mul(prefix, f128_add(f128_mul(cur, one_plus_tau), prev));
    prev = cur;
  }
  out[raw_len] = f128_mul(prefix, prev);
}

// Multiply `coeff[0..len)` by linear factor L(0) = lo, L(1) = hi (L(X) = lo + (lo + hi) * X).
BJT_INLINE void weight_linear_endpoints(const F128* coeff, uint32_t len, F128 lo, F128 hi,
                                        F128* out) {
  const F128 slope = f128_add(lo, hi);
  F128 prev = kZero;
  for (uint32_t i = 0; i < len; ++i) {
    const F128 cur = coeff[i];
    out[i] = f128_add(f128_mul(cur, lo), f128_mul(prev, slope));
    prev = cur;
  }
  out[len] = f128_mul(prev, slope);
}

BJT_INLINE F128 mix_sum(const TickMixState& s) {
  const F128 b = f128_mul(f128_mul(s.weights[0], s.suffix[0]), s.claims[0]);
  const F128 k = f128_mul(f128_mul(s.weights[1], s.suffix[1]), s.claims[1]);
  return f128_add(b, k);
}

// Validate a shared round command's wire length, nonce/challenge arity, and
// overflow-free output bounds before reading or writing any output slot.
BJT_FUNC bool validate_round_command(const TickCommand& cmd, const TickCursors& cursors,
                                     uint32_t* status) {
  const TickStep bs = bitz_step(cmd);
  const TickStep ks = keccak_step(cmd);
  const uint32_t expected_deg = (bs == STEP_PAD) ? 3u : (kArity + 1u);
  const uint32_t expected_nonces = (cmd.bits != 0u) ? 1u : 0u;
  if (bs == STEP_ABSENT || ks == STEP_ABSENT || (bs == STEP_PAD && ks == STEP_PAD) ||
      cmd.arg1 != expected_deg || cmd.fields_len != expected_deg ||
      cmd.fields_len > kArity + 1u || cmd.nonces_len != expected_nonces ||
      cmd.challenges_len != 1u) {
    latch_error(status, TICK_ERR_POLY);
    return false;
  }
  if (!cursors.shared_field_out || !cursors.challenge_out ||
      (cmd.bits != 0u && !cursors.shared_nonce_out) ||
      !range_in_bounds(cmd.fields_start, cmd.fields_len, cursors.shared_fields_cap) ||
      !range_in_bounds(cmd.nonces_start, cmd.nonces_len, cursors.shared_nonces_cap) ||
      !range_in_bounds(cmd.challenges_start, cmd.challenges_len, cursors.challenges_cap)) {
    latch_error(status, TICK_ERR_BOUNDS);
    return false;
  }
  return true;
}

// Validate and advance monotonic writer, challenge, and vector cursors for one command.
// Latches TICK_ERR_BOUNDS or TICK_ERR_ORDER without mutating any cursor on error.
BJT_FUNC bool advance_op_cursors(const TickCommand& cmd, TickCursors& c) {
  if (cmd.writer != WRITER_BITZ && cmd.writer != WRITER_SHARED) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  const bool is_shared = (cmd.writer == WRITER_SHARED);
  uint32_t& fields_cur = is_shared ? c.counts.shared_fields : c.counts.bitz_fields;
  const uint32_t fields_cap = is_shared ? c.shared_fields_cap : c.bitz_fields_cap;
  uint32_t& nonces_cur = is_shared ? c.counts.shared_nonces : c.counts.bitz_nonces;
  const uint32_t nonces_cap = is_shared ? c.shared_nonces_cap : c.bitz_nonces_cap;
  if (!range_in_bounds(cmd.fields_start, cmd.fields_len, fields_cap) ||
      !range_in_bounds(cmd.nonces_start, cmd.nonces_len, nonces_cap) ||
      !range_in_bounds(cmd.challenges_start, cmd.challenges_len, c.challenges_cap) ||
      !range_in_bounds(cmd.vectors_start, cmd.vectors_len, c.vectors_cap)) {
    latch_error(c.status, TICK_ERR_BOUNDS);
    return false;
  }
  if (cmd.fields_start != fields_cur || cmd.nonces_start != nonces_cur ||
      cmd.challenges_start != c.counts.challenges || cmd.vectors_start != c.counts.vectors) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  fields_cur = cmd.fields_start + cmd.fields_len;
  nonces_cur = cmd.nonces_start + cmd.nonces_len;
  c.counts.challenges = cmd.challenges_start + cmd.challenges_len;
  c.counts.vectors = cmd.vectors_start + cmd.vectors_len;
  return true;
}

// Validate a standalone BitZ round command (WRITER_BITZ, degree 4 EqFactored wire).
BJT_FUNC bool validate_bitz_round_command(const TickCommand& cmd, const TickCursors& c,
                                          uint32_t* status) {
  const TickStep bs = bitz_step(cmd);
  const TickStep ks = keccak_step(cmd);
  const uint32_t expected_nonces = (cmd.bits != 0u) ? 1u : 0u;
  if (cmd.writer != WRITER_BITZ || ks != STEP_ABSENT || bs == STEP_PAD || bs == STEP_ABSENT ||
      cmd.arg1 != kArity || cmd.fields_len != kArity || cmd.nonces_len != expected_nonces ||
      cmd.challenges_len != 1u || cmd.vectors_len != 0u) {
    latch_error(status, TICK_ERR_POLY);
    return false;
  }
  if (!c.bitz_field_out || !c.challenge_out || (cmd.bits != 0u && !c.bitz_nonce_out) ||
      !range_in_bounds(cmd.fields_start, cmd.fields_len, c.bitz_fields_cap) ||
      !range_in_bounds(cmd.nonces_start, cmd.nonces_len, c.bitz_nonces_cap) ||
      !range_in_bounds(cmd.challenges_start, cmd.challenges_len, c.challenges_cap) ||
      !range_in_bounds(cmd.vectors_start, cmd.vectors_len, c.vectors_cap)) {
    latch_error(status, TICK_ERR_BOUNDS);
    return false;
  }
  if (cmd.fields_start != c.counts.bitz_fields || cmd.nonces_start != c.counts.bitz_nonces ||
      cmd.challenges_start != c.counts.challenges || cmd.vectors_start != c.counts.vectors) {
    latch_error(status, TICK_ERR_ORDER);
    return false;
  }
  return true;
}

// Write BitZ proof fields into `bitz_field_out` before advancing cursors.
BJT_FUNC bool write_bitz_fields_and_advance(const TickCommand& cmd, const F128* src,
                                            TickCursors& c) {
  if (cmd.writer != WRITER_BITZ || cmd.nonces_len != 0u || cmd.challenges_len != 0u ||
      cmd.vectors_len != 0u) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  if (cmd.fields_len != 0u) {
    if (!src || !c.bitz_field_out ||
        !range_in_bounds(cmd.fields_start, cmd.fields_len, c.bitz_fields_cap)) {
      latch_error(c.status, TICK_ERR_BOUNDS);
      return false;
    }
    if (cmd.fields_start != c.counts.bitz_fields) {
      latch_error(c.status, TICK_ERR_ORDER);
      return false;
    }
    for (uint32_t i = 0; i < cmd.fields_len; ++i) c.bitz_field_out[cmd.fields_start + i] = src[i];
  }
  return advance_op_cursors(cmd, c);
}

// Validate a BitZ draw command (OP_COLUMNS, OP_SLOTS, OP_SELECTOR) before grinding/squeezing.
BJT_FUNC bool validate_bitz_draw_command(const TickCommand& cmd, const TickCursors& c) {
  const uint32_t expected_nonces = (cmd.bits != 0u) ? 1u : 0u;
  if (cmd.writer != WRITER_BITZ || cmd.fields_len != 0u || cmd.vectors_len != 0u ||
      cmd.nonces_len != expected_nonces ||
      (cmd.op != OP_COLUMNS && cmd.op != OP_SLOTS && cmd.op != OP_SELECTOR) ||
      (cmd.op == OP_SELECTOR && cmd.challenges_len != 2u)) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  if ((cmd.bits != 0u && !c.bitz_nonce_out) || (cmd.challenges_len != 0u && !c.challenge_out) ||
      !range_in_bounds(cmd.nonces_start, cmd.nonces_len, c.bitz_nonces_cap) ||
      !range_in_bounds(cmd.challenges_start, cmd.challenges_len, c.challenges_cap) ||
      !range_in_bounds(cmd.fields_start, cmd.fields_len, c.bitz_fields_cap) ||
      !range_in_bounds(cmd.vectors_start, cmd.vectors_len, c.vectors_cap)) {
    latch_error(c.status, TICK_ERR_BOUNDS);
    return false;
  }
  if (cmd.fields_start != c.counts.bitz_fields || cmd.nonces_start != c.counts.bitz_nonces ||
      cmd.challenges_start != c.counts.challenges || cmd.vectors_start != c.counts.vectors) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  return true;
}

// Write a BitZ draw nonce and squeezed challenges before advancing cursors.
BJT_FUNC bool write_bitz_draw_and_advance(const TickCommand& cmd, uint64_t nonce,
                                          const F128* challenges, TickCursors& c) {
  if (!validate_bitz_draw_command(cmd, c)) return false;
  if (cmd.bits != 0u) c.bitz_nonce_out[cmd.nonces_start] = static_cast<uint32_t>(nonce);
  if (cmd.challenges_len != 0u) {
    if (!challenges) {
      latch_error(c.status, TICK_ERR_BOUNDS);
      return false;
    }
    for (uint32_t i = 0; i < cmd.challenges_len; ++i)
      c.challenge_out[cmd.challenges_start + i] = challenges[i];
  }
  return advance_op_cursors(cmd, c);
}

// Form the compressed private round wire from active/padded B and K polynomials.
// Returns true on success; caller latches a typed TickError on mismatch.
BJT_FUNC bool mix_prepare_wire(const TickMixState& state, const TickCommand& cmd,
                               const F128* b_poly, const F128* k_poly, F128* wire_out) {
  const TickStep bs = bitz_step(cmd);
  const TickStep ks = keccak_step(cmd);
  const uint32_t expected_deg = (bs == STEP_PAD) ? 3u : (kArity + 1u);
  if (cmd.arg1 != expected_deg || cmd.fields_len != expected_deg ||
      cmd.fields_len > kArity + 1u || (bs == STEP_PAD && ks == STEP_PAD) ||
      bs == STEP_ABSENT || ks == STEP_ABSENT) {
    return false;
  }
  F128 coeffs[kArity + 2]{};
  const TickStep steps[2] = {bs, ks};
  const F128* polys[2] = {b_poly, k_poly};
  const uint32_t lens[2] = {kArity + 2u, 4u};
  for (uint32_t m = 0; m < 2; ++m) {
    const F128 scale = f128_mul(state.weights[m], state.suffix[m]);
    if (steps[m] == STEP_PAD) {
      const F128 val = f128_mul(scale, state.claims[m]);
      coeffs[0] = f128_add(coeffs[0], val);
      coeffs[1] = f128_add(coeffs[1], val);
    } else {
      if (!polys[m]) return false;
      F128 sum = kZero;
      for (uint32_t j = 1; j < lens[m]; ++j) sum = f128_add(sum, polys[m][j]);
      if (!f128_eq(sum, state.claims[m])) return false;
      for (uint32_t j = 0; j < lens[m]; ++j)
        coeffs[j] = f128_add(coeffs[j], f128_mul(scale, polys[m][j]));
    }
  }
  wire_out[0] = coeffs[0];
  for (uint32_t j = 1; j < expected_deg; ++j) wire_out[j] = coeffs[j + 1];
  return true;
}

// Update mix state and member claims after publishing common challenge `rho`.
BJT_FUNC bool mix_bind_round(TickMixState& state, const TickCommand& cmd, const F128* b_poly,
                             const F128* k_poly, const F128* wire, F128 tau_b, F128 rho,
                             uint32_t* status) {
  const F128 expected = eval_compressed_wire(wire, cmd.arg1, mix_sum(state), rho);
  const TickStep bs = bitz_step(cmd);
  const TickStep ks = keccak_step(cmd);
  if (bs == STEP_PAD) {
    state.suffix[0] = f128_mul(state.suffix[0], f128_add(kOne, rho));
  } else {
    if (state.bitz_final_bound) {
      latch_error(status, TICK_ERR_ORDER);
      return false;
    }
    state.claims[0] = eval_poly(b_poly, kArity + 1u, rho);
    state.bitz_local_claim = eval_poly(state.bitz_raw, kArity, rho);
    state.bitz_prefix = f128_mul(state.bitz_prefix, f128_add(kOne, f128_add(tau_b, rho)));
    ++state.bitz_bound;
    if (bs == STEP_LAST) state.bitz_final_bound = 1;
  }
  if (ks == STEP_PAD) {
    state.suffix[1] = f128_mul(state.suffix[1], f128_add(kOne, rho));
  } else {
    if (state.keccak_final_bound) {
      latch_error(status, TICK_ERR_ORDER);
      return false;
    }
    state.claims[1] = eval_poly(k_poly, 3u, rho);
    ++state.keccak_bound;
    if (ks == STEP_LAST) state.keccak_final_bound = 1;
  }
  state.last_rho = rho;
  if (!f128_eq(mix_sum(state), expected)) {
    latch_error(status, TICK_ERR_CLAIM);
    return false;
  }
  return true;
}

// Verifier combined terminal equality check:
// final_sum == alpha_B * p_B * eq_B * prod(children) + alpha_K * p_K * eq_K * Kterm.
BJT_FUNC bool check_combined_terminal(const TickMixState& state, bool shared) {
  F128 child_prod = kOne;
  for (uint32_t i = 0; i < kArity; ++i)
    child_prod = f128_mul(child_prod, state.bitz_children[i]);
  if (!shared) return f128_eq(state.claims[0], child_prod);
  const F128 b_opened = f128_mul(state.bitz_prefix, child_prod);
  const F128 t0 = state.keccak_terminals[0];
  const F128 t1 = state.keccak_terminals[1];
  const F128 t2 = state.keccak_terminals[2];
  const F128 chi_term = f128_add(f128_mul(state.keccak_kappa, t0),
                                 f128_mul(f128_add(state.keccak_kappa, t1), t2));
  const F128 k_term = f128_mul(state.keccak_weight_at_pos, chi_term);
  const F128 k_opened = f128_mul(state.keccak_old_eq, k_term);
  const F128 rhs = f128_add(
      f128_mul(f128_mul(state.weights[0], state.suffix[0]), b_opened),
      f128_mul(f128_mul(state.weights[1], state.suffix[1]), k_opened));
  return f128_eq(mix_sum(state), rhs);
}

// Record one completion ledger entry, rejecting out-of-range or duplicate IDs.
// Returns false on error so callers halt cursor advancement immediately.
BJT_INLINE bool record_receipt(TickCursors& c, uint64_t generation, uint32_t cmd_index,
                               uint32_t op, uint32_t layer, uint32_t round) {
  if (!c.ledger || cmd_index >= c.receipts_cap) {
    latch_error(c.status, TICK_ERR_BOUNDS);
    return false;
  }
  TickReceipt& entry = c.ledger[cmd_index];
  if (entry.count != 0) {
    latch_error(c.status, TICK_ERR_ORDER);
    return false;
  }
  entry.generation = generation;
  entry.command_index = cmd_index;
  entry.op = op;
  entry.layer = layer;
  entry.round = round;
  entry.status = c.status ? *c.status : TICK_OK;
  entry.count = 1;
  ++c.counts.receipts;
  return true;
}

}  // namespace bjc_ticks
