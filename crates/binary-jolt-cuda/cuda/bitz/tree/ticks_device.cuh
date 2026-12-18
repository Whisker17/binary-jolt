#pragma once

// Device kernels and C-ABI launchers for joint BitZ and Keccak ticks.
// Included at the bottom of `cuda/keccak_gkr/device.cu` so `bjk::JointDriver::bind`
// and `bjc_ticks::tick_keccak_bind` share one whole-program CUDA translation unit.
#include "bitz/tree/ticks.cuh"

namespace bjc_ticks {

// Convert bjc::F128 (F128Lanes<8>) into uint64_t words in `t.control` for bjg::sponge_absorb,
// using 0 B of `__shared__` memory so caller kernels keep their full sm_89 shared budget.
BJT_INLINE void sponge_absorb_fields(Sponge& sponge, uint64_t* words, const F128* fields,
                                     uint32_t count) {
  for (uint32_t off = 0; off < count; off += kArity + 1u) {
    const uint32_t chunk = (count - off) < (kArity + 1u) ? (count - off) : (kArity + 1u);
    if (threadIdx.x < chunk) {
      words[2u * threadIdx.x] = fields[off + threadIdx.x].lo;
      words[2u * threadIdx.x + 1u] = fields[off + threadIdx.x].hi;
    }
    __syncthreads();
    if (threadIdx.x < 32u) bjg::sponge_absorb(sponge, words, 2ull * chunk);
    __syncthreads();
  }
}

BJT_INLINE F128 sponge_squeeze_field(Sponge& sponge) {
  const bjg::F128 squeezed =
      (threadIdx.x < 32u) ? bjg::sponge_squeeze(sponge, 2u) : bjg::F128{0, 0};
  return F128{squeezed.lo, squeezed.hi};
}

// Block-local adapter over the shared `bjc::grind_nonces` helper in `whir/grind.cuh`.
// Uses only `__syncthreads()` and `t.control` storage (0 B `__shared__`).
struct BlockGrindSearch {
  uint64_t bound;
  uint64_t base;
  unsigned long long* best_nonce;
  unsigned* found_flag;
  uint64_t nonce;
  bool found;

  __device__ __forceinline__ bjc::GrindBatch claim() const {
    if (base >= bound) return {base, 0u, threadIdx.x, blockDim.x};
    const uint64_t remaining = bound - base;
    const uint64_t size = remaining < blockDim.x ? remaining : uint64_t(blockDim.x);
    return {base, size, threadIdx.x, blockDim.x};
  }

  template <unsigned>
  __device__ __forceinline__ void trace_state(uint64_t, const uint64_t (&)[25]) const {}

  __device__ __forceinline__ void hit(uint64_t candidate) {
    atomicMin(best_nonce, static_cast<unsigned long long>(candidate));
    atomicOr(found_flag, 1u);
  }

  __device__ __forceinline__ bool finish_batch() {
    __syncthreads();
    found = *found_flag != 0u;
    nonce = static_cast<uint64_t>(*best_nonce);
    __syncthreads();
    if (found) return true;
    base += blockDim.x;
    return base >= bound;
  }
};

static __device__ __noinline__ bool block_bounded_least_nonce(Sponge& sponge, uint64_t* seed,
                                                              GrindMinimum* min_slot, uint32_t bits,
                                                              uint64_t& winning_nonce) {
  if (bits == 0) {
    winning_nonce = 0;
    return true;
  }
  if (bits > kMaxPowBits || !seed || !min_slot) return false;
  const uint64_t bound = uint64_t(1) << (bits + 7u);
  const uint64_t mask = (uint64_t(1) << bits) - 1u;
  const unsigned pos = (sponge.absorb_pos % bjg::kSpongeRate) / 8u;
  if (threadIdx.x < 25u) seed[threadIdx.x] = sponge.lanes[threadIdx.x];
  if (threadIdx.x == 0u) {
    min_slot->nonce = ~0ull;
    min_slot->found_max = 0u;
  }
  __syncthreads();

  BlockGrindSearch search{bound, 0u, &min_slot->nonce, &min_slot->found_max, ~0ull, false};
  bjc::grind_nonces(search, seed, pos, mask);
  if (search.found) {
    winning_nonce = search.nonce;
    if (threadIdx.x < 32u) {
      const unsigned lane = threadIdx.x;
      const uint64_t word = (lane == pos) ? winning_nonce : bjg::load_lane(sponge, lane);
      const uint64_t out = bjg::permute_sponge(word, lane);
      if (lane < 25u) sponge.lanes[lane] = out;
      if (lane == 0u) {
        sponge.absorb_pos = 0u;
        sponge.squeeze_pos = 8u;
      }
    }
  }
  __syncthreads();
  return search.found;
}

// Separate register frames keep GF(2^128) polynomial math disjoint from Keccak-f grinding
// so `tick_keccak_bind` stays well below `resident_table`'s 168-register limit on sm_89.
static __device__ __noinline__ void tick_bind_prepare(TickContext* ctx, uint32_t layer,
                                                      uint32_t round, const F128* coeff,
                                                      const F128* factor, uint32_t* status) {
  if (threadIdx.x != 0u) return;
  TickMixState& state = *ctx->state;
  TickCursors& cursors = *ctx->cursors;
  const uint32_t cmd_idx = state.cmd_cursor;
  if (cursors.status && *cursors.status != TICK_OK) {
    latch_error(status, *cursors.status);
    return;
  }
  if (cmd_idx >= ctx->header->expected_commands) {
    latch_error(status, TICK_ERR_BOUNDS);
    return;
  }
  TickCommand& cmd = state.cb_cmd;
  cmd = ctx->commands[cmd_idx];
  const bool factor_ok = (factor != nullptr) == (round < ctx->k_y_vars);
  if (cmd.op != OP_ROUND || cmd.keccak_layer != layer || cmd.arg0 != round ||
      cmd.writer != WRITER_SHARED || !factor_ok) {
    latch_error(status, TICK_ERR_ORDER);
    return;
  }
  if (!validate_round_command(cmd, cursors, status)) return;
  const TickStep bs = bitz_step(cmd);
  const F128 tau_b =
      (bs != STEP_PAD && round < ctx->bitz_point_len) ? ctx->bitz_point[round] : kZero;
  if (bs != STEP_PAD) {
    if (!ctx->bitz_global) {
      latch_error(status, TICK_ERR_BOUNDS);
      return;
    }
    for (uint32_t i = 0; i < kArity + 1u; ++i) state.bitz_raw[i] = ctx->bitz_global[1 + i];
    weight_equality(state.bitz_raw, kArity + 1u, state.bitz_prefix, tau_b, state.cb_b_poly);
  }
  if (factor != nullptr) {
    weight_linear_endpoints(coeff, 3u, factor[0], factor[1], state.cb_k_poly);
  } else {
    for (uint32_t i = 0; i < 4u; ++i) state.cb_k_poly[i] = coeff[i];
  }
  if (!mix_prepare_wire(state, cmd, (bs == STEP_PAD) ? nullptr : state.cb_b_poly, state.cb_k_poly,
                        state.cb_wire)) {
    latch_error(status, TICK_ERR_CLAIM);
    return;
  }
  for (uint32_t i = 0; i < cmd.fields_len; ++i)
    cursors.shared_field_out[cmd.fields_start + i] = state.cb_wire[i];
  cursors.counts.shared_fields = cmd.fields_start + cmd.fields_len;
}

static __device__ __noinline__ void tick_bind_commit(TickContext* ctx, uint32_t round,
                                                     F128* challenge, uint32_t* status) {
  if (threadIdx.x != 0u) return;
  TickMixState& state = *ctx->state;
  TickCursors& cursors = *ctx->cursors;
  const TickCommand& cmd = state.cb_cmd;
  const uint32_t cmd_idx = state.cmd_cursor;
  const TickStep bs = bitz_step(cmd);
  const F128 tau_b =
      (bs != STEP_PAD && round < ctx->bitz_point_len) ? ctx->bitz_point[round] : kZero;
  if (cmd.bits != 0u) {
    cursors.shared_nonce_out[cmd.nonces_start] = static_cast<uint32_t>(state.cb_nonce);
    cursors.counts.shared_nonces = cmd.nonces_start + cmd.nonces_len;
  }
  cursors.challenge_out[cmd.challenges_start] = state.cb_rho;
  cursors.counts.challenges = cmd.challenges_start + cmd.challenges_len;
  *challenge = state.cb_rho;
  if (mix_bind_round(state, cmd, (bs == STEP_PAD) ? nullptr : state.cb_b_poly, state.cb_k_poly,
                     state.cb_wire, tau_b, state.cb_rho, status)) {
    if (record_receipt(cursors, ctx->header->proof_generation, cmd_idx, cmd.op,
                       expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
      ++state.round_cursor;
      ++state.cmd_cursor;
    } else if (cursors.status && *cursors.status != TICK_OK) {
      latch_error(status, *cursors.status);
    }
  }
  if (*status != TICK_OK && cursors.status) latch_error(cursors.status, *status);
}

// Device callback matching `bjk::JointDriver::bind` in `cuda/keccak_gkr/resident.cuh`.
// Compiled inside `keccak_gkr.o` (whole-program TU, 0 B `__shared__`).
// One CTA participates. All warps enter and exit uniformly on error.
BJT_FUNC void tick_keccak_bind(void* context, Sponge* duplex, uint32_t layer, uint32_t round,
                               const F128* coeff, const F128* factor, F128* challenge,
                               uint32_t* status) {
  auto* ctx = static_cast<TickContext*>(context);
  if (block_failed(status)) {
    if (threadIdx.x == 0u && ctx && ctx->cursors && ctx->cursors->status && status) {
      latch_error(ctx->cursors->status, *status);
    }
    __syncthreads();
    return;
  }
  if (!ctx || !duplex || !coeff || !challenge || !ctx->commands || !ctx->header || !ctx->state ||
      !ctx->cursors) {
    if (threadIdx.x == 0u) latch_error(status, TICK_ERR_BOUNDS);
    __syncthreads();
    return;
  }
  TickMixState& state = *ctx->state;
  TickCursors& cursors = *ctx->cursors;

  tick_bind_prepare(ctx, layer, round, coeff, factor, status);
  __syncthreads();
  if (block_failed(status)) {
    if (threadIdx.x == 0u && cursors.status) latch_error(cursors.status, *status);
    __syncthreads();
    return;
  }

  sponge_absorb_fields(*duplex, state.absorb_words, state.cb_wire, state.cb_cmd.fields_len);

  uint64_t winning_nonce = 0;
  if (state.cb_cmd.bits != 0u) {
    const bool found = block_bounded_least_nonce(*duplex, state.grind_seed, ctx->grind_minima,
                                                 state.cb_cmd.bits, winning_nonce);
    if (!found) {
      if (threadIdx.x == 0u) {
        latch_error(status, TICK_ERR_GRIND);
        if (cursors.status) latch_error(cursors.status, TICK_ERR_GRIND);
      }
      __syncthreads();
      return;
    }
  }

  const F128 squeezed = sponge_squeeze_field(*duplex);
  if (threadIdx.x == 0u) {
    state.cb_nonce = winning_nonce;
    state.cb_rho = squeezed;
  }
  __syncthreads();

  tick_bind_commit(ctx, round, challenge, status);
  __syncthreads();
}

// Refresh the per-invocation header, zero status/state/ledger, and bind all
// cursor pointers and capacities on device (0 H2D bytes on warm reuse).
__global__ void tick_init_invocation(TickContext ctx, TickHeader header, uint32_t* status_slot,
                                     F128* bitz_field_out, uint32_t* bitz_nonce_out,
                                     F128* shared_field_out, uint32_t* shared_nonce_out,
                                     F128* challenge_out, TickReceipt* ledger,
                                     TickContext* ctx_slot) {
  if (threadIdx.x == 0u) {
    if (ctx.header) {
      *const_cast<TickHeader*>(ctx.header) = header;
    }
    if (status_slot) *status_slot = TICK_OK;
    if (ctx.state) {
      *ctx.state = TickMixState{};
      ctx.state->bitz_prefix = kOne;
      ctx.state->suffix[0] = kOne;
      ctx.state->suffix[1] = kOne;
    }
    if (ctx.cursors) {
      TickCursors& c = *ctx.cursors;
      c = TickCursors{};
      c.status = status_slot;
      c.bitz_fields_cap = header.expected_bitz_fields;
      c.bitz_nonces_cap = header.expected_bitz_nonces;
      c.shared_fields_cap = header.expected_shared_fields;
      c.shared_nonces_cap = header.expected_shared_nonces;
      c.challenges_cap = header.expected_challenges;
      c.vectors_cap = header.expected_vectors;
      c.receipts_cap = header.expected_commands;
      c.bitz_field_out = bitz_field_out;
      c.bitz_nonce_out = bitz_nonce_out;
      c.shared_field_out = shared_field_out;
      c.shared_nonce_out = shared_nonce_out;
      c.challenge_out = challenge_out;
      c.ledger = ledger;
    }
    if (ctx_slot) *ctx_slot = ctx;
  }
  if (ledger) {
    for (uint32_t i = threadIdx.x; i < header.expected_commands; i += blockDim.x) {
      ledger[i] = TickReceipt{};
    }
  }
  __syncthreads();
}

// Initialize per-layer resident state from device claim/alpha addresses (0 H2D/D2H).
__global__ void tick_begin_layer(TickContext ctx, uint32_t bitz_layer, uint32_t keccak_layer,
                                 const F128* bitz_claim, const F128* k_product, const F128* alpha0,
                                 const F128* alpha1) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  if (threadIdx.x == 0u) {
    if (!ctx.state || !ctx.cursors || !bitz_claim) {
      latch_error(ctx.cursors ? ctx.cursors->status : nullptr, TICK_ERR_BOUNDS);
    } else {
      TickMixState& s = *ctx.state;
      s.claims[0] = *bitz_claim;
      s.claims[1] = k_product ? *k_product : kZero;
      s.weights[0] = alpha0 ? *alpha0 : kOne;
      s.weights[1] = alpha1 ? *alpha1 : kZero;
      s.suffix[0] = kOne;
      s.suffix[1] = kOne;
      s.bitz_prefix = kOne;
      s.bitz_local_claim = *bitz_claim;
      s.layer_index = bitz_layer;
      s.round_cursor = 0u;
      s.bitz_bound = 0u;
      s.keccak_bound = 0u;
      s.bitz_final_bound = 0u;
      s.keccak_final_bound = 0u;
      s.stage = STAGE_PROLOGUE_DONE;
      (void)keccak_layer;
    }
  }
  __syncthreads();
}

// Stage resident BitZ children and Keccak terminal triple/weights before boundary check.
__global__ void tick_load_terminals(TickContext ctx, const F128* children, const F128* t0,
                                    const F128* t1, const F128* t2, const F128* k_old_eq,
                                    const F128* k_weight, const F128* k_kappa) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  if (threadIdx.x == 0u) {
    if (!ctx.state || !children) {
      latch_error(ctx.cursors ? ctx.cursors->status : nullptr, TICK_ERR_BOUNDS);
    } else {
      TickMixState& s = *ctx.state;
      for (uint32_t i = 0; i < kArity; ++i) s.bitz_children[i] = children[i];
      if (t0 && t1 && t2) {
        s.keccak_terminals[0] = *t0;
        s.keccak_terminals[1] = *t1;
        s.keccak_terminals[2] = *t2;
      }
      if (k_old_eq) s.keccak_old_eq = *k_old_eq;
      if (k_weight) s.keccak_weight_at_pos = *k_weight;
      if (k_kappa) s.keccak_kappa = *k_kappa;
      s.stage = STAGE_TERMINALS_READY;
    }
  }
  __syncthreads();
}

// Advance one B-only suffix round after K has finished its k_rounds.
__global__ void tick_bitz_suffix_step(TickContext ctx, Sponge* duplex, uint32_t round) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  TickMixState& state = *ctx.state;
  TickCursors& cursors = *ctx.cursors;
  const uint32_t cmd_idx = state.cmd_cursor;

  if (threadIdx.x == 0u) {
    if (!duplex || !ctx.bitz_global || cmd_idx >= ctx.header->expected_commands) {
      latch_error(cursors.status, TICK_ERR_BOUNDS);
    } else {
      TickCommand& cmd = state.cb_cmd;
      cmd = ctx.commands[cmd_idx];
      if (cmd.op != OP_ROUND || cmd.arg0 != round || keccak_step(cmd) != STEP_PAD ||
          bitz_step(cmd) == STEP_PAD || bitz_step(cmd) == STEP_ABSENT) {
        latch_error(cursors.status, TICK_ERR_ORDER);
      } else if (validate_round_command(cmd, cursors, cursors.status)) {
        const F128 tau_b = round < ctx.bitz_point_len ? ctx.bitz_point[round] : kZero;
        for (uint32_t i = 0; i < kArity + 1u; ++i) state.bitz_raw[i] = ctx.bitz_global[1 + i];
        weight_equality(state.bitz_raw, kArity + 1u, state.bitz_prefix, tau_b, state.cb_b_poly);
        if (!mix_prepare_wire(state, cmd, state.cb_b_poly, nullptr, state.cb_wire)) {
          latch_error(cursors.status, TICK_ERR_CLAIM);
        } else {
          for (uint32_t i = 0; i < cmd.fields_len; ++i)
            cursors.shared_field_out[cmd.fields_start + i] = state.cb_wire[i];
          cursors.counts.shared_fields = cmd.fields_start + cmd.fields_len;
        }
      }
    }
  }
  __syncthreads();
  if (block_failed(cursors.status)) return;

  sponge_absorb_fields(*duplex, state.absorb_words, state.cb_wire, state.cb_cmd.fields_len);

  uint64_t winning_nonce = 0;
  if (state.cb_cmd.bits != 0u) {
    if (!block_bounded_least_nonce(*duplex, state.grind_seed, ctx.grind_minima, state.cb_cmd.bits,
                                   winning_nonce)) {
      if (threadIdx.x == 0u) latch_error(cursors.status, TICK_ERR_GRIND);
      __syncthreads();
      return;
    }
  }
  const F128 squeezed = sponge_squeeze_field(*duplex);
  if (threadIdx.x == 0u) {
    state.cb_nonce = winning_nonce;
    state.cb_rho = squeezed;
  }
  __syncthreads();

  if (threadIdx.x == 0u) {
    const TickCommand& cmd = state.cb_cmd;
    const F128 tau_b = round < ctx.bitz_point_len ? ctx.bitz_point[round] : kZero;
    if (cmd.bits != 0u) {
      cursors.shared_nonce_out[cmd.nonces_start] = static_cast<uint32_t>(state.cb_nonce);
      cursors.counts.shared_nonces = cmd.nonces_start + cmd.nonces_len;
    }
    cursors.challenge_out[cmd.challenges_start] = state.cb_rho;
    cursors.counts.challenges = cmd.challenges_start + cmd.challenges_len;
    if (mix_bind_round(state, cmd, state.cb_b_poly, nullptr, state.cb_wire, tau_b, state.cb_rho,
                       cursors.status)) {
      if (record_receipt(cursors, ctx.header->proof_generation, cmd_idx, cmd.op,
                         expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
        ++state.round_cursor;
        ++state.cmd_cursor;
      }
    }
  }
  __syncthreads();
}

// Validate the combined terminal equality before selector draw and K beta.
__global__ void tick_boundary_check(TickContext ctx, bool shared) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  if (threadIdx.x == 0u) {
    TickMixState& state = *ctx.state;
    TickCursors& cursors = *ctx.cursors;
    const uint32_t cmd_idx = state.cmd_cursor;
    if (cmd_idx >= ctx.header->expected_commands) {
      latch_error(cursors.status, TICK_ERR_BOUNDS);
    } else {
      const TickCommand cmd = ctx.commands[cmd_idx];
      if (cmd.op != OP_CHECK || cmd.bitz_layer != ctx.active_bitz_layer) {
        latch_error(cursors.status, TICK_ERR_ORDER);
      } else if (!check_combined_terminal(state, shared)) {
        latch_error(cursors.status, TICK_ERR_CLAIM);
      } else if (advance_op_cursors(cmd, cursors) &&
                 record_receipt(cursors, ctx.header->proof_generation, cmd_idx, OP_CHECK,
                                expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
        state.stage = STAGE_CHECKED;
        ++state.cmd_cursor;
      }
    }
  }
  __syncthreads();
}

// The derived input claim advances the schedule without changing the duplex.
__global__ void tick_publish_bitz_fields(TickContext ctx, Sponge* duplex, uint32_t cmd_index,
                                         const F128* src) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  TickMixState& state = *ctx.state;
  TickCursors& cursors = *ctx.cursors;
  if (threadIdx.x == 0u) {
    if (!duplex || cmd_index >= ctx.header->expected_commands || cmd_index != state.cmd_cursor) {
      latch_error(cursors.status, TICK_ERR_ORDER);
    } else {
      TickCommand& cmd = state.cb_cmd;
      cmd = ctx.commands[cmd_index];
      const bool valid_op = cmd.op == OP_ROOTS || cmd.op == OP_BIND_INPUT ||
                            cmd.op == OP_CHILDREN || cmd.op == OP_LEAVES;
      if (!valid_op || (cmd.op == OP_CHILDREN && cmd.fields_len != kArity) ||
          (cmd.op == OP_BIND_INPUT && cmd.fields_len != 0u)) {
        latch_error(cursors.status, TICK_ERR_ORDER);
      } else if (cmd.op == OP_BIND_INPUT) {
        if (!src) {
          latch_error(cursors.status, TICK_ERR_BOUNDS);
        } else {
          advance_op_cursors(cmd, cursors);
        }
      } else {
        if (cmd.op == OP_CHILDREN) {
          if (!src) {
            latch_error(cursors.status, TICK_ERR_BOUNDS);
          } else {
            for (uint32_t i = 0; i < kArity; ++i) state.bitz_children[i] = src[i];
            state.stage = STAGE_CHILDREN_READY;
          }
        }
        if (!cursors.status || *cursors.status == TICK_OK) {
          write_bitz_fields_and_advance(cmd, src, cursors);
        }
      }
    }
  }
  __syncthreads();
  if (block_failed(cursors.status)) return;

  if (state.cb_cmd.fields_len != 0u) {
    sponge_absorb_fields(*duplex, state.absorb_words,
                         cursors.bitz_field_out + state.cb_cmd.fields_start,
                         state.cb_cmd.fields_len);
  }
  if (threadIdx.x == 0u) {
    const TickCommand& cmd = state.cb_cmd;
    if (record_receipt(cursors, ctx.header->proof_generation, cmd_index, cmd.op,
                       expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
      ++state.cmd_cursor;
    }
  }
  __syncthreads();
}

// Grind PoW nonce on the live duplex (writing `bitz_nonce_out`), squeeze BitZ challenges
// (`OP_COLUMNS`, `OP_SLOTS`, or `OP_SELECTOR` before the Keccak beta), and record receipt.
__global__ void tick_bitz_draw(TickContext ctx, Sponge* duplex, uint32_t cmd_index,
                               F128* bitz_claim_out) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  TickMixState& state = *ctx.state;
  TickCursors& cursors = *ctx.cursors;
  if (threadIdx.x == 0u) {
    if (!duplex || cmd_index >= ctx.header->expected_commands || cmd_index != state.cmd_cursor) {
      latch_error(cursors.status, TICK_ERR_ORDER);
    } else {
      state.cb_cmd = ctx.commands[cmd_index];
      validate_bitz_draw_command(state.cb_cmd, cursors);
    }
  }
  __syncthreads();
  if (block_failed(cursors.status)) return;

  uint64_t winning_nonce = 0;
  if (state.cb_cmd.bits != 0u) {
    if (!block_bounded_least_nonce(*duplex, state.grind_seed, ctx.grind_minima, state.cb_cmd.bits,
                                   winning_nonce)) {
      if (threadIdx.x == 0u) latch_error(cursors.status, TICK_ERR_GRIND);
      __syncthreads();
      return;
    }
    if (threadIdx.x == 0u) {
      cursors.bitz_nonce_out[state.cb_cmd.nonces_start] = static_cast<uint32_t>(winning_nonce);
    }
    __syncthreads();
  }

  for (uint32_t i = 0; i < state.cb_cmd.challenges_len; ++i) {
    const F128 squeezed = sponge_squeeze_field(*duplex);
    if (threadIdx.x == 0u) {
      cursors.challenge_out[state.cb_cmd.challenges_start + i] = squeezed;
      if (state.cb_cmd.op == OP_SELECTOR && i < 2u) state.selector[i] = squeezed;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0u) {
    const TickCommand& cmd = state.cb_cmd;
    if (cmd.op == OP_SELECTOR) {
      const F128 next_claim = combine_bitz_children(state.bitz_children, state.selector);
      state.claims[0] = next_claim;
      state.bitz_local_claim = next_claim;
      if (bitz_claim_out) *bitz_claim_out = next_claim;
      state.stage = STAGE_SELECTOR_DRAWN;
    }
    if (advance_op_cursors(cmd, cursors) &&
        record_receipt(cursors, ctx.header->proof_generation, cmd_index, cmd.op,
                       expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
      ++state.cmd_cursor;
    }
  }
  __syncthreads();
}

// Execute one standalone BitZ round (WRITER_BITZ, EqFactored wire), writing proof fields
// and PoW nonce before advancing cursors and updating the layer claim.
__global__ void tick_bitz_standalone_round(TickContext ctx, Sponge* duplex, uint32_t cmd_index,
                                           uint32_t round) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  TickMixState& state = *ctx.state;
  TickCursors& cursors = *ctx.cursors;
  if (threadIdx.x == 0u) {
    if (!duplex || !ctx.bitz_global || cmd_index >= ctx.header->expected_commands ||
        cmd_index != state.cmd_cursor) {
      latch_error(cursors.status, TICK_ERR_ORDER);
    } else {
      TickCommand& cmd = state.cb_cmd;
      cmd = ctx.commands[cmd_index];
      if (cmd.op != OP_ROUND || cmd.arg0 != round) {
        latch_error(cursors.status, TICK_ERR_ORDER);
      } else if (validate_bitz_round_command(cmd, cursors, cursors.status)) {
        const F128 tau_b = round < ctx.bitz_point_len ? ctx.bitz_point[round] : kZero;
        for (uint32_t i = 0; i < kArity; ++i) state.cb_wire[i] = ctx.bitz_global[2u + i];
        if (!f128_eq(eq_factored_q0(state.cb_wire, state.claims[0], tau_b), ctx.bitz_global[1u])) {
          latch_error(cursors.status, TICK_ERR_CLAIM);
        } else {
          for (uint32_t i = 0; i < kArity; ++i)
            cursors.bitz_field_out[cmd.fields_start + i] = state.cb_wire[i];
        }
      }
    }
  }
  __syncthreads();
  if (block_failed(cursors.status)) return;

  sponge_absorb_fields(*duplex, state.absorb_words, state.cb_wire, kArity);

  uint64_t winning_nonce = 0;
  if (state.cb_cmd.bits != 0u) {
    if (!block_bounded_least_nonce(*duplex, state.grind_seed, ctx.grind_minima, state.cb_cmd.bits,
                                   winning_nonce)) {
      if (threadIdx.x == 0u) latch_error(cursors.status, TICK_ERR_GRIND);
      __syncthreads();
      return;
    }
    if (threadIdx.x == 0u) {
      cursors.bitz_nonce_out[state.cb_cmd.nonces_start] = static_cast<uint32_t>(winning_nonce);
    }
    __syncthreads();
  }

  const F128 squeezed = sponge_squeeze_field(*duplex);
  if (threadIdx.x == 0u) {
    const TickCommand& cmd = state.cb_cmd;
    const F128 tau_b = round < ctx.bitz_point_len ? ctx.bitz_point[round] : kZero;
    cursors.challenge_out[cmd.challenges_start] = squeezed;
    state.claims[0] = eval_eq_factored_wire(state.cb_wire, state.claims[0], tau_b, squeezed);
    state.bitz_local_claim = state.claims[0];
    state.last_rho = squeezed;
    if (advance_op_cursors(cmd, cursors) &&
        record_receipt(cursors, ctx.header->proof_generation, cmd_index, cmd.op,
                       expected_receipt_layer(cmd), expected_receipt_round(cmd))) {
      ++state.round_cursor;
      ++state.cmd_cursor;
    }
  }
  __syncthreads();
}

// Record a single zero-payload boundary op receipt and advance its vector cursor (if any).
// Rejects any command with unwritten proof fields, nonces, or challenges.
__global__ void tick_record_op_receipt(TickContext ctx, uint32_t cmd_index, uint32_t op,
                                       uint32_t layer, uint32_t round) {
  if (block_failed(ctx.cursors ? ctx.cursors->status : nullptr)) return;
  if (threadIdx.x == 0u) {
    TickMixState& state = *ctx.state;
    TickCursors& cursors = *ctx.cursors;
    if (cmd_index >= ctx.header->expected_commands || cmd_index != state.cmd_cursor) {
      latch_error(cursors.status, TICK_ERR_ORDER);
    } else {
      const TickCommand cmd = ctx.commands[cmd_index];
      if (cmd.op != op || expected_receipt_layer(cmd) != layer ||
          expected_receipt_round(cmd) != round || cmd.fields_len != 0u || cmd.nonces_len != 0u ||
          cmd.challenges_len != 0u) {
        latch_error(cursors.status, TICK_ERR_ORDER);
      } else if (advance_op_cursors(cmd, cursors) &&
                 record_receipt(cursors, ctx.header->proof_generation, cmd_index, op, layer,
                                round)) {
        ++state.cmd_cursor;
      }
    }
  }
  __syncthreads();
}

// Merge the Keccak terminal status word into the joint first-error latch after Phase::Tail.
__global__ void tick_merge_status(TickContext ctx, const uint32_t* peer_status) {
  if (threadIdx.x == 0u && peer_status && ctx.cursors && ctx.cursors->status) {
    const uint32_t code = *peer_status;
    if (code != TICK_OK) latch_error(ctx.cursors->status, code);
  }
}

namespace {

constexpr unsigned kTickThreads = 256;

__global__ void tick_install_driver(uint64_t common_addr, uint64_t context_addr) {
  if (threadIdx.x != 0u) return;
  auto* slot = reinterpret_cast<bjk::JointDriver*>(static_cast<uintptr_t>(common_addr));
  slot->context = reinterpret_cast<void*>(static_cast<uintptr_t>(context_addr));
  slot->bind = tick_keccak_bind;
}

template <typename T>
__host__ inline const T* device_const_ptr(uint64_t addr) {
  return reinterpret_cast<const T*>(static_cast<uintptr_t>(addr));
}

template <typename T>
__host__ inline T* device_mut_ptr(uint64_t addr) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
}

}  // namespace
}  // namespace bjc_ticks

extern "C" int binary_jolt_preload_bitz_ticks() {
  return int(binary_jolt_preload(
      bjc_ticks::tick_init_invocation, bjc_ticks::tick_install_driver, bjc_ticks::tick_begin_layer,
      bjc_ticks::tick_load_terminals, bjc_ticks::tick_bitz_suffix_step,
      bjc_ticks::tick_boundary_check, bjc_ticks::tick_publish_bitz_fields,
      bjc_ticks::tick_bitz_draw, bjc_ticks::tick_bitz_standalone_round,
      bjc_ticks::tick_record_op_receipt, bjc_ticks::tick_merge_status));
}

extern "C" int binary_jolt_bitz_ticks_init_invocation(
    cudaStream_t stream, const bjc_ticks::TickContext* ctx, const bjc_ticks::TickHeader* header,
    uint64_t status_addr, uint64_t bitz_field_addr, uint64_t bitz_nonce_addr,
    uint64_t shared_field_addr, uint64_t shared_nonce_addr, uint64_t challenge_addr,
    uint64_t ledger_addr, uint64_t context_addr, uint64_t common_addr) {
  if (!ctx || !header || !ctx->state || !ctx->cursors || !status_addr || !ledger_addr ||
      !context_addr) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_init_invocation<<<1, bjc_ticks::kTickThreads, 0, stream>>>(
      *ctx, *header, bjc_ticks::device_mut_ptr<uint32_t>(status_addr),
      bjc_ticks::device_mut_ptr<bjc_ticks::F128>(bitz_field_addr),
      bjc_ticks::device_mut_ptr<uint32_t>(bitz_nonce_addr),
      bjc_ticks::device_mut_ptr<bjc_ticks::F128>(shared_field_addr),
      bjc_ticks::device_mut_ptr<uint32_t>(shared_nonce_addr),
      bjc_ticks::device_mut_ptr<bjc_ticks::F128>(challenge_addr),
      bjc_ticks::device_mut_ptr<bjc_ticks::TickReceipt>(ledger_addr),
      bjc_ticks::device_mut_ptr<bjc_ticks::TickContext>(context_addr));
  const cudaError_t init_err = cudaGetLastError();
  if (init_err != cudaSuccess) return int(init_err);
  if (common_addr != 0u) {
    bjc_ticks::tick_install_driver<<<1, 32, 0, stream>>>(common_addr, context_addr);
    return int(cudaGetLastError());
  }
  return int(cudaSuccess);
}

extern "C" int binary_jolt_bitz_ticks_begin_layer(cudaStream_t stream,
                                                  const bjc_ticks::TickContext* ctx,
                                                  uint32_t bitz_layer, uint32_t keccak_layer,
                                                  uint64_t bitz_claim_addr,
                                                  uint64_t k_product_addr, uint64_t alpha0_addr,
                                                  uint64_t alpha1_addr) {
  if (!ctx || !ctx->state || !ctx->cursors || !bitz_claim_addr) return int(cudaErrorInvalidValue);
  bjc_ticks::tick_begin_layer<<<1, 32, 0, stream>>>(
      *ctx, bitz_layer, keccak_layer, bjc_ticks::device_const_ptr<bjc_ticks::F128>(bitz_claim_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(k_product_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(alpha0_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(alpha1_addr));
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_load_terminals(cudaStream_t stream,
                                                     const bjc_ticks::TickContext* ctx,
                                                     uint64_t children_addr, uint64_t t0_addr,
                                                     uint64_t t1_addr, uint64_t t2_addr,
                                                     uint64_t k_old_eq_addr,
                                                     uint64_t k_weight_addr,
                                                     uint64_t k_kappa_addr) {
  if (!ctx || !ctx->state || !ctx->cursors || !children_addr) return int(cudaErrorInvalidValue);
  bjc_ticks::tick_load_terminals<<<1, 32, 0, stream>>>(
      *ctx, bjc_ticks::device_const_ptr<bjc_ticks::F128>(children_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(t0_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(t1_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(t2_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(k_old_eq_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(k_weight_addr),
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(k_kappa_addr));
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_suffix_step(cudaStream_t stream,
                                                  const bjc_ticks::TickContext* ctx,
                                                  uint64_t duplex_addr, uint32_t round) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors || !duplex_addr) {
    return int(cudaErrorInvalidValue);
  }
  auto* duplex = bjc_ticks::device_mut_ptr<bjc_ticks::Sponge>(duplex_addr);
  bjc_ticks::tick_bitz_suffix_step<<<1, bjc_ticks::kTickThreads, 0, stream>>>(*ctx, duplex, round);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_boundary_check(cudaStream_t stream,
                                                     const bjc_ticks::TickContext* ctx,
                                                     uint32_t shared) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors || shared > 1u) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_boundary_check<<<1, 32, 0, stream>>>(*ctx, shared != 0u);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_publish_fields(cudaStream_t stream,
                                                     const bjc_ticks::TickContext* ctx,
                                                     uint64_t duplex_addr, uint32_t cmd_index,
                                                     uint64_t src_addr) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors || !duplex_addr) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_publish_bitz_fields<<<1, bjc_ticks::kTickThreads, 0, stream>>>(
      *ctx, bjc_ticks::device_mut_ptr<bjc_ticks::Sponge>(duplex_addr), cmd_index,
      bjc_ticks::device_const_ptr<bjc_ticks::F128>(src_addr));
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_draw_bitz(cudaStream_t stream,
                                                const bjc_ticks::TickContext* ctx,
                                                uint64_t duplex_addr, uint32_t cmd_index,
                                                uint64_t bitz_claim_out_addr) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors || !duplex_addr) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_bitz_draw<<<1, bjc_ticks::kTickThreads, 0, stream>>>(
      *ctx, bjc_ticks::device_mut_ptr<bjc_ticks::Sponge>(duplex_addr), cmd_index,
      bjc_ticks::device_mut_ptr<bjc_ticks::F128>(bitz_claim_out_addr));
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_standalone_round(cudaStream_t stream,
                                                       const bjc_ticks::TickContext* ctx,
                                                       uint64_t duplex_addr, uint32_t cmd_index,
                                                       uint32_t round) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors || !duplex_addr) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_bitz_standalone_round<<<1, bjc_ticks::kTickThreads, 0, stream>>>(
      *ctx, bjc_ticks::device_mut_ptr<bjc_ticks::Sponge>(duplex_addr), cmd_index, round);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_record_receipt(cudaStream_t stream,
                                                     const bjc_ticks::TickContext* ctx,
                                                     uint32_t cmd_index, uint32_t op,
                                                     uint32_t layer, uint32_t round) {
  if (!ctx || !ctx->commands || !ctx->header || !ctx->state || !ctx->cursors) {
    return int(cudaErrorInvalidValue);
  }
  bjc_ticks::tick_record_op_receipt<<<1, 32, 0, stream>>>(*ctx, cmd_index, op, layer, round);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_merge_status(cudaStream_t stream,
                                                   const bjc_ticks::TickContext* ctx,
                                                   uint64_t peer_status_addr) {
  if (!ctx || !ctx->cursors || !peer_status_addr) return int(cudaErrorInvalidValue);
  bjc_ticks::tick_merge_status<<<1, 32, 0, stream>>>(
      *ctx, bjc_ticks::device_const_ptr<uint32_t>(peer_status_addr));
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_ticks_graph_begin(cudaStream_t stream) {
  return int(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
}

extern "C" int binary_jolt_bitz_ticks_graph_end(cudaStream_t stream, void** exec_out) {
  if (!exec_out) return int(cudaErrorInvalidValue);
  *exec_out = nullptr;
  cudaGraph_t raw = nullptr;
  cudaError_t err = cudaStreamEndCapture(stream, &raw);
  if (err != cudaSuccess) {
    if (raw) cudaGraphDestroy(raw);
    return int(err);
  }
  if (!raw) return int(cudaErrorInvalidValue);
  cudaGraphExec_t exec = nullptr;
  err = cudaGraphInstantiate(&exec, raw, 0);
  cudaGraphDestroy(raw);
  if (err != cudaSuccess) return int(err);
  *exec_out = exec;
  return int(cudaSuccess);
}

extern "C" int binary_jolt_bitz_ticks_graph_launch(cudaStream_t stream, void* exec) {
  if (!exec) return int(cudaErrorInvalidValue);
  return int(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), stream));
}

extern "C" void binary_jolt_bitz_ticks_graph_destroy(void* exec) {
  if (exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}

extern "C" int binary_jolt_bitz_ticks_copy_drain(
    cudaStream_t stream, uint64_t status_addr, uint64_t cursors_addr, uint64_t bitz_wire_addr,
    uint64_t bitz_wire_bytes, uint64_t shared_wire_addr, uint64_t shared_wire_bytes,
    uint64_t ledger_addr, uint64_t ledger_bytes, uint32_t* status_out,
    bjc_ticks::TickCursorCounts* cursors_out, uint8_t* bitz_wire_out, uint8_t* shared_wire_out,
    uint8_t* ledger_out) {
  if (!status_addr || !status_out || !cursors_addr || !cursors_out) {
    return int(cudaErrorInvalidValue);
  }
  cudaError_t err =
      cudaMemcpyAsync(status_out, bjc_ticks::device_const_ptr<uint32_t>(status_addr),
                      sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemcpyAsync(cursors_out,
                        bjc_ticks::device_const_ptr<bjc_ticks::TickCursorCounts>(cursors_addr),
                        sizeof(bjc_ticks::TickCursorCounts), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return int(err);
  if (bitz_wire_bytes != 0u) {
    if (!bitz_wire_addr || !bitz_wire_out) return int(cudaErrorInvalidValue);
    err = cudaMemcpyAsync(bitz_wire_out, bjc_ticks::device_const_ptr<uint8_t>(bitz_wire_addr),
                          size_t(bitz_wire_bytes), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return int(err);
  }
  if (shared_wire_bytes != 0u) {
    if (!shared_wire_addr || !shared_wire_out) return int(cudaErrorInvalidValue);
    err = cudaMemcpyAsync(shared_wire_out, bjc_ticks::device_const_ptr<uint8_t>(shared_wire_addr),
                          size_t(shared_wire_bytes), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return int(err);
  }
  if (ledger_bytes != 0u) {
    if (!ledger_addr || !ledger_out) return int(cudaErrorInvalidValue);
    err = cudaMemcpyAsync(ledger_out, bjc_ticks::device_const_ptr<uint8_t>(ledger_addr),
                          size_t(ledger_bytes), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return int(err);
  }
  return int(cudaStreamSynchronize(stream));
}
