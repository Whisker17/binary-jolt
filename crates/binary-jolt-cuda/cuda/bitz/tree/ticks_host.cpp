// Host C++17 entry points compiling `bitz/tree/ticks.cuh` under `test-utils`.
#include "bitz/tree/ticks.cuh"

extern "C" uint32_t binary_jolt_bitz_ticks_host_validate_round(const bjc_ticks::TickCommand* cmd,
                                                               uint32_t fields_cap,
                                                               uint32_t nonces_cap,
                                                               uint32_t challenges_cap,
                                                               uint32_t* status) {
  if (!cmd || !status) return 0u;
  bjc_ticks::F128 dummy_fields[1]{};
  uint32_t dummy_nonces[1]{};
  bjc_ticks::F128 dummy_challenges[1]{};
  bjc_ticks::TickCursors cursors{};
  cursors.status = status;
  cursors.shared_fields_cap = fields_cap;
  cursors.shared_nonces_cap = nonces_cap;
  cursors.challenges_cap = challenges_cap;
  cursors.shared_field_out = dummy_fields;
  cursors.shared_nonce_out = dummy_nonces;
  cursors.challenge_out = dummy_challenges;
  return bjc_ticks::validate_round_command(*cmd, cursors, status) ? 1u : 0u;
}

extern "C" uint32_t binary_jolt_bitz_ticks_host_record_receipt(
    bjc_ticks::TickReceipt* ledger, uint32_t cap, uint64_t generation, uint32_t cmd_index,
    const bjc_ticks::TickCommand* cmd, uint32_t* receipts, uint32_t* cmd_cursor, uint32_t* status) {
  if (!cmd || !receipts || !cmd_cursor || !status) return 0u;
  bjc_ticks::TickCursors cursors{};
  cursors.status = status;
  cursors.counts.receipts = *receipts;
  cursors.receipts_cap = cap;
  cursors.ledger = ledger;
  const bool ok = bjc_ticks::record_receipt(cursors, generation, cmd_index, cmd->op,
                                            bjc_ticks::expected_receipt_layer(*cmd),
                                            bjc_ticks::expected_receipt_round(*cmd));
  *receipts = cursors.counts.receipts;
  if (ok) ++(*cmd_cursor);
  return ok ? 1u : 0u;
}

extern "C" void binary_jolt_bitz_ticks_host_expected_receipt(const bjc_ticks::TickCommand* cmd,
                                                             uint32_t* layer_out,
                                                             uint32_t* round_out) {
  if (!cmd || !layer_out || !round_out) return;
  *layer_out = bjc_ticks::expected_receipt_layer(*cmd);
  *round_out = bjc_ticks::expected_receipt_round(*cmd);
}

extern "C" uint32_t binary_jolt_bitz_ticks_host_check_terminal(const bjc_ticks::TickMixState* state,
                                                               uint32_t shared) {
  if (!state) return 0u;
  return bjc_ticks::check_combined_terminal(*state, shared != 0u) ? 1u : 0u;
}

extern "C" uint32_t binary_jolt_bitz_ticks_host_advance_cursors(
    const bjc_ticks::TickCommand* cmd, const bjc_ticks::TickHeader* header,
    bjc_ticks::TickCursorCounts* counts, uint32_t* status) {
  if (!cmd || !header || !counts || !status) return 0u;
  bjc_ticks::TickCursors cursors{};
  cursors.counts = *counts;
  cursors.bitz_fields_cap = header->expected_bitz_fields;
  cursors.bitz_nonces_cap = header->expected_bitz_nonces;
  cursors.shared_fields_cap = header->expected_shared_fields;
  cursors.shared_nonces_cap = header->expected_shared_nonces;
  cursors.challenges_cap = header->expected_challenges;
  cursors.vectors_cap = header->expected_vectors;
  cursors.receipts_cap = header->expected_commands;
  cursors.status = status;
  const bool ok = bjc_ticks::advance_op_cursors(*cmd, cursors);
  *counts = cursors.counts;
  return ok ? 1u : 0u;
}

extern "C" uint32_t binary_jolt_bitz_ticks_host_write_bitz_fields(
    const bjc_ticks::TickCommand* cmd, const bjc_ticks::TickHeader* header,
    const bjc_ticks::F128* src, bjc_ticks::F128* bitz_field_out,
    bjc_ticks::TickCursorCounts* counts, uint32_t* status) {
  if (!cmd || !header || !counts || !status) return 0u;
  bjc_ticks::TickCursors cursors{};
  cursors.counts = *counts;
  cursors.bitz_fields_cap = header->expected_bitz_fields;
  cursors.bitz_nonces_cap = header->expected_bitz_nonces;
  cursors.shared_fields_cap = header->expected_shared_fields;
  cursors.shared_nonces_cap = header->expected_shared_nonces;
  cursors.challenges_cap = header->expected_challenges;
  cursors.vectors_cap = header->expected_vectors;
  cursors.receipts_cap = header->expected_commands;
  cursors.bitz_field_out = bitz_field_out;
  cursors.status = status;
  const bool ok = bjc_ticks::write_bitz_fields_and_advance(*cmd, src, cursors);
  *counts = cursors.counts;
  return ok ? 1u : 0u;
}

extern "C" uint32_t binary_jolt_bitz_ticks_host_write_bitz_draw(
    const bjc_ticks::TickCommand* cmd, const bjc_ticks::TickHeader* header, uint64_t nonce,
    const bjc_ticks::F128* challenges, uint32_t* bitz_nonce_out, bjc_ticks::F128* challenge_out,
    bjc_ticks::TickCursorCounts* counts, uint32_t* status) {
  if (!cmd || !header || !counts || !status) return 0u;
  bjc_ticks::TickCursors cursors{};
  cursors.counts = *counts;
  cursors.bitz_fields_cap = header->expected_bitz_fields;
  cursors.bitz_nonces_cap = header->expected_bitz_nonces;
  cursors.shared_fields_cap = header->expected_shared_fields;
  cursors.shared_nonces_cap = header->expected_shared_nonces;
  cursors.challenges_cap = header->expected_challenges;
  cursors.vectors_cap = header->expected_vectors;
  cursors.receipts_cap = header->expected_commands;
  cursors.bitz_nonce_out = bitz_nonce_out;
  cursors.challenge_out = challenge_out;
  cursors.status = status;
  const bool ok = bjc_ticks::write_bitz_draw_and_advance(*cmd, nonce, challenges, cursors);
  *counts = cursors.counts;
  return ok ? 1u : 0u;
}

extern "C" void binary_jolt_bitz_ticks_host_combine_children(const bjc_ticks::F128* children,
                                                             const bjc_ticks::F128* selector,
                                                             bjc_ticks::F128* out) {
  if (!children || !selector || !out) return;
  *out = bjc_ticks::combine_bitz_children(children, selector);
}

extern "C" void binary_jolt_bitz_ticks_host_eval_eq_factored(const bjc_ticks::F128* wire,
                                                             const bjc_ticks::F128* claim,
                                                             const bjc_ticks::F128* tau,
                                                             const bjc_ticks::F128* rho,
                                                             bjc_ticks::F128* out) {
  if (!wire || !claim || !tau || !rho || !out) return;
  *out = bjc_ticks::eval_eq_factored_wire(wire, *claim, *tau, *rho);
}
