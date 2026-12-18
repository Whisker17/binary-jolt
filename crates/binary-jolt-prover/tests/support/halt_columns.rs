use binary_jolt_arith::{lanes::LaneLayout, BytecodeRow, Configuration, Variant, SHEET_COLUMNS};
use binary_jolt_verifier::public::bytecode::HaltSuccessor;
use jolt_field::{CanonicalEncoding, Zero, F128};

/// Evaluates the row predicate on each static column's basis row.
pub(super) fn halt_column_weights(
    configuration: Configuration,
    panic: bool,
) -> [F128; SHEET_COLUMNS] {
    let lanes = LaneLayout::new(configuration);
    let mut weights = [F128::zero(); SHEET_COLUMNS];
    let base = BytecodeRow {
        variant: Some(Variant::ADD),
        ..Default::default()
    };
    let weight =
        |row| F128::from_bytes_le_reduced(&HaltSuccessor::row_value(&row, panic).to_le_bytes());
    let baseline = weight(base);
    for (lane, variant) in lanes.variant.zip(configuration.variants()) {
        weights[lane] = weight(BytecodeRow {
            variant: Some(variant),
            ..base
        });
    }
    for (lane, bit) in lanes.imm_low.zip(0..) {
        weights[lane] = weight(BytecodeRow {
            imm: 1 << bit,
            ..base
        }) - baseline;
    }
    for (lane, rs1) in lanes.rs1.zip(configuration.register_names().skip(1)) {
        weights[lane] = weight(BytecodeRow { rs1, ..base }) - baseline;
    }
    for (lane, rs2) in lanes.rs2.zip(configuration.register_names().skip(1)) {
        weights[lane] = weight(BytecodeRow { rs2, ..base }) - baseline;
    }
    weights
}
