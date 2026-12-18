//! Independent decoded-row definitions for bytecode acceptance checks.

use binary_jolt_arith::{Bytecode, BytecodeRow, Codec, Configuration};
use binary_jolt_verifier::points::{eq_index, PointsError};
use binary_jolt_verifier::public::bytecode::{packed_columns, BytecodeReadPoints};
use jolt_field::{Ring, Zero, F128};

pub fn lift(word: u64, p: &[F128]) -> F128 {
    (0..64)
        .map(|i| eq_index(p, i).unwrap() * F128::from_u64((word >> i) & 1))
        .sum()
}

pub fn functions(
    configuration: Configuration,
    row: &BytecodeRow,
    pc: u64,
    p: &BytecodeReadPoints<F128>,
) -> [F128; 16] {
    let Some(v) = row.variant else {
        let mut values = [F128::zero(); 16];
        values[1] = lift(pc.wrapping_add(4), &p.r_bit);
        values[3] = lift(pc, &p.r_bit);
        values[14] = values[3];
        values[15] = values[3];
        return values;
    };
    [
        lift(row.imm, &p.r_bit),
        lift(pc.wrapping_add(4), &p.r_bit),
        lift(row.pc_plus_imm, &p.r_bit),
        lift(pc, &p.r_bit),
        eq_index(&p.q_variant, configuration.selector(v).unwrap()).unwrap(),
        v.shift().map_or(F128::zero(), |s| {
            eq_index(&p.q_shift, s.kind.index()).unwrap()
        }),
        v.access()
            .and_then(|a| a.kind)
            .map_or(F128::zero(), |a| eq_index(&p.q_access, a.index()).unwrap()),
        v.key_kind()
            .map_or(F128::zero(), |k| eq_index(&p.q_key, k.index()).unwrap()),
        F128::from_u64(u64::from(v.branch().is_some())),
        eq_index(&p.a_reg, usize::from(row.rs1)).unwrap(),
        eq_index(&p.a_reg, usize::from(row.rs2)).unwrap(),
        eq_index(&p.a_reg, usize::from(row.rd)).unwrap(),
        eq_index(&p.a_reg, usize::from(row.rd)).unwrap(),
        F128::from_u64(u64::from(v.is_store())),
        lift(pc, &p.r_bit),
        lift(pc, &p.r_bit),
    ]
}

/// Encodes test bytecode with the production codec before folding its packed lanes.
#[expect(
    clippy::expect_used,
    reason = "malformed bytecode fixtures fail the test"
)]
pub fn columns(
    bytecode: &Bytecode,
    codec: &Codec,
    point: &[F128],
) -> Result<[F128; 256], PointsError> {
    let rows = bytecode
        .rows()
        .iter()
        .map(|row| codec.encode(row))
        .collect::<Result<Vec<_>, _>>()
        .expect("test bytecode rows must encode with the production codec");
    packed_columns(&rows, point)
}
