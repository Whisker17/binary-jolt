//! Empty advice families keep the static ADVICE consumer in bytecode checking.

#![expect(
    clippy::unwrap_used,
    reason = "the regression constructs admitted bytecode and geometry"
)]

use crate::claims::bytecode_read::{
    BytecodeConsumer, BytecodeReadAddressInputClaims, FamilyOccupancy,
};
use crate::stages::memory::bytecode::MemoryBytecodeBatchSumchecks;
use crate::transcript::recorded_fixture;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BytecodeRow, Configuration, Layout, Mode, Variant};
use jolt_field::{One, Zero, F128};
use jolt_verifier::stages::relations::ConcreteSumcheck;

// keep: (c) Bytecode reduction retains terms for missing advice
#[test]
fn empty_advice_families_keep_the_advice_consumer_in_the_public_bytecode_reduction() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
    let empty_inputs = BytecodeReadAddressInputClaims::default();
    assert_eq!(
        BytecodeConsumer::Advice.producer(FamilyOccupancy::EMPTY),
        None
    );

    // The geometry constructor fixes r_3 to Boolean zero, selecting cycle 0.
    let empty = MemoryBytecodeBatchSumchecks::<F128>::for_geometry(3, &layout)
        .unwrap()
        .bytecode_read_address
        .with_occupancy(FamilyOccupancy::EMPTY);
    let active = empty.clone().with_occupancy(FamilyOccupancy {
        advice: true,
        ..FamilyOccupancy::EMPTY
    });
    let challenges = empty
        .draw_challenges(&mut recorded_fixture(b"empty-advice-public-coverage"))
        .unwrap();
    let active_challenges = active
        .draw_challenges(&mut recorded_fixture(b"empty-advice-public-coverage"))
        .unwrap();
    assert_eq!(challenges, active_challenges);
    let advice_coefficient = challenges
        .consumers()
        .into_iter()
        .find_map(|(consumer, coefficient)| {
            (consumer == BytecodeConsumer::Advice).then_some(coefficient)
        })
        .unwrap();
    assert!(!advice_coefficient.is_zero());

    let mut active_inputs = empty_inputs.clone();
    active_inputs.advice = Some(F128::one());
    let active_claim = active.input_claim(&active_inputs, &challenges).unwrap();
    let empty_claim = empty.input_claim(&empty_inputs, &challenges).unwrap();
    assert_eq!(active_claim - empty_claim, advice_coefficient);

    // An executed ADVICE row keeps its static Advice weight when every advice
    // family is empty, so the read check sees the missing record.
    let advice = BytecodeRow {
        variant: Some(Variant::ADVICE),
        mode: Some(Mode::Mul(MOpcode::MUL)),
        imm: u64::from(Mode::Mul(MOpcode::MUL).code()),
        rd: 10,
        rs1: 2,
        rs2: 4,
        ..BytecodeRow::default()
    };
    let empty_weights = empty.public_weights(&challenges).unwrap();
    let active_weights = active.public_weights(&challenges).unwrap();
    assert_eq!(
        empty_weights.row(&advice, 0).unwrap(),
        active_weights.row(&advice, 0).unwrap()
    );
}
