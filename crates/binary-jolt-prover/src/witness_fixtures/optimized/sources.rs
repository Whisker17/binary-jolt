//! Committed-table ground truth for the replay cache and packed kernel source.
#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::support;

use binary_jolt_arith::{Layout, Variant};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::HostTraceColumns;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{
    error::BinaryJoltProverError,
    plane::{BinaryJoltWitness, Witness, WitnessId, WitnessTrace, WitnessTraceRef},
};
use common::constants::RAM_START_ADDRESS;
use std::sync::Arc;

#[test]
fn source_indices_are_total() {
    let (_, _, witness) = support::counting_loop();
    let source = support::narrow(&witness).view();
    for cycle in [source.cycles(), usize::MAX] {
        for word in 0..=source.trace_words() {
            assert_eq!(source.trace_word(word, cycle), 0);
        }
        assert_eq!(source.bytecode_index(cycle), 0);
        for column in 0..=source.digit_columns() {
            assert_eq!(source.digit(column, cycle), None);
        }
    }
    for word in [source.trace_words(), usize::MAX] {
        assert_eq!(source.trace_word(word, 0), 0);
    }
    for row in [source.bytecode_rows(), usize::MAX] {
        for word in 0..=source.bytecode_words() {
            assert_eq!(source.bytecode_word(word, row), 0);
        }
        assert_eq!(source.row_digit(source.layout().variant(), row), None);
    }
    for word in [source.bytecode_words(), usize::MAX] {
        assert_eq!(source.bytecode_word(word, 0), 0);
    }
    for column in [source.digit_columns(), usize::MAX] {
        assert_eq!(source.bits(column), 0);
        assert!(!source.by_row(column));
        assert_eq!(source.digit(column, 0), None);
        assert_eq!(source.row_digit(column, 0), None);
        assert_eq!(source.layout().committed(column), None);
    }
    assert!(matches!(
        support::narrow(&witness).reader().lane(usize::MAX),
        Err(BinaryJoltProverError::CycleIndex { .. })
    ));
}

#[test]
fn wide_literal_witness_prepares_its_literal_digits_through_the_session() {
    // `(18, 32)` packs `18 + 32 + 15 = 65` bits, so its replay columns are `u128`.
    let layout = Layout::new(18, 32, 0).unwrap();
    let program = (0..6_u64)
        .map(|row| {
            let word = if row == 5 {
                support::asm::sd(1, 2, 0)
            } else {
                support::asm::addi(1, 1, 1)
            };
            (RAM_START_ADDRESS + 4 * row, word)
        })
        .collect::<Vec<_>>();
    let bytecode =
        StaticBytecode::new(Arc::new(support::harness::bytecode(&program, &layout))).unwrap();
    // Bytecode index 5, the `sd` row, RAM index 0x3210_abcd, then the
    // position and flag bits and that row's configuration selector.
    let packed = 0xcfb4_c842_af34_0005_u128;
    let mut columns = HostTraceColumns::<u128>::allocate(1).unwrap();
    columns.digits[0] = packed;
    let trace = Witness::new(Arc::new(TraceLayout::new(&layout)), columns, &bytecode).unwrap();
    let registers = vec![0; layout.configuration().register_count()];
    let witness = BinaryJoltWitness {
        initial_registers: registers.clone(),
        final_registers: registers,
        layout,
        bytecode,
        bits: vec![[0; 4]; 2].into(),
        trace: WitnessTrace::Wide(trace),
        variant_cycles: [0; Variant::SELECTOR_ROWS],
        initial_ram: Arc::default(),
        ram_ports: RamPortEvents::EMPTY,
        port_calls: Arc::default(),
        precompile_records: Some(Arc::default()),
        final_ram: Arc::new(Vec::new()),
        final_pc: 0,
        id: WitnessId::default(),
    };
    let WitnessTraceRef::Wide(trace) = witness.trace() else {
        unreachable!("the fixture has wide replay geometry");
    };
    let mut state = BinaryProofState::for_witness(trace).unwrap();
    let prepared = state.prepare_source().unwrap();
    let source = prepared.source();
    // Each column is its digit plus one, zero for absence: six 3-bit bytecode
    // digits, eight 4-bit RAM digits, two position digits and the variant; then
    // the four read kinds, the three set flags, `rs1`, `rs2` and `rd` of
    // `sd x1, x2` (0, 1, 2) and the store kind.
    let expected = [
        6_u16, 1, 1, 1, 1, 1, 14, 13, 12, 11, 1, 2, 3, 4, 6, 6, 26, 0, 11, 0, 0, 1, 1, 1, 1, 2, 3,
        1,
    ];
    let prefix_columns = 24;
    assert_eq!(source.bytecode_index(0), 5);
    assert_eq!(source.digit_columns(), expected.len());
    assert_eq!(source.layout().rs1(), prefix_columns);
    let mut digits = vec![u16::MAX; expected.len()];
    source.digits(0..1, &mut digits);
    assert_eq!(digits, expected);
    let mut prefix = vec![u16::MAX; prefix_columns];
    source.digits_prefix(0..1, prefix_columns, &mut prefix);
    assert_eq!(prefix, expected[..prefix_columns]);
    for (column, &encoded) in expected.iter().enumerate() {
        assert_eq!(
            source.digit(column, 0),
            encoded.checked_sub(1).map(usize::from),
            "column {column}"
        );
    }
}
