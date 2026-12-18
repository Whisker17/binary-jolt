//! Witness ownership, replayed facts and public output contracts.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail the enclosing test"
)]

use super::support;

use binary_jolt_arith::{Configuration, Layout, Variant};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{HostTraceColumns, TraceBuildError};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    error::BinaryJoltProverError,
    key::StaticBytecode,
    plane::{BinaryJoltWitness, BinaryWitnessView, Witness, WitnessId, WitnessTrace},
    prover::{prove, prove_observed, prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_verifier::transcript::{with_recorded_init_observer, RecordedTranscript};
use binary_jolt_verifier::{
    admission::Admission,
    points::WordLift,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::{Zero, F128};
use jolt_poly::Polynomial;
use std::sync::Arc;

/// Extends retained final RAM using prepared bit weights; inconsistent final-RAM lengths return an error.
fn ram_final_with_lift(
    witness: BinaryWitnessView<'_>,
    lift: &WordLift<F128>,
) -> Result<Polynomial<F128>, BinaryJoltProverError> {
    let expected = BinaryJoltWitness::ram_words(witness.layout)?;
    if witness.final_ram.len() != expected {
        return Err(BinaryJoltProverError::FinalRamLength {
            expected,
            found: witness.final_ram.len(),
        });
    }
    let mut values = Vec::with_capacity(expected);
    for &word in witness.final_ram.iter() {
        values.push(lift.evaluate(word));
    }
    Ok(Polynomial::new(values))
}

#[test]
fn output_check_names_the_first_public_word_and_rejects_layout_mismatch() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        5,
        witness.final_pc,
    )
    .unwrap();
    witness.check_outputs(&checked).unwrap();
    let mut changed = statement.clone();
    changed.device.outputs.push(1);
    let checked_output = CheckedInputs::of_statement(
        &preprocessing,
        &changed,
        witness.trace_exponent().unwrap(),
        5,
        witness.final_pc,
    )
    .unwrap();
    assert!(matches!(
        witness.check_outputs(&checked_output),
        Err(BinaryJoltProverError::OutputMismatch {
            index: 1,
            expected: 1,
            found: 0,
        })
    ));
    let mut wrong_layout = witness.clone();
    wrong_layout.layout = Layout::new(4, 5, witness.layout.lowest_address()).unwrap();
    assert!(matches!(
        wrong_layout.check_outputs(&checked),
        Err(BinaryJoltProverError::OutputLayoutMismatch)
    ));
    drop(wrong_layout);
    let mut wrong_ram = witness;
    let _ = Arc::get_mut(&mut wrong_ram.final_ram).unwrap().pop();
    assert!(matches!(
        wrong_ram.check_outputs(&checked),
        Err(BinaryJoltProverError::FinalRamLength {
            expected: 32,
            found: 31
        })
    ));
    assert!(matches!(
        ram_final_with_lift(
            support::narrow(&wrong_ram).plane_view(),
            &WordLift::new(&[F128::zero(); 6]).unwrap()
        ),
        Err(BinaryJoltProverError::FinalRamLength {
            expected: 32,
            found: 31
        })
    ));
}

#[test]
fn prove_admission_reports_the_required_length_and_both_witness_lengths() {
    let (statement, verifier, witness) = support::counting_loop();
    let preprocessing = verifier;
    let backend = BinaryJoltBackend::optimized();
    // A checked trace view has a power-of-two cycle count, so only the
    // committed table takes the non-power-of-two length.
    for (bits, words) in [(63, 64), (32, 64), (64, 32)] {
        let mut changed = witness.clone();
        *changed.bits = witness.bits[..bits].iter().copied().collect();
        let WitnessTrace::Narrow(trace) = &mut changed.trace else {
            panic!("narrow fixture")
        };
        *trace = trace
            .edited(|columns| {
                for column in &mut columns.words {
                    column.truncate(words);
                }
                columns.digits.truncate(words);
            })
            .unwrap();
        assert!(matches!(
            prove(&preprocessing, &statement, &changed, &backend),
            Err(BinaryJoltProverError::RowCount {
                expected,
                bits: found_bits,
                words: found_words,
            }) if expected == words && found_bits == bits && found_words == words
        ));
    }
}

// The heap admits the large RAM domain without allocating it.
fn set_heap(statement: &mut Statement, heap_size: u64) {
    let memory = &statement.device.memory_layout;
    statement.device.memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: memory.max_input_size,
        max_trusted_advice_size: memory.max_trusted_advice_size,
        max_untrusted_advice_size: memory.max_untrusted_advice_size,
        max_output_size: memory.max_output_size,
        stack_size: memory.stack_size,
        heap_size,
        program_size: Some(memory.program_size),
    })
    .unwrap();
}

fn counting_loop_with_ram(
    log_ram: u8,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    let (statement, source, witness) = support::counting_loop();
    let program = ProgramMode::Committed;
    let admission =
        Admission::fixture_with_ram::<TransparentBits>(Configuration::RV64I, program, log_ram);
    let preprocessing = ProverPreprocessing::admitted(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        MachineConfig {
            program,
            ..MachineConfig::default()
        },
        (),
        &admission,
        source.program().metadata().entry_pc,
    )
    .unwrap();
    (statement, preprocessing, witness)
}

#[test]
fn prove_admission_rejects_a_wide_witness_by_its_row_count_before_commitment() {
    let (mut statement, preprocessing, narrow) = counting_loop_with_ram(32);
    set_heap(&mut statement, 1 << 34);
    let layout = Layout::new(18, 32, narrow.layout.lowest_address()).unwrap();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        narrow.trace_exponent().unwrap(),
        32,
        narrow.final_pc,
    )
    .unwrap();
    assert_eq!(
        (
            layout.log_sheets(),
            checked.log_K_bytecode(),
            checked.layout().log_sheets()
        ),
        (0, 3, 0)
    );
    let trace_layout = Arc::new(TraceLayout::new(&layout));
    assert!(trace_layout.fields().packed::<u64>().is_err());
    let bytecode = StaticBytecode::new(Arc::new(support::harness::bytecode(
        &[(RAM_START_ADDRESS, support::asm::sd(1, 2, 0))],
        &layout,
    )))
    .unwrap();
    let trace = Witness::new(
        trace_layout,
        HostTraceColumns::<u128>::allocate(2).unwrap(),
        &bytecode,
    )
    .unwrap();
    let registers = vec![0; layout.configuration().register_count()];
    let witness = BinaryJoltWitness {
        port_calls: Arc::default(),
        precompile_records: Some(Arc::default()),
        initial_registers: registers.clone(),
        final_registers: registers,
        layout,
        bytecode,
        bits: vec![[0; 4]; 1].into(),
        trace: WitnessTrace::Wide(trace),
        variant_cycles: [0; Variant::SELECTOR_ROWS],
        initial_ram: Arc::default(),
        ram_ports: RamPortEvents::EMPTY,
        final_ram: Arc::new(Vec::new()),
        final_pc: narrow.final_pc,
        id: WitnessId::default(),
    };
    let mut phases = Vec::new();
    assert!(matches!(
        prove_observed(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            |phase| phases.push(phase),
        ),
        Err(BinaryJoltProverError::RowCount {
            expected,
            bits: 1,
            words,
        }) if expected == witness.cycle_count() && words == expected
    ));
    assert_eq!(phases, ["admit"]);
}

/// The reference prover reads 64-bit packed digit words. A statement whose
/// checked layout packs more, `(18, 32)` at `18 + 32 + 9 + 6 = 65` bits, is
/// refused at admission with that width, after the statement checks and before
/// the witness's row count or any commitment.
#[test]
fn prove_admission_refuses_a_checked_layout_wider_than_u64_digits() {
    let (mut statement, _, narrow) = support::counting_loop();
    set_heap(&mut statement, 1 << 34);
    let layout = Layout::new(18, 32, narrow.layout.lowest_address()).unwrap();
    let bytecode = Arc::new(support::harness::bytecode(
        &[(RAM_START_ADDRESS, support::asm::sd(1, 2, 0))],
        &layout,
    ));
    let config = MachineConfig::default();
    let preprocessing = ProverPreprocessing::<TransparentBits>::admitted(
        Arc::clone(&bytecode),
        vec![],
        config,
        (),
        &Admission::fixture_with_ram::<TransparentBits>(Configuration::RV64I, config.program, 32),
        RAM_START_ADDRESS,
    )
    .unwrap();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        narrow.trace_exponent().unwrap(),
        32,
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert_eq!((checked.log_K_bytecode(), checked.log_K_ram()), (18, 32));
    let trace_layout = Arc::new(TraceLayout::new(&layout));
    assert_eq!(trace_layout.fields().required_bits(), 65);
    let bytecode = StaticBytecode::new(bytecode).unwrap();
    let trace = Witness::new(
        trace_layout,
        HostTraceColumns::<u128>::allocate(2).unwrap(),
        &bytecode,
    )
    .unwrap();
    let registers = vec![0; layout.configuration().register_count()];
    let witness = BinaryJoltWitness {
        port_calls: Arc::default(),
        precompile_records: Some(Arc::default()),
        initial_registers: registers.clone(),
        final_registers: registers,
        layout,
        bytecode,
        bits: vec![[0; 4]; 2].into(),
        trace: WitnessTrace::Wide(trace),
        variant_cycles: [0; Variant::SELECTOR_ROWS],
        initial_ram: Arc::default(),
        ram_ports: RamPortEvents::EMPTY,
        final_ram: Arc::new(Vec::new()),
        final_pc: RAM_START_ADDRESS,
        id: WitnessId::default(),
    };
    let mut phases = Vec::new();
    assert!(matches!(
        prove_observed(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            |phase| phases.push(phase),
        ),
        Err(BinaryJoltProverError::Kernel(BinaryJoltKernelError::Trace(
            TraceBuildError::PackedWidth {
                required: 65,
                available: 64,
            }
        )))
    ));
    assert_eq!(phases, ["admit"]);
}

#[test]
fn extra_trace_sheet_is_rejected_before_commitment() {
    let (mut statement, preprocessing, mut witness) = counting_loop_with_ram(24);
    set_heap(&mut statement, 1 << 27);
    assert_eq!(witness.layout.log_K_bytecode(), 3);
    witness.layout = Layout::new(24, 24, witness.layout.lowest_address()).unwrap();
    assert_eq!(witness.layout.log_sheets(), 0);
    witness.bits = vec![[0; 4]; 128].into();
    let backend = BinaryJoltBackend::optimized();
    assert!(matches!(
        prove(&preprocessing, &statement, &witness, &backend),
        Err(BinaryJoltProverError::RowCount {
            expected: 64,
            bits: 128,
            words: 64
        })
    ));
    let mut events = Vec::new();
    assert!(matches!(
        prove_observed(&preprocessing, &statement, &witness, &backend, |event| {
            events.push(event);
        }),
        Err(BinaryJoltProverError::RowCount {
            expected: 64,
            bits: 128,
            words: 64
        })
    ));
    assert_eq!(events, ["admit"]);
}

#[test]
fn prove_admission_rejects_a_narrow_witness_with_another_bytecode_exponent() {
    let (statement, preprocessing, mut witness) = support::counting_loop();
    witness.layout = Layout::new(
        witness.layout.log_K_bytecode() + 1,
        witness.layout.log_K_ram(),
        witness.layout.lowest_address(),
    )
    .unwrap();
    assert!(matches!(
        prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized()
        ),
        Err(BinaryJoltProverError::OutputLayoutMismatch)
    ));
}

#[test]
fn constructors_leave_final_ram_uniquely_owned() {
    let (statement, _, witness) = support::counting_loop();
    assert_eq!(Arc::strong_count(&witness.final_ram), 1);
    let from_bits = BinaryJoltWitness::from_bits(
        witness.layout.clone(),
        witness.bytecode.clone(),
        Arc::clone(&witness.bits),
        witness.initial_ram().to_vec(),
        witness.final_pc,
    )
    .unwrap();
    assert_eq!(Arc::strong_count(&from_bits.final_ram), 1);
    let synthetic = BinaryJoltWitness::synthetic(
        19,
        witness.layout.clone(),
        witness.bytecode.clone(),
        &statement.device.memory_layout,
        witness.initial_ram().to_vec(),
        6,
    )
    .unwrap();
    assert_eq!(Arc::strong_count(&synthetic.final_ram), 1);
}

#[test]
fn prove_rejects_final_ram_length_before_preamble_and_commitment() {
    let (statement, verifier, mut witness) = support::counting_loop();
    let preprocessing = verifier;
    for length in [0, 31, 33] {
        Arc::get_mut(&mut witness.final_ram)
            .unwrap()
            .resize(length, 0);
        let result = with_recorded_init_observer(
            || panic!("invalid RAM reached the preamble"),
            || {
                prove_with_transcript::<TransparentBits, RecordedTranscript>(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                )
            },
        );
        assert!(
            matches!(result, Err(BinaryJoltProverError::FinalRamLength { expected: 32, found }) if found == length)
        );
    }
}

#[test]
fn continuation_replay_carries_nonzero_registers_and_ram() {
    let (_, _, whole) = support::counting_loop();
    let cut = whole.cycle_count() / 2;
    let first = BinaryJoltWitness::from_bits(
        whole.layout.clone(),
        whole.bytecode.clone(),
        whole.bits[..cut].to_vec().into(),
        whole.initial_ram().to_vec(),
        whole.cycle_words(cut - 1).unwrap().next_pc,
    )
    .unwrap();
    assert!(first.final_registers().iter().any(|&word| word != 0));
    let ram = first
        .final_ram()
        .iter()
        .enumerate()
        .filter_map(|(index, &word)| (word != 0).then_some((index as u64, word)))
        .collect();
    let second = BinaryJoltWitness::from_bits_with_registers(
        whole.layout.clone(),
        whole.bytecode.clone(),
        whole.bits[cut..].to_vec().into(),
        ram,
        whole.final_pc(),
        first.final_registers().to_vec(),
    )
    .unwrap();
    assert_eq!(second.initial_registers(), first.final_registers());
    assert_eq!(second.final_registers(), whole.final_registers());
    assert_eq!(second.final_ram(), whole.final_ram());
    for cycle in 0..cut {
        assert_eq!(
            second.cycle_words(cycle).unwrap(),
            whole.cycle_words(cut + cycle).unwrap()
        );
    }
    let mut invalid = first.final_registers().to_vec();
    invalid[0] = 1;
    assert!(matches!(
        BinaryJoltWitness::from_bits_with_registers(
            whole.layout.clone(),
            whole.bytecode.clone(),
            Arc::clone(whole.bits()),
            whole.initial_ram().to_vec(),
            whole.final_pc(),
            invalid,
        ),
        Err(BinaryJoltProverError::InitialRegisters)
    ));
}
