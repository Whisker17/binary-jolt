//! RV64M family links reject incorrect ADVICE destinations; instructions
//! with `rd = x0` lower to `NOOP` and need no family record.

use super::support::{asm, harness, replay::State};
use crate::wire;
use binary_jolt_arith::bytecode::ApertureError;
use binary_jolt_arith::bytecode::LoweringInstruction;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{
    Addon, Bytecode, BytecodeError, Configuration, CycleFacts, Layout, TraceExponent,
};
use binary_jolt_isa::decode_instruction;
use binary_jolt_isa::INSTRUCTION_BYTES;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::plane::{BinaryJoltWitness, WitnessTraceRef};
use binary_jolt_prover::prover::{prove, prove_wide, CpuBackend, ProverPreprocessing};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{inspect, inspect_checked, stream::ReadSection};
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};

use std::sync::Arc;

pub(super) const LOG_T: u8 = 6;

/// MUL: ADD with `funct7 = 1`.
pub(super) fn mul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    asm::add(rd, rs1, rs2) | 1 << 25
}

/// DIV: XOR with `funct7 = 1`.
pub(super) fn div(rd: u8, rs1: u8, rs2: u8) -> u32 {
    asm::xor(rd, rs1, rs2) | 1 << 25
}

/// The counting loop with `middle` before the loop. The interpreter has no
/// M extension, so it executes `AND rd, rs1, rs2` for each instruction there:
/// the lowered row is `ADVICE` (or `NOOP` for `rd = x0`), whose destination
/// value is free.
fn words(middle: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let field = |instruction: u32, shift: u32| ((instruction >> shift) & 0x1f) as u8;
    let executed: Vec<_> = middle
        .iter()
        .map(|&instruction| {
            asm::and(
                field(instruction, 7),
                field(instruction, 15),
                field(instruction, 20),
            )
        })
        .collect();
    let prefix = [
        asm::auipc(2, 0),
        asm::addi(2, 2, -8),
        asm::addi(1, 0, 0),
        asm::addi(3, 0, 3),
    ];
    let suffix = [asm::addi(1, 1, 1), asm::blt(1, 3, -4), asm::jolt_success()];
    let program = |middle: &[u32]| [&prefix[..], middle, &suffix[..]].concat();
    (program(middle), program(&executed))
}

/// A statement, preprocessing and witness for `lowered` text under `rv64im`,
/// traced by the interpreter over `executed`. The bytecode comes from
/// `Bytecode::preprocess_descriptors`, which lowers M rows to `ADVICE`/`NOOP`.
fn fixture(
    instruction: u32,
    mode: ProgramMode,
) -> (Statement, ProverPreprocessing<WhirBits>, BinaryJoltWitness) {
    let (statement, preprocessing, witness, _) = fixture_with(&[instruction], mode);
    (statement, preprocessing, witness)
}

/// [`fixture`] with every instruction of `middle` before the loop, and the
/// traced cycle facts.
pub(super) fn fixture_with(
    middle: &[u32],
    mode: ProgramMode,
) -> (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    fixture_at(middle, mode, LOG_T, None)
}

fn fixture_at<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    middle: &[u32],
    mode: ProgramMode,
    log_T: u8,
    dimensions: Option<(usize, usize)>,
) -> (
    Statement,
    ProverPreprocessing<S>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    fixture_config_at(
        Configuration::RV64I.with(Addon::M),
        middle,
        mode,
        log_T,
        dimensions,
    )
}

fn fixture_config_at<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
    middle: &[u32],
    mode: ProgramMode,
    log_T: u8,
    dimensions: Option<(usize, usize)>,
) -> (
    Statement,
    ProverPreprocessing<S>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    let (lowered, executed) = words(middle);
    let program_size = (lowered.len() as u64 * INSTRUCTION_BYTES).next_multiple_of(8);
    let image_end = 4 + lowered.len().div_ceil(2);
    let mut log_K_ram = dimensions.map_or_else(
        || {
            configuration
                .min_log_ram()
                .max(image_end.next_power_of_two().trailing_zeros() as usize)
        },
        |(_, ram)| ram,
    );
    let natural = 5_usize.max(image_end.next_power_of_two().trailing_zeros() as usize);
    let mut memory_config = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: if log_K_ram > natural {
            8 << log_K_ram
        } else {
            0
        },
        program_size: Some(program_size),
    };
    let mut memory_layout = MemoryLayout::try_new(&memory_config).unwrap();
    let at = |words: &[u32]| -> Vec<(u64, u32)> {
        words
            .iter()
            .enumerate()
            .map(|(i, word)| (RAM_START_ADDRESS + 4 * i as u64, *word))
            .collect()
    };
    let source_profile = configuration.source_profile();
    let instructions: Vec<_> = at(&lowered)
        .into_iter()
        .map(|(pc, word)| {
            LoweringInstruction::Source(
                decode_instruction(word, pc, false, &source_profile).unwrap(),
            )
        })
        .collect();
    let mut log_K = dimensions.map_or_else(
        || lowered.len().next_power_of_two().ilog2() as usize,
        |(bytecode, _)| bytecode,
    );
    let (_, bytecode) = loop {
        let layout = Layout::new_with_configuration(
            log_K,
            log_K_ram,
            memory_layout.get_lowest_address(),
            configuration,
        )
        .unwrap();
        match Bytecode::preprocess_descriptors(&instructions, &layout) {
            Err(BytecodeError::PcRange(ApertureError::Extent { .. })) => log_K += 1,
            result => break (layout, Arc::new(result.unwrap())),
        }
    };
    let image: Vec<_> = lowered
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| {
            let value = u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32);
            (4 + i as u64, value)
        })
        .collect();
    let machine_config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<S>::new(
        Arc::clone(&bytecode),
        image,
        machine_config,
        (),
        RAM_START_ADDRESS,
    )
    .unwrap();
    if dimensions.is_none() {
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let required = (image_end - 1).bit_width() as usize;
        if required > log_K_ram {
            log_K_ram = required;
            memory_config.heap_size = 8 << log_K_ram;
            memory_layout = MemoryLayout::try_new(&memory_config).unwrap();
            assert_eq!(memory_layout.get_lowest_address(), metadata.lowest_address);
        }
    }
    let statement = Statement {
        continuation: None,
        device: JoltDevice {
            inputs: vec![0x12, 0x34],
            outputs: vec![],
            panic: false,
            memory_layout,
            ..JoltDevice::default()
        },
    };
    let executed = at(&executed);
    let last_pc = executed.last().unwrap().0;
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(log_T)).unwrap(),
        log_K_ram as u8,
        last_pc,
    )
    .unwrap();
    let layout = checked.layout().clone();
    let initial_ram = preprocessing.initial_ram(&checked);
    let mut initial = State::new(RAM_START_ADDRESS);
    for &(index, value) in &initial_ram {
        initial.set_ram_word(index, value);
    }
    let mut machine = harness::machine(&executed, &layout, &initial);
    let facts: Vec<_> = (0..1_usize << log_T)
        .map(|_| {
            let record = machine.step().unwrap();
            harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
        })
        .collect();
    assert_eq!(machine.pc(), last_pc);
    let witness = BinaryJoltWitness::from_facts(
        layout,
        preprocessing.shared_bytecode().clone(),
        &facts,
        initial_ram,
    )
    .unwrap();
    (statement, preprocessing, witness, facts)
}

/// The fixture traces AND in place of MUL/DIV, producing an incorrect
/// ADVICE destination. The family link rejects that mismatch in both modes.
#[test]
fn an_incorrect_multiply_destination_is_rejected_by_the_family_link() {
    for (name, instruction) in [("MUL", mul(5, 3, 3)), ("DIV", div(5, 3, 3))] {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (statement, preprocessing, witness) = fixture(instruction, mode);
            let proof = prove::<WhirBits>(
                &preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
            assert_eq!(header.exponents(), [0]);
            let counts = header.counts().unwrap().integer_counts;
            assert_eq!(counts.iter().sum::<u64>(), 1);
            assert_eq!(
                counts[if name == "MUL" {
                    MOpcode::MUL
                } else {
                    MOpcode::DIV
                } as usize],
                1
            );
            let error = verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap_err();
            assert!(
                matches!(
                    error,
                    BinaryJoltVerifierError::Batch { .. }
                        | BinaryJoltVerifierError::Integer(_)
                        | BinaryJoltVerifierError::Verifier(_)
                ),
                "{name} {mode:?}: {error:?}"
            );
        }
    }
}

/// The same MUL and DIV with `rd = x0` lower to `NOOP`, carry no lane and
/// prove in both program modes.
#[test]
fn a_multiply_without_a_destination_lowers_to_noop_and_proves() {
    for (name, instruction) in [("MUL", mul(0, 3, 3)), ("DIV", div(0, 3, 3))] {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (statement, preprocessing, witness) = fixture(instruction, mode);
            let proof = prove::<WhirBits>(
                &preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap_or_else(|error| panic!("{name} {mode:?}: {error:?}"));
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();
        }
    }
}

/// Native and integer columns retain their growth and shape boundaries.
#[test]
fn balanced_native_columns_prove_with_and_without_family_growth() {
    for calls in [1, 512] {
        assert_growth::<WhirBits>(Configuration::RV64I.with(Addon::M), None, 0, calls, false);
        assert_growth::<TransparentBits>(
            Configuration::RV64I.with(Addon::Zbc),
            Some((20, 20)),
            0,
            calls,
            false,
        );
        assert_growth::<WhirBits>(
            Configuration::RV64I.with(Addon::M),
            Some((20, 20)),
            0,
            calls,
            false,
        );
    }
    let (words, _, _) = super::misaligned_program(&vec![asm::sd(5, 12, 3); 769]);
    let traced = super::trace_program(&words);
    let (preprocessing, witness) =
        super::traced_fixture::<TransparentBits>(&traced, ProgramMode::Public);
    assert_eq!(witness.layout().log_sheets(), 0);
    assert_proof_growth::<TransparentBits>(
        super::zicclsm(),
        None,
        769,
        true,
        &traced.statement,
        &preprocessing,
        &witness,
    );
}

fn assert_growth<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
    dimensions: Option<(usize, usize)>,
    log_sheets: usize,
    calls: usize,
    grows: bool,
) {
    // AND, MUL and CLMUL agree because x1 is zero before these instructions.
    let instruction = if configuration.m() {
        mul(5, 3, 1)
    } else {
        asm::add(5, 3, 1) | (5 << 25) | (1 << 12)
    };
    let (statement, preprocessing, witness, _) = fixture_config_at::<S>(
        configuration,
        &vec![instruction; calls],
        ProgramMode::Public,
        10,
        dimensions,
    );
    assert_eq!(witness.layout().log_sheets(), log_sheets);
    assert_proof_growth::<S>(
        configuration,
        dimensions,
        calls,
        grows,
        &statement,
        &preprocessing,
        &witness,
    );
}

fn assert_proof_growth<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
    dimensions: Option<(usize, usize)>,
    calls: usize,
    grows: bool,
    statement: &Statement,
    preprocessing: &ProverPreprocessing<S>,
    witness: &BinaryJoltWitness,
) {
    let (proof, items) = wire::capture(|| {
        match witness.trace() {
        WitnessTraceRef::Narrow(_) => prove::<S>(
            preprocessing,
            statement,
            witness,
            &BinaryJoltBackend::optimized(),
        ),
        WitnessTraceRef::Wide(_) => prove_wide::<S>(
            preprocessing,
            statement,
            witness,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
        ),
    }
    .unwrap_or_else(|error| {
        panic!("{configuration} dimensions={dimensions:?} calls={calls}: {error:?}; selected native sheets={}, bytecode widths={:?}, RAM widths={:?}",
            witness.layout().log_sheets(),
            witness.layout().bytecode_ra().iter().map(|chunk| chunk.bits()).collect::<Vec<_>>(),
            witness.layout().ram_ra().iter().map(|chunk| chunk.bits()).collect::<Vec<_>>(),
        )
    })
    });
    let header = inspect(&proof, preprocessing.verifier(), statement).unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), statement).unwrap();
    if configuration.m() {
        assert_eq!(header.exponents(), [0]);
        assert!(checked.prepared_integer().unwrap().plan().is_some());
        assert_eq!(
            header.counts().unwrap().integer_counts.iter().sum::<u64>(),
            calls as u64
        );
        assert!(witness
            .layout()
            .bytecode_ra()
            .iter()
            .chain(witness.layout().ram_ra())
            .all(|chunk| chunk.bits() <= 5));
    }
    if configuration.m() {
        assert_eq!(checked.layout().log_sheets(), 0);
        assert!(checked
            .layout()
            .bytecode_ra()
            .iter()
            .chain(checked.layout().ram_ra())
            .all(|chunk| chunk.bits() <= 5));
    }
    assert_eq!(
        checked.families().grows(),
        grows,
        "{configuration} dimensions={dimensions:?} calls={calls}"
    );
    let log_committed = checked.families().placement().log_committed_sheets();
    if grows {
        assert!(log_committed > checked.layout().log_sheets());
    } else {
        assert_eq!(log_committed, checked.layout().log_sheets());
    }
    let reads = wire::check(&proof, preprocessing.verifier(), statement);
    assert_ne!(proof.len(), 0);
    let mut tampered = proof;
    let columns: Vec<_> = items.iter().filter(|i| i.label == "open.columns").collect();
    assert_eq!(!columns.is_empty(), grows);
    if grows {
        for item in columns.into_iter().rev() {
            drop(tampered.drain(item.range.clone()));
        }
    } else {
        let opening = reads.section_start(ReadSection::MainOpening).unwrap();
        drop(tampered.splice(opening..opening, [0; PARTIALS * 16]));
    }
    assert!(
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            statement,
            &tampered,
            ByteAdmission::Execution,
            Single::default()
        ))
        .is_err(),
        "{configuration}"
    );
}

pub(super) fn fixture_with_scheme<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    middle: &[u32],
    mode: ProgramMode,
) -> (
    Statement,
    ProverPreprocessing<S>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    fixture_at::<S>(middle, mode, LOG_T, None)
}
