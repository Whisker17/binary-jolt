//! Final-PC range checks and algebraic rejection of an unfetched hole.
#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "acceptance fixtures must be valid"
)]

#[expect(
    dead_code,
    reason = "this test needs only the packed bytecode fold helper"
)]
#[path = "../../tests/support/bytecode.rs"]
mod bytecode_support;
mod reach;
use super::support::narrow;
use crate::prover::backend::{
    AdvisedRam, LinkWitness, MemoryReadInputs, MemoryValueInputs, ReduceCyclesInputs,
};
use crate::public_tables::{bytecode_index, bytecode_tables, BytecodeMembership};
use crate::recorder::StreamRecorder;
use crate::stages::hosted::{HostedOutcome, HostedProver, HostedRecorder};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_kernels::memory::{CycleWeights, RowWeight};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::statement::TraceExponent;
use bytecode_support::columns;

use std::{collections::BTreeMap, sync::Arc};

use binary_jolt_arith::rows::LANE_ROWS;
use binary_jolt_arith::{
    bytecode::ApertureError, Addon, BitsBuilder, Bytecode, BytecodeError, Codec, Configuration,
    CycleFacts, LaneWitness, Layout,
};
use binary_jolt_isa::decode_instruction;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    plane::{BinaryJoltPlane, BinaryJoltWitness},
    prover::{prove, ProverPreprocessing},
    stages::{
        memory::image as memory_image, memory::read as memory_read, memory::value as memory_value,
        reduce::cycles as reduce_cycles, router::cycles as router_cycles,
        router::slots as router_slots, spartan::lane as spartan_outer,
    },
};
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening, BitsWire, Face, StaticOpening},
    error::BinaryJoltVerifierError,
    ids::{OpeningId, RelationId, VirtualPolynomial},
    points::{eq_index, equality_table},
    program::{MachineConfig, ProgramMode},
    proof::{inspect, write_header},
    stages::memory::bytecode::{
        verify as address_verify, BytecodeReadAddress, BytecodeReadAddressChallenges,
        BytecodeReadAddressOutputClaims, MemoryBytecodeBatchOutputClaims,
    },
    stages::spartan::lane::{spartan_outer::EQ_TAU, SpartanLaneBatchInputClaims},
    statement::{CheckedInputs, Statement},
    transcript::{preamble, BinaryJoltTranscript},
    verifier::{verify, ByteAdmission, SheetFold, Single, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_field::{One, Ring, Zero, F128};
use jolt_kernels::{
    reference::naive::NaiveSumcheckProver, KernelContext, ProverInputs, SumcheckKernel,
};
use jolt_poly::{BindingOrder, Polynomial, UnivariatePoly};
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};
use jolt_sumcheck::{prove_batch, ProveRounds, SequentialRounds, SumcheckError, SumcheckRecorder};
use jolt_transcript::FieldTranscript;

fn verify_bytes(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(VerifyRequest::bytes(
        preprocessing,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
}

fn source(slot: usize, kind: Kind, operands: NormalizedOperands) -> SourceInstruction {
    SourceInstruction::new(
        kind,
        SourceInstructionRow {
            address: RAM_START_ADDRESS as usize + 4 * slot,
            operands,
            inline: None,
            is_compressed: false,
        },
    )
}

const GF128: Configuration = Configuration::RV64I.with(Addon::Xgf128);
const CONFIGURATIONS: [Configuration; 2] = [Configuration::RV64I, GF128];
// FMUL128 x8:x9, x2:x3, x4:x5.
const FMUL128: u32 = 0xc041_040b;

fn fixture_with_extra(
    extra: Option<usize>,
    mode: ProgramMode,
    configuration: Configuration,
) -> (Statement, ProverPreprocessing<WhirBits>, BinaryJoltWitness) {
    let (statement, preprocessing, witness, _) = fixture_with_program(extra, mode, configuration);
    (statement, preprocessing, witness)
}

/// The least bytecode exponent whose table holds the text.
fn least_bytecode(
    program: &[SourceInstruction],
    lowest_address: u64,
    configuration: Configuration,
) -> (Layout, Bytecode) {
    let mut log_K = 9;
    loop {
        let layout =
            Layout::new_with_configuration(log_K, 8, lowest_address, configuration).unwrap();
        match Bytecode::preprocess(program, &layout) {
            Err(BytecodeError::PcRange(ApertureError::Extent { .. })) => log_K += 1,
            result => return (layout, result.unwrap()),
        }
    }
}

fn fixture_with_program(
    extra: Option<usize>,
    mode: ProgramMode,
    configuration: Configuration,
) -> (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    Vec<SourceInstruction>,
) {
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(1040),
    })
    .unwrap();
    let mut program = vec![
        source(
            0,
            Kind::AUIPC,
            NormalizedOperands {
                rd: Some(1),
                ..Default::default()
            },
        ),
        source(
            1,
            Kind::ADDI,
            NormalizedOperands {
                rs1: Some(1),
                rd: Some(1),
                imm: -8,
                ..Default::default()
            },
        ),
        source(
            2,
            Kind::ADDI,
            NormalizedOperands {
                rs1: Some(0),
                rd: Some(2),
                imm: 1,
                ..Default::default()
            },
        ),
        source(
            3,
            Kind::SD,
            NormalizedOperands {
                rs1: Some(1),
                rs2: Some(2),
                ..Default::default()
            },
        ),
    ];
    for slot in (4..256).chain((!configuration.xgf128()).then_some(258)) {
        program.push(source(
            slot,
            Kind::ADDI,
            NormalizedOperands {
                rs1: Some(0),
                rd: Some(0),
                ..Default::default()
            },
        ));
    }
    if configuration.xgf128() {
        for slot in [257, 258] {
            let pc = RAM_START_ADDRESS + 4 * slot;
            let instruction =
                decode_instruction(FMUL128, pc, false, &configuration.source_profile()).unwrap();
            program.push(instruction);
        }
    }
    if let Some(slot) = extra {
        program.push(source(
            slot,
            Kind::JoltSuccess,
            NormalizedOperands::default(),
        ));
    }
    let (layout, bytecode) =
        least_bytecode(&program, memory_layout.get_lowest_address(), configuration);
    let bytecode = Arc::new(bytecode);
    let statement = Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout,
            ..Default::default()
        },
    };
    let preprocessing = ProverPreprocessing::new(
        Arc::clone(&bytecode),
        vec![],
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        RAM_START_ADDRESS,
    )
    .unwrap();
    let temporary_pc = RAM_START_ADDRESS + 4 * 255;
    let initial_ram = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::literal::<8>(),
        8,
        temporary_pc,
    )
    .unwrap()
    .input_words()
    .to_vec();
    let mut facts = (0..256)
        .map(|index| CycleFacts {
            bytecode_index: index,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    facts[0].rd_post_value = RAM_START_ADDRESS;
    facts[1].rd_pre_value = RAM_START_ADDRESS;
    facts[1].rd_post_value = RAM_START_ADDRESS - 8;
    facts[1].rs1_value = RAM_START_ADDRESS;
    facts[2].rd_post_value = 1;
    facts[3].rs2_value = RAM_START_ADDRESS - 8;
    facts[3].rd_pre_value = 1;
    facts[3].rd_post_value = 1;
    facts[3].ram_word_index = (RAM_START_ADDRESS - 8 - layout.lowest_address()) / 8;
    facts[3].ram_post_value = 1;
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let bits = facts
        .iter()
        .map(|fact| builder.bits_row(fact).unwrap())
        .collect();
    let mut witness = BinaryJoltWitness::from_bits(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        bits,
        initial_ram,
        temporary_pc,
    )
    .unwrap();
    // Replay pins a valid final PC at construction; bypass that one check while
    // retaining the real final fallthrough of the straight-line trace.
    witness.final_pc = RAM_START_ADDRESS + 4 * 256;
    let final_pc = witness.final_pc;
    witness
        .trace
        .edit_words(|words| words[TraceLayout::next_pc()][255] = final_pc)
        .unwrap();
    (statement, preprocessing, witness, program)
}

/// Statement check 7 rejects these before any batch, on both sides.
fn assert_final_pc_error(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &mut [u8],
    start: usize,
    final_pc: u64,
    expected: &BinaryJoltVerifierError,
) {
    let header = inspect(proof, preprocessing, statement).unwrap();
    let error = CheckedInputs::of_statement(
        preprocessing,
        statement,
        header.log_T(),
        header.log_K_ram(),
        final_pc,
    )
    .err()
    .unwrap();
    assert_eq!(format!("{error:?}"), format!("{expected:?}"));
    let honest = header.final_pc().to_le_bytes();
    assert_eq!(proof[start..start + 8], honest);
    proof[start..start + 8].copy_from_slice(&final_pc.to_le_bytes());
    let error = verify_bytes(preprocessing, statement, proof).unwrap_err();
    assert_eq!(format!("{error:?}"), format!("{expected:?}"));
    proof[start..start + 8].copy_from_slice(&honest);
}

#[test]
fn final_pc_checks_alignment_range_and_hole_membership() {
    for configuration in CONFIGURATIONS {
        let (statement, preprocessing, witness) =
            fixture_with_extra(None, ProgramMode::Committed, configuration);
        let base = witness.bytecode().pc_base();
        let log_K = witness.layout.log_K_bytecode();
        let extent = witness.bytecode().extent();
        assert_eq!(extent, 259);
        // The trace ends at the text hole 256, below the extent.
        let index = witness
            .bytecode()
            .grid()
            .index_of(witness.final_pc)
            .unwrap() as usize;
        assert_eq!(index, 256);
        assert!(witness.bytecode().rows()[index].variant.is_none());
        assert!(witness.bytecode().final_pc_index(witness.final_pc).is_err());
        let past = base + (4 << log_K);
        let mut cases = vec![
            (
                base + 1,
                BinaryJoltVerifierError::FinalPcMisaligned { final_pc: base + 1 },
            ),
            (
                base - 4,
                BinaryJoltVerifierError::FinalPcBelowBase {
                    final_pc: base - 4,
                    pc_base: base,
                },
            ),
        ];
        if configuration.ap() {
            // Test both text-grid and odd-PC addresses in the invalid tail.
            let e = base + 4 * extent;
            let odd_tail = e + 5;
            assert_eq!(witness.bytecode().index_of_pc(odd_tail), None);
            for final_pc in [e, odd_tail - 1, past] {
                cases.push((
                    final_pc,
                    BinaryJoltVerifierError::FinalPcPastExtent {
                        final_pc,
                        pc_base: base,
                        extent,
                    },
                ));
            }
            cases.push((
                odd_tail,
                BinaryJoltVerifierError::FinalPcMisaligned { final_pc: odd_tail },
            ));
        } else {
            assert_eq!(log_K, 9);
            cases.push((
                past,
                BinaryJoltVerifierError::FinalPcPastRange {
                    final_pc: past,
                    pc_base: base,
                    log_K_bytecode: log_K,
                },
            ));
        }
        // A public verifier computes the bytecode columns, and so the hole's
        // Valid weight, from its own rows.
        for mode in [ProgramMode::Committed, ProgramMode::Public] {
            let (statement, preprocessing, witness) = fixture_with_extra(None, mode, configuration);
            let wire = prove_bypassed(
                &statement,
                &preprocessing,
                &witness,
                Forgery::Membership,
                None,
            );
            let committed = mode == ProgramMode::Committed;
            assert_eq!(
                wire.items().iter().any(|i| i.label == "memory.image"),
                committed
            );
            let outputs = wire
                .items()
                .iter()
                .filter(|i| i.label == "memory.bytecode" && i.kind == "output")
                .count();
            assert_eq!(outputs, 1 + usize::from(committed) * SHEET_COLUMNS);
            let pc_start = wire
                .items()
                .iter()
                .find(|i| i.label == "proof.header" && i.kind == "header")
                .unwrap()
                .range
                .end
                - 8;
            let mut proof = wire.into_bytes();
            let error = verify_bytes(&preprocessing, &statement, &proof).unwrap_err();
            if mode == ProgramMode::Public {
                assert!(matches!(error, BinaryJoltVerifierError::Batch {
                    batch: "memory.bytecode", source
                } if matches!(*source, BinaryJoltVerifierError::FinalPcNotHalt { final_pc }
                    if final_pc == witness.final_pc)));
            } else {
                assert_batch_rejection(error, "memory.bytecode");
            }
            // No preamble binds a trace ending at an expansion PC, so the
            // bypassed prover has no proof to offer; given its hole proof with
            // that final PC, verify rejects at check 7 before any batch.
            for (final_pc, expected) in &cases {
                assert_final_pc_error(
                    &preprocessing,
                    &statement,
                    &mut proof,
                    pc_start,
                    *final_pc,
                    expected,
                );
            }
        }
        let (_, mut altered, alternate_witness) =
            fixture_with_extra(Some(256), ProgramMode::Committed, configuration);
        assert!(alternate_witness.bytecode().rows()[index].variant.is_some());
        altered = altered.with_foreign_key(Arc::clone(preprocessing.key().unwrap()));
        let static_proof = prove(
            &altered,
            &statement,
            &alternate_witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        assert!(matches!(
            verify_bytes(&preprocessing, &statement, &static_proof),
            Err(BinaryJoltVerifierError::Opening(_))
        ));
    }
}

/// `verify`'s error is the batch driver's final-claim mismatch at `batch`.
fn assert_batch_rejection(error: BinaryJoltVerifierError, expected: &str) {
    match error {
        BinaryJoltVerifierError::Batch { batch, source } => {
            assert_eq!(batch, expected, "{source}");
            match *source {
                BinaryJoltVerifierError::TerminalMismatch { batch } if batch == expected => {}
                source => panic!("expected an output mismatch at {expected}, got {source:?}"),
            }
        }
        error => panic!("expected a rejection at batch {expected}, got {error}"),
    }
}

mod forgery;
use forgery::{forge_hole_fetch_prefix, prove_bypassed, Forgery};
mod rejection_tests;
