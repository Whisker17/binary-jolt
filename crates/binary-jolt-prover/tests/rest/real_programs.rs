#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail the test"
)]

#[expect(
    dead_code,
    reason = "observed preparation exposes diagnostic rows only to benchmarks"
)]
#[expect(
    clippy::module_inception,
    reason = "the suite was a crate of its own, and its shared support module has the suite's name"
)]
#[path = "../support/real_programs.rs"]
mod real_programs;

#[path = "../support/act4.rs"]
mod act4;
use act4::PROGRAMS;
use binary_jolt_arith::Configuration;
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    prover::prove,
};
use binary_jolt_verifier::{
    admission::{descriptor::envelope::REGISTERED_PREFIX_BYTES, Admission},
    error::BinaryJoltVerifierError,
    grinding::GrindingError,
    program::ProgramMode,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use jolt_prover::ProverError;
use jolt_riscv::SourceInstructionKind as Kind;
use jolt_sumcheck::SumcheckError;
use real_programs::GUESTS;

const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];
use std::collections::HashSet;

#[expect(clippy::print_stdout, reason = "records executed corpus geometry")]
fn real_program_corpus<S: BitsCommitmentProver>(
    setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup),
) where
    S::VerifierSetup: Clone,
{
    for (guest, mode) in GUESTS
        .iter()
        .flat_map(|guest| MODES.map(|mode| (guest, mode)))
    {
        let (scheme, verifier) = setup();
        let prepared = guest
            .prepare::<S>(
                mode,
                scheme,
                verifier,
                &Admission::fixture::<S>(Configuration::RV64I, mode),
            )
            .unwrap();
        println!(
            "{}: {} executed cycles, {} padded, {} RAM words, {} bytecode rows",
            guest.name,
            prepared.cycles,
            prepared.witness.bits().len(),
            prepared.witness.final_ram().len(),
            prepared.preprocessing.bytecode().rows().len(),
        );
        let proof = prove::<S>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
    }
}

#[test]
fn real_elves_prove_and_verify() {
    real_program_corpus::<TransparentBits>(|| ((), ()));
}

#[test]
fn real_elves_prove_and_verify_with_whir() {
    real_program_corpus::<WhirBits>(|| ((), ()));
}

#[expect(clippy::print_stdout, reason = "records executed ACT4 corpus geometry")]
fn act4_corpus<S: BitsCommitmentProver>(setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup))
where
    S::VerifierSetup: Clone,
{
    let mut kinds = HashSet::new();
    for ((name, elf), mode) in PROGRAMS
        .into_iter()
        .flat_map(|program| MODES.map(|mode| (program, mode)))
    {
        let (scheme, verifier) = setup();
        let prepared = real_programs::prepare::<S>(
            elf,
            MemoryConfig {
                max_input_size: 0,
                max_output_size: 16,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::DataHoles,
            &[],
            mode,
            scheme,
            verifier,
            &Admission::fixture::<S>(Configuration::RV64I, mode),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(!prepared.statement.device.panic, "{name}");
        assert!(prepared.statement.device.outputs.is_empty(), "{name}");
        println!(
            "{name}: {} executed cycles, {} padded, {} RAM words, {} bytecode rows",
            prepared.cycles,
            prepared.witness.bits().len(),
            prepared.witness.final_ram().len(),
            prepared.preprocessing.bytecode().rows().len(),
        );
        let profile = prepared
            .preprocessing
            .bytecode()
            .configuration()
            .source_profile();
        let decoded = decode_elf_with_mode(elf, &profile, DecodeMode::DataHoles).unwrap();
        for bits in prepared.witness.bits().iter() {
            let index = prepared.witness.layout().bytecode_index(bits) as usize;
            let pc = prepared.preprocessing.bytecode().rows()[index].pc;
            let source_index = decoded
                .instructions
                .binary_search_by_key(&pc, |instruction| instruction.row().address as u64)
                .unwrap();
            let _ = kinds.insert(decoded.instructions.get(source_index).unwrap().kind());
        }
        let proof = prove::<S>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    let required = [
        Kind::LUI,
        Kind::AUIPC,
        Kind::JAL,
        Kind::JALR,
        Kind::BEQ,
        Kind::BNE,
        Kind::BLT,
        Kind::BGE,
        Kind::BLTU,
        Kind::BGEU,
        Kind::LB,
        Kind::LH,
        Kind::LW,
        Kind::LD,
        Kind::LBU,
        Kind::LHU,
        Kind::LWU,
        Kind::SB,
        Kind::SH,
        Kind::SW,
        Kind::SD,
        Kind::ADDI,
        Kind::SLTI,
        Kind::SLTIU,
        Kind::XORI,
        Kind::ORI,
        Kind::ANDI,
        Kind::SLLI,
        Kind::SRLI,
        Kind::SRAI,
        Kind::ADD,
        Kind::SUB,
        Kind::SLL,
        Kind::SLT,
        Kind::SLTU,
        Kind::XOR,
        Kind::SRL,
        Kind::SRA,
        Kind::OR,
        Kind::AND,
        Kind::ADDIW,
        Kind::SLLIW,
        Kind::SRLIW,
        Kind::SRAIW,
        Kind::ADDW,
        Kind::SUBW,
        Kind::SLLW,
        Kind::SRLW,
        Kind::SRAW,
        Kind::FENCE,
    ];
    for kind in required {
        assert!(
            kinds.contains(&kind),
            "unexecuted instruction kind {kind:?}"
        );
    }
}

#[test]
fn act4_real_elves_prove_every_rv64i_instruction_class() {
    act4_corpus::<TransparentBits>(|| ((), ()));
}

#[test]
fn act4_real_elves_prove_every_rv64i_instruction_class_with_whir() {
    act4_corpus::<WhirBits>(|| ((), ()));
}

#[test]
fn real_guest_rejects_altered_output() {
    let mut prepared = GUESTS[0]
        .prepare::<WhirBits>(
            ProgramMode::Public,
            (),
            (),
            &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        )
        .unwrap();
    let proof = prove::<WhirBits>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    prepared.statement.device.outputs[0] ^= 1;
    let error = prove::<WhirBits>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .err()
    .unwrap();
    let BinaryJoltProverError::Batch { source, .. } = error else {
        panic!("expected algebraic rejection: {error}");
    };
    assert!(matches!(
        *source,
        BinaryJoltProverError::Prover(ProverError::Sumcheck(
            SumcheckError::RoundCheckFailed { .. }
        ))
    ));
    let error = verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap_err();
    assert!(
        matches!(
            &error,
            BinaryJoltVerifierError::Batch {
                batch: "spartan.outer",
                source,
            } if matches!(source.as_ref(), BinaryJoltVerifierError::Grinding(
                GrindingError::PredicateFailed { site: 0 }
            ))
        ),
        "expected statement binding rejection: {error}"
    );
}

#[test]
fn real_guest_rejects_altered_final_pc() {
    let prepared = GUESTS[0]
        .prepare::<WhirBits>(
            ProgramMode::Public,
            (),
            (),
            &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        )
        .unwrap();
    let mut proof = prove::<WhirBits>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let at = REGISTERED_PREFIX_BYTES + 2;
    proof[at..at + 8].copy_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default()
        )),
        Err(BinaryJoltVerifierError::FinalPcBelowBase { final_pc: 0, .. })
    ));
}

#[test]
fn real_guest_rejects_input_changed_after_tracing() {
    let mut prepared = GUESTS[0]
        .prepare::<WhirBits>(
            ProgramMode::Public,
            (),
            (),
            &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        )
        .unwrap();
    prepared.statement.device.inputs[0] ^= 1;
    assert!(matches!(
        prove::<WhirBits>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        ),
        Err(BinaryJoltProverError::InitialRamMismatch)
    ));
}
