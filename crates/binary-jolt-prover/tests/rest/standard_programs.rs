#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    reason = "fixture failures fail the test; geometry is diagnostic"
)]

#[expect(
    dead_code,
    reason = "shares preparation with the separate bare-guest corpus"
)]
#[path = "../support/real_programs.rs"]
mod real_programs;
#[expect(
    clippy::module_inception,
    reason = "the suite was a crate of its own, and its shared support module has the suite's name"
)]
#[path = "../support/standard_programs.rs"]
mod standard_programs;
use binary_jolt_arith::Configuration;
use binary_jolt_isa::{
    decode_elf_with_mode, DecodeMode, Profile, SourceExecutionError, SourceTraceError,
};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    prover::{prove, prove_observed},
};
use binary_jolt_trace::{preprocess, trace, AdapterError};
use binary_jolt_verifier::{
    admission::Admission,
    program::ProgramMode,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use jolt_program::ProgramError;
use jolt_riscv::SourceInstructionKind as Kind;
use standard_programs::STANDARD_GUESTS;

const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];

#[test]
fn unchanged_sdk_guests_strictly_reject_runtime_csrs() {
    for guest in &STANDARD_GUESTS {
        assert!(
            matches!(
                decode_elf_with_mode(guest.elf, &Profile::RV64I, DecodeMode::Strict),
                Err(ProgramError::IllegalSourceInstruction(Kind::CSRRW))
            ),
            "{}",
            guest.name
        );
        assert!(
            matches!(
                preprocess(guest.elf, guest.config(), DecodeMode::Strict),
                Err(AdapterError::Program(
                    ProgramError::IllegalSourceInstruction(Kind::CSRRW)
                ))
            ),
            "{}",
            guest.name
        );
    }
}

fn btreemap_native_output<S: BitsCommitmentProver>(
    setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup),
) where
    S::VerifierSetup: Clone,
{
    for mode in MODES {
        btreemap_native_output_in::<S>(setup(), mode);
    }
}

fn btreemap_native_output_in<S: BitsCommitmentProver>(
    (scheme, verifier): (S::ProverSetup, S::VerifierSetup),
    mode: ProgramMode,
) where
    S::VerifierSetup: Clone,
{
    let guest = &STANDARD_GUESTS[3];
    let n = 16_u32;
    let prepared = real_programs::prepare::<S>(
        guest.elf,
        guest.config(),
        DecodeMode::DataHoles,
        &postcard::to_stdvec(&n).unwrap(),
        mode,
        scheme,
        verifier,
        &Admission::fixture::<S>(Configuration::RV64I, mode),
    )
    .unwrap();
    let actual: u128 = postcard::from_bytes(&prepared.statement.device.outputs).unwrap();
    assert_eq!(actual, btreemap_guest::btreemap(n));
    println!(
        "{} cycles={} padded={} bytecode={} ram={}",
        guest.name,
        prepared.cycles,
        prepared.witness.bits().len(),
        prepared.preprocessing.bytecode().rows().len(),
        prepared.witness.final_ram().len()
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

#[test]
fn standard_fixtures_are_small_and_have_no_local_paths() {
    for guest in &STANDARD_GUESTS {
        assert!(guest.elf.len() < 200 * 1024, "{}", guest.name);
        for prefix in [b"/Users/".as_slice(), b"/home/".as_slice()] {
            assert!(
                !guest.elf.windows(prefix.len()).any(|bytes| bytes == prefix),
                "{}",
                guest.name
            );
        }
    }
}

#[test]
fn sdk_guests_reject_executed_custom_instructions() {
    for (guest, pc) in [
        (&STANDARD_GUESTS[0], 0x8000_1a14),
        (&STANDARD_GUESTS[1], 0x8000_2c84),
        (&STANDARD_GUESTS[2], 0x8000_2c94),
    ] {
        let program = preprocess(guest.elf, guest.config(), DecodeMode::DataHoles).unwrap();
        let error = trace(
            guest.elf,
            &guest.input(1).unwrap(),
            &program.memory_config,
            DecodeMode::DataHoles,
        )
        .unwrap_err();
        assert!(
            matches!(error, AdapterError::Trace(SourceExecutionError::Source(SourceTraceError::PcOutsideProgram { pc: found })) if found == pc),
            "{}: {error}",
            guest.name
        );
    }
}

#[test]
fn pure_sdk_guests_prove_literal_outputs() {
    pure_sdk_corpus::<TransparentBits>(|| ((), ()));
}

fn pure_sdk_corpus<S: BitsCommitmentProver>(setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup))
where
    S::VerifierSetup: Clone,
{
    for ((index, count, output), mode) in [
        (4, 4, postcard::to_stdvec(&7_u128).unwrap()),
        (5, 5, postcard::to_stdvec(&5_u32).unwrap()),
        (
            6,
            0,
            postcard::to_stdvec(&(
                0x94a2_fdd2_d3f7_e573_u64,
                [
                    0xdb7b_da33_648d_38df_u64,
                    0xe571_1528_d851_877a,
                    0xbc92_62b3_4fa5_20bb,
                ],
            ))
            .unwrap(),
        ),
    ]
    .into_iter()
    .flat_map(|case| MODES.map(|mode| (case.clone(), mode)))
    {
        let (scheme, verifier) = setup();
        let guest = &STANDARD_GUESTS[index];
        let prepared = real_programs::prepare::<S>(
            guest.elf,
            guest.config(),
            DecodeMode::DataHoles,
            &guest.input(count).unwrap(),
            mode,
            scheme,
            verifier,
            &Admission::fixture::<S>(Configuration::RV64I, mode),
        )
        .unwrap();
        assert!(!prepared.statement.device.panic, "{}", guest.name);
        assert_eq!(prepared.statement.device.outputs, output, "{}", guest.name);
        println!(
            "{} cycles={} padded={}",
            guest.name,
            prepared.cycles,
            prepared.witness.bits().len()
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
fn btreemap_unchanged_guest_proves_native_output() {
    btreemap_native_output::<TransparentBits>(|| ((), ()));
}

#[test]
fn software_hash_chains_prove_native_outputs() {
    software_hash_chains::<TransparentBits>(|| ((), ()));
}

fn software_hash_chains<S: BitsCommitmentProver>(
    setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup),
) where
    S::VerifierSetup: Clone,
{
    for guest in &STANDARD_GUESTS[7..] {
        for (count, mode) in [0, 1, 3]
            .into_iter()
            .flat_map(|count| MODES.map(|mode| (count, mode)))
        {
            let (scheme, verifier) = setup();
            let prepared = real_programs::prepare::<S>(
                guest.elf,
                guest.config(),
                DecodeMode::DataHoles,
                &guest.input(count).unwrap(),
                mode,
                scheme,
                verifier,
                &Admission::fixture::<S>(Configuration::RV64I, mode),
            )
            .unwrap();
            assert!(!prepared.statement.device.panic);
            assert_eq!(
                prepared.statement.device.outputs,
                guest.expected_output(count).unwrap().unwrap()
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
            println!(
                "{} count={count} cycles={} padded={}",
                guest.name,
                prepared.cycles,
                prepared.witness.bits().len()
            );
        }
    }
}

#[test]
fn observed_hash_chain_matches_reference_proof_public() {
    observed_hash_chain::<TransparentBits>(((), ()), ProgramMode::Public);
}

#[test]
fn observed_hash_chain_matches_reference_proof_committed() {
    observed_hash_chain::<TransparentBits>(((), ()), ProgramMode::Committed);
}

fn observed_hash_chain<S: BitsCommitmentProver>(
    (scheme, verifier): (S::ProverSetup, S::VerifierSetup),
    mode: ProgramMode,
) where
    S::VerifierSetup: Clone,
{
    let guest = &STANDARD_GUESTS[7];
    let prepared = real_programs::prepare::<S>(
        guest.elf,
        guest.config(),
        DecodeMode::DataHoles,
        &guest.input(1).unwrap(),
        mode,
        scheme,
        verifier,
        &Admission::fixture::<S>(Configuration::RV64I, mode),
    )
    .unwrap();
    let mut phases = Vec::new();
    let proof = prove_observed::<S>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
        |phase| phases.push(phase),
    )
    .unwrap();
    let committed = mode == ProgramMode::Committed;
    let expected: Vec<_> = [
        ("admit", true),
        ("commit", true),
        ("spartan.outer", true),
        ("router.slots", true),
        ("router.cycles", true),
        ("memory.read", true),
        ("memory.image", committed),
        ("memory.value", true),
        ("memory.bytecode", true),
        ("reduce.cycles", true),
        ("open", true),
        ("static_open", committed),
        ("complete", true),
    ]
    .into_iter()
    .filter_map(|(phase, present)| present.then_some(phase))
    .collect();
    assert_eq!(phases, expected);
    verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let reference = prove::<S>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_eq!(proof, reference);
}

#[test]
fn pure_sdk_guests_prove_literal_outputs_with_whir() {
    pure_sdk_corpus::<WhirBits>(|| ((), ()));
}

#[test]
fn btreemap_unchanged_guest_proves_native_output_with_whir() {
    btreemap_native_output::<WhirBits>(|| ((), ()));
}

#[test]
fn software_hash_chains_prove_native_outputs_with_whir() {
    software_hash_chains::<WhirBits>(|| ((), ()));
}

#[test]
fn observed_hash_chain_matches_reference_proof_with_whir_public() {
    observed_hash_chain::<WhirBits>(((), ()), ProgramMode::Public);
}

#[test]
fn observed_hash_chain_matches_reference_proof_with_whir_committed() {
    observed_hash_chain::<WhirBits>(((), ()), ProgramMode::Committed);
}
