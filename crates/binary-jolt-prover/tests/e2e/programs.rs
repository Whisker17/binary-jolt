//! Registration, program keys and public programs on interpreted executions.

use crate::{prepare::preprocessing_in, support};
use binary_jolt_arith::Layout;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove, prove_with_parameters, prove_with_transcript};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::GrindingError;
use binary_jolt_verifier::key::{KeyError, ProgramKey};
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::{ProgramMode, PublicProgram};
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use support::RecordedTranscript;

#[path = "programs/workloads.rs"]
mod workloads;

type VerifierError = BinaryJoltVerifierError;

fn check<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> Result<(), VerifierError> {
    verify(VerifyRequest::bytes(
        preprocessing,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
}

fn replay(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Result<RecordedTranscript, VerifierError> {
    replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
}

// keep: (e) registered proofs bind the descriptor's parameter set
#[test]
fn registered_proofs_reject_nondefault_parameter_sets() {
    let (statement, source, witness) = support::counting_loop();
    let backend = BinaryJoltBackend::optimized();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let preprocessing = preprocessing_in::<WhirBits, _>(&source, mode);
        let registered = preprocessing.registered_parameters().unwrap();
        let prove = |parameters: &ParameterSet| {
            prove_with_parameters(&preprocessing, &statement, &witness, &backend, parameters)
        };
        let proof = prove(&registered).unwrap();
        let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
        assert_eq!(header.parameter_set(), registered.id());
        let row = preprocessing.admission().selected_row();
        assert_eq!(
            u16::from(header.parameter_set()),
            row.fields().parameter_set
        );
        check(preprocessing.verifier(), &statement, &proof).unwrap();
        for id in (1..=u8::MAX).filter(|&id| id != registered.id()) {
            let Ok(parameters) = ParameterSet::new(id) else {
                continue;
            };
            assert!(prove(&parameters).is_err(), "set {id}");
            // The parameter set comes from registration. A prover cannot override it at the commitment.
            let mut changed = proof.clone();
            changed.insert(header.body_offset(), parameters.id());
            assert!(
                check(preprocessing.verifier(), &statement, &changed).is_err(),
                "set {id}"
            );
        }
    }
}

// keep: (a) one decoded key, without the prover's preprocessing, verifies
// proofs over alternating RAM domains
#[test]
fn key_only_preprocessing_verifies_alternating_ram_layouts() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<VerifierPreprocessing<WhirBits>>();

    let (mut statement, source, small) = support::counting_loop();
    // Admit both RAM domains under one statement without changing the bytecode base.
    statement.device.memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 512,
        heap_size: 0,
        program_size: Some(40),
    })
    .unwrap();
    let large = BinaryJoltWitness::from_facts(
        Layout::new(
            small.layout().log_K_bytecode(),
            small.layout().log_K_ram() + 1,
            small.layout().lowest_address(),
        )
        .unwrap(),
        source.shared_bytecode().clone(),
        &support::counting_loop_facts(),
        small.initial_ram().to_vec(),
    )
    .unwrap();
    let derive = || preprocessing_in::<WhirBits, _>(&source, ProgramMode::Committed);
    let preprocessing = derive();
    let backend = BinaryJoltBackend::optimized();
    let proofs = [&small, &large].map(|witness| {
        prove_with_transcript::<WhirBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            witness,
            &backend,
        )
        .unwrap()
    });
    let rederived = replay(derive().verifier(), &statement, &proofs[0].0).unwrap();
    assert_eq!(rederived.state(), proofs[0].1.state());
    let [small_ram, large_ram] = proofs.each_ref().map(|(proof, _)| {
        inspect(proof, preprocessing.verifier(), &statement)
            .unwrap()
            .log_K_ram()
    });
    assert_ne!(small_ram, large_ram);
    let key = preprocessing.key().unwrap();
    let admission = preprocessing.verifier().admission();
    let digest = key.descriptor_digest();
    let decoded =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, &key.to_bytes(), admission);
    let verifier = VerifierPreprocessing::committed(decoded.unwrap(), (), admission);
    drop((preprocessing, source, small, large));
    for (proof, prover) in [&proofs[0], &proofs[0], &proofs[1], &proofs[0]] {
        let transcript = replay(&verifier, &statement, proof).unwrap();
        assert_eq!(transcript.events(), prover.events());
        assert_eq!(transcript.state(), prover.state());
    }
}

// keep: (e) an RV64I key, which has no family list, decodes every changed field
// but its profile, and the honest proof rejects each changed key
#[test]
fn changed_native_key_fields_are_rejected() {
    let (statement, source, witness) = support::counting_loop_at(8);
    let preprocessing = preprocessing_in::<WhirBits, _>(&source, ProgramMode::Committed);
    let backend = BinaryJoltBackend::optimized();
    let proof = prove(&preprocessing, &statement, &witness, &backend).unwrap();
    let key = preprocessing.key().unwrap();
    let bytes = key.to_bytes();
    let admission = preprocessing.verifier().admission();
    let digest = key.descriptor_digest();
    let decode =
        |bytes: &[u8]| ProgramKey::<WhirBits>::from_bytes_descriptor(&(), digest, bytes, admission);
    let extended = [&bytes[..], &[0; 24]].concat();
    assert!(matches!(decode(&extended), Err(KeyError::StaticKeyLength)));
    for (field, offset, mask) in [
        ("program_digest", 0, 1),
        ("profile", 32, 1),
        ("pc_base", 40, 4),
        ("b", 48, 4),
        ("extent", 56, 1),
        ("lowest_address", 64, 8),
        ("image_start", 72, 1),
        ("m", 80, 1),
        ("entry_pc", 88, 4),
        ("root", 96, 1),
    ] {
        let mut changed = bytes.clone();
        changed[REGISTERED_PREFIX_BYTES + offset] ^= mask;
        let decoded = decode(&changed);
        if field == "profile" {
            assert!(matches!(decoded, Err(KeyError::Profile)));
            continue;
        }
        let changed_key = decoded.unwrap();
        assert_ne!(changed_key.digest(), key.digest(), "{field}");
        let verifier = VerifierPreprocessing::committed(changed_key, (), admission);
        let error = replay(&verifier, &statement, &proof).err().unwrap();
        let expected = match field {
            "lowest_address" => matches!(error, VerifierError::LowestAddressMismatch),
            "b" | "m" => matches!(
                error,
                VerifierError::Batch {
                    batch: "spartan.outer",
                    ..
                }
            ),
            _ => matches!(
                error,
                VerifierError::Batch { .. }
                    | VerifierError::Grinding(GrindingError::PredicateFailed { .. })
            ),
        };
        assert!(expected, "{field}: {error:?}");
    }
}

// keep: (e) a public proof binds every bytecode row and image word, and neither
// mode's verifier accepts the other mode's proof, even under its own digest
#[test]
fn public_programs_reject_changed_rows_images_and_the_other_mode() {
    let (statement, source, witness) = support::counting_loop();
    let bytecode = source.shared_bytecode().bytecode();
    let entry = source.program().metadata().entry_pc;
    let image = source.image();
    let [public, committed] = [ProgramMode::Public, ProgramMode::Committed]
        .map(|mode| preprocessing_in::<TransparentBits, _>(&source, mode));
    let backend = BinaryJoltBackend::optimized();
    let [public_proof, committed_proof] = [&public, &committed].map(|preprocessing| {
        let proof = prove(preprocessing, &statement, &witness, &backend).unwrap();
        check(preprocessing.verifier(), &statement, &proof).unwrap();
        proof
    });

    let layout = witness.layout();
    let mut program: Vec<_> = bytecode
        .rows()
        .iter()
        .filter(|row| row.variant.is_some())
        .map(|row| {
            let offset = row.pc - layout.lowest_address();
            let word = image.iter().find(|(index, _)| *index == offset / 8);
            (row.pc, (word.unwrap().1 >> (8 * (offset % 8))) as u32)
        })
        .collect();
    let rebuilt = support::harness::bytecode(&program, layout);
    assert_eq!(*rebuilt.rows(), *bytecode.rows());
    program[0].1 = support::asm::addi(1, 0, 7);
    let changed_rows = support::harness::bytecode(&program, layout);
    let mut changed_image = image.clone();
    changed_image[0].1 ^= 1;
    for (name, changed) in [
        (
            "bytecode row",
            PublicProgram::new(&changed_rows, image.clone(), entry),
        ),
        (
            "image word",
            PublicProgram::new(bytecode, changed_image, entry),
        ),
    ] {
        let admission = public.verifier().admission();
        let verifier =
            VerifierPreprocessing::<TransparentBits>::public(changed.unwrap(), (), admission)
                .with_descriptor(public.verifier().descriptor_digest().unwrap())
                .unwrap();
        assert!(
            check(&verifier, &statement, &public_proof).is_err(),
            "changed {name} accepted"
        );
    }

    for (mut proof, verifier) in [
        (public_proof, committed.verifier()),
        (committed_proof, public.verifier()),
    ] {
        assert!(matches!(
            check(verifier, &statement, &proof),
            Err(VerifierError::ProofDecode(ProofDecodeError::Descriptor(
                DomainError::Context("header registration")
            )))
        ));
        proof[REGISTERED_PREFIX_BYTES - 32..REGISTERED_PREFIX_BYTES]
            .copy_from_slice(&verifier.descriptor_digest().unwrap().0);
        let error = check(verifier, &statement, &proof).unwrap_err();
        assert!(
            matches!(
                error,
                VerifierError::Wire {
                    at: 0,
                    error: ProofDecodeError::Length
                } | VerifierError::Batch {
                    batch: "spartan.outer",
                    ..
                } | VerifierError::Grinding(GrindingError::PredicateFailed { .. })
            ),
            "{error:?}"
        );
    }
}
