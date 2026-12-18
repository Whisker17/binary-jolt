//! Changed fields of an `rv64i_zicclsm` program key, checked against an honest proof.
use super::{family, zicclsm};
use crate::support::{self, Program, RecordedTranscript};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::prover::prove_with_transcript;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError};
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::GrindingError;
use binary_jolt_verifier::key::{KeyError, ProgramKey};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::verifier::{replay_bytes, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::{preprocessing::VerifierPreprocessing, whir::WhirBits};
use std::sync::Arc;

#[derive(Debug)]
enum Decode {
    Profile,
    Families,
    Extent,
}

#[derive(Debug)]
enum Expected {
    Decode(Decode),
    LowestAddressMismatch,
    Transcript,
}

/// Decoding checks the framed key's profile and family list. Verifying the
/// honest proof binds the program digest, metadata and static root.
#[test]
fn configured_key_tamper() {
    let (statement, source, witness) =
        support::program_fixture_under(Program::CountingLoop, 8, ProgramMode::Committed, zicclsm());
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let (proof, _) = prove_with_transcript::<_, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let key = preprocessing.key().unwrap();
    let admission = preprocessing.verifier().admission();
    let bytes = key.to_bytes();
    assert_eq!(bytes.len(), REGISTERED_PREFIX_BYTES + 135);
    let payload = &bytes[REGISTERED_PREFIX_BYTES..];
    assert_eq!(&payload[32..40], &3_u64.to_le_bytes());
    assert_eq!(&payload[96..103], &[2, 9, 0, 32, 10, 0, 32]);
    assert_eq!(&payload[56..64], &7_u64.to_le_bytes());
    // The honest key decodes and verifies; an `rv64i` verifier refuses it.
    let decoded = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        key.descriptor_digest(),
        &bytes,
        admission,
    )
    .unwrap();
    assert_eq!(decoded.digest(), key.digest());
    let _ = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        &VerifierPreprocessing::committed(decoded, (), admission),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let rv64i = Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed);
    assert!(matches!(
        ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            rv64i.selected_row().digest(),
            &bytes,
            &rv64i
        ),
        Err(KeyError::Descriptor(DomainError::Context(
            "key registration"
        )))
    ));
    // The seven text rows fit in an eight-row bytecode domain.
    assert_eq!(&payload[48..56], &3_u64.to_le_bytes());
    for (field, offset, mask, expected) in [
        ("profile", 32, 1, Expected::Decode(Decode::Profile)),
        ("pc_base", 40, 4, Expected::Transcript),
        ("b down", 48, 1, Expected::Decode(Decode::Extent)),
        ("b up", 48, 4, Expected::Transcript),
        ("extent", 56, 1, Expected::Transcript),
        ("lowest_address", 64, 8, Expected::LowestAddressMismatch),
        ("image_start", 72, 1, Expected::Transcript),
        ("m", 80, 1, Expected::Transcript),
        ("entry_pc", 88, 4, Expected::Transcript),
        ("family count", 96, 1, Expected::Decode(Decode::Families)),
        ("program_digest", 0, 1, Expected::Transcript),
        ("root", 103, 1, Expected::Transcript),
    ] {
        let mut changed = bytes.clone();
        changed[REGISTERED_PREFIX_BYTES + offset] ^= mask;
        match ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            key.descriptor_digest(),
            &changed,
            admission,
        ) {
            Err(error) => assert!(
                matches!(
                    (&expected, &error),
                    (Expected::Decode(Decode::Profile), KeyError::Profile)
                        | (Expected::Decode(Decode::Families), KeyError::Families)
                        | (Expected::Decode(Decode::Extent), KeyError::Extent)
                ),
                "{field}: expected {expected:?}, decoded with {error:?}"
            ),
            Ok(changed_key) => {
                assert_ne!(changed_key.digest(), key.digest(), "{field}");
                let verifier = VerifierPreprocessing::committed(changed_key, (), admission);
                let error = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                    &verifier,
                    &statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .err()
                .unwrap_or_else(|| panic!("changed {field} accepted"));
                let matches_expected = matches!(
                    (&expected, &error),
                    (
                        Expected::LowestAddressMismatch,
                        BinaryJoltVerifierError::LowestAddressMismatch,
                    ) | (
                        Expected::Transcript,
                        BinaryJoltVerifierError::Batch { .. }
                            | BinaryJoltVerifierError::Grinding(
                                GrindingError::PredicateFailed { .. }
                            ),
                    )
                );
                assert!(
                    matches_expected,
                    "{field}: expected {expected:?}, verified with {error:?}"
                );
            }
        }
    }
}

/// Two derivations from the same source give byte-equal keys under `rv64i_zicclsm`,
/// and a proof made with one key's prover state verifies under the other key.
#[test]
fn configured_derivation_is_deterministic_for_proofs() {
    let (statement, source, witness) =
        support::program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, zicclsm());
    let derive = || {
        ProverPreprocessing::<WhirBits>::new(
            Arc::clone(source.shared_bytecode().bytecode()),
            source.image(),
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            source.program().metadata().entry_pc,
        )
        .unwrap()
    };
    let first = derive();
    let second = derive();
    assert_eq!(
        first.key().unwrap().to_bytes(),
        second.key().unwrap().to_bytes()
    );
    let (proof, prover) = prove_with_transcript::<_, RecordedTranscript>(
        &first,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    drop(first);
    let verified = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        second.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(verified.events(), prover.events());
    assert_eq!(verified.state(), prover.state());
}

#[test]
fn m_proofs_bind_opcode_populations_and_reject_foreign_admission() {
    let configuration = Configuration::RV64I.with(Addon::M);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let (statement, preprocessing, witness, _) = family::fixture_with_scheme::<WhirBits>(
            &[family::mul(5, 3, 1), family::div(6, 1, 3)],
            mode,
        );
        let (proof, prover) = prove_with_transcript::<_, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let verified = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        assert_eq!(verified.state(), prover.state());
        let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
        assert_eq!(header.records().iter().len(), 2);
        let original_counts = header.counts().unwrap().integer_counts;
        assert_eq!(original_counts[MOpcode::MUL as usize], 1);
        assert_eq!(original_counts[MOpcode::DIV as usize], 1);
        let mut altered = proof.clone();
        let start = REGISTERED_PREFIX_BYTES + 2;
        assert_eq!(altered[start], 2);
        for (entry, opcode) in altered[start + 1..start + 19]
            .as_chunks_mut::<9>()
            .0
            .iter_mut()
            .zip([MOpcode::MUL, MOpcode::DIV])
        {
            assert_eq!(entry[0], 6 + opcode as u8);
            for word in entry[1..].as_chunks_mut::<4>().0 {
                assert_eq!(*word, 1u32.to_le_bytes());
                *word = 2u32.to_le_bytes();
            }
        }
        // This is another admitted equal pair, so rejection must follow admission.
        let _ = inspect_checked(&altered, preprocessing.verifier(), &statement).unwrap();
        assert!(replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &altered,
            ByteAdmission::Execution,
            Single::default()
        ))
        .is_err());
        for other in Configuration::ALL
            .into_iter()
            .filter(|&other| other != configuration)
        {
            if let Some(key) = preprocessing.key() {
                let other_admission = Admission::fixture::<WhirBits>(other, mode);
                assert!(
                    matches!(
                        ProgramKey::<WhirBits>::from_bytes_descriptor(
                            &(),
                            other_admission.selected_row().digest(),
                            &key.to_bytes(),
                            &other_admission
                        ),
                        Err(KeyError::Descriptor(DomainError::Context(
                            "key registration"
                        )))
                    ),
                    "{other}"
                );
            }
            // Admission sweep: these foreign programs need not reach the transcript.
            let (_, foreign, _) = support::program_scheme::program_fixture_under_with_scheme::<
                WhirBits,
            >(Program::CountingLoop, 6, mode, other);
            assert!(
                replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                    foreign.verifier(),
                    &statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default()
                ))
                .is_err(),
                "{other} {mode:?}"
            );
        }
    }
}

mod sha3_fixtures {
    use super::*;
    use binary_jolt_arith::{Bytecode, Layout};
    use binary_jolt_isa::decode_instruction;
    use binary_jolt_transcript::StockKeccakInspection;
    use binary_jolt_verifier::admission::descriptor::{rows, DomainError};
    use binary_jolt_verifier::format::FORMAT_EPOCH;
    use binary_jolt_verifier::program::Program as VerifierProgram;
    use binary_jolt_verifier::transcript::{preamble, with_recorded_init_observer};
    use common::constants::RAM_START_ADDRESS;
    use jolt_transcript::IdentityHasher;
    use sha3::digest::{ExtendableOutput, Update, XofReader};
    use std::cell::Cell;

    fn session_seed(epoch: u32, profile: u64, mode: ProgramMode) -> [u8; 32] {
        let mut shake = IdentityHasher::default();
        shake.update(b"binary-jolt/transcript/v1");
        shake.update(&epoch.to_le_bytes());
        for word in [0, profile, mode as u64, 1] {
            shake.update(&word.to_le_bytes());
        }
        let mut seed = [0; 32];
        shake.finalize_xof().read(&mut seed);
        seed
    }

    #[test]
    fn m_configuration_is_bound_at_the_admitted_preamble() {
        thread_local! { static INITIALIZATIONS: Cell<usize> = const { Cell::new(0) }; }
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (statement, source, witness) =
                support::program_scheme::program_fixture_under_with_scheme::<WhirBits>(
                    Program::CountingLoop,
                    6,
                    mode,
                    configuration,
                );
            let (proof, _) = prove_with_transcript::<_, RecordedTranscript>(
                &source,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            let header = inspect(&proof, source.verifier(), &statement).unwrap();
            let code = source.shared_bytecode().bytecode();
            let layout = Layout::new_with_configuration(
                code.log_K(),
                usize::from(header.log_K_ram()),
                statement.device.memory_layout.get_lowest_address(),
                Configuration::RV64I.with(Addon::M),
            )
            .unwrap();
            let instructions: Vec<_> = source
                .image()
                .iter()
                .flat_map(|(_, word)| [*word as u32, (*word >> 32) as u32])
                .take(code.decoded_rows().len())
                .enumerate()
                .map(|(i, word)| {
                    decode_instruction(
                        word,
                        RAM_START_ADDRESS + 4 * i as u64,
                        false,
                        &code.configuration().source_profile(),
                    )
                    .unwrap()
                })
                .collect();
            let foreign_configuration = Configuration::RV64I.with(Addon::M);
            let mode_tag = if mode == ProgramMode::Public { 1 } else { 2 };
            let foreign_row = rows::fixture(foreign_configuration, mode_tag).unwrap();
            let foreign = ProverPreprocessing::<WhirBits>::new_descriptor(
                Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap()),
                source.image(),
                MachineConfig {
                    program: mode,
                    ..MachineConfig::default()
                },
                (),
                foreign_row.digest(),
                &Admission::admit(DescriptorPolicy::experimental(), &foreign_row.encode()).unwrap(),
                source.program().metadata().entry_pc,
            )
            .unwrap();
            assert_eq!(foreign.shared_bytecode().bytecode().log_K(), code.log_K());
            assert_eq!(foreign.image(), source.image());
            assert_eq!(header.records().iter().len(), 0);
            for (preprocessing, profile, exponents) in [
                (&source, 4_u64, &[0, 0, 0][..]),
                (&foreign, 2_u64, &[0][..]),
            ] {
                // Both configurations admit the same statement and program.
                let checked = CheckedInputs::of_header(
                    preprocessing.verifier(),
                    &statement,
                    header.log_T(),
                    header.log_K_ram(),
                    exponents,
                    header.final_pc(),
                )
                .unwrap()
                .with_integer_counts(&header.counts().unwrap().integer_counts)
                .unwrap();
                let actual = preamble::<WhirBits, RecordedTranscript>(&checked, 1).unwrap();
                // Literal canonical profiles 4=rv64im_zicclsm, 2=rv64im.
                // Epoch 1 SHAKE128 KATs of the literal identity bytes and LE words
                // (epoch=1, suite=0, profile, mode, parameter=1), generated independently.
                let seeds = [
                    "61ffbcc56bf578ef6d574a20891431f78bfe698867279c111e7465a017656f4a",
                    "e4ce9c4063b01f885a0b9769a1ea7456ea8413b108b27511ec656c22806fd39d",
                    "9ac7e2b436cede22d05130d03aa7645b12b13fb8150d21f5dc5b32d901363142",
                    "53d72cfca2b0e600733227509dec58973648dde7681b989db1ef973f9a1b4e15",
                ];
                let seed_hex = seeds[2 * mode as usize + usize::from(profile == 2)];
                let seed: [u8; 32] = std::array::from_fn(|i| {
                    u8::from_str_radix(&seed_hex[2 * i..2 * i + 2], 16).unwrap()
                });
                assert_eq!(session_seed(FORMAT_EPOCH, profile, mode), seed);
                let mut instance = Vec::new();
                let m = &statement.device.memory_layout;
                // Independent preamble inventory, using the fixture's public inputs.
                for word in [
                    6,
                    code.log_K() as u64,
                    u64::from(header.log_K_ram()),
                    m.get_lowest_address(),
                    source.program().metadata().entry_pc,
                    m.program_size,
                    m.max_trusted_advice_size,
                    m.trusted_advice_start,
                    m.trusted_advice_end,
                    m.max_untrusted_advice_size,
                    m.untrusted_advice_start,
                    m.untrusted_advice_end,
                    m.max_input_size,
                    m.max_output_size,
                    m.input_start,
                    m.input_end,
                    m.output_start,
                    m.output_end,
                    m.stack_size,
                    m.stack_end,
                    m.heap_size,
                    m.heap_end,
                    m.io_end,
                ] {
                    instance.extend_from_slice(&word.to_le_bytes());
                }
                instance.extend_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0, 0x12, 0x34, 0, 0, 0, 0, 0, 0]);
                instance.extend_from_slice(&[0; 16]); // Empty output length, then panic=false.
                let digest = match preprocessing.verifier().program() {
                    VerifierProgram::Public(program) => program.digest(),
                    VerifierProgram::Committed(key) => key.digest(),
                };
                instance.extend_from_slice(digest);
                instance.extend_from_slice(&header.final_pc().to_le_bytes());
                instance.extend_from_slice(&0u64.to_le_bytes());
                let mut expected = StockKeccakInspection::new(&seed);
                expected.absorb(&instance);
                assert_eq!(
                    actual.state(),
                    expected.inspect(),
                    "{configuration} -> profile {profile}, {mode:?}"
                );
            }
            let reject_before_preamble = |expected| {
                INITIALIZATIONS.set(0);
                let rejected = with_recorded_init_observer(
                    || INITIALIZATIONS.set(INITIALIZATIONS.get() + 1),
                    || {
                        replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                            foreign.verifier(),
                            &statement,
                            &proof,
                            ByteAdmission::Execution,
                            Single::default(),
                        ))
                    },
                );
                assert_eq!(INITIALIZATIONS.get(), 0);
                assert!(matches!(
                    rejected,
                    Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(error))) if error == expected
                ));
            };
            reject_before_preamble(DomainError::Context("header registration"));
        }
    }
}
