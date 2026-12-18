#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "generated proofs must prove and verify")]

#[expect(dead_code, reason = "shared assembler covers the full instruction set")]
#[path = "../../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(
    dead_code,
    reason = "shared binary fixture exposes other test entry points"
)]
#[path = "../../support/binary_multiply.rs"]
mod fixture;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows, DomainError},
        Admission,
    },
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, FORMAT_EPOCH},
    program::{MachineConfig, ProgramMode},
    proof::{inspect, inspect_checked},
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn roundtrip<S: BitsCommitmentProver>(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    empty: bool,
    scheme: S::ProverSetup,
    admission: &Admission,
) where
    S::VerifierSetup: Clone,
{
    let prepared =
        fixture::prepare_elf_with_scheme::<S>(elf, configuration, mode, &[], scheme, admission);
    let preprocessing = prepared.preprocessing.verifier();
    let (bytes, items) = super::programs::check_stream(preprocessing, &prepared.statement, || {
        prove::<S>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let header = inspect(&bytes, preprocessing, &prepared.statement).unwrap();
    let checked = inspect_checked(&bytes, preprocessing, &prepared.statement).unwrap();
    if configuration.m() {
        assert_eq!(
            header
                .counts()
                .unwrap()
                .integer_counts
                .iter()
                .any(|&count| count != 0),
            !empty
        );
        assert_eq!(checked.prepared_integer().unwrap().plan().is_some(), !empty);
        assert_eq!(
            items.iter().any(|item| item.label == "integer.piop.claims"),
            !empty
        );
        assert!(ProofKind::Integer.read(&bytes).is_ok());
    } else {
        assert!(header.counts().is_none());
        assert!(checked.prepared_integer().is_err());
        assert!(ProofKind::RegisteredNative.read(&bytes).is_ok());
    }
}

#[test]
fn family_planner_wire_matrix_roundtrips() {
    let i = Configuration::RV64I;
    let mixed = i.with(Addon::M).with(Addon::Zbc).with(Addon::Xgf128);
    let cases = [
        (i, false),
        (i.with(Addon::Zicclsm), false),
        (i.with(Addon::M), false),
        (i.with(Addon::M), true),
        (i.with(Addon::Zbc), false),
        (i.with(Addon::Xgf128), false),
        (mixed, false),
        (mixed.with(Addon::Zicclsm), false),
    ];
    let mut native_cases = 0;
    let mut integer_cases = 0;
    for (configuration, empty) in cases {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let source_configuration = if empty { i } else { configuration };
            let elf = build_elf64(
                &fixture::guest_words(source_configuration),
                &[],
                StrtabOrder::GnuLd,
            );
            let mode_tag = match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            };
            let row = rows::fixture(configuration, mode_tag).unwrap();
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
            if configuration.m() {
                integer_cases += 1;
                roundtrip::<WhirBits>(&elf, configuration, mode, empty, (), &admission);
            } else {
                native_cases += 1;
                roundtrip::<TransparentBits>(
                    &elf,
                    configuration,
                    mode,
                    empty,
                    (),
                    &Admission::fixture::<TransparentBits>(configuration, mode),
                );
            }
        }
    }
    assert_eq!((native_cases, integer_cases), (8, 8));
}

// keep: (e) registered native proofs require the current epoch and trusted descriptor
#[test]
fn registered_native_cross_epoch_precedes_body() {
    let configuration = Configuration::RV64I;
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        configuration,
        ProgramMode::Public,
        (),
        &admission,
    );
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        prepared.witness.bytecode().clone(),
        prepared.preprocessing.image(),
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &admission,
        prepared.preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    let (bytes, _) =
        super::programs::check_stream(preprocessing.verifier(), &prepared.statement, || {
            prove(
                &preprocessing,
                &prepared.statement,
                &prepared.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap()
        });
    assert!(ProofKind::RegisteredNative.read(&bytes).is_ok());
    let decode = |wire: &[u8]| {
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &prepared.statement,
            wire,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };

    let received = FORMAT_EPOCH ^ 0x0100_0000;
    let mut foreign = bytes[..REGISTERED_PREFIX_BYTES].to_vec();
    foreign[4..8].copy_from_slice(&received.to_le_bytes());
    assert!(matches!(
        decode(&foreign),
        Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::WrongEpoch { expected: FORMAT_EPOCH, received: actual }
        ))) if actual == received
    ));
    let mut wrong_row = bytes[..REGISTERED_PREFIX_BYTES].to_vec();
    wrong_row[REGISTERED_PREFIX_BYTES - 1] ^= 1;
    assert!(matches!(
        decode(&wrong_row),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Context("header registration"))
        ))
    ));
}
