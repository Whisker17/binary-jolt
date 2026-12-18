//! Proofs and program keys bind their registration, program mode and program.
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_verifier::{
    admission::descriptor::{
        envelope::REGISTERED_PREFIX_BYTES, rows, DescriptorDigest, DomainError,
        RegistrationDescriptor,
    },
    bitz::{front::FrontError, piop::PiopError},
    error::{BinaryJoltVerifierError, KeyError, ProofDecodeError},
    format::{ProofKind, PREFIX_BYTES},
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};

use super::support::{
    fixture_admission, guest::single_mul, header, mode_tag, population::Population, roundtrip,
    Prepared, MODES, RV64IM,
};

/// Verifies `prepared`'s statement against other preprocessing.
fn check(
    verifier: &VerifierPreprocessing<WhirBits>,
    prepared: &Prepared,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(VerifyRequest::bytes(
        verifier,
        &prepared.statement,
        proof,
        ByteAdmission::Integer,
        Single::default(),
    ))
    .map(drop)
}

fn assert_unregistered(result: Result<(), BinaryJoltVerifierError>) {
    assert!(matches!(
        result,
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Context("header registration"))
        ))
    ));
}

#[test]
fn mixed_committed_proof_rejects_a_different_program_key_in_the_same_registration() {
    let mixed = Population::new(Configuration::ALL_ON, ProgramMode::Committed);
    let prepared = mixed.prepare();
    let other = Population {
        flavour: KeccakCall::KeccakFXor,
        ..mixed
    }
    .prepare();
    let [own, foreign] = [&prepared, &other].map(|prepared| prepared.preprocessing.verifier());
    assert_eq!(own.descriptor_digest(), foreign.descriptor_digest());
    assert_ne!(own.key().unwrap().digest(), foreign.key().unwrap().digest());
    let (native, _) = roundtrip(&prepared);
    let error = check(foreign, &prepared, &native).unwrap_err();
    // The foreign key changes the transcript. After the domain reset the nonce can
    // still pass the inner grind by chance, leaving the inner sumcheck to reject.
    assert!(
        matches!(
            &error,
            BinaryJoltVerifierError::Integer(FrontError::Piop(
                PiopError::InnerGrind | PiopError::InnerSumcheck
            ))
        ),
        "{error:?}"
    );
}

#[test]
fn foreign_modes_keys_and_registrations_reject_before_geometry() {
    let integer = (
        RV64IM,
        RV64IM.with(Addon::Zbc),
        single_mul as fn(ProgramMode) -> Prepared,
    );
    let mixed = (
        Configuration::ALL_ON,
        RV64IM.with(Addon::Xkeccak),
        (|mode| Population::new(Configuration::ALL_ON, mode).prepare())
            as fn(ProgramMode) -> Prepared,
    );
    for (configuration, foreign, prepare) in [integer, mixed] {
        let programs = MODES.map(prepare);
        for (index, mode) in MODES.into_iter().enumerate() {
            let (prepared, opposite) = (&programs[index], &programs[1 - index]);
            let verifier = prepared.preprocessing.verifier();
            let (native, _) = roundtrip(prepared);
            let row = rows::fixture(configuration, mode_tag(mode)).unwrap();
            let expected = row.digest();
            assert_eq!(RegistrationDescriptor::decode(&row.encode()), Ok(row));
            assert_eq!(verifier.descriptor_digest(), Some(expected));
            assert_eq!(header(prepared, &native).parameter_set(), 5);
            assert_eq!(
                ProofKind::Integer.read(&native).unwrap().get(..32),
                Some(expected.0.as_slice())
            );
            assert_unregistered(check(opposite.preprocessing.verifier(), prepared, &native));

            let admission = fixture_admission(configuration, mode);
            let decode = |bytes: &[u8]| {
                ProgramKey::<WhirBits>::from_bytes_descriptor(&(), expected, bytes, &admission)
            };
            let foreign = rows::fixture(foreign, mode_tag(mode)).unwrap().digest();
            for digest in [DescriptorDigest([0xff; 32]), foreign] {
                let register = |bytes: &mut [u8]| {
                    bytes[PREFIX_BYTES..REGISTERED_PREFIX_BYTES].copy_from_slice(&digest.0);
                };
                let mut changed = native.clone();
                register(&mut changed);
                for proof in [&changed[..REGISTERED_PREFIX_BYTES], &changed[..]] {
                    assert_unregistered(check(verifier, prepared, proof));
                }
                if let Some(key) = verifier.key() {
                    let mut changed = key.to_bytes();
                    register(&mut changed);
                    assert!(matches!(
                        decode(&changed),
                        Err(KeyError::Descriptor(DomainError::Context(
                            "key registration"
                        )))
                    ));
                }
            }
            if let Some(key) = verifier.key() {
                let decoded = decode(&key.to_bytes()).unwrap();
                assert_eq!(decoded.digest(), key.digest());
                let reconstructed = VerifierPreprocessing::committed(decoded, (), &admission);
                assert_eq!(reconstructed.descriptor_digest(), Some(expected));
                check(&reconstructed, prepared, &native).unwrap();
            }
        }
    }
}
