//! Routes that refuse a registration the admission does not hold.
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_prover::{
    key::{derive_program_key, ProgramKeyError, ProgramSource},
    prover::ProverPreprocessing,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest, DomainError, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    error::{BinaryJoltVerifierError, KeyError, ProofDecodeError},
    format::{FormatError, KeyKind, ProofKind, PREFIX_BYTES},
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    program::{MachineConfig, Program, ProgramMode, PublicProgram},
    proof::{inspect, Header},
    statement::{CheckedInputs, Statement},
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::{params::ParameterSet, wire::WhirCommitment, WhirBits},
};
use common::constants::RAM_START_ADDRESS;
use std::{fmt::Debug, sync::Arc};

use super::support::{execution, mode_tag, population::Population, prove, Prepared, MODES, RV64IM};

fn prefix(kind: ProofKind, digest: DescriptorDigest) -> Vec<u8> {
    let mut bytes = Vec::new();
    kind.write(&mut bytes);
    bytes.extend(digest.0);
    bytes
}

fn fixture(configuration: Configuration, mode: ProgramMode) -> Prepared {
    Population::integers(configuration, mode, &[]).prepare()
}

fn ordinary_verifier(prepared: &Prepared) -> VerifierPreprocessing<WhirBits> {
    let admission = Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed);
    match prepared.preprocessing.program() {
        Program::Public(program) => {
            VerifierPreprocessing::public(Arc::clone(program), (), &admission)
        }
        Program::Committed(key) => {
            VerifierPreprocessing::committed(Arc::clone(key), (), &admission)
        }
    }
}

fn verifier_pending<V>(result: Result<V, BinaryJoltVerifierError>) {
    assert!(
        matches!(
            &result,
            Err(BinaryJoltVerifierError::Descriptor(
                DomainError::NotAdmitted
            ))
        ),
        "expected typed pending admission, got {:?}",
        result.err()
    );
}

fn key_pending<V, E: Debug>(result: Result<V, KeyError<E>>) {
    assert!(
        matches!(&result, Err(KeyError::Descriptor(DomainError::NotAdmitted))),
        "expected typed pending key admission, got {:?}",
        result.err()
    );
}

fn preprocessing_pending<V, E: Debug>(result: Result<V, ProgramKeyError<E>>) {
    assert!(
        matches!(
            &result,
            Err(ProgramKeyError::Key(KeyError::Descriptor(
                DomainError::NotAdmitted
            )))
        ),
        "expected typed pending preprocessing admission, got {:?}",
        result.err()
    );
}

#[test]
fn every_missing_production_configuration_is_pending_on_the_statement_route() {
    let missing: Vec<_> = Configuration::ALL
        .into_iter()
        .filter(|configuration| configuration.m())
        .collect();
    assert_eq!(missing.len(), 16);
    for configuration in missing {
        for mode in MODES {
            let prepared = fixture(configuration, mode);
            let verifier = ordinary_verifier(&prepared);
            verifier_pending(CheckedInputs::of_statement(
                &verifier,
                &prepared.statement,
                prepared.witness.trace_exponent().unwrap(),
                u8::try_from(prepared.witness.layout().log_K_ram()).unwrap(),
                prepared.witness.final_pc(),
            ));
        }
    }
}

fn malformed_static_key() -> WhirCommitment {
    WhirCommitment {
        parameters: ParameterSet::default(),
        root: [0; 32],
        samples: Vec::new(),
    }
}

fn proved_fixture(
    configuration: Configuration,
    mode: ProgramMode,
) -> (RegistrationDescriptor, Prepared, Vec<u8>) {
    let row = rows::fixture(configuration, mode_tag(mode)).unwrap();
    let prepared = fixture(configuration, mode);
    let proof = prove(&prepared);
    execution(&prepared, &proof).unwrap();
    (row, prepared, proof)
}

fn assert_trusted_routes_pending(
    trusted: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
    header: &Header<'_>,
) {
    assert_eq!(
        trusted.integer_registration().err(),
        Some(DomainError::NotAdmitted)
    );
    verifier_pending(CheckedInputs::of_statement(
        trusted,
        statement,
        header.log_T(),
        header.log_K_ram(),
        header.final_pc(),
    ));
    verifier_pending(CheckedInputs::of_header(
        trusted,
        statement,
        header.log_T(),
        header.log_K_ram(),
        header.exponents(),
        header.final_pc(),
    ));
    verifier_pending(verify(VerifyRequest::bytes(
        trusted,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    )));
    verifier_pending(inspect(proof, trusted, statement));
}

/// Rebind only the header digest so the verifier reaches the transcript check under a foreign row.
fn assert_typed_bigint_binds_the_key_registration(configuration: Configuration) {
    let (row, prepared, proof) = proved_fixture(configuration, ProgramMode::Committed);
    let statement = &prepared.statement;
    let key = prepared.preprocessing.key().unwrap();
    // Keep the same proof kind and program while changing only the registration.
    let mut fields = row.fields().clone();
    fields.sizes.trace_bits = 1 << prepared.witness.trace_exponent().unwrap().get();
    let foreign = RegistrationDescriptor::new(fields).unwrap();
    assert_ne!(row.digest(), foreign.digest());
    let admission = Admission::admit(DescriptorPolicy::release(), &foreign.encode()).unwrap();
    let rebound = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        foreign.digest(),
        *key.program_digest(),
        key.metadata().clone(),
        key.static_key().clone(),
        &admission,
    )
    .unwrap();
    let trusted = VerifierPreprocessing::committed(rebound, (), &admission);
    let config = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    let prover = ProverPreprocessing::<WhirBits>::new_descriptor(
        Arc::clone(prepared.preprocessing.shared_bytecode().bytecode()),
        prepared.preprocessing.image(),
        config,
        (),
        foreign.digest(),
        &admission,
        prepared.preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    let control = prove(&Prepared {
        preprocessing: prover,
        statement: statement.clone(),
        witness: prepared.witness.clone(),
    });
    assert!(ProofKind::Bigint.read(&proof).is_ok() && ProofKind::Bigint.read(&control).is_ok());
    verify(VerifyRequest::bytes(
        &trusted,
        statement,
        &control,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    for (verifier, proof) in [
        (&trusted, &proof),
        (prepared.preprocessing.verifier(), &control),
    ] {
        let mut rebound = proof.clone();
        rebound[PREFIX_BYTES..PREFIX_BYTES + 32]
            .copy_from_slice(&verifier.descriptor_digest().unwrap().0);
        assert!(matches!(
            verify(VerifyRequest::bytes(
                verifier,
                statement,
                &rebound,
                ByteAdmission::Execution,
                Single::default()
            )),
            Err(BinaryJoltVerifierError::Batch { .. })
        ));
    }
}

fn assert_all_routes_pending(
    configuration: Configuration,
    mode: ProgramMode,
    requested: DescriptorDigest,
) {
    let kind = if configuration.xbigint() {
        ProofKind::Bigint
    } else {
        ProofKind::Integer
    };
    let bytes = prefix(kind, requested);
    let (row, prepared, proof) = proved_fixture(configuration, mode);
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    assert!(matches!(
        inspect(
            &bytes,
            prepared.preprocessing.verifier(),
            &prepared.statement
        ),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Context("header registration"))
        ))
    ));
    let preprocessing = &prepared.preprocessing;
    let statement = &prepared.statement;
    let metadata = preprocessing.verifier().program().metadata();
    let mut registered_key = Vec::new();
    KeyKind::Registered.write(&mut registered_key);
    registered_key.extend(requested.0);
    let mut retired_key = registered_key.clone();
    retired_key[8] = 1;

    let public = PublicProgram::new(
        preprocessing.bytecode(),
        preprocessing.image(),
        preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    let keyless = VerifierPreprocessing::<WhirBits>::public(public, (), &admission);
    assert_eq!(keyless.descriptor_digest(), None);
    assert_trusted_routes_pending(
        &keyless,
        statement,
        &proof,
        &inspect(&proof, preprocessing.verifier(), statement).unwrap(),
    );
    verifier_pending(inspect(&bytes, &keyless, statement));
    assert!(matches!(
        keyless.with_descriptor(requested),
        Err(DomainError::NotAdmitted)
    ));

    key_pending(ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        requested,
        &registered_key,
        &admission,
    ));

    // Construction boundaries: no key, committed verifier or prover can carry a
    // pending identity, so committed downstream routes are unreachable here.
    key_pending(ProgramKey::<WhirBits>::check_descriptor_context(
        requested, metadata, &admission,
    ));
    key_pending(ProgramKey::<WhirBits>::new_descriptor(
        &(),
        requested,
        [0; 32],
        metadata.clone(),
        malformed_static_key(),
        &admission,
    ));
    assert!(matches!(
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), &retired_key, &admission),
        Err(KeyError::Format(FormatError::UnknownKind(1)))
    ));
    let bytecode = Arc::clone(preprocessing.shared_bytecode().bytecode());
    let config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let other = Admission::fixture::<WhirBits>(Configuration::RV64I, mode);
    assert!(matches!(
        ProverPreprocessing::<WhirBits>::admitted(
            Arc::clone(&bytecode),
            preprocessing.image(),
            config,
            (),
            &other,
            preprocessing.program().metadata().entry_pc
        ),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("configuration")
        )))
    ));
    preprocessing_pending(ProverPreprocessing::<WhirBits>::new_descriptor(
        Arc::clone(&bytecode),
        preprocessing.image(),
        config,
        (),
        requested,
        &admission,
        preprocessing.program().metadata().entry_pc,
    ));
    if configuration.xbigint() {
        let mut altered = requested;
        altered.0[0] ^= 1;
        preprocessing_pending(ProverPreprocessing::<WhirBits>::new_descriptor(
            Arc::clone(&bytecode),
            preprocessing.image(),
            config,
            (),
            altered,
            &admission,
            preprocessing.program().metadata().entry_pc,
        ));
    }
    let instructions =
        [decode_instruction(0x0000_006f, RAM_START_ADDRESS, false, &Profile::RV64I).unwrap()];
    let image = [(2, 0x6f)];
    let layout = Layout::new_with_configuration(
        1,
        configuration.min_log_ram(),
        RAM_START_ADDRESS - 16,
        configuration,
    )
    .unwrap();
    assert!(matches!(
        derive_program_key::<WhirBits>(
            &(),
            &ProgramSource {
                entry_pc: RAM_START_ADDRESS,
                instructions: &instructions,
                image: &image,
                layout: &layout,
            },
            &other,
        ),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("configuration")
        )))
    ));

    // An admitted fixture row does not admit the requested identity.
    if let Some(key) = preprocessing.key() {
        let decoded = ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            row.digest(),
            &key.to_bytes(),
            &admission,
        )
        .unwrap();
        assert_eq!(decoded.digest(), key.digest());
        assert!(matches!(
            ProgramKey::<WhirBits>::from_bytes_descriptor(
                &(),
                row.digest(),
                &registered_key,
                &admission,
            ),
            Err(KeyError::Descriptor(DomainError::Context(
                "key registration"
            )))
        ));
    }
    key_pending(ProgramKey::<WhirBits>::check_descriptor_context(
        requested, metadata, &admission,
    ));
    let resolved = admission.resolve_row(&requested);
    assert_eq!(resolved, Err(DomainError::NotAdmitted));
}

// keep: (e) refuses arbitrary unadmitted digests on every route and a typed Bigint proof under another row
#[test]
fn unadmitted_digests_are_refused_on_every_route() {
    let full = Configuration::ALL_ON.with(Addon::Xbigint);
    for (mode, digest) in [
        (ProgramMode::Public, DescriptorDigest([0xee; 32])),
        (ProgramMode::Committed, DescriptorDigest([0xdd; 32])),
    ] {
        assert_all_routes_pending(full, mode, digest);
    }
    let configuration = RV64IM.with(Addon::Zbc);
    for mode in MODES {
        assert_all_routes_pending(configuration, mode, DescriptorDigest([0xff; 32]));
    }
    assert_typed_bigint_binds_the_key_registration(
        RV64IM
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak)
            .with(Addon::Xbigint),
    );
}

#[test]
fn legacy_integer_identity_retires_before_production_admission() {
    const RV64IM_FIXED_NATURAL_SHA3: [u8; 32] = [
        0xb9, 0xaa, 0xef, 0xfc, 0x49, 0x0b, 0x7b, 0xc0, 0xb7, 0xe6, 0x2b, 0x1a, 0x87, 0x04, 0x4b,
        0xc5, 0x73, 0x02, 0x18, 0xbb, 0x43, 0xd8, 0x30, 0x46, 0x7a, 0xb1, 0xa9, 0x84, 0x37, 0x88,
        0xee, 0x0d,
    ];
    let configuration = RV64IM;
    for mode in MODES {
        let prepared = fixture(configuration, mode);
        let mut proof = prove(&prepared);
        let ordinary = ordinary_verifier(&prepared);
        proof[PREFIX_BYTES..PREFIX_BYTES + 32].copy_from_slice(&RV64IM_FIXED_NATURAL_SHA3);
        verifier_pending(verify(VerifyRequest::bytes(
            &ordinary,
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        )));
        assert!(matches!(
            execution(&prepared, &proof),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Descriptor(DomainError::Context("header registration"))
            ))
        ));
    }
}
