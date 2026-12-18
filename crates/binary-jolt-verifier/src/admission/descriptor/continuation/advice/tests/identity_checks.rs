#![expect(
    clippy::unwrap_used,
    reason = "bounded registration and advice fixtures"
)]

use super::header_fixture_for;
use crate::admission::DescriptorPolicy;

use crate::{
    admission::descriptor::{
        admission::Admission, rows, tests::unhex, DomainError, RegistrationDescriptor,
    },
    advice::{AdviceError, AdviceIdentity, AdvicePolicy, AdviceRegion},
    bitz::{plan::BitzVersion, proof::IntegerProof},
    commitment::{BitsWire, StaticGeometry},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind},
    hosting::Hosting,
    key::{FamilyEntry, ProgramKey, ProgramMetadata, StaticProfile},
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    statement::{
        CheckedInputs, PinnedIntegerGeometry, PinnedIntegerRecipe, PinnedIntegerShape, Statement,
    },
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::{
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
        WhirBits,
    },
};
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_field::{Zero, F128};
use std::{cell::Cell, fmt::Debug, num::NonZeroU16};

const NARROWED: [&str; 2] = [
    "163ac3fb10e8db41f8047b374da4671170ade80e03ff568200aa09d792508584",
    "65f1709c476068ec246109de0a63de5905e53376c0a6a0ed5fc00a83e58d570e",
];
const OLD_ADVICE: &str = "3e1aee2a425115a6228b5af853bf15dd4cfafb72dd431fdf9153ecf2806e6436";
const UNKNOWN: [u8; 32] = [0xc1; 32];
const NOT_ADMITTED: ProofDecodeError = ProofDecodeError::Descriptor(DomainError::NotAdmitted);

fn mismatch(check: &'static str) -> ProofDecodeError {
    ProofDecodeError::Descriptor(DomainError::Context(check))
}

fn digest(hex: &str) -> [u8; 32] {
    unhex(hex).try_into().unwrap()
}

fn prefix(digest: [u8; 32]) -> Vec<u8> {
    let mut bytes = prefix_for(ProofKind::Integer, digest);
    bytes.push(6);
    bytes
}

fn prefix_for(kind: ProofKind, digest: [u8; 32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    kind.write(&mut bytes);
    bytes.extend(digest);
    bytes
}

fn assert_error<T, E: Debug>(route: &str, result: Result<T, E>, matches: impl FnOnce(&E) -> bool) {
    let error = result.err();
    assert!(
        error.as_ref().is_some_and(matches),
        "{route}: expected an admission error, got {error:?}"
    );
}

fn decode_error(expected: ProofDecodeError) -> impl FnOnce(&BinaryJoltVerifierError) -> bool {
    move |error| matches!(error, BinaryJoltVerifierError::ProofDecode(actual) if *actual == expected)
}

fn recipe_shape(
    row: &RegistrationDescriptor,
    preprocessing: &VerifierPreprocessing<WhirBits>,
    ram: u8,
) -> PinnedIntegerShape<'static> {
    PinnedIntegerShape {
        key: *preprocessing.key().unwrap().digest(),
        descriptor: row.digest().0,
        version: BitzVersion::DESCRIPTOR_VERSION,
        log_T: 6,
        log_K_ram: ram,
        family_exponents: &[],
        counts: Default::default(),
        bigint: None,
        rounded_shared_log_records: None,
    }
}

fn compiled_geometry(
    shape: PinnedIntegerShape<'_>,
    preprocessing: &VerifierPreprocessing<WhirBits>,
) -> PinnedIntegerGeometry<'static> {
    let metadata = preprocessing.program().metadata();
    PinnedIntegerGeometry {
        log_K_bytecode: metadata.geometry.log_K_bytecode(),
        lowest_address: metadata.lowest_address,
        families: Box::leak(metadata.families.clone().into_boxed_slice()),
        bytecode_widths: &[],
        ram_widths: &[],
        log_committed_sheets: 0,
        rects: &[],
        pointer_chunks: None,
        retained_pointer_chunks: None,
        placement_digest: [0; 32],
        registration_digest: shape.descriptor,
        version: NonZeroU16::new(shape.version),
        hosting: Hosting::native,
    }
}

fn advice_identity(statement: &Statement) -> AdviceIdentity {
    let region = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    AdviceIdentity::new(
        region,
        WhirCommitment {
            parameters: region.parameters().unwrap(),
            root: [0; 32],
            samples: vec![F128::zero(); region.schedule().unwrap().commit_samples()],
        },
    )
    .unwrap()
}

struct AdviceFrame {
    bytes: Vec<u8>,
    commitment_marker: usize,
}

impl AdviceFrame {
    fn new(
        n_max: u32,
        identity: &AdviceIdentity,
        native: &[u8],
        execution_digest: [u8; 32],
    ) -> Self {
        let mut bytes = Vec::new();
        ProofKind::Advised.write(&mut bytes);
        bytes.extend(n_max.to_le_bytes());
        bytes.extend(execution_digest);
        identity.write_header(&mut bytes);
        let mut commitment = Vec::new();
        identity.commitment().write(&mut commitment);
        let commitment_marker = bytes.len() - commitment.len();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        bytes.extend(native);
        Self {
            bytes,
            commitment_marker,
        }
    }

    fn with_invalid_commitment(mut self) -> Self {
        let marker = self.bytes.get_mut(self.commitment_marker);
        assert_eq!(marker.as_deref(), Some(&0xff));
        if let Some(marker) = marker {
            *marker = 0;
        }
        self
    }
}

fn pinned_single_fields(row: &RegistrationDescriptor, foreign: &RegistrationDescriptor) {
    let (preprocessing, statement, ram) = header_fixture_for(row, false);
    let shape = recipe_shape(row, &preprocessing, ram);
    let valid_wire = prefix(row.digest().0);
    let decode = |wire: &[u8], shape, geometry| {
        let decoded = Cell::new(false);
        let result = verify(
            VerifyRequest::bytes(
                &preprocessing,
                &statement,
                wire,
                ByteAdmission::PinnedInteger(
                    PinnedIntegerRecipe::from_image(shape, geometry, None).unwrap(),
                ),
                Single::default(),
            )
            .on_decoded(|| decoded.set(true)),
        );
        assert!(!decoded.get());
        result
    };

    for candidate in NARROWED
        .into_iter()
        .chain([OLD_ADVICE])
        .map(digest)
        .chain([UNKNOWN, foreign.digest().0])
    {
        let geometry = Box::leak(Box::new(PinnedIntegerGeometry {
            registration_digest: candidate,
            ..compiled_geometry(shape, &preprocessing)
        }));
        for (check, result) in [
            (
                "header registration",
                decode(&prefix(candidate), shape, None),
            ),
            (
                "pinned registration",
                decode(
                    &valid_wire,
                    PinnedIntegerShape {
                        descriptor: candidate,
                        ..shape
                    },
                    None,
                ),
            ),
            (
                "pinned geometry registration",
                decode(&valid_wire, shape, Some(geometry)),
            ),
        ] {
            assert_error(check, result, decode_error(mismatch(check)));
        }
    }
    for version in [4, 5, 7, u16::MAX] {
        assert_error(
            "pinned Single recipe version",
            decode(&valid_wire, PinnedIntegerShape { version, ..shape }, None),
            decode_error(NOT_ADMITTED),
        );
        let geometry = Box::leak(Box::new(PinnedIntegerGeometry {
            version: NonZeroU16::new(version),
            ..compiled_geometry(shape, &preprocessing)
        }));
        assert_error(
            "pinned Single compiled geometry version",
            decode(&valid_wire, shape, Some(geometry)),
            decode_error(NOT_ADMITTED),
        );
    }
    assert_error(
        "pinned Single program-key digest",
        decode(
            &valid_wire,
            PinnedIntegerShape {
                key: UNKNOWN,
                ..shape
            },
            None,
        ),
        decode_error(mismatch("pinned program key")),
    );
    let geometry = Box::leak(Box::new(compiled_geometry(shape, &preprocessing)));
    assert_error(
        "pinned Single current identities",
        decode(&valid_wire, shape, Some(geometry)),
        |error| matches!(error,BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if *at==valid_wire.len()),
    );
}

fn saved_context_fields(row: &RegistrationDescriptor, foreign: &RegistrationDescriptor) {
    let (preprocessing, statement, ram) = header_fixture_for(row, false);
    let exponents = vec![
        0;
        preprocessing
            .program()
            .metadata()
            .profile
            .configuration()
            .family_slots()
            .count()
    ];
    let checked = CheckedInputs::of_integer_header(
        &preprocessing,
        &statement,
        TraceExponent::literal::<6>(),
        ram,
        &exponents,
        RAM_START_ADDRESS,
        &Default::default(),
    )
    .unwrap();
    let context = checked.integer_context().unwrap();

    let component = |bytes: &[u8]| IntegerProof::<Vec<u8>>::decode(bytes, &context);
    let full = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            &preprocessing,
            &statement,
            bytes,
            ByteAdmission::Integer,
            Single::default(),
        ))
    };
    let malformed_wire = |kind, candidate| {
        let mut wire = prefix_for(kind, candidate);
        if kind == ProofKind::Integer {
            wire.extend([6, ram]);
        } else {
            wire.push(0);
        }
        wire
    };
    let check = |candidate, expected: ProofDecodeError| {
        assert_error(
            "IntegerProof::decode saved context",
            component(&malformed_wire(ProofKind::Arithmetic, candidate)),
            |error| *error == expected,
        );
        assert_error(
            "registered integer header",
            full(&malformed_wire(ProofKind::Integer, candidate)),
            decode_error(expected),
        );
    };
    for candidate in NARROWED
        .into_iter()
        .map(digest)
        .chain([UNKNOWN, foreign.digest().0])
    {
        check(candidate, mismatch("header registration"));
    }
    assert_error(
        "current empty integer component with trailing byte",
        component(&malformed_wire(ProofKind::Arithmetic, row.digest().0)),
        |error| *error == ProofDecodeError::TrailingBytes,
    );
    let wire = malformed_wire(ProofKind::Integer, row.digest().0);
    assert_error("current incomplete native header", full(&wire), |error| {
        matches!(
            error,BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if *at==wire.len()
        )
    });
}

fn native_standalone_prefix(row: &RegistrationDescriptor) {
    let (preprocessing, statement) = native_single_program(&Admission::fixture::<WhirBits>(
        Configuration::RV64I,
        ProgramMode::Committed,
    ));
    let decode = |identity| {
        verify(VerifyRequest::bytes(
            &preprocessing,
            &statement,
            &prefix_for(ProofKind::Bigint, identity),
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    for candidate in NARROWED
        .into_iter()
        .map(digest)
        .chain([UNKNOWN, row.digest().0])
    {
        assert_error(
            "standalone Xbigint without M",
            decode(candidate),
            decode_error(FormatError::DisallowedKind(ProofKind::Bigint as u8).into()),
        );
    }
}

fn native_single_program(admission: &Admission) -> (VerifierPreprocessing<WhirBits>, Statement) {
    let configuration = Configuration::RV64I;
    let device = JoltDevice::new(&MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 128,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 64,
        program_size: Some(32),
    });
    let geometry = StaticGeometry::configured(configuration, 11, 2).unwrap();
    let memory = &device.memory_layout;
    let key = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        admission.selected_row().digest(),
        [0; 32],
        ProgramMetadata {
            profile: StaticProfile::new(configuration),
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry,
            extent: 1,
            lowest_address: memory.get_lowest_address(),
            image_start: memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
            families: FamilyEntry::of(configuration),
            pad_index: None,
        },
        WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: [0; 32],
            samples: vec![F128::zero(); Schedule::static_table(geometry).unwrap().commit_samples()],
        },
        admission,
    )
    .unwrap();
    (
        VerifierPreprocessing::committed(key, (), admission),
        Statement {
            device,
            continuation: None,
        },
    )
}

fn m_free_advice_prefix() {
    let row = rows::advice_fixture(Configuration::RV64I).unwrap();
    let (preprocessing, statement) = native_single_program(
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    let identity = advice_identity(&statement);
    let frame = AdviceFrame::new(1, &identity, &[6, 6], [0; 32]).with_invalid_commitment();
    let decode = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            &preprocessing,
            &statement,
            bytes,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require),
        ))
    };
    assert_error(
        "scoped M-free advice native payload",
        decode(&frame.bytes),
        |error| {
            matches!(
                error,
                BinaryJoltVerifierError::Advice(AdviceError::Identity)
            )
        },
    );
    let wrong_kind = prefix_for(ProofKind::RegisteredNative, UNKNOWN);
    assert_error(
        "scoped M-free advice outer kind",
        decode(&wrong_kind),
        decode_error(FormatError::DisallowedKind(2).into()),
    );
}

// keep: (e) every identity that differs from the carried row is one context mismatch
#[test]
fn foreign_identities_are_context_mismatches() {
    let m = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(m, 2).unwrap();
    let foreign = rows::fixture(m, 1).unwrap();
    pinned_single_fields(&row, &foreign);
    saved_context_fields(&row, &foreign);
    native_standalone_prefix(&rows::fixture(Configuration::RV64I.with(Addon::Xbigint), 2).unwrap());
    m_free_advice_prefix();
}
