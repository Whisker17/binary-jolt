#![expect(
    clippy::indexing_slicing,
    reason = "epoch mutations address fixed offsets in locally encoded fixtures"
)]

use crate::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use crate::admission::descriptor::{
    admission::Admission, exponent_mask, rows, DomainError, NativePolicy, RegistrationDescriptor,
    TEST_CONTINUATIONS,
};
use crate::admission::DescriptorPolicy;
use crate::admission::Dimensions;
use crate::advice::{
    check_context, check_trace_context, AdviceError, AdviceIdentity, AdvicePolicy, AdviceRegion,
    AdvisedExecutionError, CheckedAdvisedExecution,
};
use crate::bitz::bigint::BigintHeader;
use crate::bitz::plan::{BitzVersion, IntegerClass};
use crate::bitz::prepared::IntegerPreparation;
use crate::bitz::proof::IntegerProof;
use crate::commitment::{BitsCommitmentScheme, BitsGeometry, BitsWire, StaticGeometry};
use crate::continuation::{Continuation, Role};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::format::{FormatError, ProofKind, FORMAT_EPOCH, PREFIX_BYTES};
use crate::join::{compose, FlatBytes, NoObserver};
use crate::join::{ChunkBytes, ExecutionStatement, JoinError};
use crate::key::{FamilyEntry, ProgramKey, ProgramMetadata, StaticProfile};
use crate::preprocessing::VerifierPreprocessing;
use crate::program::ProgramMode;
use crate::proof::class_header::tests::malformed_blocks;
use crate::proof::execution_header::{advised_payload, RegisteredHeaderLayout};
use crate::proof::header_probe;
use crate::proof::{
    admit, admit_integer, advised_record_counts, check_registered_execution_prefix_for, inspect,
};
use crate::snapshot::SnapshotIdentity;
use crate::statement::{
    BigintSchedule, CheckedInputs, IntegerHeader, PinnedIntegerShape, Statement,
};
use crate::verifier::{verify, ByteAdmission, Chunk, Single, VerifyRequest};
use crate::whir::{
    params::{ParameterSet, Schedule},
    wire::WhirCommitment,
    WhirBits,
};
use binary_jolt_arith::family::work::WorkScope;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_field::{Zero, F128};
use std::sync::Arc;

fn fixture(
    configuration: Configuration,
    admission: &Admission,
) -> (VerifierPreprocessing<WhirBits>, Statement) {
    let memory = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32,
        stack_size: 8,
        heap_size: 256 << 20,
        program_size: Some(32),
    })
    .unwrap();
    let geometry = StaticGeometry::configured(configuration, 1, 2).unwrap();
    let metadata = ProgramMetadata {
        pad_index: (admission.selected_row().uses_joint_continuation_budget()
            && configuration.ap())
        .then_some(1),
        profile: StaticProfile::new(configuration),
        pc_base: RAM_START_ADDRESS,
        entry_pc: RAM_START_ADDRESS,
        geometry,
        extent: 1,
        lowest_address: memory.get_lowest_address(),
        image_start: memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
        families: FamilyEntry::of(configuration),
    };
    let samples = vec![F128::zero(); Schedule::static_table(geometry).unwrap().commit_samples()];
    let static_key = WhirCommitment {
        parameters: ParameterSet::UNPREFIXED,
        root: [0; 32],
        samples,
    };
    let key = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        admission.selected_row().digest(),
        [0; 32],
        metadata,
        static_key,
        admission,
    )
    .unwrap();
    let preprocessing = VerifierPreprocessing::committed(key, (), admission);
    let statement = Statement {
        device: JoltDevice {
            memory_layout: memory,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    (preprocessing, statement)
}

fn identity(statement: &Statement) -> AdviceIdentity {
    let region = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    let schedule = Schedule::public_trace(region.geometry(), region.parameters().unwrap()).unwrap();
    AdviceIdentity::new(
        region,
        WhirCommitment {
            parameters: region.parameters().unwrap(),
            root: [0; 32],
            samples: vec![F128::zero(); schedule.commit_samples()],
        },
    )
    .unwrap()
}

// keep: (e) rejects oversized or unscoped advice contexts
#[test]
fn union_advice_benchmark_accepts_t26_only_in_its_exact_scope() {
    let union = rows::union_benchmark().unwrap();
    let configuration = union.fields().configuration;
    let legacy = rows::advice_fixture(configuration).unwrap();
    let rv64im = Configuration::RV64I.with(Addon::M);
    let unrelated = rows::advice_fixture(rv64im).unwrap();
    let mut expected_sizes = legacy.fields().sizes;
    expected_sizes.trace_bits |= (1 << 25) | (1 << 26);
    assert_eq!(union.fields().sizes, expected_sizes);
    assert_ne!(union.digest(), legacy.digest());
    let dimensions = Dimensions {
        trace_bits: 26,
        ram_bits: 23,
        bytecode_bits: 20,
    };
    union.validate_dimensions(dimensions).unwrap();
    assert_eq!(
        union.validate_dimensions(Dimensions {
            ram_bits: 25,
            ..dimensions
        }),
        Err(DomainError::Dimension("RAM"))
    );

    let admission = Admission::admit(DescriptorPolicy::experimental(), &union.encode()).unwrap();
    let (preprocessing, statement) = fixture(configuration, &admission);
    check_context(&preprocessing, &statement, TraceExponent::literal::<26>()).unwrap();
    assert!(matches!(
        check_context(&preprocessing, &statement, TraceExponent::literal::<27>()),
        Err(AdviceError::Admission)
    ));
    for row in [&legacy, &unrelated] {
        {
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
            let (preprocessing, statement) = fixture(row.fields().configuration, &admission);
            check_context(&preprocessing, &statement, TraceExponent::literal::<24>()).unwrap();
            assert!(matches!(
                check_context(&preprocessing, &statement, TraceExponent::literal::<25>()),
                Err(AdviceError::Admission)
            ));
        };
    }

    // keep: (e) rejects Single advice under an admitted but ineligible caller row
    let ordinary = rows::fixture(rv64im, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &ordinary.encode()).unwrap();
    let (preprocessing, statement) = fixture(rv64im, &admission);
    assert!(matches!(
        check_context(&preprocessing, &statement, TraceExponent::literal::<7>()),
        Err(AdviceError::Admission)
    ));
}

// keep: (e) rejects trace parameters outside the scoped descriptor
#[test]
fn scoped_advice_rejects_supported_non_row_trace_parameters_before_opening() {
    let row = rows::advice_fixture(Configuration::RV64I).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(Configuration::RV64I, &admission);
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::literal::<7>(),
            5,
            RAM_START_ADDRESS,
        )
        .unwrap();
        let set = u8::try_from(row.fields().parameter_set).unwrap();
        let parameters = ParameterSet::trace(2).unwrap();
        let geometry = BitsGeometry { log_rows: 7 };
        let schedule = Schedule::public_trace(geometry, parameters).unwrap();
        let commitment = WhirCommitment {
            parameters,
            root: [0; 32],
            samples: vec![F128::zero(); schedule.commit_samples()],
        };
        let mut encoded = Vec::new();
        commitment.write(&mut encoded);
        assert!(WhirBits::read_commitment(&encoded, geometry, checked.trace_opening()).is_some());
        assert!(matches!(
            check_trace_context(&checked, commitment.transcript_parameter_set()),
            Err(AdviceError::TraceParameterSet {
                expected,
                actual: 2
            }) if expected == row.fields().parameter_set
        ));
        check_trace_context(&checked, set).unwrap();
        let identity = identity(&statement);
        assert!(CheckedAdvisedExecution::single(&checked, 1, 2, identity.clone()).is_err());
        let context = CheckedAdvisedExecution::single(&checked, 1, set, identity).unwrap();
        let mut native = row.digest().0.to_vec();
        native.extend([7, 5, 0]);
        native.extend(RAM_START_ADDRESS.to_le_bytes());
        let mut wire = frame(&statement, &native, *context.digest());
        align(&mut wire);
        let body = wire.len();
        // The row fixes the trace parameter set even if the body starts with a foreign prefix.
        wire.extend(encoded);
        let header = inspect(&wire, &preprocessing, &statement).unwrap();
        assert_eq!(header.parameter_set(), set);
        assert_eq!(header.body_offset(), body);
        assert!(verify(VerifyRequest::required_bytes(
            &preprocessing,
            &statement,
            &wire
        ))
        .is_err());
    };
}

fn registered_keccak_advice(
    row: &RegistrationDescriptor,
    log_T: u8,
    capacities: [u32; 2],
) -> BinaryJoltVerifierError {
    let configuration = row.fields().configuration;
    let log_K_ram = u8::try_from(configuration.min_log_ram()).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (preprocessing, statement) = fixture(configuration, &admission);
    assert_eq!(preprocessing.descriptor_digest(), Some(row.digest()));

    let mut native = row.digest().0.to_vec();
    native.extend([log_T, log_K_ram]);
    native.push(u8::from(capacities[0] != 0) + u8::from(capacities[1] != 0));
    for (id, capacity) in [1, 2].into_iter().zip(capacities) {
        if capacity != 0 {
            native.push(id);
            native.extend(capacity.to_le_bytes());
        }
    }
    native.extend(RAM_START_ADDRESS.to_le_bytes());
    let mut bytes = frame(&statement, &native, [0; 32]);
    align(&mut bytes);
    verify(VerifyRequest::required_bytes(
        &preprocessing,
        &statement,
        &bytes,
    ))
    .unwrap_err()
}

// keep: (e) rejects Keccak declarations exceeding the trace budget
#[test]
fn registered_keccak_advice_rejects_family_declaration_above_trace_bound() {
    let row = rows::advice_fixture(Configuration::RV64I.with(Addon::Xkeccak)).unwrap();
    let error = registered_keccak_advice(&row, 8, [1 << 10, 0]);
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::InvalidHeader(DomainError::Resource("live cycles"))
        ),
        "{error:?}"
    );
}

// keep: (e) rejects Keccak placement exceeding the committed row budget
#[test]
fn registered_keccak_advice_rejects_placement_above_committed_row_bound() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let row = rows::advice_fixture(configuration).unwrap();
    let mut fields = row.fields().clone();
    fields.sizes.committed_row_bits = exponent_mask(1, 24);
    fields.native_policy = NativePolicy::implementation_limit(configuration, fields.sizes).unwrap();
    let limited = RegistrationDescriptor::new(fields).unwrap();
    let error = registered_keccak_advice(&limited, 24, [1 << 23, 1 << 23]);
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::InvalidHeader(DomainError::Dimension("committed rows"))
        ),
        "{error:?}"
    );
}

fn align(bytes: &mut Vec<u8>) {
    bytes.resize(bytes.len().next_multiple_of(8), 0);
}

fn frame(statement: &Statement, native: &[u8], digest: [u8; 32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    ProofKind::Advised.write(&mut bytes);
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(digest);
    identity(statement).write_header(&mut bytes);
    align(&mut bytes);
    bytes.extend(native);
    bytes
}

fn execution(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    role: Single,
) -> Result<(), BinaryJoltVerifierError> {
    verify(VerifyRequest::bytes(
        preprocessing,
        statement,
        bytes,
        ByteAdmission::Execution,
        role,
    ))
}

// keep: (e) rejects incorrect advice binding before body parsing
#[test]
fn native_and_integer_binding_fail_before_absent_body_sections() {
    for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
        let row = rows::advice_fixture(configuration).unwrap();
        {
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
            let (preprocessing, statement) = fixture(configuration, &admission);
            let counts = [0; 13];
            let exponents = vec![0; configuration.family_slots().count()];
            let checked = if configuration.m() {
                CheckedInputs::of_registered_integer_header(
                    &preprocessing,
                    &statement,
                    IntegerHeader {
                        log_T: TraceExponent::literal::<7>(),
                        log_K_ram: 5,
                        native: exponents.as_slice().into(),
                        final_pc: RAM_START_ADDRESS,
                        counts: &counts,
                    },
                    &row,
                    IntegerPreparation::Selected(None),
                )
                .unwrap()
            } else {
                CheckedInputs::of_untrusted_advice_header(
                    &preprocessing,
                    &statement,
                    TraceExponent::literal::<7>(),
                    5,
                    &exponents,
                    RAM_START_ADDRESS,
                )
                .unwrap()
            };
            let set = u8::try_from(row.fields().parameter_set).unwrap();
            let common =
                CheckedAdvisedExecution::single(&checked, 1, set, identity(&statement)).unwrap();
            let mut native = row.digest().0.to_vec();
            native.extend([7, 5, 0]);
            native.extend(RAM_START_ADDRESS.to_le_bytes());
            let mut bytes = frame(&statement, &native, *common.digest());
            align(&mut bytes);
            let (result, probes) = header_probe::observe(|| {
                verify(VerifyRequest::required_bytes(
                    &preprocessing,
                    &statement,
                    &bytes,
                ))
            });
            assert!(matches!(
                result,
                Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated }) if at == bytes.len()
            ));
            assert_eq!(probes.scheme, 1);
            bytes[PREFIX_BYTES + 4] ^= 1;
            let (result, probes) = header_probe::observe(|| {
                verify(VerifyRequest::required_bytes(
                    &preprocessing,
                    &statement,
                    &bytes,
                ))
            });
            assert!(matches!(
                result,
                Err(BinaryJoltVerifierError::AdvisedExecution(
                    AdvisedExecutionError::Binding
                ))
            ));
            assert_eq!(probes.scheme, 0);
        };
    }
}

// keep: (e) all roles bound advice length and chunk index before accepting a native prefix
#[test]
fn advice_prefix_rejects_truncation_and_invalid_lengths() {
    let config = Configuration::RV64I;
    let row = rows::advice_fixture(config).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (preprocessing, statement) = fixture(config, &admission);
    let layout = &statement.device.memory_layout;
    let mut native = row.digest().0.to_vec();
    native.push(7);
    let bytes = frame(&statement, &native, [0; 32]);
    assert_eq!(advised_payload(&bytes, &statement).unwrap(), native);
    let read = |wire: &[u8], position| {
        check_registered_execution_prefix_for(
            wire,
            position,
            layout,
            config,
            row.digest(),
            AdvicePolicy::Require,
        )
    };
    assert!(read(&bytes, (Role::First, 1)).is_err());
    let mut legacy = bytes.clone();
    legacy[PREFIX_BYTES..PREFIX_BYTES + 4].fill(u8::MAX);
    assert!(read(&legacy, (Role::Single, 0)).is_err());
    legacy.clone_from(&bytes);
    drop(legacy.splice(PREFIX_BYTES..PREFIX_BYTES, [1, 0, 0, 0, 0]));
    assert!(read(&legacy, (Role::First, 0)).is_err());
    let mut metadata = Vec::new();
    identity(&statement).write(&mut metadata);
    legacy.clone_from(&bytes);
    drop(legacy.splice(
        PREFIX_BYTES + 36..PREFIX_BYTES + 44,
        metadata[..29].iter().copied(),
    ));
    assert!(read(&legacy, (Role::Single, 0)).is_err());

    let mut imported = bytes.clone();
    imported[PREFIX_BYTES] = 2;
    for (wire, role, index) in [
        (&bytes, Role::Single, 0),
        (&bytes, Role::First, 0),
        (&imported, Role::Middle, 1),
        (&imported, Role::Last, 1),
    ] {
        let position = (role, index);
        assert_eq!(read(wire, position).unwrap().get(), 7);
        for end in 0..wire.len() {
            assert!(read(&wire[..end], position).is_err());
        }
        for length in [0, layout.max_untrusted_advice_size + 1] {
            let mut bad = wire.clone();
            bad[PREFIX_BYTES + 36..PREFIX_BYTES + 44].copy_from_slice(&length.to_le_bytes());
            assert!(matches!(
                read(&bad, position),
                Err(BinaryJoltVerifierError::Advice(AdviceError::Region))
            ));
        }
    }
    let mut complete = bytes;
    complete.extend([5, 0]);
    complete.extend(RAM_START_ADDRESS.to_le_bytes());
    align(&mut complete);
    let at = complete.len();
    for extra in [1, 8] {
        complete.resize(at + extra, 0);
        let header = inspect(&complete, &preprocessing, &statement).unwrap();
        assert!(matches!(
            header.stream().finish(),
            Err(BinaryJoltVerifierError::Wire { at: offset, error: ProofDecodeError::TrailingBytes }) if offset == at
        ));
    }
}

// keep: (e) rejects unframed advice without native fallback
#[test]
fn unframed_advice_is_rejected_without_native_retry() {
    let row = rows::advice_fixture(Configuration::RV64I).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(Configuration::RV64I, &admission);
        for bytes in [[7; 4], [8; 4]] {
            for policy in [AdvicePolicy::Permit, AdvicePolicy::Forbid] {
                assert!(matches!(
                    execution(&bytes, &preprocessing, &statement, Single(policy)),
                    Err(BinaryJoltVerifierError::ProofDecode(
                        ProofDecodeError::Format(FormatError::WrongMagic)
                    ))
                ));
            }
        }
        let mut current = Vec::new();
        ProofKind::Advised.write(&mut current);
        assert!(matches!(
            execution(
                &current,
                &preprocessing,
                &statement,
                Single(AdvicePolicy::Forbid)
            ),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Format(FormatError::DisallowedKind(7))
            ))
        ));
        let execution = ExecutionStatement {
            statement,
            n_max: 1,
        };
        assert!(matches!(
            compose(
                FlatBytes {
                    preprocessing: &preprocessing,
                    execution: &execution,
                    chunks: &[ChunkBytes { statement: &execution.statement, proof: &current }],
                    certificates: &[],
                    policy: AdvicePolicy::Forbid,
                    expected_advice: None,
                    expected_halt_pc: None,
                },
                NoObserver,
            ),
            Err(JoinError::Chunk { chunk: 0, source })
                if matches!(*source, BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                    FormatError::DisallowedKind(7)
                )))
        ));
    };
}

// keep: (e) a pinned continuation shape requires a valid outer advice header
#[test]
fn pinned_continuation_rejects_invalid_advice_header() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::advice_fixture(configuration).unwrap();
    let (_, mut statement) = fixture(
        Configuration::RV64I,
        &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed),
    );
    statement.continuation = Some(Continuation::First {
        pc_in: RAM_START_ADDRESS,
        t_c: 128,
        pc_out: RAM_START_ADDRESS,
        r_out: vec![0; configuration.register_count()],
        snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
    });
    let mut live = [0; MOpcode::ALL.len()];
    live[0] = 3;
    let shape = PinnedIntegerShape {
        key: [0; 32],
        descriptor: row.digest().0,
        version: BitzVersion::DESCRIPTOR_VERSION,
        log_T: 7,
        log_K_ram: configuration.min_log_ram() as u8,
        family_exponents: &[0],
        counts: live,
        bigint: None,
        rounded_shared_log_records: None,
    };
    let mut native = Vec::new();
    native.extend_from_slice(&row.digest().0);
    let counts = BigintHeader {
        counts: Default::default(),
        integer_counts: shape.counts,
    };
    native.push(shape.log_T);
    RegisteredHeaderLayout::new(&row, TraceExponent::literal::<7>())
        .write(
            &mut native,
            shape.log_K_ram,
            shape.family_exponents,
            &counts,
            RAM_START_ADDRESS,
        )
        .unwrap();
    let mut bytes = frame(&statement, &native, [0; 32]);
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    assert!(shape.matches_envelope(&admission, &bytes, &statement));

    let capacity = bytes.len() - native.len() + 32 + 4;
    bytes[capacity] = 4;
    assert!(!shape.matches_envelope(&admission, &bytes, &statement));
    bytes[capacity] = 3;

    let commitment_start = PREFIX_BYTES + 44;
    bytes[commitment_start] ^= 1;
    assert!(matches!(
        advised_payload(&bytes, &statement),
        Err(BinaryJoltVerifierError::Advice(AdviceError::Identity))
    ));
    assert!(!shape.matches_envelope(&admission, &bytes, &statement));
    bytes[commitment_start] ^= 1;

    let native_start = bytes.len() - native.len();
    let padding = native_start - 1;
    bytes[padding] = 1;
    assert!(matches!(
        advised_payload(&bytes, &statement),
        Err(BinaryJoltVerifierError::Wire {
            error: ProofDecodeError::ProofShape,
            ..
        })
    ));
    assert!(!shape.matches_envelope(&admission, &bytes, &statement));
}

const BLOCK_TRACE: TraceExponent = TraceExponent::literal::<26>();
const BLOCK_MIDDLE_COUNTS: BigintHeader = BigintHeader {
    counts: [63_477, 26, 208, 26, 0, 0, 0, 0, 0, 0],
    integer_counts: [268_843, 0, 0, 153_377, 0, 11_562, 0, 2, 0, 0, 0, 0, 0],
};

fn pinned_block_middle() -> (
    VerifierPreprocessing<WhirBits>,
    Statement,
    RegistrationDescriptor,
) {
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let admission = Admission::admit(TEST_CONTINUATIONS, &row.encode()).unwrap();
    let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        row.digest(),
        include_bytes!("../statement/bigint/shapes/block-key.bin"),
        &admission,
    )
    .unwrap();
    let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
    let metadata = preprocessing.program().metadata();
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32 << 20,
        max_output_size: 80,
        stack_size: 32 << 20,
        heap_size: 1536 << 20,
        program_size: Some(8_u64 << metadata.geometry.log_image_words()),
    })
    .unwrap();
    let mut statement = Statement {
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let registers = vec![0; metadata.profile.configuration().register_count()];
    let snapshot = SnapshotIdentity::new(5, [0; 32], None).unwrap();
    statement.continuation = Some(Continuation::Middle {
        pc_in: metadata.pc_base,
        c: 5,
        t_c: BLOCK_TRACE.cycles() as u64,
        pc_out: metadata.pc_base,
        r_in: registers.clone(),
        r_out: registers,
        snapshot_in: snapshot,
        snapshot_out: snapshot,
    });

    (preprocessing, statement, row)
}

fn pinned_block_middle_header(
    statement: &Statement,
    row: &RegistrationDescriptor,
    log_K_ram: u8,
) -> Vec<u8> {
    let mut native = row.digest().0.to_vec();
    native.push(BLOCK_TRACE.get());
    RegisteredHeaderLayout::new(row, BLOCK_TRACE)
        .write(
            &mut native,
            log_K_ram,
            &[0, 0, 16, 0, 0, 0, 16, 17],
            &BLOCK_MIDDLE_COUNTS,
            statement.continuation.as_ref().unwrap().pc_in(),
        )
        .unwrap();
    native
}

fn block_packet(
    statement: &Statement,
    row: &RegistrationDescriptor,
    log_K_ram: u8,
    digest: [u8; 32],
) -> Vec<u8> {
    let native = pinned_block_middle_header(statement, row, log_K_ram);
    let mut wire = frame(statement, &native, digest);
    wire[PREFIX_BYTES..PREFIX_BYTES + 4].copy_from_slice(&8_u32.to_le_bytes());
    align(&mut wire);
    wire
}

// keep: (d) streamed and online admission agree on exact placement and the full port schedule
#[test]
fn block_preflight_matches_online_admission() {
    use crate::admission::descriptor::continuation::profile::tests::{block_view, MIDDLE};
    let (preprocessing, statement, row) = pinned_block_middle();
    let wire = block_packet(&statement, &row, 25, [0; 32]);
    let read = || {
        admit(
            &wire,
            &preprocessing,
            &statement,
            AdvicePolicy::Require,
            None,
        )
        .unwrap()
    };
    let (native, hit) = read();
    let [counts, ceilings, _, bound] =
        advised_record_counts(&wire, &preprocessing, &statement).unwrap();
    assert_eq!(counts, BLOCK_MIDDLE_COUNTS);
    assert_eq!(bound, counts);
    assert_eq!(ceilings, counts);
    let certified = block_view(&row, MIDDLE);
    let (_, profiled) = admit(&wire, &certified, &statement, AdvicePolicy::Require, None).unwrap();
    assert_eq!(
        profiled.families().integer_placement(),
        hit.families().integer_placement()
    );
    assert_eq!(
        profiled.families().bigint_placement(),
        hit.families().bigint_placement()
    );
    let (ordinary, mut other) = fixture(row.fields().configuration, preprocessing.admission());
    other.continuation.clone_from(&statement.continuation);
    let ordinary_wire = block_packet(&other, &row, 25, [0; 32]);
    let (ordinary_header, live) = admit(
        &ordinary_wire,
        &ordinary,
        &other,
        AdvicePolicy::Require,
        None,
    )
    .unwrap();
    let [_, ordinary_ceilings, _, ordinary_bound] =
        advised_record_counts(&ordinary_wire, &ordinary, &other).unwrap();
    assert_eq!(ordinary_ceilings, ceilings);
    assert_eq!(ordinary_bound, bound);
    assert_ne!(live.log_K_bytecode(), hit.log_K_bytecode());
    assert_eq!(
        live.log_K_bytecode(),
        ordinary.program().metadata().geometry.log_K_bytecode()
    );
    let expected = CheckedInputs::of_untrusted_advice_header(
        &ordinary,
        &other,
        ordinary_header.log_T(),
        ordinary_header.log_K_ram(),
        ordinary_header.exponents(),
        ordinary_header.final_pc(),
    )
    .unwrap()
    .families()
    .clone()
    .with_bigint_counts(&ordinary, &BLOCK_MIDDLE_COUNTS, Some(other.role()))
    .unwrap();
    assert_eq!(live.families().placement(), expected.placement());
    assert_eq!(
        live.families().integer_placement(),
        expected.integer_placement()
    );
    assert_eq!(
        live.families().bigint_placement(),
        expected.bigint_placement()
    );
    let online = CheckedInputs::of_unported_header_with_registration(
        &preprocessing,
        &statement,
        native.log_T(),
        native.log_K_ram(),
        native.exponents().into(),
        native.final_pc(),
        Some(&row),
    )
    .unwrap()
    .with_key_bigint_schedule(BLOCK_MIDDLE_COUNTS, BigintSchedule::Plan, &row)
    .unwrap();
    assert_eq!(hit.layout(), online.layout());
    assert_eq!(hit.families().words(), online.families().words());
    assert_eq!(
        hit.families().integer_placement(),
        online.families().integer_placement()
    );
    let hit_arithmetic = hit.bigint_arithmetic().unwrap();
    let online_arithmetic = online.bigint_arithmetic().unwrap();
    assert_eq!(hit_arithmetic.plan, online_arithmetic.plan);
    assert_eq!(hit_arithmetic.layout, online_arithmetic.layout);
    let hit_ports = hit.port_families();
    let online_ports = online.port_families();
    assert_eq!(hit_ports.families(), online_ports.families());
    assert_eq!(hit_ports.protected(), online_ports.protected());
    assert_eq!(hit_ports.schedule(), online_ports.schedule());
    assert_eq!(hit_ports, online_ports);
    let ports = hit_ports.families().to_vec();
    let replace = |checked: CheckedInputs<'_, WhirBits>| {
        let checked = checked.with_port_families(ports.clone(), false).unwrap();
        checked.hosting().unwrap().into_owned()
    };
    let before = hit.hosting().unwrap().into_owned();
    assert_eq!(before, *online.hosting().unwrap());
    let replaced = replace(hit);
    assert_ne!(before, replaced);
    assert_eq!(replaced, replace(read().1));
}

// keep: (d) one capacity plan binds each live prefix independently
#[test]
fn scoped_shape_plan_binds_live_counts_after_lookup() {
    use crate::statement::records::Flags;
    let (preprocessing, statement, row) = pinned_block_middle();
    let original = BLOCK_MIDDLE_COUNTS;
    let exponents = [0, 0, 16, 0, 0, 0, 16, 17];
    let capacities = original;
    let pc = statement.continuation.as_ref().unwrap().pc_in();
    let online = |counts| {
        let checked = CheckedInputs::of_unported_header_with_registration(
            &preprocessing,
            &statement,
            BLOCK_TRACE,
            25,
            exponents.as_slice().into(),
            pc,
            Some(&row),
        )
        .unwrap()
        .with_key_bigint_schedule(capacities, BigintSchedule::Plan, &row)
        .unwrap();
        let entries = checked
            .families()
            .flags()
            .unwrap()
            .entries(&counts, &capacities)
            .unwrap();
        checked.with_record_entries(entries).unwrap()
    };
    let baseline = online(original);
    let m = baseline.families().integer_placement().unwrap();
    let m_bits = m
        .clone()
        .with_live_counts(&capacities.integer_counts)
        .unwrap()
        .committed_bits();
    let bigint_bits = baseline
        .families()
        .bigint_placement()
        .unwrap()
        .classes()
        .iter()
        .map(|class| {
            let hint = IntegerClass::bigint_arithmetic(class.ordinal())
                .unwrap()
                .hint_bits();
            let indicators = class.pointer().unwrap().pointer().committed_bits();
            u128::from(class.capacity()) * (u128::from(hint) + indicators as u128)
        })
        .sum::<u128>();
    let mut seed = 17_u64;
    let mut plan = None;
    for _ in 0..16 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut live = original;
        live.counts[0] -= (seed >> 59) + 1;
        live.integer_counts[0] -= (seed >> 54) + 1;
        let records = Flags::from_slots(
            FamilyEntry::exponent_entries(&preprocessing.program().metadata().families)
                .zip(exponents),
        )
        .unwrap()
        .entries(&live, &capacities)
        .unwrap();
        let actual = CheckedInputs::of_record_header(
            &preprocessing,
            &statement,
            BLOCK_TRACE,
            25,
            records,
            pc,
            true,
        )
        .unwrap();
        let expected = online(live);
        assert_eq!(actual.families(), expected.families());
        assert_eq!(actual.port_families(), expected.port_families());
        assert_eq!(actual.port_links(), expected.port_links());
        assert_eq!(
            actual.bigint_arithmetic().unwrap().layout,
            expected.bigint_arithmetic().unwrap().layout
        );
        assert_eq!(actual.families().live_counts(), live);
        assert_eq!(
            actual.bigint_plan().unwrap().committed_bits,
            m_bits + bigint_bits
        );
        let current = actual.family_terminal.unwrap();
        if let Some(cached) = &plan {
            assert!(Arc::ptr_eq(cached, &current));
        }
        plan = Some(current);
    }
}

#[path = "advice_admission_tests/continuations.rs"]
mod continuations;

// keep: (e) every partial field reports its start in the enclosing proof
#[test]
fn advised_stream_reports_absolute_header_offsets() {
    let m = Configuration::RV64I.with(Addon::M);
    for (config, present) in [(Configuration::RV64I, false), (m, false), (m, true)] {
        let row = rows::advice_fixture(config).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (key, statement) = fixture(config, &admission);
        let mut bytes = Vec::new();
        ProofKind::Advised.write(&mut bytes);
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend([0; 32]);
        identity(&statement).write_header(&mut bytes);
        let mut starts = vec![0, 4, 8, 9, 13, 45, 53, bytes.len()];
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let native = bytes.len();
        starts.extend([native, native + 32, native + 33]);
        bytes.extend(row.digest().0);
        bytes.extend([7, 5]);
        let block = bytes.len();
        starts.push(block);
        if present {
            for (name, edited, offset) in malformed_blocks(6) {
                let mut malformed = bytes.clone();
                malformed.extend(edited);
                let result = inspect(&malformed, &key, &statement).map(drop);
                assert!(
                    matches!(
                        &result,
                        Err(BinaryJoltVerifierError::Wire {
                            at,
                            error: ProofDecodeError::ProofShape
                        }) if *at == block + offset
                    ),
                    "{name}, block {block}, offset {offset}: {result:?}"
                );
            }
            starts.extend([block + 1, block + 2, block + 6]);
            bytes.extend([1, 6, 1, 0, 0, 0, 1, 0, 0, 0]);
        } else {
            bytes.push(0);
        }
        starts.push(bytes.len());
        bytes.extend(RAM_START_ADDRESS.to_le_bytes());
        starts.push(bytes.len());
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        starts.push(bytes.len());
        for pair in starts.windows(2) {
            let at = pair[0];
            for cut in at..pair[1] {
                let result = inspect(&bytes[..cut], &key, &statement).map(drop);
                assert!(
                    matches!(&result, Err(BinaryJoltVerifierError::Wire {
                    at: actual, error: ProofDecodeError::Truncated
                }) if *actual == at),
                    "at {at}, cut {cut}: {result:?}"
                );
            }
        }
    }
}
