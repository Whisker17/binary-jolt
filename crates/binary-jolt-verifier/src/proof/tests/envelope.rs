use super::*;
use crate::admission::DescriptorPolicy;
use crate::{
    admission::descriptor::{admission::Admission, rows, DomainError, RegistrationDescriptor},
    advice::{AdviceError, AdvicePolicy},
    bitz::{prepared::IntegerPreparation, proof::IntegerProof},
    format::{FormatError, KeyKind, ProofKind, FORMAT_EPOCH, PREFIX_BYTES},
    join::{
        compose,
        group::{ContextKeys, GroupContext},
        ChunkBytes, ChunkProof, ExecutionStatement, FlatBytes, FlatDecoded, JoinError, NoObserver,
    },
    key::{ProgramKey, ProgramMetadata, StaticProfile},
    proof::execution_header::{advised_payload, RegisteredHeaderLayout},
    statement::{
        check_row_exponent,
        tests::{committed_shape, fixture_bytes, fixture_context},
        IntegerHeader,
    },
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::params::{ParameterSet, TraceContext, TraceOpening},
};
use binary_jolt_arith::Addon;
use binary_jolt_transcript::LaneKeccak;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use core::fmt::Debug;
use jolt_sumcheck::{ClearProof, SumcheckProof};
use jolt_transcript::NoCommitment;

use super::super::allocation_watch;
use crate::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;

type EnvelopeScheme = FixtureScheme<true>;
type EnvelopeReader<'a> = dyn Fn(&[u8]) -> Result<(), BinaryJoltVerifierError> + 'a;
/// An envelope kind and the name of the decode role that reads it.
type EnvelopeRole = (u8, &'static str);

fn envelope_prefix(id: u8) -> Vec<u8> {
    let mut wire = b"BJPF".to_vec();
    wire.extend(FORMAT_EPOCH.to_le_bytes());
    wire.push(id);
    wire
}

fn envelope_statement() -> Statement {
    Statement {
        continuation: None,
        device: JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 32,
            max_output_size: 0,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(8),
        }),
    }
}

fn literal_advised_body() -> Vec<u8> {
    let mut bytes = 1_u32.to_le_bytes().to_vec();
    bytes.extend([0; 32]);
    bytes.extend(8_u64.to_le_bytes());
    bytes.extend([255, 3]);
    bytes.extend([0; 32]);
    bytes.push(0);
    bytes
}

fn assert_decode_error(
    id: impl Debug,
    result: Result<(), BinaryJoltVerifierError>,
    expected: ProofDecodeError,
) {
    assert!(
        matches!(
            &result,
            Err(BinaryJoltVerifierError::ProofDecode(error)
                | BinaryJoltVerifierError::Wire { error, .. }) if *error == expected
        ),
        "kind {id:?}: expected {expected:?}, got {result:?}"
    );
}

fn for_each_envelope(mut check: impl FnMut(u8, Vec<u8>, &EnvelopeReader<'_>)) {
    let mut last = None;
    for_each_envelope_role(false, |(id, _), wire, read| {
        if last.replace(id) != Some(id) {
            check(id, wire, read);
        }
    });
}

/// Runs the envelope readers and optionally checks package admission on the same fixtures.
fn for_each_envelope_role(
    check_horizon: bool,
    mut check: impl FnMut(EnvelopeRole, Vec<u8>, &EnvelopeReader<'_>),
) {
    let statement = envelope_statement();
    let memory = &statement.device.memory_layout;
    let m = Configuration::RV64I.with(Addon::M);
    let bigint = Configuration::RV64I.with(Addon::Xbigint);
    for (id, configuration) in [(2, Configuration::RV64I), (3, m), (4, bigint), (5, m)] {
        let mut fields = rows::fixture(configuration, 2).unwrap().fields().clone();
        fields.statement_caps.chunk_count_max = 1;
        let row = RegistrationDescriptor::from_fields_unchecked(fields);
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let metadata = ProgramMetadata {
            pad_index: None,
            profile: StaticProfile::new(configuration),
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry: StaticGeometry::configured(configuration, 1, 2).unwrap(),
            extent: 1,
            lowest_address: memory.get_lowest_address(),
            image_start: memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
            families: FamilyEntry::of(configuration),
        };
        let mut bytes = envelope_prefix(id);
        bytes.extend(row.digest().0);
        let key = ProgramKey::<EnvelopeScheme>::new_descriptor(
            &(),
            row.digest(),
            [0; 32],
            metadata,
            EmptyWire,
            &admission,
        )
        .unwrap();
        let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
        if id == 5 {
            let checked = CheckedInputs::of_registered_integer_header(
                &preprocessing,
                &statement,
                IntegerHeader {
                    log_T: TraceExponent::literal::<1>(),
                    log_K_ram: 5,
                    native: [0].as_slice().into(),
                    final_pc: RAM_START_ADDRESS,
                    counts: &[0; 13],
                },
                &row,
                IntegerPreparation::Selected(None),
            )
            .unwrap();
            let context = checked.integer_context().unwrap();
            check((id, "staged native prefix"), bytes, &|bytes| {
                let body = crate::admission::descriptor::envelope::read_context_prefix(
                    bytes,
                    &context,
                    ProofKind::StagedNative,
                )?;
                Stream::new(body, bytes.len() - body.len()).finish()
            });
            let mut arithmetic = envelope_prefix(6);
            arithmetic.extend(row.digest().0);
            check((6, "arithmetic"), arithmetic, &|bytes| {
                IntegerProof::decode(bytes, &context)
                    .map(drop)
                    .map_err(BinaryJoltVerifierError::from)
            });
        } else {
            bytes.extend([1, 5, 0]);
            bytes.extend(RAM_START_ADDRESS.to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(8), 0);
            let layout =
                Layout::new_with_configuration(1, 5, memory.get_lowest_address(), configuration)
                    .unwrap();
            let geometry = BitsGeometry {
                log_rows: check_row_exponent(1, &layout).unwrap(),
            };
            let parameters =
                ParameterSet::trace(u8::try_from(row.fields().parameter_set).unwrap()).unwrap();
            let opening = TraceOpening::new(Some(preprocessing.program().metadata().geometry));
            let schedule = TraceContext::for_opening(geometry, parameters, opening)
                .unwrap()
                .into_schedule();
            bytes.resize(bytes.len() + 32 + schedule.commit_samples() * 16, 0);
            if check_horizon {
                assert_package_horizon(&statement, &bytes, &preprocessing);
            }
            let execution = || StreamAdmission::Single(ByteAdmission::Execution);
            let integer = || StreamAdmission::Single(ByteAdmission::Integer);
            type Route = (&'static str, AdvicePolicy, fn() -> StreamAdmission);
            let roles: [Route; 6] = [
                ("single", AdvicePolicy::Forbid, execution),
                ("permitted", AdvicePolicy::Permit, execution),
                ("chunk", AdvicePolicy::Forbid, || {
                    StreamAdmission::Chunk(None)
                }),
                ("inspected", AdvicePolicy::Permit, || {
                    StreamAdmission::Inspect
                }),
                ("integer", AdvicePolicy::Forbid, integer),
                ("integer permitted", AdvicePolicy::Permit, integer),
            ];
            let n = if id == ProofKind::Integer as u8 { 6 } else { 4 };
            for (role, policy, route) in roles.into_iter().take(n) {
                check((id, role), bytes.clone(), &|bytes| {
                    let (header, checked) =
                        admit_request(bytes, &preprocessing, &statement, policy, None, route())?;
                    let mut stream = header.stream();
                    let EmptyWire = EnvelopeScheme::read_stream_commitment(
                        &mut stream,
                        geometry,
                        checked.trace_opening(),
                        header.parameter_set(),
                    )?;
                    stream.finish()
                });
            }
        }
    }
    let mut bytes = envelope_prefix(7);
    bytes.extend(literal_advised_body());
    check((7, "advice"), bytes, &|bytes| {
        let body = advised_payload(bytes, &statement)?;
        Stream::new(body, bytes.len() - body.len()).finish()
    });
}

// keep: (e) a known kind outside the trusted route is rejected before the body
#[test]
fn every_kind_rejects_a_kind_outside_its_trusted_route() {
    for_each_envelope_role(false, |kind, mut wire, read| {
        let unexpected = if kind.0 == 2 { 3 } else { 2 };
        wire[8] = unexpected;
        assert_decode_error(
            kind,
            read(&wire),
            FormatError::DisallowedKind(unexpected).into(),
        );
    });
}

// keep: (e) each route rejects a foreign epoch before allocating
#[test]
fn every_kind_rejects_a_wrong_epoch_before_allocation() {
    for_each_envelope_role(false, |kind, mut wire, read| {
        wire[4] = 37;
        let (result, allocations) = allocation_watch::watch(|| read(&wire));
        assert_decode_error(
            kind,
            result,
            FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: 37,
            }
            .into(),
        );
        assert_eq!(allocations, 0, "kind {kind:?}");
    });
}

// keep: (e) reject an out-of-row trace before reading the RAM exponent or allocating
#[test]
fn registered_trace_ceiling_precedes_allocation() {
    for_each_envelope_role(false, |kind, mut wire, read| {
        if !matches!(kind.0, 2..=4) {
            return;
        }
        wire.truncate(REGISTERED_PREFIX_BYTES + 1);
        wire[REGISTERED_PREFIX_BYTES] = LOG_T_MAX;
        let (result, allocations) = allocation_watch::watch(|| read(&wire));
        assert_decode_error(kind, result, DomainError::Dimension("trace").into());
        assert_eq!(allocations, 0, "kind {kind:?}");
    });
}

// keep: (e) a proof cannot omit bytes from its trusted body grammar
// keep: (e) both flat APIs and root re-admission enforce the registered horizon
#[test]
fn every_kind_rejects_a_truncated_body() {
    for_each_envelope_role(true, |kind, mut wire, read| {
        let result = read(&wire);
        assert!(result.is_ok(), "kind {kind:?}: {result:?}");
        let _last = wire.pop();
        assert_decode_error(kind, read(&wire), ProofDecodeError::Truncated);
    });
}

fn assert_package_horizon(
    statement: &Statement,
    wire: &[u8],
    preprocessing: &VerifierPreprocessing<EnvelopeScheme>,
) {
    let execution = ExecutionStatement {
        statement: statement.clone(),
        n_max: 2,
    };
    let chunks = [ChunkProof {
        statement: statement.clone(),
        proof: wire.to_vec(),
    }];
    let decoded = FlatDecoded::new(preprocessing, &execution, &chunks, &[]);
    let encoded = FlatBytes {
        preprocessing,
        execution: &execution,
        chunks: &[ChunkBytes {
            statement,
            proof: wire,
        }],
        certificates: &[],
        policy: AdvicePolicy::Forbid,
        expected_advice: None,
        expected_halt_pc: None,
    };
    let rejects_horizon = |result: Result<(), JoinError>| {
        assert!(matches!(result, Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::Descriptor(
                DomainError::Resource("execution horizon")))));
    };
    rejects_horizon(compose(decoded, NoObserver));
    rejects_horizon(compose(encoded, NoObserver));
    let context = GroupContext {
        preprocessing,
        execution: &execution,
        chunk_count: 1,
        genesis_log_T: TraceExponent::literal::<1>(),
        genesis_log_ram: 5,
        keys: ContextKeys::Legacy(&[]),
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: None,
    };
    rejects_horizon(context.admit_root_package(false).map(drop));
}

// keep: (a) a repeated bigint Single decode reuses the admitted shape to save allocations
#[test]
fn repeated_single_decode_reuses_admitted_shape() {
    let mut counts = None;
    for_each_envelope(|id, wire, read| {
        if id == ProofKind::Bigint as u8 {
            let (cold, first) = allocation_watch::watch(|| read(&wire));
            let (warm, second) = allocation_watch::watch(|| read(&wire));
            cold.unwrap();
            warm.unwrap();
            counts = Some((first, second));
        }
    });
    let (cold, warm) = counts.unwrap();
    assert!(
        warm < cold,
        "cold allocations: {cold}, warm allocations: {warm}"
    );
}

// keep: (e) a proof cannot carry bytes outside its trusted body grammar
#[test]
fn every_kind_rejects_trailing_bytes() {
    for_each_envelope_role(false, |kind, mut wire, read| {
        let result = read(&wire);
        assert!(result.is_ok(), "kind {kind:?}: {result:?}");
        wire.push(255);
        assert_decode_error(kind, read(&wire), ProofDecodeError::TrailingBytes);
    });
}

// keep: (d) a native payload starts with the trace and RAM exponents
#[test]
fn native_payload_has_no_inner_version_byte() {
    let shape = committed_shape();
    let bytes = fixture_bytes(shape);
    let (_, preprocessing) = fixture_context(shape, Configuration::RV64I);
    let payload = ProofKind::RegisteredNative.read(&bytes).unwrap();
    assert_eq!(
        payload.split_first_chunk::<32>().unwrap().0,
        &preprocessing.descriptor_digest().unwrap().0
    );
    assert_eq!(
        &bytes[REGISTERED_PREFIX_BYTES..REGISTERED_PREFIX_BYTES + 3],
        &[1, 5, 0]
    );
    let trace = TraceExponent::literal::<2>();
    let mut native = vec![trace.get()];
    RegisteredHeaderLayout::for_configuration(Configuration::RV64I.with(Addon::Xkeccak), trace)
        .write(&mut native, 5, &[0, 3], &empty_counts(), RAM_START_ADDRESS)
        .unwrap();
    assert_eq!(native, b"\x02\x05\x01\x02\x04\0\0\0\0\0\0\x80\0\0\0\0");
}

include!("../class_header/envelope_tests.rs");

// keep: (e) refuses ZK verification with an unsupported extension field
#[test]
fn verify_zk_rejects_zero_extension_field() {
    let batch = SpartanLaneBatchSumchecks::for_geometry(1).unwrap();
    let proof = SumcheckProof::<F128, NoCommitment>::Clear(ClearProof::Compressed(
        CompressedSumcheckProof {
            round_polynomials: Vec::new(),
            pow_nonces: Vec::new(),
        },
    ));
    let mut transcript = jolt_transcript::prover_transcript::<LaneKeccak>(&[7; 32], &0u64);
    assert!(matches!(
        batch.verify_zk(&proof, &mut transcript),
        Err(VerifierError::ProtocolAxisUnimplemented {
            axis: "zk",
            pending,
        }) if pending.contains("zero-extension padding")
    ));
}

// keep: (e) rejects incomplete Keccak envelopes and invalid lengths
#[test]
fn keccak_envelope_is_derived_bounded_and_rejects_incomplete_inventory() {
    let (statement, preprocessing) =
        registered_envelope_context::<EmptyWire>(Configuration::RV64I.with(Addon::Xkeccak), 1);
    let trace = TraceExponent::literal::<10>();
    let checked = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        trace,
        5,
        &[0, 10],
        RAM_START_ADDRESS,
    )
    .unwrap();
    let bytes = header_bytes(&checked);
    for prefix in [0, 1, bytes.len() / 2] {
        assert!(inspect(&bytes[..prefix], &preprocessing, &statement).is_err());
    }
    let (header, admitted) = admit(
        &bytes,
        &preprocessing,
        &statement,
        AdvicePolicy::Forbid,
        None,
    )
    .unwrap();
    assert_eq!(header.records(), admitted.records().unwrap());
    assert_eq!(header.records(), checked.records().unwrap());
    assert!(header.records().statement_words().eq([1, 0x2_0002]));
    assert_eq!(admitted.layout(), checked.layout());
    assert!(PortWire::of_checked(&admitted).elements().unwrap() > 0);
    writers::assert_port_cells(&admitted, &preprocessing, &statement, 1);
}

// keep: (b) hosted Keccak rounds cannot change the native bytecode geometry
#[test]
fn native_keccak_stream_uses_program_bytecode_geometry() {
    let (statement, preprocessing) =
        registered_envelope_context::<EmptyWire>(Configuration::RV64I.with(Addon::Xkeccak), 8);
    let trace = TraceExponent::literal::<9>();
    let checked = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        trace,
        5,
        &[0, 10],
        RAM_START_ADDRESS,
    )
    .unwrap();
    let shape = checked.program_shape();
    let hosting = checked.hosting().unwrap();
    let schedule =
        geometry_for_layout(checked.log_T(), checked.layout(), shape.log_image_words()).unwrap();
    let hosted = hosting
        .widths(RoundBatch::Bytecode, &schedule.memory_bytecode)
        .unwrap();
    assert!(hosted.len() > shape.log_K_bytecode());
    let bytes = header_bytes(&checked);
    let (_, admitted) = admit(
        &bytes,
        &preprocessing,
        &statement,
        AdvicePolicy::Forbid,
        None,
    )
    .unwrap();
    assert_eq!(admitted.program_shape(), shape);
    assert_eq!(admitted.layout().log_K_bytecode(), 8);
    assert_eq!(
        admitted
            .hosting()
            .unwrap()
            .widths(RoundBatch::Bytecode, &schedule.memory_bytecode)
            .unwrap(),
        hosted
    );
    assert_eq!(header_bytes(&admitted), bytes);
}

// keep: (e) rejects malformed Keccak nonce encodings
#[test]
fn keccak_native_nonce_inventory_is_canonical_and_fixed_by_shape() {
    let (statement, preprocessing) =
        registered_envelope_context::<EmptyWire>(Configuration::RV64I.with(Addon::Xkeccak), 1);
    let trace = TraceExponent::literal::<10>();
    let checked = CheckedInputs::of_header(
        &preprocessing,
        &statement,
        trace,
        5,
        &[0, 10],
        RAM_START_ADDRESS,
    )
    .unwrap();
    let wire = KeccakWire::with_levels(checked.families(), None)
        .unwrap()
        .unwrap();
    assert_eq!(wire.native_shape.proof_len(), 1238);
    assert_eq!(wire.native_elements(), 1269);
    assert_eq!(wire.nonce_bits.len(), 246);
    let nonce_bytes = wire.nonce_bits.len() * size_of::<u64>();
    let read_nonces = |bytes: &[u8]| -> Result<(), BinaryJoltVerifierError> {
        let mut stream = Stream::new(bytes, 0);
        for &bits in wire.nonce_bits.iter() {
            assert_eq!(stream.nonce(Some(bits))?, Some(0));
        }
        stream.finish()
    };
    for bad in [
        vec![],
        vec![0; 247],
        vec![0x80, 0],
        vec![0x80],
        vec![0; nonce_bytes - 1],
        vec![0; nonce_bytes + size_of::<u64>()],
    ] {
        assert!(read_nonces(&bad).is_err());
    }
    let mut bytes = vec![0; nonce_bytes];
    read_nonces(&bytes).unwrap();
    bytes[..8].copy_from_slice(&wire.nonce_bits[0].nonce_bound().to_le_bytes());
    assert!(matches!(
        read_nonces(&bytes),
        Err(BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::ProofShape
        })
    ));
}

mod router;

// keep: (e) rejects invalid native envelope kinds and overflowing lengths
#[test]
fn native_envelope_rejects_invalid_kinds_and_overflowed_scheme_lengths() {
    let shape = committed_shape();
    let bytes = fixture_bytes(shape);
    let (statement, preprocessing) = fixture_context(shape, Configuration::RV64I);
    assert!(ProofKind::RegisteredNative.read(&bytes).is_ok());
    for kind in [0, 1, u8::MAX] {
        let mut changed = bytes.clone();
        changed[PREFIX_BYTES - 1] = kind;
        assert_decode_error(
            kind,
            inspect(&changed, &preprocessing, &statement).map(drop),
            FormatError::UnknownKind(kind).into(),
        );
    }
    for length in [usize::MAX, usize::MAX - 1, usize::MAX / 2 + 1] {
        assert!(matches!(
            Stream::new(&[], 0).vector(length),
            Err(BinaryJoltVerifierError::Wire {
                at: 0,
                error: ProofDecodeError::Length
            })
        ));
    }
}

// keep: (d) every phase and round owns a fixed-width nonce at its scheduled position
#[test]
fn native_rounds_preserve_nonce_owners_and_zero_tails() {
    use crate::grinding::{FrontEndSite, PlanEntry};
    for shape in [
        committed_shape(),
        ProgramShape::Public { log_K_bytecode: 1 },
    ] {
        let plan = PhaseTable::new(1, 1, 5, shape.log_image_words()).unwrap();
        let mut bytes = Vec::new();
        let mut nonce = 0u64;
        let mut send = |bytes: &mut Vec<u8>, bits: Option<GrindBits>| {
            if bits.is_some() {
                nonce += 1;
                bytes.extend(nonce.to_le_bytes());
            }
        };
        for entry in plan.entries() {
            match *entry {
                PlanEntry::Phase { bits, .. } => send(&mut bytes, bits),
                PlanEntry::Rounds {
                    count,
                    degree,
                    bits,
                    ..
                } => {
                    for _ in 0..count {
                        bytes.resize(bytes.len() + degree * 16, 0);
                        send(&mut bytes, bits);
                    }
                }
            }
        }
        assert_eq!(nonce as usize, plan.nonce_bits().count());
        let read = |bytes: &[u8]| -> Result<_, BinaryJoltVerifierError> {
            let mut stream = Stream::new(bytes, 0);
            let mut received = Vec::new();
            let mut written = Vec::new();
            for entry in plan.entries() {
                match *entry {
                    PlanEntry::Phase { site, bits, .. } => {
                        if let Some(nonce) = stream.nonce(bits)? {
                            received.push((FrontEndSite::Phase(site.unwrap()), nonce));
                            written.extend(u64::from(nonce).to_le_bytes());
                        }
                    }
                    PlanEntry::Rounds {
                        batch,
                        first,
                        count,
                        degree,
                        bits,
                    } => {
                        for index in first..first + count {
                            let (fields, nonce) = stream.round(degree, bits)?;
                            assert_eq!(fields.lanes().len(), degree);
                            assert!(fields.lanes().all(|v| v == 0));
                            written.extend(fields.bytes());
                            if let Some(nonce) = nonce {
                                received.push((FrontEndSite::Round { batch, index }, nonce));
                                written.extend(u64::from(nonce).to_le_bytes());
                            }
                        }
                    }
                }
            }
            stream.finish()?;
            Ok((received, written))
        };
        let (received, written) = read(&bytes).unwrap();
        let expected: Vec<_> = plan
            .nonce_sites()
            .zip(1_u32..)
            .map(|((site, _), nonce)| (site, nonce))
            .collect();
        assert_eq!(received, expected);
        assert_eq!(written, bytes);
        assert!(matches!(
            read(&bytes[..bytes.len() - 1]),
            Err(BinaryJoltVerifierError::Wire {
                error: ProofDecodeError::Truncated,
                ..
            })
        ));
        bytes.push(0);
        assert!(matches!(
            read(&bytes),
            Err(BinaryJoltVerifierError::Wire {
                error: ProofDecodeError::TrailingBytes,
                ..
            })
        ));
    }
}

// keep: (e) a public program and a committed program require different static messages
#[test]
fn program_shape_selects_and_requires_the_static_sections() {
    use crate::grinding::PlanEntry;
    let committed = committed_shape();
    let public = ProgramShape::Public { log_K_bytecode: 1 };
    let read = |bytes: &[u8], shape: ProgramShape| -> Result<(), BinaryJoltVerifierError> {
        let (statement, preprocessing) = fixture_context(shape, Configuration::RV64I);
        let (header, checked) = admit(
            bytes,
            &preprocessing,
            &statement,
            AdvicePolicy::Forbid,
            None,
        )?;
        let mut stream = header.stream();
        let schedule =
            geometry_for_layout(checked.log_T(), checked.layout(), shape.log_image_words())?;
        assert_eq!(
            schedule.memory_image.is_some(),
            checked.static_geometry().is_some()
        );
        assert_eq!(
            checked.trace_opening(),
            TraceOpening::new(checked.static_geometry())
        );
        if let Some(image) = schedule.memory_image {
            assert_eq!(stream.values::<1>()?, [F128::default()]);
            let mut widths = Vec::new();
            for entry in PhaseTable::for_checked(&checked)?.entries() {
                if let PlanEntry::Rounds {
                    batch: RoundBatch::Image,
                    count,
                    degree,
                    bits,
                    ..
                } = *entry
                {
                    for _ in 0..count {
                        widths.push(degree);
                        let (coefficients, nonce) = stream.round(degree, bits)?;
                        assert_eq!(coefficients.lanes().len(), degree);
                        assert_eq!(nonce, bits.map(|_| 0));
                    }
                }
            }
            assert_eq!(widths, Hosting::native().widths(RoundBatch::Image, &image)?);
            assert_eq!(stream.vector(StaticColumns::ELEMENTS)?.len(), 256);
        }
        if checked.static_geometry().is_some() {
            assert_eq!(stream.vector(StaticColumns::ELEMENTS)?.len(), 256);
        }
        stream.finish()
    };
    let mut committed_bytes = fixture_bytes(committed);
    let public_bytes = fixture_bytes(public);
    let static_bytes = (1 + 2 * 2 + 256 + 256) * 16 + 2 * 8;
    committed_bytes.resize(committed_bytes.len() + static_bytes, 0);
    read(&public_bytes, public).unwrap();
    read(&committed_bytes, committed).unwrap();
    for (mut bytes, expected, shape) in [
        (public_bytes.clone(), &committed_bytes, committed),
        (committed_bytes.clone(), &public_bytes, public),
    ] {
        bytes[..REGISTERED_PREFIX_BYTES].copy_from_slice(&expected[..REGISTERED_PREFIX_BYTES]);
        assert!(read(&bytes, shape).is_err());
    }
    for strip in [16, 256 * 16, (1 + 2 * 2 + 256) * 16 + 2 * 8] {
        assert!(matches!(
            read(&committed_bytes[..committed_bytes.len() - strip], committed),
            Err(BinaryJoltVerifierError::Wire {
                error: ProofDecodeError::Truncated,
                ..
            })
        ));
    }
}

// keep: (e) a partial first commitment fails at the start of the body
#[test]
fn native_rejects_a_truncated_commitment_at_its_offset() {
    let shape = committed_shape();
    let (statement, preprocessing) = fixture_context(shape, Configuration::RV64I);
    let mut bytes = fixture_bytes(shape);
    let at = bytes.len();
    for _ in 0..32 {
        let request = VerifyRequest::bytes(
            &preprocessing,
            &statement,
            &bytes,
            ByteAdmission::Execution,
            Single::default(),
        );
        assert!(matches!(
            verify(request),
            Err(BinaryJoltVerifierError::Wire {
                at: offset,
                error: ProofDecodeError::Truncated
            }) if offset == at
        ));
        bytes.push(0);
    }
}

// keep: (e) rejects pre-epoch integer proof wire formats before reading family data
#[test]
fn retired_integer_proof_prefix_is_not_admitted() {
    let (statement, preprocessing) =
        registered_envelope_context::<EmptyWire>(Configuration::RV64I.with(Addon::M), 1);
    for old_marker in [4, 5] {
        assert_decode_error(
            old_marker,
            inspect(&[old_marker, 1, 0, 0], &preprocessing, &statement).map(drop),
            FormatError::WrongMagic.into(),
        );
    }
}

// keep: (e) rejects foreign native proofs before inspecting the first commitment
#[test]
fn native_cross_epoch_precedes_commitment() {
    let shape = committed_shape();
    let current = fixture_bytes(shape);
    let (statement, preprocessing) = fixture_context(shape, Configuration::RV64I);
    let decode = |bytes: &[u8]| inspect(bytes, &preprocessing, &statement).map(drop);
    decode(&current).unwrap();
    for end in 0..PREFIX_BYTES {
        assert!(matches!(
            decode(&current[..end]),
            Err(BinaryJoltVerifierError::Wire {
                at,
                error: ProofDecodeError::Truncated
            }) if at == end / 4 * 4
        ));
    }
    let received = FORMAT_EPOCH ^ 0x0100_0000;
    let mut foreign = current[..REGISTERED_PREFIX_BYTES + 3 + std::mem::size_of::<u64>()].to_vec();
    foreign[4..8].copy_from_slice(&received.to_le_bytes());
    foreign.extend(u64::MAX.to_le_bytes());
    assert_decode_error(
        2,
        decode(&foreign),
        FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received,
        }
        .into(),
    );
    let archived = include_bytes!("../../../tests/fixtures/pre-epoch-proof.bin");
    assert_decode_error(2, decode(archived), FormatError::WrongMagic.into());
    let mut key = Vec::new();
    KeyKind::Registered.write(&mut key);
    assert_decode_error(2, decode(&key), FormatError::WrongMagic.into());
    let mut arithmetic = Vec::new();
    ProofKind::Arithmetic.write(&mut arithmetic);
    assert_decode_error(
        2,
        decode(&arithmetic),
        FormatError::DisallowedKind(ProofKind::Arithmetic as u8).into(),
    );
}

// keep: (d) a generated recipe with empty straddle families preserves bytes and omits Link
#[test]
#[cfg(feature = "test-utils")]
fn generated_bare_m_and_zicclsm_stream_round_trip() {
    use crate::grinding::{FrontEndSite, PhaseSite};

    type SplitScheme = FixtureScheme<true, WhirCommitment>;

    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
    let (statement, preprocessing) =
        registered_envelope_context::<WhirCommitment>(configuration, 1);
    let row = rows::fixture(configuration, 2).unwrap();
    let exponents = vec![0; configuration.families().count()];
    let admit = |preparation| {
        CheckedInputs::of_registered_integer_header(
            &preprocessing,
            &statement,
            IntegerHeader {
                log_T: TraceExponent::literal::<10>(),
                log_K_ram: 6,
                native: exponents.as_slice().into(),
                final_pc: RAM_START_ADDRESS,
                counts: &[0; 13],
            },
            &row,
            preparation,
        )
        .unwrap()
    };
    let online = admit(IntegerPreparation::Plan);
    let generated = admit(IntegerPreparation::Generated {
        arithmetic: None,
        hosting: online.hosting().unwrap().round_geometry(),
    });
    let table = PhaseTable::for_checked(&online).unwrap();
    assert!(!table
        .nonce_sites()
        .any(|(site, _)| site == FrontEndSite::Phase(PhaseSite::Link)));
    let geometry = BitsGeometry {
        log_rows: online.families().placement().log_rows(),
    };
    let parameters =
        ParameterSet::trace(u8::try_from(row.fields().parameter_set).unwrap()).unwrap();
    let schedule = TraceContext::for_opening(geometry, parameters, online.trace_opening())
        .unwrap()
        .into_schedule();
    let commitment = WhirCommitment {
        parameters,
        root: [0x19; 32],
        samples: (1..=schedule.commit_samples())
            .map(|i| F128::from_raw(i as u128))
            .collect(),
    };
    let encode = |checked: &CheckedInputs<'_, SplitScheme>, commitment: &WhirCommitment| {
        let mut bytes = header_bytes(checked);
        commitment.send_commitment(|root, samples| {
            bytes.extend_from_slice(root);
            bytes.extend(samples.iter().flat_map(|v| v.to_raw().to_le_bytes()));
        });
        bytes
    };
    let wire = encode(&generated, &commitment);
    assert_eq!(wire, encode(&online, &commitment));
    let admitted = admit_integer(
        &wire,
        &preprocessing,
        &statement,
        AdvicePolicy::Forbid,
        None,
    )
    .unwrap();
    assert_eq!(admitted.layout(), online.layout());
    assert_eq!(
        PhaseTable::for_checked(admitted.checked())
            .unwrap()
            .phase_sites(),
        table.phase_sites()
    );
    let mut stream = admitted.header().stream();
    let actual = SplitScheme::read_stream_commitment(
        &mut stream,
        geometry,
        admitted.checked().trace_opening(),
        admitted.header().parameter_set(),
    )
    .unwrap();
    stream.finish().unwrap();
    assert_eq!(actual, commitment);
    assert_eq!(encode(admitted.checked(), &actual), wire);
}
