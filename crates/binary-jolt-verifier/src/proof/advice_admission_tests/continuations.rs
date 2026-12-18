use super::*;

// keep: (b) a typed scoped hit repeats no placement search and reports the final state before the counts
#[test]
fn scoped_typed_hit_skips_placement_and_keeps_error_order() {
    let (preprocessing, statement, row) = pinned_block_middle();
    let pc_in = statement.continuation.as_ref().unwrap().pc_in();
    let admit = |final_pc, header: BigintHeader| {
        let integer = IntegerHeader {
            log_T: BLOCK_TRACE,
            log_K_ram: 25,
            native: [0, 0, 16, 0, 0, 0, 16, 17].as_slice().into(),
            final_pc,
            counts: &header.integer_counts,
        };
        CheckedInputs::of_typed_bigint_header(
            &preprocessing,
            &statement,
            &integer,
            &row,
            header,
            true,
        )
    };
    let mut excess = BLOCK_MIDDLE_COUNTS;
    excess.counts[0] = u64::MAX;
    let work = WorkScope::new();
    for hit in [false, true] {
        let before = work.retained_layout_searches();
        assert!(matches!(
            admit(pc_in + 4, excess),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
        ));
        assert!(matches!(
            admit(pc_in, excess),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations
            ))
        ));
        assert!(admit(pc_in, BLOCK_MIDDLE_COUNTS).is_ok());
        assert_eq!(work.retained_layout_searches() == before, hit);
    }
}

fn block_execution(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    genesis: &Statement,
    row: &RegistrationDescriptor,
) -> CheckedAdvisedExecution {
    let pc = preprocessing.program().metadata().entry_pc;
    let checked = CheckedInputs::of_statement(preprocessing, genesis, BLOCK_TRACE, 25, pc).unwrap();
    let parameter_set = u8::try_from(row.fields().parameter_set).unwrap();
    CheckedAdvisedExecution::continuation(&checked, row, 8, parameter_set, identity(genesis))
        .unwrap()
}

// keep: (e) neither cached nor new shapes can read a commitment until the whole header fits
#[test]
fn scoped_continuation_rejects_truncated_headers_before_geometry() {
    let (preprocessing, statement, row) = pinned_block_middle();
    let genesis = Statement {
        continuation: None,
        ..statement.clone()
    };
    let common = block_execution(&preprocessing, &genesis, &row);
    for ram in [25, 26] {
        let packet = block_packet(&statement, &row, ram, *common.digest());
        // A complete header enters geometry once, then places Bigint only on a cache miss.
        let full = packet.len();
        for (cut, geometry) in [(full - 1, 0), (full, 2), (full - 1, 0), (full, 1)] {
            let (result, probe) = header_probe::observe(|| {
                verify(VerifyRequest::chunk_bytes(
                    &preprocessing,
                    &statement,
                    &packet[..cut],
                    Chunk(Some(&common)),
                ))
            });
            let error = result.err().unwrap();
            assert!(
                matches!(&error, BinaryJoltVerifierError::Wire {
                    at, error: ProofDecodeError::Truncated
                } if *at <= cut && (*at == full) == (cut == full)),
                "RAM exponent {ram}, cut {cut}: {error:?}"
            );
            assert_eq!(probe.count_geometry, geometry);
            assert_eq!(probe.scheme, usize::from(cut == full));
        }
    }
}

// keep: (e) rejects missing required advice before native parsing
#[test]
fn continuation_advice_row_requires_current_advice_before_body_parsing() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(row.fields().configuration, &admission);
        let mut bare = Vec::new();
        ProofKind::Integer.write(&mut bare);
        bare.extend_from_slice(&row.digest().0);
        assert!(matches!(
            execution(&bare, &preprocessing, &statement, Single::default()),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Format(FormatError::DisallowedKind(3))
            ))
        ));
        assert!(matches!(
            admit_integer(&bare, &preprocessing, &statement, Single::default().0, None),
            Err(BinaryJoltVerifierError::Advice(AdviceError::Required))
        ));
        for policy in [
            AdvicePolicy::Forbid,
            AdvicePolicy::Permit,
            AdvicePolicy::Require,
        ] {
            assert!(matches!(
                execution(&bare, &preprocessing, &statement, Single(policy)),
                Err(BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::Format(FormatError::DisallowedKind(3))
                ))
            ));
        }
        let wrapped = frame(&statement, &[0; 31], [0; 32]);
        assert!(matches!(
            execution(
                &wrapped,
                &preprocessing,
                &statement,
                Single(AdvicePolicy::Permit)
            ),
            Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated }) if at == wrapped.len() - 31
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
                    chunks: &[ChunkBytes { statement: &execution.statement, proof: &bare }],
                    certificates: &[],
                    policy: AdvicePolicy::Permit,
                    expected_advice: None,
                    expected_halt_pc: None,
                },
                NoObserver,
            ),
            Err(JoinError::Chunk { chunk: 0, source })
                if matches!(*source, BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                    FormatError::DisallowedKind(3)
                )))
        ));
    };
}

// keep: (e) rejects foreign epochs before reading any advice fields
#[test]
fn cross_epoch_advice_rejects_foreign_outer_header() {
    let (preprocessing, statement) = fixture(
        Configuration::RV64I,
        &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed),
    );
    let current = frame(&statement, &[5], [0; 32]);
    assert_eq!(advised_payload(&current, &statement).unwrap(), &[5]);
    let received = FORMAT_EPOCH ^ (1 << 24);
    let mut old_outer = current[..PREFIX_BYTES].to_vec();
    old_outer[4..8].copy_from_slice(&received.to_le_bytes());
    assert!(matches!(
        execution(
            &old_outer,
            &preprocessing,
            &statement,
            Single(AdvicePolicy::Permit),
        ),
        Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::WrongEpoch { expected: FORMAT_EPOCH, received: actual }
        ))) if actual == received
    ));
}

// keep: (e) rejects foreign integer proof objects before their counts or stages
#[test]
fn cross_epoch_integer_and_staged_halves_reject_before_the_body() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::advice_fixture(configuration).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(configuration, &admission);
        let checked = CheckedInputs::of_registered_integer_header(
            &preprocessing,
            &statement,
            IntegerHeader {
                log_T: TraceExponent::literal::<7>(),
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
        use crate::admission::descriptor::envelope::{read_context_prefix, read_prefix};
        let received = FORMAT_EPOCH ^ (1 << 24);
        let header = |kind: ProofKind, epoch: u32| {
            let mut bytes = Vec::new();
            kind.write(&mut bytes);
            bytes[4..8].copy_from_slice(&epoch.to_le_bytes());
            bytes.extend(row.digest().0);
            bytes
        };
        let error = ProofDecodeError::Format(FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received,
        });
        assert!(matches!(
            admit_integer(&header(ProofKind::Integer, received), &preprocessing, &statement, Single::default().0, None),
            Err(BinaryJoltVerifierError::ProofDecode(actual)) if actual == error
        ));
        let native = header(ProofKind::StagedNative, received);
        assert!(matches!(
            read_context_prefix(&native, &context, ProofKind::StagedNative),
            Err(actual) if actual == error
        ));
        assert!(matches!(
            read_prefix(&native, context.families().registration_digest(), ProofKind::StagedNative),
            Err(actual) if actual == error
        ));
        assert_eq!(
            IntegerProof::decode(&header(ProofKind::Arithmetic, received), &context),
            Err(error)
        );
        assert!(
            IntegerProof::decode(&header(ProofKind::Arithmetic, FORMAT_EPOCH), &context).is_ok()
        );
    };
}

// keep: (e) rejects an Xbigint proof from a foreign epoch before reading its counts
#[test]
fn cross_epoch_bigint_rejects_before_the_counts() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let row = rows::fixture(configuration, 2).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(configuration, &admission);
        let mut bytes = Vec::new();
        ProofKind::Bigint.write(&mut bytes);
        bytes.extend(row.digest().0);
        assert!(matches!(
            execution(&bytes, &preprocessing, &statement, Single::default()),
            Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated }) if at == bytes.len()
        ));
        let received = FORMAT_EPOCH ^ (1 << 24);
        bytes[4..8].copy_from_slice(&received.to_le_bytes());
        assert!(matches!(
            execution(&bytes, &preprocessing, &statement, Single::default()),
            Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                FormatError::WrongEpoch { expected: FORMAT_EPOCH, received: actual }
            ))) if actual == received
        ));
    };
}

// keep: (e) rejects missing advice for the exact registered key
#[test]
fn continuation_advice_requirement_uses_exact_key_identity() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::advice_fixture(configuration).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (ordinary, _) = fixture(configuration, &admission);
        ordinary.check_advice_profile(false).unwrap();
        ordinary.check_advice_profile(true).unwrap();
    };
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (advised, _) = {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        fixture(row.fields().configuration, &admission)
    };
    assert!(matches!(
        advised.check_advice_profile(false),
        Err(AdviceError::Required)
    ));
    advised.check_advice_profile(true).unwrap();
}

// keep: (e) rejects bare decoding for an advised descriptor
#[test]
fn continuation_advice_row_rejects_bare_integer_context_before_payload() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, statement) = fixture(row.fields().configuration, &admission);
        let mut bare_integer = Vec::new();
        ProofKind::Integer.write(&mut bare_integer);
        bare_integer.extend(row.digest().0);
        for epoch in [FORMAT_EPOCH, FORMAT_EPOCH ^ (1 << 24)] {
            bare_integer[4..8].copy_from_slice(&epoch.to_le_bytes());
            let admitted = admit_integer(
                &bare_integer,
                &preprocessing,
                &statement,
                Single::default().0,
                None,
            )
            .err()
            .unwrap();
            let mut began_verification = false;
            let verified = verify(
                VerifyRequest::bytes(
                    &preprocessing,
                    &statement,
                    &bare_integer,
                    ByteAdmission::Integer,
                    Single::default(),
                )
                .on_decoded(|| began_verification = true),
            )
            .unwrap_err();
            assert!(!began_verification);
            for error in [admitted, verified] {
                if epoch == FORMAT_EPOCH {
                    assert!(matches!(
                        error,
                        BinaryJoltVerifierError::Advice(AdviceError::Required)
                    ));
                } else {
                    assert!(matches!(error, BinaryJoltVerifierError::ProofDecode(
                        ProofDecodeError::Format(FormatError::WrongEpoch { expected: FORMAT_EPOCH, received })
                    ) if received == epoch));
                }
            }
        }
        let checked = CheckedInputs::of_registered_integer_header(
            &preprocessing,
            &statement,
            IntegerHeader {
                log_T: TraceExponent::literal::<7>(),
                log_K_ram: 6,
                native: vec![0; row.fields().configuration.family_slots().count()]
                    .as_slice()
                    .into(),
                final_pc: RAM_START_ADDRESS,
                counts: &[0; 13],
            },
            &row,
            IntegerPreparation::Selected(None),
        )
        .unwrap();
        let context = checked.integer_context().unwrap();
        assert_eq!(context.families().registration_digest(), Some(row.digest()));
        let mut bare = Vec::new();
        ProofKind::StagedNative.write(&mut bare);
        bare.extend(row.digest().0);
        assert!(matches!(
            admit_integer(&bare, &preprocessing, &statement, AdvicePolicy::Permit, None),
            Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                FormatError::DisallowedKind(kind)
            ))) if kind == ProofKind::StagedNative as u8
        ));
    };
}

// keep: (e) rejects bigint advised chunks without a matching registration
#[test]
fn bigint_advised_continuation_rejects_other_configuration() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let row = rows::fixture(configuration, 2).unwrap();
    {
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let (preprocessing, mut statement) = fixture(configuration, &admission);
        assert!(crate::advice::scoped_row(&preprocessing, &statement).is_ok());
        statement.continuation = Some(Continuation::First {
            pc_in: RAM_START_ADDRESS,
            t_c: 1,
            pc_out: RAM_START_ADDRESS,
            r_out: vec![0; configuration.register_count()],
            snapshot_out: SnapshotIdentity::new(6, [0; 32], None).unwrap(),
        });
        assert!(matches!(
            crate::advice::scoped_row(&preprocessing, &statement),
            Err(AdviceError::Admission)
        ));
    };
}

// keep: (e) every admission and verification role rejects a malformed prefix identically
#[test]
fn every_stream_role_rejects_a_malformed_prefix_identically() {
    use crate::bitz::piop::RecordCounts;
    use crate::statement::PinnedIntegerRecipe;

    let (preprocessing, statement, row) = pinned_block_middle();
    let genesis = Statement {
        continuation: None,
        ..statement.clone()
    };
    let common = block_execution(&preprocessing, &genesis, &row);
    let exponents = vec![0; row.fields().configuration.family_slots().count()];
    let recipe = || {
        let shape = PinnedIntegerShape {
            key: [0; 32],
            descriptor: row.digest().0,
            version: 0,
            log_T: BLOCK_TRACE.get(),
            log_K_ram: 25,
            family_exponents: &exponents,
            counts: RecordCounts::default(),
            bigint: None,
            rounded_shared_log_records: None,
        };
        PinnedIntegerRecipe::from_image(shape, None, None).unwrap()
    };
    let (pre, single, chunk) = (&preprocessing, &genesis, &statement);
    let common = &common;
    macro_rules! front {
        (|$b:ident| $request:expr) => {
            (stringify!($request), &|$b| verify($request).map(drop))
        };
    }
    macro_rules! integer {
        ($policy:expr, $recipe:expr) => {
            (stringify!(($policy, $recipe)), &|b| {
                admit_integer(b, pre, single, $policy, $recipe).map(drop)
            })
        };
    }
    type Read<'a> = dyn Fn(&[u8]) -> Result<(), BinaryJoltVerifierError> + 'a;
    let roles: &[(&str, &Read<'_>)] = &[
        ("inspect", &|b| inspect(b, pre, single).map(drop)),
        ("advised payload", &|b| advised_payload(b, single).map(drop)),
        ("advised single", &|b| {
            crate::proof::advised_single_header(b, pre, single).map(drop)
        }),
        ("chunk header", &|b| {
            admit(b, pre, chunk, AdvicePolicy::Require, Some(common)).map(drop)
        }),
        ("registered prefix", &|b| {
            check_registered_execution_prefix_for(
                b,
                (Role::Middle, 5),
                &chunk.device.memory_layout,
                row.fields().configuration,
                row.digest(),
                AdvicePolicy::Require,
            )
            .map(drop)
        }),
        integer!(AdvicePolicy::Forbid, None),
        integer!(AdvicePolicy::Permit, None),
        integer!(AdvicePolicy::Require, None),
        integer!(AdvicePolicy::Forbid, Some(recipe())),
        front!(|b| VerifyRequest::bytes(
            pre,
            single,
            b,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Forbid)
        )),
        front!(|b| VerifyRequest::bytes(
            pre,
            single,
            b,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Permit)
        )),
        front!(|b| VerifyRequest::bytes(
            pre,
            single,
            b,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require)
        )),
        front!(|b| VerifyRequest::bytes(pre, single, b, ByteAdmission::Integer, Single::default())),
        front!(|b| VerifyRequest::bytes(
            pre,
            single,
            b,
            ByteAdmission::PinnedInteger(recipe()),
            Single::default()
        )),
        front!(|b| VerifyRequest::chunk_bytes(pre, single, b, Chunk(None))),
        front!(|b| VerifyRequest::chunk_bytes(pre, chunk, b, Chunk(Some(common)))),
        front!(|b| VerifyRequest::chunk_bytes(pre, single, b, Chunk(Some(common)))),
        front!(|b| VerifyRequest::required_bytes(pre, single, b)),
        front!(|b| VerifyRequest::pinned_chunk(pre, chunk, b, recipe(), common)),
        front!(|b| VerifyRequest::pinned_chunk(pre, single, b, recipe(), common)),
    ];
    let mut prefix = Vec::new();
    ProofKind::Advised.write(&mut prefix);
    let mut magic = prefix.clone();
    magic[0] ^= 1;
    let mut epoch = prefix.clone();
    epoch[4] ^= 0x40;
    let mut kind = prefix.clone();
    kind[PREFIX_BYTES - 1] = 0xee;
    let foreign = FormatError::WrongEpoch {
        expected: FORMAT_EPOCH,
        received: FORMAT_EPOCH ^ 0x40,
    };
    for (case, bytes, expected) in [
        ("empty", &[][..], FormatError::Truncated),
        (
            "short prefix",
            &prefix[..PREFIX_BYTES - 1],
            FormatError::Truncated,
        ),
        ("magic", &magic[..], FormatError::WrongMagic),
        ("epoch", &epoch[..], foreign),
        ("kind", &kind[..], FormatError::UnknownKind(0xee)),
    ] {
        for (role, read) in roles {
            let error = read(bytes).unwrap_err();
            let correct = if expected == FormatError::Truncated {
                let offset = if bytes.is_empty() { 0 } else { 8 };
                matches!(&error, BinaryJoltVerifierError::Wire {
                    at, error: ProofDecodeError::Truncated,
                } if *at == offset)
            } else {
                matches!(&error, BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::Format(format)
                ) if *format == expected)
            };
            assert!(correct, "{case}, {role}: {error:?}");
        }
    }
    assert!(matches!(
        verify(VerifyRequest::pinned_chunk(
            pre,
            single,
            &prefix,
            recipe(),
            common
        )),
        Err(BinaryJoltVerifierError::Descriptor(DomainError::Context(
            "advised continuation registration"
        )))
    ));
}
