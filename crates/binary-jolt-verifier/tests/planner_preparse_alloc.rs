#[path = "support/allocation_watch.rs"]
mod allocation_watch;

use allocation_watch::watch;
use binary_jolt_arith::{Bytecode, Configuration, Layout as BytecodeLayout};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::join::{compose, FlatBytes, NoObserver};
use binary_jolt_verifier::{
    admission::{
        descriptor::{DomainError, RegistrationDescriptor, SCHEMA_VERSION},
        wire_bound::OpeningWireBound,
    },
    advice::AdvicePolicy,
    commitment::BitsGeometry,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, FORMAT_EPOCH},
    join::{ChunkBytes, ExecutionStatement, JoinError},
    preprocessing::VerifierPreprocessing,
    program::PublicProgram,
    proof::inspect,
    statement::Statement,
    whir::{
        params::{ParameterSet, Schedule},
        WhirBits,
    },
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

// keep: (e) malformed openings fail before allocating
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the frozen schedule and small allocation count must be valid"
)]
fn failing_opening_preparse_allocates_nothing() {
    for rows in [20, 27] {
        let schedule = Schedule::public_trace(
            BitsGeometry { log_rows: rows },
            ParameterSet::new(1).unwrap(),
        )
        .unwrap();
        let bound = OpeningWireBound::for_schedule(&schedule).unwrap();
        // Zero count words cannot consume this maximum-sized message: the real
        // first pass reaches an encoding/trailing-byte error, within its cap.
        let bytes = vec![0; usize::try_from(bound.bytes).unwrap()];
        let (result, allocations) = watch(|| bound.check_encoding(&bytes, &schedule));
        assert!(result.is_err());
        assert_eq!(allocations, 0);
    }
}

// keep: (e) foreign epoch fails before the descriptor or proof can allocate from its wire body
#[test]
fn cross_epoch_preparse_allocates_nothing() {
    let received = FORMAT_EPOCH ^ 0x0102_0304;
    let epoch = FormatError::WrongEpoch {
        expected: FORMAT_EPOCH,
        received,
    };

    let mut descriptor = Vec::from(SCHEMA_VERSION.to_le_bytes());
    descriptor.extend(received.to_le_bytes());
    descriptor.extend([u8::MAX; 128]);
    let (result, allocations) = watch(|| RegistrationDescriptor::decode(&descriptor));
    assert_eq!(result.err(), Some(DomainError::Format(epoch)));
    assert_eq!(allocations, 0);

    let (preprocessing, execution) = join_inputs(Configuration::RV64I, 32);
    let mut proof = Vec::new();
    ProofKind::RegisteredNative.write(&mut proof);
    proof[4..8].copy_from_slice(&received.to_le_bytes());
    proof.extend(preprocessing.admission().selected_row().digest().0);
    proof.extend([8, 5]);
    proof.extend(0_u64.to_le_bytes());
    proof.extend(u64::MAX.to_le_bytes());
    let (result, allocations) = watch(|| inspect(&proof, &preprocessing, &execution.statement));
    assert!(
        matches!(result, Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(error))) if error == epoch)
    );
    assert_eq!(allocations, 0);
}

#[expect(clippy::unwrap_used, reason = "the fixed program and layout are valid")]
fn join_inputs(
    configuration: Configuration,
    advice_bytes: u64,
) -> (VerifierPreprocessing<WhirBits>, ExecutionStatement) {
    let device = JoltDevice::new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: advice_bytes,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let pc = RAM_START_ADDRESS;
    let halt = decode_instruction(0x6f, pc, false, RV64IMAC_JOLT).unwrap();
    let layout = BytecodeLayout::new_with_configuration(
        2,
        configuration.min_log_ram(),
        device.memory_layout.get_lowest_address(),
        configuration,
    )
    .unwrap();
    let bytecode = Bytecode::preprocess(&[halt], &layout).unwrap();
    let image_start = device.memory_layout.remapped_word_address(pc).unwrap();
    let program =
        PublicProgram::new(&bytecode, vec![(image_start, 0x6f)], bytecode.pc_base()).unwrap();
    let execution = ExecutionStatement {
        statement: Statement {
            device,
            continuation: None,
        },
        n_max: 2,
    };
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let preprocessing = VerifierPreprocessing::public(program, (), &admission)
        .with_descriptor(row.digest())
        .unwrap();
    (preprocessing, execution)
}

// keep: (e) an oversized native record count must fail before allocating storage
#[test]
fn borrowed_native_join_checks_length_before_allocating() {
    let (preprocessing, execution) = join_inputs(Configuration::RV64I, 32);
    let mut proof = Vec::new();
    ProofKind::RegisteredNative.write(&mut proof);
    proof.extend(preprocessing.admission().selected_row().digest().0);
    proof.extend([1, 5]);
    let count_offset = proof.len();
    proof.push(u8::MAX);
    let (result, allocations) = watch(|| {
        compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution: &execution,
                chunks: &[ChunkBytes {
                    statement: &execution.statement,
                    proof: &proof,
                }],
                certificates: &[],
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    });
    assert!(matches!(result, Err(JoinError::Chunk { chunk: 0, source })
        if matches!(*source, BinaryJoltVerifierError::Wire {
            at, error: ProofDecodeError::ProofShape
        } if at == count_offset)
    ));
    assert_eq!(allocations, 1, "only the boxed chunk error may allocate");
}

// keep: (e) checks every chunk's epoch before interpreting an earlier proof body
#[test]
fn cross_epoch_join_checks_the_entire_package_before_reading_bodies() {
    let (preprocessing, execution) = join_inputs(Configuration::RV64I, 32);
    let mut incomplete = Vec::new();
    ProofKind::RegisteredNative.write(&mut incomplete);
    let received = FORMAT_EPOCH ^ 0x0102_0304;
    let mut foreign = incomplete.clone();
    foreign[4..8].copy_from_slice(&received.to_le_bytes());
    let scan = |proof| {
        compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution: &execution,
                chunks: &[
                    ChunkBytes {
                        statement: &execution.statement,
                        proof: &incomplete,
                    },
                    ChunkBytes {
                        statement: &execution.statement,
                        proof,
                    },
                ],
                certificates: &[&[]],
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    };
    assert!(matches!(
        scan(&incomplete),
        Err(JoinError::Chunk { chunk: 0, .. })
    ));
    let (result, allocations) = watch(|| scan(&foreign));
    assert!(matches!(result, Err(JoinError::Chunk { chunk: 1, source })
        if matches!(*source, BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::WrongEpoch { expected: FORMAT_EPOCH, received: actual },
        )) if actual == received)
    ));
    assert_eq!(allocations, 1, "only the boxed chunk error may allocate");
}

// keep: (e) hostile advice lengths and record counts cannot allocate child storage
#[cfg(feature = "test-utils")]
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the scoped RV64M registration and key are valid"
)]
fn registered_advice_join_checks_child_length_before_allocating() {
    use binary_jolt_arith::{Addon, TraceExponent};
    use binary_jolt_verifier::{
        advice::{AdviceError, AdviceIdentity, AdviceRegion, CheckedAdvisedExecution},
        commitment::BitsWire,
        key::ProgramKey,
        proof::header_probe,
        statement::CheckedInputs,
        whir::wire::WhirCommitment,
    };
    use jolt_field::{Zero, F128};
    use jolt_program::preprocess::compute_max_ram_k;
    let configuration = Configuration::RV64I.with(Addon::M);
    let advice_bytes = 32 << 20;
    let (public, mut execution) = join_inputs(configuration, advice_bytes);
    let program = public.program().public().unwrap();
    execution.n_max = 1;
    let row = rows::advice_fixture(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let key = ProgramKey::<WhirBits>::new_descriptor(
        &(),
        row.digest(),
        *program.program_digest(),
        program.metadata().clone(),
        WhirCommitment {
            parameters: ParameterSet::new(1).unwrap(),
            root: [0; 32],
            samples: vec![],
        },
        &admission,
    )
    .unwrap();
    let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
    let layout = &execution.statement.device.memory_layout;
    let statement = &execution.statement;
    let scan = |execution: &ExecutionStatement, proof: &[u8]| {
        compose(
            FlatBytes {
                preprocessing: &preprocessing,
                execution,
                chunks: &[ChunkBytes { statement, proof }],
                certificates: &[],
                policy: AdvicePolicy::Permit,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    };
    let log_ram = u8::try_from(compute_max_ram_k(layout).unwrap().ilog2()).unwrap();
    let trace = TraceExponent::literal::<1>();
    let checked =
        CheckedInputs::of_advised_genesis(&preprocessing, statement, trace, log_ram).unwrap();
    let set = u8::try_from(row.fields().parameter_set).unwrap();
    for length in [8, advice_bytes] {
        let region = AdviceRegion::new(layout, length).unwrap();
        let samples = region.schedule().unwrap().commit_samples();
        assert_eq!(samples > 0, length == advice_bytes);
        let identity = AdviceIdentity::new(
            region,
            WhirCommitment {
                parameters: region.parameters().unwrap(),
                root: [0; 32],
                samples: vec![F128::zero(); samples],
            },
        )
        .unwrap();
        let common = CheckedAdvisedExecution::single(&checked, 1, set, identity).unwrap();
        let mut bytes = Vec::new();
        ProofKind::Advised.write(&mut bytes);
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend_from_slice(common.digest());
        let mut oversized = bytes.clone();
        oversized.extend(u64::MAX.to_le_bytes());
        let (result, allocations) = watch(|| scan(&execution, &oversized));
        assert!(matches!(result, Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::Advice(AdviceError::Region))));
        assert_eq!(allocations, 1, "only the boxed chunk error may allocate");

        bytes.extend(region.byte_length().to_le_bytes());
        let commitment = bytes.len();
        common.identity().commitment().write(&mut bytes);
        let (result, allocations) = watch(|| scan(&execution, &bytes[..bytes.len() - 1]));
        assert!(matches!(result, Err(JoinError::Chunk { chunk: 0, source })
            if matches!(*source, BinaryJoltVerifierError::Wire {
                at, error: ProofDecodeError::Truncated
            } if at == commitment)));
        assert_eq!(allocations, 1, "only the boxed chunk error may allocate");

        bytes.resize(bytes.len().next_multiple_of(8), 0);
        bytes.extend(row.digest().0);
        bytes.extend([trace.get(), log_ram]);
        let count = bytes.len();
        bytes.push(u8::MAX);
        let sample_vec = usize::from(samples != 0);
        for (proof, expected) in [
            (&bytes[..count], ProofDecodeError::Truncated),
            (bytes.as_slice(), ProofDecodeError::ProofShape),
        ] {
            let (result, allocations) = watch(|| scan(&execution, proof));
            assert!(matches!(result, Err(JoinError::Chunk { chunk: 0, source })
                if matches!(source.as_ref(), BinaryJoltVerifierError::Wire { at, error }
                    if *at == count && *error == expected)));
            assert_eq!(
                allocations,
                sample_vec + 1,
                "only samples and the boxed error"
            );
        }

        bytes[count] = 0;
        bytes.extend(RAM_START_ADDRESS.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let mut wrong_genesis = ExecutionStatement {
            statement: statement.clone(),
            n_max: execution.n_max,
        };
        wrong_genesis.statement.device.panic = true;
        let (result, allocations) = watch(|| scan(&wrong_genesis, &bytes));
        assert!(
            matches!(result, Err(JoinError::SharedStatement { chunk: 0 })),
            "{result:?}"
        );
        assert_eq!(
            allocations,
            sample_vec + 1,
            "only samples and the record Arc"
        );

        let header = inspect(&bytes, &preprocessing, statement).unwrap();
        assert_eq!(header.body_offset(), bytes.len());
        let (result, probes) = header_probe::observe(|| scan(&execution, &bytes));
        assert!(
            matches!(&result, Err(JoinError::Chunk { chunk: 0, source })
                if matches!(source.as_ref(), BinaryJoltVerifierError::Wire {
                    at, error: ProofDecodeError::Truncated
                } if *at == header.body_offset())),
            "{result:?}"
        );
        assert_eq!(probes.scheme, 1);

        // The stream has a single byte bound for the native and advice bodies.
        let bound = usize::try_from(header.byte_bound()).unwrap();
        bytes.resize(bound + 4096, 0);
        let reject = |extra| {
            let ((result, probes), allocations) =
                watch(|| header_probe::observe(|| scan(&execution, &bytes[..bound + extra])));
            assert!(
                matches!(&result, Err(JoinError::Chunk { chunk: 0, source })
                if matches!(source.as_ref(), BinaryJoltVerifierError::Wire {
                    at: 0, error: ProofDecodeError::Length
                })),
                "{result:?}"
            );
            assert_eq!(probes.count_geometry, 1);
            assert_eq!(probes.scheme, 0);
            allocations
        };
        assert_eq!(reject(1), reject(4096), "extra bytes must not allocate");
    }
}
