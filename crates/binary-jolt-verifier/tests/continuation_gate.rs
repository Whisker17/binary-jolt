//! The ordinary verifier build admits no uncertified continuation profile.
#![expect(
    clippy::unwrap_used,
    reason = "the fixture establishes valid single-proof preprocessing"
)]

use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, TraceExponent};
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    program::PublicProgram,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;
#[cfg(feature = "test-utils")]
use std::sync::Arc;

// keep: (e) production gates for uncertified continuation profiles
#[test]
fn production_admission_keeps_native_single_and_leaves_integer_pending() {
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    for configuration in [
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::M),
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
        gf,
        gf.with(Addon::M),
        gf.with(Addon::Zicclsm),
        gf.with(Addon::M).with(Addon::Zicclsm),
    ] {
        let device = JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 8,
            heap_size: 512,
            program_size: Some(8),
        });
        let layout = Layout::new_with_configuration(
            if configuration.zicclsm() { 11 } else { 2 },
            configuration.min_log_ram(),
            device.memory_layout.get_lowest_address(),
            configuration,
        )
        .unwrap();
        let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        let mut bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
        let row = rows::fixture(configuration, 1).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let prepare = |code: &Bytecode| {
            let program = PublicProgram::new(code, vec![(4, 0x6f)], code.pc_base()).unwrap();
            VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
        };
        if configuration.ap() {
            let padded = bytecode.clone().with_continuations().unwrap();
            if configuration.m() {
                bytecode = padded;
            } else {
                assert_eq!(
                    prepare(&padded).with_descriptor(row.digest()).err(),
                    Some(DomainError::Context("continuation scope"))
                );
            }
        }
        let preprocessing = prepare(&bytecode);
        let preprocessing = if configuration.m() {
            preprocessing
        } else {
            preprocessing.with_descriptor(row.digest()).unwrap()
        };
        let log_ram = u8::try_from(configuration.min_log_ram()).unwrap();
        let trace = if configuration.zicclsm() {
            TraceExponent::literal::<5>()
        } else {
            TraceExponent::literal::<1>()
        };
        let mut statement = Statement {
            device,
            continuation: None,
        };
        let single = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            trace,
            log_ram,
            RAM_START_ADDRESS,
        );
        if configuration.m() {
            assert!(matches!(
                single,
                Err(BinaryJoltVerifierError::Descriptor(
                    DomainError::NotAdmitted
                ))
            ));
        } else {
            assert!(single.is_ok());
        }
        statement.continuation = Some(Continuation::First {
            pc_in: RAM_START_ADDRESS,
            t_c: 1 << trace.get(),
            pc_out: RAM_START_ADDRESS,
            r_out: vec![0; configuration.register_count()],
            snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
        });
        let chunk = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            trace,
            log_ram,
            RAM_START_ADDRESS,
        );
        if configuration.m() {
            assert!(matches!(
                chunk,
                Err(BinaryJoltVerifierError::Descriptor(
                    DomainError::NotAdmitted
                ))
            ));
        } else if configuration.ap() {
            assert!(matches!(
                chunk,
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        } else {
            assert!(matches!(
                chunk,
                Err(BinaryJoltVerifierError::ContinuationUncertified)
            ));
        }
    }
}

// keep: (e) integer continuation admission before proof decoding
#[cfg(feature = "test-utils")]
#[test]
fn integer_continuation_precedence_is_shared_by_the_default_route() {
    use binary_jolt_verifier::error::ProofDecodeError;
    use binary_jolt_verifier::format::ProofKind;
    use binary_jolt_verifier::{
        proof::inspect,
        verifier::{verify, ByteAdmission, Single, VerifyRequest},
    };
    #[derive(Clone, Copy)]
    enum Expected {
        Pending,
        Uncertified,
    }
    let configuration = Configuration::RV64I.with(Addon::M);
    let device = JoltDevice::new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let layout = Layout::new_with_configuration(
        2,
        5,
        device.memory_layout.get_lowest_address(),
        configuration,
    )
    .unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let program =
        Arc::new(PublicProgram::new(&bytecode, vec![(4, 0x6f)], bytecode.pc_base()).unwrap());
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let production = VerifierPreprocessing::<WhirBits>::public(program.clone(), (), &admission);
    let trace = TraceExponent::literal::<5>();
    let statement = Statement {
        device,
        continuation: Some(Continuation::First {
            pc_in: RAM_START_ADDRESS,
            t_c: 32,
            pc_out: RAM_START_ADDRESS,
            r_out: vec![0; configuration.register_count()],
            snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
        }),
    };
    let mut envelope = Vec::new();
    ProofKind::Integer.write(&mut envelope);
    envelope.extend(row.digest().0);
    envelope.push(trace.get());
    // The header stops before `final_pc`, after `log_K_ram` and the empty record block.
    envelope.extend([5, 0]);
    let expected = |result: Result<(), BinaryJoltVerifierError>, expected: Expected| {
        let error = result.unwrap_err();
        assert!(
            match expected {
                Expected::Pending => matches!(
                    error,
                    BinaryJoltVerifierError::Descriptor(DomainError::NotAdmitted)
                ),
                Expected::Uncertified =>
                    matches!(error, BinaryJoltVerifierError::ContinuationUncertified),
            },
            "{error:?}"
        );
    };
    let default = |preprocessing: &VerifierPreprocessing<WhirBits>, kind| {
        expected(
            preprocessing.admit_default_integer_route(&statement, trace),
            kind,
        );
        let mut decoded = false;
        expected(
            verify(
                VerifyRequest::bytes(
                    preprocessing,
                    &statement,
                    &envelope,
                    ByteAdmission::Integer,
                    Single::default(),
                )
                .on_decoded(|| decoded = true),
            ),
            kind,
        );
        assert!(!decoded);
        expected(
            inspect(&envelope, preprocessing, &statement).map(|_| ()),
            kind,
        );
    };
    let header = |preprocessing: &VerifierPreprocessing<WhirBits>, kind| {
        expected(
            CheckedInputs::of_header(preprocessing, &statement, trace, 5, &[0], RAM_START_ADDRESS)
                .map(|_| ()),
            kind,
        );
    };
    default(&production, Expected::Pending);
    header(&production, Expected::Pending);
    assert_eq!(
        production
            .with_descriptor(rows::fixture(configuration, 2).unwrap().digest())
            .err(),
        Some(DomainError::NotAdmitted)
    );
    {
        let view = |program, policy| {
            let admission = Admission::admit(policy, &row.encode()).unwrap();
            VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
                .with_descriptor(row.digest())
                .unwrap()
        };
        let release = view(program.clone(), DescriptorPolicy::release());
        default(&release, Expected::Uncertified);
        header(&release, Expected::Uncertified);
        let fixture = view(program, DescriptorPolicy::experimental());
        fixture
            .admit_default_integer_route(&statement, trace)
            .unwrap();
        let mut oversized = statement.clone();
        if let Some(Continuation::First { t_c, .. }) = &mut oversized.continuation {
            *t_c = (1 << 31) + 1;
        }
        assert!(matches!(
            fixture.admit_default_integer_route(&oversized, trace),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
        ));
        assert!(matches!(
            inspect(&envelope, &fixture, &statement),
            Err(BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated}) if at==envelope.len()
        ));
        assert!(
            CheckedInputs::of_header(&fixture, &statement, trace, 5, &[0], RAM_START_ADDRESS)
                .unwrap()
                .with_integer_counts(&[0; 13])
                .is_ok()
        );
    };
}
