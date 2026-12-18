#![expect(
    clippy::unwrap_used,
    reason = "tests construct bounded valid header fixtures"
)]

use super::descriptor::{rows, DomainError};
use super::Admission;
use crate::admission::DescriptorPolicy;
use crate::continuation::Continuation;
use crate::error::BinaryJoltVerifierError;
use crate::format::ProofKind;
use crate::preprocessing::VerifierPreprocessing;
use crate::program::{ProgramMode, PublicProgram};
use crate::proof::inspect;
use crate::snapshot::SnapshotIdentity;
use crate::statement::{CheckedInputs, Statement};

use crate::whir::WhirBits;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, TraceExponent};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

pub(crate) fn public_fixture(configuration: Configuration, b: usize) -> (PublicProgram, Statement) {
    let statement = Statement {
        device: JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 16,
            stack_size: 8,
            heap_size: 512,
            program_size: Some(8),
        }),
        continuation: None,
    };
    let layout = Layout::new_with_configuration(
        b,
        5,
        statement.device.memory_layout.get_lowest_address(),
        configuration,
    )
    .unwrap();
    let instruction = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let mut bytecode = Bytecode::preprocess(&[instruction], &layout).unwrap();
    if configuration.ap() {
        bytecode = bytecode.with_continuations().unwrap();
    }
    let program = PublicProgram::new(&bytecode, vec![(4, 0x6f)], RAM_START_ADDRESS).unwrap();
    (program, statement)
}

pub(crate) fn chunk_roles(register_count: usize, t_c: u64) -> [Continuation; 3] {
    let snapshot = SnapshotIdentity::new(5, [0; 32], None).unwrap();
    let registers = vec![0; register_count];
    [
        Continuation::First {
            pc_in: RAM_START_ADDRESS,
            t_c,
            pc_out: RAM_START_ADDRESS,
            r_out: registers.clone(),
            snapshot_out: snapshot,
        },
        Continuation::Middle {
            pc_in: RAM_START_ADDRESS,
            c: 1,
            t_c,
            pc_out: RAM_START_ADDRESS,
            r_in: registers.clone(),
            r_out: registers.clone(),
            snapshot_in: snapshot,
            snapshot_out: snapshot,
        },
        Continuation::Last {
            pc_in: RAM_START_ADDRESS,
            c: 2,
            r_in: registers,
            snapshot_in: snapshot,
        },
    ]
}

// keep: (e) rejects pending continuation registrations
#[test]
fn bitz_continuations_keep_production_and_legacy_planner_keys_pending() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let (program, mut statement) = public_fixture(configuration, 4);
    let public = VerifierPreprocessing::<WhirBits>::public(
        program,
        (),
        &Admission::fixture::<WhirBits>(configuration, ProgramMode::Public),
    );
    {
        for block in chunk_roles(configuration.register_count(), 32) {
            statement.continuation = Some(block);
            assert!(matches!(
                CheckedInputs::of_header(
                    &public,
                    &statement,
                    TraceExponent::literal::<5>(),
                    5,
                    &[0],
                    RAM_START_ADDRESS
                ),
                Err(BinaryJoltVerifierError::Descriptor(
                    DomainError::NotAdmitted
                ))
            ));
            let mut prefix = Vec::new();
            ProofKind::Integer.write(&mut prefix);
            prefix.extend([0xff; 32]);
            assert!(matches!(
                inspect(&prefix, &public, &statement),
                Err(BinaryJoltVerifierError::Descriptor(
                    DomainError::NotAdmitted
                ))
            ));
        }
    };
}

// keep: (e) rejects every continuation role without a profile
#[test]
fn descriptor_chunks_require_a_profile_for_every_role() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let (program, mut statement) = public_fixture(configuration, 4);
    let descriptor = rows::fixture(configuration, 1).unwrap();
    {
        let release = Admission::admit(DescriptorPolicy::release(), &descriptor.encode()).unwrap();
        let (refused, _) = public_fixture(configuration, 4);
        let refused = VerifierPreprocessing::<WhirBits>::public(refused, (), &release)
            .with_descriptor(descriptor.digest())
            .unwrap();
        for block in chunk_roles(configuration.register_count(), 32) {
            statement.continuation = Some(block);
            assert!(matches!(
                CheckedInputs::of_header(
                    &refused,
                    &statement,
                    TraceExponent::literal::<5>(),
                    5,
                    &[0],
                    RAM_START_ADDRESS,
                ),
                Err(BinaryJoltVerifierError::ContinuationUncertified)
            ));
        }
        let experimental =
            Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
        let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &experimental)
            .with_descriptor(descriptor.digest())
            .unwrap();
        for block in chunk_roles(configuration.register_count(), 32) {
            statement.continuation = Some(block);
            preprocessing
                .admit_default_integer_route(&statement, TraceExponent::literal::<5>())
                .unwrap();
            let checked = CheckedInputs::of_header(
                &preprocessing,
                &statement,
                TraceExponent::literal::<5>(),
                5,
                &[0],
                RAM_START_ADDRESS,
            )
            .unwrap()
            .with_integer_counts(&[0; 13])
            .unwrap();
            assert_eq!(
                checked.role(),
                statement.continuation.as_ref().unwrap().role()
            );
        }
    };
}
