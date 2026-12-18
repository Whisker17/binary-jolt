#![expect(clippy::unwrap_used, reason = "invalid fixtures fail the test")]

#[expect(
    dead_code,
    reason = "shared assembler covers the full RV64I instruction set"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(
    dead_code,
    reason = "shared fixture also supports other binary multiply tests"
)]
#[path = "../support/binary_multiply.rs"]
mod fixture;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    commitment::transparent::TransparentBits, key::ProgramKeyError, prover::ProverPreprocessing,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DomainError},
        Admission,
    },
    error::KeyError,
    program::{MachineConfig, ProgramMode},
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (e) committed keys require matching configuration and mode
#[test]
fn integer_preprocessing_requires_the_configured_committed_row() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let elf = build_elf64(
        &fixture::guest_words(configuration),
        &[],
        StrtabOrder::GnuLd,
    );
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    let preprocess = |admission: &Admission| {
        ProverPreprocessing::<WhirBits>::admitted(
            program.bytecode.clone(),
            program.image.clone(),
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            admission,
            program.entry_pc,
        )
    };
    let refused = preprocess(&Admission::fixture::<WhirBits>(
        Configuration::RV64I,
        ProgramMode::Committed,
    ));
    assert!(matches!(
        refused,
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("configuration")
        )))
    ));
    let row = rows::fixture(configuration, 1).unwrap();
    assert!(matches!(
        preprocess(&Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap()),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("program mode")
        )))
    ));
}

// keep: (e) WHIR cannot verify a transparent descriptor
#[test]
fn whir_refuses_transparent_descriptor() {
    let mode = ProgramMode::Public;
    let configuration = Configuration::RV64I;
    let prepared = fixture::prepare(configuration, mode);
    let metadata = prepared.preprocessing.verifier().program().metadata();
    assert_eq!(
        prepared
            .preprocessing
            .verifier()
            .admission()
            .selected_row()
            .validate_metadata::<WhirBits>(metadata, mode),
        Err(DomainError::Context("commitment backend"))
    );
}

// keep: (e) transparent proofs cannot use a WHIR descriptor
#[test]
fn transparent_refuses_whir_descriptor() {
    let mode = ProgramMode::Committed;
    let configuration = Configuration::RV64I;
    let prepared = fixture::prepare(configuration, mode);
    let metadata = prepared.preprocessing.verifier().program().metadata();
    assert_eq!(
        rows::fixture(configuration, 2)
            .unwrap()
            .validate_metadata::<TransparentBits>(metadata, mode),
        Err(DomainError::Context("commitment backend"))
    );
}
