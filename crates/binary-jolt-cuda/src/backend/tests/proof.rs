use super::{CudaBackend, Device, Shape};
use crate::{CapabilityMiss, CudaError};
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove_owned, ProverPreprocessing, ProvingBackend};
use binary_jolt_prover::test_programs::{asm, program_fixture, Program};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use common::jolt_device::MemoryConfig;
use std::error::Error;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub(super) fn proof_bytes(proving: &impl ProvingBackend) -> Result<Vec<u8>, Box<dyn Error>> {
    let (statement, preprocessing, witness) = program_fixture(Program::CountingLoop, 6);
    let backend = BinaryJoltBackend::optimized();
    let proof = prove_owned(
        &preprocessing,
        &statement,
        witness,
        &backend,
        proving,
        |_| {},
    )?;
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    Ok(proof)
}

pub(super) fn check_pair_refusal(calls: bool) -> Result<(), Box<dyn Error>> {
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    let modes = MachineConfig {
        program: ProgramMode::Public,
        ..MachineConfig::default()
    };
    let words = [
        asm::jal(0, if calls { 4 } else { 8 }),
        0xc041_040b,
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let decoded = preprocess_with_configuration(
        &elf,
        MemoryConfig::default(),
        DecodeMode::Strict,
        configuration,
    )?;
    let output = trace_adapt(
        &elf,
        &[],
        &decoded.memory_config,
        DecodeMode::Strict,
        &decoded.bytecode,
        &decoded.image,
        decoded.entry_pc,
    )?;
    let trace = output.trace;
    assert_eq!(trace.gf_pairs.len(), usize::from(calls));
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
        decoded.bytecode,
        decoded.image,
        modes,
        (),
        decoded.entry_pc,
    )?;
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(trace.log_T()))?,
        trace.log_K_ram,
        trace.final_pc(),
    )?;
    let witness = BinaryJoltWitness::from_captured_facts(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &trace.ports,
        &trace.straddles,
        trace.precompile_records,
        Some(&trace.gf_pairs),
    )?;
    let assert_refused = |result: Result<(), BinaryJoltProverError>| {
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::Device(error))
                if matches!(error.downcast_ref::<CudaError>(),
                    Some(CudaError::Capability(CapabilityMiss::Configuration { configuration: refused }))
                        if *refused == configuration)
        ));
    };
    let backend = BinaryJoltBackend::optimized();
    let shape = Shape::new(7, 1, Vec::new());
    let cuda = CudaBackend {
        device: Device::unallocated(&shape)?,
    };
    assert_refused(
        prove_owned(
            &preprocessing,
            &statement,
            witness.clone(),
            &backend,
            &cuda,
            |_| {},
        )
        .map(|_| ()),
    );
    #[cfg(not(feature = "cuda"))]
    {
        let cuda = CudaBackend::emulated(&shape)?;
        let session = cuda.session(&shape)?;
        let before = session.device_work();
        assert_refused(
            prove_owned(
                &preprocessing,
                &statement,
                witness,
                &backend,
                &session,
                |_| {},
            )
            .map(|_| ()),
        );
        assert_eq!(session.device_work(), before);
    }
    Ok(())
}
