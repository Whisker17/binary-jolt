use crate::production;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;

use binary_jolt_trace::FactEmissionError;
use common::constants::RAM_START_ADDRESS as ENTRY;
use production::ProductionWorkload;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::convert::Infallible;

fn set_input(workload: &mut ProductionWorkload, input: u64) {
    assert_eq!(workload.log_T, 7);
    workload.inputs = input.to_le_bytes().to_vec();
    workload.expected_output = input + 22;
}

fn pools() -> Vec<ThreadPool> {
    [1, 4]
        .into_iter()
        .map(|threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect()
}

#[test]
fn pipeline_trace_production_workload_has_literal_public_outputs_and_reuses_input_7_8_7() {
    let mut workload = ProductionWorkload::new(7, 6, 7).unwrap();
    assert_eq!(workload.source_rows, 127);
    assert_eq!(workload.program.bytecode.log_K(), 6);
    for input in [7, 8, 7] {
        set_input(&mut workload, input);
        for pool in pools() {
            let output = pool
                .install(|| workload.incremental(|_| Ok::<_, FactEmissionError<Infallible>>(())))
                .unwrap();
            assert_eq!(output.trace.source_rows, 127);
            assert_eq!(output.trace.padded_rows, 128);
            assert_eq!(output.trace.log_K_ram, 6);
            assert_eq!(output.trace.final_pc, ENTRY + 88);
            assert_eq!(output.device.outputs, (input + 22).to_le_bytes());
            assert_eq!(workload.expected_output, input + 22);
            assert_eq!(workload.log_T, 7);
            assert_eq!(workload.log_K_ram, 6);
        }
    }
    let output = workload.materialized().unwrap();
    assert_eq!(output.trace.facts.len(), 128);
    assert_eq!(output.device.outputs, 29_u64.to_le_bytes());
    let workload = ProductionWorkload::new(8, 6, 7).unwrap();
    let output = workload
        .incremental(|_| Ok::<_, FactEmissionError<Infallible>>(()))
        .unwrap();
    assert_eq!(output.trace.source_rows, 252);
    assert_eq!(output.trace.padded_rows, 256);
    assert_eq!(output.device.outputs, 54_u64.to_le_bytes());
}

#[test]
fn pipeline_trace_incremental_production_proofs_match_cpu_for_public_and_committed_programs() {
    use binary_jolt_prover::{
        backend::BinaryJoltBackend,
        prover::{prove_with_parameters, ProverPreprocessing},
    };
    use binary_jolt_verifier::{
        program::{MachineConfig, ProgramMode},
        verifier::{verify, VerifyRequest},
        whir::{params::ParameterSet, verify::WhirBits},
    };
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let mut workload = ProductionWorkload::new(7, 6, 7).unwrap();
        let preprocessing = ProverPreprocessing::<WhirBits>::new(
            workload.program.bytecode.clone(),
            workload.program.image.clone(),
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            workload.program.entry_pc,
        )
        .unwrap();
        for input in [7, 8, 7] {
            set_input(&mut workload, input);
            let (materialized, statement) = workload
                .witness_materialized(&preprocessing, || {}, || {})
                .unwrap();
            assert_eq!(statement.device.outputs, (input + 22).to_le_bytes());
            let parameters = ParameterSet::default();
            let proof = prove_with_parameters(
                &preprocessing,
                &statement,
                &materialized,
                &BinaryJoltBackend::optimized(),
                &parameters,
            )
            .unwrap();
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();
            let expected = proof;
            for pool in pools() {
                let (witness, streamed_statement) = pool
                    .install(|| {
                        workload.witness_incremental(
                            &preprocessing,
                            &mut |_, _, _, _| Ok::<_, Infallible>(()),
                            || {},
                            || {},
                        )
                    })
                    .unwrap();
                assert_eq!(streamed_statement, statement);
                assert_eq!(witness.final_ram()[63], input + 22);
                let proof = prove_with_parameters(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                    &parameters,
                )
                .unwrap();
                verify(VerifyRequest::bytes(
                    preprocessing.verifier(),
                    &statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .unwrap();
                assert_eq!(proof, expected);
            }
        }
    }
}
