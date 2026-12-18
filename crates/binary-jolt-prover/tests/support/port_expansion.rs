#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_arith::TraceExponent;
use std::sync::Arc;

use binary_jolt_arith::PortBytecode;
use binary_jolt_prover::{
    continuation::{ChunkBuilder, ChunkWitness},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::Execution;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    program::MachineConfig,
    statement::Statement,
    whir::WhirBits,
};
use jolt_program::execution::{JoltProgram, TraceInputs};

use crate::segment_columns::{assert_chunks_match_serial, expand_chunks};

#[expect(
    clippy::too_many_arguments,
    reason = "compare the fused and retained traces for one source program"
)]
pub(crate) fn compare_port_expansion(
    bytecode: &PortBytecode,
    statement: &Statement,
    log_t: TraceExponent,
    entry_pc: u64,
    image: &[(u64, u64)],
    backend: &SourceTracerBackend,
    source: &JoltProgram,
    inputs: TraceInputs,
    serial: &Execution,
) -> Vec<ChunkWitness> {
    let descriptor = rows::fixture(bytecode.bytecode().configuration(), 1).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        Arc::new(bytecode.bytecode().clone()),
        image.to_vec(),
        MachineConfig::default(),
        (),
        descriptor.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap(),
        entry_pc,
    )
    .unwrap();
    let parameters = preprocessing.registered_parameters().unwrap();
    let builder =
        || ChunkBuilder::new(&preprocessing, statement, log_t, None, &parameters).unwrap();
    let facts = &serial.facts[..serial.source_rows];
    let mut supplied = builder()
        .with_supplied_records(serial.precompile_records.clone().unwrap())
        .with_validated_trace_and_ports(facts, &serial.ports, &serial.straddles)
        .unwrap();
    supplied
        .queue_ports(&serial.ports, &serial.straddles)
        .unwrap();
    let expected = supplied.collect_chunks(facts).unwrap();
    let fused = expand_chunks(builder(), backend, source, inputs, |scout| {
        assert_eq!(scout.device(), &statement.device);
    });
    assert_chunks_match_serial(&fused, &expected.chunks);
    fused
}
