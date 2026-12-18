#![expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]

use binary_jolt_prover::{
    commitment::BitsCommitmentProver,
    continuation::{ChunkBuilder, ChunkWitness, ChunkingError},
};
use binary_jolt_tracer::{segment::Scout, SourceTracerBackend};
use jolt_program::execution::{JoltProgram, TraceInputs};

pub(crate) fn expand_chunks<S: BitsCommitmentProver>(
    builder: ChunkBuilder<'_, S>,
    tracer: &SourceTracerBackend,
    source: &JoltProgram,
    inputs: TraceInputs,
    check: impl FnOnce(&Scout),
) -> Vec<ChunkWitness> {
    let mut chunks = Vec::new();
    let run = builder
        .plan_execution::<ChunkingError>(
            |domains, image| {
                Ok(tracer.start_scout_with_ram(source, inputs, domains, Some(image))?)
            },
            |scout| {
                check(scout);
                Ok(())
            },
            |assembler, plan| {
                chunks.push(assembler.build_planned(plan)?);
                Ok(true)
            },
        )
        .unwrap();
    assert!(run.is_some());
    chunks
}

pub(crate) fn assert_chunks_match_serial(actual: &[ChunkWitness], serial: &[ChunkWitness]) {
    assert_eq!(actual.len(), serial.len());
    for (actual, serial) in actual.iter().zip(serial) {
        assert_eq!(actual.statement, serial.statement);
        actual.witness.assert_matches_serial(&serial.witness);
    }
}
