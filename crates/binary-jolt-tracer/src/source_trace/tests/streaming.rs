use super::*;
use std::num::NonZeroUsize;

#[test]
fn stream_respects_the_requested_source_window_on_every_pool() {
    let mut fixture = Fixture::new();
    for register in 1..=5 {
        fixture.addi(register, 0, 0, 0, 7, 7);
    }
    fixture.halt();
    for pool in TRACE_POOLS.iter() {
        let mut chunks = Vec::new();
        let mut finished = 0;
        let output = pool.install(|| {
            SourceTracerBackend::default()
                .with_streaming_rows(NonZeroUsize::new(2).unwrap())
                .trace_into(
                    &fixture.program(),
                    fixture.inputs.clone(),
                    Collect {
                        log: &mut chunks,
                        reject: None,
                        finished: &mut finished,
                        on_push: None,
                    },
                )
                .unwrap()
        });
        assert_eq!(finished, 1);
        assert_eq!(chunks.len(), 3);
        assert_eq!(ordered_rows(&chunks, 2), fixture.expected);
        assert_eq!(output.dimensions.trace_length, 5);
    }
}

#[test]
fn streaming_window_preserves_vector_trace_chunk_geometry() {
    let mut fixture = Fixture::new();
    fixture.addi(1, 0, 0, 0, 7, 7);
    fixture.addi(2, 1, 0, 7, 3, 10);
    fixture.halt();
    let backend = SourceTracerBackend::with_chunk_size(0, TEST_CHUNK)
        .with_streaming_rows(NonZeroUsize::new(1).unwrap());
    assert_eq!(backend.chunk_size(), TEST_CHUNK);
    let output = backend
        .trace(&fixture.program(), fixture.inputs.clone())
        .unwrap();
    assert_eq!(output.trace, fixture.expected);
    #[cfg(feature = "trace-timing")]
    {
        let parallel = backend
            .trace_parallel(&fixture.program(), fixture.inputs.clone())
            .unwrap();
        assert_eq!(parallel.trace, fixture.expected);
    }
}
