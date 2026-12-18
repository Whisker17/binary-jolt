//! JOLT_SCOUT_PARITY compares production cuts and replays each cut with both engines.
use super::{producer::check_scout_device, AdviceTrace, BenchResult, ChunkSetup};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::continuation::PlannedCut;
use binary_jolt_tracer::{
    segment::{CutState, Scout, ScoutProducer, Segment, SegmentError},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use common::jolt_device::MemoryConfig;
use jolt_program::execution::TraceInputs;
use std::io::{self, Write};

pub(super) fn compare(
    setup: &ChunkSetup<'_, '_>,
    elf: Vec<u8>,
    decode: DecodeMode,
    config: MemoryConfig,
    advice: Option<&AdviceTrace>,
) -> BenchResult<()> {
    let bytecode = setup.preprocessing.bytecode();
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        bytecode.configuration().source_profile(),
    );
    let device = &setup.statement.device;
    let mut backend = SourceTracerBackend::for_bytecode(bytecode, decode);
    let (protected, bytes) = match advice {
        Some(advice) => {
            backend = backend.with_protected_words(advice.protected.clone());
            (Some(advice.protected.clone()), advice.bytes.clone())
        }
        None => (None, Vec::new()),
    };
    let inputs = TraceInputs::new(device.inputs.clone(), bytes, Vec::new(), config);
    let mut expected = Vec::new();
    for engine in [ScoutProducer::Interpreter, ScoutProducer::Native] {
        let (cutter, _) = setup.builder()?.into_scout_stages()?;
        let mut cuts = Vec::new();
        let result = cutter
            .plan_execution(
                |domains, image| -> BenchResult<Scout> {
                    if engine == ScoutProducer::Native {
                        let _ = NativeSegmentProgram::compile(
                            &source,
                            decode,
                            bytecode,
                            protected.clone(),
                            &domains,
                            NativeSegmentOptions::default(),
                        )?;
                        let cpu = backend.start_scout_with_ram(
                            &source,
                            inputs.clone(),
                            domains.clone(),
                            Some(image),
                        )?;
                        let native = Scout::for_program(
                            &source,
                            bytecode,
                            decode,
                            protected.clone(),
                            inputs.clone(),
                            domains.clone(),
                            image,
                        )?;
                        compare_states(cpu, native, &expected)?;
                    }
                    let scout = Scout::for_program(
                        &source,
                        bytecode,
                        decode,
                        protected.clone(),
                        inputs.clone(),
                        domains,
                        image,
                    )?;
                    assert_eq!(scout.producer(), engine);
                    Ok(scout)
                },
                |scout| check_scout_device(device, scout.device(), protected.is_some()),
                |plan| {
                    cuts.push(plan.geometry());
                    Ok(true)
                },
            )?
            .ok_or("parity run stopped before halt")?;
        writeln!(
            io::stderr().lock(),
            "{engine:?} rows={} cuts={cuts:?}",
            result.dimensions.trace_length
        )?;
        if engine == ScoutProducer::Interpreter {
            expected = cuts;
        } else {
            assert_eq!(cuts, expected);
        }
    }
    Ok(())
}

fn compare_states(mut cpu: Scout, mut native: Scout, cuts: &[PlannedCut]) -> BenchResult<()> {
    assert_eq!(cpu.producer(), ScoutProducer::Interpreter);
    assert_eq!(native.producer(), ScoutProducer::Native);
    same_cut(cpu.cut_state(), native.cut_state());
    let (terminal, mut pending) = cuts.split_last().ok_or("missing terminal cut")?;
    while let Some(segment) = cpu.next_segment()? {
        assert_eq!(native.next_segment()?, Some(segment));
        assert_eq!(cpu.cursor(), native.cursor());
        assert_eq!(cpu.undo(), native.undo());
        assert_eq!(cpu.segment_start(), native.segment_start());
        let end = cpu.checkpoint().row;
        let count = pending.partition_point(|cut| cut.end < end);
        if count == 0 {
            continue;
        }
        same_slab(&cpu, &native);
        let (batch, rest) = pending.split_at(count);
        pending = rest;
        let left = publish(&mut cpu, &segment, batch)?;
        let right = publish(&mut native, &segment, batch)?;
        for (a, b) in left.into_iter().zip(right) {
            same_cut(a, b);
        }
    }
    assert!(pending.is_empty() && native.next_segment()?.is_none());
    assert_eq!(terminal.end, native.checkpoint().row);
    assert_eq!(cpu.terminal(), native.terminal());
    assert_eq!(cpu.dimensions(), native.dimensions());
    assert_eq!(cpu.device(), native.device());
    same_slab(&cpu, &native);
    same_cut(cpu.cut_state(), native.cut_state());
    Ok(())
}

fn same_slab(cpu: &Scout, native: &Scout) {
    assert_eq!(cpu.dirty_pages(), native.dirty_pages());
    let (a, b) = (cpu.data(), native.data());
    assert_eq!(a.tape_origin, b.tape_origin);
    assert_eq!(a.checkpoints, b.checkpoints);
    assert!(a.tape == b.tape, "tape differs at slab {}", a.tape_origin);
    assert!(a.ports == b.ports, "port records differ");
    assert!(a.post_words == b.post_words, "post words differ");
    assert_eq!(a.record_counts, b.record_counts);
}

fn publish(
    scout: &mut Scout,
    segment: &Segment,
    cuts: &[PlannedCut],
) -> Result<Vec<CutState>, SegmentError> {
    let mut points = Vec::new();
    let mut row = scout.checkpoint().row - segment.census.rows;
    scout.replay_boundary(segment, |_, replay| {
        row += 1;
        while let Some(cut) = cuts.get(points.len()).filter(|cut| cut.end <= row) {
            points.push(replay.cut_at(cut.end)?);
        }
        Ok::<_, SegmentError>(())
    })??;
    assert_eq!(points.len(), cuts.len());
    let (data, mut versions) = scout.take_boundary_data();
    points
        .iter()
        .map(|point| versions.publish(point, &data.tape))
        .collect()
}

fn same_cut(a: CutState, b: CutState) {
    assert_eq!(a.checkpoint, b.checkpoint);
    assert_eq!(a.output_len, b.output_len);
    assert_eq!(a.panicked, b.panicked);
    assert_eq!(a.port_cursor, b.port_cursor);
    assert_eq!(a.post_cursor, b.post_cursor);
    assert!(
        a.ram.nonzero_words().eq(b.ram.nonzero_words()),
        "RAM differs at row {}",
        a.checkpoint.row
    );
}
