use super::{lower, ChunkEnd, ChunkingError, CutChunk, Image, PortEvent, Slab};
use crate::{continuation::budget::RecordBudget, witness_fixtures::asm};
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{segment::SEGMENT_ROWS, BinaryJoltProgram, SourceTracerBackend};
use common::jolt_device::MemoryConfig;
use jolt_program::execution::TraceInputs;
use std::error::Error;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (c) Two interior publications after a slab handoff agree with independent scout versions.
#[test]
fn drained_ports_and_crossing_stores_use_absolute_cursors() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xgf128);
    let mut words = vec![asm::auipc(10, 8), KeccakCall::KeccakF.word()];
    words.resize(SEGMENT_ROWS, asm::addi(0, 0, 0));
    words.extend([
        asm::addi(5, 0, -1),
        asm::sd(10, 5, 1),
        asm::ld(6, 10, 1),
        KeccakCall::KeccakF.word(),
        asm::addi(9, 0, -1),
        0xc041_040b, // FMUL128 x8:x9, x2:x3, x4:x5
        asm::sd(10, 6, 16),
        KeccakCall::KeccakF.word(),
        asm::sd(10, 0, 1),
        asm::addi(0, 0, 0),
        asm::jolt_success(),
    ]);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 1 << 17,
        program_size: None,
    };
    let prep = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config)?;
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
    let code = &prep.bytecode;
    let budget = RecordBudget::unlimited(code.rows(), false)?;
    let mut scout = SourceTracerBackend::for_bytecode(code, DecodeMode::Strict).start_scout(
        &program,
        TraceInputs::new(vec![11], vec![], vec![], prep.memory_config),
        budget.scout_record_domains(code.rows())?,
    )?;
    let _ = scout.next_segment()?.ok_or("missing head")?;
    let mut image = Image::new(scout.cut_state().ram)?;
    let start = scout.cursor();
    let _ = scout.take_data();
    let segment = scout.next_segment()?.ok_or("missing tail")?;
    let mut facts = Vec::new();
    let mut events = Vec::new();
    let mut cuts = Vec::new();
    let mut inc_hi = Vec::new();
    let mut cycle = SEGMENT_ROWS;
    let mut base = cycle;
    scout.replay_boundary(&segment, |row, replay| {
        let (fact, crossing) = lower(code, cycle, &row.row, row.second_word)?;
        facts.push(fact);
        if let Some(pair) = row.gf_pair {
            inc_hi.push((pair.cycle, pair.high_increment()));
        }
        if let Some(mut event) = row.port.map(PortEvent::Call).or(crossing) {
            event.rebase(base);
            events.push(event);
        }
        cycle += 1;
        if matches!(cycle - SEGMENT_ROWS, 4 | 9) {
            let point = replay.cut_at(cycle as u64)?;
            let cut = CutChunk {
                prefix_rows: 0,
                index: cuts.len(),
                rows: std::mem::take(&mut facts),
                ending: ChunkEnd::Cut,
                port_events: std::mem::take(&mut events),
                census: None,
                held: 0,
                successor: Ok(()),
                sizing: None,
                access_words: None,
                record_counts: Vec::new(),
            };
            cuts.push((cut, point));
            base = cycle;
        }
        Ok::<_, ChunkingError>(())
    })??;
    let exit = scout.cursor();
    let (data, mut versions) = scout.take_boundary_data();
    assert_eq!(inc_hi, [((SEGMENT_ROWS + 5) as u64, u64::MAX)]);
    let slab = Slab::new(data, &start, &exit, Vec::new(), inc_hi)?;
    let mut cursor = start;
    assert_eq!(cuts.len(), 2);
    for (cut, point) in cuts {
        let reference = versions.publish(&point, &slab.data.tape)?;
        let _ = image.publish(code, &cut)?;
        cursor = slab.interior(cursor, code, &cut, 0, &image)?;
        assert_eq!(cursor, point.cursor());
        assert_eq!(slab.port(&cursor)?, (cut.index + 1) as u64);
        assert_eq!(
            image.sparse(),
            reference.ram.nonzero_words().collect::<Vec<_>>()
        );
        cursor.post_cursor += 1;
        assert!(slab.port(&cursor).is_err());
        cursor.post_cursor -= 1;
    }
    Ok(())
}
