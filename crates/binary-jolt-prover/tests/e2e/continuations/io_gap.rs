//! A store into the gap between the I/O region and the program crosses a cut.
use binary_jolt_trace::preprocess;

use super::*;

const WORD: u64 = 0x5a5;
const LOG_T: u8 = 6;

// keep: (c) the I/O gap store reaches the terminal output before ebreak
#[test]
fn io_gap_word_crosses_a_continuation_cut_inside_one_segment() {
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: None,
    };
    let io = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..memory
    })
    .unwrap();
    assert!(io.io_end <= RAM_START_ADDRESS - 8);
    let output = (io.output_start as i64 - RAM_START_ADDRESS as i64) as i32;
    let words = [
        asm::auipc(10, 0),
        asm::addi(11, 0, WORD as i32),
        asm::sd(10, 11, -8),
        asm::addi(12, 0, 1 << LOG_T),
        asm::addi(12, 12, -1),
        asm::bne(12, 0, -4),
        asm::ld(13, 10, -8),
        asm::sd(10, 13, output),
        asm::ebreak(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program = preprocess(&elf, memory, DecodeMode::Strict).unwrap();
    let config = program.memory_config;
    let p = Preprocessing::admitted(
        program.bytecode,
        program.image,
        MachineConfig::default(),
        (),
        &Admission::chunk_fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        program.entry_pc,
    )
    .unwrap();
    let statement = Statement {
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(&config).unwrap(),
            outputs: WORD.to_le_bytes().to_vec(),
            panic: true,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let memory_layout = &statement.device.memory_layout;
    assert_eq!(memory_layout.output_start, io.output_start);
    let gap_word = memory_layout
        .remapped_word_address(RAM_START_ADDRESS - 8)
        .unwrap();

    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf.clone(),
        p.bytecode().configuration().source_profile(),
    );
    let log_t = TraceExponent::literal::<LOG_T>();
    let mut scouted = expand_chunks(
        builder(&p, &statement, log_t, None).unwrap(),
        &SourceTracerBackend::for_bytecode(p.bytecode(), DecodeMode::Strict),
        &source,
        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config),
        |scout| assert_eq!(scout.device(), &statement.device),
    );
    assert!(scouted.len() > 2);
    for (index, chunk) in scouted.iter().enumerate() {
        assert_eq!(chunk.witness.final_ram()[gap_word as usize], WORD);
        assert!(index == 0 || chunk.witness.initial_ram().contains(&(gap_word, WORD)));
    }
    let execution = trace_adapt(
        &elf,
        &[],
        &config,
        DecodeMode::Strict,
        p.bytecode(),
        &p.image(),
        program.entry_pc,
    )
    .unwrap()
    .trace;
    let facts = &execution.facts[..execution.source_rows];
    let serial = cut(&p, &statement, log_t, facts, None).unwrap();
    assert_chunks_match_serial(&scouted, &serial.chunks);
    let snapshots = scouted
        .iter_mut()
        .filter_map(|chunk| chunk.snapshot_out.take())
        .collect();
    let scouted = ChunkWitnesses {
        chunks: scouted,
        snapshots,
    };
    let _ = Run::prove(&p, &statement, scouted);
}
