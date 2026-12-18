//! RAM sizing when the code or an image word lies outside the usual aperture.
use std::mem::offset_of;

use binary_jolt_trace::preprocess;
use binary_jolt_tracer::{
    segment::{Scout, ScoutProducer},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
};
use binary_jolt_verifier::admission::descriptor::{rows, ContinuationScope};
use object::{
    elf::{FileHeader64, SectionHeader64},
    read::elf::FileHeader,
    LittleEndian,
};
use tracer::emulator::elf_analyzer::test_elf::TestSymbol;

use super::*;

// keep: (b) the chunk builder sized RAM from the image alone and rejected code above it
#[test]
fn chunk_builder_admits_code_above_the_static_image() {
    check_image(0x1000, 256, &[], None);
}

// keep: (c) a low-text tohost ELF retains admitted RAM beyond the execution limit
#[test]
fn scout_proves_with_an_image_word_beyond_the_tohost_limit() {
    let tohost = TestSymbol {
        name: "tohost",
        value: RAM_START_ADDRESS + 0x100,
        info: 0x10,
        size: 8,
    };
    let word = (RAM_START_ADDRESS + (32 << 20), 29);
    check_image(0, 64 << 20, &[tohost], Some(word));
}

fn check_image(text_offset: u64, heap_size: u64, symbols: &[TestSymbol], word: Option<(u64, u64)>) {
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size,
        program_size: Some(text_offset + 12),
    };
    let memory_layout = MemoryLayout::try_new(&memory).unwrap();
    let entry_pc = RAM_START_ADDRESS + text_offset;
    let image: Vec<_> = word
        .into_iter()
        .map(|(address, value)| (memory_layout.remapped_word_address(address).unwrap(), value))
        .collect();
    let words = [asm::addi(0, 0, 0), asm::addi(0, 0, 0), asm::jolt_success()];
    let mut elf = build_elf64(&words, symbols, StrtabOrder::GnuLd);
    let header = FileHeader64::<LittleEndian>::parse(elf.as_slice()).unwrap();
    let text_header =
        header.e_shoff(LittleEndian) as usize + usize::from(header.e_shentsize(LittleEndian));
    let text_address = text_header + offset_of!(SectionHeader64<LittleEndian>, sh_addr);
    let entry_address = offset_of!(FileHeader64<LittleEndian>, e_entry);
    elf[text_address..][..8].copy_from_slice(&entry_pc.to_le_bytes());
    elf[entry_address..][..8].copy_from_slice(&entry_pc.to_le_bytes());
    let mode = DecodeMode::Strict;
    let program = preprocess(&elf, memory, mode).unwrap();
    let serial = trace_adapt(
        &elf,
        &[],
        &memory,
        mode,
        &program.bytecode,
        &image,
        entry_pc,
    )
    .unwrap()
    .trace;
    let row = rows::benchmark_for_configuration(
        Configuration::RV64I,
        ProgramMode::Public,
        ContinuationScope::TestChunks,
    )
    .unwrap();
    let p = Preprocessing::admitted(
        program.bytecode,
        image.clone(),
        MachineConfig::default(),
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        program.entry_pc,
    )
    .unwrap();
    let statement = Statement {
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let source =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, Configuration::RV64I.source_profile());
    let tracer = SourceTracerBackend::for_bytecode(p.bytecode(), mode);
    let inputs = || TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory);
    let log_t = TraceExponent::literal::<4>();
    for exponents in [None, Some(&[10][..])]
        .into_iter()
        .take(if word.is_some() { 1 } else { 2 })
    {
        let build = || builder(&p, &statement, log_t, exponents).unwrap();
        let facts = &serial.facts[..serial.source_rows];
        let prepared = cut(&p, &statement, log_t, facts, exponents).unwrap();
        let actual = expand_chunks(build(), &tracer, &source, inputs(), |scout| {
            assert_eq!(scout.device(), &statement.device);
        });
        let mut native = Vec::new();
        let execution = build()
            .plan_execution::<ChunkingError>(
                |domains, image| {
                    let _ = NativeSegmentProgram::compile(
                        &source,
                        mode,
                        p.bytecode(),
                        None,
                        &domains,
                        NativeSegmentOptions::default(),
                    )
                    .unwrap();
                    Ok(Scout::for_program(
                        &source,
                        p.bytecode(),
                        mode,
                        None,
                        inputs(),
                        domains,
                        image,
                    )?)
                },
                |scout| {
                    assert_eq!(scout.producer(), ScoutProducer::Native);
                    assert_eq!(scout.device(), &statement.device);
                    Ok(())
                },
                |assembler, plan| {
                    native.push(assembler.build_planned(plan)?);
                    Ok(true)
                },
            )
            .unwrap();
        assert!(execution.is_some());
        assert_eq!(actual.len(), 1);
        assert_chunks_match_serial(&native, &actual);
        assert_chunks_match_serial(&actual, &prepared.chunks);
        let mut expected = vec![0; actual[0].witness.final_ram().len()];
        for &(word, value) in &image {
            expected[word as usize] = value;
        }
        assert_eq!(actual[0].witness.final_ram(), expected);
        let _ = Run::prove(&p, &statement, prepared);
    }
}
