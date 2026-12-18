//! Port calls across chunk boundaries, over fixtures without a public key.
use binary_jolt_arith::{PortBytecode, PortFixture};
use binary_jolt_isa::{decode_elf, decode_elf_with_mode, BigintFlavour, ImageWords};
use binary_jolt_prover::continuation::assemble_port_fixture;
use binary_jolt_trace::adapt_with_keccak_records;
use binary_jolt_verifier::admission::descriptor::rows;
use common::protected_words::ProtectedWords;
use jolt_program::execution::JoltProgram;

use super::*;
use crate::{port_expansion::compare_port_expansion, segment_replay::record_and_assert_replays};

// keep: (b) port writes reach later chunks, and port-only reads size the receiving chunk.
#[test]
fn port_call_continuation_extents() {
    let mulmod = BigintFlavour::from_slot(0, false).unwrap().word();
    let words = [
        asm::auipc(10, 1),
        asm::addi(11, 10, 0),
        asm::addi(12, 10, 0x100),
        asm::addi(5, 0, 3),
        asm::sd(10, 5, 0),
        mulmod,
        asm::addi(10, 12, 0),
        asm::auipc(11, 4),
        asm::addi(11, 11, -28),
        mulmod,
        asm::jolt_success(),
    ];
    let fixture = PortFixture::new(Configuration::RV64I.with(Addon::Xbigint)).unwrap();
    let profile = fixture.configuration().source_profile();
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program = decode_elf(&elf, &profile).unwrap();
    let pc = program.entry_address;
    let config = MemoryConfig {
        max_untrusted_advice_size: 0,
        heap_size: 0x2100,
        program_size: Some(0x1118),
        ..MemoryConfig::default()
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let lowest = memory.get_lowest_address();
    let layout = Layout::new_with_configuration(4, 6, lowest, fixture.configuration()).unwrap();
    let image = ImageWords::image_words(&program, lowest).unwrap();
    let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture)
        .unwrap()
        .with_continuations()
        .unwrap();
    let source = JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa());
    let domain = memory.max_ram_k().unwrap() as u64;
    let protected = ProtectedWords::new(&memory, pc, bytecode.extent(), domain).unwrap();
    let backend = SourceTracerBackend::for_bytecode(bytecode.bytecode(), DecodeMode::Strict)
        .with_protected_words(protected.clone());
    let inputs = TraceInputs::new(vec![], vec![], vec![], config);
    let serial = record_and_assert_replays(
        &backend,
        &source,
        inputs.clone(),
        bytecode.bytecode(),
        DecodeMode::Strict,
        Some(protected),
    );
    let execution = adapt_with_keccak_records(
        bytecode.bytecode(),
        &image,
        &serial.device.memory_layout,
        pc,
        serial.trace,
    )
    .unwrap();
    let statement = Statement {
        device: serial.device,
        continuation: None,
    };
    let ports = &execution.ports;
    let carried = ((RAM_START_ADDRESS + 0x1100 - lowest) / 8) as usize;
    let high_read = (RAM_START_ADDRESS + 0x4000 - lowest) / 8 + BigintFlavour::WORDS as u64;
    let required = high_read.next_power_of_two().ilog2() as u8;
    assert_eq!(execution.log_K_ram, required);
    let fused = compare_port_expansion(
        &bytecode,
        &statement,
        TraceExponent::literal::<3>(),
        pc,
        &image,
        &backend,
        &source,
        inputs,
        &execution,
    );
    let [first, last] = fused.as_slice() else {
        panic!("expected two planned chunks");
    };
    assert_eq!(
        &first.witness.final_ram()[carried..carried + 4],
        &[9, 0, 0, 0]
    );
    assert!(last.witness.initial_ram().contains(&(carried as u64, 9)));
    assert_eq!(last.witness.final_ram()[carried], 0);
    assert_eq!(last.witness.layout().log_K_ram(), usize::from(required));
    let facts = &execution.facts[..execution.source_rows];
    let assemble = |ports, sizes| {
        assemble_port_fixture(
            &bytecode,
            &statement,
            TraceExponent::literal::<3>(),
            pc,
            &image,
            facts,
            ports,
            &[],
            &[6, 3, 1],
            sizes,
        )
    };
    let chunks = assemble(ports, None).unwrap();
    let [(_, first, saved), (_, middle, carried_snapshot), (last_cut, last, _)] = chunks.as_slice()
    else {
        panic!("expected three chunks");
    };
    assert_eq!(&first.final_ram()[carried..carried + 4], &[9, 0, 0, 0]);
    assert_eq!(ports[1].ports[0].pre_words[0], 9);
    assert!(last.initial_ram().contains(&(carried as u64, 9)));
    assert_eq!(last.final_ram()[carried], 0);
    assert!(ports.iter().map(|port| port.cycle).eq([5, 9]));
    assert_eq!(middle.final_pc(), bytecode.bytecode().pad_pc().unwrap());
    let saved = saved.as_ref().unwrap().identity();
    assert_eq!(saved, carried_snapshot.as_ref().unwrap().identity());
    let pinned = [saved.n(); 3];
    assert_eq!(last_cut.accessed_ram_words(), high_read);
    assert_eq!(last.layout().log_K_ram(), usize::from(required));
    assert!(matches!(
        assemble(ports, Some(&pinned)),
        Err(ChunkingError::RamSize { chunk: 2, .. })
    ));

    let mut malformed = ports.clone();
    malformed[1]
        .ports
        .iter_mut()
        .find_map(|port| port.xor_deltas.as_mut())
        .unwrap()
        .push(0);
    assert!(matches!(
        assemble(&malformed, None),
        Err(ChunkingError::Dimension)
    ));
}

// keep: (b) fixture RAM includes the static image's padded span.
#[test]
fn port_fixture_image_region_sizes_ram() {
    let mut words = [0; 129];
    words[..2].copy_from_slice(&[asm::addi(5, 0, 1), asm::jal(0, 508)]);
    words[128] = asm::jolt_success();
    let fixture = PortFixture::new(Configuration::RV64I.with(Addon::Xbigint)).unwrap();
    let profile = fixture.configuration().source_profile();
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mode = DecodeMode::DataHoles;
    let program = decode_elf_with_mode(&elf, &profile, mode).unwrap();
    let config = MemoryConfig {
        max_input_size: 128,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        program_size: Some(520),
        ..MemoryConfig::default()
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let lowest = memory.get_lowest_address();
    assert_eq!(memory.remapped_word_address(RAM_START_ADDRESS).unwrap(), 32);
    let image = ImageWords::image_words(&program, lowest).unwrap();
    assert!(image.iter().map(|&(index, _)| index).eq([32, 96]));
    let layout = Layout::new_with_configuration(8, 8, lowest, fixture.configuration()).unwrap();
    let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture).unwrap();
    let output = trace_adapt(
        &elf,
        &[],
        &config,
        mode,
        bytecode.bytecode(),
        &image,
        program.entry_address,
    )
    .unwrap();
    let statement = Statement {
        device: output.device,
        continuation: None,
    };
    let execution = output.trace;
    // The trace ends at populated word 96. The fixture pads the 65-word span at word 32.
    assert_eq!(execution.log_K_ram, 7);
    assert_eq!(execution.source_rows, 2);
    let assemble = |sizes| {
        assemble_port_fixture(
            &bytecode,
            &statement,
            TraceExponent::literal::<1>(),
            program.entry_address,
            &image,
            &execution.facts,
            &execution.ports,
            &[],
            &[2],
            sizes,
        )
    };
    assert!(matches!(
        assemble(Some(&[7])),
        Err(ChunkingError::RamSize {
            chunk: 0,
            requested: 7,
            minimum: 8
        })
    ));
    let serial = assemble(None).unwrap();
    assert_eq!(serial[0].1.layout().log_K_ram(), 8);
    let descriptor = rows::fixture(fixture.configuration(), 1).unwrap();
    let preprocessing = Preprocessing::new_descriptor(
        Arc::new(bytecode.bytecode().clone()),
        image,
        MachineConfig::default(),
        (),
        descriptor.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap(),
        program.entry_address,
    )
    .unwrap();
    let actual = expand_chunks(
        ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<1>(),
            None,
            &Default::default(),
        )
        .unwrap(),
        &SourceTracerBackend::for_bytecode(preprocessing.bytecode(), mode),
        &JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa()),
        TraceInputs::new(vec![], vec![], vec![], config),
        |scout| assert_eq!(scout.device(), &statement.device),
    );
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].statement, statement);
    actual[0].witness.assert_matches_serial(&serial[0].1);
}

#[path = "ports/memory.rs"]
mod memory;
