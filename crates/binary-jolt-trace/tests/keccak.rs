#![cfg(feature = "emulator")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and tracing must succeed"
)]

use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::{
    Addon, BaseWords, BitsBuilder, Configuration, LaneWitness, Layout, Variant, Words,
};
use binary_jolt_isa::{
    BigintFlavour, DecodeMode, KeccakCall, PortCall, PortCounts, PortCycle, PortWords, SecondWord,
    SourceTraceRow,
};
use binary_jolt_trace::{
    adapt, adapt_with_keccak_records, preprocess_with_configuration, trace_adapt,
    trace_source_into, AdapterError, FactEmissionError, IncrementalError,
    IncrementalMemoryCallAdapter, MemoryCallBatch, Program,
};
use binary_jolt_tracer::{KeccakTrace, SourceChunk, SourceChunkSink, SourceTracerBackend};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs};
use jolt_riscv::{RamAccess, RamRead};
use std::{convert::Infallible, num::NonZeroUsize};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "shared ISA encoder includes other guest instructions"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

fn prepare(configuration: Configuration, straddle: bool, calls: bool) -> (Vec<u8>, Program) {
    let mut words = vec![
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
    ];
    if straddle {
        words.push(asm::sd(10, 0, 7));
    }
    if configuration.m() {
        words.extend([
            asm::addi(2, 0, 3),
            asm::addi(3, 0, 1),
            asm::addi(4, 0, 5),
            asm::addi(5, 0, 2),
            asm::addi(6, 0, 7),
            asm::addi(7, 0, 4),
            0x0241_0433,
        ]);
    }
    if configuration.zbc() {
        words.push(0x0a41_1433);
    }
    if configuration.xgf128() {
        words.push(0xc062_010b);
    }
    if calls {
        words.extend([
            0xc200_000b,
            0xc200_100b,
            0xc200_200b,
            0xc200_300b,
            asm::addi(0, 0, 0),
        ]);
    }
    words.push(asm::jolt_success());
    prepare_words(configuration, &words)
}

fn prepare_words(configuration: Configuration, words: &[u32]) -> (Vec<u8>, Program) {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    (elf, program)
}

fn source(elf: &[u8], program: &Program) -> KeccakTrace {
    let profile = program.bytecode.configuration().source_profile();
    SourceTracerBackend::for_bytecode(&program.bytecode, DecodeMode::Strict)
        .trace_keccak(
            &JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), profile.base_isa()),
            TraceInputs::new(vec![], vec![], vec![], program.memory_config),
        )
        .unwrap()
        .trace
}

#[derive(Default)]
struct Chunks(Vec<PortChunk>);

type PortChunk = (SourceChunk, Vec<PortCycle>);

impl SourceChunkSink for Chunks {
    type Output = Vec<PortChunk>;
    type Error = Infallible;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Infallible> {
        self.0.push((chunk, Vec::new()));
        Ok(())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Infallible> {
        self.0.push((chunk, ports));
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self::Output, Infallible> {
        Ok(self.0)
    }
}

fn mixed_program() -> (Vec<u8>, Program) {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    prepare_words(
        configuration,
        &[
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
            asm::sd(10, 0, 7),
            KeccakCall::KeccakF.word(),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 32),
            asm::addi(12, 10, 64),
            asm::addi(2, 0, 2),
            asm::addi(3, 0, 7),
            asm::sd(10, 2, 0),
            asm::sd(11, 3, 0),
            BigintFlavour::from_index(0).unwrap().word(),
            asm::addi(10, 10, -768),
            KeccakCall::KeccakF.word(),
            asm::jolt_success(),
        ],
    )
}

fn mixed_source(batch: usize) -> (Program, Vec<PortChunk>) {
    let (elf, program) = mixed_program();
    let chunks = trace_source_into(
        elf,
        TraceInputs::new(vec![], vec![], vec![], program.memory_config),
        DecodeMode::Strict,
        &program.bytecode,
        NonZeroUsize::new(batch).unwrap(),
        Chunks::default(),
    )
    .unwrap()
    .trace;
    (program, chunks)
}

fn post_word(port: &PortWords) -> u64 {
    port.pre_words[0] ^ port.xor_deltas.as_ref().unwrap()[0]
}

#[derive(Default)]
struct PortChunks {
    rows: Vec<SourceTraceRow>,
    ports: Vec<PortCycle>,
}

impl SourceChunkSink for PortChunks {
    type Output = Self;
    type Error = Infallible;

    fn push(&mut self, _: SourceChunk) -> Result<(), Infallible> {
        unreachable!("a port key delivers each chunk with its port calls")
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Infallible> {
        self.rows.extend(chunk.rows);
        self.ports.extend(ports);
        Ok(())
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self, Infallible> {
        Ok(self)
    }
}

// keep: (a) the bounded source entry streams each registered port call's record.
#[test]
fn bounded_source_entry_streams_registered_port_calls() {
    let (elf, program) = mixed_program();
    let collected = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let call_pcs = program
        .bytecode
        .decoded_rows()
        .iter()
        .filter(|row| row.call.is_some())
        .map(|row| row.pc)
        .collect::<Vec<_>>();
    assert_eq!(call_pcs.len(), 3);
    for batch in [8, 32] {
        let bounded = trace_source_into(
            elf.clone(),
            TraceInputs::new(vec![], vec![], vec![], program.memory_config),
            DecodeMode::Strict,
            &program.bytecode,
            NonZeroUsize::new(batch).unwrap(),
            PortChunks::default(),
        )
        .unwrap();
        assert_eq!(bounded.device, collected.device);
        assert_eq!(bounded.final_memory, collected.final_memory);
        let trace = &bounded.trace;
        assert_eq!(trace.rows.len(), bounded.dimensions.trace_length);
        assert_eq!(
            trace
                .ports
                .iter()
                .map(|port| trace.rows[port.cycle].pc())
                .collect::<Vec<_>>(),
            call_pcs
        );
        assert_eq!(
            trace
                .ports
                .iter()
                .map(|port| (port.call, &port.ports))
                .collect::<Vec<_>>(),
            collected
                .trace
                .ports
                .iter()
                .map(|port| (port.call, &port.ports))
                .collect::<Vec<_>>()
        );
        let state = &trace.ports[0].ports[0];
        assert_eq!(
            state.pre_words[0] ^ state.xor_deltas.as_ref().unwrap()[0],
            0xf125_8f79_40e1_dde7
        );
    }
}

// keep: (a) the observed executor's trace adapts each port call to its expanded cycle.
#[test]
fn observed_keccak_trace_adapts_port_records_to_expanded_cycles() {
    let configuration = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let (elf, program) = prepare(configuration, true, true);
    let inputs = TraceInputs::new(vec![], vec![], vec![], program.memory_config);
    let mut trace = KeccakTrace::default();
    let observed = SourceTracerBackend::for_bytecode(&program.bytecode, DecodeMode::Strict)
        .try_execute_precompiles_observed(
            &JoltProgram::from_elf_bytes_with_profile(
                elf.clone(),
                configuration.source_profile().base_isa(),
            ),
            inputs,
            |_, row, second| {
                trace.rows.push(row);
                trace.second_words.extend(second);
                Ok(())
            },
            |record| trace.ports.push(record),
            true,
        )
        .unwrap();
    trace.records = Some(observed.trace);
    assert_ne!(trace.second_words, [] as [SecondWord; 0]);
    let adapted = adapt_with_keccak_records(
        &program.bytecode,
        &program.image,
        &MemoryLayout::try_new(&program.memory_config).unwrap(),
        program.entry_pc,
        trace,
    )
    .unwrap();
    let collected = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap()
    .trace;
    assert_eq!(adapted.ports.len(), KeccakCall::ALL.len());
    assert_eq!(adapted.ports, collected.ports);
    assert_eq!(adapted.facts, collected.facts);
    let records = adapted.precompile_records.unwrap().keccak;
    assert_eq!(records.len(), KeccakCall::ALL.len());
    assert_eq!(records, collected.precompile_records.unwrap().keccak);
    for (record, port) in records.iter().zip(&adapted.ports) {
        assert_eq!(record.cycle, port.cycle);
        let fact = &adapted.facts[port.cycle];
        let row = &program.bytecode.rows()[fact.bytecode_index as usize];
        assert_eq!(row.variant, Some(Variant::ADVICE));
        assert_eq!(u64::from(port.call.advice_code()), row.imm);
    }
}

// keep: (a) mixed calls retain source order, their adapted cycles and their word results.
#[test]
fn mixed_call_batches_preserve_port_order_and_adapted_cycles() {
    for width in [8, 32] {
        let (program, chunks) = mixed_source(width);
        let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
        let mut facts = Vec::new();
        let mut ports = Vec::new();
        let mut adapter = IncrementalMemoryCallAdapter::new(
            &program.bytecode,
            &program.image,
            memory,
            program.entry_pc,
            |batch: MemoryCallBatch<'_>| -> Result<(), FactEmissionError<Infallible>> {
                facts.extend_from_slice(batch.facts);
                ports.extend_from_slice(batch.ports);
                Ok(())
            },
        )
        .unwrap();
        let raw_rows: usize = chunks.iter().map(|(chunk, _)| chunk.rows.len()).sum();
        assert_eq!(
            chunks
                .iter()
                .map(|(chunk, _)| chunk.second_words.len())
                .sum::<usize>(),
            1
        );
        let source_cycles: Vec<_> = chunks
            .iter()
            .flat_map(|(_, ports)| ports.iter().map(|port| port.cycle))
            .collect();
        for (chunk, mut ports) in chunks {
            adapter.push_with_ports(&chunk, &mut ports).unwrap();
        }
        let (summary, _) = adapter.finish().unwrap();
        assert_eq!(summary.source_rows, facts.len());
        assert_eq!(summary.source_rows, raw_rows);
        assert_eq!(
            ports.iter().map(|port| port.cycle).collect::<Vec<_>>(),
            source_cycles
        );
        let keccak = PortCall::Keccak(KeccakCall::KeccakF);
        let bigint = PortCall::Bigint(BigintFlavour::from_index(0).unwrap());
        assert_eq!(
            ports.iter().map(|port| port.call).collect::<Vec<_>>(),
            [keccak, bigint, keccak]
        );
        assert_eq!(post_word(&ports[0].ports[0]), 0xf125_8f79_40e1_dde7);
        assert_eq!(post_word(&ports[1].ports[2]), 14);
        assert_eq!(post_word(&ports[2].ports[0]), 0xf125_8f79_40e1_dde7);
        for port in &ports {
            let fact = &facts[port.cycle];
            let row = &program.bytecode.rows()[fact.bytecode_index as usize];
            assert_eq!(row.variant, Some(Variant::ADVICE));
            assert_eq!(row.imm, u64::from(port.call.advice_code()));
            assert_eq!(fact.rd_pre_value, fact.rd_post_value);
        }
    }
}

// keep: (e) a call's output record must match its canonical source base and write geometry.
#[test]
fn bigint_port_record_must_match_its_source_operands_after_keccak() {
    let corruptions: [fn(&mut PortCycle); 6] = [
        |port: &mut PortCycle| port.ports[2].first_address += 8,
        |port: &mut PortCycle| port.ports[2].xor_deltas = None,
        |port: &mut PortCycle| {
            let _ = port.ports[2].pre_words.pop();
        },
        |port: &mut PortCycle| {
            let _ = port.ports.pop();
        },
        |port: &mut PortCycle| port.ports.push(port.ports[2].clone()),
        |port: &mut PortCycle| port.ports[2].first_address = u64::MAX,
    ];
    for corrupt in corruptions {
        let (program, mut chunks) = mixed_source(8);
        let (chunk, ports) = &mut chunks[1];
        let port = &mut ports[0];
        assert!(matches!(port.call, PortCall::Bigint(_)));
        corrupt(port);
        let cycle = port.cycle;
        assert!(cycle >= chunk.first_cycle);
        assert!(matches!(
            reject_second_batch(&program, &mut chunks),
            Err(IncrementalError::Adapter(AdapterError::BigintCall { cycle: actual })) if actual == cycle
        ));
    }
}

// keep: (e) a port record cannot be supplied before its source cycle enters the adapter.
#[test]
fn bigint_port_record_must_fit_in_its_source_batch() {
    let (program, mut chunks) = mixed_source(8);
    let (chunk, ports) = &mut chunks[1];
    let cycle = ports[0].cycle;
    chunk.rows.truncate(cycle - chunk.first_cycle);
    assert!(matches!(
        reject_second_batch(&program, &mut chunks),
        Err(IncrementalError::Adapter(AdapterError::BigintCall { cycle: actual })) if actual == cycle
    ));
}

#[test]
fn empty_batch_rejects_records_without_source_cycles() {
    let (program, chunks) = mixed_source(8);
    let (first, first_ports) = &chunks[0];
    let (second, second_ports) = &chunks[1];
    assert_ne!(first.second_words, [] as [SecondWord; 0]);
    let empty = || SourceChunk {
        ordinal: 1,
        first_cycle: second.first_cycle,
        rows: Vec::new(),
        second_words: Vec::new(),
        gf_pairs: Vec::new(),
    };
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let push = |chunk: SourceChunk, mut ports: Vec<PortCycle>| {
        let mut adapter = IncrementalMemoryCallAdapter::new(
            &program.bytecode,
            &program.image,
            memory.clone(),
            program.entry_pc,
            |_| Ok::<_, FactEmissionError<Infallible>>(()),
        )
        .unwrap();
        adapter
            .push_with_ports(first, &mut first_ports.clone())
            .unwrap();
        adapter.push_with_ports(&chunk, &mut ports)
    };
    push(empty(), Vec::new()).unwrap();
    assert!(matches!(
        push(
            SourceChunk {
                second_words: first.second_words.clone(),
                ..empty()
            },
            Vec::new()
        ),
        Err(IncrementalError::Adapter(AdapterError::SecondWordOrder))
    ));
    assert!(matches!(
        push(empty(), first_ports.clone()),
        Err(IncrementalError::Adapter(AdapterError::KeccakCall { cycle }))
            if cycle == first_ports[0].cycle
    ));
    assert!(matches!(
        push(empty(), second_ports.clone()),
        Err(IncrementalError::Adapter(AdapterError::BigintCall { cycle }))
            if cycle == second_ports[0].cycle
    ));
}

fn reject_second_batch(
    program: &Program,
    chunks: &mut [PortChunk],
) -> Result<(), IncrementalError<Infallible>> {
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let mut adapter = IncrementalMemoryCallAdapter::new(
        &program.bytecode,
        &program.image,
        memory,
        program.entry_pc,
        |_| Ok::<_, FactEmissionError<Infallible>>(()),
    )
    .unwrap();
    let [(first, first_ports), (second, second_ports), ..] = chunks else {
        unreachable!("fixture has two nonempty chunks");
    };
    assert_eq!(first_ports.len(), 1);
    adapter.push_with_ports(first, first_ports).unwrap();
    adapter.push_with_ports(second, second_ports)
}

// keep: (a) calls retain their RAM ports and valid row witnesses beside a fused straddle.
#[test]
fn port_records_and_cycle_rows_survive_memory_expansion() {
    for configuration in [
        Configuration::RV64I.with(Addon::Xkeccak),
        Configuration::RV64I
            .with(Addon::Xkeccak)
            .with(Addon::Zicclsm),
        Configuration::ALL_ON,
    ] {
        let straddle = configuration.zicclsm();
        let (elf, program) = prepare(configuration, straddle, true);
        let output = trace_adapt(
            &elf,
            &[],
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        let ports = &output.trace.ports;
        assert_eq!(ports.len(), 4);
        assert_eq!(post_word(&ports[0].ports[0]), 0xf125_8f79_40e1_dde7);
        let word_counts: Vec<Vec<_>> = ports
            .iter()
            .map(|port| {
                port.ports
                    .iter()
                    .map(|words| words.pre_words.len())
                    .collect()
            })
            .collect();
        assert_eq!(
            word_counts,
            [vec![25], vec![25, 17], vec![4, 4, 4], vec![4, 4, 4]]
        );
        let raw = source(&elf, &program);
        assert_eq!(raw.ports.len(), ports.len());
        assert_eq!(output.trace.slow_path_cycles, 0);
        assert_eq!(output.trace.straddles.len(), usize::from(straddle));
        for (record, raw) in ports.iter().zip(raw.ports) {
            assert_eq!(record.cycle, raw.cycle);
            assert_eq!(record.call, raw.call);
            assert_eq!(record.ports, raw.ports);
        }
        let layout = Layout::new_with_configuration(
            program.bytecode.log_K(),
            usize::from(output.trace.log_K_ram),
            program.bytecode.lowest_address(),
            configuration,
        )
        .unwrap();
        let builder = BitsBuilder::new(&layout, &program.bytecode).unwrap();
        let mut straddles = output.trace.straddles.iter().peekable();
        for (cycle, fact) in output.trace.facts.iter().enumerate() {
            let row = &program.bytecode.rows()[fact.bytecode_index as usize];
            let bits = builder.bits_row(fact).unwrap();
            let mut words = Words::compute(&layout, row, &BaseWords::from_facts(fact), &bits);
            if straddles.next_if(|record| record.cycle == cycle).is_some() {
                words.control_residual ^= 1 << CrossingControl::BIT;
            }
            layout.check_one_hot(&bits).unwrap();
            LaneWitness::assemble(&words).lane_values().check().unwrap();
        }
    }
}

// keep: (e) the adapter accepts exactly one matching port record per call row.
#[test]
fn missing_duplicate_wrong_flavour_and_out_of_range_keccak_ports_reject() {
    let (elf, program) = prepare(Configuration::RV64I.with(Addon::Xkeccak), false, true);
    let trace = source(&elf, &program);
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let adapt_ports = |rows: &[SourceTraceRow], ports| {
        adapt_with_keccak_records(
            &program.bytecode,
            &program.image,
            &memory,
            program.entry_pc,
            KeccakTrace {
                rows: rows.to_vec(),
                ports,
                ..KeccakTrace::default()
            },
        )
    };
    assert!(adapt_ports(&trace.rows, trace.ports.clone()).is_ok());
    let first = trace.ports[0].cycle;
    assert!(matches!(
        adapt(&program.bytecode, &program.image, &memory, program.entry_pc, &trace.rows, &[]),
        Err(AdapterError::KeccakCall { cycle }) if cycle == first
    ));
    assert!(matches!(
        adapt_ports(&trace.rows, Vec::new()),
        Err(AdapterError::KeccakCall { cycle }) if cycle == first
    ));
    let mut missing = trace.ports.clone();
    let second = missing.remove(1).cycle;
    assert!(matches!(
        adapt_ports(&trace.rows, missing),
        Err(AdapterError::KeccakCall { cycle }) if cycle == second
    ));
    let mut duplicate = trace.ports.clone();
    duplicate.insert(0, duplicate[0].clone());
    assert!(matches!(
        adapt_ports(&trace.rows, duplicate),
        Err(AdapterError::KeccakCall { cycle }) if cycle == first
    ));
    let mut wrong = trace.ports.clone();
    let sha3 = wrong[2].cycle;
    wrong[2].call = PortCall::Keccak(KeccakCall::Keccak256_64);
    assert!(matches!(
        adapt_ports(&trace.rows, wrong),
        Err(AdapterError::KeccakCall { cycle }) if cycle == sha3
    ));
    let mut moved = trace.ports.clone();
    moved[0].cycle -= 1;
    assert!(matches!(
        adapt_ports(&trace.rows, moved),
        Err(AdapterError::KeccakCall { cycle }) if cycle == first - 1
    ));
    let row = trace.rows[first];
    let registers = row.registers();
    let mut changed_rd = registers;
    changed_rd.rd.as_mut().unwrap().post_value ^= 1;
    let read = RamRead {
        address: row.rs1_value(),
        value: 0,
    };
    for (next_pc, registers, ram) in [
        (row.next_pc(), changed_rd, row.ram_access()),
        (row.next_pc() + 4, registers, row.ram_access()),
        (row.next_pc(), registers, RamAccess::Read(read)),
    ] {
        let mut rows = trace.rows.clone();
        rows[first] =
            SourceTraceRow::new(row.instruction_index(), row.pc(), next_pc, registers, ram);
        assert!(matches!(
            adapt_ports(&rows, trace.ports.clone()),
            Err(AdapterError::KeccakCall { cycle }) if cycle == first
        ));
    }
    let mut rows = trace.rows.clone();
    let mut registers = row.registers();
    registers.rs1.as_mut().unwrap().value += 1;
    rows[first] = SourceTraceRow::new(
        row.instruction_index(),
        row.pc(),
        row.next_pc(),
        registers,
        row.ram_access(),
    );
    let mut unaligned = trace.ports.clone();
    unaligned[0].ports[0].first_address += 1;
    assert!(matches!(
        adapt_ports(&rows, unaligned),
        Err(AdapterError::KeccakCall { cycle }) if cycle == first
    ));
}

// keep: (e) out-of-batch caller geometry receives a typed adapter error.
#[test]
fn port_source_cycle_never_panics() {
    let (elf, program) = prepare(Configuration::RV64I.with(Addon::Xkeccak), false, true);
    let trace = source(&elf, &program);
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    for cycle in [trace.rows.len(), usize::MAX]
        .into_iter()
        .chain((1..64).map(|step| trace.rows.len().saturating_add(usize::MAX / step)))
    {
        let mut ports = trace.ports.clone();
        ports[0].cycle = cycle;
        assert!(matches!(
            adapt_with_keccak_records(
                &program.bytecode,
                &program.image,
                &memory,
                program.entry_pc,
                KeccakTrace { rows: trace.rows.clone(), ports, ..KeccakTrace::default() },
            ),
            Err(AdapterError::KeccakCall { cycle: rejected }) if rejected == cycle
        ));
    }
}

// keep: (a) a suffix begins immediately at a port call and retains its port words.
#[test]
fn continuation_after_complete_call_rebases_port_cycle_without_nonce() {
    let (elf, program) = prepare_words(
        Configuration::RV64I.with(Addon::Xkeccak),
        &[
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
            0xc200_000b,
            0xc200_000b,
            asm::jolt_success(),
        ],
    );
    let mut raw = source(&elf, &program);
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let adapt = |entry_pc, trace| {
        adapt_with_keccak_records(&program.bytecode, &program.image, &memory, entry_pc, trace)
    };
    assert_eq!(raw.ports.len(), 2);
    let start = raw.ports[1].cycle;
    assert_eq!(start, raw.ports[0].cycle + 1);
    let whole = adapt(
        program.entry_pc,
        KeccakTrace {
            rows: raw.rows.clone(),
            ports: raw.ports.clone(),
            ..KeccakTrace::default()
        },
    )
    .unwrap();
    let mut call = raw.ports.pop().unwrap();
    call.cycle = 0;
    let execution = adapt(
        raw.rows[start].pc(),
        KeccakTrace {
            rows: raw.rows[start..].to_vec(),
            ports: vec![call.clone()],
            ..KeccakTrace::default()
        },
    )
    .unwrap();
    assert_eq!(execution.ports, [call]);
    assert_eq!(execution.ports[0].ports, whole.ports[1].ports);
    assert_eq!(
        execution.facts[0].rd_pre_value,
        execution.facts[0].rd_post_value
    );
}

#[test]
fn trailing_second_word_after_complete_power_of_two_call_is_rejected() {
    let (elf, program) = prepare_words(
        Configuration::RV64I.with(Addon::Xkeccak),
        &[
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
            asm::addi(0, 0, 0),
            asm::addi(0, 0, 0),
            0xc200_000b,
            asm::jolt_success(),
        ],
    );
    let mut raw = source(&elf, &program);
    assert_eq!(raw.ports.len(), 1);
    assert_eq!(raw.rows.len(), 8);
    assert_eq!(raw.ports[0].cycle + 1, raw.rows.len());
    let memory = MemoryLayout::try_new(&program.memory_config).unwrap();
    let adapt = |trace| {
        adapt_with_keccak_records(
            &program.bytecode,
            &program.image,
            &memory,
            program.entry_pc,
            trace,
        )
    };
    assert!(adapt(KeccakTrace {
        rows: raw.rows.clone(),
        ports: raw.ports.clone(),
        ..KeccakTrace::default()
    })
    .is_ok());
    let call = raw.ports[0].clone();
    assert!(matches!(
        adapt(KeccakTrace {
            rows: raw.rows.clone(),
            ports: vec![call.clone(), call.clone()],
            ..KeccakTrace::default()
        }),
        Err(AdapterError::KeccakCall { cycle }) if cycle == call.cycle
    ));
    let trailing = SecondWord {
        row: raw.rows.len() as u64,
        pre_value: 0,
        post_value: 0,
    };
    raw.second_words.push(trailing);
    assert!(matches!(adapt(raw), Err(AdapterError::SecondWordOrder)));
    assert!(matches!(
        adapt(KeccakTrace {
            second_words: vec![trailing],
            ..KeccakTrace::default()
        }),
        Err(AdapterError::SecondWordOrder)
    ));
}

#[test]
fn enabled_empty_family_has_no_records() {
    let (elf, program) = prepare(Configuration::RV64I.with(Addon::Xkeccak), false, false);
    let output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert_eq!(output.trace.ports, [] as [PortCycle; 0]);
}

#[test]
fn compiled_guest_intrinsics_use_all_four_implicit_abis() {
    let elf = include_bytes!("fixtures/keccak.elf");
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let program = preprocess_with_configuration(
        elf,
        MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 65536,
            heap_size: 4096,
            program_size: None,
        },
        DecodeMode::Strict,
        configuration,
    )
    .unwrap();
    let output = trace_adapt(
        elf,
        &7_u64.to_le_bytes(),
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    // Frozen from the spec's scalar reference and Python hashlib SHA3-256.
    assert_eq!(
        output.device.outputs,
        0x7b17_e827_d294_fa3e_u64.to_le_bytes()
    );
    let calls: Vec<_> = output.trace.ports.iter().map(|port| port.call).collect();
    assert_eq!(calls, KeccakCall::ALL.map(PortCall::Keccak));
}

#[test]
fn compiled_permutation_guests_match_frozen_reference_outputs() {
    for (elf, configuration) in [
        (
            include_bytes!("fixtures/keccak-permutations.elf").as_slice(),
            Configuration::RV64I.with(Addon::Xkeccak),
        ),
        (
            include_bytes!("fixtures/software-keccak-permutations.elf").as_slice(),
            Configuration::RV64I,
        ),
    ] {
        let program = preprocess_with_configuration(
            elf,
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 65536,
                heap_size: 4096,
                program_size: None,
            },
            DecodeMode::Strict,
            configuration,
        )
        .unwrap();
        for (count, expected) in [
            (0_u64, 0_u64),
            (1, 0xf125_8f79_40e1_dde7),
            (2, 0x2d5c_954d_f96e_cb3c),
        ] {
            let output = trace_adapt(
                elf,
                &count.to_le_bytes(),
                &program.memory_config,
                DecodeMode::Strict,
                &program.bytecode,
                &program.image,
                program.entry_pc,
            )
            .unwrap();
            assert!(!output.device.panic);
            assert_eq!(output.device.outputs, expected.to_le_bytes());
            assert_eq!(
                output.trace.ports.len(),
                if configuration.xkeccak() {
                    count as usize
                } else {
                    0
                }
            );
        }
    }
}
