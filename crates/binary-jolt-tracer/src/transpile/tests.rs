use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};
use std::{mem::MaybeUninit, path::PathBuf, time::Duration};

use binary_jolt_arith::Configuration;
use binary_jolt_isa::{
    decode_elf, DecodeMode, SourceExecutionError, SourceTraceError, SourceTraceRow,
};
use blake3::Hasher;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::{TraceError, TraceInputs, TraceOutput};
use jolt_riscv::{RamAccess, RamRead, SourceInstructionKind as Kind, JOLT_SUCCESS_WORD};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::ThreadPoolBuilder;

use crate::BinaryJoltProgram;

use super::{
    interpreter_emit_into, interpreter_execute, RegisterBoundary, RowSink, SourceExecution,
    TraceLogConfig, TraceLogSummary, TraceLogWindow, TranspileError, TranspiledProgram,
    WindowHeader,
};
use crate::SourceTracerBackend;
use tracer::{
    create_emulator,
    emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder},
};

const ENTRY: u64 = 0x8000_0000;
const HALT: u32 = JOLT_SUCCESS_WORD;
const CHUNK: usize = 1 << 18;

// RISC-V unprivileged ISA instruction formats; these helpers only encode
// fixtures. SourceTracerBackend supplies every transition and error oracle.
pub(super) fn immediate(opcode: u32, funct3: u32, rd: u8, rs1: u8, value: i32) -> u32 {
    ((value as u32 & 0xfff) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

fn register(opcode: u32, funct3: u32, funct7: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (funct7 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

pub(super) fn store(funct3: u32, rs1: u8, rs2: u8, value: i32) -> u32 {
    let value = value as u32 & 0xfff;
    ((value >> 5) << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | ((value & 31) << 7)
        | 0x23
}

fn branch(funct3: u32, rs1: u8, rs2: u8, value: i32) -> u32 {
    let value = value as u32;
    ((value & 0x1000) << 19)
        | ((value & 0x7e0) << 20)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | ((value & 0x1e) << 7)
        | ((value & 0x800) >> 4)
        | 0x63
}

fn jump(rd: u8, value: i32) -> u32 {
    let value = value as u32;
    ((value & 0x100000) << 11)
        | ((value & 0x7fe) << 20)
        | ((value & 0x800) << 9)
        | (value & 0xff000)
        | (u32::from(rd) << 7)
        | 0x6f
}

pub(super) struct Fixture {
    words: Vec<u32>,
    pub(super) inputs: TraceInputs,
}

impl Fixture {
    pub(super) fn new() -> Self {
        Self {
            words: Vec::new(),
            inputs: TraceInputs::new(
                vec![0x80, 0xff, 0x01, 0x90, 0x67, 0x45, 0x23, 0x81],
                vec![0xab, 0xcd],
                vec![0xef, 0x81],
                MemoryConfig {
                    program_size: Some(0x1000),
                    heap_size: 0x2000,
                    stack_size: 0x1000,
                    max_input_size: 8,
                    max_output_size: 0x2000,
                    max_trusted_advice_size: 8,
                    max_untrusted_advice_size: 8,
                },
            ),
        }
    }

    fn layout(&self) -> MemoryLayout {
        MemoryLayout::new(&self.inputs.memory_config)
    }

    fn pc(&self) -> u64 {
        ENTRY + self.words.len() as u64 * INSTRUCTION_BYTES
    }

    fn address(&mut self, rd: u8, address: u64) {
        let upper = (address + 0x800) & !0xfff;
        self.words.extend([
            upper as u32 | (u32::from(rd) << 7) | 0x37,
            immediate(0x13, 1, rd, rd, 32),
            immediate(0x13, 5, rd, rd, 32),
            immediate(0x13, 0, rd, rd, address.wrapping_sub(upper) as i32),
        ]);
    }

    fn program(&self) -> BinaryJoltProgram {
        BinaryJoltProgram::from_elf_bytes_with_profile(
            build_elf64(&self.words, &[], StrtabOrder::GnuLd),
            Configuration::RV64I.source_profile(),
        )
    }

    fn chunk_loop(&mut self, iterations: u32) {
        self.address(31, self.layout().output_start);
        let upper = (iterations + 0x800) & !0xfff;
        self.words.extend([
            upper | (3 << 7) | 0x37,
            immediate(0x13, 0, 3, 3, iterations.wrapping_sub(upper) as i32),
            immediate(0x13, 0, 0, 0, 0),
            immediate(0x13, 0, 3, 3, -1),
            store(3, 31, 3, 0),
            branch(1, 3, 0, -8),
        ]);
    }

    fn check(mut self) -> TraceOutput<Vec<SourceTraceRow>> {
        self.words.push(HALT);
        compare(&self.program(), &self.inputs)
    }

    fn error(self, expected: SourceTraceError) {
        self.error_with_capacity(expected, 128);
    }

    fn error_with_capacity(mut self, expected: SourceTraceError, capacity: usize) {
        self.words.push(HALT);
        let program = self.program();
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let error = pool.install(|| {
            SourceTracerBackend::default()
                .trace(&program, self.inputs.clone())
                .unwrap_err()
        });
        let SourceExecutionError::Source(error) = error else {
            panic!("interpreter did not return a source execution error");
        };
        assert_eq!(error, expected);
        let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
        let mut window = vec![MaybeUninit::uninit(); capacity];
        poison_rows(&mut window);
        for result in [
            native.execute(&program, self.inputs.clone()).map(|_| ()),
            stream(
                &native,
                &program,
                &self.inputs,
                capacity.max(2).next_power_of_two(),
                |_| {},
            )
            .map(|_| ()),
            native
                .emit_into(&program, self.inputs.clone(), &mut window)
                .map(|_| ()),
        ] {
            let TranspileError::Trace(SourceExecutionError::Source(actual)) = result.unwrap_err()
            else {
                panic!("native execution did not return the canonical source error");
            };
            assert_eq!(actual, error);
            assert_eq!(actual, expected);
        }
        let mut reference =
            SourceExecution::new(&program, self.inputs.clone(), DecodeMode::Strict).unwrap();
        let mut prefix = Vec::new();
        let actual = reference
            .program
            .run_steps(
                &mut reference.cpu,
                &mut reference.dimensions,
                RowSink::Vec(&mut prefix),
                None,
            )
            .unwrap_err();
        assert_eq!(actual, expected);
        let registers = reference.cpu.x;
        let pc = reference.cpu.read_pc();
        let reference = reference.into_output(prefix);
        for mode in 0..2 {
            let mut execution = native.initialize(&program, self.inputs.clone()).unwrap();
            poison_rows(&mut window);
            let result = match mode {
                0 => native.run(&mut execution, None, usize::MAX),
                _ => native.run(&mut execution, Some(&mut window), capacity),
            };
            let TranspileError::Trace(SourceExecutionError::Source(actual)) = result.unwrap_err()
            else {
                panic!("native run did not return the canonical source error");
            };
            assert_eq!(actual, expected);
            assert_eq!(execution.cpu.x, registers);
            assert_eq!(execution.cpu.read_pc(), pc);
            compare_metadata(&execution.into_output(()), &reference);
            if mode == 1 {
                compare_rows(
                    &initialized_rows(&window, reference.trace.len()),
                    &reference.trace,
                );
            }
        }
    }
}

fn compare_metadata<T>(actual: &TraceOutput<T>, expected: &TraceOutput<Vec<SourceTraceRow>>) {
    assert_eq!(actual.dimensions, expected.dimensions);
    assert_eq!(actual.device, expected.device);
    assert_eq!(actual.final_memory, expected.final_memory);
    assert_eq!(actual.advice_tape, expected.advice_tape);
}

fn compare_rows(actual: &[SourceTraceRow], expected: &[SourceTraceRow]) {
    assert_eq!(actual, expected, "source rows differ");
    assert_eq!(std::mem::size_of::<SourceTraceRow>(), 80);
    assert_eq!(row_bytes(actual), row_bytes(expected));
}

fn row_bytes(rows: &[SourceTraceRow]) -> &[u8] {
    // SAFETY: repr(C) SourceTraceRow has nine u64s, one u32 and four u8s,
    // exactly 80 initialized bytes with no padding, and both slices are live.
    unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), std::mem::size_of_val(rows)) }
}

fn poison_rows(window: &mut [MaybeUninit<SourceTraceRow>]) {
    // SAFETY: SourceTraceRow contains only integers; every bit pattern is valid.
    // Initializing all 80 bytes also makes a missing write safe to inspect. Its
    // odd poisoned PC cannot match an aligned source instruction.
    unsafe {
        std::ptr::write_bytes(
            window.as_mut_ptr().cast::<u8>(),
            0xa5,
            std::mem::size_of_val(window),
        );
    }
}

fn initialized_rows(window: &[MaybeUninit<SourceTraceRow>], count: usize) -> Vec<SourceTraceRow> {
    window
        .iter()
        .take(count)
        // SAFETY: comparison buffers are initialized with poison or canaries before emission.
        .map(|row| unsafe { row.assume_init() })
        .collect()
}

fn stream(
    native: &TranspiledProgram,
    program: &BinaryJoltProgram,
    inputs: &TraceInputs,
    rows: usize,
    consume: impl FnMut(TraceLogWindow<'_>),
) -> Result<TraceOutput<TraceLogSummary>, TranspileError> {
    let layout = MemoryLayout::new(&inputs.memory_config);
    let ram_words =
        ((layout.heap_end - layout.get_lowest_address()) as usize / 8).next_power_of_two();
    let config = TraceLogConfig::with_geometry(rows, ram_words, 1024, 2)?;
    stream_config(native, program, inputs, config, consume)
}

fn stream_config(
    native: &TranspiledProgram,
    program: &BinaryJoltProgram,
    inputs: &TraceInputs,
    config: TraceLogConfig,
    mut consume: impl FnMut(TraceLogWindow<'_>),
) -> Result<TraceOutput<TraceLogSummary>, TranspileError> {
    let mut a = vec![0; config.slot_bytes()];
    let mut b = vec![0; config.slot_bytes()];
    native
        .timed_trace_log(
            program,
            inputs.clone(),
            config,
            [&mut a, &mut b],
            |window| {
                consume(window);
                Ok(())
            },
        )
        .map(|(output, _)| output)
}

fn compare_trace_log(
    native: &TranspiledProgram,
    program: &BinaryJoltProgram,
    inputs: &TraceInputs,
    expected: &TraceOutput<Vec<SourceTraceRow>>,
) {
    let mut initial = create_emulator(
        program.elf_bytes(),
        None,
        &inputs.inputs,
        &inputs.untrusted_advice,
        &inputs.trusted_advice,
        &inputs.memory_config,
        None,
    );
    let cpu = initial.get_mut_cpu();
    let layout = cpu.mmu.jolt_device.as_ref().unwrap().memory_layout.clone();
    let lowest = layout.get_lowest_address();
    let ram_words = ((layout.heap_end - lowest) as usize / 8).next_power_of_two();
    let ram_len = cpu.mmu.memory.memory.data.get_num_doublewords();
    let mut ram: Vec<_> = (0..ram_words)
        .map(|i| {
            let address = lowest + i as u64 * 8;
            if address >= ENTRY && (address - ENTRY) / 8 >= ram_len as u64 {
                0
            } else {
                cpu.mmu.load_doubleword_raw(address)
            }
        })
        .collect();
    let mut registers: [u64; 32] = std::array::from_fn(|i| cpu.x[i] as u64);
    let mut cursor = 0;
    let mut memory_count = 0;
    let mut previous = None;
    let mut value_bytes = 0;
    let output = stream(
        native,
        program,
        inputs,
        expected.trace.len().max(2).next_power_of_two(),
        |window| {
            assert_eq!(window.header.first_row as usize, cursor);
            if let Some(last) = previous.take() {
                assert_eq!(window.boundary(0), Some(last));
            }
            let old: Vec<_> = window.old_words().collect();
            let source = &expected.trace[cursor..cursor + window.header.rows as usize];
            assert_eq!(
                old,
                source
                    .iter()
                    .filter(|r| !matches!(r.ram_access(), RamAccess::NoOp))
                    .map(SourceTraceRow::ram_pre_value)
                    .collect::<Vec<_>>()
            );
            value_bytes += old.len() * 8;
            for (chunk, rows) in source.chunks(window.header.chunk_rows as usize).enumerate() {
                assert_eq!(
                    window.boundary(chunk),
                    Some(RegisterBoundary {
                        registers: registers[1..].try_into().unwrap(),
                        pc: rows[0].pc(),
                        ram_zero: ram[0],
                        memory_count,
                        row: None,
                    })
                );
                for row in rows {
                    if !matches!(row.ram_access(), RamAccess::NoOp) {
                        memory_count += 1;
                        ram[((row.ram_address() - lowest) / 8) as usize] = row.ram_post_value();
                    }
                    if let Some(write) = row.registers().rd {
                        registers[write.register as usize] = write.post_value;
                    }
                }
            }
            cursor += source.len();
            let end = window.boundary(window.header.chunks as usize).unwrap();
            assert_eq!(end.registers, registers[1..]);
            assert_eq!(end.pc, source.last().unwrap().next_pc());
            assert_eq!(end.ram_zero, ram[0]);
            assert_eq!(end.memory_count, memory_count);
            previous = Some(end);
        },
    )
    .unwrap();
    assert_eq!(cursor, expected.trace.len());
    assert_eq!(output.dimensions, expected.dimensions);
    assert_eq!(output.device, expected.device);
    assert_eq!(output.advice_tape, expected.advice_tape);
    assert!(output.final_memory.is_none());
    assert_eq!(output.trace.final_ram, ram);
    assert_eq!(output.trace.memory_instructions, memory_count);
    assert_eq!(output.trace.value_bytes, value_bytes as u64);
    assert_eq!(
        output.trace.final_pc,
        expected.trace.last().map_or(ENTRY, SourceTraceRow::next_pc)
    );
}

fn compare(program: &BinaryJoltProgram, inputs: &TraceInputs) -> TraceOutput<Vec<SourceTraceRow>> {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let expected = pool.install(|| {
        SourceTracerBackend::default()
            .trace(program, inputs.clone())
            .unwrap()
    });
    let native = TranspiledProgram::compile(program, DecodeMode::Strict).unwrap();
    compare_metadata(&native.execute(program, inputs.clone()).unwrap(), &expected);
    compare_trace_log(&native, program, inputs, &expected);
    compare_metadata(
        &interpreter_execute(program, inputs.clone(), DecodeMode::Strict).unwrap(),
        &expected,
    );
    let mut window = vec![MaybeUninit::uninit(); expected.trace.len()];
    assert!(expected
        .trace
        .iter()
        .all(|row| Stride::FULL.is_text_pc(row.pc())));
    poison_rows(&mut window);
    let reference_emitted =
        interpreter_emit_into(program, inputs.clone(), DecodeMode::Strict, &mut window).unwrap();
    compare_metadata(&reference_emitted, &expected);
    assert_eq!(reference_emitted.trace, expected.trace.len());
    compare_rows(
        &initialized_rows(&window, reference_emitted.trace),
        &expected.trace,
    );
    poison_rows(&mut window);
    let emitted = native
        .emit_into(program, inputs.clone(), &mut window)
        .unwrap();
    compare_metadata(&emitted, &expected);
    assert_eq!(emitted.trace, expected.trace.len());
    compare_rows(&initialized_rows(&window, emitted.trace), &expected.trace);
    expected
}

mod guests;
mod instructions;
mod transport;
mod zicclsm;

pub(super) mod base_packets;
mod m_extension;
mod node;
