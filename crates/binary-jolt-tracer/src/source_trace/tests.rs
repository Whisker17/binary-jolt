use std::{collections::BTreeMap, sync::LazyLock};

use binary_jolt_arith::Configuration;
use binary_jolt_isa::{
    decode_elf, decode_elf_with_mode, DecodeMode, SourceExecutionError, SourceTraceError,
    SourceTraceRow,
};
use common::{
    constants::DEFAULT_HEAP_SIZE,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::{
    execution::{ExecutionDimensions, JoltProgram, TraceError, TraceInputs, TraceOutput},
    ProgramError,
};
use jolt_riscv::{
    RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite,
    SourceInstructionKind as Kind, JOLT_SUCCESS_WORD,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

use super::{
    InstructionTable, SourceChunk, SourceChunkSink, SourceExecution, SourceSinkError,
    SourceTracerBackend,
};
use tracer::{
    create_emulator,
    emulator::{
        cpu::HaltKind,
        elf_analyzer::test_elf::{build_elf64, StrtabOrder, TestSymbol},
        GUEST_PROFILE,
    },
    instruction::{Cycle, Instruction},
};

const ENTRY: u64 = 0x8000_0000;
const HALT: u32 = JOLT_SUCCESS_WORD;
const EBREAK: u32 = 0x0010_0073;
const TEST_CHUNK: usize = 3;

static TRACE_POOLS: LazyLock<[ThreadPool; 2]> = LazyLock::new(|| {
    [1, 3].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    })
});

/// Logs pushed chunks, rejects the chunk with ordinal `reject` and counts
/// `finish` calls. `on_push` is called with each ordinal before that.
pub(super) struct Collect<'a> {
    pub(super) log: &'a mut Vec<SourceChunk>,
    pub(super) reject: Option<usize>,
    pub(super) finished: &'a mut usize,
    pub(super) on_push: Option<&'a (dyn Fn(usize) + Send + Sync)>,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("chunk {0} rejected")]
pub(super) struct Rejected(pub(super) usize);

impl SourceChunkSink for Collect<'_> {
    type Output = ExecutionDimensions;
    type Error = Rejected;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Rejected> {
        if let Some(on_push) = self.on_push {
            on_push(chunk.ordinal);
        }
        if self.reject == Some(chunk.ordinal) {
            return Err(Rejected(chunk.ordinal));
        }
        self.log.push(chunk);
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<ExecutionDimensions, Rejected> {
        *self.finished += 1;
        Ok(dimensions)
    }
}

/// Checks consecutive ordinals, `chunk_size`-row chunks before the last and
/// their first cycles, and concatenates the rows.
pub(super) fn ordered_rows(chunks: &[SourceChunk], chunk_size: usize) -> Vec<SourceTraceRow> {
    let mut rows = Vec::new();
    for (ordinal, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.ordinal, ordinal);
        assert_eq!(chunk.first_cycle, ordinal * chunk_size);
        // Only a run that halts at its entry PC pushes an empty chunk.
        assert!((1..=chunk_size).contains(&chunk.rows.len()) || chunks.len() == 1);
        if ordinal + 1 < chunks.len() {
            assert_eq!(chunk.rows.len(), chunk_size);
        }
        rows.extend_from_slice(&chunk.rows);
    }
    rows
}

// Encodings and expected values follow Volume I, RV64I: I/R/S/B/U/J formats,
// sign extension, the low six (five for W) shift bits, and little-endian memory.
fn i(opcode: u32, funct3: u32, rd: u8, rs1: u8, immediate: i32) -> u32 {
    ((immediate as u32 & 0xfff) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

fn r(opcode: u32, funct3: u32, funct7: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (funct7 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

fn s(funct3: u32, rs1: u8, rs2: u8, immediate: i32) -> u32 {
    let immediate = immediate as u32 & 0xfff;
    ((immediate >> 5) << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | ((immediate & 31) << 7)
        | 0x23
}

fn b(funct3: u32, rs1: u8, rs2: u8, immediate: i32) -> u32 {
    let immediate = immediate as u32;
    ((immediate & 0x1000) << 19)
        | ((immediate & 0x7e0) << 20)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | ((immediate & 0x1e) << 7)
        | ((immediate & 0x800) >> 4)
        | 0x63
}

fn j(rd: u8, immediate: i32) -> u32 {
    let immediate = immediate as u32;
    ((immediate & 0x100000) << 11)
        | ((immediate & 0x7fe) << 20)
        | ((immediate & 0x800) << 9)
        | (immediate & 0xff000)
        | (u32::from(rd) << 7)
        | 0x6f
}

fn registers(
    rs1: Option<(u8, u64)>,
    rs2: Option<(u8, u64)>,
    rd: Option<(u8, u64, u64)>,
) -> RegisterState {
    RegisterState {
        rs1: rs1.map(|(register, value)| RegisterRead { register, value }),
        rs2: rs2.map(|(register, value)| RegisterRead { register, value }),
        rd: rd.map(|(register, pre_value, post_value)| RegisterWrite {
            register,
            pre_value,
            post_value,
        }),
    }
}

fn read(address: u64, value: u64) -> RamAccess {
    RamAccess::Read(RamRead { address, value })
}

fn write(address: u64, pre_value: u64, post_value: u64) -> RamAccess {
    RamAccess::Write(RamWrite {
        address,
        pre_value,
        post_value,
    })
}

struct TextSections {
    first_address: u64,
    split: usize,
    second_address: u64,
}

struct ExtraSection {
    section_type: u32,
    address: u64,
    bytes: Vec<u8>,
}

struct Fixture {
    words: Vec<u32>,
    expected: Vec<SourceTraceRow>,
    inputs: TraceInputs,
    text_sections: Option<TextSections>,
    extra_section: Option<ExtraSection>,
    symbols: Vec<TestSymbol>,
    decode_mode: DecodeMode,
    /// Off where `TracerBackend` panics on an execution the source backend completes.
    lockstep: bool,
}

impl Fixture {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            expected: Vec::new(),
            text_sections: None,
            extra_section: None,
            symbols: Vec::new(),
            decode_mode: DecodeMode::Strict,
            lockstep: true,
            inputs: TraceInputs::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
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
        match &self.text_sections {
            Some(sections) if self.words.len() >= sections.split => {
                sections.second_address + 4 * (self.words.len() - sections.split) as u64
            }
            Some(sections) => sections.first_address + 4 * self.words.len() as u64,
            None => ENTRY + 4 * self.words.len() as u64,
        }
    }

    fn emit(&mut self, word: u32, registers: RegisterState, ram: RamAccess) {
        self.emit_to(word, registers, ram, self.pc() + 4);
    }

    fn emit_to(&mut self, word: u32, registers: RegisterState, ram: RamAccess, next_pc: u64) {
        self.expected.push(SourceTraceRow::new(
            self.words.len() as u32,
            self.pc(),
            next_pc,
            registers,
            ram,
        ));
        self.words.push(word);
    }

    fn addi(&mut self, rd: u8, rs1: u8, pre: u64, old: u64, imm: i32, post: u64) {
        self.emit(
            i(0x13, 0, rd, rs1, imm),
            registers(Some((rs1, old)), None, Some((rd, pre, post))),
            RamAccess::NoOp,
        );
    }

    fn address(&mut self, rd: u8, address: u64) {
        let upper = (address + 0x800) & !0xfff;
        // The fixtures use addresses around 2^31. LUI's negative value is
        // 0xffff_ffff_0000_0000 + upper; SLLI 32 and SRLI 32 remove that prefix.
        let signed_upper = if upper < 0x8000_0000 {
            upper
        } else {
            0xffff_ffff_0000_0000 + upper
        };
        self.emit(
            upper as u32 | (u32::from(rd) << 7) | 0x37,
            registers(None, None, Some((rd, 0, signed_upper))),
            RamAccess::NoOp,
        );
        self.emit(
            i(0x13, 1, rd, rd, 32),
            registers(
                Some((rd, signed_upper)),
                None,
                Some((rd, signed_upper, upper << 32)),
            ),
            RamAccess::NoOp,
        );
        self.emit(
            i(0x13, 5, rd, rd, 32),
            registers(
                Some((rd, upper << 32)),
                None,
                Some((rd, upper << 32, upper)),
            ),
            RamAccess::NoOp,
        );
        self.addi(
            rd,
            rd,
            upper,
            upper,
            (address as i64 - upper as i64) as i32,
            address,
        );
    }

    /// Ends the program at `jolt.success`, which the source backend does not record.
    fn halt(&mut self) {
        self.words.push(HALT);
    }

    fn program(&self) -> JoltProgram {
        let mut elf = build_elf64(&self.words, &self.symbols, StrtabOrder::GnuLd);
        if let Some(sections) = &self.text_sections {
            // System V gABI ELF64: e_entry/e_shoff/e_shnum at 24/40/60;
            // sh_addr/sh_offset/sh_size at 16/24/32 in each 64-byte header.
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let text_header = shoff + 64;
            let mut second_header = elf[text_header..text_header + 64].to_vec();
            let text_offset = u64::from_le_bytes(second_header[24..32].try_into().unwrap());
            let first_size = 4 * sections.split as u64;
            let second_size = 4 * (self.words.len() - sections.split) as u64;
            elf[24..32].copy_from_slice(&sections.first_address.to_le_bytes());
            elf[text_header + 16..text_header + 24]
                .copy_from_slice(&sections.first_address.to_le_bytes());
            elf[text_header + 32..text_header + 40].copy_from_slice(&first_size.to_le_bytes());
            second_header[16..24].copy_from_slice(&sections.second_address.to_le_bytes());
            second_header[24..32].copy_from_slice(&(text_offset + first_size).to_le_bytes());
            second_header[32..40].copy_from_slice(&second_size.to_le_bytes());
            let count = u16::from_le_bytes(elf[60..62].try_into().unwrap());
            elf[60..62].copy_from_slice(&(count + 1).to_le_bytes());
            elf.extend_from_slice(&second_header);
        }
        if let Some(section) = &self.extra_section {
            // ELF64 SHF_ALLOC = 2. The extra header is appended to the section
            // table, followed by its file-backed bytes.
            let mut header = [0u8; 64];
            header[4..8].copy_from_slice(&section.section_type.to_le_bytes());
            header[8..16].copy_from_slice(&2u64.to_le_bytes());
            header[16..24].copy_from_slice(&section.address.to_le_bytes());
            header[24..32].copy_from_slice(&(elf.len() as u64 + 64).to_le_bytes());
            header[32..40].copy_from_slice(&(section.bytes.len() as u64).to_le_bytes());
            header[48..56].copy_from_slice(&1u64.to_le_bytes());
            let count = u16::from_le_bytes(elf[60..62].try_into().unwrap());
            elf[60..62].copy_from_slice(&(count + 1).to_le_bytes());
            elf.extend_from_slice(&header);
            elf.extend_from_slice(&section.bytes);
        }
        JoltProgram::from_elf_bytes_with_profile(
            elf,
            Configuration::RV64I.source_profile().base_isa(),
        )
    }

    fn complete(self) -> TraceOutput<Vec<SourceTraceRow>> {
        let capacity = self.expected.len();
        self.complete_with_capacity(capacity)
    }

    fn complete_with_capacity(self, capacity: usize) -> TraceOutput<Vec<SourceTraceRow>> {
        let program = self.program();
        let mut final_output = None;
        for pool in TRACE_POOLS.iter() {
            let output = pool.install(|| {
                SourceTracerBackend::with_chunk_size(capacity, TEST_CHUNK)
                    .with_decode_mode(self.decode_mode)
                    .trace(&program, self.inputs.clone())
                    .unwrap()
            });
            assert_eq!(output.trace, self.expected);
            assert_eq!(output.dimensions.trace_length, self.expected.len());
            let (streamed, rows) = self.stream(&program, pool);
            let streamed = streamed.unwrap();
            assert_eq!(rows, self.expected);
            assert_eq!(streamed.trace, output.dimensions);
            assert_eq!(streamed.dimensions, output.dimensions);
            assert_eq!(streamed.device, output.device);
            assert_eq!(streamed.final_memory, output.final_memory);
            assert_eq!(streamed.advice_tape, output.advice_tape);
            assert_eq!(
                output.advice_tape.as_deref(),
                Some(self.inputs.advice_tape.as_deref().unwrap_or_default())
            );
            check_replay_with_mode(&program, &self.inputs, &output, self.decode_mode);
            if self.lockstep && !output.device.panic {
                check_lockstep_in_mode(&program, &self.inputs, &output.trace, self.decode_mode);
            }
            final_output = Some(output);
        }
        final_output.unwrap()
    }

    fn stream(
        &self,
        program: &JoltProgram,
        pool: &ThreadPool,
    ) -> (
        Result<TraceOutput<ExecutionDimensions>, SourceSinkError<Rejected>>,
        Vec<SourceTraceRow>,
    ) {
        let mut chunks = Vec::new();
        let mut finished = 0;
        let result = pool.install(|| {
            SourceTracerBackend::with_chunk_size(0, TEST_CHUNK)
                .with_decode_mode(self.decode_mode)
                .trace_into(
                    program,
                    self.inputs.clone(),
                    Collect {
                        log: &mut chunks,
                        reject: None,
                        finished: &mut finished,
                        on_push: None,
                    },
                )
        });
        assert_eq!(finished, usize::from(result.is_ok()));
        (result, ordered_rows(&chunks, TEST_CHUNK))
    }

    /// Returns the rows streamed before the error, which are identical on
    /// every pool.
    fn backend_error(&self, expected: SourceTraceError) -> Vec<SourceTraceRow> {
        let program = self.program();
        let mut streamed = Vec::new();
        for pool in TRACE_POOLS.iter() {
            for capacity in [0, self.words.len()] {
                let error = pool.install(|| {
                    SourceTracerBackend::with_chunk_size(capacity, TEST_CHUNK)
                        .with_decode_mode(self.decode_mode)
                        .trace(&program, self.inputs.clone())
                        .unwrap_err()
                });
                assert!(
                    matches!(error, SourceExecutionError::Source(actual) if actual == expected)
                );
            }
            let (result, rows) = self.stream(&program, pool);
            assert!(matches!(result,
                Err(SourceSinkError::Trace(SourceExecutionError::Source(actual))) if actual == expected));
            streamed.push(rows);
        }
        assert!(streamed.iter().all(|rows| *rows == streamed[0]));
        streamed.swap_remove(0)
    }

    fn error(self, expected: SourceTraceError) {
        let streamed = self.backend_error(expected);
        let program = self.program();
        let mut execution = SourceExecution::new(&program, self.inputs, self.decode_mode).unwrap();
        let mut rows = Vec::with_capacity(self.words.len());
        for _ in 0..=self.words.len() {
            let cpu = &execution.cpu;
            let registers = cpu.x;
            let pc = cpu.read_pc();
            let memory = cpu.ram.data.materialized_nonzero_bytes();
            let device = cpu.ram.jolt_device.clone();
            let trace_len = cpu.trace_len;
            let row_count = rows.len();
            match execution.step(&mut rows) {
                Ok(more) => assert!(more, "error fixture terminated before its error"),
                Err(error) => {
                    assert_eq!(error, expected);
                    assert_eq!(streamed, rows[..row_count / TEST_CHUNK * TEST_CHUNK]);
                    let cpu = &execution.cpu;
                    assert_eq!(cpu.x, registers);
                    assert_eq!(cpu.read_pc(), pc);
                    assert_eq!(cpu.ram.data.materialized_nonzero_bytes(), memory);
                    assert_eq!(cpu.ram.jolt_device, device);
                    assert_eq!(cpu.trace_len, trace_len);
                    assert_eq!(rows.len(), row_count);
                    return;
                }
            }
        }
        panic!("error fixture did not reach its error");
    }
}

fn memory_word(memory: &BTreeMap<u64, u8>, address: u64) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|byte| {
        memory.get(&(address + byte as u64)).copied().unwrap_or(0)
    }))
}

fn check_replay(
    program: &JoltProgram,
    inputs: &TraceInputs,
    output: &TraceOutput<Vec<SourceTraceRow>>,
) {
    check_replay_with_mode(program, inputs, output, DecodeMode::Strict);
}

fn check_replay_with_mode(
    program: &JoltProgram,
    inputs: &TraceInputs,
    output: &TraceOutput<Vec<SourceTraceRow>>,
    mode: DecodeMode,
) {
    let image = decode_elf_with_mode(
        program.elf_bytes(),
        &Configuration::RV64I.source_profile(),
        mode,
    )
    .unwrap();
    let mut memory = BTreeMap::new();
    for (address, byte) in image.memory_init {
        memory.insert(address, byte);
    }
    let layout = MemoryLayout::new(&inputs.memory_config);
    for (start, bytes) in [
        (layout.input_start, &inputs.inputs),
        (layout.trusted_advice_start, &inputs.trusted_advice),
        (layout.untrusted_advice_start, &inputs.untrusted_advice),
    ] {
        memory.extend(
            bytes
                .iter()
                .enumerate()
                .map(|(offset, byte)| (start + offset as u64, *byte)),
        );
    }
    let mut x = [0u64; 32];
    let mut pc = image.entry_address;
    for row in &output.trace {
        assert_eq!(row.pc(), pc);
        assert_eq!(
            image.instructions[row.instruction_index() as usize]
                .row()
                .address,
            pc as usize
        );
        let state = row.registers();
        for read in [state.rs1, state.rs2].into_iter().flatten() {
            assert_eq!(read.value, x[usize::from(read.register)], "read at {pc:#x}");
        }
        if let Some(rd) = state.rd {
            assert_eq!(rd.pre_value, x[usize::from(rd.register)], "rd at {pc:#x}");
            x[usize::from(rd.register)] = rd.post_value;
        }
        match row.ram_access() {
            RamAccess::Read(read) => assert_eq!(read.value, memory_word(&memory, read.address)),
            RamAccess::Write(write) => {
                assert_eq!(write.pre_value, memory_word(&memory, write.address));
                memory.extend(
                    write
                        .post_value
                        .to_le_bytes()
                        .into_iter()
                        .enumerate()
                        .map(|(offset, byte)| (write.address + offset as u64, byte)),
                );
            }
            RamAccess::NoOp => assert_eq!(
                (row.ram_address(), row.ram_pre_value(), row.ram_post_value()),
                (0, 0, 0)
            ),
        }
        assert_eq!(x[0], 0);
        pc = row.next_pc();
    }
    let actual: Vec<_> = memory
        .range(layout.io_end..)
        .filter_map(|(&address, &byte)| (byte != 0).then_some((address, byte)))
        .collect();
    assert_eq!(actual, output.final_memory.as_ref().unwrap().bytes);
    for address in layout.output_start..layout.output_end {
        let offset = (address - layout.output_start) as usize;
        assert_eq!(
            memory.get(&address).copied().unwrap_or(0),
            output.device.outputs.get(offset).copied().unwrap_or(0)
        );
    }
}

fn check_lockstep(program: &JoltProgram, inputs: &TraceInputs, expected: &[SourceTraceRow]) {
    check_lockstep_in_mode(program, inputs, expected, DecodeMode::Strict);
}

fn check_lockstep_in_mode(
    program: &JoltProgram,
    inputs: &TraceInputs,
    expected: &[SourceTraceRow],
    mode: DecodeMode,
) {
    let mut source = SourceExecution::new(program, inputs.clone(), mode).unwrap();
    if jolt_program::image::decode_elf(program.elf_bytes(), GUEST_PROFILE).is_err() {
        assert_eq!(mode, DecodeMode::DataHoles);
        return;
    }
    let mut reference = create_emulator(
        program.elf_bytes(),
        None,
        &inputs.inputs,
        &inputs.untrusted_advice,
        &inputs.trusted_advice,
        &inputs.memory_config,
        None,
    );
    let mut source_rows = Vec::with_capacity(expected.len());
    let mut cycles: Vec<Cycle> = Vec::new();
    for (index, row) in expected.iter().enumerate() {
        cycles.clear();
        reference.tick(Some(&mut cycles));
        let more = source.step(&mut source_rows).unwrap();
        assert_eq!(source_rows.last(), Some(row));
        assert!(!cycles.is_empty());
        let first = cycles.first().unwrap().instruction();
        assert_eq!(first.address(), row.pc());
        match first.virtual_sequence_remaining() {
            None => assert_eq!(cycles.len(), 1),
            Some(remaining) => {
                assert!(
                    first
                        .try_jolt_instruction_row()
                        .unwrap()
                        .is_first_in_sequence
                );
                assert_eq!(cycles.len(), usize::from(remaining) + 1);
                for (index, cycle) in cycles.iter().enumerate() {
                    let instruction = cycle.instruction();
                    assert_eq!(instruction.address(), row.pc());
                    assert_eq!(
                        instruction.virtual_sequence_remaining(),
                        Some(remaining - index as u16)
                    );
                    assert_eq!(
                        instruction
                            .try_jolt_instruction_row()
                            .unwrap()
                            .is_first_in_sequence,
                        index == 0
                    );
                }
            }
        }
        for register in 0..32 {
            assert_eq!(
                source.cpu.x[register],
                reference.get_cpu().x[register],
                "x{register} after {:#x}",
                row.pc()
            );
        }
        assert_eq!(source.cpu.read_pc(), reference.get_cpu().read_pc());
        assert_eq!(
            source.cpu.ram.data.materialized_nonzero_bytes(),
            reference
                .get_cpu()
                .mmu
                .memory
                .memory
                .materialized_nonzero_bytes(),
            "RAM after {:#x}",
            row.pc(),
        );
        assert_eq!(more, index + 1 < expected.len());
        assert!(!reference.get_cpu().has_stalled());
    }
    reference.tick(None);
    assert_eq!(reference.get_cpu().halted(), Some(HaltKind::Success));
    assert_eq!(
        source.cpu.ram.data.materialized_nonzero_bytes(),
        reference
            .get_cpu()
            .mmu
            .memory
            .memory
            .materialized_nonzero_bytes()
    );
    let source_device = &source.cpu.ram.jolt_device;
    let reference_device = reference.get_cpu().mmu.jolt_device.as_ref().unwrap();
    assert_eq!(source_device.outputs, reference_device.outputs);
    assert!(!source_device.panic);
    assert!(!reference_device.panic);
}

const DATA: u64 = 0xf8e7_d6c5_b4a3_9281;

#[test]
fn smoke() {
    let mut f = Fixture::new();
    f.addi(1, 0, 0, 0, 1, 1);
    f.addi(2, 1, 0, 1, 2, 3);
    f.halt();
    let output = f.complete();
    assert_eq!(
        output.dimensions,
        ExecutionDimensions {
            trace_length: 2,
            ..Default::default()
        }
    );
}

#[test]
fn row_type() {
    const {
        assert!(size_of::<SourceTraceRow>() == 80);
        assert!(align_of::<SourceTraceRow>() == 8);
    }
    let states = [
        RegisterState::default(),
        registers(Some((0, 0)), None, None),
        registers(None, None, Some((0, 0, 0))),
        registers(Some((31, 101)), Some((4, 103)), Some((5, 107, 109))),
        registers(Some((255, 163)), Some((63, 167)), Some((0, 173, 179))),
    ];
    let accesses = [
        (RamAccess::NoOp, (0, 0, 0)),
        (read(0, 0), (0, 0, 0)),
        (write(0, 0, 0), (0, 0, 0)),
        (read(113, 127), (113, 127, 127)),
        (write(131, 137, 139), (131, 137, 139)),
    ];
    let mut rows = Vec::new();
    for registers in states {
        for (access, words) in accesses {
            let row = SourceTraceRow::new(149, 151, 157, registers, access);
            assert_eq!(
                (row.instruction_index(), row.pc(), row.next_pc()),
                (149, 151, 157)
            );
            assert_eq!(row.registers(), registers);
            assert_eq!(row.ram_access(), access);
            assert_eq!(
                (row.ram_address(), row.ram_pre_value(), row.ram_post_value()),
                words
            );
            assert_eq!(row.rs1_value(), registers.rs1.map_or(0, |r| r.value));
            assert_eq!(row.rs2_value(), registers.rs2.map_or(0, |r| r.value));
            assert_eq!(row.rd_pre_value(), registers.rd.map_or(0, |r| r.pre_value));
            assert_eq!(
                row.rd_post_value(),
                registers.rd.map_or(0, |r| r.post_value)
            );
            assert!(!rows.contains(&row));
            rows.push(row);
        }
    }
}

mod stress;

#[cfg(feature = "trace-timing")]
#[test]
fn source_trace_log_observes_each_executed_instruction_once() {
    let mut fixture = Fixture::new();
    fixture.addi(1, 0, 0, 0, 7, 7);
    fixture.addi(2, 1, 0, 7, 3, 10);
    fixture.addi(3, 2, 0, 10, 1, 11);
    fixture.halt();
    let mut observed = Vec::new();
    let (output, measurements) = super::measure_source(|| {
        SourceTracerBackend::default()
            .execute_observed(&fixture.program(), fixture.inputs.clone(), |access| {
                observed.push(access);
            })
            .unwrap()
    });
    assert_eq!(observed, [RamAccess::NoOp; 3]);
    assert_eq!(output.dimensions.trace_length, 3);
    assert_eq!(measurements.instruction_visits, 3);
    assert_eq!(measurements.rows_emitted, 0);
    assert_eq!(measurements.source_row_bytes_produced, 0);
}

mod misaligned;

mod device;
mod image;
mod instructions;
mod memory;

mod streaming;
