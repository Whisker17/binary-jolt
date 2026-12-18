use crate::{asm, workloads::WorkloadSpec, DynResult};
use binary_jolt_arith::Configuration;
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_verifier::program::ProgramMode;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const DATA_BASE: u64 = RAM_START_ADDRESS + 0x2000;
const SCRATCH_BASE: u64 = RAM_START_ADDRESS + 0x1_0000;

fn synthetic_memory(heap_size: u64) -> MemoryConfig {
    MemoryConfig {
        max_input_size: 16,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size,
        program_size: Some(0),
    }
}

fn load_imm64(words: &mut Vec<u32>, rd: u8, address: u64) {
    let upper = (address + 0x800) & !0xfff;
    words.extend([
        asm::lui(rd, (upper as u32 as i32) >> 12),
        asm::slli(rd, rd, 32),
        asm::srli(rd, rd, 32),
        asm::addi(rd, rd, (address as i64 - upper as i64) as i32),
    ]);
}

fn finish_with_output(words: &mut Vec<u32>, memory: &MemoryLayout, reg_val: u8) {
    load_imm64(words, 29, memory.output_start);
    words.push(asm::sd(29, reg_val, 0));
    words.push(asm::jolt_success());
}

fn rv64m_mul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    (1_u32 << 25) | (u32::from(rs2) << 20) | (u32::from(rs1) << 15) | (u32::from(rd) << 7) | 0x33
}

fn back_offset(start: usize, current: usize) -> i32 {
    (INSTRUCTION_BYTES as i32) * (start as i32 - current as i32)
}

fn make_spec(
    name: &str,
    words: &[u32],
    iters: u32,
    expected: Option<u64>,
    memory: MemoryConfig,
    configuration: Configuration,
    mode: ProgramMode,
) -> WorkloadSpec {
    WorkloadSpec {
        name: name.to_owned(),
        elf: build_elf64(words, &[], StrtabOrder::GnuLd),
        input: u64::from(iters).to_le_bytes().to_vec(),
        advice: None,
        expected: expected.map(|v| v.to_le_bytes().to_vec()),
        memory,
        configuration,
        decode: DecodeMode::Strict,
        mode,
        mapping: "synthetic",
    }
}

/// Magnetar §6.6 `fibonacci`: pure RV64I iterative Fibonacci mod 2^64.
pub(crate) fn synthetic_fibonacci(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x4000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(5, 6, 0), asm::addi(10, 0, 0), asm::addi(11, 0, 1)]);
    let loop_start = w.len();
    w.extend([
        asm::add(12, 10, 11),
        asm::addi(10, 11, 0),
        asm::addi(11, 12, 0),
        asm::addi(5, 5, -1),
    ]);
    w.push(asm::bne(5, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 10);
    let (mut a, mut b) = (0_u64, 1_u64);
    for _ in 0..iters {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
    }
    Ok(make_spec(
        "fibonacci",
        &w,
        iters,
        Some(a),
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `hot-cell-increment`: repeated load-add-store on one hot RAM cell.
pub(crate) fn synthetic_hot_cell(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x4000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(7, 6, 0), asm::sd(5, 0, 0)]);
    let loop_start = w.len();
    w.extend([
        asm::ld(10, 5, 0),
        asm::addi(10, 10, 1),
        asm::sd(5, 10, 0),
        asm::addi(7, 7, -1),
    ]);
    w.push(asm::bne(7, 0, back_offset(loop_start, w.len())));
    w.push(asm::ld(10, 5, 0));
    finish_with_output(&mut w, &mem, 10);
    Ok(make_spec(
        "hot-cell-increment",
        &w,
        iters,
        Some(u64::from(iters)),
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `stream-copy`: sequential streaming doubleword copy across a RAM ring.
pub(crate) fn synthetic_stream_copy(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x2_0000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, SCRATCH_BASE);
    load_imm64(&mut w, 7, mem.input_start);
    w.extend([
        asm::ld(8, 7, 0),
        asm::addi(9, 0, 0),
        asm::addi(11, 0, 0),
        asm::addi(12, 0, 1),
    ]);
    let loop_start = w.len();
    w.extend([
        asm::andi(13, 9, 255),
        asm::slli(13, 13, 3),
        asm::add(14, 5, 13),
        asm::add(15, 6, 13),
        asm::ld(16, 14, 0),
        asm::add(16, 16, 12),
        asm::sd(15, 16, 0),
        asm::xor(11, 11, 16),
        asm::addi(9, 9, 1),
        asm::addi(8, 8, -1),
    ]);
    w.push(asm::bne(8, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 11);
    Ok(make_spec(
        "stream-copy",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `pointer-chase`: dependent load chain across a 512-entry cyclic permutation.
pub(crate) fn synthetic_pointer_chase(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x8000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(7, 6, 0), asm::addi(8, 0, 0), asm::addi(9, 0, 512)]);
    let init_start = w.len();
    w.extend([
        asm::addi(10, 8, 137),
        asm::andi(10, 10, 511),
        asm::slli(11, 8, 3),
        asm::add(11, 5, 11),
        asm::sd(11, 10, 0),
        asm::addi(8, 8, 1),
    ]);
    w.push(asm::bne(8, 9, back_offset(init_start, w.len())));
    w.extend([asm::addi(10, 0, 0), asm::addi(12, 0, 0)]);
    let chase_start = w.len();
    w.extend([
        asm::slli(11, 10, 3),
        asm::add(11, 5, 11),
        asm::ld(10, 11, 0),
        asm::add(12, 12, 10),
        asm::addi(7, 7, -1),
    ]);
    w.push(asm::bne(7, 0, back_offset(chase_start, w.len())));
    finish_with_output(&mut w, &mem, 12);
    Ok(make_spec(
        "pointer-chase",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `binary-search`: repeated binary searches over a sorted 512-word array.
pub(crate) fn synthetic_binary_search(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x8000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(7, 6, 0), asm::addi(8, 0, 0), asm::addi(9, 0, 512)]);
    let init_start = w.len();
    w.extend([
        asm::slli(10, 8, 3),
        asm::add(10, 5, 10),
        asm::slli(11, 8, 2),
        asm::sd(10, 11, 0),
        asm::addi(8, 8, 1),
    ]);
    w.push(asm::bne(8, 9, back_offset(init_start, w.len())));
    w.extend([asm::addi(12, 0, 0), asm::addi(13, 0, 0)]);
    let outer_start = w.len();
    w.extend([
        asm::andi(14, 13, 511),
        asm::slli(14, 14, 2),
        asm::addi(15, 0, 0),
        asm::addi(16, 0, 511),
        asm::addi(17, 0, 9),
    ]);
    let inner_start = w.len();
    w.extend([
        asm::add(18, 15, 16),
        asm::srli(18, 18, 1),
        asm::slli(19, 18, 3),
        asm::add(19, 5, 19),
        asm::ld(20, 19, 0),
        asm::sltu(21, 20, 14),
        asm::sub(22, 0, 21),
        asm::addi(23, 18, 1),
        asm::and(24, 23, 22),
        asm::xori(25, 22, -1),
        asm::and(15, 15, 25),
        asm::or(15, 15, 24),
        asm::and(24, 18, 25),
        asm::and(16, 16, 22),
        asm::or(16, 16, 24),
        asm::addi(17, 17, -1),
    ]);
    w.push(asm::bne(17, 0, back_offset(inner_start, w.len())));
    w.extend([
        asm::add(12, 12, 15),
        asm::addi(13, 13, 37),
        asm::addi(7, 7, -1),
    ]);
    w.push(asm::bne(7, 0, back_offset(outer_start, w.len())));
    finish_with_output(&mut w, &mem, 12);
    Ok(make_spec(
        "binary-search",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `radix-sort-u64`: 4-bit radix bucket histogram + scatter pass.
pub(crate) fn synthetic_radix_sort(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x2_0000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, SCRATCH_BASE);
    load_imm64(&mut w, 7, mem.input_start);
    w.extend([asm::ld(8, 7, 0), asm::addi(9, 0, 0), asm::addi(10, 0, 256)]);
    let init_start = w.len();
    w.extend([
        asm::slli(11, 9, 3),
        asm::add(11, 5, 11),
        asm::xori(12, 9, 0x5a),
        asm::sd(11, 12, 0),
        asm::addi(9, 9, 1),
    ]);
    w.push(asm::bne(9, 10, back_offset(init_start, w.len())));
    w.extend([asm::addi(13, 0, 0), asm::addi(14, 0, 0)]);
    let pass_start = w.len();
    w.extend([
        asm::andi(15, 13, 255),
        asm::slli(16, 15, 3),
        asm::add(17, 5, 16),
        asm::ld(18, 17, 0),
        asm::andi(19, 18, 15),
        asm::slli(20, 19, 3),
        asm::add(21, 6, 20),
        asm::ld(22, 21, 0),
        asm::addi(22, 22, 1),
        asm::sd(21, 22, 0),
        asm::srli(18, 18, 1),
        asm::xor(18, 18, 22),
        asm::sd(17, 18, 0),
        asm::add(14, 14, 18),
        asm::addi(13, 13, 1),
        asm::addi(8, 8, -1),
    ]);
    w.push(asm::bne(8, 0, back_offset(pass_start, w.len())));
    finish_with_output(&mut w, &mem, 14);
    Ok(make_spec(
        "radix-sort-u64",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `lz4-decode`: byte-granularity literal & sliding-window match copy loop.
pub(crate) fn synthetic_lz4_decode(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x2_0000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, SCRATCH_BASE);
    load_imm64(&mut w, 7, mem.input_start);
    w.extend([asm::ld(8, 7, 0), asm::addi(9, 0, 0), asm::addi(10, 0, 0)]);
    let loop_start = w.len();
    w.extend([
        asm::andi(11, 9, 1023),
        asm::add(12, 5, 11),
        asm::lbu(13, 12, 0),
        asm::addi(14, 11, 13),
        asm::andi(14, 14, 1023),
        asm::add(15, 6, 14),
        asm::xor(13, 13, 9),
        asm::sb(15, 13, 0),
        asm::add(10, 10, 13),
        asm::addi(9, 9, 1),
        asm::addi(8, 8, -1),
    ]);
    w.push(asm::bne(8, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 10);
    Ok(make_spec(
        "lz4-decode",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `varint-decode`: 3-byte LEB128 varint bit-unpacking loop from RAM.
pub(crate) fn synthetic_varint_decode(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x8000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(7, 6, 0), asm::addi(8, 0, 0), asm::addi(9, 0, 256)]);
    let init_start = w.len();
    w.extend([
        asm::add(10, 5, 8),
        asm::ori(11, 8, 0x80),
        asm::sb(10, 11, 0),
        asm::addi(8, 8, 1),
    ]);
    w.push(asm::bne(8, 9, back_offset(init_start, w.len())));
    w.extend([asm::addi(12, 0, 0), asm::addi(13, 0, 0)]);
    let loop_start = w.len();
    w.extend([
        asm::andi(14, 13, 252),
        asm::add(15, 5, 14),
        asm::lbu(16, 15, 0),
        asm::andi(16, 16, 0x7f),
        asm::lbu(17, 15, 1),
        asm::andi(17, 17, 0x7f),
        asm::slli(17, 17, 7),
        asm::or(16, 16, 17),
        asm::lbu(18, 15, 2),
        asm::andi(18, 18, 0x7f),
        asm::slli(18, 18, 14),
        asm::or(16, 16, 18),
        asm::add(12, 12, 16),
        asm::addi(13, 13, 3),
        asm::addi(7, 7, -1),
    ]);
    w.push(asm::bne(7, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 12);
    Ok(make_spec(
        "varint-decode",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Magnetar §6.6 `erc20-transfer`: state-table balance lookup, underflow check, debit & credit.
pub(crate) fn synthetic_erc20_transfer(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x8000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 5, DATA_BASE);
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([
        asm::ld(7, 6, 0),
        asm::addi(8, 0, 0),
        asm::addi(9, 0, 256),
        asm::lui(10, 16),
    ]);
    let init_start = w.len();
    w.extend([
        asm::slli(11, 8, 3),
        asm::add(11, 5, 11),
        asm::sd(11, 10, 0),
        asm::addi(8, 8, 1),
    ]);
    w.push(asm::bne(8, 9, back_offset(init_start, w.len())));
    w.extend([asm::addi(12, 0, 0), asm::addi(13, 0, 0)]);
    let loop_start = w.len();
    w.extend([
        asm::andi(14, 13, 255),
        asm::slli(14, 14, 3),
        asm::add(15, 5, 14),
        asm::addi(16, 13, 73),
        asm::andi(16, 16, 255),
        asm::slli(16, 16, 3),
        asm::add(17, 5, 16),
        asm::ld(18, 15, 0),
        asm::ld(19, 17, 0),
        asm::addi(20, 0, 7),
        asm::sltu(21, 18, 20),
        asm::sub(18, 18, 20),
        asm::add(19, 19, 20),
        asm::sd(15, 18, 0),
        asm::sd(17, 19, 0),
        asm::add(12, 12, 19),
        asm::xor(12, 12, 21),
        asm::addi(13, 13, 1),
        asm::addi(7, 7, -1),
    ]);
    w.push(asm::bne(7, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 12);
    Ok(make_spec(
        "erc20-transfer",
        &w,
        iters,
        None,
        cfg,
        configuration,
        mode,
    ))
}

/// Nullstar `gen_trace_threshold.py` kernel: RV64M multiply-accumulate loop (`12,288` default).
pub(crate) fn synthetic_trace_threshold_mul(
    iters: u32,
    configuration: Configuration,
    mode: ProgramMode,
) -> DynResult<WorkloadSpec> {
    let cfg = synthetic_memory(0x4000);
    let mem = MemoryLayout::try_new(&cfg)?;
    let mut w = Vec::new();
    load_imm64(&mut w, 6, mem.input_start);
    w.extend([asm::ld(5, 6, 0), asm::addi(6, 0, 17), asm::addi(10, 0, 33)]);
    let loop_start = w.len();
    w.extend([
        rv64m_mul(10, 10, 6),
        asm::addi(10, 10, 7),
        asm::addi(5, 5, -1),
    ]);
    w.push(asm::bne(5, 0, back_offset(loop_start, w.len())));
    finish_with_output(&mut w, &mem, 10);

    let mut expected = 33_u64;
    for _ in 0..iters {
        expected = expected.wrapping_mul(17).wrapping_add(7);
    }
    Ok(make_spec(
        "trace-threshold-mul",
        &w,
        iters,
        Some(expected),
        cfg,
        configuration,
        mode,
    ))
}
