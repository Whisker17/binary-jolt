use binary_jolt_arith::{
    family::capacity::RecordType,
    straddle::{source_kind, Pair},
};
use binary_jolt_isa::{
    gf128_product, PortWords, SecondWord, SourceTraceError, SourceTraceRow, Stride,
    INSTRUCTION_BYTES,
};
use common::constants::RAM_START_ADDRESS;
use jolt_program::execution::ExecutionDimensions;
use jolt_riscv::{RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite};

use super::super::super::{ram::AccessWidth, CallRecords, PortCapture, SourceCpu, SourceProgram};
use super::super::StepObserver;
use super::exec::{
    extend_load, ReplayInst, ReplayOp, HAS_RD, HAS_RS1, HAS_RS2, SELF_JUMP_CONTINUES,
};

type ColdStep = (RamAccess, Option<RamWrite>, u64);

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold fallback for binary multiply, port call, or non-fast-path memory access"
)]
fn step_cold<const RECORD: bool, M: StepObserver>(
    program: &SourceProgram,
    cpu: &mut SourceCpu,
    dimensions: &mut ExecutionDimensions,
    index: u32,
    pc: u64,
    inst: ReplayInst,
    a: u64,
    b: u64,
    calls: Option<&mut CallRecords>,
    memory: &mut M,
    scratch: &mut [PortWords; 3],
) -> Result<Option<ColdStep>, M::Error> {
    cpu.update_pc(pc);
    match inst.op {
        ReplayOp::Load { .. } | ReplayOp::Store { .. } => {
            let (ram, loaded, second) = program.checked_memory_access(cpu, index, a, b)?;
            if let Some(value) = loaded {
                if inst.flags & HAS_RD != 0 && inst.rd != 0 {
                    cpu.x[usize::from(inst.rd)] = value as i64;
                }
            }
            let next_pc = pc.wrapping_add(INSTRUCTION_BYTES);
            Ok(Some((ram, second, next_pc)))
        }
        ReplayOp::Binary(binary) => {
            let instruction = &program.instructions[index as usize];
            let mut calls = calls.filter(|_| RECORD);
            if let Some(records) = calls.as_deref_mut().filter(|_| binary.is_pair()) {
                memory.reserve_call(&mut records.gf_pairs)?;
            }
            let capture = calls.map(|calls| (dimensions.trace_length as u64, calls));
            if let Err(error) =
                SourceProgram::execute_binary(cpu, pc, instruction, binary, gf128_product, capture)
            {
                if M::ALIGN_STOP {
                    cpu.update_pc(pc);
                }
                return Err(error.into());
            }
            memory.after_binary(pc)?;
            cpu.x[0] = 0;
            Ok(Some((RamAccess::NoOp, None, cpu.read_pc())))
        }
        ReplayOp::PortCall(call) => {
            memory.before_port(pc)?;
            let mut calls = calls;
            let capture = match calls.as_deref_mut().filter(|_| RECORD) {
                Some(calls) => calls
                    .execution
                    .as_mut()
                    .map_or(PortCapture::Facts, PortCapture::Records),
                None => PortCapture::Disabled,
            };
            let (facts, _) = program.execute_port_call_mode::<RECORD, _>(
                cpu, dimensions, call, inst.kind, scratch, capture, memory,
            )?;
            if let Some((calls, facts)) = calls.zip(facts) {
                memory.reserve_call(&mut calls.ports)?;
                calls.ports.push(facts);
            }
            Ok(Some((RamAccess::NoOp, None, cpu.read_pc())))
        }
        ReplayOp::Unsupported => {
            if memory.halt(cpu, inst.kind) {
                return Ok(None);
            }
            Err(SourceTraceError::UnsupportedInstruction {
                pc,
                kind: inst.kind,
            }
            .into())
        }
        _ => unreachable!("only memory, binary, port, and unsupported ops enter step_cold"),
    }
}

/// Executes compiled `ReplayInst` directly over `SourceCpu` without indirect
/// per-instruction or per-load function pointers.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "compiled live step loop shares the serial, scout and schedule modes"
)]
pub(in crate::source_trace) fn run_live_mode<const RECORD: bool, M: StepObserver>(
    program: &SourceProgram,
    cpu: &mut SourceCpu,
    dimensions: &mut ExecutionDimensions,
    mut record: impl FnMut(SourceTraceRow, Option<SecondWord>),
    mut calls: Option<&mut CallRecords>,
    remaining: Option<usize>,
    mut observe: impl FnMut(RamAccess),
    memory: &mut M,
    scratch: &mut [PortWords; 3],
) -> Result<bool, M::Error> {
    let stop = remaining.map_or(usize::MAX, |rows| {
        dimensions.trace_length.saturating_add(rows)
    });
    let ram = program.source_ram(&cpu.ram);
    let compiled = &program.compiled;
    cpu.x[0] = 0;
    let mut pc = cpu.read_pc();

    loop {
        if dimensions.trace_length >= stop && (!M::ALIGN_STOP || Stride::FULL.is_text_pc(pc)) {
            cpu.update_pc(pc);
            let halted = program.halt_at_pc(cpu, |effect, before| memory.terminal(effect, before));
            return Ok(!halted);
        }
        let Some(index) = program.table.lookup(pc) else {
            cpu.update_pc(pc);
            return Err(SourceTraceError::PcOutsideProgram { pc }.into());
        };
        let inst = compiled[index as usize];
        let a = cpu.x[usize::from(inst.rs1)] as u64;
        let b = cpu.x[usize::from(inst.rs2)] as u64;
        let rd_pre = if RECORD {
            cpu.x[usize::from(inst.rd)] as u64
        } else {
            0
        };
        let imm = inst.imm;
        let mut next_pc = pc.wrapping_add(INSTRUCTION_BYTES);
        let mut ram_access = RamAccess::NoOp;
        let mut second_access = None;
        let mut write_rd: Option<u64> = None;
        let mut check_self_jump = false;

        match inst.op {
            ReplayOp::Addi => write_rd = Some(a.wrapping_add(imm)),
            ReplayOp::Add => write_rd = Some(a.wrapping_add(b)),
            ReplayOp::Sub => write_rd = Some(a.wrapping_sub(b)),
            ReplayOp::Lui => write_rd = Some(imm),
            ReplayOp::Auipc => write_rd = Some(pc.wrapping_add(imm)),
            ReplayOp::Jal => {
                next_pc = pc.wrapping_add(imm);
                check_self_jump = next_pc == pc;
                if !(M::ALIGN_STOP && check_self_jump && inst.flags & SELF_JUMP_CONTINUES == 0) {
                    if inst.rd == 1 {
                        cpu.track_call(pc);
                    }
                    write_rd = Some(pc.wrapping_add(INSTRUCTION_BYTES));
                }
            }
            ReplayOp::Jalr => {
                next_pc = a.wrapping_add(imm) & !1;
                check_self_jump = next_pc == pc;
                if !(M::ALIGN_STOP && check_self_jump && inst.flags & SELF_JUMP_CONTINUES == 0) {
                    if inst.rd == 1 {
                        cpu.track_call(pc);
                    }
                    write_rd = Some(pc.wrapping_add(INSTRUCTION_BYTES));
                }
            }
            ReplayOp::Beq => {
                if a == b {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Bne => {
                if a != b {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Blt => {
                if (a as i64) < (b as i64) {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Bge => {
                if (a as i64) >= (b as i64) {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Bltu => {
                if a < b {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Bgeu => {
                if a >= b {
                    next_pc = pc.wrapping_add(imm);
                    check_self_jump = next_pc == pc;
                }
            }
            ReplayOp::Slti => write_rd = Some(u64::from((a as i64) < (imm as i64))),
            ReplayOp::Sltiu => write_rd = Some(u64::from(a < imm)),
            ReplayOp::Xori => write_rd = Some(a ^ imm),
            ReplayOp::Ori => write_rd = Some(a | imm),
            ReplayOp::Andi => write_rd = Some(a & imm),
            ReplayOp::Slli => write_rd = Some(a << (imm & 63)),
            ReplayOp::Srli => write_rd = Some(a >> (imm & 63)),
            ReplayOp::Srai => write_rd = Some(((a as i64) >> (imm & 63)) as u64),
            ReplayOp::Sll => write_rd = Some(a << (b & 63)),
            ReplayOp::Slt => write_rd = Some(u64::from((a as i64) < (b as i64))),
            ReplayOp::Sltu => write_rd = Some(u64::from(a < b)),
            ReplayOp::Xor => write_rd = Some(a ^ b),
            ReplayOp::Srl => write_rd = Some(a >> (b & 63)),
            ReplayOp::Sra => write_rd = Some(((a as i64) >> (b & 63)) as u64),
            ReplayOp::Or => write_rd = Some(a | b),
            ReplayOp::And => write_rd = Some(a & b),
            ReplayOp::Fence => {}
            ReplayOp::Addiw => {
                write_rd = Some((a as u32).wrapping_add(imm as u32) as i32 as i64 as u64);
            }
            ReplayOp::Slliw => write_rd = Some(((a as u32) << (imm & 31)) as i32 as i64 as u64),
            ReplayOp::Srliw => write_rd = Some(((a as u32) >> (imm & 31)) as i32 as i64 as u64),
            ReplayOp::Sraiw => write_rd = Some(((a as i32) >> (imm & 31)) as i64 as u64),
            ReplayOp::Addw => {
                write_rd = Some((a as u32).wrapping_add(b as u32) as i32 as i64 as u64);
            }
            ReplayOp::Subw => {
                write_rd = Some((a as u32).wrapping_sub(b as u32) as i32 as i64 as u64);
            }
            ReplayOp::Sllw => write_rd = Some(((a as u32) << (b & 31)) as i32 as i64 as u64),
            ReplayOp::Srlw => write_rd = Some(((a as u32) >> (b & 31)) as i32 as i64 as u64),
            ReplayOp::Sraw => write_rd = Some(((a as i32) >> (b & 31)) as i64 as u64),
            ReplayOp::Mul => write_rd = Some(a.wrapping_mul(b)),
            ReplayOp::Mulh => {
                write_rd = Some(((i128::from(a as i64) * i128::from(b as i64)) >> 64) as u64);
            }
            ReplayOp::Mulhsu => {
                write_rd = Some(((i128::from(a as i64) * i128::from(b)) >> 64) as u64);
            }
            ReplayOp::Mulhu => write_rd = Some(((u128::from(a) * u128::from(b)) >> 64) as u64),
            ReplayOp::Div => {
                write_rd = Some(if b == 0 {
                    u64::MAX
                } else if b == u64::MAX {
                    0_u64.wrapping_sub(a)
                } else {
                    ((a as i64) / (b as i64)) as u64
                });
            }
            ReplayOp::Divu => write_rd = Some(a.checked_div(b).unwrap_or(u64::MAX)),
            ReplayOp::Rem => {
                write_rd = Some(if b == 0 {
                    a
                } else if b == u64::MAX {
                    0
                } else {
                    ((a as i64) % (b as i64)) as u64
                });
            }
            ReplayOp::Remu => write_rd = Some(a.checked_rem(b).unwrap_or(a)),
            ReplayOp::Mulw => {
                write_rd = Some((a as u32).wrapping_mul(b as u32) as i32 as i64 as u64);
            }
            ReplayOp::Divw => {
                write_rd = Some(
                    i64::from(a as i32)
                        .checked_div(i64::from(b as i32))
                        .map_or(u64::MAX, |q| q as i32 as i64 as u64),
                );
            }
            ReplayOp::Divuw => {
                write_rd = Some(
                    (a as u32)
                        .checked_div(b as u32)
                        .map_or(u64::MAX, |q| q as i32 as i64 as u64),
                );
            }
            ReplayOp::Remw => {
                write_rd = Some(
                    i64::from(a as i32)
                        .checked_rem(i64::from(b as i32))
                        .map_or(i64::from(a as i32) as u64, |r| r as i32 as i64 as u64),
                );
            }
            ReplayOp::Remuw => {
                write_rd = Some(
                    (a as u32)
                        .checked_rem(b as u32)
                        .map_or((a as u32) as i32 as i64 as u64, |r| r as i32 as i64 as u64),
                );
            }
            ReplayOp::Load { width, signed } => {
                let mut hit = false;
                if let Some(ram) = ram {
                    let ea = a.wrapping_add(imm);
                    let offset = ea.wrapping_sub(RAM_START_ADDRESS);
                    let bytes = u64::from(width.bytes());
                    let word_offset = ea & 7;
                    if offset < ram.bytes
                        && word_offset + bytes <= 8
                        && (ram.allow_misaligned || ea & (bytes - 1) == 0)
                    {
                        if let Some(word) = cpu.ram.data.word_mut((offset >> 3) as usize) {
                            let before = *word;
                            let loaded = if matches!(width, AccessWidth::Doubleword) {
                                before
                            } else {
                                extend_load(width, signed, width.extract(before, word_offset, None))
                            };
                            write_rd = Some(loaded);
                            ram_access = RamAccess::Read(RamRead {
                                address: ea & !7,
                                value: before,
                            });
                            hit = true;
                        }
                    }
                }
                if !hit {
                    let Some((access, second, next)) = step_cold::<RECORD, M>(
                        program,
                        cpu,
                        dimensions,
                        index,
                        pc,
                        inst,
                        a,
                        b,
                        calls.as_deref_mut(),
                        memory,
                        scratch,
                    )?
                    else {
                        return Ok(false);
                    };
                    ram_access = access;
                    second_access = second;
                    next_pc = next;
                }
            }
            ReplayOp::Store { width } => {
                let mut hit = false;
                if let Some(ram) = ram {
                    let ea = a.wrapping_add(imm);
                    let offset = ea.wrapping_sub(RAM_START_ADDRESS);
                    let bytes = u64::from(width.bytes());
                    let word_offset = ea & 7;
                    let address = ea & !7;
                    if offset < ram.bytes
                        && word_offset + bytes <= 8
                        && (ram.allow_misaligned || ea & (bytes - 1) == 0)
                        && address >= ram.store_floor
                    {
                        if let Some(word) = cpu.ram.data.word_mut((offset >> 3) as usize) {
                            let before = *word;
                            let after = if matches!(width, AccessWidth::Doubleword) {
                                b
                            } else {
                                width.merge(before, word_offset, b & width.mask())
                            };
                            *word = after;
                            ram_access = RamAccess::Write(RamWrite {
                                address,
                                pre_value: before,
                                post_value: after,
                            });
                            hit = true;
                        }
                    }
                }
                if !hit {
                    let Some((access, second, next)) = step_cold::<RECORD, M>(
                        program,
                        cpu,
                        dimensions,
                        index,
                        pc,
                        inst,
                        a,
                        b,
                        calls.as_deref_mut(),
                        memory,
                        scratch,
                    )?
                    else {
                        return Ok(false);
                    };
                    ram_access = access;
                    second_access = second;
                    next_pc = next;
                }
            }
            ReplayOp::Binary(_) | ReplayOp::PortCall(_) | ReplayOp::Unsupported => {
                let Some((access, second, next)) = step_cold::<RECORD, M>(
                    program,
                    cpu,
                    dimensions,
                    index,
                    pc,
                    inst,
                    a,
                    b,
                    calls.as_deref_mut(),
                    memory,
                    scratch,
                )?
                else {
                    return Ok(false);
                };
                ram_access = access;
                second_access = second;
                next_pc = next;
            }
        }

        if M::ALIGN_STOP && check_self_jump && inst.flags & SELF_JUMP_CONTINUES == 0 {
            cpu.update_pc(pc);
            return Err(SourceTraceError::EndedWithoutHalt { pc }.into());
        }
        if let Some(value) = write_rd {
            if inst.flags & HAS_RD != 0 && inst.rd != 0 {
                cpu.x[usize::from(inst.rd)] = value as i64;
            }
        }

        let crossing = if let Some(word) = second_access {
            let offset = (a.wrapping_add(imm) & 7) as u8;
            let class = source_kind(inst.kind, inst.rd)
                .and_then(|kind| RecordType::straddle_ordinal(Pair { kind, offset }))
                .ok_or(SourceTraceError::UnsupportedInstruction {
                    pc,
                    kind: inst.kind,
                })?;
            Some((word, class))
        } else {
            None
        };
        memory.row(index, ram_access, crossing);
        memory.row_end(next_pc);
        let second_word = second_access.map(|word| {
            dimensions.ram_bounds.observe(word.address);
            SecondWord {
                row: dimensions.trace_length as u64,
                pre_value: word.pre_value,
                post_value: word.post_value,
            }
        });
        if RECORD {
            let rd_post = if inst.flags & HAS_RD != 0 {
                cpu.x[usize::from(inst.rd)] as u64
            } else {
                0
            };
            let registers = RegisterState {
                rs1: (inst.flags & HAS_RS1 != 0).then_some(RegisterRead {
                    register: inst.rs1,
                    value: a,
                }),
                rs2: (inst.flags & HAS_RS2 != 0).then_some(RegisterRead {
                    register: inst.rs2,
                    value: b,
                }),
                rd: (inst.flags & HAS_RD != 0).then_some(RegisterWrite {
                    register: inst.rd,
                    pre_value: rd_pre,
                    post_value: rd_post,
                }),
            };
            record(
                SourceTraceRow::new(index, pc, next_pc, registers, ram_access),
                second_word,
            );
        }
        dimensions.trace_length += 1;
        match ram_access {
            RamAccess::Read(read) => dimensions.ram_bounds.observe(read.address),
            RamAccess::Write(write) => dimensions.ram_bounds.observe(write.address),
            RamAccess::NoOp => {}
        }
        cpu.trace_len += 1;
        observe(ram_access);
        if !M::ALIGN_STOP && check_self_jump && inst.flags & SELF_JUMP_CONTINUES == 0 {
            cpu.update_pc(next_pc);
            return Err(SourceTraceError::EndedWithoutHalt { pc }.into());
        }
        pc = next_pc;
    }
}
