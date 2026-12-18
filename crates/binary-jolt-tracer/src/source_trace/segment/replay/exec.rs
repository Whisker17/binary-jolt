use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use std::sync::Arc;

use binary_jolt_arith::{
    family::binary::{CarrylessRecord, GfRecord},
    integer::bigint::BigintOutputs,
    records::{BigintCallRecord, ExecutionRecords, KeccakRecord},
    MemoryCall,
};
use binary_jolt_isa::{
    carryless_product, gf128_product, BigintFlavour, BinaryMultiply, GfPairWords, PortCall,
    PortCycle, PortWords, SecondWord, SourceTraceError, INSTRUCTION_BYTES,
};
use jolt_riscv::SourceInstructionKind as Kind;

use super::super::super::{
    decode::{DecodedInstruction, MemoryAccess, StepAction},
    ram::AccessWidth,
    SourceProgram,
};
use super::{ExpandEvent, MiniCpu, TapeReplay};
use crate::source_trace::segment::{SegmentError, TerminalEffect};

pub(super) const HAS_RS1: u8 = 1;
pub(super) const HAS_RS2: u8 = 2;
pub(super) const HAS_RD: u8 = 4;
pub(super) const SELF_JUMP_CONTINUES: u8 = 8;

#[derive(Clone, Copy)]
pub(super) enum ReplayOp {
    Lui,
    Auipc,
    Jal,
    Jalr,
    Beq,
    Bne,
    Blt,
    Bge,
    Bltu,
    Bgeu,
    Addi,
    Slti,
    Sltiu,
    Xori,
    Ori,
    Andi,
    Slli,
    Srli,
    Srai,
    Add,
    Sub,
    Sll,
    Slt,
    Sltu,
    Xor,
    Srl,
    Sra,
    Or,
    And,
    Fence,
    Addiw,
    Slliw,
    Srliw,
    Sraiw,
    Addw,
    Subw,
    Sllw,
    Srlw,
    Sraw,
    Mul,
    Mulh,
    Mulhsu,
    Mulhu,
    Div,
    Divu,
    Rem,
    Remu,
    Mulw,
    Divw,
    Divuw,
    Remw,
    Remuw,
    Load { width: AccessWidth, signed: bool },
    Store { width: AccessWidth },
    Binary(BinaryMultiply),
    PortCall(MemoryCall),
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::source_trace) struct ReplayInst {
    pub(super) op: ReplayOp,
    pub(super) rs1: u8,
    pub(super) rs2: u8,
    pub(super) rd: u8,
    pub(super) flags: u8,
    pub(super) kind: Kind,
    pub(super) imm: u64,
}

pub(in crate::source_trace) fn compile_replay_slice(
    instructions: &[DecodedInstruction],
) -> Arc<[ReplayInst]> {
    if instructions.len() >= 16_384 && rayon::current_num_threads() > 1 {
        let compiled: Vec<_> = instructions
            .par_iter()
            .map(ReplayInst::from_decoded)
            .collect();
        return compiled.into();
    }
    instructions.iter().map(ReplayInst::from_decoded).collect()
}

impl ReplayInst {
    pub(in crate::source_trace) fn from_decoded(decoded: &DecodedInstruction) -> Self {
        let op = match decoded.action {
            StepAction::Memory(MemoryAccess::Load { width, .. }) => ReplayOp::Load {
                width,
                signed: matches!(decoded.kind, Kind::LB | Kind::LH | Kind::LW),
            },
            StepAction::Memory(MemoryAccess::Store { width }) => ReplayOp::Store { width },
            StepAction::Binary(binary) => ReplayOp::Binary(binary),
            StepAction::PortCall(call) => ReplayOp::PortCall(call),
            StepAction::Direct(..) => match decoded.kind {
                Kind::LUI => ReplayOp::Lui,
                Kind::AUIPC => ReplayOp::Auipc,
                Kind::JAL => ReplayOp::Jal,
                Kind::JALR => ReplayOp::Jalr,
                Kind::BEQ => ReplayOp::Beq,
                Kind::BNE => ReplayOp::Bne,
                Kind::BLT => ReplayOp::Blt,
                Kind::BGE => ReplayOp::Bge,
                Kind::BLTU => ReplayOp::Bltu,
                Kind::BGEU => ReplayOp::Bgeu,
                Kind::ADDI => ReplayOp::Addi,
                Kind::SLTI => ReplayOp::Slti,
                Kind::SLTIU => ReplayOp::Sltiu,
                Kind::XORI => ReplayOp::Xori,
                Kind::ORI => ReplayOp::Ori,
                Kind::ANDI => ReplayOp::Andi,
                Kind::SLLI => ReplayOp::Slli,
                Kind::SRLI => ReplayOp::Srli,
                Kind::SRAI => ReplayOp::Srai,
                Kind::ADD => ReplayOp::Add,
                Kind::SUB => ReplayOp::Sub,
                Kind::SLL => ReplayOp::Sll,
                Kind::SLT => ReplayOp::Slt,
                Kind::SLTU => ReplayOp::Sltu,
                Kind::XOR => ReplayOp::Xor,
                Kind::SRL => ReplayOp::Srl,
                Kind::SRA => ReplayOp::Sra,
                Kind::OR => ReplayOp::Or,
                Kind::AND => ReplayOp::And,
                Kind::FENCE => ReplayOp::Fence,
                Kind::ADDIW => ReplayOp::Addiw,
                Kind::SLLIW => ReplayOp::Slliw,
                Kind::SRLIW => ReplayOp::Srliw,
                Kind::SRAIW => ReplayOp::Sraiw,
                Kind::ADDW => ReplayOp::Addw,
                Kind::SUBW => ReplayOp::Subw,
                Kind::SLLW => ReplayOp::Sllw,
                Kind::SRLW => ReplayOp::Srlw,
                Kind::SRAW => ReplayOp::Sraw,
                Kind::MUL => ReplayOp::Mul,
                Kind::MULH => ReplayOp::Mulh,
                Kind::MULHSU => ReplayOp::Mulhsu,
                Kind::MULHU => ReplayOp::Mulhu,
                Kind::DIV => ReplayOp::Div,
                Kind::DIVU => ReplayOp::Divu,
                Kind::REM => ReplayOp::Rem,
                Kind::REMU => ReplayOp::Remu,
                Kind::MULW => ReplayOp::Mulw,
                Kind::DIVW => ReplayOp::Divw,
                Kind::DIVUW => ReplayOp::Divuw,
                Kind::REMW => ReplayOp::Remw,
                Kind::REMUW => ReplayOp::Remuw,
                _ => ReplayOp::Unsupported,
            },
            StepAction::Unsupported => ReplayOp::Unsupported,
        };
        let o = decoded.operands;
        let flags = u8::from(o.rs1.is_some())
            | (u8::from(o.rs2.is_some()) << 1)
            | (u8::from(o.rd.is_some()) << 2)
            | (u8::from(decoded.self_jump_continues) << 3);
        Self {
            op,
            rs1: o.rs1.unwrap_or(0),
            rs2: o.rs2.unwrap_or(0),
            rd: o.rd.unwrap_or(0),
            flags,
            kind: decoded.kind,
            imm: o.imm as u64,
        }
    }
}

pub(super) const RAM_NOOP: u8 = 0;
pub(super) const RAM_READ: u8 = 1;
pub(super) const RAM_WRITE: u8 = 2;

pub(super) struct SteppedRow {
    pub index: u32,
    pub ram_kind: u8,
    pub has_event: bool,
    pub pc: u64,
    pub next_pc: u64,
    pub rs1_value: u64,
    pub rs2_value: u64,
    pub rd_pre_value: u64,
    pub rd_post_value: u64,
    pub ram_address: u64,
    pub ram_pre_value: u64,
    pub ram_post_value: u64,
}

#[inline(always)]
pub(super) fn extend_load(width: AccessWidth, signed: bool, raw: u64) -> u64 {
    match (width, signed) {
        (AccessWidth::Byte, true) => raw as u8 as i8 as i64 as u64,
        (AccessWidth::Byte, false) => u64::from(raw as u8),
        (AccessWidth::Halfword, true) => raw as u16 as i16 as i64 as u64,
        (AccessWidth::Halfword, false) => u64::from(raw as u16),
        (AccessWidth::Word, true) => raw as u32 as i32 as i64 as u64,
        (AccessWidth::Word, false) => u64::from(raw as u32),
        (AccessWidth::Doubleword, _) => raw,
    }
}

#[inline(always)]
pub(super) fn step_mini<const IO: bool>(
    program: &SourceProgram,
    replay: &[ReplayInst],
    cpu: &mut MiniCpu,
    memory: &mut TapeReplay<'_, IO>,
    scratch: &mut [PortWords; 3],
    event: &mut Option<ExpandEvent>,
    records: Option<&mut ExecutionRecords>,
) -> Result<Option<SteppedRow>, SegmentError> {
    let pc = cpu.pc;
    let index = program
        .table
        .lookup(pc)
        .ok_or(SourceTraceError::PcOutsideProgram { pc })?;
    let inst = replay[index as usize];
    let a = cpu.x[usize::from(inst.rs1)];
    let b = cpu.x[usize::from(inst.rs2)];
    let rd_pre_value = cpu.x[usize::from(inst.rd)];
    let imm = inst.imm;
    let mut next_pc = pc.wrapping_add(INSTRUCTION_BYTES);
    let mut ram_kind = RAM_NOOP;
    let mut ram_address = 0_u64;
    let mut ram_pre_value = 0_u64;
    let mut ram_post_value = 0_u64;
    let mut has_event = false;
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
            write_rd = Some(pc.wrapping_add(INSTRUCTION_BYTES));
        }
        ReplayOp::Jalr => {
            next_pc = a.wrapping_add(imm) & !1;
            check_self_jump = next_pc == pc;
            write_rd = Some(pc.wrapping_add(INSTRUCTION_BYTES));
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
        ReplayOp::Addw => write_rd = Some((a as u32).wrapping_add(b as u32) as i32 as i64 as u64),
        ReplayOp::Subw => write_rd = Some((a as u32).wrapping_sub(b as u32) as i32 as i64 as u64),
        ReplayOp::Sllw => write_rd = Some(((a as u32) << (b & 31)) as i32 as i64 as u64),
        ReplayOp::Srlw => write_rd = Some(((a as u32) >> (b & 31)) as i32 as i64 as u64),
        ReplayOp::Sraw => write_rd = Some(((a as i32) >> (b & 31)) as i64 as u64),
        ReplayOp::Mul => write_rd = Some(a.wrapping_mul(b)),
        ReplayOp::Mulh => {
            write_rd = Some(((i128::from(a as i64) * i128::from(b as i64)) >> 64) as u64);
        }
        ReplayOp::Mulhsu => write_rd = Some(((i128::from(a as i64) * i128::from(b)) >> 64) as u64),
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
        ReplayOp::Mulw => write_rd = Some((a as u32).wrapping_mul(b as u32) as i32 as i64 as u64),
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
            let ea = a.wrapping_add(imm);
            let address = ea & !7;
            let offset = ea & 7;
            let bytes = u64::from(width.bytes());
            let _ = ea
                .checked_add(bytes - 1)
                .ok_or(SourceTraceError::OutOfBounds { pc, address: ea })?;
            let first = memory.word()?;
            let second = if offset + bytes > 8 {
                Some(memory.word()?)
            } else {
                None
            };
            let loaded = extend_load(width, signed, width.extract(first, offset, second));
            write_rd = Some(loaded);
            ram_kind = RAM_READ;
            ram_address = address;
            ram_pre_value = first;
            ram_post_value = first;
            if let Some(value) = second {
                *event = Some(ExpandEvent::Second(SecondWord {
                    row: cpu.trace_len as u64,
                    pre_value: value,
                    post_value: value,
                }));
                has_event = true;
            }
        }
        ReplayOp::Store { width } => {
            let ea = a.wrapping_add(imm);
            let offset = ea & 7;
            let bytes = u64::from(width.bytes());
            let last = ea
                .checked_add(bytes - 1)
                .ok_or(SourceTraceError::OutOfBounds { pc, address: ea })?;
            let first = memory.word()?;
            let second = if offset + bytes > 8 {
                Some(memory.word()?)
            } else {
                None
            };
            if IO {
                if let Some(io) = memory.io.as_mut() {
                    io.store(ea, last);
                }
            }
            let (first_write, second_write) = width.store_records(ea, b, first, second);
            memory.note_write(first_write);
            if let Some(write) = second_write {
                memory.note_write(write);
                *event = Some(ExpandEvent::Second(SecondWord {
                    row: cpu.trace_len as u64,
                    pre_value: write.pre_value,
                    post_value: write.post_value,
                }));
                has_event = true;
            }
            ram_kind = RAM_WRITE;
            ram_address = first_write.address;
            ram_pre_value = first_write.pre_value;
            ram_post_value = first_write.post_value;
        }
        ReplayOp::Binary(binary) => {
            let (value, pair) = execute_binary_mini(cpu, pc, inst, binary, records)?;
            write_rd = Some(value);
            if let Some(pair) = pair {
                *event = Some(ExpandEvent::GfPair(pair));
                has_event = true;
            }
        }
        ReplayOp::PortCall(call) => {
            *event = Some(ExpandEvent::Port(execute_port_mini::<IO>(
                cpu, pc, call, inst.kind, scratch, memory, records,
            )?));
            has_event = true;
        }
        ReplayOp::Unsupported => {
            if let Some(effect) = TerminalEffect::decode(inst.kind) {
                cpu.panicked = effect.panicked(cpu.panicked);
                return Ok(None);
            }
            return Err(SourceTraceError::UnsupportedInstruction {
                pc,
                kind: inst.kind,
            }
            .into());
        }
    }

    let rd_post_value = if let Some(value) = write_rd {
        if inst.rd != 0 {
            cpu.x[usize::from(inst.rd)] = value;
            value
        } else {
            0
        }
    } else {
        rd_pre_value
    };
    cpu.pc = next_pc;
    cpu.trace_len += 1;
    if check_self_jump && inst.flags & SELF_JUMP_CONTINUES == 0 {
        return Err(SourceTraceError::EndedWithoutHalt { pc }.into());
    }
    Ok(Some(SteppedRow {
        index,
        ram_kind,
        has_event,
        pc,
        next_pc,
        rs1_value: a,
        rs2_value: b,
        rd_pre_value,
        rd_post_value,
        ram_address,
        ram_pre_value,
        ram_post_value,
    }))
}

#[cold]
#[inline(never)]
fn execute_binary_mini(
    cpu: &mut MiniCpu,
    pc: u64,
    inst: ReplayInst,
    binary: BinaryMultiply,
    records: Option<&mut ExecutionRecords>,
) -> Result<(u64, Option<GfPairWords>), SegmentError> {
    let unsupported = SourceTraceError::UnsupportedInstruction {
        pc,
        kind: inst.kind,
    };
    if inst.flags & (HAS_RS1 | HAS_RS2 | HAS_RD) != (HAS_RS1 | HAS_RS2 | HAS_RD) {
        return Err(unsupported.into());
    }
    let (rd, rs1, rs2) = (inst.rd, inst.rs1, inst.rs2);
    let flavour = binary.flavour();
    let cycle = cpu.trace_len as u64;
    match binary {
        BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
            let left = cpu.x[usize::from(rs1)];
            let right = cpu.x[usize::from(rs2)];
            let product = carryless_product(left, right);
            if rd != 0 {
                if let Some(records) = records {
                    records.carryless.push(
                        CarrylessRecord::from_product(cycle, flavour, product)
                            .map_err(|_| unsupported)?,
                    );
                }
            }
            let value =
                CarrylessRecord::result_from_product(flavour, product).map_err(|_| unsupported)?;
            Ok((value, None))
        }
        BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
            if [rd, rs1, rs2]
                .into_iter()
                .any(|r| !(2..=30).contains(&r) || r & 1 != 0)
            {
                return Err(unsupported.into());
            }
            let rs1_hi = cpu.x[usize::from(rs1 + 1)];
            let rs2_hi = cpu.x[usize::from(rs2 + 1)];
            let rd_hi_pre = cpu.x[usize::from(rd + 1)];
            let left = u128::from(cpu.x[usize::from(rs1)]) | (u128::from(rs1_hi) << 64);
            let right = u128::from(cpu.x[usize::from(rs2)]) | (u128::from(rs2_hi) << 64);
            let old = u128::from(cpu.x[usize::from(rd)]) | (u128::from(rd_hi_pre) << 64);
            let (a, b, addend) = match binary {
                BinaryMultiply::Fmul128 => (left, right, 0),
                BinaryMultiply::Fmacc128 => (left, right, old),
                BinaryMultiply::Fhorner128 => (old, left, right),
                _ => return Err(unsupported.into()),
            };
            let product = gf128_product(a, b);
            let value = product ^ addend;
            let rd_hi_post = (value >> 64) as u64;
            let pair = GfPairWords {
                cycle,
                rs1_hi,
                rs2_hi,
                rd_hi_pre,
                rd_hi_post,
            };
            if let Some(records) = records {
                records
                    .gf
                    .push(GfRecord::from_pair(flavour, &pair).map_err(|_| unsupported)?);
            }
            cpu.x[usize::from(rd + 1)] = rd_hi_post;
            Ok((value as u64, Some(pair)))
        }
    }
}

#[cold]
#[inline(never)]
fn execute_port_mini<const IO: bool>(
    cpu: &MiniCpu,
    pc: u64,
    arithmetic: MemoryCall,
    kind: Kind,
    scratch: &mut [PortWords; 3],
    memory: &mut TapeReplay<'_, IO>,
    records: Option<&mut ExecutionRecords>,
) -> Result<PortCycle, SegmentError> {
    let cycle = cpu.trace_len;
    let unsupported = SourceTraceError::UnsupportedInstruction { pc, kind };
    let _ = cycle.checked_add(1).ok_or(unsupported)?;
    let call = match arithmetic {
        MemoryCall::Keccak(flavour) => PortCall::Keccak(flavour),
        MemoryCall::Bigint(flavour) => PortCall::Bigint(flavour),
    };
    let ports = &mut scratch[..call.ports().count()];
    for (port, snapshot) in call.ports().zip(&mut *ports) {
        let base = cpu.x[usize::from(port.base_register)];
        let first_address = base
            .checked_add(8 * port.ram_first_word as u64)
            .ok_or(SourceTraceError::OutOfBounds { pc, address: base })?;
        let last = (port.words as u64 - 1) * 8;
        if !first_address.is_multiple_of(8) || first_address.checked_add(last).is_none() {
            return Err(SourceTraceError::OutOfBounds {
                pc,
                address: first_address,
            }
            .into());
        }
        snapshot.first_address = first_address;
        snapshot.pre_words.clear();
        if snapshot.pre_words.capacity() < port.words {
            snapshot.pre_words.reserve_exact(port.words);
        }
        for _ in 0..port.words {
            snapshot.pre_words.push(memory.word()?);
        }
    }
    let (writer, descriptor) = call
        .ports()
        .enumerate()
        .find(|(_, descriptor)| descriptor.access.writes())
        .ok_or(unsupported)?;
    let base = ports[writer].first_address;
    let tape_output = memory.port_output(cycle as u64, descriptor.words)?;
    if let Some(records) = records {
        match arithmetic {
            MemoryCall::Keccak(flavour) => {
                let (record, _) =
                    KeccakRecord::from_ports_with_output(flavour, cycle, ports, Some(&tape_output));
                records.keccak.push(record);
            }
            MemoryCall::Bigint(flavour) => {
                let output = tape_output
                    .get(..BigintFlavour::WORDS)
                    .and_then(|words| words.try_into().ok())
                    .ok_or(unsupported)?;
                let input = BigintCallRecord::input(flavour, ports).ok_or(unsupported)?;
                let outputs = BigintOutputs::from_words_with_result(flavour, input, output)
                    .map_err(|_| unsupported)?;
                records.bigint.push(BigintCallRecord {
                    flavour,
                    cycle,
                    outputs,
                });
            }
        }
    }
    let new_words = tape_output.get(..descriptor.words).ok_or(unsupported)?;
    if IO {
        if let Some(io) = memory.io.as_mut() {
            let last = base + (new_words.len() as u64 - 1) * 8 + 7;
            io.store(base, last);
        }
    }
    let mut payload_ports = Vec::with_capacity(ports.len());
    for (index, port) in ports.iter().enumerate() {
        let xor_deltas = (index == writer).then(|| {
            port.pre_words
                .iter()
                .zip(new_words)
                .map(|(&old, &new)| old ^ new)
                .collect()
        });
        payload_ports.push(PortWords {
            first_address: port.first_address,
            pre_words: port.pre_words.clone(),
            xor_deltas,
        });
    }
    for (lane, &new) in new_words.iter().enumerate() {
        let address = base + 8 * lane as u64;
        if address == memory.word_zero_address {
            memory.word_zero = new;
        }
    }
    Ok(PortCycle {
        cycle,
        call,
        ports: payload_ports,
    })
}
