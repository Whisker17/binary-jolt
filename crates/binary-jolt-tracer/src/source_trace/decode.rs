use binary_jolt_arith::{
    family::binary::{CarrylessRecord, GfRecord},
    MemoryCall,
};
#[cfg(feature = "transpile-experimental")]
use binary_jolt_isa::gf128_product;
use binary_jolt_isa::INSTRUCTION_BYTES;
use binary_jolt_isa::{carryless_product, BinaryMultiply, GfPairWords, PortCall, SourceTraceError};
use jolt_riscv::{NormalizedOperands, SourceInstructionKind as Kind};
use tracer::emulator::cpu::Cpu;
use tracer::instruction::Instruction;
#[cfg(feature = "transpile-experimental")]
use tracer::instruction::RISCVInstruction;

use super::{ram::AccessWidth, CallRecords, SourceProgram};

#[derive(Clone, Copy)]
pub(crate) enum MemoryAccess {
    Load {
        width: AccessWidth,
        extend: fn(u64) -> i64,
    },
    Store {
        width: AccessWidth,
    },
}

#[derive(Clone, Copy)]
pub(super) enum StepAction {
    Direct(#[cfg(feature = "transpile-experimental")] fn(&Instruction, &mut Cpu)),
    Memory(MemoryAccess),
    Binary(BinaryMultiply),
    PortCall(MemoryCall),
    Unsupported,
}

pub(crate) struct DecodedInstruction {
    pub(crate) instruction: Instruction,
    pub(crate) kind: Kind,
    pub(crate) operands: NormalizedOperands,
    pub(super) self_jump_continues: bool,
    pub(super) action: StepAction,
}

impl DecodedInstruction {
    #[inline]
    pub(crate) fn access(&self) -> Option<MemoryAccess> {
        match self.action {
            StepAction::Memory(access) => Some(access),
            _ => None,
        }
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn is_pair(&self) -> bool {
        matches!(self.action, StepAction::Binary(op) if op.is_pair())
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn port_call(&self) -> Option<MemoryCall> {
        match self.action {
            StepAction::PortCall(call) => Some(call),
            _ => None,
        }
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn enable_port_call(&mut self, call: MemoryCall) {
        self.action = StepAction::PortCall(call);
        let (rs1, rs2, rd) = PortCall::ROW_OPERANDS;
        self.operands = NormalizedOperands {
            rs1: Some(rs1),
            rs2: Some(rs2),
            rd: Some(rd),
            imm: 0,
        };
    }

    pub(crate) fn new(instruction: Instruction, port: bool) -> Self {
        let source = instruction.source_instruction();
        let kind = source.kind();
        let access = match kind {
            Kind::LB => Some(MemoryAccess::Load {
                width: AccessWidth::Byte,
                extend: |value| value as u8 as i8 as i64,
            }),
            Kind::LBU => Some(MemoryAccess::Load {
                width: AccessWidth::Byte,
                extend: |value| value as u8 as i64,
            }),
            Kind::LH => Some(MemoryAccess::Load {
                width: AccessWidth::Halfword,
                extend: |value| value as u16 as i16 as i64,
            }),
            Kind::LHU => Some(MemoryAccess::Load {
                width: AccessWidth::Halfword,
                extend: |value| value as u16 as i64,
            }),
            Kind::LW => Some(MemoryAccess::Load {
                width: AccessWidth::Word,
                extend: |value| value as u32 as i32 as i64,
            }),
            Kind::LWU => Some(MemoryAccess::Load {
                width: AccessWidth::Word,
                extend: |value| value as u32 as i64,
            }),
            Kind::LD => Some(MemoryAccess::Load {
                width: AccessWidth::Doubleword,
                extend: |value| value as i64,
            }),
            Kind::SB => Some(MemoryAccess::Store {
                width: AccessWidth::Byte,
            }),
            Kind::SH => Some(MemoryAccess::Store {
                width: AccessWidth::Halfword,
            }),
            Kind::SW => Some(MemoryAccess::Store {
                width: AccessWidth::Word,
            }),
            Kind::SD => Some(MemoryAccess::Store {
                width: AccessWidth::Doubleword,
            }),
            _ => None,
        };
        let self_jump_continues = instruction
            .try_jolt_instruction_row()
            .is_ok_and(|row| !row.self_jump_repeats());
        let inline = source.row().inline;
        let action = if let Some(access) = access {
            StepAction::Memory(access)
        } else if let Some(call) = inline.and_then(MemoryCall::from_key) {
            if port {
                StepAction::PortCall(call)
            } else {
                StepAction::Unsupported
            }
        } else if let Some(binary) = inline.and_then(BinaryMultiply::from_key) {
            StepAction::Binary(binary)
        } else {
            direct_action(&instruction)
        };
        let operands = if matches!(action, StepAction::PortCall(_)) {
            let (rs1, rs2, rd) = PortCall::ROW_OPERANDS;
            NormalizedOperands {
                rs1: Some(rs1),
                rs2: Some(rs2),
                rd: Some(rd),
                imm: 0,
            }
        } else {
            source.row().operands
        };
        Self {
            instruction,
            kind,
            operands,
            self_jump_continues,
            action,
        }
    }
}

fn direct_action(instruction: &Instruction) -> StepAction {
    macro_rules! executors {
        ($($kind:ident),+ $(,)?) => {
            match instruction {
                $(Instruction::$kind(_) => StepAction::Direct(
                    #[cfg(feature = "transpile-experimental")]
                    |instruction, cpu| {
                        let Instruction::$kind(op) = instruction else {
                            unreachable!("decoded instruction and executor must agree");
                        };
                        op.execute(cpu, &mut Default::default());
                    },
                ),)+
                _ => StepAction::Unsupported,
            }
        };
    }
    executors!(
        LUI, AUIPC, JAL, JALR, BEQ, BNE, BLT, BGE, BLTU, BGEU, ADDI, SLTI, SLTIU, XORI, ORI, ANDI,
        SLLI, SRLI, SRAI, ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND, FENCE, ADDIW, SLLIW,
        SRLIW, SRAIW, ADDW, SUBW, SLLW, SRLW, SRAW, MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU,
        MULW, DIVW, DIVUW, REMW, REMUW,
    )
}

impl SourceProgram {
    #[cfg(feature = "transpile-experimental")]
    #[inline(always)]
    pub(crate) fn execute_nonmemory(
        &self,
        cpu: &mut Cpu,
        index: u32,
        pc: u64,
    ) -> Result<(), SourceTraceError> {
        self.execute_nonmemory_with_gf(cpu, index, pc, gf128_product, None)
    }

    #[cfg(feature = "transpile-experimental")]
    #[inline(always)]
    pub(crate) fn execute_nonmemory_with_gf(
        &self,
        cpu: &mut Cpu,
        index: u32,
        pc: u64,
        multiply: impl Fn(u128, u128) -> u128,
        capture: Option<(u64, &mut CallRecords)>,
    ) -> Result<(), SourceTraceError> {
        let instruction = &self.instructions[index as usize];
        cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
        match instruction.action {
            StepAction::Direct(execute) => execute(&instruction.instruction, cpu),
            StepAction::Binary(binary) => {
                Self::execute_binary(cpu, pc, instruction, binary, multiply, capture)?;
            }
            _ => {
                return Err(SourceTraceError::UnsupportedInstruction {
                    pc,
                    kind: instruction.kind,
                })
            }
        }
        Ok(())
    }

    pub(super) fn execute_binary(
        cpu: &mut Cpu,
        pc: u64,
        instruction: &DecodedInstruction,
        binary: BinaryMultiply,
        multiply: impl Fn(u128, u128) -> u128,
        capture: Option<(u64, &mut CallRecords)>,
    ) -> Result<(), SourceTraceError> {
        let operands = instruction.operands;
        let kind = instruction.kind;
        let unsupported = SourceTraceError::UnsupportedInstruction { pc, kind };
        let rd = operands.rd.ok_or(unsupported)?;
        let rs1 = operands.rs1.ok_or(unsupported)?;
        let rs2 = operands.rs2.ok_or(unsupported)?;
        let flavour = binary.flavour();
        let value = match binary {
            BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
                let left = cpu.read_register(rs1) as u64;
                let right = cpu.read_register(rs2) as u64;
                let product = carryless_product(left, right);
                if let Some((cycle, records)) =
                    capture.filter(|_| rd != 0).and_then(|(cycle, calls)| {
                        calls.execution.as_mut().map(|records| (cycle, records))
                    })
                {
                    records.carryless.push(
                        CarrylessRecord::from_product(cycle, flavour, product)
                            .map_err(|_| unsupported)?,
                    );
                }
                CarrylessRecord::result_from_product(flavour, product).map_err(|_| unsupported)?
            }
            BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
                if [rd, rs1, rs2]
                    .into_iter()
                    .any(|r| !(2..=30).contains(&r) || r & 1 != 0)
                {
                    return Err(unsupported);
                }
                let high = |r: u8| cpu.read_register(r + 1) as u64;
                let (rs1_hi, rs2_hi, rd_hi_pre) = (high(rs1), high(rs2), high(rd));
                let pair = |r, hi| u128::from(cpu.read_register(r) as u64) | (u128::from(hi) << 64);
                let (left, right, old) =
                    (pair(rs1, rs1_hi), pair(rs2, rs2_hi), pair(rd, rd_hi_pre));
                let (a, b, addend) = match binary {
                    BinaryMultiply::Fmul128 => (left, right, 0),
                    BinaryMultiply::Fmacc128 => (left, right, old),
                    BinaryMultiply::Fhorner128 => (old, left, right),
                    _ => return Err(unsupported),
                };
                let product = multiply(a, b);
                let value = product ^ addend;
                let rd_hi_post = (value >> 64) as u64;
                if let Some((cycle, calls)) = capture {
                    let pair = GfPairWords {
                        cycle,
                        rs1_hi,
                        rs2_hi,
                        rd_hi_pre,
                        rd_hi_post,
                    };
                    calls.gf_pairs.push(pair);
                    if let Some(records) = &mut calls.execution {
                        records
                            .gf
                            .push(GfRecord::from_pair(flavour, &pair).map_err(|_| unsupported)?);
                    }
                }
                cpu.write_register(usize::from(rd + 1), rd_hi_post as i64);
                value as u64
            }
        };
        cpu.write_register(usize::from(rd), value as i64);
        cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
        Ok(())
    }
}
