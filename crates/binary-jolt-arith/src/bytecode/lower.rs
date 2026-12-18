use std::{
    num::NonZeroUsize,
    thread::{available_parallelism, scope},
};

use binary_jolt_isa::BinaryMultiply;
use jolt_riscv::{NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind};

use super::{
    ApertureError, Bytecode, BytecodeError, BytecodeRow, BytecodeRowError, Grid, LoweringError,
    LoweringInstruction, MemoryCall, Mode, Stride, INSTRUCTION_BYTES,
};
use crate::{Configuration, Layout, Variant};

pub(super) type LoweredSourceRows = (Vec<(usize, BytecodeRow)>, Vec<(u64, u8)>);

impl Bytecode {
    /// Places valid instructions at `Grid::index_of(pc)`, with `pc_base` the
    /// least valid PC. Holes and padding are zero rows. An admitted RV64M
    /// instruction lowers to one `ADVICE` row with its mode, or to the `NOOP`
    /// row when `rd = x0`. Rejects an RV64M
    /// instruction under a configuration without `m`, whatever its `rd`,
    /// malformed source operands, unaligned or repeated valid PCs, an empty
    /// program, an extent larger than the table, and a table whose PC range
    /// would wrap.
    pub fn preprocess(
        instructions: &[SourceInstruction],
        layout: &Layout,
    ) -> Result<Self, BytecodeError> {
        let _ = Self::capacity(layout.log_K_bytecode(), layout.configuration())?;
        let (decoded, opcodes) = Self::lower_source_rows(instructions, layout)?;
        Self::place(decoded, opcodes, layout)
    }

    /// Lowers decoded source instructions and multiply-family descriptors.
    /// Port calls lower to a single advice row.
    pub fn preprocess_descriptors(
        instructions: &[LoweringInstruction],
        layout: &Layout,
    ) -> Result<Self, BytecodeError> {
        let configuration = layout.configuration();
        Self::lower(
            instructions,
            layout,
            |index, instruction, opcodes| match instruction {
                LoweringInstruction::Source(source) => {
                    Self::source_row(index, source, layout, opcodes)
                }
                LoweringInstruction::Family {
                    pc,
                    mode,
                    rs1,
                    rs2,
                    rd,
                } => {
                    let row = Self::family_row(index, *pc, *mode, *rs1, *rs2, *rd, configuration)?;
                    opcodes.push((*pc, mode.opcode()));
                    Ok(row)
                }

                LoweringInstruction::Call {
                    pc,
                    family,
                    flavour,
                } => {
                    if !family.enabled(configuration) {
                        return Err(LoweringError::AbsentFamily {
                            family: u16::from(family.kind()),
                        }
                        .into());
                    }
                    let call = MemoryCall::from_index(*family, *flavour)
                        .ok_or(LoweringError::Flavour { flavour: *flavour })?;
                    let row = call.lower_port_call(*pc);
                    opcodes.push((*pc, call.opcode()));
                    Ok(row)
                }
            },
        )
    }

    /// Text rows of `instructions` in input order.
    /// `row` lowers one instruction and records the digest opcode of a family
    /// row; invalid rows are skipped.
    fn lower<I>(
        instructions: &[I],
        layout: &Layout,
        mut row: impl FnMut(usize, &I, &mut Vec<(u64, u8)>) -> Result<BytecodeRow, BytecodeError>,
    ) -> Result<Self, BytecodeError> {
        let _ = Self::capacity(layout.log_K_bytecode(), layout.configuration())?;
        let mut decoded = Vec::new();
        decoded.try_reserve_exact(instructions.len()).map_err(|_| {
            BytecodeError::TableAllocationFailed {
                rows: instructions.len(),
            }
        })?;
        let mut opcodes = Vec::new();
        for (index, instruction) in instructions.iter().enumerate() {
            let row = row(index, instruction, &mut opcodes)?;
            if row.variant.is_none() {
                continue;
            }
            if !Stride::FULL.is_text_pc(row.pc) {
                return Err(BytecodeError::PcNotMultipleOfFour { index, pc: row.pc });
            }
            decoded.push((index, row));
        }
        Self::place(decoded, opcodes, layout)
    }

    pub(super) fn lower_source_rows(
        instructions: &[SourceInstruction],
        layout: &Layout,
    ) -> Result<LoweredSourceRows, BytecodeError> {
        const PAR_MIN_ROWS: usize = 16_384;
        let workers = if instructions.len() >= PAR_MIN_ROWS {
            available_parallelism().map_or(1, NonZeroUsize::get).min(16)
        } else {
            1
        };
        if workers <= 1 {
            let mut decoded = Vec::new();
            decoded.try_reserve_exact(instructions.len()).map_err(|_| {
                BytecodeError::TableAllocationFailed {
                    rows: instructions.len(),
                }
            })?;
            let mut opcodes = Vec::new();
            for (index, instruction) in instructions.iter().enumerate() {
                let row = Self::source_row(index, instruction, layout, &mut opcodes)?;
                if row.variant.is_none() {
                    continue;
                }
                if !Stride::FULL.is_text_pc(row.pc) {
                    return Err(BytecodeError::PcNotMultipleOfFour { index, pc: row.pc });
                }
                decoded.push((index, row));
            }
            return Ok((decoded, opcodes));
        }
        Self::lower_source_rows_parallel(instructions, workers, |index, instruction, opcodes| {
            Self::source_row(index, instruction, layout, opcodes)
        })
    }

    pub(super) fn lower_source_rows_parallel<F>(
        instructions: &[SourceInstruction],
        workers: usize,
        lower_row: F,
    ) -> Result<LoweredSourceRows, BytecodeError>
    where
        F: Fn(usize, &SourceInstruction, &mut Vec<(u64, u8)>) -> Result<BytecodeRow, BytecodeError>
            + Sync,
    {
        if instructions.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let chunk_len = instructions.len().div_ceil(workers.max(1));
        let lower_row = &lower_row;
        let parts = scope(|s| {
            let handles: Vec<_> = instructions
                .chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    let base = chunk_idx * chunk_len;
                    s.spawn(move || {
                        let mut decoded = Vec::new();
                        decoded.try_reserve_exact(chunk.len()).map_err(|_| {
                            BytecodeError::TableAllocationFailed { rows: chunk.len() }
                        })?;
                        let mut opcodes = Vec::new();
                        for (offset, instruction) in chunk.iter().enumerate() {
                            let index = base + offset;
                            let row = lower_row(index, instruction, &mut opcodes)?;
                            if row.variant.is_none() {
                                continue;
                            }
                            if !Stride::FULL.is_text_pc(row.pc) {
                                return Err(BytecodeError::PcNotMultipleOfFour {
                                    index,
                                    pc: row.pc,
                                });
                            }
                            decoded.push((index, row));
                        }
                        Ok::<_, BytecodeError>((decoded, opcodes))
                    })
                })
                .collect();
            let mut results = Vec::with_capacity(handles.len());
            let mut first_error = None;
            let mut panicked = false;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(part)) => {
                        if !panicked && first_error.is_none() {
                            results.push(part);
                        }
                    }
                    Ok(Err(err)) => {
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                    Err(_) => panicked = true,
                }
            }
            if panicked {
                Err(BytecodeError::WorkerPanicked)
            } else if let Some(err) = first_error {
                Err(err)
            } else {
                Ok(results)
            }
        })?;
        let total_rows: usize = parts.iter().map(|(rows, _)| rows.len()).sum();
        let total_opcodes: usize = parts.iter().map(|(_, ops)| ops.len()).sum();
        let mut decoded = Vec::new();
        decoded
            .try_reserve_exact(total_rows)
            .map_err(|_| BytecodeError::TableAllocationFailed { rows: total_rows })?;
        let mut opcodes = Vec::with_capacity(total_opcodes);
        for (rows, ops) in parts {
            decoded.extend(rows);
            opcodes.extend(ops);
        }
        Ok((decoded, opcodes))
    }

    /// Family admission precedes the `rd = x0` rewrite. Calls record their source opcode in the program digest.
    pub(super) fn source_row(
        index: usize,
        instruction: &SourceInstruction,
        layout: &Layout,
        opcodes: &mut Vec<(u64, u8)>,
    ) -> Result<BytecodeRow, BytecodeError> {
        let kind = instruction.kind();
        let source = instruction.row();
        if layout.configuration().port_calls() {
            Self::check_port_source(instruction)?;
        }
        if kind == Kind::Inline {
            if let Some(key) = source.inline {
                let pc = source.address as u64;
                if let Some(call) = MemoryCall::from_key(key) {
                    if source.is_compressed
                        || source.operands
                            != (NormalizedOperands {
                                rd: Some(0),
                                rs1: Some(0),
                                rs2: Some(0),
                                imm: 0,
                            })
                    {
                        return Err(LoweringError::Encoding { pc }.into());
                    }
                    if !call.kind().enabled(layout.configuration()) {
                        return Err(LoweringError::AbsentFamily {
                            family: u16::from(call.family()),
                        }
                        .into());
                    }
                    let row = call.lower_port_call(pc);
                    opcodes.push((pc, call.opcode()));
                    return Ok(row);
                }
                if key.opcode == 0x0b && BinaryMultiply::from_key(key).is_none() {
                    return Err(LoweringError::Encoding { pc }.into());
                }
            }
        }
        let Some(mode) = Mode::for_instruction(instruction) else {
            return BytecodeRow::from_source(instruction, layout.lowest_address())
                .map_err(|source| BytecodeError::Row { index, source });
        };
        let configuration = layout.configuration();
        let source = instruction.row();
        let operands = source.operands;
        let required = |value: Option<u8>, operand| {
            value.ok_or(BytecodeError::Row {
                index,
                source: BytecodeRowError::MissingOperand { kind, operand },
            })
        };
        let rs1 = required(operands.rs1, "rs1")?;
        let rs2 = required(operands.rs2, "rs2")?;
        let rd = required(operands.rd, "rd")?;
        if operands.imm != 0 {
            return Err(BytecodeError::Row {
                index,
                source: BytecodeRowError::ImmediateOutOfRange {
                    kind,
                    immediate: operands.imm,
                },
            });
        }
        let pc = source.address as u64;
        let row = Self::family_row(index, pc, mode, rs1, rs2, rd, configuration)?;
        opcodes.push((pc, mode.opcode()));
        Ok(row)
    }

    /// The `ADVICE` row of an admitted family instruction with its mode, or
    /// the `NOOP` row when `rd = x0`. Admission precedes the rewrite.
    fn family_row(
        index: usize,
        pc: u64,
        mode: Mode,
        rs1: u8,
        rs2: u8,
        rd: u8,
        configuration: Configuration,
    ) -> Result<BytecodeRow, BytecodeError> {
        mode.admit(configuration)?;
        let pair = matches!(mode, Mode::Gf(_));
        for register in [rd, rs1, rs2] {
            if pair && (register == 0 || register >= 32 || register % 2 != 0) {
                return Err(LoweringError::RegisterPair { pc, register }.into());
            }
            if register >= 32 {
                return Err(BytecodeError::Row {
                    index,
                    source: BytecodeRowError::RegisterOutOfRange { register },
                });
            }
        }
        Ok(BytecodeRow {
            variant: Some(if rd == 0 {
                Variant::NOOP
            } else {
                Variant::ADVICE
            }),
            pc,
            fall_through_pc: pc.wrapping_add(INSTRUCTION_BYTES),
            imm: if rd == 0 { 0 } else { u64::from(mode.code()) },
            pc_plus_imm: pc,
            rs1,
            rs2,
            rd,
            mode: (rd != 0).then_some(mode),
            pair,
            ..BytecodeRow::default()
        })
    }

    pub(super) fn sort_unique_rows(
        decoded: &mut [(usize, BytecodeRow)],
    ) -> Result<(), BytecodeError> {
        let strictly_sorted = decoded.windows(2).all(|pair| {
            if let [(_, left), (_, right)] = pair {
                left.pc < right.pc
            } else {
                true
            }
        });
        if !strictly_sorted {
            decoded.sort_unstable_by_key(|&(index, row)| (row.pc, index));
            for pair in decoded.windows(2) {
                if let [(first, left), (second, right)] = pair {
                    if left.pc == right.pc {
                        return Err(BytecodeError::DuplicatePc {
                            first: *first,
                            second: *second,
                            pc: left.pc,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn place(
        mut decoded: Vec<(usize, BytecodeRow)>,
        opcodes: Vec<(u64, u8)>,
        layout: &Layout,
    ) -> Result<Self, BytecodeError> {
        let _ = Self::capacity(layout.log_K_bytecode(), layout.configuration())?;
        Self::sort_unique_rows(&mut decoded)?;
        Self::place_sorted(decoded, opcodes, layout)
    }

    pub(super) fn place_sorted(
        decoded: Vec<(usize, BytecodeRow)>,
        opcodes: Vec<(u64, u8)>,
        layout: &Layout,
    ) -> Result<Self, BytecodeError> {
        let log_K = layout.log_K_bytecode();
        let configuration = layout.configuration();
        let capacity = Self::capacity(log_K, configuration)?;
        let pc_base = decoded.first().ok_or(BytecodeError::EmptyProgram)?.1.pc;
        let last_pc = decoded.last().ok_or(BytecodeError::EmptyProgram)?.1.pc;
        let stride = Stride::FULL;
        let extent = stride.slots(last_pc - pc_base) + 1;
        let grid = Grid::new(pc_base, stride, extent, configuration.ap());
        Self::check_aperture(pc_base, extent, log_K, configuration)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(capacity)
            .map_err(|_| BytecodeError::TableAllocationFailed { rows: capacity })?;
        rows.resize(capacity, BytecodeRow::default());
        for (_, mut row) in decoded {
            row.canonicalize_pc_plus_imm(configuration);
            // The extent <= capacity check above bounds every dense placement.
            let slot = grid
                .index_of(row.pc)
                .and_then(|index| rows.get_mut(index as usize))
                .ok_or(ApertureError::Extent {
                    extent,
                    rows: capacity,
                })?;
            *slot = row;
        }
        let mut bytecode = Self {
            rows,
            grid,
            log_K,
            lowest_address: layout.lowest_address(),
            configuration,
            opcodes: Vec::new(),
        };
        bytecode.opcodes = opcodes
            .into_iter()
            .filter_map(|(pc, opcode)| Some((bytecode.index_of_pc(pc)?, opcode)))
            .collect();
        bytecode.opcodes.sort_unstable_by_key(|&(index, _)| index);
        Ok(bytecode)
    }
}
