use std::{
    num::NonZeroUsize,
    panic::{catch_unwind, AssertUnwindSafe},
    thread::{available_parallelism, scope, Builder, ScopedJoinHandle},
};

use super::{Bytecode, BytecodeError, BytecodeRow, Grid, Stride};
use crate::{Configuration, Layout, LayoutError};
use jolt_riscv::SourceInstruction;
use thiserror::Error;

/// Errors while choosing the canonical bytecode table size for a decoded image.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImageBytecodeError {
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Bytecode(#[from] BytecodeError),
    #[error("bytecode row {index} at {pc:#x} is invalid")]
    InvalidSourceRow { index: usize, pc: u64 },
}

impl Bytecode {
    /// Sizes the table for the source text using the canonical lowering.
    pub fn preprocess_image(
        instructions: &[SourceInstruction],
        lowest: u64,
        configuration: Configuration,
    ) -> Result<Self, ImageBytecodeError> {
        if let Some(bytecode) =
            Self::try_preprocess_sorted_image(instructions, lowest, configuration)?
        {
            return Ok(bytecode);
        }
        let initial_b = instructions.len().max(2).next_power_of_two().ilog2() as usize;
        let layout = Layout::new_with_configuration(
            initial_b,
            configuration.min_log_ram(),
            lowest,
            configuration,
        )?;
        let _ = Self::capacity(layout.log_K_bytecode(), layout.configuration())
            .map_err(BytecodeError::from)?;
        let (mut decoded, opcodes) = Self::lower_source_rows(instructions, &layout)?;
        Self::sort_unique_rows(&mut decoded)?;
        let layout = if let (Some((_, first)), Some((_, last))) = (decoded.first(), decoded.last())
        {
            let extent = Stride::FULL.slots(last.pc - first.pc) + 1;
            if extent > (1_u64 << initial_b) {
                if let Some(next_pow) = extent.checked_next_power_of_two() {
                    let b = next_pow.ilog2() as usize;
                    Layout::new_with_configuration(
                        b,
                        configuration.min_log_ram(),
                        lowest,
                        configuration,
                    )?
                } else {
                    layout
                }
            } else {
                layout
            }
        } else {
            layout
        };
        let bytecode = Self::place_sorted(decoded, opcodes, &layout)?;
        for (index, instruction) in instructions.iter().enumerate() {
            let pc = instruction.row().address as u64;
            if bytecode.index_of_pc(pc).is_none() {
                return Err(ImageBytecodeError::InvalidSourceRow { index, pc });
            }
        }
        Ok(bytecode)
    }

    /// Direct parallel lowering into the final dense table when source
    /// instructions are strictly sorted on the 4-byte text grid. Falls back to
    /// the general path on any edge case so diagnostics remain identical.
    fn try_preprocess_sorted_image(
        instructions: &[SourceInstruction],
        lowest: u64,
        configuration: Configuration,
    ) -> Result<Option<Self>, ImageBytecodeError> {
        const PAR_MIN_ROWS: usize = 16_384;
        if instructions.len() < PAR_MIN_ROWS {
            return Ok(None);
        }
        let workers = available_parallelism().map_or(1, NonZeroUsize::get).min(16);
        Self::try_preprocess_sorted_image_with(
            instructions,
            lowest,
            configuration,
            workers,
            Self::check_sorted_chunk,
            Self::source_row,
        )
    }

    pub(super) fn check_sorted_chunk(chunk: &[SourceInstruction], prev_pc: Option<u64>) -> bool {
        let mut prior = prev_pc;
        for inst in chunk {
            let row = inst.row();
            let pc = row.address as u64;
            if row.is_compressed || !Stride::FULL.is_text_pc(pc) {
                return false;
            }
            if prior.is_some_and(|prev| pc <= prev) {
                return false;
            }
            prior = Some(pc);
        }
        true
    }

    pub(super) fn try_preprocess_sorted_image_with<F, G>(
        instructions: &[SourceInstruction],
        lowest: u64,
        configuration: Configuration,
        workers: usize,
        check_chunk: F,
        lower_row: G,
    ) -> Result<Option<Self>, ImageBytecodeError>
    where
        F: Fn(&[SourceInstruction], Option<u64>) -> bool + Sync,
        G: Fn(
                usize,
                &SourceInstruction,
                &Layout,
                &mut Vec<(u64, u8)>,
            ) -> Result<BytecodeRow, BytecodeError>
            + Sync,
    {
        if workers <= 1 {
            return Ok(None);
        }
        let (Some(first), Some(last)) = (instructions.first(), instructions.last()) else {
            return Ok(None);
        };
        let pc_base = first.row().address as u64;
        let last_pc = last.row().address as u64;
        if !Stride::FULL.is_text_pc(pc_base) || last_pc < pc_base {
            return Ok(None);
        }
        let is_sorted_aligned = {
            let chunk_len = instructions.len().div_ceil(workers);
            let check_chunk = &check_chunk;
            scope(|s| {
                enum SortOutcome<'scope> {
                    Spawned(ScopedJoinHandle<'scope, bool>),
                    Inline(Result<bool, ()>),
                }
                let mut outcomes = Vec::with_capacity(workers);
                for (chunk_idx, chunk) in instructions.chunks(chunk_len).enumerate() {
                    let prev_pc = (chunk_idx > 0)
                        .then(|| {
                            instructions
                                .get(chunk_idx * chunk_len - 1)
                                .map(|inst| inst.row().address as u64)
                        })
                        .flatten();
                    if let Ok(handle) =
                        Builder::new().spawn_scoped(s, move || check_chunk(chunk, prev_pc))
                    {
                        outcomes.push(SortOutcome::Spawned(handle));
                    } else {
                        let inline = catch_unwind(AssertUnwindSafe(|| check_chunk(chunk, prev_pc)))
                            .map_err(|_| ());
                        outcomes.push(SortOutcome::Inline(inline));
                    }
                }
                let mut all_sorted = true;
                let mut panicked = false;
                for outcome in outcomes {
                    let joined = match outcome {
                        SortOutcome::Spawned(handle) => handle.join().map_err(|_| ()),
                        SortOutcome::Inline(result) => result,
                    };
                    if let Ok(sorted) = joined {
                        all_sorted &= sorted;
                    } else {
                        panicked = true;
                    }
                }
                if panicked {
                    Err(BytecodeError::WorkerPanicked)
                } else {
                    Ok(all_sorted)
                }
            })?
        };
        if !is_sorted_aligned {
            return Ok(None);
        }
        let extent = Stride::FULL.slots(last_pc - pc_base) + 1;
        let initial_b = instructions.len().max(2).next_power_of_two().ilog2() as usize;
        let log_K = if extent > (1_u64 << initial_b) {
            let Some(next_pow) = extent.checked_next_power_of_two() else {
                return Ok(None);
            };
            next_pow.ilog2() as usize
        } else {
            initial_b
        };
        let Ok(layout) = Layout::new_with_configuration(
            log_K,
            configuration.min_log_ram(),
            lowest,
            configuration,
        ) else {
            return Ok(None);
        };
        let Ok(capacity) = Self::capacity(log_K, configuration) else {
            return Ok(None);
        };
        if Self::check_aperture(pc_base, extent, log_K, configuration).is_err() {
            return Ok(None);
        }
        let Ok(extent_usize) = usize::try_from(extent) else {
            return Ok(None);
        };
        let mut rows = Vec::new();
        rows.try_reserve_exact(capacity)
            .map_err(|_| BytecodeError::TableAllocationFailed { rows: capacity })?;
        rows.resize(capacity, BytecodeRow::default());
        let Some(active_rows) = rows.get_mut(..extent_usize) else {
            return Ok(None);
        };
        let chunk_slots = extent_usize.div_ceil(workers);
        let chunk_count = active_rows.len().div_ceil(chunk_slots);
        let layout_ref = &layout;
        let lower_row = &lower_row;
        let parts = scope(|s| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut aborted = false;
            for (chunk_idx, row_chunk) in active_rows.chunks_mut(chunk_slots).enumerate() {
                let slot_start = chunk_idx * chunk_slots;
                let Some(pc_start) = Stride::FULL
                    .offset(slot_start as u64)
                    .and_then(|offset| pc_base.checked_add(offset))
                else {
                    aborted = true;
                    break;
                };
                let inst_start =
                    instructions.partition_point(|inst| (inst.row().address as u64) < pc_start);
                let inst_end = if chunk_idx + 1 == chunk_count {
                    instructions.len()
                } else {
                    let slot_end = slot_start + row_chunk.len();
                    let Some(pc_end) = Stride::FULL
                        .offset(slot_end as u64)
                        .and_then(|offset| pc_base.checked_add(offset))
                    else {
                        aborted = true;
                        break;
                    };
                    instructions.partition_point(|inst| (inst.row().address as u64) < pc_end)
                };
                let Some(inst_slice) = instructions.get(inst_start..inst_end) else {
                    aborted = true;
                    break;
                };
                let spawned = Builder::new().spawn_scoped(s, move || {
                    let mut raw_opcodes = Vec::new();
                    for (offset, instruction) in inst_slice.iter().enumerate() {
                        let index = inst_start + offset;
                        let mut row =
                            lower_row(index, instruction, layout_ref, &mut raw_opcodes).ok()?;
                        if row.variant.is_none() || row.pc != instruction.row().address as u64 {
                            return None;
                        }
                        row.canonicalize_pc_plus_imm(configuration);
                        let local_slot =
                            usize::try_from(Stride::FULL.slots(row.pc - pc_start)).ok()?;
                        let slot = row_chunk.get_mut(local_slot)?;
                        *slot = row;
                    }
                    let mut indexed = Vec::with_capacity(raw_opcodes.len());
                    for (pc, opcode) in raw_opcodes {
                        let idx =
                            usize::try_from(Stride::FULL.slots(pc.checked_sub(pc_base)?)).ok()?;
                        indexed.push((idx, opcode));
                    }
                    Some(indexed)
                });
                if let Ok(handle) = spawned {
                    handles.push(handle);
                } else {
                    aborted = true;
                    break;
                }
            }
            let mut all_opcodes = Vec::with_capacity(handles.len());
            let mut missing = aborted;
            let mut panicked = false;
            for handle in handles {
                match handle.join() {
                    Ok(Some(part)) => {
                        if !panicked && !missing {
                            all_opcodes.push(part);
                        }
                    }
                    Ok(None) => missing = true,
                    Err(_) => panicked = true,
                }
            }
            if panicked {
                Err(BytecodeError::WorkerPanicked)
            } else if missing {
                Ok(None)
            } else {
                Ok(Some(all_opcodes))
            }
        })?;
        let Some(opcode_parts) = parts else {
            return Ok(None);
        };
        let total_opcodes: usize = opcode_parts.iter().map(Vec::len).sum();
        let mut opcodes = Vec::with_capacity(total_opcodes);
        for part in opcode_parts {
            opcodes.extend(part);
        }
        let grid = Grid::new(pc_base, Stride::FULL, extent, configuration.ap());
        Ok(Some(Self {
            rows,
            grid,
            log_K,
            lowest_address: lowest,
            configuration,
            opcodes,
        }))
    }
}
