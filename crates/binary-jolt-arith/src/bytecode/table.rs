use thiserror::Error;

use super::{Bytecode, BytecodeRow, BytecodeRowError, Grid, LoweringError, Stride};
use crate::Configuration;
#[cfg(any(test, feature = "test-utils"))]
use crate::Layout;
use crate::{CycleFacts, Variant, WORD_BYTES};

/// Invalid dimensions or address bounds of a dense bytecode PC range.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ApertureError {
    #[error("bytecode exponent {log_K} is unsupported or its table cannot fit this platform")]
    Dimension { log_K: usize },
    #[error("bytecode base {pc_base} is not a multiple of four")]
    PcAlignment { pc_base: u64 },
    #[error("valid PCs span {extent} rows, exceeding bytecode capacity {rows}")]
    Extent { extent: u64, rows: usize },
    #[error("bytecode base {pc_base} plus four times capacity {rows} exceeds 2^64")]
    BaseOverflow { pc_base: u64, rows: usize },
}

/// A bytecode table or final-PC statement error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BytecodeError {
    #[error(transparent)]
    Lowering(#[from] LoweringError),
    #[error("program has no valid instruction")]
    EmptyProgram,
    #[error("continuation option requires an aperture and may be added only once")]
    ContinuationOption,
    #[error(transparent)]
    PcRange(#[from] ApertureError),
    #[error("allocation of bytecode table with {rows} rows failed")]
    TableAllocationFailed { rows: usize },
    #[error("bytecode lowering worker panicked")]
    WorkerPanicked,
    #[error("bytecode row {index}: {source}")]
    Row {
        index: usize,
        source: BytecodeRowError,
    },
    #[error("bytecode row {index} PC {pc} is not a multiple of four")]
    PcNotMultipleOfFour { index: usize, pc: u64 },
    #[error("bytecode rows {first} and {second} repeat PC {pc}")]
    DuplicatePc {
        first: usize,
        second: usize,
        pc: u64,
    },
    #[error("final PC {final_pc} is not in valid bytecode")]
    FinalPcNotInBytecode { final_pc: u64 },
}

impl Bytecode {
    /// Bytecode of `rows` exactly, padded with invalid rows to `layout`'s size,
    /// with none of the preprocessing checks: for tests of consumers given rows
    /// that no public constructor produces.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn with_rows_for_test(mut rows: Vec<BytecodeRow>, layout: &Layout) -> Self {
        let pc_base = rows
            .iter()
            .filter(|row| row.variant.is_some())
            .map(|row| row.pc)
            .min()
            .unwrap_or(0);
        let extent = rows.len() as u64;
        rows.resize(1 << layout.log_K_bytecode(), BytecodeRow::default());
        Self {
            rows,
            grid: Grid::for_configuration(pc_base, extent, layout.configuration()),
            log_K: layout.log_K_bytecode(),
            lowest_address: layout.lowest_address(),
            configuration: layout.configuration(),
            opcodes: Vec::new(),
        }
    }

    pub(super) fn capacity(
        log_K: usize,
        configuration: Configuration,
    ) -> Result<usize, ApertureError> {
        if !(1..=configuration.max_log_bytecode()).contains(&log_K) {
            return Err(ApertureError::Dimension { log_K });
        }
        let capacity = 1_usize
            .checked_shl(log_K as u32)
            .ok_or(ApertureError::Dimension { log_K })?;
        if capacity > isize::MAX as usize / std::mem::size_of::<BytecodeRow>() {
            return Err(ApertureError::Dimension { log_K });
        }
        Ok(capacity)
    }
    /// Checks the bytecode exponent, aligned base, extent and nonwrapping PC
    /// range. The endpoint may equal `2^64`; an empty extent is permitted for
    /// metadata validation, while preprocessing separately requires a valid row.
    pub fn check_aperture(
        pc_base: u64,
        extent: u64,
        log_K: usize,
        configuration: Configuration,
    ) -> Result<(), ApertureError> {
        let rows = Self::capacity(log_K, configuration)?;
        let grid = Grid::new(pc_base, Stride::FULL, extent, false);
        if !grid.is_text_pc(pc_base) {
            return Err(ApertureError::PcAlignment { pc_base });
        }
        if u128::from(extent) > rows as u128 {
            return Err(ApertureError::Extent { extent, rows });
        }
        if grid.table_end(rows as u64) > 1_u128 << 64 {
            return Err(ApertureError::BaseOverflow { pc_base, rows });
        }
        Ok(())
    }

    /// Exactly `2^log_K` rows, including invalid padding.
    #[inline]
    pub fn rows(&self) -> &[BytecodeRow] {
        &self.rows
    }

    /// Dense rows up to the last valid instruction, including holes and
    /// excluding padding. Slice offsets are dense bytecode indices.
    #[expect(
        clippy::indexing_slicing,
        reason = "preprocess bounds extent by the private immutable row table's capacity"
    )]
    pub fn decoded_rows(&self) -> &[BytecodeRow] {
        &self.rows[..self.grid.extent() as usize]
    }

    /// Least valid PC, a multiple of four.
    pub fn pc_base(&self) -> u64 {
        self.grid.pc_base()
    }

    /// The table's PC grid.
    #[inline]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// PC at a dense table index, including holes and padding. Returns `None`
    /// outside the table; `preprocess` enforces a nonwrapping PC range.
    #[inline]
    pub fn pc_at_index(&self, index: usize) -> Option<u64> {
        if index >= self.rows.len() {
            return None;
        }
        self.grid.pc_at(index as u64)
    }

    /// Number of dense rows through the largest valid PC, holes included.
    pub fn extent(&self) -> u64 {
        self.grid.extent()
    }

    /// Exponent from the supplied layout.
    #[inline]
    pub fn log_K(&self) -> usize {
        self.log_K
    }

    /// RAM base used to normalize memory immediates.
    #[inline]
    pub fn lowest_address(&self) -> u64 {
        self.lowest_address
    }

    /// Index of a valid row with this PC; invalid and padding rows are excluded.
    #[inline]
    pub fn index_of_pc(&self, pc: u64) -> Option<usize> {
        let index = usize::try_from(self.grid.index_of(pc)?).ok()?;
        let row = self.rows.get(index)?;
        (row.variant.is_some() && row.pc == pc).then_some(index)
    }

    /// The one configuration used for admission and lowering.
    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    /// Whether `fact`'s scalar access crosses into the next word, which only
    /// a Zicclsm bytecode admits.
    pub fn straddles(&self, fact: &CycleFacts) -> bool {
        let row = self.rows.get(fact.bytecode_index as usize);
        self.configuration.zicclsm()
            && row.is_some_and(|row| {
                row.variant.and_then(Variant::access).is_some_and(|access| {
                    fact.rs2_value.wrapping_add(row.imm) % WORD_BYTES + u64::from(access.width)
                        > WORD_BYTES
                })
            })
    }

    /// Version 2 program-digest opcode of a family text row at a dense index:
    /// `64 + i` for the `i`-th RV64M instruction, also when it lowers to
    /// `NOOP`, 80 to 85 for the binary-field flavours, 96 to 99 for Keccak and
    /// 112 to 121 for Bigint. An RV64I row returns `None` and uses its variant.
    pub fn family_opcode(&self, index: usize) -> Option<u8> {
        self.opcodes
            .binary_search_by_key(&index, |&(row, _)| row)
            .ok()
            .and_then(|position| self.opcodes.get(position))
            .map(|&(_, opcode)| opcode)
    }

    /// Checks the public `FinalPC` names a valid text row.
    #[inline]
    pub fn final_pc_index(&self, final_pc: u64) -> Result<usize, BytecodeError> {
        self.index_of_pc(final_pc)
            .filter(|&index| {
                !self.configuration.ap()
                    || (index as u64) < self.grid.extent()
                    || Some(index as u64) == self.grid.pad_index()
            })
            .ok_or(BytecodeError::FinalPcNotInBytecode { final_pc })
    }
}
