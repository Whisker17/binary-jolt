//! Stateless generation of a cycle's committed sheet rows from trace facts.

use thiserror::Error as ThisError;

use crate::bytecode::Bytecode;
use crate::decode::{eval, SourceParts, Sources};
use crate::integer::MOpcode;
use crate::layout::{
    set_bit, AddressIndexWriter, BitsRow, Layout, LayoutError, MAX_LOG_SHEETS, WORD_BYTES,
};
use crate::variant::{BranchCondition, Variant};
use crate::words::BaseWords;

/// Facts for one fetched instruction. Register reads correspond to its source
/// selectors in the state before the cycle, with `x0` reading zero. Destination
/// pre-values and RAM pre-words come from that same state; destination values
/// are zero when `rd = x0`. A data access's RAM
/// index is `(address - LowestAddress) / 8`, and words are little endian.
/// `next_pc` is the semantic successor, normally the next fetched PC (or
/// `FinalPC` on the last cycle). At a continuation cut it remains `pc_out`
/// while the next fetched row is PAD; the corrected Next claim binds the gap. The
/// surrounding protocol owes the five obligations documented on [`BaseWords`];
/// this crate does not authenticate the facts. On a cycle without a RAM access,
/// `ram_word_index`, `ram_pre_value` and `ram_post_value` are zero by convention;
/// they are not read as the RAM word of the surrounding protocol.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CycleFacts {
    pub bytecode_index: u32,
    pub rs1_value: u64,
    pub rs2_value: u64,
    pub rd_pre_value: u64,
    pub rd_post_value: u64,
    pub ram_word_index: u64,
    pub ram_pre_value: u64,
    pub ram_post_value: u64,
    pub next_pc: u64,
    /// Previous cycle's normalized RAM address, or zero before the trace.
    pub prev_address: u64,
    /// Fall-through PC two cycles earlier, or zero before the trace.
    pub prev_ft2: u64,
}

/// Rows that a terminal trace of `rows` real cycles proves at: the next power of
/// two, at least two, or `None` when that overflows `usize`. Rows `rows..` are
/// stall cycles ([`CycleFacts::stall`]).
pub fn padded_len(rows: usize) -> Option<usize> {
    rows.max(2).checked_next_power_of_two()
}

impl CycleFacts {
    /// The stall cycle that pads a terminal trace past its real rows: the row at
    /// `final_pc`, the halt the run stopped before, executed in the state that
    /// the last real row left (the initial state when there is none). A halt
    /// names only `x0` and accesses no RAM, so the stall reads zeros and changes
    /// no state. Returns `None` when `final_pc` names no `SUCCESS` or `EBREAK`
    /// row with zero operands and immediate.
    /// It does not check that the row repeats (`NextPC = PC`); that is the row
    /// system's check.
    pub fn stall(bytecode: &Bytecode, final_pc: u64) -> Option<Self> {
        let index = bytecode.index_of_pc(final_pc)?;
        let row = bytecode.rows().get(index)?;
        let halt = matches!(row.variant, Some(Variant::SUCCESS | Variant::EBREAK))
            && row.imm == 0
            && row.rs1 == 0
            && row.rs2 == 0
            && row.rd == 0;
        if !halt {
            return None;
        }
        Some(Self {
            bytecode_index: u32::try_from(index).ok()?,
            next_pc: final_pc,
            ..Self::default()
        })
    }

    /// XOR update of the RAM word for a store, or destination register otherwise.
    #[inline(always)]
    pub fn increment(&self, variant: Variant) -> u64 {
        if variant.is_store() {
            self.ram_pre_value ^ self.ram_post_value
        } else {
            self.rd_pre_value ^ self.rd_post_value
        }
    }
}

#[cfg(test)]
#[path = "cycle_tests.rs"]
mod tests;

/// A fact or layout that cannot produce the canonical committed row.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum WitnessError {
    #[error("bytecode and committed layout have different sizes or lowest addresses")]
    LayoutMismatch,
    #[error("cycle facts length {facts} differs from output rows length {rows}")]
    LengthMismatch { facts: usize, rows: usize },
    #[error("bytecode index {bytecode_index} is outside the bytecode table")]
    BytecodeIndexOutOfRange { bytecode_index: u32 },
    #[error("bytecode index {bytecode_index} selects an invalid row")]
    InvalidRow { bytecode_index: u32 },
    #[error("relative RAM address {relative_address} is outside RAM")]
    AddressOutsideRam { relative_address: u64 },
    #[error("relative RAM address {relative_address} is not aligned to width {width}")]
    UnalignedAccess { relative_address: u64, width: u8 },
    #[error("RAM word index {found} differs from expected index {expected}")]
    RamWordIndexMismatch { expected: u64, found: u64 },
    #[error("committed layout write failed: {source}")]
    Layout { source: LayoutError },
}

/// The first failing cycle, relative to the slice passed to `fill`.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
#[error("cycle {cycle}: {error}")]
pub struct CycleError {
    pub cycle: usize,
    pub error: WitnessError,
}

/// One sheet's committed row, source parts, and optional RV64M advice.
pub struct ProducedCycle {
    pub bits: BitsRow,
    pub parts: SourceParts,
    pub integer_advice: Option<(MOpcode, u64)>,
}

/// Borrowed setup for generating rows without retaining per-cycle state.
pub struct BitsBuilder<'a> {
    layout: &'a Layout,
    bytecode: &'a Bytecode,
    bytecode_writers: [AddressIndexWriter<'a>; 1 << MAX_LOG_SHEETS],
    ram_writers: [AddressIndexWriter<'a>; 1 << MAX_LOG_SHEETS],
}

impl<'a> BitsBuilder<'a> {
    /// Requires the bytecode and layout to agree on `log_K_bytecode` and
    /// `LowestAddress`.
    pub fn new(layout: &'a Layout, bytecode: &'a Bytecode) -> Result<Self, WitnessError> {
        if layout.log_K_bytecode() != bytecode.log_K()
            || layout.lowest_address() != bytecode.lowest_address()
        {
            return Err(WitnessError::LayoutMismatch);
        }
        Ok(Self {
            layout,
            bytecode,
            bytecode_writers: std::array::from_fn(|sheet| layout.bytecode_index_writer(sheet)),
            ram_writers: std::array::from_fn(|sheet| layout.ram_index_writer(sheet)),
        })
    }

    /// Computes `Inc`, chunk indicators, `KeysDiffer`, `ShouldBranch` and
    /// `JalrLowBit`; all other fields start at zero. The scalar call on a stack
    /// `CycleFacts` is the path a trace adapter fuses with its existing pass.
    ///
    /// Every cycle reads `bytecode_index`. Non-stores read `rd_pre_value` and
    /// `rd_post_value` for `Inc`. Ordinary accesses read `rs2_value` and `ram_word_index`
    /// for the address; stores additionally read `ram_pre_value` and
    /// `ram_post_value` for `Inc`. RAM fields are ignored without an access,
    /// and a load ignores `ram_post_value`. Lane accesses read `rs1_value`.
    /// Register shifts read `rs1_value`;
    /// comparisons read `rs1_value` and `rs2_value` together with the immediate.
    /// JALR reads `rs2_value`. `next_pc` is not read here.
    ///
    /// An RV64M `ADVICE` cycle reads `rs1_value` and
    /// `rs2_value` and stores the catalog record's trace fields
    /// ([`crate::integer::Record::write_trace_fields`]).
    ///
    /// This does not execute the instruction or validate destination and RAM
    /// post-values. Those values feed the local rows through `BaseWords`,
    /// subject to its surrounding-protocol obligations.
    #[inline]
    pub fn bits_row(&self, facts: &CycleFacts) -> Result<BitsRow, WitnessError> {
        self.bits_row_with_parts(facts, 0).map(|(bits, _)| bits)
    }

    /// Returns one sheet's committed row and the cycle's source parts from the
    /// same evaluation, without decoding the completed row. Rejects a sheet
    /// outside the layout.
    #[inline]
    pub fn bits_row_with_parts(
        &self,
        facts: &CycleFacts,
        sheet: usize,
    ) -> Result<(BitsRow, SourceParts), WitnessError> {
        self.bits_row_with_advice(facts, sheet)
            .map(|produced| (produced.bits, produced.parts))
    }

    /// Returns the RV64M advice word from the same encoding that writes its position
    /// and flags on sheet zero.
    #[inline]
    pub fn bits_row_with_advice(
        &self,
        facts: &CycleFacts,
        sheet: usize,
    ) -> Result<ProducedCycle, WitnessError> {
        const { assert!(MAX_LOG_SHEETS == 1) };
        if sheet >= 1 << self.layout.log_sheets() {
            return Err(WitnessError::Layout {
                source: LayoutError::IndexOutOfRange {
                    name: "sheet",
                    index: sheet as u64,
                    log_size: self.layout.log_sheets(),
                },
            });
        }
        if sheet == 0 {
            self.sheet_row_with_parts::<0>(facts)
        } else {
            self.sheet_row_with_parts::<1>(facts)
        }
    }

    // Specialize sheet branches without expanding the replay loop.
    #[inline(never)]
    fn sheet_row_with_parts<const SHEET: usize>(
        &self,
        facts: &CycleFacts,
    ) -> Result<ProducedCycle, WitnessError> {
        let row = self
            .bytecode
            .rows()
            .get(facts.bytecode_index as usize)
            .ok_or(WitnessError::BytecodeIndexOutOfRange {
                bytecode_index: facts.bytecode_index,
            })?;
        let variant = row.variant.ok_or(WitnessError::InvalidRow {
            bytecode_index: facts.bytecode_index,
        })?;
        // Conditional writes below require this fresh, zeroed row.
        let mut bits = BitsRow::default();
        let mut parts = SourceParts {
            inc: facts.increment(variant),
            ram_index: 0,
            pos: 0,
            keys_differ: false,
            should_branch: false,
            jalr_low_bit: false,
        };
        if let Some(access) = variant.line_for(self.layout.configuration()).access {
            let relative_address = facts.rs2_value.wrapping_add(row.imm);
            if u128::from(relative_address) >= (u128::from(WORD_BYTES) << self.layout.log_K_ram()) {
                return Err(WitnessError::AddressOutsideRam { relative_address });
            }
            if !self.layout.configuration().zicclsm()
                && !relative_address.is_multiple_of(u64::from(access.width))
            {
                return Err(WitnessError::UnalignedAccess {
                    relative_address,
                    width: access.width,
                });
            }
            let expected = relative_address / WORD_BYTES;
            if expected != facts.ram_word_index {
                return Err(WitnessError::RamWordIndexMismatch {
                    expected,
                    found: facts.ram_word_index,
                });
            }
            parts.ram_index = expected;
            if let Some(writer) = self.ram_writers.get(SHEET) {
                writer
                    .write(&mut bits, parts.ram_index)
                    .map_err(|source| WitnessError::Layout { source })?;
            }
            parts.pos = (relative_address % WORD_BYTES) as u8;
        }
        let shift = variant.shift();
        let keys = variant.key_kind();
        if shift.is_some() || keys.is_some() {
            let base = BaseWords {
                rs1_value: facts.rs1_value,
                rs2_value: facts.rs2_value,
                ..BaseWords::default()
            };
            let src = Sources::from_parts(row, &base, parts, self.layout.lowest_address());
            if let Some(shift) = shift {
                let mask = if shift.kind.is_word() { 31 } else { 63 };
                parts.pos = (eval(shift.amount, &src) & mask) as u8;
            }
            if let Some(keys) = keys {
                let (left_form, right_form) = keys.keys();
                let left = eval(left_form, &src);
                let right = eval(right_form, &src);
                let diff = left ^ right;
                parts.keys_differ = diff != 0;
                if parts.keys_differ {
                    parts.pos = diff.ilog2() as u8;
                }
                let less = parts.keys_differ && (right >> parts.pos) & 1 != 0;
                if let Some(branch) = variant.branch() {
                    parts.should_branch = match branch {
                        BranchCondition::Equal => !parts.keys_differ,
                        BranchCondition::NotEqual => parts.keys_differ,
                        BranchCondition::Less => less,
                        BranchCondition::NotLess => !less,
                    };
                }
            }
        }
        if matches!(variant, Variant::JALR | Variant::JALR_X0) {
            parts.jalr_low_bit = facts.rs2_value.wrapping_add(row.imm) & 1 != 0;
        }
        let integer_advice = if SHEET == 0 {
            row.mode.and_then(MOpcode::from_mode).map(|op| {
                // M ADVICE rows have no native shift, comparison, branch or JALR fields.
                let record = op.encode(facts.rs1_value, facts.rs2_value);
                record.write_trace_fields(&mut parts);
                (op, record.advice)
            })
        } else {
            None
        };
        #[expect(
            clippy::indexing_slicing,
            reason = "private helper is instantiated only with 0 and 1; the asserted sheet cap sizes the array to two"
        )]
        let bytecode_writer = &self.bytecode_writers[SHEET];
        bytecode_writer
            .write(&mut bits, u64::from(facts.bytecode_index))
            .map_err(|source| WitnessError::Layout { source })?;
        if SHEET == 0 {
            if let Some(inc) = bits.first_mut() {
                *inc = parts.inc;
            }
            for (column, value) in [
                (self.layout.keys_differ(), parts.keys_differ),
                (self.layout.should_branch(), parts.should_branch),
                (self.layout.jalr_low_bit(), parts.jalr_low_bit),
            ] {
                set_bit(&mut bits, column, value);
            }
            self.layout
                .write_pos(&mut bits, parts.pos)
                .map_err(|source| WitnessError::Layout { source })?;
        }
        Ok(ProducedCycle {
            bits,
            parts,
            integer_advice,
        })
    }

    /// Applies the scalar generator in order with no state between cycles.
    /// A length mismatch fails at the shorter length before writing anything;
    /// otherwise rows before the first error are written. Independently split
    /// slices produce the same rows as a single call.
    #[inline]
    pub fn fill(&self, facts: &[CycleFacts], out: &mut [BitsRow]) -> Result<(), CycleError> {
        if facts.len() != out.len() {
            return Err(CycleError {
                cycle: facts.len().min(out.len()),
                error: WitnessError::LengthMismatch {
                    facts: facts.len(),
                    rows: out.len(),
                },
            });
        }
        for (cycle, (fact, target)) in facts.iter().zip(out).enumerate() {
            *target = self
                .bits_row(fact)
                .map_err(|error| CycleError { cycle, error })?;
        }
        Ok(())
    }
}
