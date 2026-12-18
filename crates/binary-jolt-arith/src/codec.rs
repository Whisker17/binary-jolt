//! Checked linear static-bytecode encoding for the configuration's lane table.

use std::ops::Range;

use thiserror::Error;

use crate::bytecode::Mode;
use crate::lanes::LaneLayout;
use crate::{
    straddle_form, BitsRow, BytecodeRow, Configuration, Line, Rails, Source, Stride, Variant,
};

/// Number of live lanes in the default ISA's static row.
pub const STATIC_LANES: usize = Configuration::RV64I.live_lanes();

/// A public row that cannot be encoded by the configuration's static lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CodecError {
    #[error("nonaccess immediate is not a sign extension of its low word")]
    NonSignExtended,
    #[error("access immediate is outside its configured interval or upper-word pair")]
    AccessUpperWord,
    #[error("Exit is not allowed on this line")]
    ExitLine,
    #[error("this line is not allowed in the aperture")]
    ExpansionLine,
    #[error("advice mode or immediate code does not match this line and configuration")]
    AdviceCode,
    #[error("invalid register pair or pair lane")]
    RegisterPair,
    #[error("lane tag is retired")]
    LaneTag,
    #[error("variant is absent from this configuration")]
    Variant,
    #[error("register {register} is absent from this configuration or source port")]
    RegisterOutOfRange { register: u8 },
    #[error("PCPlusImm high word is outside the table's four-word window")]
    PcPlusImmWindow,
    #[error("PCPlusImm that no relation reads differs from PC")]
    PcPlusImmUnread,
    #[error("a value load writing x0 must use its LOAD*_X0 variant")]
    LoadX0Variant,
}

/// Encoder for one ISA, RAM base and table base. Access immediates use two
/// upper words, and `PCPlusImm` one of four high words around the table's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codec {
    configuration: Configuration,
    lowest_address: u64,
    pc_base: u64,
    upper_words: (u32, u32),
}

impl Codec {
    /// Uses the default `rv64i` lane table.
    pub fn new(lowest_address: u64, pc_base: u64) -> Self {
        Self::for_configuration(Configuration::RV64I, lowest_address, pc_base)
    }

    /// Fixes U0 at the lower endpoint of the configuration's access interval.
    /// `pc_base` is the table's first PC, [`crate::Bytecode::pc_base`].
    pub fn for_configuration(
        configuration: Configuration,
        lowest_address: u64,
        pc_base: u64,
    ) -> Self {
        let lower = -2048_i64;
        let upper = ((lower as u64).wrapping_sub(lowest_address) >> 32) as u32;
        Self {
            configuration,
            lowest_address,
            pc_base,
            upper_words: (upper, upper.wrapping_add(1)),
        }
    }

    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    pub fn pc_base(&self) -> u64 {
        self.pc_base
    }

    /// Public coefficients of the high-immediate reconstruction.
    pub fn upper_words(&self) -> (u32, u32) {
        self.upper_words
    }

    /// The high words `H - 1 + d` of `PCPlusImm` for `d = 0..4`, with
    /// `H = pc_base >> 32`. A table spans at most 2^32 bytes (the
    /// `max_log_bytecode` assertion in `configuration.rs`), so each PC has high
    /// word `H` or `H + 1`, and a PC plus an offset in `[-2^31, 2^31)` has one
    /// of these four. Word 0 has no flag lane; word `d` sets flag `d`. A read
    /// value outside the window fails [`Self::encode`].
    pub fn pc_plus_imm_high_words(&self) -> [u32; 4] {
        let below = ((self.pc_base >> 32) as u32).wrapping_sub(1);
        [0, 1, 2, 3].map(|d| below.wrapping_add(d))
    }

    /// Whether a relation reads the row's `PCPlusImm`: a rail,
    /// `rd_expected`, `next_pc_expected` or control term of its decode line,
    /// its branch form, or `Exit·PCPlusImm` on an exit row. Every
    /// other valid row stores `PCPlusImm = PC`, which [`Self::encode`] requires.
    pub fn reads_pc_plus_imm(configuration: Configuration, row: &BytecodeRow) -> bool {
        let Some(variant) = row.variant else {
            return false;
        };
        let line = variant.line_for(configuration);
        row.exit || line.branch.is_some() || Self::line_reads_pc_plus_imm(&line)
    }

    fn line_reads_pc_plus_imm(line: &Line) -> bool {
        let forms = match line.rails {
            Rails::None => [&[][..], &[][..], &[][..]],
            Rails::Adder { left, right, sum } => [left, right, sum],
            Rails::And { left, right, out } => [left, right, out],
            Rails::Compare { keys, less_than } => {
                let (left, right) = keys.keys();
                [left, right, less_than]
            }
        };
        forms
            .into_iter()
            .chain([line.rd_expected, line.next_pc_expected, line.control])
            .flatten()
            .any(|term| term.source() == Source::PCPlusImm)
    }

    /// Encodes a row into one 256-lane sheet, leaving every lane above the
    /// configuration's live count zero. Invalid rows are zero regardless of
    /// every other field.
    pub fn encode(&self, row: &BytecodeRow) -> Result<BitsRow, CodecError> {
        let mut bits = BitsRow::default();
        let Some(variant) = row.variant else {
            if row.pair {
                return Err(CodecError::RegisterPair);
            }
            return Ok(bits);
        };
        let selector = self
            .configuration
            .selector(variant)
            .ok_or(CodecError::Variant)?;
        let pair = variant == Variant::ADVICE
            && matches!(
                row.mode,
                Some(mode @ Mode::Gf(_)) if mode.admitted(self.configuration) && row.imm == u64::from(mode.code())
            );
        if row.pair != pair
            || (pair
                && [row.rs1, row.rs2, row.rd]
                    .into_iter()
                    .any(|r| !(2..=30).contains(&r) || r % 2 != 0))
        {
            return Err(CodecError::RegisterPair);
        }
        for (register, hidden) in [(row.rs1, false), (row.rs2, true), (row.rd, true)] {
            if !(hidden || register < 32)
                || !self
                    .configuration
                    .register_names()
                    .any(|name| name == register)
            {
                return Err(CodecError::RegisterOutOfRange { register });
            }
        }
        self.check_line(row, variant)?;
        let access = variant.line_for(self.configuration).access.is_some();
        let upper = (row.imm >> 32) as u32;
        if access {
            let raw = row.imm.wrapping_add(self.lowest_address) as i64;
            if !(-2048..2048).contains(&raw) {
                return Err(CodecError::AccessUpperWord);
            }
            if upper != self.upper_words.0 && upper != self.upper_words.1 {
                return Err(CodecError::AccessUpperWord);
            }
        } else if row.imm != (row.imm as i32 as i64 as u64) {
            return Err(CodecError::NonSignExtended);
        }
        let lanes = LaneLayout::new(self.configuration);
        Self::write(&mut bits, lanes.variant.start + selector, true);
        for (range, register) in [(lanes.rs1.clone(), row.rs1), (lanes.rs2.clone(), row.rs2)] {
            for (lane, name) in range.zip(self.configuration.register_names().skip(1)) {
                Self::write(&mut bits, lane, register == name);
            }
        }
        for (lane, name) in lanes
            .rd
            .clone()
            .zip(self.configuration.register_names().skip(1))
        {
            Self::write(&mut bits, lane, row.rd == name);
        }
        Self::write_word(&mut bits, lanes.imm_low, row.imm);
        Self::write(
            &mut bits,
            lanes.sign_nonmem,
            !access && row.imm >> 31 & 1 != 0,
        );
        Self::write(
            &mut bits,
            lanes.mem_upper_wrap,
            access && upper == self.upper_words.1,
        );
        let high = (row.pc_plus_imm >> 32) as u32;
        let window = self
            .pc_plus_imm_high_words()
            .iter()
            .position(|&word| word == high)
            .ok_or(CodecError::PcPlusImmWindow)?;
        if row.pc_plus_imm != row.pc && !Self::reads_pc_plus_imm(self.configuration, row) {
            return Err(CodecError::PcPlusImmUnread);
        }
        Self::write_word(&mut bits, lanes.pc_plus_imm_low, row.pc_plus_imm);
        if let Some(flag) = window.checked_sub(1) {
            Self::write(&mut bits, lanes.pc_plus_imm_high.start + flag, true);
        }
        if self.configuration.ap() {
            Self::write(&mut bits, lanes.exit.start, row.exit);
        }
        if self.configuration.xgf128() {
            Self::write(&mut bits, lanes.pair.start, row.pair);
        }
        Ok(bits)
    }

    fn check_line(&self, row: &BytecodeRow, variant: Variant) -> Result<(), CodecError> {
        let line = variant.line_for(self.configuration);
        let expansion_row = Stride::FULL.is_odd_pc(row.pc);
        // Row 74 replaces this scan with `straddle::can_straddle` when it rebuilds the guest ELFs.
        let no_straddle = line.access.is_none_or(|access| {
            access.kind.map_or(access.width == 1, |kind| {
                (0..8).all(|offset| {
                    straddle_form(kind, offset).is_ok_and(|form| form.terms().is_empty())
                })
            })
        });
        let reads_pc_imm = Self::line_reads_pc_plus_imm(&line);
        let fall_through = line.next_pc_expected.len() == 1
            && line.next_pc_expected.first().is_some_and(|term| {
                term.source() == Source::FallThroughPC
                    && term.from() == 0
                    && term.to() == 0
                    && term.length() == 64
                    && !term.fill()
            });
        let straight = fall_through && line.branch.is_none() && !reads_pc_imm && no_straddle;
        if row.exit && (!self.configuration.ap() || !straight) {
            return Err(CodecError::ExitLine);
        }
        if expansion_row && (!self.configuration.ap() || !straight) {
            return Err(CodecError::ExpansionLine);
        }
        let advice_valid = match (variant, row.mode, row.call) {
            (Variant::ADVICE, Some(mode), None) => {
                mode.admitted(self.configuration) && row.imm == u64::from(mode.code())
            }
            (Variant::ADVICE, None, Some(call)) => {
                call.kind().enabled(self.configuration)
                    && row.imm == u64::from(call.port_call().advice_code())
            }
            (variant, None, None) => variant != Variant::ADVICE,
            _ => false,
        };
        if !advice_valid {
            return Err(CodecError::AdviceCode);
        }
        if row.tag.is_some() {
            return Err(CodecError::LaneTag);
        }
        Ok(())
    }

    fn write_word(bits: &mut BitsRow, lanes: Range<usize>, value: u64) {
        for (bit, lane) in lanes.enumerate() {
            Self::write(bits, lane, value >> bit & 1 != 0);
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "a compile-time assertion in configuration.rs keeps every live lane below 256"
    )]
    fn write(bits: &mut BitsRow, lane: usize, value: bool) {
        bits[lane / 64] |= u64::from(value) << (lane % 64);
    }
}
mod port;
pub use port::PortCodec;
