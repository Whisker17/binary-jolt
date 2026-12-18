//! Static-bytecode lane positions, packed in rule 5 order for each configuration.

use std::ops::Range;

use crate::Configuration;

/// The configuration's stored lane table. Empty ranges denote absent fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneLayout {
    pub variant: Range<usize>,
    pub rs1: Range<usize>,
    pub rs2: Range<usize>,
    pub rd: Range<usize>,
    pub imm_low: Range<usize>,
    pub sign_nonmem: usize,
    pub mem_upper_wrap: usize,
    /// Low word of `PCPlusImm`.
    pub pc_plus_imm_low: Range<usize>,
    /// Flag `d` (lane `start + d - 1`) means `PCPlusImm`'s high word is
    /// `H - 1 + d` for the codec's `H = pc_base >> 32`; no flag means `H - 1`.
    pub pc_plus_imm_high: Range<usize>,
    pub exit: Range<usize>,
    pub pair: Range<usize>,
}

impl LaneLayout {
    /// Packs only enabled fields.
    pub const fn new(configuration: Configuration) -> Self {
        let variant = 0..configuration.variant_count();
        let rs1 = variant.end..variant.end + 31;
        let rs2 = rs1.end..rs1.end + 31;
        let rd = rs2.end..rs2.end + 31;
        let imm_low = rd.end..rd.end + 32;
        let sign_nonmem = imm_low.end;
        let mem_upper_wrap = sign_nonmem + 1;
        let pc_plus_imm_low = mem_upper_wrap + 1..mem_upper_wrap + 33;
        let pc_plus_imm_high = pc_plus_imm_low.end..pc_plus_imm_low.end + 3;
        let exit = pc_plus_imm_high.end..pc_plus_imm_high.end + configuration.ap() as usize;
        let pair = exit.end..exit.end + configuration.xgf128() as usize;
        Self {
            variant,
            rs1,
            rs2,
            rd,
            imm_low,
            sign_nonmem,
            mem_upper_wrap,
            pc_plus_imm_low,
            pc_plus_imm_high,
            exit,
            pair,
        }
    }

    /// Last used lane plus one: the configuration's live lane count.
    pub const fn used(&self) -> usize {
        self.pair.end
    }
}

const RV64I: LaneLayout = LaneLayout::new(Configuration::RV64I);
/// Occupied variant selectors; their sum reconstructs validity.
pub const VARIANT: Range<usize> = RV64I.variant;
/// First nonzero-register lane of Rs1Ra.
pub const RS1: usize = RV64I.rs1.start;
/// First nonzero-register lane of Rs2Ra.
pub const RS2: usize = RV64I.rs2.start;
/// First nonzero-register lane of RdWa.
pub const RD: usize = RV64I.rd.start;
/// Low immediate word, least significant bit first.
pub const IMM_LOW: Range<usize> = RV64I.imm_low;
/// Immediate sign bit on valid rows without a data access.
pub const SIGN_NONMEM: usize = RV64I.sign_nonmem;
/// Access immediate upper word equals the codec's second upper word.
pub const MEM_UPPER_WRAP: usize = RV64I.mem_upper_wrap;
/// PCPlusImm low word, least significant bit first.
pub const PC_PLUS_IMM_LOW: Range<usize> = RV64I.pc_plus_imm_low;
/// PCPlusImm high-word flags.
pub const PC_PLUS_IMM_HIGH: Range<usize> = RV64I.pc_plus_imm_high;
