//! Numeric metadata for the independently implemented raw-word device trace decoder.
//! Canonicalization stays in `BytecodeRow`, `Variant`, and `Codec`.

use jolt_riscv::{SourceInstruction, SourceInstructionKind};

use crate::lanes::LaneLayout;
use crate::{BytecodeRow, BytecodeRowError, Codec, CodecError, Configuration, KeyKind, Variant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DecodeMetadataError {
    #[error(transparent)]
    Row(#[from] BytecodeRowError),
    #[error(transparent)]
    Codec(#[from] CodecError),
}

/// One canonical destination case. Register labels are 0, source rs1, source rs2,
/// and source rd; callers generate these with distinct source register labels.
/// ROM cases from [`DecodeCase::from_row`] carry register names instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeCase {
    /// The configuration's dense selector position.
    pub variant: u32,
    pub registers: [u32; 3],
    /// Bits 0..4: shift, comparison, signed key, equality key, normalized access.
    /// Bit 5: a relation reads the row's `PCPlusImm` ([`Codec::reads_pc_plus_imm`]),
    /// so the device stores `PC + imm` there instead of `PC`.
    pub flags: u32,
    pub face: [u64; 4],
}

impl DecodeCase {
    /// The source must use distinct labels rs1=1, rs2=2, rd=3 (or rd=0).
    /// This runs the canonical owners, rather than recreating their remappings.
    pub fn from_source(source: &SourceInstruction) -> Result<Option<Self>, DecodeMetadataError> {
        Self::from_source_in(source, Configuration::RV64I)
    }

    /// [`DecodeCase::from_source`] with the selector and face lanes of `configuration`.
    /// Faces are the first sheet of [`Codec::encode`]. The device trace refuses a
    /// two-sheet layout outside its event path (`GeometryRefusal::check_exponents`
    /// in binary-jolt-cuda), and the event path discards the decoded face.
    pub fn from_source_in(
        source: &SourceInstruction,
        configuration: Configuration,
    ) -> Result<Option<Self>, DecodeMetadataError> {
        let row = BytecodeRow::from_source(source, 0)?;
        let Some(variant) = row.variant else {
            return Ok(None);
        };
        let face_row = BytecodeRow {
            imm: 0,
            pc: 0,
            pc_plus_imm: 0,
            fall_through_pc: 4,
            rs1: 0,
            rs2: 0,
            rd: 0,
            ..row
        };
        let codec = Codec::for_configuration(configuration, 0, 0);
        let face = codec.encode(&face_row)?;
        Self::new(variant, &row, configuration, face).map(Some)
    }

    /// Decodes a concrete static row, including its register names and Exit lane.
    pub fn from_row(
        row: &BytecodeRow,
        configuration: Configuration,
        lowest_address: u64,
        pc_base: u64,
    ) -> Result<Option<Self>, DecodeMetadataError> {
        let Some(variant) = row.variant else {
            return Ok(None);
        };
        let codec = Codec::for_configuration(configuration, lowest_address, pc_base);
        let face = codec.encode(row)?;
        Self::new(variant, row, configuration, face).map(Some)
    }

    /// Clears the face lanes that depend on where the row is placed and on
    /// `lowest_address`: the low immediate word, its sign, the access upper-word
    /// wrap and both `PCPlusImm` ranges. Setup fills these per row.
    fn new(
        variant: Variant,
        row: &BytecodeRow,
        configuration: Configuration,
        mut face: [u64; 4],
    ) -> Result<Self, DecodeMetadataError> {
        let lanes = LaneLayout::new(configuration);
        for lane in lanes
            .imm_low
            .chain([lanes.sign_nonmem, lanes.mem_upper_wrap])
            .chain(lanes.pc_plus_imm_low)
            .chain(lanes.pc_plus_imm_high)
        {
            if let Some(word) = face.get_mut(lane / 64) {
                *word &= !(1 << (lane % 64));
            }
        }
        let selector = configuration.selector(variant).ok_or(CodecError::Variant)?;
        let keys = variant.key_kind();
        Ok(Self {
            variant: selector as u32,
            registers: [u32::from(row.rs1), u32::from(row.rs2), u32::from(row.rd)],
            flags: u32::from(variant.shift().is_some())
                | (u32::from(keys.is_some()) << 1)
                | (u32::from(matches!(
                    keys,
                    Some(KeyKind::SignedRs2 | KeyKind::SignedCombined)
                )) << 2)
                | (u32::from(keys == Some(KeyKind::Equality)) << 3)
                | (u32::from(variant.access().is_some()) << 4)
                | (u32::from(Codec::reads_pc_plus_imm(configuration, row)) << 5),
            face,
        })
    }
}

/// RV64I source-kind inventory owned by the variant catalogue, including reached traps and the
/// `jolt.success` halt whose stall rows pad a run.
pub fn source_kinds() -> impl Iterator<Item = SourceInstructionKind> {
    crate::variant::source_kinds()
}

/// Version of the private decode/cache contract for `configuration`. The low
/// word is the generation, bumped when generated semantics change; the high word
/// is the add-on mask, so a program object never matches another configuration's
/// version. A cache compares it before reusing an immutable program object.
pub const fn decoder_version(configuration: Configuration) -> u64 {
    (if configuration.m() && configuration.zicclsm() {
        9
    } else if configuration.m() {
        8
    } else {
        3
    }) | (configuration.mask() as u64) << 32
}

/// [`decoder_version`] of RV64I.
pub const DECODER_VERSION: u64 = decoder_version(Configuration::RV64I);

/// Maximum bytes per fixed20 program row of `configuration`, including
/// expansion and static views: the 64-byte record, nine columns, four faces,
/// and the bytecode view's four words, packed registers and variant byte. Under
/// RV64I the packed registers `rs1|rs2<<5|rd<<10` take a u16. Every other
/// configuration packs `rs1|rs2<<w|rd<<2w|exit<<3w`, with `w` the register
/// address width, into a u32 and keeps a separate Exit byte, as its bytecode
/// view does.
pub const fn static_bytes_per_row(configuration: Configuration) -> usize {
    let view = if configuration.mask() == Configuration::RV64I.mask() {
        2 + 1
    } else {
        4 + 1 + 1
    };
    64 + 9 * 8 + 4 * 8 + 4 * 8 + view
}

/// [`static_bytes_per_row`] of RV64I. CUDA checks its record size against this
/// contract at compilation.
pub const STATIC_BYTES_PER_ROW: usize = static_bytes_per_row(Configuration::RV64I);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Addon;

    // keep: (b) zicclsm accounting includes the Exit byte
    #[test]
    fn per_configuration_decoder_identity_and_static_bytes() {
        let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
        assert_eq!(DECODER_VERSION, 3);
        assert_eq!(STATIC_BYTES_PER_ROW, 203);
        assert_eq!(static_bytes_per_row(zicclsm), 206);
        for configuration in Configuration::ALL
            .into_iter()
            .filter(|&configuration| configuration != Configuration::RV64I)
        {
            assert_eq!(static_bytes_per_row(configuration), 206, "{configuration}");
        }
        let mut versions: Vec<_> = Configuration::ALL.map(decoder_version).to_vec();
        versions.sort_unstable();
        versions.dedup();
        assert_eq!(versions.len(), Configuration::ALL.len());
    }
}
