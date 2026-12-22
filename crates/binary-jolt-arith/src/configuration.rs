//! ISA add-on set and the row dimensions it determines.

use crate::family::catalogue::FAMILIES;
use crate::straddle::WORDS as STRADDLE_WORDS;
use crate::variant::{AccessKind, KeyKind, KindSelector, Variant};
use crate::{FamilyKind, MAX_LOG_K_BYTECODE, SHEET_COLUMNS};
use binary_jolt_isa::{BinaryJoltExtension, Profile};
use std::fmt::{Display, Formatter, Result as FmtResult};

/// The canonical add-on order is also the profile bit order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Addon {
    M,
    Zicclsm,
    Zbc,
    Xgf128,
    Xkeccak,
    Xbigint,
}

/// RV64I plus a set of the specified add-ons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Configuration(u16);

impl Configuration {
    /// The default ISA.
    pub const RV64I: Self = Self(0);
    /// M, Zicclsm, Zbc, Xgf128 and Xkeccak: every add-on except Xbigint.
    pub const ALL_ON: Self = Self(31);
    /// All configurations admitted to proving, in canonical profile order.
    #[expect(
        clippy::indexing_slicing,
        reason = "constant evaluation checks the complete mask table bounds"
    )]
    pub const ALL: [Self; 32] = {
        let mut result = [Self::RV64I; 32];
        let mut i = 0;
        while i < 32 {
            result[i] = Self(i as u16);
            i += 1;
        }
        result
    };

    /// Constructs an add-on set, rejecting bits outside the specified catalogue.
    pub const fn from_mask(mask: u16) -> Option<Self> {
        if mask < 64 {
            Some(Self(mask))
        } else {
            None
        }
    }
    /// Adds one extension to this ISA.
    pub const fn with(self, addon: Addon) -> Self {
        Self(self.0 | (1 << addon as u8))
    }
    /// Canonical add-on mask.
    pub const fn mask(self) -> u16 {
        self.0
    }
    /// Profile encoding used only at serialization boundaries.
    pub const fn profile_word(self) -> u64 {
        1 + self.0 as u64
    }
    pub const fn contains(self, addon: Addon) -> bool {
        self.0 & (1 << addon as u8) != 0
    }
    pub const fn m(self) -> bool {
        self.contains(Addon::M)
    }
    pub const fn zicclsm(self) -> bool {
        self.contains(Addon::Zicclsm)
    }
    pub const fn zbc(self) -> bool {
        self.contains(Addon::Zbc)
    }
    pub const fn xgf128(self) -> bool {
        self.contains(Addon::Xgf128)
    }
    pub const fn xkeccak(self) -> bool {
        self.contains(Addon::Xkeccak)
    }
    pub const fn xbigint(self) -> bool {
        self.contains(Addon::Xbigint)
    }
    /// The exact source profile selected by the instruction add-ons.
    pub const fn source_profile(self) -> Profile {
        let mut profile = Profile::RV64I;
        if self.m() {
            profile = profile.with(BinaryJoltExtension::M);
        }
        if self.zbc() {
            profile = profile.with(BinaryJoltExtension::Zbc);
        }
        if self.xgf128() {
            profile = profile.with(BinaryJoltExtension::Xgf128);
        }
        if self.xkeccak() {
            profile = profile.with(BinaryJoltExtension::Xkeccak);
        }
        if self.xbigint() {
            profile = profile.with(BinaryJoltExtension::Xbigint);
        }
        profile
    }

    /// The configuration's variants in dense selector order: the selected variants in catalogue
    /// order, which puts `SUCCESS`, the last discriminant, after every other variant.
    pub fn variants(self) -> impl Iterator<Item = Variant> + Clone {
        Variant::ALL
            .into_iter()
            .filter(move |&variant| self.selector(variant).is_some())
    }

    /// Dense selector position, distinct from the catalogue discriminant.
    #[inline]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "the base selector range is defined by catalogue indices"
    )]
    pub fn selector(self, variant: Variant) -> Option<usize> {
        let base_count = Variant::CAPADDR.index();
        match variant {
            Variant::ADVICE => self.adv().then_some(base_count),
            Variant::SUCCESS => Some(base_count + usize::from(self.adv())),
            _ => (variant.index() < base_count).then_some(variant.index()),
        }
    }
    pub fn access_kinds(self) -> impl Iterator<Item = AccessKind> + Clone {
        AccessKind::ALL.into_iter().filter(move |kind| {
            kind.index() < 11
                || (matches!(
                    kind,
                    AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0
                ) && self.zicclsm())
        })
    }

    pub fn access_selector(self, kind: AccessKind) -> Option<usize> {
        self.access_kinds().position(|candidate| candidate == kind)
    }
    /// Selector digit read by the configuration's router.
    pub fn kind_digit(self, variant: Variant, selector: KindSelector) -> Option<usize> {
        let line = variant.line_for(self);
        match selector {
            KindSelector::Shift => line.shift.map(|shift| shift.kind.index()),
            KindSelector::Access => line
                .access
                .and_then(|access| access.kind)
                .and_then(|kind| self.access_selector(kind)),
            KindSelector::Key => variant.key_kind().map(KeyKind::index),
            KindSelector::Branch => line.branch.map(|_| 0),
            KindSelector::Store => variant.is_store().then_some(0),
        }
    }
    pub const fn variant_count(self) -> usize {
        45 + self.adv() as usize
    }
    pub const fn selector_bits(self) -> usize {
        6
    }
    pub const fn access_count(self) -> usize {
        11 + 3 * self.zicclsm() as usize
    }
    pub const fn register_count(self) -> usize {
        32
    }
    /// The register address rounds of batch `memory.read`.
    pub const fn log_register_count(self) -> usize {
        5
    }
    pub const fn live_lanes(self) -> usize {
        self.variant_count() + 3 * 31 + 69 + self.ap() as usize + self.xgf128() as usize
    }
    pub const fn bytecode_row_bits(self) -> usize {
        1 + 64 + 256 + 32 + 2 * 32 + self.ap() as usize + self.xgf128() as usize
    }
    pub const fn max_log_bytecode(self) -> usize {
        MAX_LOG_K_BYTECODE
    }
    pub const fn min_log_ram(self) -> usize {
        let registers = self.log_register_count();
        let straddle = STRADDLE_WORDS.next_power_of_two().ilog2() as usize;
        if self.zicclsm() && straddle > registers {
            straddle
        } else {
            registers
        }
    }
    pub const fn consumer_tags(self) -> usize {
        self.ap() as usize + self.adv() as usize
    }
    pub const fn bytecode_coefficients(self) -> usize {
        17 + self.consumer_tags()
    }
    /// The configured kinds in proof exponent order, including both Keccak slots.
    pub fn family_slots(self) -> impl Iterator<Item = u16> + Clone {
        self.families()
            .flat_map(|kind| std::iter::repeat_n(kind, FamilyKind::exponent_slots(kind)))
    }

    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "Configuration only holds a valid add-on mask"
    )]
    pub fn families(self) -> impl Iterator<Item = u16> + Clone {
        const SELECTED: [([u16; FAMILIES.len()], usize); 64] = {
            let mut selected = [([0; FAMILIES.len()], 0); 64];
            let mut mask = 0;
            while mask < selected.len() {
                let configuration = Configuration(mask as u16);
                let (codes, len) = &mut selected[mask];
                let mut rows = FAMILIES;
                while let [family, rest @ ..] = rows {
                    let admitted = match family.addon {
                        Some(addon) => configuration.contains(addon),
                        None => false,
                    };
                    if admitted {
                        codes[*len] = family.kind.code();
                        *len += 1;
                    }
                    rows = rest;
                }
                mask += 1;
            }
            selected
        };
        const FAMILIES_BY_MASK: [&[u16]; SELECTED.len()] = {
            let mut families = [&[] as &[u16]; SELECTED.len()];
            let mut mask = 0;
            while mask < SELECTED.len() {
                let (codes, len) = &SELECTED[mask];
                families[mask] = codes.split_at(*len).0;
                mask += 1;
            }
            families
        };
        FAMILIES_BY_MASK[self.0 as usize].iter().copied()
    }
    /// Architectural register names in selector order.
    pub fn register_names(self) -> impl Iterator<Item = u8> {
        0..32
    }
}

// Every static row fits one sheet, Xbigint included. `PCPlusImm`'s high-word
// window (`LaneLayout::pc_plus_imm_high`) covers every value read only while a
// table spans at most 2^32 bytes.
const _: () = {
    let mut mask = 0;
    while let Some(configuration) = Configuration::from_mask(mask) {
        assert!(configuration.live_lanes() <= SHEET_COLUMNS);
        assert!(configuration.max_log_bytecode() <= 30);
        mask += 1;
    }
};

impl Display for Configuration {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("rv64i")?;
        if self.m() {
            f.write_str("m")?;
        }
        for (enabled, name) in [
            (self.zicclsm(), "_zicclsm"),
            (self.zbc(), "_zbc"),
            (self.xgf128(), "_xgf128"),
            (self.xkeccak(), "_xkeccak"),
            (self.xbigint(), "_xbigint"),
        ] {
            if enabled {
                f.write_str(name)?;
            }
        }
        Ok(())
    }
}

mod port;
pub use port::PortFixture;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "independent sizing oracle must execute and return integers"
)]
mod tests {
    use super::{Addon, Configuration};
    use crate::Variant;
    use std::path::Path;

    // keep: (d) dense selector encoding, the specified ADVICE and SUCCESS slots,
    // the register names against the allocated lanes, and the specified ISA name
    #[test]
    fn configurations_pin_dense_selector_positions() {
        let base = Configuration::RV64I;
        let all = Configuration::ALL_ON;
        assert_eq!(base.with(Addon::M).selector(Variant::ADVICE), Some(44));
        assert_eq!(base.selector(Variant::ADVICE), None);
        assert_eq!(base.selector(Variant::SUCCESS), Some(44));
        assert_eq!(all.selector(Variant::SUCCESS), Some(45));
        for config in Configuration::ALL {
            assert_eq!(config.register_names().count(), config.register_count());
            for (index, variant) in config.variants().enumerate() {
                assert_eq!(config.selector(variant), Some(index));
            }
        }
        assert_eq!(all.to_string(), "rv64im_zicclsm_zbc_xgf128_xkeccak");
    }

    // keep: (c) configuration geometry against the sizing oracle
    #[test]
    fn every_configuration_matches_the_independent_sizing_script() {
        use std::process::Command;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let output = Command::new("python3")
            .args(["-B", "-c", "from scripts.binary_jolt_configuration_counts import Configuration; [print(c.mask,c.variants,c.access_kinds,c.lanes_live,c.row_bits,c.rust_b_max,*[k for _,k in c.families]) for c in map(Configuration,range(32))]"])
            .current_dir(root)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let rows = text.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), Configuration::ALL.len());
        for (config, row) in Configuration::ALL.into_iter().zip(rows) {
            let actual = row
                .split_whitespace()
                .map(|word| word.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            let expected = [
                usize::from(config.mask()),
                config.variant_count(),
                config.access_count(),
                config.live_lanes(),
                config.bytecode_row_bits(),
                config.max_log_bytecode(),
            ]
            .into_iter()
            .chain(config.families().map(usize::from))
            .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{config}");
        }
    }
}
