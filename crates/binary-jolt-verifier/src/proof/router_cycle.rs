use binary_jolt_arith::FamilyKind;

use super::*;
use crate::stages::router::cycles::{ports::PortLinkValues, straddle::StraddleValues};
mod ports;
mod stream;
pub(crate) use stream::CycleInputs;

/// Router-cycle wire cells in transcript order: `advice` follows
/// `variant`, `inc` follows `access_kind`, and `exit` follows
/// `should_branch`. Present link families follow the native cells. A family's `z_link` is a sent
/// input, written before the batch's rounds. Configuration-only
/// claims have no wire cell when absent; an empty family has no cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterCycleValues {
    pub rs1_value: F128,
    pub rs2_value: F128,
    pub rd_pre_value: F128,
    pub imm: F128,
    pub fall_through_pc: F128,
    pub pc_plus_imm: F128,
    pub pc: F128,
    pub next_pc: F128,
    pub variant_bits: F128,
    pub variant: F128,
    /// `Advice(r_3)`, sent when an advice family (M, Zbc or Xgf128) has a
    /// record or a bigint class has port tiles, and otherwise the constant 0.
    pub advice: Option<F128>,
    pub shift_kind: F128,
    pub pos_ra_0: F128,
    pub pos_ra_1: F128,
    pub ram_read_value: F128,
    pub access_kind: F128,
    /// The Memory member's `Inc(r_bit, r_3)` when StraddleLoad is occupied.
    /// In that case it owns the shared increment cell.
    pub inc: Option<F128>,
    pub key_kind: F128,
    pub branch: F128,
    pub should_branch: F128,
    pub exit: Option<F128>,
    /// The single increment claim shared by all present links.
    pub common_inc_link: Option<F128>,
    /// The port links' inputs and cells, empty for a key without port links.
    pub ports: PortLinkValues,
    pub straddle: Option<StraddleValues>,
}

/// Presence of flag and integer tables and of a bigint class with port tiles,
/// whose cycle join gathers `Advice`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public presence flags for independent protocol link families"
)]
pub struct LinkPresence {
    pub gf: bool,
    pub binary: bool,
    pub mul: bool,
    pub(crate) zicclsm: bool,
    pub(crate) straddle: [bool; 2],
    pub ported: bool,
    /// An occupied Keccak flag family, linked by `LinkCycle_P`.
    pub flags: bool,
}

impl LinkPresence {
    /// Presence from `configuration`'s family exponents in key order.
    pub fn of_exponents(configuration: Configuration, exponents: &[u8]) -> Self {
        let present = |kind: FamilyKind| {
            configuration
                .family_slots()
                .zip(exponents)
                .any(|(entry, &exponent)| entry == kind.code() && exponent != 0)
        };
        Self {
            gf: present(FamilyKind::GfMultiply),
            binary: present(FamilyKind::CarrylessMultiply) || present(FamilyKind::GfMultiply),
            mul: false,
            zicclsm: present(FamilyKind::StraddleLoad),
            straddle: [
                present(FamilyKind::StraddleLoad),
                present(FamilyKind::StraddleStore),
            ],
            ported: false,
            flags: present(FamilyKind::Keccak),
        }
    }

    /// Read occupied links directly from the admitted placement.
    pub fn of_families(families: &FamilyDescriptor) -> Self {
        let binary = |kind: FamilyKind| {
            families
                .binary()
                .iter()
                .any(|table| table.kind == kind.code())
        };
        let straddle = families.straddle_records().map(|records| records.is_some());
        let [zicclsm, _] = straddle;
        Self {
            gf: binary(FamilyKind::GfMultiply),
            binary: !families.binary().is_empty(),
            flags: !families.keccak_ports().is_empty(),
            straddle,
            zicclsm,
            mul: families.has_integer_records(),
            ported: (families.bigint_placement())
                .is_some_and(|placement| placement.ported().next().is_some()),
        }
    }

    /// Whether `router.cycles` sends `Advice(r_3)`.
    pub const fn advice(self) -> bool {
        self.binary || self.mul || self.has_ports() || self.has_flags()
    }

    /// Whether a port flag family is occupied.
    pub(crate) const fn has_flags(self) -> bool {
        self.flags
    }

    /// Whether a bigint class has port tiles.
    pub(crate) const fn has_ports(self) -> bool {
        self.ported
    }
}

impl RouterCycleValues {
    const ELEMENTS: usize = 18;
}
impl RouterCycleValues {
    /// The one `inc_link` cell: the existing owner's, else a port link's.
    pub fn inc_link(&self) -> Option<F128> {
        self.inc.or(self.common_inc_link).or(self.ports.inc_link)
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn matches_presence(&self, links: LinkPresence) -> bool {
        self.advice.is_some() == links.advice()
            && self.inc.is_some() == links.zicclsm
            && self.straddle.is_some() == links.straddle.contains(&true)
            && self.straddle.as_ref().is_none_or(|values| {
                values.families.map(|value| value.is_some()) == links.straddle
                    && values.cells.is_some() == links.straddle.contains(&true)
            })
    }

    /// Wire elements of the batch values and sent inputs, sharing the increment.
    pub(super) fn elements(configuration: Configuration, links: LinkPresence) -> usize {
        Self::ELEMENTS
            + usize::from(configuration.ap())
            + usize::from(links.zicclsm)
            + 2 * usize::from(links.straddle.contains(&true))
            + 3 * links
                .straddle
                .into_iter()
                .filter(|&present| present)
                .count()
            + usize::from(links.advice())
    }
}
