//! Record classes, in canonical add-on order.

use super::{
    exponent_mask, DomainError, RecordDomain, RecordKey, BIGINT_CLASSES, GF128_SLOT, INTEGER_SLOT,
    KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT,
};
use crate::bitz::piop::{BigintCounts, RecordCounts};
use crate::bitz::plan::IntegerClass;
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_arith::family::capacity::{tile_charge, RecordType};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::BigintFlavour;

// At most 320 logical bits per M record fit the BitZ layout of at most 2^36 bits
// at this dyadic cap. Separate per-opcode limits would miss mixed populations.
pub(super) const MAX_M_RECORDS: u64 = 1_u64 << 27;
/// Xbigint joint logical-bit cap (`2^32` bits).
pub(super) const XBIGINT_JOINT_LOGICAL_BITS_MAX: u64 = 1_u64 << 32;
/// Xbigint mid-tier logical-bit cap paired with [`XBIGINT_MID_TILE_CHARGE_MAX`] (`2^33` bits).
pub(super) const XBIGINT_MID_LOGICAL_BITS_MAX: u64 = 1_u64 << 33;
/// Xbigint mid-tier summed tile-charge cap (`350`).
pub(super) const XBIGINT_MID_TILE_CHARGE_MAX: u64 = 350;
/// Xbigint widened logical-bit cap paired with [`XBIGINT_WIDE_TILE_CHARGE_MAX`] (`2^35` bits).
pub(super) const XBIGINT_WIDE_LOGICAL_BITS_MAX: u64 = 1_u64 << 35;
/// Xbigint widened-tier summed tile-charge cap (`232`).
pub(super) const XBIGINT_WIDE_TILE_CHARGE_MAX: u64 = 232;
/// Xbigint joint record-count cap (`2^23` records).
pub(super) const XBIGINT_JOINT_RECORDS_MAX: u64 = 1_u64 << 23;
/// Xbigint M-only record-count cap (`2^26` records, when no bigint capacity is reserved).
pub(super) const XBIGINT_M_ONLY_RECORDS_MAX: u64 = 1_u64 << 26;
/// Xbigint single-family logical-bit cap (`2^34` bits, for M-only or bigint-only declarations).
pub(super) const XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX: u64 = 1_u64 << 34;

pub(super) struct Component {
    pub addon: Addon,
    pub record_slot: u8,
    pub first_class: u16,
    pub class_count: u16,
}

pub(super) const ADDONS: [Component; 6] = [
    Component {
        addon: Addon::M,
        record_slot: INTEGER_SLOT,
        first_class: 0,
        class_count: MOpcode::ALL.len() as u16,
    },
    Component {
        addon: Addon::Xbigint,
        record_slot: INTEGER_SLOT,
        first_class: MOpcode::ALL.len() as u16,
        class_count: BIGINT_CLASSES as u16,
    },
    Component {
        addon: Addon::Xkeccak,
        record_slot: KECCAK_SLOT,
        first_class: 0,
        class_count: 1,
    },
    Component {
        addon: Addon::Zicclsm,
        record_slot: ZICCLSM_SLOT,
        first_class: 0,
        class_count: RecordType::STRADDLE_CLASSES as u16,
    },
    Component {
        addon: Addon::Xgf128,
        record_slot: GF128_SLOT,
        first_class: 0,
        class_count: RecordType::BINARY_CLASSES as u16,
    },
    Component {
        addon: Addon::Zbc,
        record_slot: ZBC_SLOT,
        first_class: 0,
        class_count: RecordType::BINARY_CLASSES as u16,
    },
];

impl Component {
    /// Each record takes one cycle, so a class holds at most one record per cycle of a
    /// `2^trace_max` trace. Keccak records also stay within the GKR record shape.
    pub(super) fn record_domain(
        &self,
        key: RecordKey,
        trace_max: u8,
    ) -> Result<RecordDomain, DomainError> {
        let cycles = port_cap(trace_max)?;
        let max_real_records = match self.addon {
            Addon::Xkeccak => cycles.min(1_u64 << KeccakRecordShape::MAX_RECORDS),
            Addon::M | Addon::Zicclsm | Addon::Zbc | Addon::Xgf128 | Addon::Xbigint => cycles,
        };
        let maximum = max_real_records.next_power_of_two().ilog2() as u8;
        Ok(RecordDomain {
            key,
            present_log_rows: exponent_mask(0, maximum),
            key_log_rows_max: maximum,
            max_real_records,
            allow_absent: true,
        })
    }
}

/// Records of one port class that a `2^trace_max` trace can hold: each call
/// is one cycle, so the divisor is 1.
pub(super) fn port_cap(trace_max: u8) -> Result<u64, DomainError> {
    1_u64
        .checked_shl(u32::from(trace_max))
        .ok_or(DomainError::RecordDomains)
}

fn m_logical_bits(opcode: MOpcode) -> u64 {
    u64::from(IntegerClass::of_opcode(opcode).descriptor().logical_bits)
}

fn bigint_logical_bits(flavour: BigintFlavour) -> Result<u64, DomainError> {
    let &(class, _) = IntegerClass::BIGINT_WIRE
        .get(usize::from(flavour.index()))
        .ok_or(DomainError::RecordDomains)?;
    Ok(u64::from(class.descriptor().logical_bits))
}

fn capacity_tile_charge(capacity: u64) -> u64 {
    u64::from(u32::try_from(capacity).map_or_else(
        |_| {
            capacity
                .count_ones()
                .max(capacity.checked_ilog2().unwrap_or(0))
        },
        tile_charge,
    ))
}

/// Necessary scalar single-class bound on an Xbigint mask within `cap` (the registered domain
/// minimum with the trace cycle budget). Every branch implies `L_wide <= 2^35` and the outer M
/// cap limits total M records to `2^27`; after that clamp a single integer class is at most
/// `2^27` and has `tile_charge <= 27 <= 232`, so the exact single-class ceiling is
/// `floor(2^35 / b_i^+)` capped by `MAX_M_RECORDS` for M opcodes.
pub(super) fn xbigint_single_class_cap(key: RecordKey, cap: u64) -> Result<u64, DomainError> {
    let ty = key.record_type().ok_or(DomainError::RecordDomains)?;
    let bound = match ty {
        RecordType::M(opcode) => (XBIGINT_WIDE_LOGICAL_BITS_MAX
            / m_logical_bits(opcode).next_power_of_two())
        .min(MAX_M_RECORDS),
        RecordType::Bigint(flavour) => {
            XBIGINT_WIDE_LOGICAL_BITS_MAX / bigint_logical_bits(flavour)?.next_power_of_two()
        }
        RecordType::GfMultiply(_)
        | RecordType::Keccak(_)
        | RecordType::CarrylessMultiply(_)
        | RecordType::StraddleLoad(_)
        | RecordType::StraddleStore(_) => cap,
    };
    Ok(cap.min(bound))
}

pub(super) fn check_m_capacity_total(m_records: u128) -> Result<(), DomainError> {
    if m_records > u128::from(MAX_M_RECORDS) {
        return Err(DomainError::Resource("M capacities"));
    }
    Ok(())
}

pub(super) fn check_m_capacity(total: u64) -> Result<(), DomainError> {
    check_m_capacity_total(u128::from(total))
}

/// Accumulated declared integer (M and Xbigint) capacities for aggregate record-law checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IntegerRecordBudget {
    m_records: u128,
    m_logical_bits: u128,
    bigint_records: u128,
    bigint_logical_bits: u128,
    wide_logical_bits: u128,
    tile_charge: u64,
}

impl IntegerRecordBudget {
    pub(super) fn add_m(&mut self, opcode: MOpcode, capacity: u64) {
        let bits = m_logical_bits(opcode);
        self.m_records = self.m_records.saturating_add(u128::from(capacity));
        self.m_logical_bits = self
            .m_logical_bits
            .saturating_add(u128::from(capacity) * u128::from(bits));
        self.wide_logical_bits = self
            .wide_logical_bits
            .saturating_add(u128::from(capacity) * u128::from(bits.next_power_of_two()));
        self.tile_charge = self
            .tile_charge
            .saturating_add(capacity_tile_charge(capacity));
    }

    pub(super) fn add_bigint(
        &mut self,
        flavour: BigintFlavour,
        capacity: u64,
    ) -> Result<(), DomainError> {
        let bits = bigint_logical_bits(flavour)?;
        self.bigint_records = self.bigint_records.saturating_add(u128::from(capacity));
        self.bigint_logical_bits = self
            .bigint_logical_bits
            .saturating_add(u128::from(capacity) * u128::from(bits));
        self.wide_logical_bits = self
            .wide_logical_bits
            .saturating_add(u128::from(capacity) * u128::from(bits.next_power_of_two()));
        self.tile_charge = self
            .tile_charge
            .saturating_add(capacity_tile_charge(capacity));
        Ok(())
    }

    pub(super) fn add_record(&mut self, ty: RecordType, capacity: u64) -> Result<(), DomainError> {
        match ty {
            RecordType::M(opcode) => {
                self.add_m(opcode, capacity);
                Ok(())
            }
            RecordType::Bigint(flavour) => self.add_bigint(flavour, capacity),
            RecordType::GfMultiply(_)
            | RecordType::Keccak(_)
            | RecordType::CarrylessMultiply(_)
            | RecordType::StraddleLoad(_)
            | RecordType::StraddleStore(_) => Ok(()),
        }
    }

    /// Checks an M-only projection without applying Xbigint absence tests.
    pub(super) fn check_m_projection(self) -> Result<(), DomainError> {
        check_m_capacity_total(self.m_records)
    }

    fn xbigint_branches(self) -> [bool; 7] {
        let total_records = self.m_records.saturating_add(self.bigint_records);
        let total_bits = self.m_logical_bits.saturating_add(self.bigint_logical_bits);
        [
            total_bits <= u128::from(XBIGINT_JOINT_LOGICAL_BITS_MAX),
            total_bits <= u128::from(XBIGINT_MID_LOGICAL_BITS_MAX)
                && self.tile_charge <= XBIGINT_MID_TILE_CHARGE_MAX,
            self.wide_logical_bits <= u128::from(XBIGINT_WIDE_LOGICAL_BITS_MAX)
                && self.tile_charge <= XBIGINT_WIDE_TILE_CHARGE_MAX,
            total_records <= u128::from(XBIGINT_JOINT_RECORDS_MAX),
            self.bigint_records == 0 && self.m_records <= u128::from(XBIGINT_M_ONLY_RECORDS_MAX),
            self.bigint_records == 0
                && self.m_logical_bits <= u128::from(XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX),
            self.m_records == 0
                && self.bigint_logical_bits <= u128::from(XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX),
        ]
    }

    /// Checks a complete declaration's integer capacities against `configuration`'s aggregate
    /// record law. Non-Xbigint masks enforce `S_M <= 2^27`; Xbigint masks conjoin that outer M cap
    /// with the seven-branch downward-closed union (six isolatable arms U1..U6 and one redundant
    /// arm U7 subsumed by U3). For otherwise valid Xbigint records fitting the trace, the law
    /// ensures an arithmetic plan (`plan_bigint_records`) for nonempty input; empty input needs no
    /// plan (`Ok(None)`). Placement (for example, Node's committed-row cap), compiled geometry,
    /// and CUDA device limits can still refuse, and pinned reuse can avoid a fresh search.
    pub(super) fn check_complete(self, configuration: Configuration) -> Result<(), DomainError> {
        check_m_capacity_total(self.m_records)?;
        if !configuration.xbigint() {
            return Ok(());
        }
        let [u1, u2, u3, u4, u5, u6, u7] = self.xbigint_branches();
        let admitted = u1 || u2 || u3 || u4 || u5 || u6 || u7;
        if admitted {
            Ok(())
        } else if self.bigint_records == 0 {
            Err(DomainError::Resource("M capacities"))
        } else {
            Err(DomainError::Resource("bigint records"))
        }
    }
}

fn budget_from_counts(
    m_counts: &RecordCounts,
    bigint_counts: &BigintCounts,
) -> Result<IntegerRecordBudget, DomainError> {
    let mut budget = IntegerRecordBudget::default();
    for (opcode, &capacity) in MOpcode::ALL.into_iter().zip(m_counts) {
        budget.add_m(opcode, capacity);
    }
    for (ordinal, &capacity) in bigint_counts.iter().enumerate() {
        if capacity != 0 {
            let index = u8::try_from(ordinal).map_err(|_| DomainError::RecordDomains)?;
            let flavour = BigintFlavour::from_index(index).ok_or(DomainError::RecordDomains)?;
            budget.add_bigint(flavour, capacity)?;
        }
    }
    Ok(budget)
}

/// Checks complete M and Xbigint capacity arrays against `configuration`'s aggregate record law
/// (without checking trace length). For otherwise valid Xbigint records fitting the trace, the law
/// ensures an arithmetic plan for nonempty input; empty input needs no plan. Placement, compiled
/// geometry, and device limits can still refuse, and pinned reuse can avoid a fresh search.
pub fn check_integer_record_law(
    configuration: Configuration,
    m_counts: &RecordCounts,
    bigint_counts: &BigintCounts,
) -> Result<(), DomainError> {
    budget_from_counts(m_counts, bigint_counts)?.check_complete(configuration)
}

#[cfg(test)]
pub(crate) fn xbigint_union_branches(
    m_counts: &RecordCounts,
    bigint_counts: &BigintCounts,
) -> Result<[bool; 7], DomainError> {
    let budget = budget_from_counts(m_counts, bigint_counts)?;
    if check_m_capacity_total(budget.m_records).is_err() {
        return Ok([false; 7]);
    }
    Ok(budget.xbigint_branches())
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) pin the Xbigint record-law constants directly so sub-128-bit shifts cannot escape admission tests
    #[test]
    fn xbigint_record_law_constants_match_spec() {
        assert_eq!(MAX_M_RECORDS, 1_u64 << 27);
        assert_eq!(XBIGINT_JOINT_LOGICAL_BITS_MAX, 1_u64 << 32);
        assert_eq!(XBIGINT_MID_LOGICAL_BITS_MAX, 1_u64 << 33);
        assert_eq!(XBIGINT_MID_TILE_CHARGE_MAX, 350);
        assert_eq!(XBIGINT_WIDE_LOGICAL_BITS_MAX, 1_u64 << 35);
        assert_eq!(XBIGINT_WIDE_TILE_CHARGE_MAX, 232);
        assert_eq!(XBIGINT_JOINT_RECORDS_MAX, 1_u64 << 23);
        assert_eq!(XBIGINT_M_ONLY_RECORDS_MAX, 1_u64 << 26);
        assert_eq!(XBIGINT_SINGLE_FAMILY_LOGICAL_BITS_MAX, 1_u64 << 34);
    }
}
