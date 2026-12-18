//! Record classes, in canonical add-on order.

use super::{
    exponent_mask, DomainError, RecordDomain, RecordKey, BIGINT_CLASSES, GF128_SLOT, INTEGER_SLOT,
    KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT,
};
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};

const BIGINT_RECORD_LOG_MAX: u8 = 18;

pub(super) struct Component {
    pub addon: Addon,
    pub record_slot: u8,
    pub first_class: u16,
    pub class_count: u16,
    fixture_trace_max: Option<u8>,
}

pub(super) const ADDONS: [Component; 6] = [
    Component {
        addon: Addon::M,
        record_slot: INTEGER_SLOT,
        first_class: 0,
        class_count: MOpcode::ALL.len() as u16,
        fixture_trace_max: None,
    },
    Component {
        addon: Addon::Xbigint,
        record_slot: INTEGER_SLOT,
        first_class: MOpcode::ALL.len() as u16,
        class_count: BIGINT_CLASSES as u16,
        fixture_trace_max: Some(22),
    },
    Component {
        addon: Addon::Xkeccak,
        record_slot: KECCAK_SLOT,
        first_class: 0,
        class_count: 1,
        fixture_trace_max: None,
    },
    Component {
        addon: Addon::Zicclsm,
        record_slot: ZICCLSM_SLOT,
        first_class: 0,
        class_count: RecordType::STRADDLE_CLASSES as u16,
        fixture_trace_max: None,
    },
    Component {
        addon: Addon::Xgf128,
        record_slot: GF128_SLOT,
        first_class: 0,
        class_count: RecordType::BINARY_CLASSES as u16,
        fixture_trace_max: None,
    },
    Component {
        addon: Addon::Zbc,
        record_slot: ZBC_SLOT,
        first_class: 0,
        class_count: RecordType::BINARY_CLASSES as u16,
        fixture_trace_max: None,
    },
];

pub(super) enum RecordPolicy {
    Standard { regular_max: u8 },
    Advised { trace_max: u8 },
}

impl Component {
    pub(super) fn record_domain(
        &self,
        key: RecordKey,
        policy: &RecordPolicy,
        trace_max: u8,
    ) -> Result<RecordDomain, DomainError> {
        let max_real_records = match (self.addon, policy) {
            (Addon::Zicclsm, _) => port_cap(trace_max)?,
            (Addon::Xbigint, RecordPolicy::Advised { trace_max }) => port_cap(*trace_max)?,
            (Addon::Xkeccak, RecordPolicy::Advised { trace_max }) => {
                port_cap(*trace_max)?.min(1_u64 << KeccakRecordShape::MAX_RECORDS)
            }
            (Addon::Xbigint, _) => 1_u64 << BIGINT_RECORD_LOG_MAX,
            (_, RecordPolicy::Advised { trace_max }) => 1_u64 << trace_max,
            (_, RecordPolicy::Standard { regular_max }) => 1_u64 << regular_max,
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

pub(super) fn fixture_trace_max(configuration: Configuration) -> u8 {
    ADDONS
        .iter()
        .filter(|component| configuration.contains(component.addon))
        .filter_map(|component| component.fixture_trace_max)
        .fold(20, u8::max)
}
