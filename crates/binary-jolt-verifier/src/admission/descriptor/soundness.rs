use binary_jolt_arith::family::planner::PLACEMENT_RULE_VERSION;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::Family;
use std::sync::LazyLock;

use super::{DescriptorFields, Route, SizeMasks, StatementCaps, INTEGER_SLOT, REGISTERED_SET};

pub struct Certificate {
    /// Source catalogue before descriptor identities and replays changed at Q6.
    pub gr5_export_sha256: [u8; 32],
    /// Byte-for-byte verified export under the current descriptor codec.
    pub export_sha256: [u8; 32],
    pub placement_rule_version: u32,
}

struct Domain {
    sizes: SizeMasks,
    caps: StatementCaps,
    records: &'static [RecordBound],
    m_shared: u64,
    m_wide: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordBound {
    pub capacity: u64,
    pub exponent: u8,
    pub absent: bool,
    pub tiles: u8,
}

impl RecordBound {
    fn covers(self, offered: Self) -> bool {
        offered.capacity <= self.capacity
            && offered.exponent <= self.exponent
            && (!offered.absent || self.absent)
            && offered.tiles <= self.tiles
    }
}

impl DescriptorFields {
    fn max_cycles(&self) -> u64 {
        1 << self.sizes.trace_bits.checked_ilog2().unwrap_or_default()
    }

    fn bounds(&self) -> impl Iterator<Item = RecordBound> + '_ {
        let cycles = self.max_cycles();
        self.record_domains.iter().flat_map(move |record| {
            let capacity = record.max_real_records;
            let bound = RecordBound {
                capacity,
                exponent: record.key_log_rows_max,
                absent: record.allow_absent,
                tiles: capacity.min(cycles).bit_width() as u8,
            };
            record.key.partitions().map(move |_| bound)
        })
    }

    fn m_bounds(&self) -> (u64, u64) {
        if !self.configuration.m() {
            return (0, 0);
        }
        // All M classes can be present. The smallest possible shared stride
        // maximizes the set of opcodes that can require upper cells.
        static WIDE: LazyLock<[bool; MOpcode::ALL.len()]> = LazyLock::new(|| {
            let widths = MOpcode::ALL.map(|op| op.class().hint_bits().next_power_of_two());
            let shared = widths.into_iter().min().unwrap_or_default();
            widths.map(|width| width > shared)
        });
        let cycles = self.max_cycles();
        let mut total = 0u64;
        let mut wide = 0u64;
        for record in &self.record_domains {
            if record.key.component_slot == INTEGER_SLOT {
                if let Some(&upper) = WIDE.get(usize::from(record.key.class_id)) {
                    total += record.max_real_records;
                    if upper {
                        wide += record.max_real_records;
                    }
                }
            }
        }
        // Placement can round the shared table up, but never past the dyadic trace.
        (total.min(cycles).next_power_of_two(), wide.min(cycles))
    }

    #[cfg(feature = "test-utils")]
    pub fn capacity_bounds(&self) -> (Vec<RecordBound>, u64, u64) {
        let (shared, wide) = self.m_bounds();
        (self.bounds().collect(), shared, wide)
    }
}

include!("soundness_generated.rs");

impl Certificate {
    /// A multilinear value check loses at most `(m + 7) / 2^128`.
    /// A load has no output word index and saves one coordinate.
    pub const fn straddle_value_width(family: Family, records: usize) -> usize {
        records.saturating_add(match family {
            Family::StraddleLoad => 6,
            Family::StraddleStore => 7,
        })
    }

    /// Called after parameter validation fixes the
    /// record key order. Each route determines exactly one continuation scope.
    pub(super) fn covers(&self, fields: &DescriptorFields, route: Route) -> bool {
        fields.commitment_backend == 1
            && fields.parameter_set == REGISTERED_SET
            && self.placement_rule_version == PLACEMENT_RULE_VERSION
            && domains((
                fields.configuration.mask(),
                fields.hash_suite,
                fields.program_modes,
                route,
            ))
            .iter()
            .any(|domain| domain.contains(fields))
    }
}

impl Domain {
    fn contains(&self, fields: &DescriptorFields) -> bool {
        let sizes = fields.sizes;
        let caps = fields.statement_caps;
        sizes.trace_bits & !self.sizes.trace_bits == 0
            && sizes.ram_bits & !self.sizes.ram_bits == 0
            && sizes.bytecode_bits & !self.sizes.bytecode_bits == 0
            && sizes.image_bits & !self.sizes.image_bits == 0
            && sizes.static_row_bits & !self.sizes.static_row_bits == 0
            && sizes.committed_row_bits & !self.sizes.committed_row_bits == 0
            && caps.chunk_count_max <= self.caps.chunk_count_max
            && caps.snapshot_bits_max <= self.caps.snapshot_bits_max
            && caps.advice_bytes_max <= self.caps.advice_bytes_max
            && caps.public_io_words_max <= self.caps.public_io_words_max
            && self.covers_records(fields)
    }

    fn covers_records(&self, fields: &DescriptorFields) -> bool {
        let mut offered = fields.bounds();
        if !self
            .records
            .iter()
            .all(|bound| offered.next().is_some_and(|r| bound.covers(r)))
            || offered.next().is_some()
        {
            return false;
        }
        let (shared, wide) = fields.m_bounds();
        shared <= self.m_shared && wide <= self.m_wide
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::descriptor::{exponent_mask, rows};
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) a shared height does not certify larger capacities or absence
    #[test]
    #[expect(clippy::unwrap_used, reason = "the fixture has three GF domains")]
    fn exact_domain_containment() {
        let row = rows::fixture(Configuration::RV64I.with(Addon::Xgf128), 1).unwrap();
        let mut fields = row.fields().clone();
        for record in &mut fields.record_domains {
            record.present_log_rows = exponent_mask(0, 4);
            record.key_log_rows_max = 4;
            record.max_real_records = 13;
            record.allow_absent = false;
        }
        let domain = Domain {
            sizes: fields.sizes,
            caps: fields.statement_caps,
            records: &[RecordBound {
                capacity: 13,
                exponent: 4,
                absent: false,
                tiles: 4,
            }; 3],
            m_shared: 0,
            m_wide: 0,
        };
        assert!(domain.contains(&fields));
        fields.record_domains.first_mut().unwrap().allow_absent = true;
        assert!(!domain.contains(&fields));
        let larger = Domain {
            records: &[RecordBound {
                capacity: 16,
                exponent: 4,
                absent: true,
                tiles: 5,
            }; 3],
            ..domain
        };
        assert!(larger.contains(&fields));
        let record = fields.record_domains.first_mut().unwrap();
        record.allow_absent = false;
        record.max_real_records = 14;
        assert!(!domain.contains(&fields));
    }
}
