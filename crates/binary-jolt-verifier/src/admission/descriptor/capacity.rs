//! Per-proof checks shared by header admission and continuation preflight.

use super::versions::IntegerRecordBudget;
use super::{
    contains, DescriptorFields, DomainError, RecordKey, RegistrationDescriptor, GF128_SLOT,
    INTEGER_SLOT, KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT,
};
use binary_jolt_arith::family::capacity::{capacity_charge, RecordEntries, RecordType};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Mode, TraceExponent};
use binary_jolt_isa::BigintFlavour;

impl RecordKey {
    pub(super) fn partitions(self) -> impl Iterator<Item = Self> {
        let sponge = (self == Self::keccak(KeccakPartition::Short))
            .then_some(Self::keccak(KeccakPartition::Sponge));
        std::iter::once(self).chain(sponge)
    }

    /// The descriptor stores one Keccak domain. Its two partitions have independent entries.
    pub fn record_type(self) -> Option<RecordType> {
        Some(match self.component_slot {
            INTEGER_SLOT => match self.bigint_ordinal() {
                Some(i) => RecordType::Bigint(BigintFlavour::from_index(i as u8)?),
                None => RecordType::M(*MOpcode::ALL.get(usize::from(self.class_id))?),
            },
            KECCAK_SLOT if self == Self::keccak(KeccakPartition::Short) => {
                RecordType::Keccak(KeccakPartition::Short)
            }
            KECCAK_SLOT if self == Self::keccak(KeccakPartition::Sponge) => {
                RecordType::Keccak(KeccakPartition::Sponge)
            }
            ZICCLSM_SLOT => RecordType::from_straddle_index(usize::from(self.class_id))?,
            GF128_SLOT => RecordType::binary(Mode::Gf(self.class_id.try_into().ok()?))?,
            ZBC_SLOT => RecordType::binary(Mode::Cl(self.class_id.try_into().ok()?))?,
            _ => return None,
        })
    }
}

impl DescriptorFields {
    /// Exact certified capacities by wire ID. The two Keccak IDs share one descriptor cap.
    pub fn record_capacity_bounds(&self) -> Result<[u64; RecordType::COUNT], DomainError> {
        let mut bounds = [0; RecordType::COUNT];
        for domain in &self.record_domains {
            for key in domain.key.partitions() {
                let ty = key.record_type().ok_or(DomainError::RecordDomains)?;
                let slot = bounds
                    .get_mut(usize::from(ty.id()))
                    .ok_or(DomainError::RecordDomains)?;
                if *slot != 0 || domain.max_real_records == 0 {
                    return Err(DomainError::RecordDomains);
                }
                *slot = domain.max_real_records;
            }
        }
        Ok(bounds)
    }
}

impl RegistrationDescriptor {
    /// Checks the per-type intervals and aggregate charge before joint placement.
    /// RecordEntry construction already checked each class count against its capacity.
    pub fn check_capacities(&self, log_T: u8, records: &RecordEntries) -> Result<(), DomainError> {
        Self::check_trace_exponent(log_T)?;
        if !contains(self.fields.sizes.trace_bits, usize::from(log_T)) {
            return Err(DomainError::Dimension("trace"));
        }
        let trace = TraceExponent::try_from(u64::from(log_T))
            .map_err(|_| DomainError::Dimension("trace"))?;
        let mut present = 0;
        for domain in &self.fields.record_domains {
            for key in domain.key.partitions() {
                let ty = key.record_type().ok_or(DomainError::RecordDomains)?;
                match records.get(ty) {
                    Some(entry) if u64::from(entry.capacity()) > domain.max_real_records => {
                        return Err(DomainError::Resource(super::domain::capacity_name(
                            domain.key,
                        )));
                    }
                    Some(_) => present += 1,
                    None if domain.allow_absent => {}
                    None => return Err(DomainError::Declarations),
                }
            }
        }
        if present != records.iter().len() {
            return Err(DomainError::Declarations);
        }
        let _ =
            capacity_charge(records, trace).map_err(|_| DomainError::Resource("live cycles"))?;
        let mut integer_budget = IntegerRecordBudget::default();
        for entry in records {
            integer_budget.add_record(entry.ty(), u64::from(entry.capacity()))?;
        }
        integer_budget.check_complete(self.fields.configuration)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed descriptor and count fixtures")]
mod tests {
    use super::*;
    use crate::admission::descriptor::{rows, DescriptorFields};
    use crate::admission::{AdmissionError, DescriptorPolicy};
    use binary_jolt_arith::family::capacity::RecordEntry;
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) no admission policy permits holes or mandatory types on a chunk row
    #[test]
    fn interval_and_absence_are_parameters() {
        let row = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
        for hole in [true, false] {
            let mut fields: DescriptorFields = row.fields().clone();
            let mul = fields.record_domains.first_mut().unwrap();
            if hole {
                mul.present_log_rows &= !1;
            } else {
                mul.allow_absent = false;
            }
            let error = DomainError::Restriction("record domain");
            assert_eq!(
                RegistrationDescriptor::new(fields.clone()),
                Err(error.clone())
            );
            for policy in [
                DescriptorPolicy::release(),
                DescriptorPolicy::with_continuations(2),
                DescriptorPolicy::experimental(),
            ] {
                assert_eq!(
                    policy.admit(&fields.encode()),
                    Err(AdmissionError::Descriptor(error.clone()))
                );
            }
        }
    }

    // keep: (e) a mandatory Keccak domain requires each partition on both admission paths
    #[test]
    fn mandatory_partitions() {
        use crate::admission::descriptor::{Declaration, PresentRecords};
        use crate::admission::Dimensions;
        let row = rows::fixture(Configuration::RV64I.with(Addon::Xkeccak), 1).unwrap();
        let mut fields = row.fields().clone();
        fields.record_domains.first_mut().unwrap().allow_absent = false;
        let row = RegistrationDescriptor::new(fields).unwrap();
        let dimensions = Dimensions {
            trace_bits: 5,
            ram_bits: 8,
            bytecode_bits: 8,
        };
        let one = Some(PresentRecords {
            log_rows: 0,
            real_records: 1,
        });
        for (present, sponge, partition) in [
            (one, None, KeccakPartition::Short),
            (None, one, KeccakPartition::Sponge),
        ] {
            let declarations = [Declaration {
                key: RecordKey::keccak(KeccakPartition::Short),
                key_log_rows_max: 5,
                present,
                sponge,
            }];
            assert_eq!(
                row.validate_declarations(&declarations, dimensions),
                Err(DomainError::Declarations)
            );
            let entry = RecordEntry::new(RecordType::Keccak(partition), 1, None).unwrap();
            assert_eq!(
                row.check_capacities(5, &RecordEntries::new([entry]).unwrap()),
                Err(DomainError::Declarations)
            );
        }
    }

    // keep: (e) mixed M classes share one BitZ budget even when their live counts are small
    #[test]
    fn m_budget_charges_reserved_slots_across_opcodes() {
        let row = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
        let records = |div| {
            RecordEntries::new([
                RecordEntry::new(RecordType::M(MOpcode::MUL), 1 << 26, Some(1)).unwrap(),
                RecordEntry::new(RecordType::M(MOpcode::DIVU), div, Some(1)).unwrap(),
            ])
            .unwrap()
        };
        assert_eq!(row.check_capacities(28, &records(1 << 26)), Ok(()));
        assert_eq!(
            row.check_capacities(28, &records((1 << 26) + 1)),
            Err(DomainError::Resource("M capacities"))
        );
    }

    // keep: (e) partition caps apply separately and all declared capacities spend cycles
    #[test]
    fn partition_caps_and_joint_charge() {
        let row = rows::fixture(Configuration::RV64I.with(Addon::Xkeccak), 1).unwrap();
        let mut fields = row.fields().clone();
        fields.record_domains.first_mut().unwrap().max_real_records = 18;
        let row = RegistrationDescriptor::new(fields).unwrap();
        let bounds = row.fields().record_capacity_bounds().unwrap();
        assert_eq!(bounds.get(1..=2), Some([18, 18].as_slice()));
        assert_eq!(bounds.iter().sum::<u64>(), 36);
        let slots = |short, sponge| {
            RecordEntries::new([
                RecordEntry::new(RecordType::Keccak(KeccakPartition::Short), short, None).unwrap(),
                RecordEntry::new(RecordType::Keccak(KeccakPartition::Sponge), sponge, None)
                    .unwrap(),
            ])
            .unwrap()
        };
        assert_eq!(row.check_capacities(5, &slots(18, 14)), Ok(()));
        assert_eq!(
            row.check_capacities(5, &slots(18, 15)),
            Err(DomainError::Resource("live cycles"))
        );
        for records in [slots(1, 19), slots(19, 1)] {
            assert_eq!(
                row.check_capacities(5, &records),
                Err(DomainError::Resource("Keccak records"))
            );
        }
        let mul = RecordType::M(MOpcode::MUL);
        let entries = RecordEntries::new([RecordEntry::new(mul, 17, Some(0)).unwrap()]).unwrap();
        assert_eq!(
            row.check_capacities(5, &entries),
            Err(DomainError::Declarations)
        );
    }

    // keep: (e) M-only declaration projections on Xbigint masks do not apply the bigint absence test
    #[test]
    fn xbigint_m_projection_keeps_m_capacity_without_absence_test() {
        use super::super::{tests::absent, PresentRecords};
        use crate::admission::Dimensions;

        let row =
            rows::fixture(Configuration::RV64I.with(Addon::M).with(Addon::Xbigint), 2).unwrap();
        let dimensions = Dimensions {
            trace_bits: 27,
            ram_bits: 8,
            bytecode_bits: 8,
        };
        let mut declarations = absent(&row);
        let rem = declarations
            .iter_mut()
            .find(|d| d.key.record_type() == Some(RecordType::M(MOpcode::REM)))
            .unwrap();
        rem.present = Some(PresentRecords {
            log_rows: 27,
            real_records: 1 << 27,
        });
        assert_eq!(
            row.validate_declarations(&declarations, dimensions),
            Err(DomainError::Resource("M capacities"))
        );
        assert!(row
            .validate_declaration_subset(&declarations, dimensions, |key| {
                key.bigint_ordinal().is_none()
            })
            .is_ok());
    }
}
