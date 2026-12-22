//! Joint admission for continuation arithmetic and native families.

use super::{
    Declaration, DomainContext, DomainError, PresentRecords, RecordKey, RegistrationDescriptor,
    INTEGER_SLOT, MAX_RECORD_DOMAINS,
};
use crate::admission::Dimensions;
use crate::bitz::bigint::BigintHeader;
use crate::bitz::front::FrontError;
use crate::bitz::piop::catalog_counts;
use crate::bitz::plan::{plan_bigint_with_frontier, BigintFrontier, BitzPlan, BitzVersion};
use crate::commitment::BitsCommitmentScheme;
use crate::continuation::Role;
use crate::error::BinaryJoltVerifierError;
use crate::key::FamilyEntry;
use crate::preprocessing::VerifierPreprocessing;
use crate::statement::{CutPorts, CutRefresh, FamilyDescriptor, JointGeometry};
use binary_jolt_arith::family::capacity::RecordType;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::integer::MOpcode;

#[cfg(feature = "test-utils")]
use crate::test_utils::grind_audit::projection::DomainSlice;

impl BigintHeader {
    pub(crate) fn check_shared_layout(&self, log_records: Option<u8>) -> Result<(), DomainError> {
        if let Some(log_records) = log_records {
            let total = self
                .integer_counts
                .iter()
                .try_fold(0_u64, |sum, &count| sum.checked_add(count))
                .ok_or(DomainError::Declarations)?;
            if total.checked_sub(1).map(u64::bit_width) != Some(u32::from(log_records)) {
                return Err(DomainError::Resource("shared record bucket"));
            }
        }
        Ok(())
    }
}

/// Selected original-root families and arithmetic schedule for the live header.
#[derive(Clone)]
pub struct JointAdmission {
    pub families: FamilyDescriptor,
    pub arithmetic: Option<BitzPlan>,
}

struct LastAdmission {
    row: RegistrationDescriptor,
    /// Populated only when `JointCut::prepared` is `None`; otherwise `CutPorts` owns `native`.
    native: Option<FamilyDescriptor>,
    header: BigintHeader,
    admitted: JointAdmission,
}

/// Public geometry and BitZ prices shared by successive probes of one cut.
/// Each probe still checks its own role, declarations and live populations.
pub struct JointCut {
    pub(super) prepared: Option<Box<(CutPorts, BigintFrontier)>>,
    last: Option<Box<LastAdmission>>,
}

impl JointCut {
    pub fn new(native: &FamilyDescriptor) -> Self {
        let prepared = CutPorts::new(native).and_then(|ports| {
            BigintFrontier::new()
                .ok()
                .map(|frontier| Box::new((ports, frontier)))
        });
        Self {
            prepared,
            last: None,
        }
    }

    pub fn check<S: BitsCommitmentScheme>(
        &mut self,
        row: &RegistrationDescriptor,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
    ) -> Result<JointAdmission, BinaryJoltVerifierError> {
        // If preparation fails, let the live header determine the first error.
        let Some((ports, frontier)) = self.prepared.as_deref_mut() else {
            if let Some(cached) = self.last.as_deref() {
                if cached.row == *row
                    && cached.header == *header
                    && cached.native.as_ref() == Some(native)
                {
                    let _ = row.joint_dimensions(preprocessing, native, role)?;
                    return Ok(cached.admitted.clone());
                }
            }
            let result = row.check_joint_budget(preprocessing, native, role, header);
            return match result {
                Ok(admitted) => {
                    self.last = Some(Box::new(LastAdmission {
                        row: row.clone(),
                        native: Some(native.clone()),
                        header: *header,
                        admitted: admitted.clone(),
                    }));
                    Ok(admitted)
                }
                Err(error) => {
                    self.last = None;
                    Err(error)
                }
            };
        };
        match ports.refresh(native) {
            CutRefresh::Unchanged => {
                if let Some(cached) = self.last.as_deref() {
                    if cached.row == *row && cached.header == *header && cached.native.is_none() {
                        let _ = row.joint_dimensions(preprocessing, native, role)?;
                        return Ok(cached.admitted.clone());
                    }
                }
            }
            CutRefresh::Updated => {
                self.last = None;
            }
            CutRefresh::Fallback => {
                self.last = None;
                return row.check_joint_budget(preprocessing, native, role, header);
            }
        }
        let result = row.joint_budget(
            preprocessing,
            native,
            role,
            header,
            JointGeometry::Cut(ports),
            Some(frontier),
        );
        match result {
            Ok(admitted) => {
                self.last = Some(Box::new(LastAdmission {
                    row: row.clone(),
                    native: None,
                    header: *header,
                    admitted: admitted.clone(),
                }));
                Ok(admitted)
            }
            Err(error) => {
                self.last = None;
                Err(error)
            }
        }
    }
}

impl RegistrationDescriptor {
    /// Selects the verifier's geometry in this registered trace, role and native
    /// context. Each reserved slot costs one cycle, including native slots.
    pub fn check_joint_budget<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
    ) -> Result<JointAdmission, BinaryJoltVerifierError> {
        self.joint_budget(
            preprocessing,
            native,
            role,
            header,
            JointGeometry::Online,
            None,
        )
    }

    pub(crate) fn joint_budget<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
        geometry: JointGeometry<'_>,
        frontier: Option<&mut BigintFrontier>,
    ) -> Result<JointAdmission, BinaryJoltVerifierError> {
        let mut admitted =
            self.joint_shape(preprocessing, native, role, header, geometry, frontier)?;
        admitted.families.refresh_records()?;
        Ok(admitted)
    }

    pub(crate) fn joint_shape<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
        geometry: JointGeometry<'_>,
        frontier: Option<&mut BigintFrontier>,
    ) -> Result<JointAdmission, BinaryJoltVerifierError> {
        let (dimensions, families) =
            self.joint_geometry(preprocessing, native, role, header, geometry)?;
        let configuration = self.fields().configuration;
        let arithmetic = if configuration.xbigint() {
            let prepared = match (geometry, frontier) {
                (JointGeometry::Cut(ports), Some(frontier)) => Some((frontier, ports.pointer())),
                (JointGeometry::Cut(_) | JointGeometry::Online | JointGeometry::Key(..), None)
                | (JointGeometry::Online | JointGeometry::Key(..), Some(_)) => None,
            };
            plan_bigint_with_frontier(
                &header.integer_counts,
                &header.counts,
                dimensions.trace_bits,
                prepared,
            )
            .map_err(FrontError::from)?
        } else {
            let plan = preprocessing
                .shape_plans
                .integer(
                    self.digest(),
                    dimensions.trace_bits,
                    &header.integer_counts,
                    &BitzVersion::DEFAULT,
                )
                .map_err(FrontError::from)?;
            header
                .check_shared_layout(plan.as_ref().and_then(BitzPlan::shared_log_records))
                .map_err(BinaryJoltVerifierError::InvalidHeader)?;
            plan
        };
        Ok(JointAdmission {
            families,
            arithmetic,
        })
    }

    pub(crate) fn joint_placement<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        let (_, families) =
            self.joint_geometry(preprocessing, native, role, header, JointGeometry::Online)?;
        Ok(families)
    }

    fn joint_geometry<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
        geometry: JointGeometry<'_>,
    ) -> Result<(Dimensions, FamilyDescriptor), BinaryJoltVerifierError> {
        let dimensions = self.joint_dimensions(preprocessing, native, role)?;
        let flags = native.flags()?;
        if flags.is_partial() {
            // The height alone overstates the reservation of a partial native table.
            let records = flags.entries(header, header)?;
            self.check_capacities(dimensions.trace_bits, &records)
                .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        } else {
            let owned;
            let exponents = match geometry {
                JointGeometry::Cut(ports) => ports.exponents(),
                JointGeometry::Online | JointGeometry::Key(..) => {
                    owned = native.exponents();
                    &owned
                }
            };
            self.check_joint_header(
                dimensions,
                &preprocessing.program().metadata().families,
                exponents,
                *header,
            )?;
        }
        let mut families = if self.fields().configuration.xbigint() {
            native
                .clone()
                .with_bigint_placement(preprocessing, self, header, geometry)?
        } else if self.fields().configuration.m() {
            native.clone().with_integer_counts(&header.integer_counts)?
        } else {
            // With no arithmetic extension, the checked native placement is complete.
            native.clone()
        };
        families
            .bind_registration(self)
            .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        Ok((dimensions, families))
    }

    pub(crate) fn check_joint_header(
        &self,
        dimensions: Dimensions,
        families: &[FamilyEntry],
        exponents: &[u8],
        header: BigintHeader,
    ) -> Result<(), BinaryJoltVerifierError> {
        let configuration = self.fields().configuration;
        if !configuration.xbigint() && header.counts.iter().any(|&count| count != 0)
            || !configuration.m() && header.integer_counts.iter().any(|&count| count != 0)
        {
            return Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations,
            ));
        }
        self.check_header_declarations(families, exponents, header, |declarations| {
            let _keccak = self.validate_declarations(declarations, dimensions)?;
            available_cycles(declarations.iter(), dimensions.trace_bits).map(drop)
        })
        .map_err(BinaryJoltVerifierError::InvalidHeader)
    }

    /// Runs `check` on the header's record declarations, filled into a stack array of
    /// `MAX_RECORD_DOMAINS` entries so that preflight allocates nothing.
    pub(crate) fn check_header_declarations<T>(
        &self,
        families: &[FamilyEntry],
        exponents: &[u8],
        header: BigintHeader,
        check: impl FnOnce(&mut [Declaration]) -> Result<T, DomainError>,
    ) -> Result<T, DomainError> {
        if FamilyEntry::exponent_entries(families).count() != exponents.len()
            || exponents
                .iter()
                .any(|&exponent| u32::from(exponent) > u64::BITS)
        {
            return Err(DomainError::Declarations);
        }
        let mut declarations = [Declaration {
            key: RecordKey {
                component_slot: 0,
                class_id: 0,
            },
            key_log_rows_max: 0,
            present: None,
            sponge: None,
        }; MAX_RECORD_DOMAINS];
        let declarations = declarations
            .get_mut(..self.fields().record_domains.len())
            .ok_or(DomainError::Declarations)?;
        for (slot, declaration) in declarations
            .iter_mut()
            .zip(self.header_declarations(families, exponents, header))
        {
            *slot = declaration;
        }
        check(declarations)
    }

    /// Admission budget for projecting registration with a fixed native
    /// declaration and fixed M populations.
    #[cfg(feature = "test-utils")]
    pub fn registration_domain<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        integer_counts: [u64; MOpcode::ALL.len()],
    ) -> Result<DomainSlice, DomainError> {
        let dimensions = self.joint_dimensions(preprocessing, native, role)?;
        let metadata = preprocessing.program().metadata();
        let exponents = native.exponents();
        let header = BigintHeader {
            counts: Default::default(),
            integer_counts,
        };
        let cycles = self.check_header_declarations(
            &metadata.families,
            &exponents,
            header,
            |declarations| {
                let is_fixed = |key: RecordKey| key.bigint_ordinal().is_none();
                // A native exponent fixes only the height. A partial top
                // table can fit even when its full ceiling exceeds the cap.
                for declaration in declarations
                    .iter_mut()
                    .filter(|d| d.key.component_slot != INTEGER_SLOT)
                {
                    for slot in declaration
                        .present
                        .iter_mut()
                        .chain(&mut declaration.sponge)
                    {
                        slot.real_records = DomainSlice::first_capacity(slot.real_records);
                    }
                }
                let _ = self.validate_declaration_subset(declarations, dimensions, is_fixed)?;
                available_cycles(
                    declarations.iter().filter(|d| is_fixed(d.key)),
                    dimensions.trace_bits,
                )
            },
        )?;
        DomainSlice::registration_capacities(self, dimensions.trace_bits, cycles)
    }

    /// Registration projected over the admitted header axes. For a cell
    /// that leaves the native and M axes latent, use their least cycle cost.
    #[cfg(feature = "test-utils")]
    pub fn registration_hull(&self, trace: u8) -> Result<DomainSlice, DomainError> {
        Self::check_trace_exponent(trace)?;
        if !self.fields().configuration.xbigint()
            || self.fields().sizes.trace_bits & (1u64 << trace) == 0
        {
            return Err(DomainError::Declarations);
        }
        // A mandatory positive interval starts at one for each wire type.
        let required = self
            .fields()
            .record_domains
            .iter()
            .filter(|domain| !domain.allow_absent && domain.key.bigint_ordinal().is_none())
            .flat_map(|domain| domain.key.partitions())
            .count() as u64;
        let available = (1u64 << trace)
            .checked_sub(required)
            .ok_or(DomainError::Resource("live cycles"))?;
        DomainSlice::registration_capacities(self, trace, available)
    }

    fn joint_dimensions<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
    ) -> Result<Dimensions, DomainError> {
        let metadata = preprocessing.program().metadata();
        if !self.requires_advice_envelope()
            || self.fields().configuration != native.layout().configuration()
            || !native.matches_native_context(&metadata.families, metadata.lowest_address)
            || preprocessing.descriptor_digest() != Some(self.digest())
            || native.integer_placement().is_some()
            || native.bigint_placement().is_some()
            || native.registration_digest().is_some()
        {
            return Err(DomainError::Context("joint continuation budget"));
        }
        let dimensions = Dimensions {
            trace_bits: u8::try_from(native.log_T()).map_err(|_| DomainError::Geometry)?,
            ram_bits: u8::try_from(native.layout().log_K_ram())
                .map_err(|_| DomainError::Geometry)?,
            bytecode_bits: u8::try_from(native.layout().log_K_bytecode())
                .map_err(|_| DomainError::Geometry)?,
        };
        self.validate_context::<S>(&DomainContext {
            dimensions,
            mode: preprocessing.program().mode(),
            role,
            parameter_set: self.fields().parameter_set,
            metadata,
        })?;
        Ok(dimensions)
    }

    pub(crate) fn header_declarations<'a>(
        &'a self,
        families: &'a [FamilyEntry],
        exponents: &'a [u8],
        header: BigintHeader,
    ) -> impl Iterator<Item = Declaration> + 'a {
        let integer = catalog_counts(&header.integer_counts);
        self.fields().record_domains.iter().map(move |domain| {
            let key = domain.key;
            let (present, sponge) = if key.component_slot == INTEGER_SLOT {
                let index = usize::from(key.class_id);
                let count = if let Some(ordinal) = key.bigint_ordinal() {
                    header.counts.get(ordinal)
                } else {
                    integer.get(index)
                };
                let present =
                    count
                        .copied()
                        .filter(|&count| count != 0)
                        .map(|count| PresentRecords {
                            log_rows: count
                                .checked_next_power_of_two()
                                .map_or(64, |n| n.trailing_zeros() as u8),
                            real_records: count,
                        });
                (present, None)
            } else {
                // A height-only request reserves the first class in each
                // family. Explicit class declarations use check_capacities.
                let kind = key.record_type().and_then(|ty| match ty {
                    RecordType::GfMultiply(0)
                    | RecordType::CarrylessMultiply(0)
                    | RecordType::StraddleLoad(0)
                    | RecordType::StraddleStore(0)
                    | RecordType::Keccak(_) => Some(ty.family().code()),
                    RecordType::GfMultiply(_)
                    | RecordType::CarrylessMultiply(_)
                    | RecordType::StraddleLoad(_)
                    | RecordType::StraddleStore(_)
                    | RecordType::M(_)
                    | RecordType::Bigint(_) => None,
                });
                let mut slots = FamilyEntry::exponent_entries(families)
                    .zip(exponents)
                    .filter(|(entry, _)| Some(entry.kind) == kind)
                    .map(|(_, &exponent)| {
                        let log_rows = exponent.checked_sub(1)?;
                        Some(PresentRecords {
                            log_rows,
                            real_records: 1_u64.checked_shl(u32::from(log_rows))?,
                        })
                    });
                (slots.next().flatten(), slots.next().flatten())
            };
            Declaration {
                key,
                key_log_rows_max: domain.key_log_rows_max,
                present,
                sponge,
            }
        })
    }
}

fn available_cycles<'a>(
    declarations: impl Iterator<Item = &'a Declaration>,
    trace_bits: u8,
) -> Result<u64, DomainError> {
    declarations
        .flat_map(Declaration::slots)
        .try_fold(1_u64 << trace_bits, |cycles, slot| {
            cycles
                .checked_sub(slot.real_records)
                .ok_or(DomainError::Resource("live cycles"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::descriptor::rows;
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) both Keccak slots spend the same trace budget and use one registered domain
    #[test]
    #[expect(clippy::unwrap_used, reason = "the fixture defines the Keccak domain")]
    fn keccak_slots_share_the_domain_and_cycle_budget() {
        let configuration = Configuration::RV64I.with(Addon::Xkeccak);
        let row = rows::fixture(configuration, 2).unwrap();
        let families = FamilyEntry::of(configuration);
        let header = BigintHeader {
            counts: Default::default(),
            integer_counts: Default::default(),
        };
        let dimensions = Dimensions {
            trace_bits: 10,
            ram_bits: 8,
            bytecode_bits: 8,
        };
        let remaining = |slots: [u8; 2]| {
            row.check_header_declarations(&families, &slots, header, |declarations| {
                row.validate_native_declarations(declarations, dimensions)?;
                assert_eq!(declarations.len(), 1);
                available_cycles(declarations.iter(), 10)
            })
        };
        for slots in [[11, 11], [11, 10]] {
            assert_eq!(remaining(slots), Err(DomainError::Resource("live cycles")));
        }
        assert_eq!(remaining([10, 10]), Ok(0));
        assert!(remaining([0, 12]).is_err());
    }
}
