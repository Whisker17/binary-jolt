//! Descriptor admission for the staged statement and its public class populations.

use super::records::Flags;
use super::*;
use crate::admission::descriptor::admission::check_row_digest;
use crate::admission::descriptor::DescriptorDigest;
use crate::admission::descriptor::{
    DomainContext, DomainError, JointAdmission, RegistrationDescriptor,
};
use crate::admission::Dimensions;
use crate::advice::{scoped_row_for_entry, CheckedAdvisedExecution};
use crate::bitz::bigint::BigintHeader;

use crate::bitz::piop::RecordCounts;
use crate::bitz::plan::BitzVersion;

use binary_jolt_arith::integer::MOpcode;

mod image_geometry;
mod native;
mod pinned;
pub use image_geometry::{
    GeneratedIntegerEntry, GeneratedSingleRoute, PinnedContinuationGeometry, PinnedIntegerGeometry,
};
pub use pinned::{PinnedIntegerRecipe, PinnedIntegerShape};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntegerRegistration {
    digest: DescriptorDigest,
    parameter_set: u16,
    pub(super) placement_digest: Option<[u8; 32]>,
}

impl IntegerRegistration {
    fn from_descriptor(
        row: &RegistrationDescriptor,
        digest: DescriptorDigest,
        placement_digest: Option<[u8; 32]>,
    ) -> Self {
        let fields = row.fields();
        Self {
            digest,
            parameter_set: fields.parameter_set,
            placement_digest,
        }
    }
}

impl FamilyDescriptor {
    pub(crate) fn matches_native_context(
        &self,
        entries: &[FamilyEntry],
        lowest_address: u64,
    ) -> bool {
        self.layout.lowest_address() == lowest_address
            && self
                .families
                .iter()
                .map(|&(entry, _)| entry)
                .eq(FamilyEntry::exponent_entries(entries))
    }

    pub(crate) fn bitz_version(&self) -> BitzVersion {
        if self.registration.is_some() && self.layout.configuration().xbigint() {
            BitzVersion::XBIGINT
        } else {
            BitzVersion::DEFAULT
        }
    }

    /// The expected registration is separate from the per-proof placement digest.
    pub fn registration_digest(&self) -> Option<DescriptorDigest> {
        self.registration.map(|registration| registration.digest)
    }

    pub(crate) fn registration_parameter_set(&self) -> Option<u16> {
        self.registration
            .map(|registration| registration.parameter_set)
    }

    /// Checks these families' compiled geometry against `row`, then binds
    /// `row` as the registration they are admitted under, as M and Xbigint
    /// header admission does.
    pub fn bind_registration(&mut self, row: &RegistrationDescriptor) -> Result<(), DomainError> {
        row.check_compiled_geometry(self)?;
        self.registration = Some(IntegerRegistration::from_descriptor(
            row,
            row.digest(),
            None,
        ));
        Ok(())
    }
}

pub(crate) struct IntegerHeader<'a> {
    pub(crate) log_T: TraceExponent,
    pub(crate) log_K_ram: u8,
    pub(crate) native: NativeRecords<'a>,
    pub(crate) final_pc: u64,
    pub(crate) counts: &'a RecordCounts,
}

pub(crate) enum RegisteredRecords<'a> {
    Native,
    Online(&'a RecordCounts),
    /// Counts that already have a shape plan, so admission checks them without placing them.
    Planned(&'a RecordCounts),
    #[cfg(all(test, feature = "test-utils"))]
    Bigint(&'a BigintHeader),
    Pinned {
        counts: &'a RecordCounts,
        rounded_shared_log_records: Option<u8>,
    },
}

impl<'a> RegisteredRecords<'a> {
    fn for_preparation(counts: &'a RecordCounts, preparation: &IntegerPreparation) -> Self {
        match preparation {
            IntegerPreparation::Pinned {
                rounded_shared_log_records,
                ..
            } => Self::Pinned {
                counts,
                rounded_shared_log_records: *rounded_shared_log_records,
            },
            IntegerPreparation::Plan
            | IntegerPreparation::Selected(_)
            | IntegerPreparation::Generated { .. } => Self::Online(counts),
        }
    }
}

impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    pub(crate) fn package_row(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        advised: bool,
        common: Option<&CheckedAdvisedExecution>,
        log_T: Option<TraceExponent>,
    ) -> Result<Option<RegistrationDescriptor>, BinaryJoltVerifierError> {
        let row = if advised {
            Some(scoped_row_for_entry(preprocessing, statement)?)
        } else {
            preprocessing.integer_registration()?
        };
        let mut row = if let Some(common) = common {
            check_row_digest(row, common.descriptor_digest(), "advised registration")?;
            Some(common.registration().clone())
        } else {
            row.cloned()
        };
        if let (Some(row), Some(log_T)) = (&mut row, log_T) {
            if statement.continuation.is_some() {
                row.select_profile(
                    preprocessing.admission(),
                    preprocessing.program().mode(),
                    log_T.get(),
                )?;
            }
        }
        Ok(row)
    }

    /// Admits the public genesis statement of an advised continuation execution with empty
    /// family populations, so no chunk's live plan is prepared. The program's integer profile
    /// selects the header. An M-only program uses zero M counts. An Xbigint program
    /// uses the admitted advice row for its configuration.
    pub fn of_advised_genesis(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = scoped_row_for_entry(preprocessing, statement)?;
        Self::of_advised_genesis_with_registration(preprocessing, statement, log_T, log_K_ram, row)
    }

    pub(crate) fn of_advised_genesis_with_registration(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let metadata = preprocessing.program().metadata();
        let exponents = vec![0; FamilyEntry::exponent_entries(&metadata.families).count()];
        let configuration = metadata.profile.configuration();
        if configuration.m() && !configuration.xbigint() {
            Self::of_registered_integer_header(
                preprocessing,
                statement,
                IntegerHeader {
                    log_T,
                    log_K_ram,
                    native: exponents.as_slice().into(),
                    final_pc: metadata.entry_pc,
                    counts: &[0; MOpcode::ALL.len()],
                },
                row,
                IntegerPreparation::Plan,
            )
        } else {
            Self::of_untrusted_advice_header_with_registration(
                preprocessing,
                statement,
                log_T,
                log_K_ram,
                &exponents,
                metadata.entry_pc,
                row,
            )
        }
    }

    /// Admits the exact statement header and public integer counts, preparing its canonical schedule.
    pub fn of_integer_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, BinaryJoltVerifierError> {
        let registration = preprocessing.integer_registration()?;
        Self::of_integer_header_with_registration(
            preprocessing,
            statement,
            IntegerHeader {
                log_T,
                log_K_ram,
                native: family_exponents.into(),
                final_pc,
                counts,
            },
            registration,
            IntegerPreparation::Plan,
        )
    }

    /// Reuses the registration resolved before parsing this request's integer header.
    pub(crate) fn of_registered_integer_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::of_integer_header_with_registration(
            preprocessing,
            statement,
            header,
            Some(registration),
            preparation,
        )
    }

    pub(crate) fn of_pinned_integer_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
        recipe: PinnedIntegerRecipe,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let image = recipe.image;
        let preparation = recipe.bind(statement, &header)?;
        if image.integer().is_some() {
            return Self::of_image_integer_header(
                preprocessing,
                statement,
                header,
                registration,
                image,
                preparation,
            );
        }
        Self::of_integer_header_with_registration(
            preprocessing,
            statement,
            header,
            Some(registration),
            preparation,
        )
    }

    pub(crate) fn of_integer_header_with_registration(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: IntegerHeader<'_>,
        registration: Option<&RegistrationDescriptor>,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let online = matches!(
            preparation,
            IntegerPreparation::Plan | IntegerPreparation::Selected(_)
        );
        let joint = online
            && registration.is_some_and(RegistrationDescriptor::uses_joint_continuation_budget);
        let native = header.native;
        let admit = |records| {
            Self::admit_geometry(
                preprocessing,
                statement,
                (header.log_T, header.log_K_ram),
                native,
                records,
                None,
                registration,
            )
        };
        let check_hit = || {
            let records = if joint {
                RegisteredRecords::Planned(header.counts)
            } else {
                RegisteredRecords::Online(header.counts)
            };
            admit(records).map(drop)
        };
        let prepare = || {
            let mut preparation = preparation;
            let records = RegisteredRecords::for_preparation(header.counts, &preparation);
            let admitted = admit(records)?.filter(|_| joint);
            let families = if let Some(admitted) = admitted {
                Self::check_header(
                    preprocessing,
                    statement,
                    header.log_T,
                    header.log_K_ram,
                    header.final_pc,
                )?;
                if admitted.families.layout().configuration().xbigint() {
                    return Err(ProofDecodeError::ProofShape.into());
                }
                if matches!(preparation, IntegerPreparation::Plan) {
                    preparation = IntegerPreparation::Selected(admitted.arithmetic);
                }
                admitted.families
            } else {
                let mut families = Self::check_header_geometry(
                    preprocessing,
                    statement,
                    header.log_T,
                    header.log_K_ram,
                    native,
                    header.final_pc,
                )?
                .with_integer_counts(header.counts)?;
                if let Some(row) = registration {
                    families
                        .bind_registration(row)
                        .map_err(BinaryJoltVerifierError::InvalidHeader)?;
                }
                families
            };
            let mut checked =
                Self::pack_header(preprocessing, statement, header.final_pc, families)?;
            checked.set_admitted_registration(registration.cloned());
            checked
                .with_key_port_families()?
                .prepare_admitted_integer(preparation)
        };
        if let Some(row) = registration.filter(|_| online) {
            Self::of_exact_shape(preprocessing, statement, &header, row, check_hit, prepare)
        } else {
            prepare()
        }
    }

    pub(crate) fn check_header_continuation(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        exponents: &[u8],
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), BinaryJoltVerifierError> {
        if let Some(block) = &statement.continuation {
            block.check_shape(
                preprocessing
                    .program()
                    .metadata()
                    .profile
                    .configuration()
                    .register_count(),
            )?;
            // Only the scoped descriptor route extends staged integer proofs to chunks.
            if preprocessing.key().is_some_and(|key| {
                Some(key.descriptor_digest()) != preprocessing.descriptor_digest()
            }) {
                return Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 });
            }
            Continuation::check_admission(
                preprocessing.program().metadata().profile.configuration(),
                preprocessing.program().metadata().pad_index.is_some(),
                log_T.get(),
                log_K_ram,
            )?;
            preprocessing.check_continuation_profile(
                (log_T.get(), Some(log_K_ram)),
                Some(block),
                Some(exponents),
                1,
                row,
            )?;
        }
        Ok(())
    }

    fn admit_registration_header(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        exponents: &[u8],
        counts: Option<&[u64; MOpcode::ALL.len()]>,
        parameter_set: Option<u16>,
    ) -> Result<Option<RegistrationDescriptor>, BinaryJoltVerifierError> {
        let registration = preprocessing.integer_registration()?;
        Self::admit_registered_header(
            preprocessing,
            statement,
            (log_T, log_K_ram),
            exponents,
            counts.map_or(RegisteredRecords::Native, RegisteredRecords::Online),
            parameter_set,
            registration,
        )
        .map(drop)?;
        Ok(registration.cloned())
    }

    /// Returns a joint-budget admission, so the caller uses its families and schedule
    /// instead of selecting them again.
    pub(crate) fn admit_registered_header(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        (log_T, log_K_ram): (TraceExponent, u8),
        exponents: &[u8],
        records: RegisteredRecords<'_>,
        parameter_set: Option<u16>,
        registration: Option<&RegistrationDescriptor>,
    ) -> Result<Option<JointAdmission>, BinaryJoltVerifierError> {
        Self::admit_geometry(
            preprocessing,
            statement,
            (log_T, log_K_ram),
            exponents.into(),
            records,
            parameter_set,
            registration,
        )
    }

    pub(super) fn admit_geometry(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        (log_T, log_K_ram): (TraceExponent, u8),
        native: NativeRecords<'_>,
        records: RegisteredRecords<'_>,
        parameter_set: Option<u16>,
        registration: Option<&RegistrationDescriptor>,
    ) -> Result<Option<JointAdmission>, BinaryJoltVerifierError> {
        statement.check_cycles(log_T)?;
        let Some(row) = registration else {
            Self::check_header_continuation(
                preprocessing,
                statement,
                log_T,
                log_K_ram,
                native.exponents,
                None,
            )?;
            return Ok(None);
        };
        Self::validate_registration_header(
            row,
            preprocessing,
            statement,
            (log_T, log_K_ram),
            native,
            records,
            parameter_set,
        )
    }

    #[cfg(all(test, feature = "test-utils"))]
    /// Checks decoded registered class counts against the row, role, exponents and trace
    /// budget, then the final PC, before any count-dependent geometry, allocation or
    /// commitment decoding.
    pub(crate) fn preflight_registered_class_header(
        row: &RegistrationDescriptor,
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        (log_T, log_K_ram): (TraceExponent, u8),
        exponents: &[u8],
        records: RegisteredRecords<'_>,
        final_pc: u64,
    ) -> Result<(), BinaryJoltVerifierError> {
        Self::check_header_continuation(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            exponents,
            Some(row),
        )?;
        let metadata = preprocessing.program().metadata();
        let dimensions = Dimensions {
            trace_bits: log_T.get(),
            ram_bits: log_K_ram,
            bytecode_bits: u8::try_from(metadata.geometry.log_K_bytecode())
                .map_err(|_| DomainError::Geometry)?,
        };
        let families = &metadata.families;
        FamilyDescriptor::check_exponents_at(families, exponents, dimensions.trace_bits)?;
        check_header_records(row, families, exponents, records, dimensions)
            .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        Self::check_finish(preprocessing, statement, log_T, log_K_ram, final_pc)
    }

    fn validate_registration_header(
        row: &RegistrationDescriptor,
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        (log_T, log_K_ram): (TraceExponent, u8),
        native: NativeRecords<'_>,
        records: RegisteredRecords<'_>,
        parameter_set: Option<u16>,
    ) -> Result<Option<JointAdmission>, BinaryJoltVerifierError> {
        let exponents = native.exponents;
        Self::check_header_continuation(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            exponents,
            Some(row),
        )?;
        let metadata = preprocessing.program().metadata();
        let families = &metadata.families;
        let dimensions = Dimensions {
            trace_bits: log_T.get(),
            ram_bits: log_K_ram,
            bytecode_bits: u8::try_from(metadata.geometry.log_K_bytecode())
                .map_err(|_| DomainError::Geometry)?,
        };
        let role = statement.role();
        row.validate_context::<S>(&DomainContext {
            dimensions,
            mode: preprocessing.program().mode(),
            role,
            parameter_set: parameter_set.unwrap_or(row.fields().parameter_set),
            metadata,
        })?;
        row.validate_statement_caps(statement, None, None)?;
        let counts = match records {
            RegisteredRecords::Native => None,
            #[cfg(all(test, feature = "test-utils"))]
            RegisteredRecords::Bigint(_) => None,
            RegisteredRecords::Online(counts)
            | RegisteredRecords::Planned(counts)
            | RegisteredRecords::Pinned { counts, .. } => Some(counts),
        };
        if let Some(counts) = counts.filter(|_| row.uses_joint_continuation_budget()) {
            let header = BigintHeader {
                counts: Default::default(),
                integer_counts: *counts,
            };
            if native.entries.is_none() {
                check_slot_capacities(row, families, exponents, &header, dimensions.trace_bits)
                    .map_err(BinaryJoltVerifierError::InvalidHeader)?;
            }
            if matches!(
                records,
                RegisteredRecords::Pinned { .. } | RegisteredRecords::Planned(_)
            ) {
                FamilyDescriptor::check_retained_families(families, native, true)?;
                if native.entries.is_none() {
                    row.check_joint_header(dimensions, families, exponents, header)?;
                }
                if let RegisteredRecords::Pinned {
                    rounded_shared_log_records,
                    ..
                } = records
                {
                    header
                        .check_shared_layout(rounded_shared_log_records)
                        .map_err(BinaryJoltVerifierError::InvalidHeader)?;
                }
                return Ok(None);
            }
            let layout = check_layout(
                metadata.geometry.log_K_bytecode(),
                log_K_ram,
                metadata.lowest_address,
                row.fields().configuration,
            )?;
            let native = FamilyDescriptor::with_retained_layout(
                &layout,
                usize::from(dimensions.trace_bits),
                families,
                native,
                true,
            )?;
            return row
                .check_joint_budget(preprocessing, &native, role, &header)
                .map(Some);
        }
        // A complete record block was already checked before preflight. Reconstructing
        // a partial table from its height would charge its padding again.
        if native.entries.is_none() {
            FamilyDescriptor::check_exponents(families, exponents)?;
            check_header_records(row, families, exponents, records, dimensions)
                .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        }
        Ok(None)
    }

    pub(super) fn check_registration(
        &self,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Option<RegistrationDescriptor>, BinaryJoltVerifierError> {
        Self::admit_registration_header(
            self.preprocessing,
            self.statement,
            self.trace_exponent(),
            u8::try_from(self.layout.log_K_ram()).map_err(|_| DomainError::Geometry)?,
            &self.families.exponents(),
            Some(counts),
            None,
        )
    }

    pub(super) fn bind_registration(
        &mut self,
        row: &RegistrationDescriptor,
    ) -> Result<(), BinaryJoltVerifierError> {
        self.families
            .bind_registration(row)
            .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        self.set_admitted_registration(Some(row.clone()));
        Ok(())
    }

    fn check_registration_geometry(
        &self,
        row: &RegistrationDescriptor,
    ) -> Result<(), BinaryJoltVerifierError> {
        row.check_compiled_geometry(&self.families)
            .map_err(BinaryJoltVerifierError::InvalidHeader)
    }
}

/// Checks family and arithmetic declarations against the same registered budget.
pub(super) fn check_header_records(
    row: &RegistrationDescriptor,
    families: &[FamilyEntry],
    exponents: &[u8],
    records: RegisteredRecords<'_>,
    dimensions: Dimensions,
) -> Result<(), DomainError> {
    if FamilyEntry::exponent_entries(families)
        .zip(exponents)
        .any(|(entry, &exponent)| {
            exponent != 0 && entry.spec().is_some_and(FamilySpec::is_integer_m)
        })
    {
        return Err(DomainError::Declarations);
    }
    let (header, counts) = match records {
        #[cfg(all(test, feature = "test-utils"))]
        RegisteredRecords::Bigint(header) => (*header, None),
        RegisteredRecords::Native => (
            BigintHeader {
                counts: Default::default(),
                integer_counts: Default::default(),
            },
            None,
        ),
        RegisteredRecords::Online(counts)
        | RegisteredRecords::Planned(counts)
        | RegisteredRecords::Pinned { counts, .. } => (
            BigintHeader {
                counts: Default::default(),
                integer_counts: *counts,
            },
            Some(counts),
        ),
    };
    row.check_header_declarations(families, exponents, header, |declarations| {
        if let Some(counts) = counts {
            row.validate_integer_counts(counts, dimensions.trace_bits)?;
        }
        if matches!(records, RegisteredRecords::Native) {
            row.validate_native_declarations(declarations, dimensions)
        } else {
            row.validate_declarations(declarations, dimensions)
                .map(drop)
        }
    })?;
    check_slot_capacities(row, families, exponents, &header, dimensions.trace_bits)
}

fn check_slot_capacities(
    row: &RegistrationDescriptor,
    families: &[FamilyEntry],
    exponents: &[u8],
    capacities: &BigintHeader,
    trace_bits: u8,
) -> Result<(), DomainError> {
    let entries =
        Flags::from_slots(FamilyEntry::exponent_entries(families).zip(exponents.iter().copied()))
            .and_then(|flags| flags.entries(capacities, capacities))
            .map_err(|_| DomainError::Declarations)?;
    row.check_capacities(trace_bits, &entries)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "tests construct valid bounded fixture geometry"
)]
mod tests;
