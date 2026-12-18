//! Typed schedule data for authenticated integer proofs.

use super::{
    image_geometry::{PinnedContinuationGeometry, PinnedIntegerGeometry},
    Flags, IntegerHeader,
};
use crate::{
    admission::descriptor::RegistrationDescriptor,
    bitz::{
        bigint::BigintHeader,
        piop::{BigintCounts, IntegerLayout, RecordCounts},
        prepared::{IntegerPreparation, PinnedArithmetic},
    },
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    key::FamilyEntry,
    statement::{FamilyDescriptor, Statement},
};
#[cfg(feature = "test-utils")]
use crate::{
    bitz::{plan::BitzVersion, prepared::PreparedInteger},
    commitment::BitsCommitmentScheme,
    hosting::Hosting,
    proof::Header,
    statement::records::NativeRecords,
    statement::CheckedInputs,
};
use binary_jolt_arith::{family::capacity::RecordEntry, Configuration};
#[cfg(feature = "test-utils")]
use std::{fmt::Error as FormatError, num::NonZeroU16};

/// Full arithmetic shape key of a compiled schedule row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedIntegerShape<'a> {
    pub key: [u8; 32],
    pub descriptor: [u8; 32],
    pub version: u16,
    pub log_T: u8,
    pub log_K_ram: u8,
    pub family_exponents: &'a [u8],
    pub counts: RecordCounts,
    /// The bigint class counts of an Xbigint envelope, or `None` for an M envelope.
    /// The program's integer profile selects the grammar; an Xbigint recipe exists only
    /// with M, so its record block can contain both integer families.
    pub bigint: Option<&'a BigintCounts>,
    /// Shared-record exponent from the M plan for the declared capacities.
    pub rounded_shared_log_records: Option<u8>,
}

#[derive(Clone, Copy)]
pub(super) enum ImageGeometry {
    Single(Option<&'static PinnedIntegerGeometry<'static>>),
    Continuation {
        role: Role,
        index: u32,
        geometry: Option<&'static PinnedContinuationGeometry<'static>>,
    },
}

impl ImageGeometry {
    pub(super) fn integer(self) -> Option<&'static PinnedIntegerGeometry<'static>> {
        match self {
            Self::Single(geometry) => geometry,
            Self::Continuation { geometry, .. } => geometry.map(|geometry| &geometry.integer),
        }
    }

    fn matches_statement(self, statement: &Statement) -> bool {
        match (self, statement.continuation.as_ref()) {
            (Self::Single(_), None) => true,
            (Self::Continuation { role, index, .. }, Some(chunk)) => {
                chunk.role() == role && chunk.index() == index
            }
            (Self::Single(_), Some(_)) | (Self::Continuation { .. }, None) => false,
        }
    }

    pub(super) fn materialize(
        self,
        layout: (usize, u64, Configuration),
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
        admitted: Option<FamilyDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        match self {
            Self::Single(Some(geometry)) => geometry.materialize(layout, header, entries, admitted),
            Self::Continuation {
                geometry: Some(geometry),
                ..
            } => geometry.materialize(layout, header, entries, admitted),
            Self::Single(None) | Self::Continuation { geometry: None, .. } => {
                Err(ProofDecodeError::ProofShape.into())
            }
        }
    }
}

impl PinnedIntegerRecipe {
    /// Binds the compiled arithmetic schedule to the exact header.
    pub(crate) fn bind_bigint(
        &self,
        statement: &Statement,
        bigint: &BigintHeader,
        header: &IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
    ) -> Result<Option<Box<PinnedArithmetic>>, ProofDecodeError> {
        self.check_bigint(statement, bigint, header, registration)?;
        Ok(self.arithmetic.clone())
    }
}

/// Canonical arithmetic geometry for a committed, registered shape.
/// Load only from an artifact generated with this verifier and embedded in a
/// trusted image.
pub struct PinnedIntegerRecipe {
    key: [u8; 32],
    descriptor: [u8; 32],
    version: u16,
    log_T: u8,
    log_K_ram: u8,
    family_exponents: Vec<u8>,
    counts: RecordCounts,
    bigint: Option<BigintCounts>,
    rounded_shared_log_records: Option<u8>,
    arithmetic: Option<Box<PinnedArithmetic>>,
    pub(super) image: ImageGeometry,
}

impl PinnedIntegerRecipe {
    /// The recipe stores native table heights and exact integer counts.
    pub(crate) fn supports_records<'a>(entries: impl Iterator<Item = &'a RecordEntry>) -> bool {
        let mut exact = true;
        let flags = Flags::from_records(entries.inspect(|entry| {
            if entry.ty().is_integer() {
                exact &= entry.count() == Some(entry.capacity());
            }
        }));
        exact && flags.dyadic_tables()
    }

    pub(crate) fn integer_geometry(&self) -> Option<&PinnedIntegerGeometry<'_>> {
        self.image.integer()
    }

    pub fn shape(&self) -> PinnedIntegerShape<'_> {
        PinnedIntegerShape {
            key: self.key,
            descriptor: self.descriptor,
            version: self.version,
            log_T: self.log_T,
            log_K_ram: self.log_K_ram,
            family_exponents: &self.family_exponents,
            counts: self.counts,
            bigint: self.bigint.as_ref(),
            rounded_shared_log_records: self.rounded_shared_log_records,
        }
    }

    /// Materializes the typed schedule row emitted by canonical image admission.
    pub fn from_image(
        shape: PinnedIntegerShape<'_>,
        geometry: Option<&'static PinnedIntegerGeometry<'static>>,
        arithmetic: Option<PinnedArithmetic>,
    ) -> Result<Self, ProofDecodeError> {
        Self::with_image(shape, ImageGeometry::Single(geometry), arithmetic)
    }

    /// Materializes the schedule for an exact continuation role and index.
    /// An Xbigint row can use this constructor to compute its geometry online.
    pub fn from_continuation_image(
        shape: PinnedIntegerShape<'_>,
        role: Role,
        index: u32,
        geometry: Option<&'static PinnedContinuationGeometry<'static>>,
        arithmetic: Option<PinnedArithmetic>,
    ) -> Result<Self, ProofDecodeError> {
        Self::with_image(
            shape,
            ImageGeometry::Continuation {
                role,
                index,
                geometry,
            },
            arithmetic,
        )
    }

    /// Loads a recipe. An Xbigint schedule's layout must be the one its plan places for the
    /// recipe's counts; this is the only place the verifier builds that layout from a
    /// recipe, so a proof reader compares counts and schedule presence only.
    fn with_image(
        shape: PinnedIntegerShape<'_>,
        image: ImageGeometry,
        arithmetic: Option<PinnedArithmetic>,
    ) -> Result<Self, ProofDecodeError> {
        if let (Some(bigint), Some(schedule)) = (shape.bigint, &arithmetic) {
            let layout =
                IntegerLayout::from_bigint_plan(&shape.counts, bigint, &schedule.plan.layout)
                    .map_err(|_| ProofDecodeError::ProofShape)?;
            if layout != schedule.layout {
                return Err(ProofDecodeError::ProofShape);
            }
        }
        Ok(Self {
            key: shape.key,
            descriptor: shape.descriptor,
            version: shape.version,
            log_T: shape.log_T,
            log_K_ram: shape.log_K_ram,
            family_exponents: shape.family_exponents.to_vec(),
            counts: shape.counts,
            bigint: shape.bigint.copied(),
            rounded_shared_log_records: shape.rounded_shared_log_records,
            arithmetic: arithmetic.map(Box::new),
            image,
        })
    }

    /// Emits a typed materializer with the arithmetic plan's literal data.
    #[cfg(feature = "test-utils")]
    pub fn arithmetic_source(&self) -> Result<String, FormatError> {
        self.arithmetic.as_deref().map_or_else(
            || Ok(String::from("None")),
            |arithmetic| arithmetic.image_source_for(self.bigint.is_some()),
        )
    }

    /// The arithmetic schedule this recipe pins, as the image build emits it.
    #[cfg(feature = "test-utils")]
    pub fn arithmetic(&self) -> Option<&PinnedArithmetic> {
        self.arithmetic.as_deref()
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn from_admitted<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        proof: &Header<'_>,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if !Self::supports_records(proof.records().iter()) {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let preprocessing = checked.preprocessing();
        let configuration = checked.layout().configuration();
        let (log_T, counts, bigint, arithmetic) = if configuration.xbigint() {
            let header = proof.counts().ok_or(ProofDecodeError::ProofShape)?;
            if !configuration.m() {
                return Err(ProofDecodeError::ProofShape.into());
            }
            let arithmetic = checked
                .bigint_arithmetic()
                .map(|shape| Box::new(shape.pin()));
            (
                checked.trace_exponent().get(),
                header.integer_counts,
                Some(header.counts),
                arithmetic,
            )
        } else {
            let prepared = checked.prepared_integer()?;
            let (placement, log_T) = PreparedInteger::placement(checked.families())?;
            let arithmetic = prepared.pin_arithmetic();
            (log_T, *placement.counts(), None, arithmetic)
        };
        let key = preprocessing.key().ok_or(ProofDecodeError::ProofShape)?;
        let descriptor = row.digest();
        let rounded_shared_log_records = if bigint.is_none() && row.uses_joint_continuation_budget()
        {
            arithmetic
                .as_ref()
                .and_then(|arithmetic| arithmetic.plan.shared_log_records())
        } else {
            None
        };
        Ok(Self {
            key: *key.digest(),
            descriptor: descriptor.0,
            version: BitzVersion::DESCRIPTOR_VERSION,
            log_T,
            log_K_ram: u8::try_from(checked.layout().log_K_ram())
                .map_err(|_| ProofDecodeError::ProofShape)?,
            family_exponents: proof.exponents().to_vec(),
            counts,
            bigint,
            rounded_shared_log_records,
            arithmetic,
            image: checked
                .continuation()
                .map_or(ImageGeometry::Single(None), |chunk| {
                    ImageGeometry::Continuation {
                        role: chunk.role(),
                        index: chunk.index(),
                        geometry: None,
                    }
                }),
        })
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn geometry_source<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        exponents: &[u8],
        row: &RegistrationDescriptor,
    ) -> Result<Option<String>, BinaryJoltVerifierError> {
        if checked.continuation().is_some() {
            return Ok(None);
        }
        Self::geometry_source_for_image(checked, exponents, row, false).map(Some)
    }

    /// Returns `None` for an Xbigint chunk, whose placement the verifier computes online.
    #[cfg(feature = "test-utils")]
    pub(crate) fn continuation_geometry_source<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        exponents: &[u8],
        row: &RegistrationDescriptor,
    ) -> Result<Option<String>, BinaryJoltVerifierError> {
        if checked.continuation().is_none() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        if checked.layout().configuration().xbigint() {
            return Ok(None);
        }
        Self::geometry_source_for_image(checked, exponents, row, true).map(Some)
    }

    #[cfg(feature = "test-utils")]
    fn geometry_source_for_image<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        exponents: &[u8],
        row: &RegistrationDescriptor,
        continuation: bool,
    ) -> Result<String, BinaryJoltVerifierError> {
        if !Self::supports_records(checked.records()?.iter()) {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let (placement, _) = PreparedInteger::placement(checked.families())?;
        let layout = checked.layout();
        let bytecode_widths: Vec<_> = layout
            .bytecode_ra()
            .iter()
            .map(|chunk| chunk.bits())
            .collect();
        let ram_widths: Vec<_> = layout.ram_ra().iter().map(|chunk| chunk.bits()).collect();
        let geometry = PinnedIntegerGeometry {
            log_K_bytecode: layout.log_K_bytecode(),
            lowest_address: layout.lowest_address(),
            families: &checked.preprocessing().program().metadata().families,
            bytecode_widths: &bytecode_widths,
            ram_widths: &ram_widths,
            log_committed_sheets: placement.geometry().log_committed_sheets(),
            rects: placement.geometry().rects(),
            pointer_chunks: placement
                .pointer()
                .map(|pointer| pointer.widths().len() as u32),
            retained_pointer_chunks: checked
                .families()
                .binary_pointer()
                .map(|pointer| pointer.chunks().len()),
            placement_digest: checked
                .families()
                .digest(checked.preprocessing().hash_suite()),
            registration_digest: row.digest().0,
            version: NonZeroU16::new(BitzVersion::DESCRIPTOR_VERSION),
            hosting: Hosting::native,
        };
        let geometry = PinnedContinuationGeometry { integer: geometry };
        let layout = (
            layout.log_K_bytecode(),
            layout.lowest_address(),
            layout.configuration(),
        );
        let header = IntegerHeader {
            log_T: checked.trace_exponent(),
            log_K_ram: u8::try_from(checked.log_K_ram())
                .map_err(|_| ProofDecodeError::ProofShape)?,
            native: NativeRecords {
                exponents,
                entries: Some(checked.records()?),
            },
            final_pc: checked.final_pc,
            counts: placement.counts(),
        };
        let families = &checked.preprocessing().program().metadata().families;
        let materialized = if continuation {
            geometry.materialize(layout, &header, families, None)?
        } else {
            geometry
                .integer
                .materialize(layout, &header, families, None)?
        };
        let mut canonical = checked.families().clone();
        canonical.registration = None;
        if let Some(records) = canonical.declarations.take() {
            if materialized.records()?.as_ref() != records.as_ref() {
                return Err(ProofDecodeError::ProofShape.into());
            }
        }
        if canonical != materialized {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let PinnedIntegerGeometry {
            log_K_bytecode,
            lowest_address,
            families,
            bytecode_widths,
            ram_widths,
            log_committed_sheets,
            rects,
            pointer_chunks,
            retained_pointer_chunks,
            placement_digest,
            registration_digest,
            version,
            hosting: _,
        } = geometry.integer;
        let generated = Hosting::of_descriptor(&materialized)?;
        if checked.prepared_integer()?.hosting().round_geometry() != generated.round_geometry() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let hosting = generated.integer_image_source()?;
        let families = format!("{families:?}")
            .replace("FamilyEntry {", "binary_jolt_verifier::key::FamilyEntry {");
        let version = version.map_or(0, NonZeroU16::get);
        let rects =
            format!("{rects:#?}").replace("Rect {", "binary_jolt_arith::family::segments::Rect {");
        let integer = format!(
            "{{ use core::num::NonZeroU16; binary_jolt_verifier::statement::PinnedIntegerGeometry {{ \
             log_K_bytecode: {log_K_bytecode}, lowest_address: {lowest_address}, families: &{families}, \
             bytecode_widths: &{bytecode_widths:?}, ram_widths: &{ram_widths:?}, \
             log_committed_sheets: {log_committed_sheets}, rects: &{rects}, \
             pointer_chunks: {pointer_chunks:?}, \
             retained_pointer_chunks: {retained_pointer_chunks:?}, \
             placement_digest: {placement_digest:?}, registration_digest: {registration_digest:?}, \
             version: NonZeroU16::new({version}), hosting: {hosting} }} }}"
        );
        if continuation {
            Ok(format!(
                "binary_jolt_verifier::statement::PinnedContinuationGeometry {{ \
                 integer: {integer} }}"
            ))
        } else {
            Ok(integer)
        }
    }

    pub(super) fn bind(
        self,
        statement: &Statement,
        header: &IntegerHeader<'_>,
    ) -> Result<IntegerPreparation, ProofDecodeError> {
        if self.bigint.is_some() || !self.binds(statement, header) {
            return Err(ProofDecodeError::ProofShape);
        }
        #[cfg(target_os = "zkvm")]
        if let Some(arithmetic) = self.arithmetic.as_deref() {
            crate::bitz::plan::check_schedule_exponent(arithmetic.plan.layout.log_N)
                .map_err(|_| ProofDecodeError::ProofShape)?;
        }
        Ok(IntegerPreparation::Pinned {
            arithmetic: self.arithmetic,
            hosting: self.image.integer().map(|geometry| (geometry.hosting)()),
            rounded_shared_log_records: self.rounded_shared_log_records,
        })
    }

    /// Binds an Xbigint header to this image row: the counts, statement and native
    /// header, then, on a joint-budget row, the schedule's presence. The recipe checked
    /// the schedule's layout against its plan and counts when it loaded, so equal counts
    /// select that checked layout and this check builds none. The pinned decoder runs it
    /// right after the shared reader admits the counts, before any count-dependent
    /// geometry; `bind_bigint` runs it again for every schedule built from a recipe.
    pub(crate) fn check_bigint(
        &self,
        statement: &Statement,
        bigint: &BigintHeader,
        header: &IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
    ) -> Result<(), ProofDecodeError> {
        let expected = self.bigint.map(|counts| BigintHeader {
            counts,
            integer_counts: self.counts,
        });
        if expected.as_ref() != Some(bigint)
            || self.image.integer().is_some()
            || !self.binds(statement, header)
        {
            return Err(ProofDecodeError::ProofShape);
        }
        if registration.uses_joint_continuation_budget() {
            let has_records = bigint
                .integer_counts
                .iter()
                .chain(&bigint.counts)
                .any(|&count| count != 0);
            if self.arithmetic.is_some() != has_records {
                return Err(ProofDecodeError::ProofShape);
            }
        }
        #[cfg(target_os = "zkvm")]
        if let Some(arithmetic) = self.arithmetic.as_deref() {
            crate::bitz::plan::check_schedule_exponent(arithmetic.plan.layout.log_N)
                .map_err(|_| ProofDecodeError::ProofShape)?;
        }
        Ok(())
    }

    fn binds(&self, statement: &Statement, header: &IntegerHeader<'_>) -> bool {
        self.image.matches_statement(statement)
            && header.log_T.get() == self.log_T
            && header.log_K_ram == self.log_K_ram
            && header.native.exponents == self.family_exponents
            && *header.counts == self.counts
    }
}
