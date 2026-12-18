//! Geometry for trusted Single and continuation image schedules.

use super::{pinned::ImageGeometry, IntegerHeader, IntegerRegistration, RegisteredRecords};
use crate::{
    admission::descriptor::{
        admission::check_integer_version, DescriptorDigest, DomainError, RegistrationDescriptor,
    },
    bitz::{
        piop::RecordCounts,
        plan::{self, BitzVersion, PlanError},
        prepared::{IntegerPreparation, PinnedArithmetic},
    },
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    hosting::Hosting,
    key::{FamilyEntry, ProgramMetadata},
    preprocessing::VerifierPreprocessing,
    stages::link::{binary::descriptor::RetainedShape, pointer::PointerLayout},
    statement::{
        check_layout, BinaryFamily, CheckedInputs, FamilyDescriptor, KeccakPortFamily, Statement,
    },
};
use binary_jolt_arith::{
    family::segments::Rect, integer::placement::RecordPlacement, Configuration, Layout,
};
use std::num::NonZeroU16;

#[cfg(test)]
mod tests;

/// The admission route whose native Single schedule an image entry contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratedSingleRoute {
    Bare,
    Advised,
}

/// Canonical schedule for a Single, independent of the program key digest.
pub struct GeneratedIntegerEntry {
    pub route: GeneratedSingleRoute,
    pub log_T: u8,
    pub counts: RecordCounts,
    pub arithmetic: Option<fn() -> Result<PinnedArithmetic, PlanError>>,
    pub log_K_ram: u8,
    pub family_exponents: &'static [u8],
    pub geometry: PinnedIntegerGeometry<'static>,
}

impl GeneratedIntegerEntry {
    pub(crate) fn prepare(&self) -> Result<IntegerPreparation, PlanError> {
        let arithmetic = self
            .arithmetic
            .map(|make| make().map(Box::new))
            .transpose()?;
        plan::check_generated_schedule(
            &BitzVersion::DEFAULT,
            arithmetic
                .as_deref()
                .map(|arithmetic| arithmetic.plan.layout.log_N),
        )?;
        Ok(IntegerPreparation::Generated {
            arithmetic,
            hosting: (self.geometry.hosting)(),
        })
    }

    pub(crate) fn matches(
        &self,
        descriptor: DescriptorDigest,
        metadata: &ProgramMetadata,
        statement: &Statement,
        header: &IntegerHeader<'_>,
        route: GeneratedSingleRoute,
    ) -> bool {
        self.route == route
            && statement.continuation.is_none()
            && self.geometry.registration_digest == descriptor.0
            && self.log_T == header.log_T.get()
            && self.log_K_ram == header.log_K_ram
            && self.counts == *header.counts
            && self.family_exponents == header.native.exponents
            && self.geometry.log_K_bytecode == metadata.geometry.log_K_bytecode()
            && self.geometry.lowest_address == metadata.lowest_address
            && self.geometry.families == metadata.families
    }
}

impl<S: BitsCommitmentScheme> VerifierPreprocessing<S> {
    pub(crate) fn generated_integer_for_header(
        &self,
        row: &RegistrationDescriptor,
        statement: &Statement,
        header: &IntegerHeader<'_>,
        route: GeneratedSingleRoute,
    ) -> Result<Option<&'static GeneratedIntegerEntry>, DomainError> {
        if self.key().is_none() {
            return Ok(None);
        }
        let metadata = self.program().metadata();
        let entry = self
            .generated_integer_table()
            .iter()
            .find(|entry| entry.matches(row.digest(), metadata, statement, header, route));
        if let Some(entry) = entry {
            check_integer_version(row, entry.geometry.version.map(NonZeroU16::get))?;
        }
        Ok(entry)
    }
}

impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    pub(crate) fn of_generated_integer_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
        entry: &'static GeneratedIntegerEntry,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::of_image_integer_header(
            preprocessing,
            statement,
            header,
            registration,
            ImageGeometry::Single(Some(&entry.geometry)),
            preparation,
        )
    }

    pub(super) fn of_image_integer_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        header: IntegerHeader<'_>,
        registration: &RegistrationDescriptor,
        image: ImageGeometry,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let geometry = image.integer().ok_or(ProofDecodeError::ProofShape)?;
        let admitted = Self::admit_geometry(
            preprocessing,
            statement,
            (header.log_T, header.log_K_ram),
            header.native,
            RegisteredRecords::for_preparation(header.counts, &preparation),
            None,
            Some(registration),
        )?;
        let metadata = preprocessing.program().metadata();
        let families = image.materialize(
            (
                metadata.geometry.log_K_bytecode(),
                metadata.lowest_address,
                metadata.profile.configuration(),
            ),
            &header,
            &metadata.families,
            admitted.map(|admitted| admitted.families),
        )?;
        let mut checked = Self::finish_header(
            preprocessing,
            statement,
            header.log_K_ram,
            header.final_pc,
            families,
        )?;
        checked.check_registration_geometry(registration)?;
        checked.families.registration = Some(IntegerRegistration::from_descriptor(
            registration,
            DescriptorDigest(geometry.registration_digest),
            Some(geometry.placement_digest),
        ));
        checked.set_admitted_registration(Some(registration.clone()));
        checked.prepare_admitted_integer(preparation)
    }
}

/// Native segment geometry emitted as Rust source by canonical admission.
/// The slice entries must come from canonical admission of the same recipe.
#[derive(Clone, Copy)]
pub struct PinnedIntegerGeometry<'a> {
    pub log_K_bytecode: usize,
    pub lowest_address: u64,
    pub families: &'a [FamilyEntry],
    pub bytecode_widths: &'a [u8],
    pub ram_widths: &'a [u8],
    pub log_committed_sheets: usize,
    pub rects: &'a [Rect],
    pub pointer_chunks: Option<u32>,
    pub retained_pointer_chunks: Option<usize>,
    pub placement_digest: [u8; 32],
    pub registration_digest: [u8; 32],
    pub version: Option<NonZeroU16>,
    pub hosting: fn() -> Hosting,
}

impl PinnedIntegerGeometry<'_> {
    pub(super) fn materialize(
        &self,
        layout: (usize, u64, Configuration),
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
        admitted: Option<FamilyDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        FamilyDescriptor::check_retained_families(entries, header.native, false)?;
        if header.counts.iter().any(|&live| live != 0) {
            return self.admit_live(layout, header, entries, admitted);
        }
        let log_T = header.log_T.get();
        let layout = self.layout(layout, header, entries)?;
        let present = RetainedShape::present(entries, header.native.exponents);
        let pointer = match (self.retained_pointer_chunks, present.is_empty()) {
            (Some(chunks), false) => Some(
                PointerLayout::balanced(usize::from(log_T), chunks)
                    .map_err(|_| ProofDecodeError::ProofShape)?,
            ),
            (None, true) => None,
            _ => return Err(ProofDecodeError::ProofShape.into()),
        };
        let retained = pointer
            .as_ref()
            .map(|pointer| RetainedShape::new(usize::from(log_T), &present, pointer, &layout))
            .transpose()?;
        let prefix = retained.as_ref().map_or(&[][..], RetainedShape::segments);
        if self.pointer_chunks.is_some() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let integer = RecordPlacement::from_admitted_rects(
            u32::from(log_T),
            header.counts,
            prefix,
            self.log_committed_sheets,
            self.rects,
        )
        .map_err(|_| ProofDecodeError::ProofShape)?;
        let (binary, keccak) = retained
            .map(|shape| shape.place(integer.geometry()))
            .transpose()?
            .unwrap_or_default();
        Ok(Self::descriptor(
            layout,
            header,
            entries,
            integer,
            (pointer, binary, keccak),
        ))
    }

    /// Binds every image claim to the families the header admission placed
    /// (`admitted`), or, when that admission placed none, to the admission's one
    /// layout selection: live records on the authenticated native site, as online
    /// admission places them. It runs at binding, not recipe construction: the
    /// constructors take no configuration, and adding one would change guest
    /// sources and force an ELF regeneration.
    fn admit_live(
        &self,
        site: (usize, u64, Configuration),
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
        admitted: Option<FamilyDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        let claimed = self.layout(site, header, entries)?;
        let admitted = if let Some(admitted) = admitted {
            admitted
        } else {
            let (log_K_bytecode, lowest_address, configuration) = site;
            let native = check_layout(
                log_K_bytecode,
                header.log_K_ram,
                lowest_address,
                configuration,
            )?;
            FamilyDescriptor::with_retained_layout(
                &native,
                usize::from(header.log_T.get()),
                entries,
                header.native,
                false,
            )?
            .with_integer_counts(header.counts)?
        };
        let integer = admitted
            .integer_placement()
            .ok_or(ProofDecodeError::ProofShape)?;
        if admitted.layout() != &claimed
            || integer.geometry().log_committed_sheets() != self.log_committed_sheets
            || integer.geometry().rects() != self.rects
            || integer
                .pointer()
                .map(|pointer| pointer.widths().len() as u32)
                != self.pointer_chunks
            || admitted
                .binary_pointer()
                .map(|pointer| pointer.chunks().len())
                != self.retained_pointer_chunks
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        Ok(admitted)
    }

    fn layout(
        &self,
        (log_K_bytecode, lowest_address, configuration): (usize, u64, Configuration),
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
    ) -> Result<Layout, BinaryJoltVerifierError> {
        if self.log_K_bytecode != log_K_bytecode
            || self.lowest_address != lowest_address
            || self.families != entries
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        Layout::from_admitted_widths(
            log_K_bytecode,
            usize::from(header.log_K_ram),
            lowest_address,
            configuration,
            self.bytecode_widths,
            self.ram_widths,
        )
        .map_err(BinaryJoltVerifierError::Layout)
    }

    fn descriptor(
        layout: Layout,
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
        integer: RecordPlacement,
        (binary_pointer, binary, keccak): (
            Option<PointerLayout>,
            Vec<BinaryFamily>,
            Vec<KeccakPortFamily>,
        ),
    ) -> FamilyDescriptor {
        FamilyDescriptor {
            declarations: None,
            partial_flags: None,
            families: FamilyEntry::exponent_entries(entries)
                .zip(header.native.exponents.iter().copied())
                .collect(),
            log_T: header.log_T,
            placement: integer.geometry().clone(),
            integer: Some(integer),
            bigint: None,
            bigint_arithmetic: None,
            registration: None,
            binary,
            binary_pointer,
            keccak,
            layout,
        }
    }
}

/// Trusted image geometry for an advised continuation with optional Keccak records.
pub struct PinnedContinuationGeometry<'a> {
    pub integer: PinnedIntegerGeometry<'a>,
}

impl PinnedContinuationGeometry<'_> {
    pub(super) fn materialize(
        &self,
        layout: (usize, u64, Configuration),
        header: &IntegerHeader<'_>,
        entries: &[FamilyEntry],
        admitted: Option<FamilyDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        self.integer.materialize(layout, header, entries, admitted)
    }
}
