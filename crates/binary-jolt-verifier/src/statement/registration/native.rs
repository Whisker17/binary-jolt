//! Native statement and proof-header admission.

use super::RegisteredRecords;
use crate::{
    admission::descriptor::RegistrationDescriptor,
    advice::{scoped_row_for_entry, AdviceError},
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    statement::{
        CheckedInputs, FamilyDescriptor, NativeRecords, Statement, TraceExponent, UnportedInputs,
    },
};

impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    /// Runs the statement checks, returning the typed error of the first failed dimension, layout, segment, image or final-PC check.
    /// The family size exponents are checked after check 1 and placed after the layout;
    /// Only bounded chunk metadata allocates before dimensions, canonical memory, RAM bounds and segment lengths pass.
    pub fn of_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = preprocessing.integer_registration()?;
        Self::of_header_with_registration(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents,
            final_pc,
            row,
        )
    }

    pub(crate) fn of_header_with_registration(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let families = Self::admit_header(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents,
            final_pc,
            row,
        )?;
        Self::pack_admitted_header(preprocessing, statement, final_pc, families, row)
    }

    /// [`Self::of_header_with_registration`] for a bigint header, whose
    /// [`UnportedInputs::with_key_bigint_schedule`] builds the port families.
    pub(crate) fn of_unported_header_with_registration(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        native: NativeRecords<'_>,
        final_pc: u64,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<UnportedInputs<'a, S>, BinaryJoltVerifierError> {
        let families = Self::admit_native_records(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            native,
            final_pc,
            row,
        )?;
        Self::pack_unported_header(preprocessing, statement, final_pc, families, row)
    }

    /// Admits the native header under the caller's row without packing public I/O.
    pub(crate) fn admit_header(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        Self::admit_native_records(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents.into(),
            final_pc,
            row,
        )
    }

    pub(crate) fn admit_native_records(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        native: NativeRecords<'_>,
        final_pc: u64,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        Self::admit_geometry(
            preprocessing,
            statement,
            (log_T, log_K_ram),
            native,
            RegisteredRecords::Native,
            None,
            row,
        )
        .map(drop)?;
        let mut families = Self::check_header_geometry(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            native,
            final_pc,
        )?;
        if let Some(row) = row {
            let configuration = families.layout().configuration();
            if !configuration.m() && !configuration.xbigint() {
                families
                    .bind_registration(row)
                    .map_err(BinaryJoltVerifierError::InvalidHeader)?;
            }
        }
        Ok(families)
    }

    pub(crate) fn pack_admitted_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        final_pc: u64,
        families: FamilyDescriptor,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::pack_unported_header(preprocessing, statement, final_pc, families, row)?
            .with_key_port_families()
    }

    pub(in crate::statement) fn pack_unported_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        final_pc: u64,
        families: FamilyDescriptor,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<UnportedInputs<'a, S>, BinaryJoltVerifierError> {
        let mut checked = UnportedInputs(Self::pack_header(
            preprocessing,
            statement,
            final_pc,
            families,
        )?);
        checked.set_admitted_registration(row.cloned());
        Ok(checked)
    }

    /// Admits a Single with advice. The caller-scoped row limits declarations and placement.
    pub fn of_untrusted_advice_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = scoped_row_for_entry(preprocessing, statement)?;
        Self::of_untrusted_advice_header_with_registration(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents,
            final_pc,
            row,
        )
    }

    pub(crate) fn of_untrusted_advice_header_with_registration(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if row.fields().configuration.xbigint() {
            return Self::of_header_with_registration(
                preprocessing,
                statement,
                log_T,
                log_K_ram,
                family_exponents,
                final_pc,
                Some(row),
            );
        }
        let families = Self::admit_untrusted_native_header(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents,
            final_pc,
            row,
        )?;
        Self::pack_admitted_header(preprocessing, statement, final_pc, families, Some(row))
    }

    pub(crate) fn admit_untrusted_native_header(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        family_exponents: &[u8],
        final_pc: u64,
        row: &RegistrationDescriptor,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        if row.fields().configuration.m() {
            return Err(AdviceError::Admission.into());
        }
        Self::admit_header(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            family_exponents,
            final_pc,
            Some(row),
        )
    }
}
