use super::{
    execution_header::{advised_payload, RegisteredHeaderLayout},
    Cursor,
};
use crate::{
    admission::descriptor::{
        admission::{Admission, Admitted, Prefix},
        DescriptorDigest,
    },
    error::ProofDecodeError,
    format::ProofKind,
    statement::{PinnedIntegerShape, Statement},
};
impl PinnedIntegerShape<'_> {
    /// Matches a schedule row whose descriptor `admission` admits, after the caller
    /// matches its authenticated statement and key.
    pub fn matches_envelope(
        &self,
        admission: &Admission,
        bytes: &[u8],
        statement: &Statement,
    ) -> bool {
        if statement.continuation.is_none() {
            return self.matches_single_envelope(admission, bytes, statement);
        }
        advised_payload(bytes, statement)
            .is_ok_and(|native| self.check_wire_shape(admission, native).is_ok())
    }

    /// Matches the native wire fields of a Single schedule row whose descriptor
    /// `admission` admits.
    pub fn matches_single_envelope(
        &self,
        admission: &Admission,
        bytes: &[u8],
        statement: &Statement,
    ) -> bool {
        statement.continuation.is_none()
            && self
                .wire_kind()
                .read(bytes)
                .is_ok_and(|payload| self.check_wire_shape(admission, payload).is_ok())
    }

    fn wire_kind(&self) -> ProofKind {
        if self.bigint.is_some() {
            ProofKind::Bigint
        } else {
            ProofKind::Integer
        }
    }

    fn check_wire_shape(
        &self,
        admission: &Admission,
        payload: &[u8],
    ) -> Result<(), ProofDecodeError> {
        let row = admission.resolve_row(&DescriptorDigest(self.descriptor))?;
        let admitted: Admitted<'_> =
            Prefix::read(self.wire_kind(), payload)?.admit(Some(row.clone()), None)?;
        admitted.check_version(Some(self.version))?;
        let row = admitted.registered()?;
        let configuration = row.fields().configuration;
        if self.log_T != admitted.frame().log_T.get()
            || self.bigint.is_some() != configuration.xbigint()
            || (!configuration.xbigint() && !configuration.m())
        {
            return Err(ProofDecodeError::ProofShape);
        }
        let mut cursor = Cursor {
            bytes: admitted.body(),
        };
        let layout = RegisteredHeaderLayout::new(row, admitted.frame().log_T);
        let header = layout.read(&mut cursor)?;
        if header.log_K_ram != self.log_K_ram
            || header.exponents.as_ref() != self.family_exponents
            || header.counts.integer_counts != self.counts
            || !PinnedIntegerRecipe::supports_records(header.records.iter())
            || self
                .bigint
                .is_some_and(|counts| *counts != header.counts.counts)
        {
            return Err(ProofDecodeError::ProofShape);
        }
        row.check_capacities(self.log_T, &header.records.finish()?)?;
        Ok(())
    }
}

use super::{admit_request, Header, StreamAdmission};
#[cfg(feature = "test-utils")]
use crate::{
    admission::descriptor::{DomainError, RegistrationDescriptor},
    advice::CheckedAdvisedExecution,
    verifier::Chunk,
};
use crate::{
    advice::AdvicePolicy,
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    statement::{CheckedInputs, PinnedIntegerRecipe},
    verifier::ByteAdmission,
};
use binary_jolt_arith::Layout;

/// The header and schedule are admitted together. The body is still unverified.
pub struct AdmittedInteger<'a, 'wire, S: BitsCommitmentScheme> {
    checked: CheckedInputs<'a, S>,
    header: Header<'wire>,
}

pub fn admit_integer<'a, 'wire, S: BitsCommitmentScheme>(
    bytes: &'wire [u8],
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
    policy: AdvicePolicy,
    recipe: Option<PinnedIntegerRecipe>,
) -> Result<AdmittedInteger<'a, 'wire, S>, BinaryJoltVerifierError> {
    let admission = recipe.map_or(ByteAdmission::Integer, ByteAdmission::PinnedInteger);
    let (header, checked) = admit_request(
        bytes,
        preprocessing,
        statement,
        policy,
        None,
        StreamAdmission::Single(admission),
    )?;
    Ok(AdmittedInteger { checked, header })
}
/// Export geometry from the same admitted continuation header used in verification.
#[cfg(feature = "test-utils")]
pub fn admit_integer_chunk<'a, 'wire, S: BitsCommitmentScheme>(
    bytes: &'wire [u8],
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
    common: Option<&CheckedAdvisedExecution>,
    recipe: Option<PinnedIntegerRecipe>,
) -> Result<AdmittedInteger<'a, 'wire, S>, BinaryJoltVerifierError> {
    let (header, checked) = admit_request(
        bytes,
        preprocessing,
        statement,
        Chunk(common).policy(),
        common,
        StreamAdmission::Chunk(recipe),
    )?;
    let _ = checked.prepared_integer()?;
    Ok(AdmittedInteger { checked, header })
}

/// Export a recipe for an advised single without accepting advice on the integer-only route.
#[cfg(feature = "test-utils")]
pub fn admit_advised_single<'a, 'wire, S: BitsCommitmentScheme>(
    bytes: &'wire [u8],
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
) -> Result<AdmittedInteger<'a, 'wire, S>, BinaryJoltVerifierError> {
    let (header, checked) = admit_request(
        bytes,
        preprocessing,
        statement,
        AdvicePolicy::Require,
        None,
        StreamAdmission::Single(ByteAdmission::Execution),
    )?;
    let _ = checked.prepared_integer()?;
    Ok(AdmittedInteger { checked, header })
}

impl<'a, 'wire, S: BitsCommitmentScheme> AdmittedInteger<'a, 'wire, S> {
    pub fn header(&self) -> &Header<'wire> {
        &self.header
    }
    pub fn checked(&self) -> &CheckedInputs<'a, S> {
        &self.checked
    }
    /// The row used to admit this header under.
    #[cfg(feature = "test-utils")]
    fn checked_registration(&self) -> Result<&RegistrationDescriptor, DomainError> {
        self.checked
            .admitted_registration()
            .ok_or(DomainError::NotAdmitted)
    }

    /// Exports the canonical arithmetic recipe for this admitted shape.
    #[cfg(feature = "test-utils")]
    pub fn pinned_recipe(&self) -> Result<PinnedIntegerRecipe, BinaryJoltVerifierError> {
        let row = self.checked_registration()?;
        PinnedIntegerRecipe::from_admitted(&self.checked, &self.header, row)
    }

    /// Emits and checks native geometry for the trusted image build.
    #[cfg(feature = "test-utils")]
    pub fn pinned_geometry_source(&self) -> Result<Option<String>, BinaryJoltVerifierError> {
        let row = self.checked_registration()?;
        PinnedIntegerRecipe::geometry_source(&self.checked, self.header.exponents(), row)
    }

    /// Emits the typed continuation geometry checked by canonical admission, or
    /// `None` for an Xbigint chunk, whose placement the image computes online.
    #[cfg(feature = "test-utils")]
    pub fn pinned_continuation_geometry_source(
        &self,
    ) -> Result<Option<String>, BinaryJoltVerifierError> {
        let row = self.checked_registration()?;
        PinnedIntegerRecipe::continuation_geometry_source(
            &self.checked,
            self.header.exponents(),
            row,
        )
    }

    /// The native commitment layout admitted together with this proof.
    pub fn layout(&self) -> &Layout {
        self.checked.layout()
    }
}
